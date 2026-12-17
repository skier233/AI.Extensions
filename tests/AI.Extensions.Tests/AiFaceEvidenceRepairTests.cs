using System.Text.Json;

using AI.Extensions.Abstractions;
using AI.Faces;
using Cove.Core.Entities;
using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceEvidenceRepairTests
{
    private static FaceAppearance Original() => new()
    {
        HostType = FaceAppearanceHostType.Image, FaceId = 7, SourceRunId = "original",
        GroupKey = "asset-face-5", SourceKey = "ext:ai.faces",
        Payload = JsonDocument.Parse("""
            {"runId":"original","assetId":"file","refKind":"face","refKey":"prior-owner","trackKey":"asset-face-5",
             "bestBbox":"[0,0,0.5,0.5]","modelKey":"face_detections"}
            """)
    };

    private static AiAnalysisNode Node(float value = 2, double norm = 24, int index = 1) => new()
    {
        Detections = [new("face_detections", 1, "face", .98, new(0, 0, .5, .5))],
        Embeddings = [new("face_embeddings", "region", [value, ..new float[511]], norm, index)]
    };

    private static IEnumerable<AiFaceEvidenceMatcher.Sample> Samples(AiAnalysisNode node)
        => AiFaceEvidenceMatcher.Samples(new() { MediaKind = AiMediaKinds.Image, AssetAnalysis = node });

    [Fact]
    public void PreservesOriginalTrackAndOriginAndNormalizesVector()
    {
        var a = Original();
        var (_, evidence) = Assert.Single(AiFaceEvidenceMatcher.Match([a], Samples(Node())));
        var row = AiFacesPersistenceService.CreateEmbedding(a.FaceId, evidence, a.SourceRunId!);
        Assert.Equal(7, row.HostId);
        Assert.Equal("original", row.SourceRunId);
        Assert.Equal("prior-owner", AiFaceEvidenceMatcher.Text(row.Meta, "hostRefKey"));
        Assert.Equal("asset-face-5", AiFaceEvidenceMatcher.Text(row.Meta, "trackKey"));
        Assert.Equal(1f, row.Vector.ToArray()[0]);
        Assert.Equal(24, AiFaceAnchorRebuildService.ReadNorm(row.Meta));
    }

    [Fact]
    public void RejectsAmbiguityOnEitherSideAndInconsistentProvenance()
    {
        var a = Original();
        var samples = Samples(Node()).ToArray();
        Assert.Empty(AiFaceEvidenceMatcher.Match([a, Original()], samples));
        Assert.Empty(AiFaceEvidenceMatcher.Match([a], samples.Concat(samples)));
        a.SourceRunId = "replacement";
        Assert.Empty(AiFaceEvidenceMatcher.Match([a], samples));
        a = Original();
        a.GroupKey = "another-track";
        Assert.Empty(AiFaceEvidenceMatcher.Match([a], samples));
    }

    [Fact]
    public void RejectsWeakInvalidAndUnrelatedVectors()
    {
        foreach (var node in new[] { Node(float.NaN), Node(0), Node(norm: 1), Node(index: 2), Node(norm: double.PositiveInfinity) })
            Assert.Empty(AiFaceEvidenceMatcher.Match([Original()], Samples(node)));
    }

    [Fact]
    public void VideoUsesOnlyTheSavedRepresentativeFrame()
    {
        var a = Original();
        a.HostType = FaceAppearanceHostType.Video;
        var samples = AiFaceEvidenceMatcher.Samples(new()
        {
            MediaKind = AiMediaKinds.Video,
            Frames = [new("frame", 0, 1, null, null, Node(-2)), new("frame", 1, 2, null, null, Node())]
        });
        a.RepresentativeFrameSec = 2;
        Assert.Equal(1f, Assert.Single(AiFaceEvidenceMatcher.Match([a], samples)).Evidence.Vector[0]);
        a.RepresentativeFrameSec = 2.001;
        Assert.Empty(AiFaceEvidenceMatcher.Match([a], samples));
    }

    [Fact]
    public void ModelRequiresOneVersionedIdentifier()
    {
        const string model = """{"type":"FaceEmbedding","config_name":"embedder","name":"embedding","identifier":1,"version":2}""";
        using var one = JsonDocument.Parse($"[{model}]");
        using var many = JsonDocument.Parse($"[{model},{model}]");
        Assert.Equal(new AiFaceEvidenceRepair.ModelIdentity("embedder", "embedding", 1, "2"), AiFaceEvidenceRepair.Model(one.RootElement, "FaceEmbedding"));
        Assert.Null(AiFaceEvidenceRepair.Model(one.RootElement, "FaceDetection"));
        Assert.Null(AiFaceEvidenceRepair.Model(many.RootElement, "FaceEmbedding"));
    }

    private const string Models = """
        [{"type":"FaceDetection","name":"det","config_name":"detector","identifier":1,"version":1.0},
         {"type":"FaceEmbedding","name":"emb","config_name":"embedder","identifier":"2","version":"v2"}]
        """;

    [Fact]
    public void RequiresExactlyOneResultAndConsistentModelVersions()
    {
        var detector = new AiFaceEvidenceRepair.ModelIdentity("detector", "det", 1, "1.0");
        var embedder = new AiFaceEvidenceRepair.ModelIdentity("embedder", "emb", 2, "v2");
        bool Check(string json) => AiFaceEvidenceRepair.Compatible(JsonSerializer.Deserialize<JsonElement>(json), detector, embedder);
        var single = "{\"models\":" + Models + "}";
        Assert.True(Check("{\"result\":[" + single + "]}"));
        Assert.False(Check("{\"result\":[" + single + "," + single + "]}"));
        Assert.False(Check("{\"models\":" + Models + ",\"result\":" + single.Replace("v2", "v3") + "}"));
        Assert.False(Check("{\"models\":" + Models + ",\"result\":[]}"));
    }

    private sealed class InferenceHandler : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            Assert.Equal("/v4/analyze/images", request.RequestUri!.AbsolutePath);
            using var body = JsonDocument.Parse(await request.Content!.ReadAsStringAsync(ct));
            Assert.Equal("/mapped/image", body.RootElement.GetProperty("paths")[0].GetString());
            var wants = body.RootElement.GetProperty("want");
            Assert.Equal(2, wants.GetArrayLength());
            Assert.Equal("detector", wants[1].GetProperty("from_detection").GetString());
            Assert.Equal("embedder", wants[1].GetProperty("models")[0].GetString());
            return new(System.Net.HttpStatusCode.OK)
            {
                Content = new StringContent("{\"result\":[{\"models\":" + Models + ",\"asset_id\":\"/mapped/image\"}]}")
            };
        }
    }

    [Fact]
    public async Task OnlyRequestsTheOriginalFaceModelsForOneMappedImage()
    {
        using var http = new HttpClient(new InferenceHandler());
        var client = new AI.Core.NsfwAiServerClient(http, new AI.Core.AiModelCatalogCache(TimeProvider.System));
        using var models = JsonDocument.Parse(Models);
        var result = await AiFaceEvidenceRepair.AnalyzeAsync(client, new(), new AiRun { Models = models },
            "/mapped/image", true, CancellationToken.None);
        Assert.NotNull(result);
    }
}
