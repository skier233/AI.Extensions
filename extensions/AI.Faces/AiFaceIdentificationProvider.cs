using System.Text.Json;

using AI.Core;
using AI.Extensions.Abstractions;
using Cove.Core.Interfaces;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

// This path never dispatches an analysis run. Uploads must not become identity evidence.
internal sealed class AiFaceIdentificationProvider(IServiceScopeFactory scopes) : IFaceIdentificationProvider
{
    private readonly AiModelCatalogCache _catalog = new(TimeProvider.System);

    public async Task<IReadOnlyList<FaceProbe>> IdentifyAsync(Stream jpeg, int width, int height,
        double? minSimilarity, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var services = scope.ServiceProvider;
        var store = services.GetRequiredService<Cove.Plugins.IExtensionStoreFactory>().CreateStore("cove.community.ai.core");
        var json = await store.GetAsync("settings", ct);
        if (string.IsNullOrWhiteSpace(json))
            throw new InvalidOperationException("Configure the AI Core connection before identifying faces.");
        var settings = JsonSerializer.Deserialize<AiCoreConnectionSettings>(json, JsonSerializerOptions.Web)!.Normalize();
        using var http = services.GetRequiredService<IHttpClientFactory>().CreateClient();
        http.Timeout = Timeout.InfiniteTimeSpan;
        var client = new NsfwAiServerClient(http, _catalog);
        var result = await AnalyzeAsync(client, settings, jpeg, ct);
        var threshold = minSimilarity ?? (await services.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(ct)).IdentityMatchThreshold;
        return await SearchAsync(services.GetRequiredService<DbContext>(), result, width, height, threshold, ct);
    }

    internal static async Task<AiAnalyzeResult> AnalyzeAsync(NsfwAiServerClient client, AiCoreConnectionSettings settings,
        Stream jpeg, CancellationToken ct)
    {
        var catalog = await client.GetModelCatalogAsync(settings, ct);
        // As in AI Core, prefer a scoped binding, then a generic one, then an active loaded model.
        string Model(string slot, string scope, string capability, string category, string fallback)
        {
            var binding = settings.CapabilityModelBindings
                .Where(b => b.CapabilityId == "faces" && b.SlotId == slot && b.Category == null && (b.Scope == null || b.Scope == scope))
                .OrderByDescending(b => b.Scope == scope).FirstOrDefault();
            if (binding != null) return binding.Model;

            var model = catalog.Where(m => m.Loaded && !string.IsNullOrWhiteSpace(m.ConfigName)
                    && m.Capabilities.Contains(capability, StringComparer.OrdinalIgnoreCase)
                    && m.Categories.Contains(category, StringComparer.OrdinalIgnoreCase)
                    && (m.SupportedScopes.Count == 0 || m.SupportedScopes.Contains(scope, StringComparer.OrdinalIgnoreCase)))
                .OrderByDescending(m => m.Active).ThenBy(m => m.ConfigName, StringComparer.OrdinalIgnoreCase).FirstOrDefault();
            if (model != null) return model.ConfigName;
            if (settings.DefaultLoadPolicy == AiLoadPolicies.UseLoaded)
                throw new InvalidOperationException("No compatible face model is loaded.");
            return fallback;
        }

        var detector = Model("detector", "asset", "detection", "face_detections", AiFacesContributor.FaceDetectionModel);
        var embedder = Model("embedder", "region", "embedding", "face_embeddings", AiFacesContributor.FaceEmbeddingModel);
        var id = Guid.NewGuid().ToString("N");
        var batch = await client.AnalyzeUploadedJpegAsync(settings, id, jpeg,
        [
            new() { Capability = "detection", Scope = "asset", Models = [detector] },
            new() { Capability = "embedding", Scope = "region", Models = [embedder], FromDetection = detector }
        ], ct);
        var results = batch.GetProperty("result");
        if (results.ValueKind != JsonValueKind.Array || results.GetArrayLength() != 1)
            throw new InvalidDataException("Expected one uploaded image result.");
        var item = results[0];
        if (item.TryGetProperty("error", out var error) && error.ValueKind == JsonValueKind.String)
            throw new InvalidDataException("The AI server could not analyze the uploaded image.");
        if (item.GetProperty("asset_id").GetString() != id ||
            item.GetProperty("analysis").GetProperty("capabilities").GetProperty("detection")
                .GetProperty("face_detections").ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("Invalid face detection result.");
        return AiAnalyzeResultParser.Parse(AiMediaKinds.Image, item);
    }

    internal static async Task<IReadOnlyList<FaceProbe>> SearchAsync(DbContext db, AiAnalyzeResult result,
        int width, int height, double threshold, CancellationToken ct)
    {
        var probes = new List<(double Score, FaceBox Box, AiFaceAnchorSearch.AnchorMatch[] Hits)>();
        foreach (var sample in AiFaceEvidenceMatcher.Samples(result))
        {
            var box = sample.Detection.BoundingBox;
            var normalized = AiFaceCoverGenerator.IsNormalized(box);
            int X(double x) => (int)Math.Clamp(Math.Round(normalized ? width * x : x), 0, width);
            int Y(double y) => (int)Math.Clamp(Math.Round(normalized ? height * y : y), 0, height);
            var bounds = new FaceBox(X(box.X1), Y(box.Y1), X(box.X2) - X(box.X1), Y(box.Y2) - Y(box.Y1));
            if (bounds.Width <= 0 || bounds.Height <= 0) continue;

            AiFaceAnchorSearch.AnchorMatch[] hits = [];
            if (sample.Embedding is { ModelKey: "face_embeddings", Vector.Count: AiFaceAnchorSearch.IndexedDimensions } embedding
                && embedding.Vector.All(float.IsFinite) && embedding.Vector.Any(v => v != 0))
            {
                var nearest = await AiFaceAnchorSearch.NearestAsync(db, embedding.Vector, 4 * AiFaceAnchorSelector.MaxAnchors, null, ct);
                hits = nearest.Where(hit => hit.Similarity >= threshold).ToArray();
            }
            probes.Add((sample.Detection.Score, bounds, hits));
        }

        var ids = probes.SelectMany(p => p.Hits).Select(h => h.IdentityId).Distinct().ToArray();
        Dictionary<int, int> faces = ids.Length == 0 ? [] : await AiFaceSuggester.ResolveFacesOfIdentitiesAsync(db, ids, ct);
        return probes.Select(p => new FaceProbe(p.Score, p.Box, p.Hits
            .Where(h => faces.ContainsKey(h.IdentityId))
            .Select(h => new FaceCandidate(faces[h.IdentityId], Math.Min(1, h.Similarity))).ToArray())).ToArray();
    }
}
