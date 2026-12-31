using System.Net;
using System.Text.Json;
using AI.Core;
using AI.Faces;
using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceIdentificationTests
{
    private sealed class Handler(string outcome) : HttpMessageHandler
    {
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            if (request.RequestUri!.AbsolutePath == "/v4/models/catalog")
                return new(HttpStatusCode.OK)
                {
                    Content = new StringContent("""
                        {"models":[{"config_name":"loaded_embedder","loaded":true,"capabilities":["embedding"],
                            "supported_scopes":["region"],"categories":["face_embeddings"]}]}
                        """)
                };

            Assert.Equal(HttpMethod.Post, request.Method);
            Assert.Equal("/v4/analyze/images/upload", request.RequestUri.AbsolutePath);
            var form = Assert.IsType<MultipartFormDataContent>(request.Content);
            Assert.Equal(2, form.Count());
            var image = form.Single(part => part.Headers.ContentDisposition!.Name!.Trim('"') == "images");
            Assert.Equal("image/jpeg", image.Headers.ContentType!.MediaType);
            Assert.Equal(new byte[] { 1, 2, 3 }, await image.ReadAsByteArrayAsync(ct));
            var options = form.Single(part => part.Headers.ContentDisposition!.Name!.Trim('"') == "request");
            using var json = JsonDocument.Parse(await options.ReadAsStringAsync(ct));
            var root = json.RootElement;
            Assert.False(root.TryGetProperty("paths", out _));
            var id = Assert.Single(root.GetProperty("ids").EnumerateArray()).GetString();
            Assert.False(string.IsNullOrEmpty(id));
            Assert.Equal("use_loaded", root.GetProperty("load_policy").GetString());
            Assert.Equal(.35, root.GetProperty("threshold").GetDouble());
            var want = root.GetProperty("want");
            Assert.Equal("custom", want[0].GetProperty("models")[0].GetString());
            Assert.Equal("custom", want[1].GetProperty("from_detection").GetString());
            Assert.Equal("loaded_embedder", want[1].GetProperty("models")[0].GetString());
            if (outcome == "missing") return new(HttpStatusCode.NotFound);
            if (outcome == "error") return new(HttpStatusCode.OK) { Content = new StringContent("""{"result":[{"error":"failed"}]}""") };
            if (outcome == "mismatch") id = "unrelated";
            return new(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(new
                {
                    result = new[] { new { asset_id = id, analysis = new { capabilities = new
                        { detection = new { face_detections = Array.Empty<object>() } } } } }
                }))
            };
        }
    }

    [Theory]
    [InlineData("empty")]
    [InlineData("missing")]
    [InlineData("error")]
    [InlineData("mismatch")]
    public async Task UploadsJpegWithFaceOptionsAndChecksTheResponse(string outcome)
    {
        var settings = new AiCoreConnectionSettings
        {
            DefaultThreshold = .35,
            CapabilityModelBindings = [
                new() { CapabilityId = "faces", SlotId = "detector", Scope = "frame", Model = "video" },
                new() { CapabilityId = "faces", SlotId = "detector", Model = "generic" },
                new() { CapabilityId = "faces", SlotId = "detector", Scope = "asset", Model = "custom" }
            ]
        };
        using var http = new HttpClient(new Handler(outcome));
        var client = new NsfwAiServerClient(http, new AiModelCatalogCache(TimeProvider.System));
        using var jpeg = new MemoryStream([1, 2, 3]);
        var task = AiFaceIdentificationProvider.AnalyzeAsync(client, settings, jpeg, default);
        if (outcome == "missing") await Assert.ThrowsAsync<HttpRequestException>(() => task);
        else if (outcome == "empty") Assert.Empty(AiFaceEvidenceMatcher.Samples(await task));
        else await Assert.ThrowsAsync<InvalidDataException>(() => task);
    }
}
