using System.Text.Json;

using AI.Extensions.Abstractions;

using Cove.Core.Entities;

namespace AI.Faces;

// Match the original representative detection directly. Track numbers and cluster boundaries can
// change between runs, so neither is evidence of identity. Never average in a neighbouring frame.
internal static class AiFaceEvidenceMatcher
{
    internal record Location(double? Time, string Box);
    internal record Sample(Location Location, AiDetectionObservation Detection, AiEmbeddingObservation? Embedding);

    internal static IEnumerable<Sample> Samples(AiAnalyzeResult result)
    {
        if (result.AssetAnalysis is { } image && result.MediaKind == AiMediaKinds.Image)
            return FromNode(image, null);
        return result.Frames.Where(frame => frame.TimeSeconds.HasValue)
            .SelectMany(frame => FromNode(frame.Analysis, frame.TimeSeconds));
    }

    private static IEnumerable<Sample> FromNode(AiAnalysisNode node, double? time)
    {
        var embeddings = node.EnumerateAllEmbeddings().ToLookup(e => e.DetectionIndex);
        var detections = node.FindDetections("face").ToArray();
        var counts = detections.CountBy(d => d.DetectionIndex).ToDictionary();
        foreach (var detection in detections)
        {
            var vectors = embeddings[detection.DetectionIndex].ToArray();
            yield return new Sample(new(time, AiFacePreparationService.FormatBoundingBox(detection.BoundingBox)),
                detection, counts[detection.DetectionIndex] == 1 && vectors.Length == 1 ? vectors[0] : null);
        }
    }

    internal static string? Text(JsonDocument? payload, string key)
        => payload?.RootElement is { ValueKind: JsonValueKind.Object } root &&
           root.TryGetProperty(key, out var property) && property.ValueKind == JsonValueKind.String
            ? property.GetString() : null;

    internal static IEnumerable<(FaceAppearance Original, AiPreparedEmbedding Evidence)> Match(
        IReadOnlyList<FaceAppearance> originals, IEnumerable<Sample> samples)
    {
        var byLocation = samples.ToLookup(s => s.Location);
        var locations = originals.ToLookup(a => new Location(a.RepresentativeFrameSec, Text(a.Payload, "bestBbox") ?? ""));
        var tracks = originals.ToLookup(a => a.GroupKey);
        foreach (var group in locations)
        {
            if (group.Count() != 1 || byLocation[group.Key].Count() != 1) continue;
            var a = group.Single();
            var sample = byLocation[group.Key].Single();
            var asset = Text(a.Payload, "assetId");
            var key = Text(a.Payload, "refKey");
            if (string.IsNullOrWhiteSpace(asset) || string.IsNullOrWhiteSpace(key) ||
                string.IsNullOrWhiteSpace(a.SourceRunId) || Text(a.Payload, "runId") != a.SourceRunId ||
                string.IsNullOrWhiteSpace(a.GroupKey) || tracks[a.GroupKey].Count() != 1 ||
                Text(a.Payload, "trackKey") != a.GroupKey || Text(a.Payload, "refKind") != "face" ||
                (a.HostType == FaceAppearanceHostType.Video) != a.RepresentativeFrameSec.HasValue ||
                Text(a.Payload, "modelKey") != sample.Detection.ModelKey ||
                sample.Detection.Score is not (>= AiFacePreparationService.AnchorDetectionScore and <= 1) ||
                sample.Embedding is not { ModelKey: "face_embeddings", Vector.Count: 512, Norm: >= AiFacePreparationService.AnchorEmbeddingNorm } e ||
                !double.IsFinite(e.Norm.Value)) continue;

            var length = Math.Sqrt(e.Vector.Sum(v => (double)v * v));
            if (!double.IsFinite(length) || length <= 0) continue;
            yield return (a, new AiPreparedEmbedding(asset, a.SourceKey, "face.embed.v1", "face.v1", "Face", false,
                e.Vector.Select(v => (float)(v / length)).ToArray(), e.Norm, "face", key,
                StartSeconds: a.FirstSeenAtSec, EndSeconds: a.LastSeenAtSec,
                Metadata: new Dictionary<string, string>
                {
                    ["trackKey"] = a.GroupKey, ["embeddingCount"] = "1", ["recovery"] = "representative"
                }));
        }
    }
}
