using System.Text.Json;

using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed partial class AiFaceLinkedPerformerConsolidationService
{
    private sealed record ReviewPair(string Key, string? MainKey, HeldFace Evidence);

    public async Task<IReadOnlyList<HeldFace>> InspectAsync(int performerId, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var keys = await LoadLinkedFaceKeysAsync(performerId, ct);
        return (await InspectPairsAsync(scope.ServiceProvider, performerId, keys, ct))
            .Select(p => p.Evidence).OrderByDescending(e => e.Reason == "ready")
            .ThenByDescending(e => e.SupportingFiles).ThenBy(e => e.FaceId).ToArray();
    }

    public async Task<bool> MergeAsync(int performerId, int faceId, int mainFaceId, CancellationToken ct)
    {
        var keys = await LoadLinkedFaceKeysAsync(performerId, ct);
        var result = await ConsolidatePerformerPassAsync(performerId, keys, ct, (faceId, mainFaceId));
        return result?.MergedPersistedFaces == 1;
    }

    private static async Task<List<ReviewPair>> InspectPairsAsync(IServiceProvider services, int performerId,
        IReadOnlyCollection<string> keys, CancellationToken ct)
    {
        var held = await services.GetRequiredService<AiFaceDoubtfulLinkStore>().LoadAsync(performerId, ct);
        if (!keys.Any(held.Contains))
            return [];

        var db = services.GetRequiredService<DbContext>();
        // The persisted merger resolves by key. Include unlinked and hidden owners in the
        // ambiguity check so a confirmation cannot be redirected to a different face.
        var owners = await db.Set<Face>().AsNoTracking().Where(f => f.PrimarySourceKey != null && keys.Contains(f.PrimarySourceKey))
            .Select(f => new { f.Id, f.PrimarySourceKey, f.PerformerId, f.Ignored, f.MergedIntoFaceId }).ToListAsync(ct);
        var ids = owners.GroupBy(f => f.PrimarySourceKey!, StringComparer.OrdinalIgnoreCase)
            .Where(g => g.Count() == 1).Select(g => g.Single())
            .Where(f => f.PerformerId == performerId && !f.Ignored && f.MergedIntoFaceId == null)
            .ToDictionary(f => f.PrimarySourceKey!, f => f.Id);
        var settings = await services.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(ct);
        var exclusions = await services.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync(ct);
        var store = services.GetRequiredService<IFaceIdentityStore>();
        await using var transaction = await store.BeginForFaceKeysAsync(keys, ct);
        var identities = transaction.Snapshot.Identities.ToDictionary(i => i.FaceKey);
        var main = identities.Values.Where(i => ids.ContainsKey(i.FaceKey) && !held.Contains(i.FaceKey))
            .OrderByDescending(i => i.ObservationCount).ThenBy(i => ids[i.FaceKey]).FirstOrDefault();
        int? mainId = main == null ? null : ids[main.FaceKey];
        var reviewIds = ids.Where(p => held.Contains(p.Key) || p.Value == mainId).Select(p => p.Value).ToArray();
        var appearances = await db.Set<FaceAppearance>().AsNoTracking()
            .Where(a => reviewIds.Contains(a.FaceId) && a.SourceKey == FaceSourceKey
                && (a.HostType == FaceAppearanceHostType.Video && db.Set<Video>().Any(v => v.Id == a.HostId)
                    || a.HostType == FaceAppearanceHostType.Image && db.Set<Image>().Any(i => i.Id == a.HostId)))
            .Select(a => new { a.FaceId, a.HostType, a.HostId, a.SourceRunId, a.GroupKey, a.Payload }).ToListAsync(ct);
        var hosts = appearances.ToLookup(a => a.FaceId, a => (a.HostType, a.HostId));
        var tracks = appearances.Where(a => a.FaceId == mainId && !string.IsNullOrEmpty(a.GroupKey)
                && !string.IsNullOrEmpty(a.SourceRunId) && a.Payload?.RootElement.ValueKind == JsonValueKind.Object)
            .GroupBy(a => (a.SourceRunId, a.GroupKey, Asset: Text(a.Payload!, "assetId")))
            .Where(g => g.Count() == 1 && !string.IsNullOrWhiteSpace(g.Key.Asset)
                && Text(g.First().Payload!, "refKey") == main!.FaceKey
                && Text(g.First().Payload!, "runId") == g.Key.SourceRunId
                && Text(g.First().Payload!, "trackKey") == g.Key.GroupKey)
            .ToDictionary(g => g.Key, g => (g.First().HostType, g.First().HostId));
        var samples = mainId == null ? [] : await db.Set<Embedding>().AsNoTracking()
            .Where(e => e.HostType == EmbeddingHostType.Face && e.HostId == mainId && e.SourceKey == FaceSourceKey
                && e.Modality == EmbeddingModality.Face && e.KindFamily == "face.v1" && e.Kind == "face.embed.v1"
                && e.Dim == 512 && !e.IsSemantic).ToListAsync(ct);
        // Merges move FaceId but leave the original appearance payload intact. Even repaired
        // samples must agree with the original identity, analysis run, track and asset above.
        var originals = samples.Where(e => e.Meta?.RootElement.ValueKind == JsonValueKind.Object
                && Text(e.Meta, "hostRefKey") == main!.FaceKey
                && AiFaceAnchorRebuildService.ReadNorm(e.Meta) >= settings.AnchorMinimumEmbeddingNorm)
            .GroupBy(e => (e.SourceRunId, GroupKey: Text(e.Meta!, "trackKey"), Asset: Text(e.Meta!, "assetId")))
            .Where(g => g.Count() == 1 && tracks.ContainsKey(g.Key))
            .Select(g => (Host: tracks[g.Key], g.Key.Asset, Vector: g.First().Vector.ToArray())).ToArray();
        var context = new AiFaceReconciliationContext(exclusions, CurrentAssetId: null,
            AiFaceLinkedPerformers.FromLinks(ids.Keys.Select(key => new KeyValuePair<string, int>(key, performerId))));

        List<ReviewPair> rows = [];
        foreach (var (key, id) in ids.Where(p => held.Contains(p.Key)))
        {
            var reason = "missing";
            var files = 0;
            if (exclusions.Excludes(key, main?.FaceKey))
                reason = "separated";
            else if (main is { Anchors.Count: > 0 } && identities.TryGetValue(key, out var face) && face.Anchors.Count > 0 && hosts.Contains(id))
            {
                var current = face.Anchors.Select(a => main.Anchors.Max(m => Cosine(a.Vector, m.Vector))).ToArray();
                var pairScore = Math.Max(AiFaceIdentityReconciler.ScoreIdentityPair(face, main),
                    AiFaceIdentityReconciler.ScoreIdentityPair(main, face));
                var shared = hosts[id].ToHashSet();
                var supporting = originals.Where(s => !shared.Contains(s.Host)
                    && !face.AssetIds.Contains(s.Asset!, StringComparer.OrdinalIgnoreCase)
                    && Passes(face.Anchors.Select(a => Cosine(a.Vector, s.Vector)).ToArray()));
                files = supporting.DistinctBy(s => s.Asset, StringComparer.OrdinalIgnoreCase).DistinctBy(s => s.Host).Count();
                reason = AiFaceIdentityReconciler.ChooseMergeTarget(face, main, context) != main ? "direction"
                    : !Passes(current) || pairScore < settings.LinkedPerformerConsolidationSimilarityThreshold ? "weak"
                    : files < 2 ? "insufficient" : "ready";
            }
            rows.Add(new ReviewPair(key, main?.FaceKey, new HeldFace(id, mainId, reason, files)));
        }
        return rows;

        bool Passes(double[] scores) => scores.Count(s => s >= settings.LinkedPerformerResemblanceThreshold) * 2 > scores.Length
            && scores.Max() >= settings.LinkedPerformerConsolidationSimilarityThreshold;

        static string? Text(JsonDocument doc, string key) =>
            doc.RootElement.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }
}
