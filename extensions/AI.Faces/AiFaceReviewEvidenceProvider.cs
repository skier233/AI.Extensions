using System.Text.Json;
using Cove.Core.Entities;
using Cove.Core.Interfaces;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

/// <summary>On-demand, read-only grouping. Never use a preview or a candidate as a new anchor.</summary>
internal sealed class AiFaceReviewEvidenceProvider(IServiceScopeFactory scopes) : IFaceReviewEvidenceProvider
{
    /// <summary>Rival vectors per read: about 8 MiB of raw 512-float vectors, excluding other buffers.</summary>
    internal const int RivalPageSize = 4096;

    public async Task<IReadOnlyDictionary<int, FaceReviewSupport>> CompareAsync(
        int performerId, int reviewerId, IReadOnlyCollection<int> candidateIds, CancellationToken cancellationToken)
    {
        await using var scope = scopes.CreateAsyncScope();
        var services = scope.ServiceProvider;
        var settings = await services.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(cancellationToken);
        var doubtful = await services.GetRequiredService<AiFaceDoubtfulLinkStore>().LoadAsync(performerId, cancellationToken);
        var splits = await services.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync(cancellationToken);
        return await CompareAsync(services.GetRequiredService<DbContext>(), performerId, reviewerId, candidateIds,
            settings.AnchorMinimumEmbeddingNorm, doubtful, splits, cancellationToken, limitedOnly: null);
    }

    internal static async Task<Dictionary<int, FaceReviewSupport>> CompareAsync(
        DbContext db, int performerId, int reviewerId, IReadOnlyCollection<int> candidateIds, double minimumNorm,
        IReadOnlySet<string> doubtful, AiFaceIdentityExclusions splits, CancellationToken ct, bool? limitedOnly = false)
    {
        var visible = db.Set<Face>().AsNoTracking().Where(f => !f.Ignored && f.MergedIntoFaceId == null);
        var decisions = db.Set<FaceSuggestionDecision>().Where(d => d.UserId == reviewerId);
        var ids = candidateIds.ToArray();
        // Keep the caller's authorization filters. A saved suggestion, media tag or batch link
        // alone cannot supply positive evidence. Only accepted decisions on still-linked faces can.
        var linked = await db.Set<Face>().AsNoTracking()
            .Where(f => !f.Ignored && f.PerformerId == performerId && f.PrimarySourceKey != null
                && decisions.Any(d => d.FaceId == f.Id && d.PerformerId == performerId && d.Decision == FaceSuggestionDecisionValues.Accept)
                && !decisions.Any(d => d.FaceId == f.Id && d.PerformerId == performerId && d.Decision == FaceSuggestionDecisionValues.Reject))
            .Select(f => new { f.Id, f.PrimarySourceKey, f.MergedIntoFaceId }).ToListAsync(ct);
        var active = await visible.Where(f => f.PerformerId == performerId)
            .Select(f => new { f.Id, f.PrimarySourceKey }).ToListAsync(ct);
        var anchors = active.Where(f => f.PrimarySourceKey != null && !doubtful.Contains(f.PrimarySourceKey))
            .Select(f => f.Id).ToHashSet();
        // Merges move vectors, but the original identity key remains in their metadata. Only
        // accept vectors whose original face was itself accepted for this performer.
        var origins = linked.Where(f => anchors.Contains(f.MergedIntoFaceId ?? f.Id) && !doubtful.Contains(f.PrimarySourceKey!))
            .Select(f => (Host: f.MergedIntoFaceId ?? f.Id, Key: f.PrimarySourceKey!)).ToHashSet();
        if (origins.Count == 0)
            return [];

        var candidates = await visible.Where(f => ids.Contains(f.Id) && f.PerformerId == null && f.PrimarySourceKey != null
                && f.TopSuggestionLocalPerformerId == performerId && f.TopSuggestionPerformerId != null
                && !decisions.Any(d => d.FaceId == f.Id && d.Decision == FaceSuggestionDecisionValues.Reject))
            .Select(f => new { f.Id, f.PrimarySourceKey }).ToListAsync(ct);
        var separated = splits.Pairs.SelectMany(pair => new[] { pair.LeftFaceKey, pair.RightFaceKey })
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        var eligible = candidates.Where(f => !separated.Contains(f.PrimarySourceKey!) && !doubtful.Contains(f.PrimarySourceKey!))
            .Select(f => f.Id).ToHashSet();
        if (eligible.Count == 0)
            return [];

        // A shared host can be a group shot. Other suggestions outside the current page, filters
        // and batch must still count, so narrowing the selection cannot weaken this guard.
        var hosts = await visible.Where(f => f.PerformerId == performerId
                || (f.PerformerId == null && f.TopSuggestionLocalPerformerId == performerId))
            .SelectMany(f => f.Appearances.Select(a => new { a.FaceId, a.HostType, a.HostId }))
            .ToListAsync(ct);
        var shared = hosts.GroupBy(h => (h.HostType, h.HostId))
            .Where(group => group.Select(h => h.FaceId).Distinct().Skip(1).Any())
            .SelectMany(group => group.Select(h => h.FaceId)).ToHashSet();

        var wanted = origins.Select(pair => pair.Host).Concat(eligible).Distinct().ToArray();
        var tracks = new HashSet<(int FaceId, string? Run, string Asset, string Track)>();
        await foreach (var a in db.Set<FaceAppearance>().AsNoTracking().Where(a => wanted.Contains(a.FaceId))
            .Select(a => new { a.FaceId, a.SourceRunId, a.SourceKey, a.Payload }).AsAsyncEnumerable().WithCancellation(ct))
        {
            if (a.SourceKey != "ext:ai.faces" || Text(a.Payload, "assetId") is not { } asset || Text(a.Payload, "trackKey") is not { } track
                || !tracks.Add((a.FaceId, a.SourceRunId, asset, track)))
                eligible.Remove(a.FaceId);
        }

        var vectors = db.Set<Embedding>().AsNoTracking()
            .Where(e => e.HostType == EmbeddingHostType.Face && e.Modality == EmbeddingModality.Face);
        var samples = new List<ReviewSample>();
        var observations = new Dictionary<int, List<ReviewSample>>();
        foreach (var e in await vectors.Where(e => wanted.Contains(e.HostId)).ToListAsync(ct))
        {
            var asset = Text(e.Meta, "assetId");
            var track = Text(e.Meta, "trackKey");
            var norm = AiFaceAnchorRebuildService.ReadNorm(e.Meta);
            if (asset == null || track == null || !tracks.Contains((e.HostId, e.SourceRunId, asset, track))
                || !double.IsFinite(norm) || norm < minimumNorm || Normalize(e, asset) is not { } sample)
            {
                eligible.Remove(e.HostId);
                continue;
            }

            if (anchors.Contains(e.HostId))
            {
                if (Text(e.Meta, "hostRefKey") is { } key && origins.Contains((e.HostId, key)))
                    samples.Add(sample);
            }
            else if (eligible.Contains(e.HostId))
            {
                tracks.Remove((e.HostId, e.SourceRunId, asset, track));
                if (!observations.TryGetValue(e.HostId, out var list))
                    observations[e.HostId] = list = [];
                list.Add(sample);
            }
        }

        // A face with even one appearance lacking comparable evidence stays in ordinary review.
        eligible.ExceptWith(tracks.Select(t => t.FaceId));
        var pending = new Dictionary<int, AiFaceReviewScoring.Comparison>();
        foreach (var (id, face) in observations)
        {
            if (eligible.Contains(id) && AiFaceReviewScoring.Screen(face, samples, shared.Contains(id), ct, limitedOnly) is { } match)
                pending[id] = match;
        }

        // Use bounded reads even when EF buffers query results for retries. No rival is an
        // anchor, and the strongest competitor can disqualify even a very close resemblance. This reads every
        // other linked performer's vectors, so it runs once for every candidate, and each candidate's check is
        // its own (Consider touches only that comparison), so a page is compared across cores.
        var otherIds = visible.Where(f => f.PerformerId != null && f.PerformerId != performerId
            && db.Set<Performer>().Any(p => p.Id == f.PerformerId)).Select(f => f.Id);
        // Rival metadata includes media paths and track details we never use. Filter the
        // model in SQL and fetch only the vector and paging key, even for large libraries.
        var rivals = vectors.Where(e => otherIds.Contains(e.HostId) && e.SourceKey == "ext:ai.faces"
            && e.Kind == "face.embed.v1" && e.KindFamily == "face.v1" && !e.IsSemantic && e.Dim == 512);
        var lastId = 0;
        while (pending.Count > 0)
        {
            var page = await rivals.Where(e => e.Id > lastId)
                .OrderBy(e => e.Id).Take(RivalPageSize).Select(e => new { e.Id, e.Vector }).ToListAsync(ct);
            var pageRivals = page.Select(e => Normalize(e.Vector, "")).OfType<ReviewSample>().ToArray();
            var lost = new System.Collections.Concurrent.ConcurrentBag<int>();
            Parallel.ForEach(pending, new ParallelOptions { CancellationToken = ct }, pair =>
            {
                foreach (var rival in pageRivals)
                {
                    // Parallel.ForEach checks only between candidates, and one page is many comparisons.
                    ct.ThrowIfCancellationRequested();
                    if (!pair.Value.Consider(rival))
                    {
                        lost.Add(pair.Key);
                        return;
                    }
                }
            });
            foreach (var id in lost)
                pending.Remove(id);
            if (page.Count < RivalPageSize)
                break;
            lastId = page[^1].Id;
        }

        return pending.Where(pair => pair.Value.Result != null).ToDictionary(pair => pair.Key, pair => pair.Value.Result!);
    }

    private static string? Text(JsonDocument? json, string key)
        => json?.RootElement is { ValueKind: JsonValueKind.Object } meta && meta.TryGetProperty(key, out var value)
            && value.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(value.GetString()) ? value.GetString() : null;

    private static ReviewSample? Normalize(Embedding e, string asset)
    {
        if (e.SourceKey != "ext:ai.faces" || e.Kind != "face.embed.v1" || e.KindFamily != "face.v1" || e.IsSemantic)
            return null;

        return e.Dim == 512 ? Normalize(e.Vector, asset) : null;
    }

    private static ReviewSample? Normalize(Pgvector.Vector value, string asset)
    {
        var vector = value.ToArray();
        if (vector.Length != 512)
            return null;
        var length = MathF.Sqrt(vector.Sum(x => x * x));
        if (!float.IsFinite(length) || length <= 0)
            return null;
        for (var i = 0; i < vector.Length; i++)
            vector[i] /= length;
        return new ReviewSample(asset, vector);
    }
}
