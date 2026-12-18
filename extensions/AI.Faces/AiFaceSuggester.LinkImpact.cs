using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;

namespace AI.Faces;

// Which stored suggestions a link change can change. A link never changes what any face's snapshot search
// finds; it changes which performer some of the found faces belong to. So:
//
// - Only faces whose search finds a changed face are affected. Similarity is symmetric, so those are the faces
//   the changed face's own search finds (its neighbours), and only they are looked at.
// - Gaining a performer can only raise that performer's score. A neighbour is re-scored only if the highest
//   score the performer could now reach for it beats its stored suggestion: the local score with every input
//   at its best given the neighbour's closest similarity to any of the performer's snapshots, plus the largest
//   boost its own videos' and images' tags could add.
// - Losing a performer can only lower that performer's score, which matters only where it is the stored top.
// - On the videos and images of a changed face, a tag of the performer is explained (or no longer explained)
//   by the face, which changes the tag evidence other faces there get for that performer.
internal sealed partial class AiFaceSuggester
{
    // The largest amount ApplyVideoEvidenceBoost adds to a local suggestion.
    private const float MaxTagBoost = 17f;

    internal async Task<IReadOnlyCollection<int>> FindFacesToRescoreAsync(IReadOnlyCollection<FaceLinkChange> changes, CancellationToken cancellationToken)
    {
        var changed = changes.Where(static change => change.FaceId > 0 && change.OldPerformerId != change.NewPerformerId)
            .GroupBy(static change => change.FaceId)
            // A face changed twice in one request: from its first old performer to its last new one.
            .Select(static group => new FaceLinkChange(group.Key, group.First().OldPerformerId, group.Last().NewPerformerId))
            .Where(static change => change.OldPerformerId != change.NewPerformerId)
            .ToArray();
        if (changed.Length == 0)
            return [];

        var changedIds = changed.Select(static change => change.FaceId).ToArray();
        var changedFaces = await db.Set<Face>().AsNoTracking().Where(face => changedIds.Contains(face.Id)).ToListAsync(cancellationToken);
        var neighboursByChanged = await FindLocalMatchesAsync(changedFaces, cancellationToken);
        var neighbourIds = neighboursByChanged.Values.SelectMany(static hits => hits).Select(static hit => hit.FaceId).ToHashSet();

        var changedHosts = await db.Set<FaceAppearance>().AsNoTracking()
            .Where(appearance => changedIds.Contains(appearance.FaceId))
            .Select(appearance => new { appearance.FaceId, appearance.HostType, appearance.HostId })
            .ToListAsync(cancellationToken);
        var hostKeys = changedHosts.Select(static host => (host.HostType, host.HostId)).Distinct().ToArray();
        var videoHosts = hostKeys.Where(static key => key.HostType == FaceAppearanceHostType.Video).Select(static key => key.HostId).ToArray();
        var imageHosts = hostKeys.Where(static key => key.HostType == FaceAppearanceHostType.Image).Select(static key => key.HostId).ToArray();
        var coStars = hostKeys.Length == 0 ? [] : await db.Set<FaceAppearance>().AsNoTracking()
            .Where(appearance => (appearance.HostType == FaceAppearanceHostType.Video && videoHosts.Contains(appearance.HostId))
                || (appearance.HostType == FaceAppearanceHostType.Image && imageHosts.Contains(appearance.HostId)))
            .Select(appearance => new { appearance.FaceId, appearance.HostType, appearance.HostId })
            .ToListAsync(cancellationToken);

        var candidateIds = neighbourIds.Concat(coStars.Select(static row => row.FaceId)).Except(changedIds).Distinct().ToArray();
        if (candidateIds.Length == 0)
            return [];
        var stored = await db.Set<Face>().AsNoTracking()
            .Where(face => candidateIds.Contains(face.Id) && face.PerformerId == null && face.MergedIntoFaceId == null && face.TopSuggestionComputedAt != null)
            .Select(face => new { face.Id, face.PrimarySourceKey, face.TopSuggestionLocalPerformerId, face.TopSuggestionConfidence })
            .ToDictionaryAsync(static face => face.Id, cancellationToken);

        var rescore = new HashSet<int>();

        // Tag evidence on the changed faces' own videos and images.
        var changeByFace = changed.ToDictionary(static change => change.FaceId);
        var hostsOfChanged = changedHosts.GroupBy(static host => (host.HostType, host.HostId))
            .ToDictionary(static group => group.Key, static group => group.Select(static host => host.FaceId).ToArray());
        foreach (var row in coStars)
        {
            if (!stored.TryGetValue(row.FaceId, out var face) || face.TopSuggestionLocalPerformerId is not { } top)
                continue;
            if (hostsOfChanged[(row.HostType, row.HostId)].Any(faceId =>
                    changeByFace[faceId].OldPerformerId == top || changeByFace[faceId].NewPerformerId == top))
                rescore.Add(row.FaceId);
        }

        // Losing a performer: neighbours whose stored top it is.
        foreach (var change in changed.Where(static change => change.OldPerformerId.HasValue))
        {
            foreach (var hit in neighboursByChanged.GetValueOrDefault(change.FaceId) ?? [])
            {
                if (stored.TryGetValue(hit.FaceId, out var face) && face.TopSuggestionLocalPerformerId == change.OldPerformerId)
                    rescore.Add(hit.FaceId);
            }
        }

        // Gaining a performer: neighbours the performer could now outrank their stored suggestion for.
        var gains = changed.Where(static change => change.NewPerformerId.HasValue)
            .SelectMany(change => (neighboursByChanged.GetValueOrDefault(change.FaceId) ?? [])
                .Where(hit => stored.ContainsKey(hit.FaceId) && !rescore.Contains(hit.FaceId))
                .Select(hit => (Performer: change.NewPerformerId!.Value, hit.FaceId)))
            .Distinct()
            .ToArray();
        if (gains.Length > 0)
        {
            var performerIds = gains.Select(static gain => gain.Performer).Distinct().ToArray();
            var gainFaceIds = gains.Select(static gain => gain.FaceId).Distinct().ToArray();
            var performerSnapshots = await LoadPerformerSnapshotsAsync(performerIds, cancellationToken);
            var querySnapshots = await LoadQuerySnapshotsAsync(gainFaceIds.ToDictionary(id => id, id => stored[id].PrimarySourceKey), cancellationToken);
            var tagged = await LoadTaggedAsync(gainFaceIds, performerIds, cancellationToken);
            foreach (var (performer, faceId) in gains)
            {
                if (!querySnapshots.TryGetValue(faceId, out var queries) || !performerSnapshots.TryGetValue(performer, out var snapshots))
                    continue;
                var ceiling = LocalScoreCeiling(BestSimilarity(queries, snapshots)) + (tagged.Contains((faceId, performer)) ? MaxTagBoost : 0f);
                if (MathF.Min(99f, ceiling) > (stored[faceId].TopSuggestionConfidence ?? 0f))
                    rescore.Add(faceId);
            }
        }

        return rescore;
    }

    // ComputeConfidence with the face-count and observation weights at their maximum and the mean of the best
    // matches equal to the best one: no set of matches with this best similarity scores higher.
    internal static float LocalScoreCeiling(float bestSimilarity)
        => Calibrate(Math.Clamp((bestSimilarity * 0.85f) + 0.15f, 0f, 1f) * 100f, LocalCalibration);

    private static float BestSimilarity(float[][] queries, float[][] snapshots)
    {
        var best = 0f;
        foreach (var query in queries)
        {
            foreach (var snapshot in snapshots)
            {
                if (snapshot.Length != query.Length)
                    continue;
                best = MathF.Max(best, Cosine(query, snapshot));
            }
        }

        return Math.Clamp(best, 0f, 1f);
    }

    private static float Cosine(float[] left, float[] right)
    {
        double dot = 0, leftNorm = 0, rightNorm = 0;
        for (var index = 0; index < left.Length; index++)
        {
            dot += left[index] * right[index];
            leftNorm += left[index] * left[index];
            rightNorm += right[index] * right[index];
        }

        return leftNorm <= 0 || rightNorm <= 0 ? 0f : (float)(dot / Math.Sqrt(leftNorm * rightNorm));
    }

    // Every snapshot of every face linked to each performer (as saved by now), keyed by performer.
    private async Task<Dictionary<int, float[][]>> LoadPerformerSnapshotsAsync(IReadOnlyCollection<int> performerIds, CancellationToken cancellationToken)
    {
        var rows = await db.Set<Face>().AsNoTracking()
            .Where(face => face.PerformerId != null && performerIds.Contains(face.PerformerId.Value) && face.PrimarySourceKey != null)
            .Join(db.Set<ExtAiFacesIdentityEntity>().AsNoTracking(), static face => face.PrimarySourceKey, static identity => identity.FaceKey,
                static (face, identity) => new { PerformerId = face.PerformerId!.Value, identity.Id })
            .Join(db.Set<ExtAiFacesIdentityAnchorEntity>().AsNoTracking(), static row => row.Id, static anchor => anchor.IdentityId,
                static (row, anchor) => new { row.PerformerId, anchor.Vector })
            .ToListAsync(cancellationToken);
        return rows.GroupBy(static row => row.PerformerId)
            .ToDictionary(static group => group.Key, static group => group.Select(static row => row.Vector.ToArray()).ToArray());
    }

    // The snapshots each face searches with (FindLocalMatchesAsync's queries).
    private async Task<Dictionary<int, float[][]>> LoadQuerySnapshotsAsync(IReadOnlyDictionary<int, string?> keyByFace, CancellationToken cancellationToken)
    {
        var keys = keyByFace.Values.Where(static key => !string.IsNullOrWhiteSpace(key)).Select(static key => key!).Distinct().ToArray();
        var identities = await db.Set<ExtAiFacesIdentityEntity>().AsNoTracking()
            .Where(identity => keys.Contains(identity.FaceKey))
            .Select(identity => new { identity.Id, identity.FaceKey })
            .ToListAsync(cancellationToken);
        var identityIds = identities.Select(static identity => identity.Id).ToArray();
        var snapshots = (await db.Set<ExtAiFacesIdentityAnchorEntity>().AsNoTracking()
                .Where(anchor => identityIds.Contains(anchor.IdentityId))
                .Select(anchor => new { anchor.Id, anchor.IdentityId, anchor.Vector })
                .ToListAsync(cancellationToken))
            .GroupBy(static anchor => anchor.IdentityId)
            .ToDictionary(static group => group.Key, static group => group.OrderBy(static anchor => anchor.Id)
                .Take(SnapshotQueryCount).Select(static anchor => anchor.Vector.ToArray()).ToArray());
        var identityByKey = identities.GroupBy(static identity => identity.FaceKey, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.First().Id, StringComparer.Ordinal);
        var result = new Dictionary<int, float[][]>();
        foreach (var (faceId, key) in keyByFace)
        {
            if (key is not null && identityByKey.TryGetValue(key, out var identityId) && snapshots.TryGetValue(identityId, out var queries))
                result[faceId] = queries;
        }

        return result;
    }

    // (face, performer) pairs where the performer is tagged on a video or image the face appears on.
    private async Task<HashSet<(int FaceId, int PerformerId)>> LoadTaggedAsync(IReadOnlyCollection<int> faceIds, IReadOnlyCollection<int> performerIds, CancellationToken cancellationToken)
    {
        var appearances = db.Set<FaceAppearance>().AsNoTracking().Where(appearance => faceIds.Contains(appearance.FaceId));
        var videos = await appearances.Where(static appearance => appearance.HostType == FaceAppearanceHostType.Video)
            .Join(db.Set<VideoPerformer>().AsNoTracking().Where(tag => performerIds.Contains(tag.PerformerId)),
                static appearance => appearance.HostId, static tag => tag.VideoId,
                static (appearance, tag) => new { appearance.FaceId, tag.PerformerId })
            .Distinct().ToListAsync(cancellationToken);
        var images = await appearances.Where(static appearance => appearance.HostType == FaceAppearanceHostType.Image)
            .Join(db.Set<ImagePerformer>().AsNoTracking().Where(tag => performerIds.Contains(tag.PerformerId)),
                static appearance => appearance.HostId, static tag => tag.ImageId,
                static (appearance, tag) => new { appearance.FaceId, tag.PerformerId })
            .Distinct().ToListAsync(cancellationToken);
        return videos.Concat(images).Select(static row => (row.FaceId, row.PerformerId)).ToHashSet();
    }
}
