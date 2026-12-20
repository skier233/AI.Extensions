using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed record AiFacePersistedFaceMergeResult(
    int MergedPersistedFaceCount,
    IReadOnlyList<int> RelinkedTargetFaceIds,
    IReadOnlyList<int> AffectedFaceIds,
    IReadOnlyList<(FaceAppearanceHostType HostType, int HostId)> HostsToReconcile)
{
    public static readonly AiFacePersistedFaceMergeResult Empty = new(0, [], [], []);

    /// <summary>What each merge moved, to be kept once the merge is saved so it can be undone.</summary>
    public IReadOnlyList<AiFaceMergeRecord> Records { get; init; } = [];
}

/// <summary>
/// Applies extension-state identity merges to already-persisted Cove face rows: re-points
/// appearances, detections, segments, and embeddings from each duplicate face to its merge target and
/// stamps the duplicate with <c>MergedIntoFaceId</c>. Shared by the reference backfill (pack import)
/// and the per-asset persistence path, so merges decided during normal runs no longer leave orphaned
/// duplicate face rows behind. All updates go through tracked entities; the caller owns
/// <c>SaveChangesAsync</c>, and then calls <see cref="CompleteAsync"/> so the performers Cove tagged
/// on videos and images for the merged faces follow the faces they were merged into, and so what each
/// merge moved is kept for undoing it.
/// </summary>
internal static class AiFacePersistedFaceMerger
{
    public static async Task<AiFacePersistedFaceMergeResult> ApplyAsync(
        IFaceRepository faceRepo,
        IEmbeddingRepository embeddingRepo,
        IDetectionRepository detectionRepo,
        ISegmentRepository segmentRepo,
        string faceSourceKey,
        IReadOnlyDictionary<string, string> mergedFaceKeyMap,
        CancellationToken ct,
        DbContext? db = null,
        string cause = "Merged by AI Faces",
        (int Source, int Target, int Performer)? confirmed = null)
    {
        if (mergedFaceKeyMap.Count == 0)
        {
            return AiFacePersistedFaceMergeResult.Empty;
        }

        var faceKeys = mergedFaceKeyMap.Keys
            .Concat(mergedFaceKeyMap.Values)
            .Where(static key => !string.IsNullOrWhiteSpace(key))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (faceKeys.Length == 0)
        {
            return AiFacePersistedFaceMergeResult.Empty;
        }

        var faces = await faceRepo.FindFacesAsync(new FaceFilter { PrimarySourceKeys = faceKeys }, tracking: true, ct);
        var facesByKey = faces
            .Where(static face => !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
            .GroupBy(static face => face.PrimarySourceKey!, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(static group => group.Key, static group => group.First(), StringComparer.OrdinalIgnoreCase);

        var mergeOperations = mergedFaceKeyMap
            .Select(entry => new
            {
                Duplicate = facesByKey.GetValueOrDefault(entry.Key),
                Target = facesByKey.GetValueOrDefault(entry.Value),
            })
            .Where(entry => entry.Duplicate is not null
                && entry.Target is not null
                && (confirmed is not { } pair || (entry.Duplicate.Id == pair.Source && entry.Target.Id == pair.Target
                    && entry.Duplicate.PerformerId == pair.Performer && entry.Target.PerformerId == pair.Performer
                    && !entry.Duplicate.Ignored && !entry.Target.Ignored))
                && entry.Duplicate.Id != entry.Target.Id
                && !entry.Duplicate.MergedIntoFaceId.HasValue
                && !entry.Target.MergedIntoFaceId.HasValue
                // Last line of defence, whatever decided the merge: two faces the user linked to different performers
                // are different people. The check reads the links as they are now, so it also catches a link that
                // changed after the merge was decided.
                && !LinkedToDifferentPerformers(entry.Duplicate, entry.Target))
            .ToArray();
        if (mergeOperations.Length == 0)
        {
            return AiFacePersistedFaceMergeResult.Empty;
        }

        var duplicateFaceIds = mergeOperations.Select(static entry => entry.Duplicate!.Id).Distinct().ToArray();
        var targetFaceIdByDuplicateFaceId = mergeOperations
            .ToDictionary(static entry => entry.Duplicate!.Id, static entry => entry.Target!.Id);

        // Cove records which face put a performer on a video or image. Once a linked face's appearances move to
        // another face, that record names a face that is no longer there, and unlinking or relinking the target
        // would leave the performer behind. So wherever the face that ends up holding the appearances is linked,
        // the hosts of everything merged into it are reconciled afterwards: those of a linked face, and those of
        // an unlinked one that now belongs to a linked face. A target that takes over a duplicate's link has
        // all of its own hosts reconciled too.
        var linkGainingTargetIds = mergeOperations
            .Where(static entry => entry.Duplicate!.PerformerId.HasValue && !entry.Target!.PerformerId.HasValue)
            .Select(static entry => entry.Target!.Id)
            .ToHashSet();
        var reconcileFaceIds = mergeOperations
            .Where(entry => entry.Duplicate!.PerformerId.HasValue
                || entry.Target!.PerformerId.HasValue
                || linkGainingTargetIds.Contains(entry.Target!.Id))
            .Select(static entry => entry.Duplicate!.Id)
            .Concat(linkGainingTargetIds)
            .Distinct()
            .ToArray();
        var hostsToReconcile = reconcileFaceIds.Length == 0
            ? []
            : (await faceRepo.FindAppearancesAsync(new FaceAppearanceFilter { FaceIds = reconcileFaceIds }, ct))
                .Select(static appearance => (appearance.HostType, appearance.HostId))
                .Distinct()
                .ToArray();

        // Before anything moves, note which rows each duplicate has: after the move they are the target's
        // and nothing tells them from its own.
        var records = db is null
            ? []
            : await BuildRecordsAsync(db, faceSourceKey, mergeOperations.Select(static entry => (entry.Duplicate!, entry.Target!)).ToArray(), cause, ct);

        // Re-point every evidence row from the duplicates to their targets, grouped so each distinct
        // target gets one tracked bulk update per row kind.
        foreach (var group in targetFaceIdByDuplicateFaceId.GroupBy(static pair => pair.Value))
        {
            var sourceFaceIds = group.Select(static pair => pair.Key).ToArray();
            var sourceRefIds = sourceFaceIds.Select(static id => (long)id).ToArray();
            await faceRepo.UpdateAppearanceFaceIdAsync(faceSourceKey, sourceFaceIds, group.Key, ct);
            await embeddingRepo.UpdateHostIdAsync(EmbeddingHostType.Face, faceSourceKey, sourceFaceIds, group.Key, ct);
            await detectionRepo.UpdateRefIdAsync(faceSourceKey, "face", sourceRefIds, group.Key, ct);
            await segmentRepo.UpdateRefIdAsync(faceSourceKey, sourceRefIds, group.Key, ct);
        }

        var relinkedTargetFaceIds = new List<int>();
        var mergedPersistedFaces = 0;
        var linkGivingFaceIds = new HashSet<int>();
        foreach (var operation in mergeOperations)
        {
            var duplicate = operation.Duplicate!;
            var target = operation.Target!;

            if (duplicate.PerformerId.HasValue && !target.PerformerId.HasValue)
            {
                target.PerformerId = duplicate.PerformerId;
                relinkedTargetFaceIds.Add(target.Id);
                linkGivingFaceIds.Add(duplicate.Id);
            }

            if (ShouldRefreshTargetLabel(target, duplicate))
            {
                target.Label = duplicate.Label;
            }

            if (duplicate.MergedIntoFaceId != target.Id)
            {
                duplicate.MergedIntoFaceId = target.Id;
                mergedPersistedFaces++;
            }
        }

        var affectedFaceIds = duplicateFaceIds
            .Concat(targetFaceIdByDuplicateFaceId.Values)
            .Distinct()
            .ToArray();
        // Only the one face whose link the target actually took over says so in its record: undoing the merge
        // of another face linked to the same performer must leave the target's link alone.
        records = [.. records.Select(record => linkGivingFaceIds.Contains(record.MergedFaceId) ? record : record with { TargetGainedPerformerId = null })];
        return new AiFacePersistedFaceMergeResult(mergedPersistedFaces, relinkedTargetFaceIds, affectedFaceIds, hostsToReconcile) { Records = records };
    }

    /// <summary>
    /// Finishes a saved merge: keeps the record of what it moved, and brings Cove's performer tags in line.
    /// The caller saves afterwards. The merge is already saved, so neither step stops for a cancelled
    /// request or job, and a record that cannot be kept (the merge then cannot be undone) does not stop the tags.
    /// </summary>
    public static async Task CompleteAsync(IServiceProvider services, AiFacePersistedFaceMergeResult? mergeResult)
    {
        if (mergeResult is null)
        {
            return;
        }

        if (services.GetService<AiFaceMergeRecordStore>() is { } recordStore)
        {
            foreach (var record in mergeResult.Records)
            {
                try
                {
                    await recordStore.SaveAsync(record, CancellationToken.None);
                }
                catch (Exception)
                {
                    // Without its record this merge cannot be undone; everything else about it stands.
                }
            }
        }

        await ReconcileHostsAsync(services.GetService<IFacePerformerPropagationService>(), mergeResult, CancellationToken.None);
    }

    private static async Task<IReadOnlyList<AiFaceMergeRecord>> BuildRecordsAsync(
        DbContext db,
        string faceSourceKey,
        IReadOnlyList<(Face Duplicate, Face Target)> operations,
        string cause,
        CancellationToken ct)
    {
        var duplicateIds = operations.Select(static operation => operation.Duplicate.Id).Distinct().ToArray();
        var duplicateRefIds = duplicateIds.Select(static id => (long)id).ToArray();
        // The same rows the move below re-points, whoever may read them.
        var appearances = await db.Set<FaceAppearance>().IgnoreQueryFilters().AsNoTracking()
            .Where(row => row.SourceKey == faceSourceKey && duplicateIds.Contains(row.FaceId))
            .Select(row => new { row.Id, FaceId = (long)row.FaceId }).ToListAsync(ct);
        var detections = await db.Set<Detection>().IgnoreQueryFilters().AsNoTracking()
            .Where(row => row.SourceKey == faceSourceKey && row.RefKind == "face" && row.RefId.HasValue && duplicateRefIds.Contains(row.RefId!.Value))
            .Select(row => new { row.Id, FaceId = row.RefId!.Value }).ToListAsync(ct);
        var segments = await db.Set<Segment>().IgnoreQueryFilters().AsNoTracking()
            .Where(row => row.SourceKey == faceSourceKey && row.RefId.HasValue && duplicateRefIds.Contains(row.RefId!.Value))
            .Select(row => new { row.Id, FaceId = row.RefId!.Value }).ToListAsync(ct);
        var embeddings = await db.Set<Embedding>().IgnoreQueryFilters().AsNoTracking()
            .Where(row => row.HostType == EmbeddingHostType.Face && row.SourceKey == faceSourceKey && duplicateIds.Contains(row.HostId))
            .Select(row => new { row.Id, FaceId = (long)row.HostId }).ToListAsync(ct);

        var mergedAt = DateTime.UtcNow;
        return operations
            .GroupBy(static operation => operation.Duplicate.Id)
            .Select(static group => group.First())
            .Select(operation => new AiFaceMergeRecord(
                operation.Duplicate.Id,
                operation.Target.Id,
                operation.Duplicate.PrimarySourceKey ?? string.Empty,
                operation.Target.PrimarySourceKey ?? string.Empty,
                [.. appearances.Where(row => row.FaceId == operation.Duplicate.Id).Select(static row => row.Id)],
                [.. detections.Where(row => row.FaceId == operation.Duplicate.Id).Select(static row => row.Id)],
                [.. segments.Where(row => row.FaceId == operation.Duplicate.Id).Select(static row => row.Id)],
                [.. embeddings.Where(row => row.FaceId == operation.Duplicate.Id).Select(static row => row.Id)],
                operation.Duplicate.PerformerId,
                mergedAt,
                cause))
            .ToArray();
    }

    /// <summary>
    /// Brings the performers Cove tagged on videos and images in line with the faces as they are after a
    /// saved merge. The caller saves afterwards. Does nothing when Cove offers no propagation service.
    /// </summary>
    private static async Task ReconcileHostsAsync(
        IFacePerformerPropagationService? propagation,
        AiFacePersistedFaceMergeResult? mergeResult,
        CancellationToken ct)
    {
        if (propagation is null || mergeResult is null)
        {
            return;
        }

        foreach (var (hostType, hostId) in mergeResult.HostsToReconcile)
        {
            await propagation.ReconcileHostAsync(hostType, hostId, ct);
        }
    }

    private static bool LinkedToDifferentPerformers(Face duplicate, Face target)
        => duplicate.PerformerId.HasValue && target.PerformerId.HasValue && duplicate.PerformerId != target.PerformerId;

    private static bool ShouldRefreshTargetLabel(Face target, Face duplicate)
        => !string.IsNullOrWhiteSpace(duplicate.Label)
           && (string.IsNullOrWhiteSpace(target.Label)
               || string.Equals(target.Label, target.PrimarySourceKey, StringComparison.OrdinalIgnoreCase));
}
