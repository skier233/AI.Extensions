using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

/// <summary>
/// Undoes a merge AI Faces made, from the record of what the merge moved
/// (<see cref="AiFaceMergeRecordStore"/>): the rows named there that are still on the surviving face go
/// back to the merged face, which becomes a face of its own again.
///
/// The merged face's identity was folded into the survivor's when they merged and cannot be taken out
/// again as it was: the survivor gives up the snapshots that look more like the merged face's
/// appearances than its own, and the merged face is recognised by those and by its own track
/// embeddings. The two are recorded as different people, and where both are faces of one performer the
/// merged face is kept out of that performer's merges until it is linked again, so the next run or link
/// does not merge them straight back.
/// </summary>
internal sealed class AiFaceMergeUndoService(
    IServiceScopeFactory scopeFactory,
    AiFaceMergeRecordStore recordStore,
    AiFaceIdentityWorkGate? workGate = null,
    AiFaceIdentityExclusionStore? exclusionStore = null,
    AiFaceDoubtfulLinkStore? doubtfulLinkStore = null) : IFaceMergeUndoer
{
    private const string FaceSourceKey = "ext:ai.faces";

    public async Task KeepApartAsync(string sourceKey, string targetKey, CancellationToken cancellationToken = default)
    {
        if (exclusionStore is null || AiFaceIdentityExclusionPair.TryCreate(sourceKey, targetKey) is not { } pair)
        {
            return;
        }

        using var work = workGate is null ? null : await workGate.EnterMergeAsync(cancellationToken);
        await exclusionStore.AddAsync([pair], cancellationToken);
    }

    public async Task<IReadOnlyList<FaceMergeDescription>> DescribeAsync(
        IReadOnlyCollection<int> mergedFaceIds,
        CancellationToken cancellationToken = default)
    {
        if (mergedFaceIds.Count == 0)
        {
            return [];
        }

        await using var scope = scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var targets = await db.Set<Face>().IgnoreQueryFilters().AsNoTracking()
            .Where(face => mergedFaceIds.Contains(face.Id) && face.MergedIntoFaceId != null)
            .ToDictionaryAsync(static face => face.Id, static face => face.MergedIntoFaceId!.Value, cancellationToken);
        var descriptions = new List<FaceMergeDescription>();
        foreach (var (mergedFaceId, targetFaceId) in targets)
        {
            // A record for an earlier merge of the same face into another face says nothing about this one, and
            // a merge whose appearances were all written again by a later analysis has nothing left to give back.
            if (await recordStore.LoadAsync(mergedFaceId, cancellationToken) is { } record
                && record.TargetFaceId == targetFaceId
                && await HasSomethingToGiveBackAsync(db, record, cancellationToken))
            {
                descriptions.Add(new FaceMergeDescription(mergedFaceId, record.MergedAt, record.Cause));
            }
        }

        return descriptions;
    }

    private static async Task<bool> HasSomethingToGiveBackAsync(DbContext db, AiFaceMergeRecord record, CancellationToken ct)
        => record.AppearanceIds.Length == 0
           || await db.Set<FaceAppearance>().IgnoreQueryFilters().AsNoTracking()
               .AnyAsync(row => record.AppearanceIds.Contains(row.Id) && row.FaceId == record.TargetFaceId, ct);

    public async Task<FaceMergeUndoOutcome> TryUndoAsync(int mergedFaceId, int targetFaceId, CancellationToken cancellationToken = default)
    {
        var record = await recordStore.LoadAsync(mergedFaceId, cancellationToken);
        if (record is null || record.TargetFaceId != targetFaceId)
        {
            return FaceMergeUndoOutcome.NotHandled;
        }

        // Whoever asks, the whole face moves back: rows on media the caller may not read belong to it too.
        FaceMergeUndoOutcome outcome = FaceMergeUndoOutcome.NotHandled;
        await AiFacesTaskContext.RunWithoutCallerAsync(async () => outcome = await UndoAsync(record, cancellationToken));
        return outcome;
    }

    private async Task<FaceMergeUndoOutcome> UndoAsync(AiFaceMergeRecord record, CancellationToken ct)
    {
        // Alone, as a merge is: no AI run may be attaching appearances to either face meanwhile.
        using var work = workGate is null ? null : await workGate.EnterMergeAsync(ct);
        await using var scope = scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var merged = await db.Set<Face>().IgnoreQueryFilters().FirstOrDefaultAsync(face => face.Id == record.MergedFaceId, ct);
        var target = await db.Set<Face>().IgnoreQueryFilters().FirstOrDefaultAsync(face => face.Id == record.TargetFaceId, ct);
        if (merged is null || target is null || merged.MergedIntoFaceId != target.Id)
        {
            return FaceMergeUndoOutcome.Failure("The faces are no longer merged the way the record of this merge says.");
        }

        if (target.MergedIntoFaceId.HasValue)
        {
            return FaceMergeUndoOutcome.Failure("The face this one was merged into was itself merged since. Undo that merge first.");
        }

        if (!await HasSomethingToGiveBackAsync(db, record, ct))
        {
            return FaceMergeUndoOutcome.Failure("The videos and images this merge brought were analysed again since, so nothing of it is left on the face to give back.");
        }

        // Only rows still on the surviving face go back: one the user moved elsewhere since stays where they put it.
        long targetRefId = target.Id;
        var appearances = await db.Set<FaceAppearance>().IgnoreQueryFilters()
            .Where(row => record.AppearanceIds.Contains(row.Id) && row.FaceId == target.Id).ToListAsync(ct);
        var detections = await db.Set<Detection>().IgnoreQueryFilters()
            .Where(row => record.DetectionIds.Contains(row.Id) && row.RefKind == "face" && row.RefId == targetRefId).ToListAsync(ct);
        var segments = await db.Set<Segment>().IgnoreQueryFilters()
            .Where(row => record.SegmentIds.Contains(row.Id) && row.RefId == targetRefId).ToListAsync(ct);
        var embeddings = await db.Set<Embedding>().IgnoreQueryFilters()
            .Where(row => record.EmbeddingIds.Contains(row.Id) && row.HostType == EmbeddingHostType.Face && row.HostId == target.Id).ToListAsync(ct);

        // A target that had no link took over the merged face's. It gives it back unless it was changed since.
        var targetGivesLinkBack = record.TargetGainedPerformerId is int gainedPerformerId && target.PerformerId == gainedPerformerId;

        // What keeps the two apart is written before the faces are separated: an undo that is interrupted after
        // that must not leave them free to merge straight back. The doubtful list also keeps a restored face out of
        // merges with other fragments of the same performer.
        if (exclusionStore is not null && AiFaceIdentityExclusionPair.TryCreate(record.MergedFaceKey, record.TargetFaceKey) is { } pair)
        {
            await exclusionStore.AddAsync([pair], ct);
        }

        if (doubtfulLinkStore is not null
            && merged.PerformerId is int performerId
            && target.PerformerId == performerId
            && !targetGivesLinkBack
            && record.MergedFaceKey.Length > 0)
        {
            var doubtful = (await doubtfulLinkStore.LoadAsync(performerId, ct)).ToHashSet(StringComparer.Ordinal);
            if (doubtful.Add(record.MergedFaceKey))
            {
                await doubtfulLinkStore.SaveAsync(performerId, doubtful, ct);
            }
        }

        appearances.ForEach(row => row.FaceId = merged.Id);
        detections.ForEach(row => row.RefId = merged.Id);
        segments.ForEach(row => row.RefId = merged.Id);
        embeddings.ForEach(row => row.HostId = merged.Id);
        merged.MergedIntoFaceId = null;
        if (targetGivesLinkBack)
        {
            target.PerformerId = null;
        }

        await db.SaveChangesAsync(ct);

        // The faces are separate from here on, so the rest runs to the end whatever happens to the request, and
        // one step failing does not stop the others: each only brings something derived back in line.
        var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
        var failed = new List<string>();
        async Task StepAsync(string what, Func<Task> step)
        {
            try
            {
                await step();
            }
            catch (Exception)
            {
                failed.Add(what);
            }
        }

        await StepAsync("the faces' counts", async () =>
        {
            await AiFacesPersistenceService.RefreshFaceStatsAsync(
                faceRepo, scope.ServiceProvider.GetRequiredService<IDetectionRepository>(), [merged.Id, target.Id], CancellationToken.None);
            await faceRepo.SaveChangesAsync(CancellationToken.None);
        });

        // The performer tags Cove put on videos and images follow the faces as they are now: everything the
        // restored face appears on, and all of a target that gave its link back.
        if (scope.ServiceProvider.GetService<IFacePerformerPropagationService>() is { } propagation)
        {
            await StepAsync("the performers on their videos and images", async () =>
            {
                var faceIds = targetGivesLinkBack ? new[] { merged.Id, target.Id } : [merged.Id];
                var hosts = await db.Set<FaceAppearance>().IgnoreQueryFilters().AsNoTracking()
                    .Where(row => faceIds.Contains(row.FaceId))
                    .Select(row => new { row.HostType, row.HostId })
                    .Distinct()
                    .ToListAsync(CancellationToken.None);
                foreach (var host in hosts)
                {
                    await propagation.ReconcileHostAsync(host.HostType, host.HostId, CancellationToken.None);
                }

                await faceRepo.SaveChangesAsync(CancellationToken.None);
            });
        }

        await StepAsync("what the faces are recognised by", () => RestoreIdentitiesAsync(
            scope.ServiceProvider, record, merged, target, appearances.Sum(static row => row.SampleCount), CancellationToken.None));
        await StepAsync("the record of the merge", () => recordStore.DeleteAsync(record.MergedFaceId, CancellationToken.None));
        return failed.Count == 0
            ? FaceMergeUndoOutcome.Success
            : FaceMergeUndoOutcome.Failure($"The faces were separated, but this could not be brought up to date: {string.Join(", ", failed)}.");
    }

    // The merged face's identity was folded into the survivor's and cannot be taken out as it was. The survivor
    // gives up only the snapshots that look more like what the merged face now holds than like what it keeps
    // itself, never its last one; a merge that folded nothing in (a face that had no identity) so costs it
    // nothing it did not get from that face. The merged face is recognised by those and by its own embeddings.
    private static async Task RestoreIdentitiesAsync(
        IServiceProvider services,
        AiFaceMergeRecord record,
        Face merged,
        Face target,
        int mergedSampleCount,
        CancellationToken ct)
    {
        if (record.MergedFaceKey.Length == 0 || record.TargetFaceKey.Length == 0)
        {
            return;
        }

        var settings = await services.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(ct);
        var embeddings = await services.GetRequiredService<IEmbeddingRepository>().FindAsync(new EmbeddingFilter
        {
            HostType = EmbeddingHostType.Face,
            HostIds = [merged.Id, target.Id],
            SourceKey = FaceSourceKey,
            Modality = EmbeddingModality.Face,
        }, ct);
        var mergedEmbeddings = embeddings.Where(embedding => embedding.HostId == merged.Id).ToList();
        if (mergedEmbeddings.Count == 0)
        {
            // Nothing to recognise the merged face by: it stays a face without an identity.
            return;
        }

        var mergedCentroid = Centroid(mergedEmbeddings);
        var targetCentroid = Centroid(embeddings.Where(embedding => embedding.HostId == target.Id).ToList());

        var store = services.GetRequiredService<IFaceIdentityStore>();
        await using var transaction = await store.BeginForFaceKeysAsync([record.MergedFaceKey, record.TargetFaceKey], ct);
        var snapshot = transaction.Snapshot;
        var targetIdentity = snapshot.Identities.FirstOrDefault(identity => string.Equals(identity.FaceKey, record.TargetFaceKey, StringComparison.OrdinalIgnoreCase));
        var mergedIdentity = snapshot.Identities.FirstOrDefault(identity => string.Equals(identity.FaceKey, record.MergedFaceKey, StringComparison.OrdinalIgnoreCase));
        var isNew = mergedIdentity is null;
        mergedIdentity ??= new StoredFaceIdentity
        {
            FaceKey = record.MergedFaceKey,
            Label = merged.Label,
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = "merge-undone",
            QualityScore = targetIdentity?.QualityScore ?? 0,
            ObservationCount = Math.Max(1, mergedSampleCount),
        };

        var modelKey = (targetIdentity?.Anchors ?? mergedIdentity.Anchors).FirstOrDefault()?.ModelKey ?? string.Empty;
        if (isNew && targetIdentity is not null && targetCentroid.Length > 0)
        {
            var given = targetIdentity.Anchors
                .Where(anchor => anchor.Vector.Count == mergedCentroid.Length
                    && Cosine(anchor.Vector, mergedCentroid) > Cosine(anchor.Vector, targetCentroid))
                .ToList();
            if (given.Count >= targetIdentity.Anchors.Count)
            {
                given = [.. given.OrderByDescending(anchor => Cosine(anchor.Vector, mergedCentroid)).Take(targetIdentity.Anchors.Count - 1)];
            }

            foreach (var anchor in given)
            {
                targetIdentity.Anchors.Remove(anchor);
                mergedIdentity.Anchors.Add(anchor);
            }
        }

        AiFaceAnchorRebuildService.Rebuild(mergedIdentity, mergedEmbeddings, settings);
        foreach (var anchor in mergedIdentity.Anchors.Where(static anchor => anchor.ModelKey.Length == 0))
        {
            anchor.ModelKey = modelKey;
        }

        if (mergedIdentity.Anchors.Count == 0)
        {
            return;
        }

        if (isNew)
        {
            snapshot.Identities.Add(mergedIdentity);
        }

        await transaction.CommitAsync(ct);
    }

    private static float[] Centroid(IReadOnlyList<Embedding> embeddings)
    {
        if (embeddings.Count == 0)
        {
            return [];
        }

        var sum = new float[embeddings[0].Vector.ToArray().Length];
        foreach (var vector in embeddings.Select(static embedding => embedding.Vector.ToArray()).Where(vector => vector.Length == sum.Length))
        {
            for (var index = 0; index < sum.Length; index++)
            {
                sum[index] += vector[index];
            }
        }

        return sum;
    }

    private static double Cosine(IReadOnlyList<float> left, IReadOnlyList<float> right)
    {
        double dot = 0, leftNorm = 0, rightNorm = 0;
        for (var index = 0; index < left.Count && index < right.Count; index++)
        {
            dot += left[index] * right[index];
            leftNorm += left[index] * left[index];
            rightNorm += right[index] * right[index];
        }

        return leftNorm <= 0 || rightNorm <= 0 ? 0 : dot / Math.Sqrt(leftNorm * rightNorm);
    }
}
