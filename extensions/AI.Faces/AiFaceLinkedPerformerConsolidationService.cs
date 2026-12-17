using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed record AiFaceLinkedPerformerConsolidationResult(
    int PerformerCount,
    int MergedIdentityCount,
    int MergedPersistedFaceCount,
    int UnmergedForReviewFaceCount = 0);

/// <summary>
/// Merges the faces a user linked to the same performer wherever they plausibly show the same look, so a
/// performer the model split into hundreds of faces ends up with a handful.
///
/// Runs performer by performer: each pass loads only that performer's linked identities, so the cost is
/// quadratic in one performer's faces rather than in the whole identity graph. The pass runs the regular
/// reconciler with the performer links in its context, so the linked floor
/// (<see cref="AiFacesSettings.LinkedPerformerConsolidationSimilarityThreshold"/>), user split decisions
/// and every other merge rule apply exactly as in an AI run. Merges then reach the persisted Cove faces
/// the same way an AI run's merges do. A linked face with no identity at all, which nothing can ever be
/// matched to, joins the performer's largest face.
///
/// Links are trusted only where the snapshots agree: a linked face most of whose snapshots look nothing
/// like the performer's largest face (<see cref="AiFacesSettings.LinkedPerformerResemblanceThreshold"/>)
/// is probably a mislink or a mix of people, so it takes no part in the pass. At the low linked floor it
/// would otherwise absorb the performer's genuine fragments that resemble the part of it that is them.
/// </summary>
internal sealed partial class AiFaceLinkedPerformerConsolidationService(IServiceScopeFactory scopeFactory) : IHeldFaceReview
{
    private const string FaceSourceKey = "ext:ai.faces";

    private readonly IServiceScopeFactory _scopeFactory = scopeFactory;

    public async Task<AiFaceLinkedPerformerConsolidationResult> ConsolidateAsync(
        Cove.Plugins.IJobProgress? progress,
        CancellationToken ct = default)
    {
        // Only which performers to visit, and in what order, is decided up front. Each performer's linked faces are read
        // again right before its pass: the task runs for minutes, and a link the user changed meanwhile must count.
        Dictionary<int, int> linkedFaceCountByPerformerId;
        await using (var scope = _scopeFactory.CreateAsyncScope())
        {
            var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
            var linkedFaces = await faceRepo.FindFacesAsync(
                new FaceFilter { HasPerformer = true, IsMerged = false, Ignored = false }, tracking: false, ct);
            linkedFaceCountByPerformerId = linkedFaces
                .Where(static face => face.PerformerId.HasValue && !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
                .GroupBy(static face => face.PerformerId!.Value)
                .Select(static group => (PerformerId: group.Key, FaceKeys: group.Select(static face => face.PrimarySourceKey!).Distinct(StringComparer.Ordinal).ToArray()))
                .Where(static group => group.FaceKeys.Length > 1)
                .ToDictionary(static group => group.PerformerId, static group => group.FaceKeys.Length);
        }

        var mergedIdentities = 0;
        var mergedPersistedFaces = 0;
        var unmergedForReview = 0;
        var done = 0;
        // Largest first: those performers are the reason to run this, and the progress bar then slows
        // down rather than stalling at the end.
        foreach (var performerId in linkedFaceCountByPerformerId.OrderByDescending(static entry => entry.Value).Select(static entry => entry.Key))
        {
            ct.ThrowIfCancellationRequested();
            var (identities, faces, skipped) = await ConsolidatePerformerPassAsync(performerId, ct);
            mergedIdentities += identities;
            mergedPersistedFaces += faces;
            unmergedForReview += skipped;
            done++;
            progress?.Report(
                (double)done / linkedFaceCountByPerformerId.Count,
                $"Merged {mergedPersistedFaces} face(s) across {done} of {linkedFaceCountByPerformerId.Count} performer(s) with more than one face; "
                + $"left out {unmergedForReview} linked face(s) that mostly do not resemble their performer.");
        }

        return new AiFaceLinkedPerformerConsolidationResult(linkedFaceCountByPerformerId.Count, mergedIdentities, mergedPersistedFaces, unmergedForReview);
    }

    /// <summary>
    /// Merges the faces linked to one performer, as the task does for every performer. Runs after a user links
    /// faces to a performer, so linking a batch of similar faces leaves the performer with one face rather than
    /// one per link.
    /// </summary>
    public async Task<AiFaceLinkedPerformerConsolidationResult> ConsolidatePerformerAsync(int performerId, CancellationToken ct = default)
    {
        var (identities, faces, skipped) = await ConsolidatePerformerPassAsync(performerId, ct);
        return new AiFaceLinkedPerformerConsolidationResult(1, identities, faces, skipped);
    }

    // The links can change between reading them and taking the identity gate. A pass that finds they did starts
    // over with the new links; after this many tries it gives up until the next link or task run.
    private const int MaxPassAttempts = 3;

    private async Task<(int MergedIdentities, int MergedPersistedFaces, int UnmergedForReview)> ConsolidatePerformerPassAsync(
        int performerId,
        CancellationToken ct)
    {
        for (var attempt = 1; ; attempt++)
        {
            var linkedFaceKeys = await LoadLinkedFaceKeysAsync(performerId, ct);
            var result = await ConsolidatePerformerPassAsync(performerId, linkedFaceKeys, ct);
            if (result is not null)
            {
                return result.Value;
            }

            if (attempt >= MaxPassAttempts)
            {
                return (0, 0, 0);
            }
        }
    }

    private async Task<string[]> LoadLinkedFaceKeysAsync(int performerId, CancellationToken ct)
    {
        // Queried directly: IFaceRepository.FindFacesAsync does not apply FaceFilter.PerformerId, and loading every
        // linked face in the library on each link would be wasteful.
        await using var scope = _scopeFactory.CreateAsyncScope();
        var keys = await scope.ServiceProvider.GetRequiredService<DbContext>().Set<Face>()
            .AsNoTracking()
            .Where(face => face.PerformerId == performerId && face.MergedIntoFaceId == null && !face.Ignored && face.PrimarySourceKey != null && face.PrimarySourceKey != "")
            // Hiding a face must never strand appearances owned by another provider.
            .Where(face => !face.Appearances.Any(row => row.SourceKey != FaceSourceKey))
            .Select(static face => face.PrimarySourceKey!)
            .ToListAsync(ct);
        return keys.Distinct(StringComparer.Ordinal).ToArray();
    }

    /// <summary>One attempt at a pass; null when the performer's links changed under it and it changed nothing.</summary>
    private async Task<(int MergedIdentities, int MergedPersistedFaces, int UnmergedForReview)?> ConsolidatePerformerPassAsync(
        int performerId,
        IReadOnlyCollection<string> linkedFaceKeys,
        CancellationToken ct,
        (int FaceId, int MainFaceId)? confirmation = null)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        // No AI run decides or writes faces while this pass does, and the pass waits for the runs under way.
        var workGate = scope.ServiceProvider.GetService<AiFaceIdentityWorkGate>();
        using var work = workGate is null ? null : await workGate.EnterMergeAsync(ct);
        var store = scope.ServiceProvider.GetRequiredService<IFaceIdentityStore>();
        var settings = await scope.ServiceProvider.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(ct);
        var reconciler = scope.ServiceProvider.GetRequiredService<AiFaceIdentityReconciler>();
        var exclusionStore = scope.ServiceProvider.GetService<AiFaceIdentityExclusionStore>();
        var userExclusions = exclusionStore is null ? AiFaceIdentityExclusions.Empty : await exclusionStore.LoadAsync(ct);
        var doubtfulLinkStore = scope.ServiceProvider.GetService<AiFaceDoubtfulLinkStore>();

        // Faces an earlier pass left out stay out while they are linked to this performer: a merge adds the
        // snapshots of the faces it folds in to the main face, so judging them again could let them in through a
        // fragment they resemble. One that is no longer linked here is forgotten.
        var rememberedDoubtful = doubtfulLinkStore is null
            ? new HashSet<string>(StringComparer.Ordinal)
            : (await doubtfulLinkStore.LoadAsync(performerId, ct)).Where(linkedFaceKeys.Contains).ToHashSet(StringComparer.Ordinal);

        // Screen first, without writing, so the merge pass below loads only the faces that resemble the
        // performer. Leaving the others out of its snapshot keeps them as they are.
        var doubtful = new HashSet<string>(rememberedDoubtful, StringComparer.Ordinal);
        ReviewPair? pair = null;
        if (confirmation is { } selected)
        {
            // Recompute under the merge gate. Never widen a confirmation to another face or target.
            pair = (await InspectPairsAsync(scope.ServiceProvider, performerId, linkedFaceKeys, ct))
                .SingleOrDefault(p => p.Evidence.FaceId == selected.FaceId && p.Evidence.MainFaceId == selected.MainFaceId
                    && p.Evidence.Reason == "ready");
            if (pair is null)
                return null;
        }

        var screenedFaceKeys = linkedFaceKeys.Where(key => !rememberedDoubtful.Contains(key)).ToArray();
        if (pair is null)
        {
            await using var screening = await store.BeginForFaceKeysAsync(screenedFaceKeys, ct);
            doubtful.UnionWith(FindDoubtfulLinks(screening.Snapshot.Identities, settings.LinkedPerformerResemblanceThreshold));
            doubtful.UnionWith(await FindDoubtfulLinksWithoutIdentityAsync(
                scope.ServiceProvider,
                performerId,
                screenedFaceKeys,
                screening.Snapshot.Identities,
                settings.LinkedPerformerResemblanceThreshold,
                ct));
        }

        if (pair is null && doubtfulLinkStore is not null)
        {
            await doubtfulLinkStore.SaveAsync(performerId, doubtful, ct);
        }

        string[] faceKeys = pair is null ? linkedFaceKeys.Where(key => !doubtful.Contains(key)).ToArray() : [pair.MainKey!, pair.Key];
        if (faceKeys.Length < 2)
        {
            return (0, 0, doubtful.Count);
        }

        AiFaceIdentityReconciliationReport report;
        var mergedFaceKeyMap = new Dictionary<string, string>(StringComparer.Ordinal);
        await using (var transaction = await store.BeginForFaceKeysAsync(faceKeys, ct))
        {
            // The identity gate is held from here to the commit, so no other merge runs meanwhile; but the user
            // can still change a link. Every face about to take part must still be linked to this performer:
            // a face the user unlinked or linked to someone else must not be merged into this performer's faces.
            var stillLinked = (await LoadLinkedFaceKeysAsync(performerId, ct)).ToHashSet(StringComparer.Ordinal);
            if (faceKeys.Any(key => !stillLinked.Contains(key)))
            {
                return null;
            }

            var snapshot = transaction.Snapshot;
            var keysWithIdentity = snapshot.Identities.Select(static identity => identity.FaceKey).ToHashSet(StringComparer.Ordinal);
            var links = AiFaceLinkedPerformers.FromLinks(
                snapshot.Identities.Select(identity => new KeyValuePair<string, int>(identity.FaceKey, performerId)));
            report = reconciler.Reconcile(
                snapshot,
                referencePack: null,
                settings,
                applyReferenceMatches: false,
                new AiFaceReconciliationContext(userExclusions, CurrentAssetId: null, links));
            foreach (var (duplicate, target) in report.MergedFaceKeyMap)
            {
                mergedFaceKeyMap[duplicate] = target;
            }

            if (pair is not null && (mergedFaceKeyMap.Count != 1 || mergedFaceKeyMap.GetValueOrDefault(pair.Key) != pair.MainKey))
                return null;

            // A linked face with no identity has no snapshots, so nothing can ever be matched or merged
            // into it; moves made before they created identities left such faces behind. The link says who
            // it is, and the screen above already left out those whose stored appearances mostly show
            // someone else, so the rest join the performer's largest face.
            var mainFaceKey = snapshot.Identities
                .OrderByDescending(static identity => identity.ObservationCount)
                .Select(static identity => identity.FaceKey)
                .FirstOrDefault();
            if (pair is null && mainFaceKey is not null)
            {
                var missing = faceKeys.Where(key => !keysWithIdentity.Contains(key)).ToArray();
                var ownedKeys = missing.Length == 0 ? [] : await scope.ServiceProvider.GetRequiredService<DbContext>().Set<Face>()
                    .Where(face => face.PerformerId == performerId && face.MergedIntoFaceId == null && !face.Ignored
                        && face.PrimarySourceKey != null && missing.Contains(face.PrimarySourceKey)
                        && (face.PrimarySourceKey.StartsWith("face-split-") || face.Appearances.Any(row => row.SourceKey == FaceSourceKey)))
                    .Select(face => face.PrimarySourceKey!).ToListAsync(ct);
                var exclusions = userExclusions.Remap(mergedFaceKeyMap);
                foreach (var faceKey in ownedKeys)
                {
                    if (exclusions.Excludes(faceKey, mainFaceKey))
                    {
                        continue;
                    }

                    mergedFaceKeyMap[faceKey] = mainFaceKey;
                    exclusions = exclusions.Remap(mergedFaceKeyMap);
                }
            }

            if (mergedFaceKeyMap.Count == 0)
            {
                return (0, 0, doubtful.Count);
            }

            if (report.MergedIdentityCount > 0)
            {
                await transaction.CommitAsync(ct);
            }
        }

        // Once the identity changes are committed, finish moving the evidence and recording the
        // exclusions even if the caller cancels. The next performer still observes cancellation.
        ct = CancellationToken.None;
        var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
        var detectionRepo = scope.ServiceProvider.GetRequiredService<IDetectionRepository>();
        var mergeResult = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo,
            scope.ServiceProvider.GetRequiredService<IEmbeddingRepository>(),
            detectionRepo,
            scope.ServiceProvider.GetRequiredService<ISegmentRepository>(),
            FaceSourceKey,
            mergedFaceKeyMap,
            ct,
            scope.ServiceProvider.GetService<DbContext>(),
            "Merged with the other faces of its performer",
            pair is null ? null : (pair.Evidence.FaceId, pair.Evidence.MainFaceId!.Value, performerId));
        await faceRepo.SaveChangesAsync(ct);
        try
        {
            await AiFacePersistedFaceMerger.CompleteAsync(scope.ServiceProvider, mergeResult);
            await faceRepo.SaveChangesAsync(ct);
        }
        finally
        {
            // A tag refresh failure must not discard the user's decisions about the merged faces.
            if (exclusionStore is not null && !userExclusions.IsEmpty)
            {
                await exclusionStore.RemapAsync(mergedFaceKeyMap, ct);
            }
        }

        if (mergeResult.AffectedFaceIds.Count > 0)
        {
            await AiFacesPersistenceService.RefreshFaceStatsAsync(faceRepo, detectionRepo, mergeResult.AffectedFaceIds, ct);
            await faceRepo.SaveChangesAsync(ct);
        }

        if (pair is not null && doubtfulLinkStore is not null && mergeResult.MergedPersistedFaceCount == 1)
        {
            doubtful.Remove(pair.Key);
            await doubtfulLinkStore.SaveAsync(performerId, doubtful, ct);
        }

        return (report.MergedIdentityCount, mergeResult.MergedPersistedFaceCount, doubtful.Count);
    }

    /// <summary>
    /// The linked faces at most half of whose snapshots resemble a snapshot of the performer's largest
    /// face. A genuine fragment, even of a rarer look, has most snapshots above the floor; a face that is
    /// someone else, or mostly someone else, has most below it.
    /// </summary>
    internal static IReadOnlySet<string> FindDoubtfulLinks(IReadOnlyList<StoredFaceIdentity> identities, double resemblanceThreshold)
    {
        var doubtful = new HashSet<string>(StringComparer.Ordinal);
        var main = identities.OrderByDescending(static identity => identity.ObservationCount).FirstOrDefault();
        if (main is null || main.Anchors.Count == 0)
        {
            return doubtful;
        }

        foreach (var identity in identities)
        {
            if (ReferenceEquals(identity, main) || identity.Anchors.Count == 0)
            {
                continue;
            }

            var resembling = identity.Anchors.Count(anchor =>
                main.Anchors.Any(mainAnchor => Cosine(anchor.Vector, mainAnchor.Vector) >= resemblanceThreshold));
            if (resembling * 2 <= identity.Anchors.Count)
            {
                doubtful.Add(identity.FaceKey);
            }
        }

        return doubtful;
    }

    /// <summary>
    /// The same screen for linked faces that have no identity, and so no snapshots: judged by the appearance
    /// embeddings Cove stored for them instead. One with no stored embeddings has nothing to be judged by and
    /// is not doubted; the link is all that is known about it.
    /// </summary>
    private static async Task<IReadOnlySet<string>> FindDoubtfulLinksWithoutIdentityAsync(
        IServiceProvider services,
        int performerId,
        IReadOnlyCollection<string> faceKeys,
        IReadOnlyList<StoredFaceIdentity> identities,
        double resemblanceThreshold,
        CancellationToken ct)
    {
        var doubtful = new HashSet<string>(StringComparer.Ordinal);
        var main = identities.OrderByDescending(static identity => identity.ObservationCount).FirstOrDefault();
        var keysWithIdentity = identities.Select(static identity => identity.FaceKey).ToHashSet(StringComparer.Ordinal);
        var keysWithoutIdentity = faceKeys.Where(key => !keysWithIdentity.Contains(key)).ToArray();
        if (main is null || main.Anchors.Count == 0 || keysWithoutIdentity.Length == 0)
        {
            return doubtful;
        }

        var faces = await services.GetRequiredService<DbContext>().Set<Face>()
            .AsNoTracking()
            .Where(face => face.PerformerId == performerId && face.MergedIntoFaceId == null && face.PrimarySourceKey != null && keysWithoutIdentity.Contains(face.PrimarySourceKey))
            .Select(static face => new { face.Id, FaceKey = face.PrimarySourceKey! })
            .ToListAsync(ct);
        if (faces.Count == 0)
        {
            return doubtful;
        }

        var embeddings = await services.GetRequiredService<IEmbeddingRepository>().FindAsync(new EmbeddingFilter
        {
            HostType = EmbeddingHostType.Face,
            HostIds = faces.Select(static face => face.Id).ToArray(),
            SourceKey = FaceSourceKey,
            Modality = EmbeddingModality.Face,
        }, ct);
        foreach (var face in faces)
        {
            var vectors = embeddings.Where(embedding => embedding.HostId == face.Id).Select(static embedding => embedding.Vector.ToArray()).ToList();
            var resembling = vectors.Count(vector =>
                main.Anchors.Any(mainAnchor => Cosine(vector, mainAnchor.Vector) >= resemblanceThreshold));
            if (vectors.Count > 0 && resembling * 2 <= vectors.Count)
            {
                doubtful.Add(face.FaceKey);
            }
        }

        return doubtful;
    }

    private static double Cosine(IReadOnlyList<float> left, IReadOnlyList<float> right)
    {
        if (left.Count != right.Count)
        {
            return 0;
        }

        double dot = 0, leftNorm = 0, rightNorm = 0;
        for (var index = 0; index < left.Count; index++)
        {
            dot += (double)left[index] * right[index];
            leftNorm += (double)left[index] * left[index];
            rightNorm += (double)right[index] * right[index];
        }

        return leftNorm == 0 || rightNorm == 0 ? 0 : dot / Math.Sqrt(leftNorm * rightNorm);
    }
}
