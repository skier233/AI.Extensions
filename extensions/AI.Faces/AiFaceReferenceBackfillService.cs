using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed record AiFaceReferenceBackfillResult(
    int MergedIdentityCount,
    int ReferencePromotedIdentityCount,
    int EvidencePromotedIdentityCount,
    int MergedPersistedFaceCount,
    int RelabeledPersistedFaceCount);

internal sealed class AiFaceReferenceBackfillService(IServiceScopeFactory scopeFactory)
{
    private const string FaceSourceKey = "ext:ai.faces";

    private readonly IServiceScopeFactory _scopeFactory = scopeFactory;

    public async Task<AiFaceReferenceBackfillResult> BackfillAsync(SaieReferencePack referencePack, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(referencePack);

        await using var scope = _scopeFactory.CreateAsyncScope();
        var workGate = scope.ServiceProvider.GetService<AiFaceIdentityWorkGate>();
        using var work = workGate is null ? null : await workGate.EnterMergeAsync(ct);
        var store = scope.ServiceProvider.GetRequiredService<IFaceIdentityStore>();
        var settingsStore = scope.ServiceProvider.GetRequiredService<IAiFacesSettingsStore>();
        var reconciler = scope.ServiceProvider.GetRequiredService<AiFaceIdentityReconciler>();
        var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
        var embeddingRepo = scope.ServiceProvider.GetRequiredService<IEmbeddingRepository>();
        var detectionRepo = scope.ServiceProvider.GetRequiredService<IDetectionRepository>();
        var segmentRepo = scope.ServiceProvider.GetRequiredService<ISegmentRepository>();

        // A pack import is a rare, whole-graph operation: load every identity, re-match against the new
        // pack, and re-consolidate. BeginFullAsync takes the same reconcile gate as the per-asset path.
        await using var transaction = await store.BeginFullAsync(ct);
        var snapshot = transaction.Snapshot;
        if (snapshot.Identities.Count == 0)
        {
            return new AiFaceReferenceBackfillResult(0, 0, 0, 0, 0);
        }

        var settings = await settingsStore.LoadAsync(ct);
        var report = reconciler.Reconcile(
            snapshot,
            referencePack,
            settings,
            applyReferenceMatches: true,
            await LoadContextAsync(scope.ServiceProvider, faceRepo, ct));
        ApplyReferenceDisplayLabels(snapshot);
        await transaction.CommitAsync(ct);
        // The persisted rows must follow the committed identities even if the import is cancelled.
        ct = CancellationToken.None;

        // Keep user split decisions pointing at the surviving identities, as the merge task does.
        var exclusionStore = scope.ServiceProvider.GetService<AiFaceIdentityExclusionStore>();
        if (exclusionStore is not null && report.MergedFaceKeyMap.Count > 0)
        {
            await exclusionStore.RemapAsync(report.MergedFaceKeyMap, ct);
        }

        var (mergeResult, relabeledPersistedFaces) = await ApplyPersistedFaceUpdatesAsync(
            faceRepo, embeddingRepo, detectionRepo, segmentRepo, snapshot, report.MergedFaceKeyMap, scope.ServiceProvider.GetService<DbContext>(), ct);
        var mergedPersistedFaces = mergeResult.MergedPersistedFaceCount;

        // A merge that involved a linked face changes which face accounts for a performer on the videos and
        // images the merged face appeared on, and a target that took over a link must tag all of its own.
        await AiFacePersistedFaceMerger.CompleteAsync(scope.ServiceProvider, mergeResult);
        await faceRepo.SaveChangesAsync(CancellationToken.None);

        return new AiFaceReferenceBackfillResult(
            report.MergedIdentityCount,
            report.ReferencePromotedIdentityCount,
            report.EvidencePromotedIdentityCount,
            mergedPersistedFaces,
            relabeledPersistedFaces);
    }

    // The whole-graph pass has no asset, so no relaxed same-asset floors, and it honours what users said:
    // faces they split apart or linked to different performers stay apart. Links only keep people apart
    // here; lowering the floor for faces of one performer is the merge task's job, which screens out
    // doubtful links first.
    private static async Task<AiFaceReconciliationContext> LoadContextAsync(
        IServiceProvider services,
        IFaceRepository faceRepo,
        CancellationToken ct)
    {
        var exclusionStore = services.GetService<AiFaceIdentityExclusionStore>();
        var userExclusions = exclusionStore is null ? AiFaceIdentityExclusions.Empty : await exclusionStore.LoadAsync(ct);
        var linkedFaces = await faceRepo.FindFacesAsync(
            new FaceFilter { HasPerformer = true, IsMerged = false }, tracking: false, ct);
        var links = AiFaceLinkedPerformers.FromLinks(linkedFaces
            .Where(static face => face.PerformerId.HasValue && !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
            .Select(static face => new KeyValuePair<string, int>(face.PrimarySourceKey!, face.PerformerId!.Value)));
        var merged = await faceRepo.FindFacesAsync(new FaceFilter { IsMerged = true }, tracking: false, ct);
        links.MergedFaceKeys.UnionWith(merged.Select(face => face.PrimarySourceKey).OfType<string>());
        return new AiFaceReconciliationContext(userExclusions, CurrentAssetId: null, links) { LinksLowerMergeFloor = false };
    }

    private static async Task<(AiFacePersistedFaceMergeResult MergeResult, int RelabeledPersistedFaces)> ApplyPersistedFaceUpdatesAsync(
        IFaceRepository faceRepo,
        IEmbeddingRepository embeddingRepo,
        IDetectionRepository detectionRepo,
        ISegmentRepository segmentRepo,
        FaceIdentitySnapshot snapshot,
        IReadOnlyDictionary<string, string> mergedFaceKeyMap,
        DbContext? db,
        CancellationToken ct)
    {
        var faceKeys = snapshot.Identities
            .Select(static identity => identity.FaceKey)
            .Concat(mergedFaceKeyMap.Keys)
            .Concat(mergedFaceKeyMap.Values)
            .Where(static key => !string.IsNullOrWhiteSpace(key))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (faceKeys.Length == 0)
        {
            return (AiFacePersistedFaceMergeResult.Empty, 0);
        }

        var faces = await faceRepo.FindFacesAsync(
            new FaceFilter { PrimarySourceKeys = faceKeys }, tracking: true, ct);
        var facesByKey = faces
            .Where(static face => !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
            .GroupBy(static face => face.PrimarySourceKey!, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(static group => group.Key, static group => group.First(), StringComparer.OrdinalIgnoreCase);

        var relabeledPersistedFaces = 0;
        foreach (var identity in snapshot.Identities)
        {
            if (!facesByKey.TryGetValue(identity.FaceKey, out var face))
                continue;
            if (!ShouldRefreshFaceLabel(face, identity))
                continue;

            face.Label = identity.Label;
            relabeledPersistedFaces++;
        }

        var mergeResult = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo, embeddingRepo, detectionRepo, segmentRepo, FaceSourceKey, mergedFaceKeyMap, ct, db, "Merged by a reference pack import");
        await faceRepo.SaveChangesAsync(ct);
        return (mergeResult, relabeledPersistedFaces);
    }

    private static bool ShouldRefreshFaceLabel(Face face, StoredFaceIdentity identity)
        => !string.IsNullOrWhiteSpace(ResolveDisplayLabel(identity))
           && (string.IsNullOrWhiteSpace(face.Label)
               || string.Equals(face.Label, face.PrimarySourceKey, StringComparison.OrdinalIgnoreCase));

    private static void ApplyReferenceDisplayLabels(FaceIdentitySnapshot snapshot)
    {
        foreach (var identity in snapshot.Identities)
        {
            if (string.IsNullOrWhiteSpace(identity.ReferenceDisplayName))
                continue;

            if (string.IsNullOrWhiteSpace(identity.Label)
                || string.Equals(identity.Label, identity.FaceKey, StringComparison.OrdinalIgnoreCase))
            {
                identity.Label = identity.ReferenceDisplayName;
            }
        }
    }

    private static string? ResolveDisplayLabel(StoredFaceIdentity identity)
        => !string.IsNullOrWhiteSpace(identity.ReferenceDisplayName)
            ? identity.ReferenceDisplayName
            : identity.Label;
}
