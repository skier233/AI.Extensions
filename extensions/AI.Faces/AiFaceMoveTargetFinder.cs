using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Pgvector;

namespace AI.Faces;

/// <summary>
/// Where appearances taken off a face should go. A null <see cref="Target"/> means they need a new face.
/// <see cref="SamePerformerFaces"/> are the faces that matched too but belong to the performer the
/// appearances are being taken away from. A later run could give the appearances back to one of them.
/// </summary>
internal sealed record AiFaceMoveTarget(Face? Target, IReadOnlyList<Face> SamePerformerFaces)
{
    public static readonly AiFaceMoveTarget None = new(null, []);
}

/// <summary>
/// Finds an existing face for appearances that a user takes off another face. That person often already has
/// a face of their own from another video.
/// </summary>
internal static class AiFaceMoveTargetFinder
{
    private const string FaceSourceKey = "ext:ai.faces";
    private const int InitialSearchSize = 20;
    private const int SearchGrowth = 5;
    private const int MaxSearchSize = 2500;

    /// <summary>
    /// The most similar face at or above the consolidation threshold. When the source face is linked, the
    /// user has said the appearances are not that performer, so no face of that performer qualifies.
    ///
    /// Faces already recorded as "not the same person" as the source do qualify. An earlier separation
    /// usually made that record, and more samples of the same wrong person belong on the same face.
    /// </summary>
    public static async Task<AiFaceMoveTarget> FindAsync(
        IFaceRepository faceRepo,
        IEmbeddingService embeddingService,
        Face source,
        float[] centroid,
        AiFacesSettings settings,
        CancellationToken ct)
    {
        if (centroid.Length == 0)
        {
            return AiFaceMoveTarget.None;
        }

        return await SearchAsync(faceRepo, embeddingService, source, centroid, hostIds: null, settings, ct);
    }

    /// <summary>
    /// The face for appearances that the user says are <paramref name="named"/>'s performer: the most similar
    /// face of that performer at or above the consolidation threshold, or else the new face that an earlier
    /// step of the same move created. Faces of anyone else do not qualify, so only the samples of the two
    /// performers are read instead of every sample in the library.
    /// </summary>
    public static async Task<AiFaceMoveTarget> FindForPerformerAsync(
        IFaceRepository faceRepo,
        IEmbeddingService embeddingService,
        Face source,
        float[] centroid,
        FaceOccurrenceTarget named,
        AiFacesSettings settings,
        CancellationToken ct)
    {
        Face? target = null;
        IReadOnlyList<Face> samePerformerFaces = [];
        if (centroid.Length > 0)
        {
            var namedFaces = await FacesOfAsync(faceRepo, named.PerformerId, source.Id, tracking: true, ct);
            if (namedFaces.Count > 0)
            {
                var closest = await embeddingService.KnnAsync(
                    new Vector(centroid), 1, SearchOptions(namedFaces.Select(static face => face.Id).ToArray()), ct);
                target = closest
                    .Where(match => 1.0 - match.Distance >= settings.ConsolidationSimilarityThreshold)
                    .Select(match => namedFaces.First(face => face.Id == match.Embedding.HostId))
                    .FirstOrDefault();
            }

            if (source.PerformerId is int sourcePerformerId && sourcePerformerId != named.PerformerId)
            {
                var otherFaces = await FacesOfAsync(faceRepo, sourcePerformerId, source.Id, tracking: false, ct);
                if (otherFaces.Count > 0)
                {
                    var found = await SearchAsync(
                        faceRepo, embeddingService, source, centroid, otherFaces.Select(static face => face.Id).ToArray(), settings, ct);
                    samePerformerFaces = found.SamePerformerFaces;
                }
            }
        }

        if (target is null && named.NewFaceId is int newFaceId && newFaceId != source.Id)
        {
            var newFace = await faceRepo.GetFaceAsync(newFaceId, tracking: true, ct);
            if (newFace is { MergedIntoFaceId: null } && (newFace.PerformerId is null || newFace.PerformerId == named.PerformerId))
            {
                target = newFace;
            }
        }

        return new AiFaceMoveTarget(target, samePerformerFaces);
    }

    /// <summary>
    /// Naming a person says that they are on these videos and images. Forgets earlier decisions that the target,
    /// or any other face of that performer, is not present there: the next run may match any of them.
    /// </summary>
    public static async Task ForgetNotPresentAsync(
        IFaceRepository faceRepo,
        AiFacePresenceSuppressionStore suppressionStore,
        FaceOccurrenceTarget named,
        string? targetFaceKey,
        IReadOnlyCollection<(string Type, int Id)> hosts,
        CancellationToken ct)
    {
        var faces = await faceRepo.FindFacesAsync(new FaceFilter { PerformerId = named.PerformerId, IsMerged = false }, tracking: false, ct);
        await suppressionStore.RemoveAsync(
            faces.Select(static face => face.PrimarySourceKey)
                .Append(targetFaceKey)
                .Where(static faceKey => !string.IsNullOrWhiteSpace(faceKey))
                .SelectMany(faceKey => hosts.Select(host => new AiFacePresenceSuppression(faceKey!, host.Type, host.Id))),
            ct);
    }

    private static async Task<IReadOnlyList<Face>> FacesOfAsync(
        IFaceRepository faceRepo, int performerId, int exceptFaceId, bool tracking, CancellationToken ct)
        => (await faceRepo.FindFacesAsync(
                new FaceFilter { PerformerId = performerId, IsMerged = false, Ignored = false }, tracking, ct))
            .Where(face => face.Id != exceptFaceId)
            .ToArray();

    private static EmbeddingSearchOptions SearchOptions(IReadOnlyList<int>? hostIds, int? excludeHostId = null)
        => new()
        {
            HostType = EmbeddingHostType.Face,
            HostIds = hostIds,
            ExcludeHostId = excludeHostId,
            SourceKey = FaceSourceKey,
            Modality = EmbeddingModality.Face,
        };

    private static async Task<AiFaceMoveTarget> SearchAsync(
        IFaceRepository faceRepo,
        IEmbeddingService embeddingService,
        Face source,
        float[] centroid,
        IReadOnlyList<int>? hostIds,
        AiFacesSettings settings,
        CancellationToken ct)
    {
        var query = new Vector(centroid);
        for (var searchSize = InitialSearchSize; ; searchSize *= SearchGrowth)
        {
            var matches = await embeddingService.KnnAsync(
                query,
                searchSize,
                // The source's own samples can fill the whole result.
                SearchOptions(hostIds, excludeHostId: source.PerformerId is null ? null : source.Id),
                ct);

            var result = await SelectAsync(faceRepo, source, matches, settings.ConsolidationSimilarityThreshold, ct);

            // One face's samples can fill the result. They can hide a valid match behind the performer's other
            // faces, or hide those faces behind the match, so look further until the matches run out or
            // become too weak.
            var mayHideFaces = matches.Count >= searchSize
                && 1.0 - matches[^1].Distance >= settings.ConsolidationSimilarityThreshold;
            if (source.PerformerId is null
                || !mayHideFaces
                || searchSize >= MaxSearchSize)
            {
                return result;
            }
        }
    }

    private static async Task<AiFaceMoveTarget> SelectAsync(
        IFaceRepository faceRepo,
        Face source,
        IReadOnlyList<EmbeddingSearchResult> matches,
        double threshold,
        CancellationToken ct)
    {
        var rankedFaceIds = matches
            .Where(match => match.Embedding.HostId != source.Id && 1.0 - match.Distance >= threshold)
            .GroupBy(static match => match.Embedding.HostId)
            .OrderBy(static group => group.Min(static match => match.Distance))
            .Select(static group => group.Key)
            .ToArray();
        if (rankedFaceIds.Length == 0)
        {
            return AiFaceMoveTarget.None;
        }

        var candidates = await faceRepo.FindFacesAsync(
            new FaceFilter { Ids = rankedFaceIds, IsMerged = false, Ignored = false },
            tracking: true,
            ct);
        var candidateById = candidates.ToDictionary(static candidate => candidate.Id);
        var ranked = rankedFaceIds.Where(candidateById.ContainsKey).Select(id => candidateById[id]).ToArray();
        if (source.PerformerId is null)
        {
            return new AiFaceMoveTarget(ranked.FirstOrDefault(), []);
        }

        return new AiFaceMoveTarget(
            ranked.FirstOrDefault(face => face.PerformerId != source.PerformerId),
            ranked.Where(face => face.PerformerId == source.PerformerId).ToArray());
    }
}
