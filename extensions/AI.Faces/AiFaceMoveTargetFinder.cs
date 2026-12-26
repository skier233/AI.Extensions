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

        var query = new Vector(centroid);
        for (var searchSize = InitialSearchSize; ; searchSize *= SearchGrowth)
        {
            var matches = await embeddingService.KnnAsync(
                query,
                searchSize,
                new EmbeddingSearchOptions
                {
                    HostType = EmbeddingHostType.Face,
                    // The source's own samples can fill the whole result.
                    ExcludeHostId = source.PerformerId is null ? null : source.Id,
                    SourceKey = FaceSourceKey,
                    Modality = EmbeddingModality.Face,
                },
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
