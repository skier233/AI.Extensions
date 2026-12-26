using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Pgvector;

namespace AI.Faces;

/// <summary>
/// Where appearances taken off a face should go. A null <see cref="Target"/> means they need a new face.
/// <see cref="PassedOverFaceKeys"/> names the faces that matched at least as well but belong to the
/// performer the appearances are being taken away from.
/// </summary>
internal sealed record AiFaceMoveTarget(Face? Target, IReadOnlyList<string> PassedOverFaceKeys)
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

            // The performer's other faces can fill the result too and hide a valid match behind them, so
            // look further until the matches run out or become too weak.
            var mayHideMatch = matches.Count >= searchSize
                && 1.0 - matches[^1].Distance >= settings.ConsolidationSimilarityThreshold;
            if (result.Target is not null
                || source.PerformerId is null
                || !mayHideMatch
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
        var passedOverFaceKeys = new List<string>();
        foreach (var candidateId in rankedFaceIds)
        {
            if (!candidateById.TryGetValue(candidateId, out var candidate))
            {
                continue;
            }

            if (source.PerformerId is null || candidate.PerformerId != source.PerformerId)
            {
                return new AiFaceMoveTarget(candidate, passedOverFaceKeys);
            }

            if (!string.IsNullOrWhiteSpace(candidate.PrimarySourceKey))
            {
                passedOverFaceKeys.Add(candidate.PrimarySourceKey);
            }
        }

        return new AiFaceMoveTarget(null, passedOverFaceKeys);
    }
}
