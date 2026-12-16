namespace AI.Faces;

/// <summary>
/// Chooses which snapshots (anchors) a face keeps when it has more candidates than it may hold.
///
/// A face is recognised by its best match against its anchors, so the anchors that matter are the ones that
/// between them resemble as many of the face's appearances as possible. Ranking by image quality alone fills
/// every slot with near-identical close-ups of one look and drops every other look the face has; measured on
/// a real library, such anchors recognised about a third of a performer's tracks from other videos, against
/// about four in five for anchors chosen for coverage, with no more matches of other performers.
///
/// Greedy coverage: repeatedly keep the candidate that resembles (at <c>coverageSimilarity</c> or above) the
/// most targets not yet resembled by a kept one, preferring higher quality on ties; once no candidate adds
/// anything, the remaining slots go to the highest-quality candidates left.
/// </summary>
internal static class AiFaceAnchorSelector
{
    public const int MaxAnchors = 12;

    /// <summary>Selects from candidates that are also the targets: the face's own pool of anchors.</summary>
    public static List<StoredFaceAnchor> SelectForCoverage(
        IReadOnlyList<StoredFaceAnchor> candidates,
        double coverageSimilarity,
        int maxAnchors = MaxAnchors)
        => SelectForCoverage(candidates, candidates.Select(static anchor => (IReadOnlyList<float>)anchor.Vector).ToArray(), coverageSimilarity, maxAnchors);

    public static List<StoredFaceAnchor> SelectForCoverage(
        IReadOnlyList<StoredFaceAnchor> candidates,
        IReadOnlyList<IReadOnlyList<float>> targets,
        double coverageSimilarity,
        int maxAnchors = MaxAnchors)
    {
        if (candidates.Count <= maxAnchors)
        {
            return [.. candidates];
        }

        var candidateUnits = candidates.Select(static anchor => Unit(anchor.Vector)).ToArray();
        var targetUnits = targets.Select(static vector => Unit(vector)).ToArray();
        var covers = new List<int>[candidates.Count];
        for (var candidate = 0; candidate < candidates.Count; candidate++)
        {
            covers[candidate] = [];
            for (var target = 0; target < targetUnits.Length; target++)
            {
                if (Dot(candidateUnits[candidate], targetUnits[target]) >= coverageSimilarity)
                {
                    covers[candidate].Add(target);
                }
            }
        }

        var covered = new bool[targetUnits.Length];
        var chosen = new List<int>(maxAnchors);
        var taken = new bool[candidates.Count];
        while (chosen.Count < maxAnchors)
        {
            var best = -1;
            var bestGain = 0;
            for (var candidate = 0; candidate < candidates.Count; candidate++)
            {
                if (taken[candidate])
                {
                    continue;
                }

                var gain = covers[candidate].Count(target => !covered[target]);
                if (gain > bestGain
                    || (gain == bestGain && gain > 0 && candidates[candidate].QualityScore > candidates[best].QualityScore))
                {
                    best = candidate;
                    bestGain = gain;
                }
            }

            if (best < 0)
            {
                break;
            }

            taken[best] = true;
            chosen.Add(best);
            foreach (var target in covers[best])
            {
                covered[target] = true;
            }
        }

        // Nothing left adds coverage (the kept anchors already resemble every target): fill the remaining
        // slots by quality, so a face never holds fewer anchors than it could.
        chosen.AddRange(Enumerable.Range(0, candidates.Count)
            .Where(candidate => !taken[candidate])
            .OrderByDescending(candidate => candidates[candidate].QualityScore)
            .Take(maxAnchors - chosen.Count));

        return chosen.Select(candidate => candidates[candidate]).ToList();
    }

    private static float[] Unit(IReadOnlyList<float> vector)
    {
        double sum = 0;
        for (var index = 0; index < vector.Count; index++)
        {
            sum += (double)vector[index] * vector[index];
        }

        var norm = Math.Sqrt(sum);
        var unit = new float[vector.Count];
        if (norm > 0)
        {
            for (var index = 0; index < vector.Count; index++)
            {
                unit[index] = (float)(vector[index] / norm);
            }
        }

        return unit;
    }

    private static double Dot(float[] left, float[] right)
    {
        if (left.Length != right.Length)
        {
            return 0;
        }

        double dot = 0;
        for (var index = 0; index < left.Length; index++)
        {
            dot += (double)left[index] * right[index];
        }

        return dot;
    }
}
