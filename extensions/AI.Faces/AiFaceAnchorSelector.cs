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
/// anything, the remaining slots up to <c>fillTo</c> go to the highest-quality candidates left.
///
/// A face's limit is not flat. Up to <see cref="BaseAnchors"/> it keeps what it has; beyond that it keeps an
/// anchor only while that anchor covers a look no kept anchor resembles, up to <see cref="MaxAnchors"/>. A face
/// seen in one or two files rarely has more than a dozen looks, so it stays near <see cref="BaseAnchors"/>. A face
/// formed by merging several faces of one performer keeps every look the parts brought. Measured on a real
/// library, holding out one face of each performer with three or more faces: a merged face capped at twelve
/// anchors recognised 63.6% of the held-out face's tracks, against 70.2% for the faces kept apart; this rule
/// (coverage at 0.75, at most 64) recognised 68.1%, kept a median of 17 anchors, and matched no other person.
/// </summary>
internal static class AiFaceAnchorSelector
{
    /// <summary>Anchors a face keeps regardless of whether each covers a new look.</summary>
    public const int BaseAnchors = 12;

    /// <summary>Ceiling for a face with many distinct looks, such as one merged from several faces.</summary>
    public const int MaxAnchors = 64;

    /// <summary>An anchor at or above this cosine to a target already stands for that look.</summary>
    public const double LookSimilarity = 0.75;

    /// <summary>The production rule: every distinct look up to <see cref="MaxAnchors"/>, at least <see cref="BaseAnchors"/>.</summary>
    public static List<StoredFaceAnchor> SelectForIdentity(IReadOnlyList<StoredFaceAnchor> candidates)
        => SelectForIdentity(candidates, candidates.Select(static anchor => (IReadOnlyList<float>)anchor.Vector).ToArray());

    public static List<StoredFaceAnchor> SelectForIdentity(IReadOnlyList<StoredFaceAnchor> candidates, IReadOnlyList<IReadOnlyList<float>> targets)
        => SelectForCoverage(candidates, targets, LookSimilarity, MaxAnchors, BaseAnchors);

    /// <summary>Selects from candidates that are also the targets: the face's own pool of anchors.</summary>
    public static List<StoredFaceAnchor> SelectForCoverage(
        IReadOnlyList<StoredFaceAnchor> candidates,
        double coverageSimilarity,
        int maxAnchors = BaseAnchors)
        => SelectForCoverage(candidates, candidates.Select(static anchor => (IReadOnlyList<float>)anchor.Vector).ToArray(), coverageSimilarity, maxAnchors);

    public static List<StoredFaceAnchor> SelectForCoverage(
        IReadOnlyList<StoredFaceAnchor> candidates,
        IReadOnlyList<IReadOnlyList<float>> targets,
        double coverageSimilarity,
        int maxAnchors = BaseAnchors)
        => SelectForCoverage(candidates, targets, coverageSimilarity, maxAnchors, fillTo: maxAnchors);

    public static List<StoredFaceAnchor> SelectForCoverage(
        IReadOnlyList<StoredFaceAnchor> candidates,
        IReadOnlyList<IReadOnlyList<float>> targets,
        double coverageSimilarity,
        int maxAnchors,
        int fillTo)
    {
        fillTo = Math.Min(fillTo, maxAnchors);
        if (candidates.Count <= fillTo)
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
        // slots up to the base by quality, so a face never holds fewer anchors than the base allows.
        chosen.AddRange(Enumerable.Range(0, candidates.Count)
            .Where(candidate => !taken[candidate])
            .OrderByDescending(candidate => candidates[candidate].QualityScore)
            .Take(Math.Max(0, fillTo - chosen.Count)));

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
