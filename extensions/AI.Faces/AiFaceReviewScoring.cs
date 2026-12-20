using System.Numerics;
using Cove.Core.Interfaces;

namespace AI.Faces;

internal sealed record ReviewSample(string Asset, float[] Unit);

/// <summary>
/// Conservative screening for the review list only. A best pair alone can be a look-alike.
/// Every observation needs independent support. Strong matches require several distinct assets.
/// These similarities are cosine scores, not calibrated identity probabilities.
/// </summary>
internal static class AiFaceReviewScoring
{
    internal sealed class Comparison(IReadOnlyList<ReviewSample> observations, float weakest, int minimumSupport, bool shared, bool strong)
    {
        private float? _rival;

        // A stronger rival can only disqualify a match. Stop testing it as soon as the lead is lost.
        public bool Consider(ReviewSample competitor)
        {
            foreach (var observation in observations)
            {
                _rival = Math.Max(_rival ?? 0, Dot(observation.Unit, competitor.Unit));
                if (_rival >= .48f || weakest - _rival < .12f)
                    return false;
            }
            return true;
        }

        public FaceReviewSupport? Result => _rival is { } rival ? new(weakest, rival, minimumSupport, shared, strong) : null;
    }

    /// <param name="limitedOnly">True for weaker matches only, false for strong matches only, null for both.</param>
    internal static Comparison? Screen(
        IReadOnlyList<ReviewSample> observations, IReadOnlyList<ReviewSample> target, bool shared, CancellationToken ct, bool? limitedOnly = false)
    {
        if (observations.Count == 0 || target.Count < (limitedOnly == false ? 3 : 1))
            return null;

        var ownAssets = observations.Select(sample => sample.Asset).ToHashSet(StringComparer.Ordinal);
        var weakest = 1f;
        var minimumSupport = int.MaxValue;
        var supporting = new HashSet<string>(StringComparer.Ordinal);
        foreach (var observation in observations)
        {
            ct.ThrowIfCancellationRequested();
            supporting.Clear();
            var best = 0f;
            foreach (var anchor in target)
            {
                if (ownAssets.Contains(anchor.Asset))
                {
                    shared = true;
                    continue;
                }

                var score = Dot(observation.Unit, anchor.Unit);
                if (score >= .50f)
                    supporting.Add(anchor.Asset);
                best = Math.Max(best, score);
            }

            weakest = Math.Min(weakest, best);
            minimumSupport = Math.Min(minimumSupport, supporting.Count);
            if (minimumSupport == 0)
                return null;
        }

        // Keep the lists disjoint. The limited evidence view requires individual selection.
        var strong = weakest >= .55f && minimumSupport >= 3;
        if (limitedOnly == strong)
            return null;

        return new Comparison(observations, weakest, minimumSupport, shared, strong);
    }

    // All stored face.v1 vectors are normalized once before the comparisons.
    private static float Dot(float[] a, float[] b)
    {
        var sum = Vector<float>.Zero;
        var i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
            sum += new Vector<float>(a, i) * new Vector<float>(b, i);
        var dot = Vector.Sum(sum);
        for (; i < a.Length; i++)
            dot += a[i] * b[i];
        return dot;
    }
}
