namespace AI.Faces;

internal static class StoredFaceIdentityLifecycle
{
    public const string Provisional = "provisional";

    public const string Promoted = "promoted";
}

internal sealed class FaceIdentitySnapshot
{
    public int NextIdentityOrdinal { get; set; } = 1;

    public List<StoredFaceIdentity> Identities { get; set; } = [];

    /// <summary>
    /// Pairs of identities that were detected in the same frame of some video or image, so are two people
    /// whatever their embeddings say. Holds every stored pair that names a loaded identity. Reconciliation
    /// never merges such a pair, and a merge moves the duplicate's pairs onto the survivor.
    /// </summary>
    public HashSet<AiFaceIdentityExclusionPair> SeenTogether { get; set; } = [];

    /// <summary>Records identities proven to be different people. Pairs naming one identity twice are ignored.</summary>
    public void AddSeenTogether(IEnumerable<AiFaceIdentityExclusionPair> pairs)
    {
        foreach (var pair in pairs)
        {
            if (AiFaceIdentityExclusionPair.TryCreate(pair.LeftFaceKey, pair.RightFaceKey) is { } canonical)
            {
                SeenTogether.Add(canonical);
            }
        }
    }

    /// <summary>Moves the merged-away identity's pairs onto the identity it was folded into.</summary>
    public void FoldSeenTogether(string duplicateFaceKey, string targetFaceKey)
    {
        var moved = SeenTogether
            .Where(pair => string.Equals(pair.LeftFaceKey, duplicateFaceKey, StringComparison.OrdinalIgnoreCase)
                || string.Equals(pair.RightFaceKey, duplicateFaceKey, StringComparison.OrdinalIgnoreCase))
            .ToArray();
        foreach (var pair in moved)
        {
            SeenTogether.Remove(pair);
            var other = string.Equals(pair.LeftFaceKey, duplicateFaceKey, StringComparison.OrdinalIgnoreCase)
                ? pair.RightFaceKey
                : pair.LeftFaceKey;
            if (AiFaceIdentityExclusionPair.TryCreate(targetFaceKey, other) is { } remapped)
            {
                SeenTogether.Add(remapped);
            }
        }
    }
}

internal sealed class StoredFaceIdentity
{
    public string FaceKey { get; set; } = string.Empty;

    public string? Label { get; set; }

    public string LifecycleStatus { get; set; } = StoredFaceIdentityLifecycle.Provisional;

    public string? PromotionReason { get; set; }

    public string? ReferenceExternalId { get; set; }

    public string? ReferenceDisplayName { get; set; }

    public string? ReferencePackId { get; set; }

    public int? ReferenceSuggestionId { get; set; }

    public double QualityScore { get; set; }

    public string? CoverAssetId { get; set; }

    public StoredBoundingBox? CoverBoundingBox { get; set; }

    // When the cover sample is a video frame, its time in CoverAssetId; null for stills, and for video samples stored
    // before the time was recorded.
    public double? CoverObservedAtSeconds { get; set; }

    public double CoverQualityScore { get; set; }

    public int ObservationCount { get; set; }

    public List<string> AssetIds { get; set; } = [];

    public List<StoredFaceAnchor> Anchors { get; set; } = [];
}

internal sealed class StoredFaceAnchor
{
    public string ModelKey { get; set; } = string.Empty;

    public double QualityScore { get; set; }

    public List<float> Vector { get; set; } = [];

    /// <summary>The video or image this anchor was taken from; null for anchors stored before this was recorded.</summary>
    public string? AssetId { get; set; }
}

internal sealed record StoredBoundingBox(double X1, double Y1, double X2, double Y2);
