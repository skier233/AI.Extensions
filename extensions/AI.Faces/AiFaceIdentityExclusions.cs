namespace AI.Faces;

/// <summary>
/// A pair of face identities that are known to be different people. Stored canonically (lexicographically
/// ordered, case-insensitive) so a pair is recorded once regardless of which side it was observed from.
/// </summary>
internal readonly record struct AiFaceIdentityExclusionPair(string LeftFaceKey, string RightFaceKey)
{
    public static AiFaceIdentityExclusionPair? TryCreate(string? leftFaceKey, string? rightFaceKey)
    {
        if (string.IsNullOrWhiteSpace(leftFaceKey)
            || string.IsNullOrWhiteSpace(rightFaceKey)
            || string.Equals(leftFaceKey, rightFaceKey, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        return string.Compare(leftFaceKey, rightFaceKey, StringComparison.OrdinalIgnoreCase) <= 0
            ? new AiFaceIdentityExclusionPair(leftFaceKey, rightFaceKey)
            : new AiFaceIdentityExclusionPair(rightFaceKey, leftFaceKey);
    }
}

/// <summary>
/// Symmetric "these identities cannot be the same person" lookup.
///
/// Two sources feed it, both far stronger evidence than any embedding-similarity threshold:
/// <list type="bullet">
/// <item>asset-local co-occurrence — two face clusters detected in the same frame are, by construction,
/// two people (the asset clusterer already refuses to merge them for this reason; before this the signal
/// was thrown away as soon as clusters were matched against the stored identity graph);</item>
/// <item>a user's explicit split decision, which must survive re-analysis.</item>
/// </list>
///
/// The set only ever <em>blocks</em> a merge or a match, so an empty instance reproduces the previous
/// behaviour exactly — which is what every caller without co-occurrence context (reference-pack backfill,
/// tests) passes.
/// </summary>
internal sealed class AiFaceIdentityExclusions
{
    public static readonly AiFaceIdentityExclusions Empty = new([]);

    private readonly Dictionary<string, HashSet<string>> _byFaceKey;

    private AiFaceIdentityExclusions(IEnumerable<AiFaceIdentityExclusionPair> pairs)
    {
        _byFaceKey = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var pair in pairs)
        {
            Link(pair.LeftFaceKey, pair.RightFaceKey);
            Link(pair.RightFaceKey, pair.LeftFaceKey);
        }
    }

    public bool IsEmpty => _byFaceKey.Count == 0;

    public IReadOnlyCollection<AiFaceIdentityExclusionPair> Pairs => _byFaceKey
        .SelectMany(entry => entry.Value.Select(other => AiFaceIdentityExclusionPair.TryCreate(entry.Key, other)))
        .Where(static pair => pair.HasValue)
        .Select(static pair => pair!.Value)
        .Distinct()
        .ToArray();

    public static AiFaceIdentityExclusions FromPairs(IEnumerable<AiFaceIdentityExclusionPair> pairs)
    {
        var materialized = pairs
            .Select(static pair => AiFaceIdentityExclusionPair.TryCreate(pair.LeftFaceKey, pair.RightFaceKey))
            .Where(static pair => pair.HasValue)
            .Select(static pair => pair!.Value)
            .ToArray();
        return materialized.Length == 0 ? Empty : new AiFaceIdentityExclusions(materialized);
    }

    /// <summary>True when the two identities are known to be different people.</summary>
    public bool Excludes(string? leftFaceKey, string? rightFaceKey)
        => !string.IsNullOrWhiteSpace(leftFaceKey)
           && !string.IsNullOrWhiteSpace(rightFaceKey)
           && _byFaceKey.TryGetValue(leftFaceKey, out var excluded)
           && excluded.Contains(rightFaceKey);

    public AiFaceIdentityExclusions With(IEnumerable<AiFaceIdentityExclusionPair> pairs)
        => FromPairs(Pairs.Concat(pairs));

    /// <summary>
    /// Rewrites face keys through an identity merge map so exclusions recorded against a merged-away
    /// identity keep applying to the identity it was folded into. Pairs that collapse onto themselves are
    /// dropped.
    /// </summary>
    public AiFaceIdentityExclusions Remap(IReadOnlyDictionary<string, string> mergedFaceKeyMap)
    {
        if (mergedFaceKeyMap.Count == 0 || IsEmpty)
        {
            return this;
        }

        return FromPairs(Pairs.Select(pair => new AiFaceIdentityExclusionPair(
            Resolve(pair.LeftFaceKey, mergedFaceKeyMap),
            Resolve(pair.RightFaceKey, mergedFaceKeyMap))));
    }

    private static string Resolve(string faceKey, IReadOnlyDictionary<string, string> mergedFaceKeyMap)
        => mergedFaceKeyMap.TryGetValue(faceKey, out var target) ? target : faceKey;

    private void Link(string faceKey, string otherFaceKey)
    {
        if (!_byFaceKey.TryGetValue(faceKey, out var excluded))
        {
            excluded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            _byFaceKey[faceKey] = excluded;
        }

        excluded.Add(otherFaceKey);
    }
}

/// <summary>
/// Optional context for a reconciliation pass. Both members narrow behaviour that was previously
/// unconditional:
/// <list type="bullet">
/// <item><see cref="Exclusions"/> vetoes merges between identities proven to be different people;</item>
/// <item><see cref="CurrentAssetId"/> scopes the relaxed same-asset consolidation floors to the asset
/// actually being processed. Those relaxations exist to reunite one performer fragmented across several
/// clusters of the video being analysed; leaving them switched on for every later run meant two
/// co-performers who happened to share one old video could still be merged at the relaxed floor by an
/// unrelated asset's run, long after the co-occurrence evidence was gone. A pass with no asset, such as a
/// pack import or a merge task, uses the strict same-asset floor.</item>
/// </list>
/// </summary>
internal sealed record AiFaceReconciliationContext(
    AiFaceIdentityExclusions Exclusions,
    string? CurrentAssetId,
    AiFaceLinkedPerformers? LinkedPerformers = null)
{
    public static readonly AiFaceReconciliationContext Unscoped = new(AiFaceIdentityExclusions.Empty, null);

    public bool Excludes(StoredFaceIdentity left, StoredFaceIdentity right)
        => LinkedPerformers?.MergedFaceKeys.Contains(left.FaceKey) == true
           || LinkedPerformers?.MergedFaceKeys.Contains(right.FaceKey) == true
           || Exclusions.Excludes(left.FaceKey, right.FaceKey);

    /// <summary>True when the user linked the two identities' faces to two different performers.</summary>
    public bool LinksDifferentPerformers(StoredFaceIdentity left, StoredFaceIdentity right)
        => LinkedPerformers is not null
           && LinkedPerformers.TryGet(left.FaceKey, out var leftPerformerId)
           && LinkedPerformers.TryGet(right.FaceKey, out var rightPerformerId)
           && leftPerformerId != rightPerformerId;

    /// <summary>True when the user linked both identities' faces to the same performer.</summary>
    public bool LinksSamePerformer(StoredFaceIdentity left, StoredFaceIdentity right)
        => LinkedPerformers is not null
           && LinkedPerformers.TryGet(left.FaceKey, out var leftPerformerId)
           && LinkedPerformers.TryGet(right.FaceKey, out var rightPerformerId)
           && leftPerformerId == rightPerformerId;

    /// <summary>
    /// Whether the relaxed same-asset consolidation floor may be used for this pair: only when both
    /// identities were observed in the asset being processed right now, where co-occurrence vetoes the
    /// co-performer case. Without an asset there is no such veto, and because a merged face keeps its
    /// reference, a relaxed floor would chain a reference face through one co-star after another.
    /// </summary>
    public bool AllowsSameAssetRelaxation(StoredFaceIdentity left, StoredFaceIdentity right)
        => !string.IsNullOrWhiteSpace(CurrentAssetId)
           && Contains(left, CurrentAssetId)
           && Contains(right, CurrentAssetId);

    /// <summary>
    /// Whether a link of both identities to one performer lowers their merge floor to
    /// <see cref="AiFacesSettings.LinkedPerformerConsolidationSimilarityThreshold"/>. The merge task, which
    /// screens out doubtful links first, keeps it on; a whole-graph pass uses links only to keep people apart.
    /// </summary>
    public bool LinksLowerMergeFloor { get; init; } = true;

    /// <summary>
    /// Whether an unlinked identity stays unmerged while faces of different performers match it about equally
    /// well. Asset analysis turns it on, so reconciliation does not settle a conflict that assignment left
    /// open. It is worked out from the loaded identities and links on every pass and never stored.
    /// </summary>
    public bool KeepsLinkConflictsApart { get; init; }

    private static bool Contains(StoredFaceIdentity identity, string assetId)
        => identity.AssetIds.Any(value => string.Equals(value, assetId, StringComparison.OrdinalIgnoreCase));
}

/// <summary>
/// The Cove performer each identity's face is linked to, keyed by face key. A link is a user's statement of
/// who the face is, which is stronger evidence than any embedding similarity in both directions: faces
/// linked to different performers are different people, and faces linked to the same performer are one
/// person whose looks the model split apart.
///
/// Mutable for the length of one reconciliation pass: when a merge folds a linked identity into an
/// unlinked one, the survivor carries the link, the same way the persisted Cove face takes over the
/// duplicate's performer.
/// </summary>
internal sealed class AiFaceLinkedPerformers
{
    private readonly Dictionary<string, int> _performerIdByFaceKey;

    private AiFaceLinkedPerformers(Dictionary<string, int> performerIdByFaceKey)
    {
        _performerIdByFaceKey = performerIdByFaceKey;
    }

    public int Count => _performerIdByFaceKey.Count;

    // Manual merges leave both identities in storage so undo can restore the source.
    public HashSet<string> MergedFaceKeys { get; } = new(StringComparer.OrdinalIgnoreCase);

    public static AiFaceLinkedPerformers FromLinks(IEnumerable<KeyValuePair<string, int>> links)
    {
        var map = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var (faceKey, performerId) in links)
        {
            if (!string.IsNullOrWhiteSpace(faceKey))
            {
                map[faceKey] = performerId;
            }
        }

        return new AiFaceLinkedPerformers(map);
    }

    public bool TryGet(string? faceKey, out int performerId)
    {
        performerId = 0;
        return !string.IsNullOrWhiteSpace(faceKey) && _performerIdByFaceKey.TryGetValue(faceKey, out performerId);
    }

    /// <summary>True when at least two of the faces are linked to different performers. Unlinked faces are ignored.</summary>
    public bool NameDifferentPerformers(IEnumerable<string> faceKeys)
        => faceKeys
            .Where(_performerIdByFaceKey.ContainsKey)
            .Select(faceKey => _performerIdByFaceKey[faceKey])
            .Distinct()
            .Skip(1)
            .Any();

    /// <summary>
    /// Records that <paramref name="duplicateFaceKey"/> was merged into <paramref name="targetFaceKey"/>.
    /// Returns true when the target gained a link it did not have.
    /// </summary>
    public bool Fold(string duplicateFaceKey, string targetFaceKey)
    {
        var gained = false;
        if (!_performerIdByFaceKey.ContainsKey(targetFaceKey)
            && _performerIdByFaceKey.TryGetValue(duplicateFaceKey, out var performerId))
        {
            _performerIdByFaceKey[targetFaceKey] = performerId;
            gained = true;
        }

        _performerIdByFaceKey.Remove(duplicateFaceKey);
        return gained;
    }
}
