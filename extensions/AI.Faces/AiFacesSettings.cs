using System.Text.Json;

using Cove.Plugins;

namespace AI.Faces;

internal sealed class AiFacesSettings
{
    public const double DefaultDetectionKeyframeIoUThreshold = 0.86;

    public const int DefaultMaxDetectionKeyframesPerTrack = 18;

    public const double DefaultDetectionKeyframeMaxGapSeconds = 2.5;

    // Cosine floor for attaching a track to an existing identity. Wrong-person absorption is far
    // harder to undo than a duplicate identity (duplicates auto-merge later; a polluted identity
    // attracts more of the wrong person), so this errs toward splitting.
    public double IdentityMatchThreshold { get; set; } = 0.50;

    public double IdentityAmbiguityMargin { get; set; } = 0.05;

    public double AssetClusterSimilarityThreshold { get; set; } = 0.48;

    public double AssetClusterAmbiguityMargin { get; set; } = 0.02;

    public double ReferenceMatchThreshold { get; set; } = 0.58;

    public double ReferenceAmbiguityMargin { get; set; } = 0.03;

    // A face must accumulate at least this many seconds of screen time in a video before it is marked
    // present (listed under "Faces in this video", given a timeline segment, etc.). Brief appearances
    // are usually a single mis-attributed detection lumped onto the wrong identity, or an incidental
    // cameo in an intro/outro clip — neither is worth surfacing as "this person is in this video".
    // For very short videos the effective floor is capped at half the duration so a legitimately short
    // clip still surfaces its main face. Images are a single frame and are never gated. Set to 0 to
    // disable.
    public double MinimumVideoFacePresenceSeconds { get; set; } = 8.0;

    public int PromotionMinimumVideoSamples { get; set; } = 24;

    public double PromotionMinimumVideoEvidenceSeconds { get; set; } = 24.0;

    public int PromotionMinimumSparseVideoSamples { get; set; } = 2;

    public double SparseVideoPromotionFrameIntervalSeconds { get; set; } = 10.0;

    public double PromotionMinimumSparseVideoSampleCoverageRatio { get; set; } = 0.10;

    public double ConsolidationSimilarityThreshold { get; set; } = 0.54;

    public double ConsolidationSameAssetSimilarityThreshold { get; set; } = 0.72;

    // Two identities that are both already promoted (user-visible Cove faces) and share no asset can
    // still be the same person split across different videos. They merge only above this stricter
    // floor, since merging visible faces is a heavier action than merging provisional state.
    //
    // 0.60: replaying every stored face of a real library with no performer links, 0.70 merged no pair at
    // all, so one person seen in many videos stayed many faces. 0.60 merged 283 pairs; of the 100 an answer
    // key could check, none joined two people, and none joined faces seen in the same frame. 0.55 merged 730
    // with 3 wrong, so 0.60 is the lowest floor that stayed clean.
    public double ConsolidationPromotedSimilarityThreshold { get; set; } = 0.60;

    /// <summary>
    /// Which defaults the stored settings were last brought up to. Settings are stored whole, so a changed
    /// default only reaches an existing install through <see cref="Upgrade"/>.
    /// </summary>
    public int SettingsRevision { get; set; } = CurrentSettingsRevision;

    internal const int CurrentSettingsRevision = 1;

    /// <summary>Moves values still at a superseded default to the new default; values the user chose stay.</summary>
    public AiFacesSettings Upgrade()
    {
        if (SettingsRevision < 1 && Math.Abs(ConsolidationPromotedSimilarityThreshold - 0.70) < 1e-9)
        {
            ConsolidationPromotedSimilarityThreshold = 0.60;
        }

        SettingsRevision = CurrentSettingsRevision;
        return this;
    }

    // Two identities whose faces the user linked to the same performer are known to be one person, so they
    // merge at this lower floor instead of the promoted one. In a real library the same performer's looks
    // score about 0.4-0.65 against each other while different performers rarely exceed 0.3, so the floor
    // only has to keep apart a face whose link is itself a mistake.
    public double LinkedPerformerConsolidationSimilarityThreshold { get; set; } = 0.40;

    // A linked face takes part in merging its performer's faces only when more than half of its snapshots
    // reach this similarity to a snapshot of the performer's main face. Different people score below about
    // 0.26 (p99) and the same person mostly 0.4-0.65, so a face that fails is a mislink or a mix of people.
    public double LinkedPerformerResemblanceThreshold { get; set; } = 0.30;

    // A stored track embedding may become one of a face's snapshots when its face snapshots are rebuilt only
    // when its ArcFace norm reaches this. Low-norm embeddings are blurred, small or turned-away faces that
    // resemble many people a little; below about 16 they add little and risk matching others. Measured on a
    // dev library, 16 kept nearly all the recognition gained by choosing snapshots for coverage, while the
    // AI run's own floor of 18 gave up a sixth of it.
    public double AnchorMinimumEmbeddingNorm { get; set; } = 16.0;

    // When the user marks a face "not present" on a video/image, the face's other occurrences are
    // partitioned so the wrong-person ones can be split off. An occurrence joins the split-off bucket
    // only when its similarity to the marked exemplar clears this floor and it is clearly closer to the
    // exemplar than to the face's retained identity. Higher = more conservative (less likely to yank a
    // borderline-but-correct occurrence off the face).
    public double NotPresentSplitSimilarityThreshold { get; set; } = 0.50;

    public double ConsolidationAmbiguityMargin { get; set; } = 0.03;

    public double DetectionKeyframeIoUThreshold { get; set; } = DefaultDetectionKeyframeIoUThreshold;

    public int MaxDetectionKeyframesPerTrack { get; set; } = DefaultMaxDetectionKeyframesPerTrack;

    public double DetectionKeyframeMaxGapSeconds { get; set; } = DefaultDetectionKeyframeMaxGapSeconds;

    // When accepting a reference (metadata-server) face match that resolves to an existing local
    // performer, also scrape/pull that performer's metadata from the originating server to keep it up to
    // date. The originating site's remote id is recorded on the performer regardless of this setting.
    public bool UpdateExistingPerformersFromMetadataServers { get; set; } = true;

    public AiFacesSettings Normalize()
    {
        IdentityMatchThreshold = Math.Clamp(IdentityMatchThreshold, 0.0, 1.0);
        IdentityAmbiguityMargin = Math.Clamp(IdentityAmbiguityMargin, 0.0, 1.0);
        AssetClusterSimilarityThreshold = Math.Clamp(AssetClusterSimilarityThreshold, 0.0, 1.0);
        AssetClusterAmbiguityMargin = Math.Clamp(AssetClusterAmbiguityMargin, 0.0, 1.0);
        ReferenceMatchThreshold = Math.Clamp(ReferenceMatchThreshold, 0.0, 1.0);
        ReferenceAmbiguityMargin = Math.Clamp(ReferenceAmbiguityMargin, 0.0, 1.0);
        MinimumVideoFacePresenceSeconds = Math.Clamp(MinimumVideoFacePresenceSeconds, 0.0, 3600.0);
        PromotionMinimumVideoSamples = Math.Clamp(PromotionMinimumVideoSamples, 1, 1000);
        PromotionMinimumVideoEvidenceSeconds = Math.Clamp(PromotionMinimumVideoEvidenceSeconds, 0.0, 3600.0);
        PromotionMinimumSparseVideoSamples = Math.Clamp(PromotionMinimumSparseVideoSamples, 1, 1000);
        SparseVideoPromotionFrameIntervalSeconds = Math.Clamp(SparseVideoPromotionFrameIntervalSeconds, 1.0, 3600.0);
        PromotionMinimumSparseVideoSampleCoverageRatio = Math.Clamp(PromotionMinimumSparseVideoSampleCoverageRatio, 0.0, 1.0);
        ConsolidationSimilarityThreshold = Math.Clamp(ConsolidationSimilarityThreshold, 0.0, 1.0);
        ConsolidationSameAssetSimilarityThreshold = Math.Clamp(ConsolidationSameAssetSimilarityThreshold, 0.0, 1.0);
        ConsolidationPromotedSimilarityThreshold = Math.Clamp(ConsolidationPromotedSimilarityThreshold, 0.0, 1.0);
        LinkedPerformerConsolidationSimilarityThreshold = Math.Clamp(LinkedPerformerConsolidationSimilarityThreshold, 0.0, 1.0);
        LinkedPerformerResemblanceThreshold = Math.Clamp(LinkedPerformerResemblanceThreshold, 0.0, 1.0);
        AnchorMinimumEmbeddingNorm = Math.Clamp(AnchorMinimumEmbeddingNorm, 0.0, 100.0);
        NotPresentSplitSimilarityThreshold = Math.Clamp(NotPresentSplitSimilarityThreshold, 0.0, 1.0);
        ConsolidationAmbiguityMargin = Math.Clamp(ConsolidationAmbiguityMargin, 0.0, 1.0);
        DetectionKeyframeIoUThreshold = Math.Clamp(DetectionKeyframeIoUThreshold, 0.0, 1.0);
        MaxDetectionKeyframesPerTrack = Math.Clamp(MaxDetectionKeyframesPerTrack, 1, 60);
        DetectionKeyframeMaxGapSeconds = Math.Clamp(DetectionKeyframeMaxGapSeconds, 0.0, 60.0);
        return this;
    }

    private static readonly JsonSerializerOptions ChangeSerializerOptions = new(JsonSerializerDefaults.Web);

    /// <summary>
    /// These settings with the given changes applied: a JSON object naming only the settings to change. A
    /// setting it does not name keeps its value, so a settings page that shows a few of them cannot reset the
    /// rest to their defaults by saving. Names it does not know are ignored.
    /// </summary>
    public AiFacesSettings WithChanges(JsonElement changes)
    {
        if (changes.ValueKind != JsonValueKind.Object)
        {
            throw new JsonException("AI Faces settings must be a JSON object.");
        }

        var values = JsonSerializer.SerializeToNode(this, ChangeSerializerOptions)!.AsObject();
        foreach (var change in changes.EnumerateObject())
        {
            var name = values.Select(static entry => entry.Key)
                .FirstOrDefault(key => string.Equals(key, change.Name, StringComparison.OrdinalIgnoreCase));
            if (name is not null && change.Value.ValueKind != JsonValueKind.Null)
            {
                values[name] = System.Text.Json.Nodes.JsonNode.Parse(change.Value.GetRawText());
            }
        }

        return values.Deserialize<AiFacesSettings>(ChangeSerializerOptions)!.Normalize();
    }
}

internal interface IAiFacesSettingsStore
{
    Task<AiFacesSettings> LoadAsync(CancellationToken ct = default);

    Task SaveAsync(AiFacesSettings settings, CancellationToken ct = default);
}

internal static class AiFacesSettingsRuntime
{
    private static IAiFacesSettingsStore _store = new NullAiFacesSettingsStore();

    public static void Attach(IAiFacesSettingsStore store)
    {
        _store = store ?? new NullAiFacesSettingsStore();
    }

    public static Task<AiFacesSettings> LoadAsync(CancellationToken ct = default)
        => _store.LoadAsync(ct);

    private sealed class NullAiFacesSettingsStore : IAiFacesSettingsStore
    {
        public Task<AiFacesSettings> LoadAsync(CancellationToken ct = default)
            => Task.FromResult(new AiFacesSettings().Normalize());

        public Task SaveAsync(AiFacesSettings settings, CancellationToken ct = default)
            => Task.CompletedTask;
    }
}

internal sealed class StoreBackedAiFacesSettingsStore : IAiFacesSettingsStore
{
    private const string StoreKey = "settings";

    private static readonly JsonSerializerOptions SerializerOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = false,
    };

    private IExtensionStore? _store;

    public void Attach(IExtensionStore store)
    {
        _store = store;
    }

    public async Task<AiFacesSettings> LoadAsync(CancellationToken ct = default)
    {
        if (_store is null)
        {
            return new AiFacesSettings().Normalize();
        }

        var payload = await _store.GetAsync(StoreKey, ct);
        if (string.IsNullOrWhiteSpace(payload))
        {
            return new AiFacesSettings().Normalize();
        }

        // A payload saved before revisions existed has none, so it reads as revision 0.
        using var document = JsonDocument.Parse(payload);
        var settings = JsonSerializer.Deserialize<AiFacesSettings>(payload, SerializerOptions) ?? new AiFacesSettings();
        if (!document.RootElement.TryGetProperty("settingsRevision", out _))
        {
            settings.SettingsRevision = 0;
        }

        return settings.Upgrade().Normalize();
    }

    public Task SaveAsync(AiFacesSettings settings, CancellationToken ct = default)
    {
        if (_store is null)
        {
            return Task.CompletedTask;
        }

        var normalized = settings.Normalize();
        var payload = JsonSerializer.Serialize(normalized, SerializerOptions);
        return _store.SetAsync(StoreKey, payload, ct);
    }
}