using AI.Faces;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceIdentityReconcilerTests
{
    [Fact]
    public void Reconcile_MergesSimilarProvisionalIdentitiesAndPromotesAcrossAssets()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-0001",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Provisional,
                    ObservationCount = 3,
                    AssetIds = ["video-a"],
                    Anchors =
                    [
                        new StoredFaceAnchor
                        {
                            ModelKey = "face_embedding_torchexport",
                            QualityScore = 20.0,
                            Vector = [1f, 0f],
                        },
                    ],
                },
                new StoredFaceIdentity
                {
                    FaceKey = "face-0002",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Provisional,
                    ObservationCount = 2,
                    AssetIds = ["video-b"],
                    Anchors =
                    [
                        new StoredFaceAnchor
                        {
                            ModelKey = "face_embedding_torchexport",
                            QualityScore = 18.0,
                            Vector = [0.999f, 0.001f],
                        },
                    ],
                },
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(StoredFaceIdentityLifecycle.Promoted, identity.LifecycleStatus);
        Assert.Equal("multi-asset", identity.PromotionReason);
        Assert.Equal(5, identity.ObservationCount);
        Assert.Equal(2, identity.AssetIds.Count);
        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal(1, report.EvidencePromotedIdentityCount);
    }

    [Theory]
    [InlineData(0.4, 0.9, "video-b", 31.5)]
    [InlineData(0.9, 0.4, "video-a", null)]
    public void Reconcile_MergeKeepsTheBetterCoverWithItsOwnTimestamp(double targetCoverQuality, double duplicateCoverQuality, string expectedAsset, double? expectedSeconds)
    {
        // A cover's file, box and timestamp describe one sample. A merge must move them together, or a video
        // timestamp from one file ends up paired with another file.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CoverIdentity("face-0001", "video-a", new StoredBoundingBox(0.1, 0.1, 0.2, 0.2), seconds: null, targetCoverQuality, [1f, 0f]),
                CoverIdentity("face-0002", "video-b", new StoredBoundingBox(0.3, 0.3, 0.5, 0.5), seconds: 31.5, duplicateCoverQuality, [0.999f, 0.001f]),
            ],
        };

        new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(expectedAsset, identity.CoverAssetId);
        Assert.Equal(expectedSeconds, identity.CoverObservedAtSeconds);
        Assert.Equal(Math.Max(targetCoverQuality, duplicateCoverQuality), identity.CoverQualityScore);
    }

    private static StoredFaceIdentity CoverIdentity(string faceKey, string coverAssetId, StoredBoundingBox box, double? seconds, double coverQuality, List<float> vector)
        => new()
        {
            FaceKey = faceKey,
            LifecycleStatus = StoredFaceIdentityLifecycle.Provisional,
            ObservationCount = 2,
            AssetIds = [coverAssetId],
            CoverAssetId = coverAssetId,
            CoverBoundingBox = box,
            CoverObservedAtSeconds = seconds,
            CoverQualityScore = coverQuality,
            Anchors = [new StoredFaceAnchor { ModelKey = "face_embedding_torchexport", QualityScore = 20.0, Vector = vector }],
        };

    [Fact]
    public void Reconcile_DoesNotMergeDifferentPromotedUnknownIdentities()
    {
        // Cross-asset promoted identities below the promoted consolidation floor stay separate —
        // lookalikes commonly score in this range.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_MergesNearIdenticalPromotedUnknownIdentitiesAcrossAssets()
    {
        // The same performer split across disjoint videos produces two promoted identities with
        // near-identical anchors; those must merge above the promoted consolidation floor.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.999f, 0.0447f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0002"]);
    }

    [Fact]
    public void Reconcile_MergesHighConfidenceSameAssetPromotedUnknownFragments()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0002", [0.999f, 0.001f], "video-5634"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0002"]);
    }

    [Fact]
    public void Reconcile_MergesSameAssetReferenceBackedFragmentAtIdentityThreshold()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634", "ref-zazie", "Zazie Skymm", "reference"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f], "video-5634"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, ProcessingAsset("video-5634"));

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0002"]);
    }

    [Fact]
    public void Reconcile_MergesSameAssetAnonymousVideoEvidenceFragmentsWithoutReferencePack()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 4,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0003", [0.52f, 0.3f, 0.7997499f], "video-5634"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, ProcessingAsset("video-5634"));

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(2, report.MergedIdentityCount);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0002"]);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0003"]);
    }

    [Fact]
    public void Reconcile_MergesSameAssetDuplicateReferenceIdentitiesBelowConsolidationThreshold()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634", "ref-tiffany", "Tiffany Tatum", "reference"),
                CreatePromotedIdentity("face-0002", [0.61f, 0.792401f], "video-5634", "ref-tiffany", "Tiffany Tatum", "reference"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, ProcessingAsset("video-5634"));

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", identity.FaceKey);
        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal("face-0001", report.MergedFaceKeyMap["face-0002"]);
    }

    [Fact]
    public void Reconcile_KeepsAnExcludedPairApartWhenOneFoldsIntoAThirdFace()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-1"),
                CreatePromotedIdentity("face-0002", [1f, 0f], "video-2"),
                CreatePromotedIdentity("face-0003", [0.8f, 0.6f], "video-3"),
            ],
        };
        var context = new AiFaceReconciliationContext(
            AiFaceIdentityExclusions.FromPairs([new("face-0002", "face-0003")]), null);
        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false, context);

        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal(2, snapshot.Identities.Count);
    }

    [Fact]
    public void Reconcile_DoesNotMergeIdentitiesProvenToBeDifferentPeople()
    {
        // Same shape as the same-asset fragment merge above, except co-occurrence in the asset's frames
        // proves these are two performers. The relaxed floor must not reach them.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0002", [0.999f, 0.001f], "video-5634"),
            ],
        };

        var context = new AiFaceReconciliationContext(
            AiFaceIdentityExclusions.FromPairs([new AiFaceIdentityExclusionPair("face-0001", "face-0002")]),
            "video-5634");
        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, context);

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_DoesNotApplyRelaxedSameAssetFloorWhenProcessingADifferentAsset()
    {
        // The relaxed same-asset floors exist to reunite fragments of the asset being processed. Once
        // that run is over the evidence is gone, so a later asset's run must hold the pair to the strict
        // same-asset floor rather than merging two co-performers it knows nothing about.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f], "video-5634"),
            ],
        };

        var context = new AiFaceReconciliationContext(AiFaceIdentityExclusions.Empty, "video-9001");
        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, context);

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_StillRelaxesSameAssetFloorWhileProcessingThatAsset()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f], "video-5634"),
            ],
        };

        var context = new AiFaceReconciliationContext(AiFaceIdentityExclusions.Empty, "video-5634");
        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, context);

        Assert.Single(snapshot.Identities);
        Assert.Equal(1, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_MergesFacesLinkedToTheSamePerformerAtTheLinkedFloor()
    {
        // Two looks of one performer in different videos score well below the promoted floor (0.70),
        // but the user linked both to that performer, so the linked floor applies.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.45f, 0.893f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7)));

        Assert.Single(snapshot.Identities);
        Assert.Equal(1, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_DoesNotMergeLinkedFacesBelowTheLinkedFloor()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.2f, 0.98f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7)));

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_KeepsTheMergedFragmentsDifferentLookAmongTheAnchors()
    {
        // The main face holds twelve sharp anchors of one look; the fragment it absorbs adds a softer anchor
        // of a second look. Keeping the twelve sharpest would drop the only anchor of that look, so the next
        // video showing it would start yet another face.
        var main = CreatePromotedIdentity("face-0001", [1f, 0f, 0f]);
        main.ObservationCount = 400;
        main.Anchors = Enumerable.Range(0, 12)
            .Select(static index => new StoredFaceAnchor { ModelKey = "m", QualityScore = 30 - index, Vector = [1f, 0.01f * index, 0f] })
            .ToList();
        var fragment = CreatePromotedIdentity("face-0002", [0.45f, 0f, 0.893f]);
        fragment.Anchors[0].QualityScore = 5;
        var snapshot = new FaceIdentitySnapshot { NextIdentityOrdinal = 3, Identities = [main, fragment] };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7)));

        Assert.Equal(1, report.MergedIdentityCount);
        var merged = Assert.Single(snapshot.Identities);
        Assert.Equal(12, merged.Anchors.Count);
        Assert.Contains(merged.Anchors, static anchor => anchor.Vector[2] > 0.5f);
    }

    [Fact]
    public void Reconcile_KeepsTheLargerFaceAsTheMainOneWhenOnlyALinkedFragmentHasAReferenceMatch()
    {
        var main = CreatePromotedIdentity("face-0001", [1f, 0f]);
        main.ObservationCount = 400;
        var fragment = CreatePromotedIdentity("face-0002", [0.55f, 0.835f], referenceExternalId: "ref-performer", label: "Performer");
        var snapshot = new FaceIdentitySnapshot { NextIdentityOrdinal = 3, Identities = [main, fragment] };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7)));

        Assert.Equal(1, report.MergedIdentityCount);
        var merged = Assert.Single(snapshot.Identities);
        Assert.Equal("face-0001", merged.FaceKey);
        // The main face had no reference of its own, so it takes the fragment's.
        Assert.Equal("ref-performer", merged.ReferenceExternalId);
    }

    [Fact]
    public void Reconcile_LetsALinkToTheSamePerformerOutrankConflictingReferenceMatches()
    {
        // The smaller face was once matched to another person's reference, when it was mostly that person;
        // the user linked it to the performer of the main face, so the stale reference match no longer
        // keeps the two apart, and the merged face keeps the main face's reference.
        var main = CreatePromotedIdentity("face-0001", [1f, 0f], referenceExternalId: "ref-performer", label: "Performer");
        main.ObservationCount = 400;
        var fragment = CreatePromotedIdentity("face-0002", [0.55f, 0.835f], referenceExternalId: "ref-someone-else", label: "Someone else");
        var linkedSnapshot = new FaceIdentitySnapshot { NextIdentityOrdinal = 3, Identities = [main, fragment] };

        var report = new AiFaceIdentityReconciler().Reconcile(
            linkedSnapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7)));

        Assert.Equal(1, report.MergedIdentityCount);
        var merged = Assert.Single(linkedSnapshot.Identities);
        Assert.Equal("face-0001", merged.FaceKey);
        Assert.Equal("ref-performer", merged.ReferenceExternalId);

        // Without the link, conflicting reference matches still keep near-identical faces apart.
        var unlinkedSnapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], referenceExternalId: "ref-performer"),
                CreatePromotedIdentity("face-0002", [0.999f, 0.001f], referenceExternalId: "ref-someone-else"),
            ],
        };
        var unlinkedReport = new AiFaceIdentityReconciler().Reconcile(
            unlinkedSnapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7)));
        Assert.Equal(0, unlinkedReport.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_NeverMergesFacesLinkedToDifferentPerformers()
    {
        // Near-identical embeddings, but the user linked the faces to two different performers.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.999f, 0.001f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 8)));

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_DoesNotRelaxTheFloorWhenOnlyOneFaceIsLinked()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f]),
                CreatePromotedIdentity("face-0002", [0.45f, 0.893f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7)));

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_FoldsEveryLooseFragmentOfAPerformerIntoItsMainFace()
    {
        // The shape seen in real libraries: one main face and many fragments that each resemble the
        // main face loosely (about 0.45) and one another even less.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 5,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f, 0f]),
                CreatePromotedIdentity("face-0002", [0.45f, 0.893f, 0f]),
                CreatePromotedIdentity("face-0003", [0.45f, -0.893f, 0f]),
                CreatePromotedIdentity("face-0004", [0.45f, 0f, 0.893f]),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false,
            LinkedContext(("face-0001", 7), ("face-0002", 7), ("face-0003", 7), ("face-0004", 7)));

        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal(4, identity.Anchors.Count);
        Assert.Equal(3, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_KeepsSameAssetReferenceFragmentApartWithoutProcessedAsset()
    {
        // A pack import has no asset and no co-occurrence evidence: a reference face and a co-star from one
        // shared video at 0.55 stay apart, held to the strict same-asset floor.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634", "ref-zazie", "Zazie Skymm", "reference"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f], "video-5634"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, referencePack: null, new AiFacesSettings());

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_KeepsSameAssetReferenceFragmentApartWhenAnotherAssetIsProcessed()
    {
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f], "video-5634", "ref-zazie", "Zazie Skymm", "reference"),
                CreatePromotedIdentity("face-0002", [0.55f, 0.8351647f], "video-5634"),
            ],
        };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: true, ProcessingAsset("video-9999"));

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    [Fact]
    public void Reconcile_UsesLinksOnlyToKeepPeopleApartWhenTheyDoNotLowerTheFloor()
    {
        // Linked to one performer at 0.45: the merge task's linked floor (0.40) would merge them, a
        // whole-graph pass that does not lower the floor must not.
        var snapshot = new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 5,
            Identities =
            [
                CreatePromotedIdentity("face-0001", [1f, 0f, 0f]),
                CreatePromotedIdentity("face-0002", [0.45f, 0.893f, 0f]),
                CreatePromotedIdentity("face-0003", [0.95f, 0f, 0.3122f]),
            ],
        };
        var context = LinkedContext(("face-0001", 7), ("face-0002", 7), ("face-0003", 8)) with { LinksLowerMergeFloor = false };

        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot, referencePack: null, new AiFacesSettings(), applyReferenceMatches: false, context);

        Assert.Equal(3, snapshot.Identities.Count);
        Assert.Equal(0, report.MergedIdentityCount);
    }

    private static AiFaceReconciliationContext ProcessingAsset(string assetId)
        => new(AiFaceIdentityExclusions.Empty, assetId);

    private static AiFaceReconciliationContext LinkedContext(params (string FaceKey, int PerformerId)[] links)
        => new(
            AiFaceIdentityExclusions.Empty,
            CurrentAssetId: null,
            AiFaceLinkedPerformers.FromLinks(links.Select(static link => new KeyValuePair<string, int>(link.FaceKey, link.PerformerId))));

    [Fact]
    public void Reconcile_NeverMergesIdentitiesStoredAsSeenTogether()
    {
        // Close enough to merge at the promoted floor, but an earlier file showed both in one frame.
        var left = CreatePromotedIdentity("face-a", [1f, 0f]);
        var right = CreatePromotedIdentity("face-b", [0.95f, 0.3122499f]);
        var snapshot = new FaceIdentitySnapshot { NextIdentityOrdinal = 3, Identities = [left, right] };
        snapshot.AddSeenTogether([new AiFaceIdentityExclusionPair("face-b", "face-a")]);

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, null, new AiFacesSettings(), applyReferenceMatches: false);

        Assert.Equal(0, report.MergedIdentityCount);
        Assert.Equal(2, snapshot.Identities.Count);
    }

    [Fact]
    public void Reconcile_MovesSeenTogetherPairsOntoTheSurvivingIdentity()
    {
        // face-c merges into face-a; face-b was seen with face-c, so it is now known to differ from face-a.
        var survivor = CreatePromotedIdentity("face-a", [1f, 0f]);
        survivor.ObservationCount = 10;
        var other = CreatePromotedIdentity("face-b", [0f, 1f]);
        var duplicate = CreatePromotedIdentity("face-c", [0.99f, 0.1410674f]);
        var snapshot = new FaceIdentitySnapshot { NextIdentityOrdinal = 4, Identities = [survivor, other, duplicate] };
        snapshot.AddSeenTogether([new AiFaceIdentityExclusionPair("face-b", "face-c")]);

        var report = new AiFaceIdentityReconciler().Reconcile(snapshot, null, new AiFacesSettings(), applyReferenceMatches: false);

        Assert.Equal(1, report.MergedIdentityCount);
        Assert.Equal("face-a", report.MergedFaceKeyMap["face-c"]);
        Assert.Equal([new AiFaceIdentityExclusionPair("face-a", "face-b")], snapshot.SeenTogether);
    }

    private static StoredFaceIdentity CreatePromotedIdentity(
        string faceKey,
        IReadOnlyList<float> vector,
        string? assetId = null,
        string? referenceExternalId = null,
        string? label = null,
        string? promotionReason = null)
        => new()
        {
            FaceKey = faceKey,
            Label = label,
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = promotionReason ?? "video-evidence",
            ReferenceExternalId = referenceExternalId,
            ReferenceDisplayName = label,
            ObservationCount = 4,
            AssetIds = [assetId ?? $"asset-{faceKey}"],
            Anchors =
            [
                new StoredFaceAnchor
                {
                    ModelKey = "face_embedding_torchexport",
                    QualityScore = 20.0,
                    Vector = vector.ToList(),
                },
            ],
        };
}