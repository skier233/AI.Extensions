using AI.Extensions.Abstractions;

using AI.Faces;

using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;

using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFacesPreparationServiceTests
{
    [Fact]
    public async Task Prepare_DoesNotCreateIdentityForLowQualityUnmatchedFace()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        var request = BuildImageRequest(
            "image-1",
            detectionScore: 0.45,
            embeddingNorm: 12.0,
            vector: [1f, 0f]);

        var batch = await service.PrepareAsync(request);

        Assert.Empty(batch.Faces);
        Assert.Single(batch.Detections);
        Assert.Empty((await store.LoadAsync()).Identities);
    }

    [Theory]
    [InlineData(false, 2)]
    [InlineData(true, 3)]
    public async Task Prepare_NeverMergesIdentitiesWhoseFacesAreLinkedToDifferentPerformers(bool linkedToDifferentPerformers, int expectedIdentities)
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            Identities =
            [
                PromotedIdentity("face-0001", [1f, 0f, 0f]),
                PromotedIdentity("face-0002", [0.999f, 0.04f, 0f]),
            ],
        });
        var links = linkedToDifferentPerformers
            ? AiFaceLinkedPerformers.FromLinks([new("face-0001", 1), new("face-0002", 2)])
            : null;
        var service = CreateService(store, ShortVideoPromotionSettings(), linkedPerformers: links);

        await service.PrepareAsync(BuildImageRequest("image-other", 0.95, 24.0, [0f, 0f, 1f]));

        Assert.Equal(expectedIdentities, (await store.LoadAsync()).Identities.Count);
    }

    // Identity i is face-000{i+1}. It scores scores[i] against the query and 0.56 against every other identity,
    // so all of them pass as duplicates of each other. Performer 0 means the face has no link.
    [Theory]
    // Close faces of different performers: neither gets the query.
    [InlineData(new[] { 0.57, 0.56 }, new[] { 1, 2 }, "face-0003")]
    // Close faces of one performer, or without two conflicting links: the best one gets it.
    [InlineData(new[] { 0.57, 0.56 }, new[] { 1, 1 }, "face-0001")]
    [InlineData(new[] { 0.57, 0.56 }, new[] { 0, 0 }, "face-0001")]
    [InlineData(new[] { 0.57, 0.56 }, new[] { 1, 0 }, "face-0001")]
    [InlineData(new[] { 0.57, 0.56 }, new[] { 0, 2 }, "face-0001")]
    // The conflict is between two rivals of an unlinked best face.
    [InlineData(new[] { 0.57, 0.56, 0.55 }, new[] { 0, 1, 2 }, "face-0004")]
    // A rival outside the margin is no conflict.
    [InlineData(new[] { 0.63, 0.57 }, new[] { 1, 2 }, "face-0001")]
    [InlineData(new[] { 0.57, 0.56, 0.51 }, new[] { 1, 1, 2 }, "face-0001")]
    // Above the 0.60 promoted merge floor, the final reconciliation must not absorb the new face either.
    [InlineData(new[] { 0.63, 0.62 }, new[] { 1, 2 }, "face-0003")]
    [InlineData(new[] { 0.62, 0.63 }, new[] { 1, 2 }, "face-0003")]
    [InlineData(new[] { 0.63, 0.62, 0.61 }, new[] { 0, 1, 2 }, "face-0004")]
    // Nor may a weaker match outside the margin, which would settle the conflict by the back door.
    [InlineData(new[] { 0.67, 0.66, 0.61 }, new[] { 1, 2, 1 }, "face-0004")]
    public async Task Prepare_KeepsNewFaceSeparateWhenCloseMatchesAreLinkedToDifferentPerformers(
        double[] scores, int[] performerIds, string expectedFaceKey)
    {
        var (store, service, request) = await CreateLinkConflictAsync(scores, performerIds);
        var faceKeys = (await store.LoadAsync()).Identities.Select(static identity => identity.FaceKey).ToArray();

        var batch = await service.PrepareAsync(request);

        Assert.Equal(expectedFaceKey, Assert.Single(batch.Faces).FaceKey);
        Assert.Equal(expectedFaceKey, Assert.Single(batch.Detections).RefKey);
        Assert.Equal(expectedFaceKey, Assert.Single(batch.FaceAppearances).RefKey);

        var snapshot = await store.LoadAsync();
        Assert.Equal(
            faceKeys.Append(expectedFaceKey).Distinct().Order(),
            snapshot.Identities.Select(static identity => identity.FaceKey).Order());
        Assert.Equal(
            expectedFaceKey,
            Assert.Single(snapshot.Identities, static identity => identity.AssetIds.Contains("image-query")).FaceKey);

        // The conflict is no proof that these are different people, so nothing is kept for later runs.
        Assert.Empty(snapshot.SeenTogether);
    }

    // A second run of the same image starts with the separate face stored. Seen from either linked face it is an
    // uncontested match, because the other linked face is vetoed, so the first pass must look from its side too.
    // The observation count decides which face would survive a merge: 1 the linked face, 10 the separate one.
    [Theory]
    [InlineData(new[] { 0.63, 0.62 }, new[] { 1, 2 }, 1)]
    [InlineData(new[] { 0.63, 0.62 }, new[] { 1, 2 }, 10)]
    [InlineData(new[] { 0.62, 0.63 }, new[] { 1, 2 }, 1)]
    // Within the identity margin (0.05) that caused the conflict, but outside the consolidation margin (0.03).
    [InlineData(new[] { 0.66, 0.62 }, new[] { 1, 2 }, 1)]
    // The best face has no link, and a weaker third candidate is above the merge floor.
    [InlineData(new[] { 0.63, 0.62, 0.61 }, new[] { 0, 1, 2 }, 1)]
    [InlineData(new[] { 0.67, 0.66, 0.61 }, new[] { 1, 2, 1 }, 1)]
    public async Task Prepare_ReanalysisKeepsFaceSeparateWhileItsMatchesAreLinkedToDifferentPerformers(
        double[] scores, int[] performerIds, int separateFaceObservations)
    {
        var (store, service, request) = await CreateLinkConflictAsync(scores, performerIds);
        var separateFaceKey = Assert.Single((await service.PrepareAsync(request)).Faces).FaceKey;
        var stored = await store.LoadAsync();
        var storedFaceKeys = stored.Identities.Select(static identity => identity.FaceKey).Order().ToArray();
        Assert.Equal(scores.Length + 1, storedFaceKeys.Length);
        Assert.Single(stored.Identities, identity => identity.FaceKey == separateFaceKey).ObservationCount = separateFaceObservations;

        var batch = await service.PrepareAsync(request);

        Assert.Equal(separateFaceKey, Assert.Single(batch.Faces).FaceKey);
        Assert.Equal(separateFaceKey, Assert.Single(batch.Detections).RefKey);
        Assert.Equal(separateFaceKey, Assert.Single(batch.FaceAppearances).RefKey);

        var snapshot = await store.LoadAsync();
        Assert.Equal(storedFaceKeys, snapshot.Identities.Select(static identity => identity.FaceKey).Order());
        Assert.Equal(
            separateFaceKey,
            Assert.Single(snapshot.Identities, static identity => identity.AssetIds.Contains("image-query")).FaceKey);
        Assert.Empty(snapshot.SeenTogether);
    }

    [Fact]
    public async Task Prepare_ReanalysisMergesSeparateFaceOnceAnExclusionSettlesTheLinkConflict()
    {
        var (store, service, request) = await CreateLinkConflictAsync([0.63, 0.62], [1, 2]);
        Assert.Equal("face-0003", Assert.Single((await service.PrepareAsync(request)).Faces).FaceKey);

        // Another file proved that the separate face is not the second linked face, so only the first is left.
        (await store.LoadAsync()).AddSeenTogether([new AiFaceIdentityExclusionPair("face-0002", "face-0003")]);
        var batch = await service.PrepareAsync(request);

        Assert.Equal("face-0001", Assert.Single(batch.Faces).FaceKey);
        Assert.Equal(
            new[] { "face-0001", "face-0002" },
            (await store.LoadAsync()).Identities.Select(static identity => identity.FaceKey).Order());
    }

    // Stored faces as in the theory above, and an image whose face has the given scores against them.
    private static async Task<(InMemoryFaceIdentityStore Store, AiFacePreparationService Service, AiDispatchRequest Request)> CreateLinkConflictAsync(
        double[] scores, int[] performerIds)
    {
        var (identityVectors, query) = VectorsWithScores(scores, mutualSimilarity: 0.56);
        var faceKeys = scores.Select(static (_, index) => $"face-{index + 1:0000}").ToArray();
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = scores.Length + 1,
            Identities = faceKeys.Select((faceKey, index) => PromotedIdentity(faceKey, identityVectors[index])).ToList(),
        });
        var links = AiFaceLinkedPerformers.FromLinks(faceKeys
            .Select((faceKey, index) => new KeyValuePair<string, int>(faceKey, performerIds[index]))
            .Where(static link => link.Value != 0));
        return (store, CreateService(store, linkedPerformers: links), BuildImageRequest("image-query", 0.95, 24.0, query));
    }

    // Unit vectors: identities that share one axis (which gives the mutual similarity) and own one axis each,
    // and the query with the requested cosine against each. The last axis takes the rest of the query's length.
    private static (IReadOnlyList<List<float>> Identities, List<float> Query) VectorsWithScores(double[] scores, double mutualSimilarity)
    {
        var shared = Math.Sqrt(mutualSimilarity);
        var own = Math.Sqrt(1 - mutualSimilarity);
        var query = new double[scores.Length + 2];
        query[0] = shared * scores.Sum() / (1 - mutualSimilarity + (scores.Length * mutualSimilarity));
        var identities = new List<List<float>>();
        for (var index = 0; index < scores.Length; index++)
        {
            query[index + 1] = (scores[index] - (shared * query[0])) / own;
            var identity = new float[query.Length];
            identity[0] = (float)shared;
            identity[index + 1] = (float)own;
            identities.Add([.. identity]);
        }

        query[^1] = Math.Sqrt(1 - query.Sum(static value => value * value));
        return (identities, query.Select(static value => (float)value).ToList());
    }

    private static StoredFaceIdentity PromotedIdentity(string faceKey, List<float> vector)
        => new()
        {
            FaceKey = faceKey,
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = "video-evidence",
            ObservationCount = 4,
            AssetIds = [$"asset-{faceKey}"],
            Anchors = [new StoredFaceAnchor { ModelKey = "face_embedding_torchexport", QualityScore = 20.0, Vector = vector }],
        };

    [Fact]
    public async Task Prepare_DoesNotAssignNewEvidenceToAManuallyMergedFace()
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities = [PromotedIdentity("face-0001", [1f, 0f])],
        });
        var links = AiFaceLinkedPerformers.FromLinks([]);
        links.MergedFaceKeys.Add("face-0001");
        var service = CreateService(store, ShortVideoPromotionSettings(), linkedPerformers: links);

        var batch = await service.PrepareAsync(BuildImageRequest("image-a", 0.95, 24.0, [1f, 0f]));

        Assert.Equal("face-0002", Assert.Single(batch.Faces).FaceKey);
        Assert.Equal(2, (await store.LoadAsync()).Identities.Count);
    }

    [Fact]
    public async Task Prepare_ReusesExistingIdentityForHighQualityMatchingFace()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());

        var firstBatch = await service.PrepareAsync(BuildImageRequest("image-a", 0.95, 24.0, [1f, 0f]));
        var secondBatch = await service.PrepareAsync(BuildImageRequest("image-b", 0.94, 23.5, [0.999f, 0.001f]));
        var snapshot = await store.LoadAsync();

        Assert.Single(snapshot.Identities);
        Assert.Single(firstBatch.Faces);
        Assert.Single(secondBatch.Faces);
        Assert.Equal(firstBatch.Faces[0].FaceKey, secondBatch.Faces[0].FaceKey);
    }

    [Fact]
    public async Task Prepare_VideoTrackPrefersSharperLargerExemplarForCover()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "video-cover-rank",
            FrameIntervalSeconds = 1,
            Frames =
            [
                new AiTemporalSlice(
                    "frame",
                    1,
                    1,
                    1,
                    1,
                    new AiAnalysisNode
                    {
                        Detections =
                        [
                            new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.98, new AiBoundingBox(0.20, 0.20, 0.38, 0.38)),
                        ],
                        RegionBranches =
                        [
                            new AiRegionBranch(
                                "regions__face_detector_torchexport",
                                0,
                                new AiAnalysisNode
                                {
                                    Embeddings =
                                    [
                                        new AiEmbeddingObservation("face_embedding_torchexport", "region", [1f, 0f], 12.0, 0),
                                    ],
                                }),
                        ],
                    }),
                new AiTemporalSlice(
                    "frame",
                    2,
                    2,
                    2,
                    2,
                    new AiAnalysisNode
                    {
                        Detections =
                        [
                            new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.90, new AiBoundingBox(0.18, 0.18, 0.42, 0.42)),
                        ],
                        RegionBranches =
                        [
                            new AiRegionBranch(
                                "regions__face_detector_torchexport",
                                0,
                                new AiAnalysisNode
                                {
                                    Embeddings =
                                    [
                                        new AiEmbeddingObservation("face_embedding_torchexport", "region", [1f, 0f], 26.0, 0),
                                    ],
                                }),
                        ],
                    }),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-cover-rank"));

        var face = Assert.Single(batch.Faces);
        Assert.Equal(new AiBoundingBox(0.18, 0.18, 0.42, 0.42), face.CoverBoundingBox);
    }

    [Fact]
    public async Task Prepare_CreatesIdentityForStrongFaceDespiteLowPoseOrBlurriness()
    {
        // A strong embedding (high ArcFace norm) from a confident detection is a real, recognizable face
        // and must be created even when the per-frame pose/image-quality heuristics are low. Those signals
        // only rank cover/representative selection — they no longer gate a face's existence, so a clear
        // single still is never silently dropped for not being perfectly frontal or razor-sharp.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        var request = BuildImageRequest(
            "image-low-quality",
            detectionScore: 0.96,
            embeddingNorm: 24.0,
            vector: [1f, 0f],
            embeddingMetadata: new Dictionary<string, string>
            {
                ["pose_quality"] = "0.42",
                ["image_quality"] = "0.08",
            });

        var batch = await service.PrepareAsync(request);

        Assert.Single(batch.Faces);
        Assert.Single((await store.LoadAsync()).Identities);
    }

    [Fact]
    public async Task Prepare_KeepsSingleFrameUnmatchedVideoTrackProvisional()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "single-frame-fragment",
            FrameIntervalSeconds = 1,
            Frames = [CreateVideoFrame(1, 1, new AiBoundingBox(0.20, 0.20, 0.36, 0.36))],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "single-frame-fragment"));
        var snapshot = await store.LoadAsync();

        Assert.Empty(batch.Faces);
        Assert.Single(batch.Detections);
        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal(StoredFaceIdentityLifecycle.Provisional, identity.LifecycleStatus);
    }

    [Fact]
    public async Task Prepare_PromotesSparseVideoTrackByRepresentedEvidenceTime()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "sparse-video-evidence",
            DurationSeconds = 180,
            FrameIntervalSeconds = 60,
            Frames =
            [
                CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(2, 60, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "sparse-video-evidence"));

        var face = Assert.Single(batch.Faces);
        Assert.Equal("video-evidence", face.Metadata!["promotionReason"]);
        Assert.Contains(batch.Notes, note => note.Contains("videoPromotionEvidenceSeconds=24", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Prepare_VideoTrackUsesSampleOrderForSparseSourceFrameIndexes()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "sparse-source-frame-indexes",
            DurationSeconds = 180,
            Frames =
            [
                CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(1801, 60, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
                CreateVideoFrame(3601, 120, new AiBoundingBox(0.22, 0.20, 0.38, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "sparse-source-frame-indexes"));

        Assert.Single(batch.Faces);
        var segment = Assert.Single(batch.Segments);
        Assert.Equal(0d, segment.StartSeconds);
        Assert.Equal(180d, segment.EndSeconds);
        Assert.DoesNotContain(":span-", segment.Metadata!["trackKey"], StringComparison.Ordinal);
    }

    [Fact]
    public async Task Prepare_KeepsLowCoverageSparseVideoTrackProvisionalInLongVideo()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "long-sparse-low-coverage",
            DurationSeconds = 1000,
            FrameIntervalSeconds = 10,
            Frames =
            [
                CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(2, 100, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
                CreateVideoFrame(3, 200, new AiBoundingBox(0.22, 0.20, 0.38, 0.36), [1f, 0f]),
                CreateVideoFrame(4, 300, new AiBoundingBox(0.23, 0.20, 0.39, 0.36), [1f, 0f]),
                CreateVideoFrame(5, 400, new AiBoundingBox(0.24, 0.20, 0.40, 0.36), [1f, 0f]),
                CreateVideoFrame(6, 500, new AiBoundingBox(0.25, 0.20, 0.41, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "long-sparse-low-coverage"));
        var snapshot = await store.LoadAsync();

        Assert.Empty(batch.Faces);
        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal(StoredFaceIdentityLifecycle.Provisional, identity.LifecycleStatus);
        Assert.Contains(batch.Notes, note => note.Contains("sparseVideoPromotionCoverageRatio=0.1", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Prepare_DoesNotReemitSingleAssetVideoEvidenceIdentityWithoutCurrentCoverage()
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-stale",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    PromotionReason = "video-evidence",
                    AssetIds = ["stale-asset"],
                    Anchors =
                    [
                        new StoredFaceAnchor
                        {
                            ModelKey = "face_embedding_torchexport",
                            QualityScore = 1,
                            Vector = [1f, 0f],
                        },
                    ],
                },
            ],
        });
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "stale-asset",
            DurationSeconds = 1000,
            FrameIntervalSeconds = 10,
            Frames =
            [
                CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(2, 100, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
                CreateVideoFrame(3, 200, new AiBoundingBox(0.22, 0.20, 0.38, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "stale-asset"));

        Assert.Empty(batch.Faces);
        Assert.NotEmpty(batch.Detections);
        Assert.All(batch.Detections, detection => Assert.Null(detection.RefKey));
    }

    [Fact]
    public async Task Prepare_PromotesSingleSparseFrameWhenVideoIsShorterThanInterval()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "short-sparse-video",
            DurationSeconds = 30,
            FrameIntervalSeconds = 60,
            Frames = [CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f])],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "short-sparse-video"));

        var face = Assert.Single(batch.Faces);
        Assert.Equal("video-evidence", face.Metadata!["promotionReason"]);
    }

    [Fact]
    public async Task Prepare_KeepsSingleSparseFrameInLongVideoProvisional()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "long-sparse-video",
            DurationSeconds = 600,
            FrameIntervalSeconds = 60,
            Frames = [CreateVideoFrame(1, 0, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f])],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "long-sparse-video"));
        var snapshot = await store.LoadAsync();

        Assert.Empty(batch.Faces);
        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal(StoredFaceIdentityLifecycle.Provisional, identity.LifecycleStatus);
    }

    [Fact]
    public async Task Prepare_KeepsShortUnmatchedVideoClusterProvisionalByDefault()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "short-video-fragment",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(1, 1, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(2, 2, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "short-video-fragment"));
        var snapshot = await store.LoadAsync();

        Assert.Empty(batch.Faces);
        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal(StoredFaceIdentityLifecycle.Provisional, identity.LifecycleStatus);
        Assert.Contains(batch.Notes, note => note.Contains("AI.Faces telemetry", StringComparison.Ordinal));
        Assert.Contains(batch.Notes, note => note.Contains("videoPromotionSamples=24", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Prepare_ReusesSameAssetIdentityForBorderlineVideoFragment()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "same-asset-fragments",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(1, 1, new AiBoundingBox(0.10, 0.10, 0.30, 0.35), [1f, 0f]),
                CreateVideoFrame(2, 2, new AiBoundingBox(0.10, 0.10, 0.30, 0.35), [1f, 0f]),
                CreateVideoFrame(8, 8, new AiBoundingBox(0.60, 0.10, 0.80, 0.35), [0.50f, 0.8660254f]),
                CreateVideoFrame(9, 9, new AiBoundingBox(0.60, 0.10, 0.80, 0.35), [0.50f, 0.8660254f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "same-asset-fragments"));
        var snapshot = await store.LoadAsync();

        var face = Assert.Single(batch.Faces);
        Assert.Single(snapshot.Identities);
        var appearance = Assert.Single(batch.FaceAppearances);
        Assert.Equal(face.FaceKey, appearance.RefKey);
        Assert.Equal(4, appearance.SampleCount);
    }

    [Fact]
    public async Task Prepare_VideoTrackerBridgesLowIoUWhenEmbeddingMatches()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "low-iou-same-face",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(1, 1, new AiBoundingBox(0.05, 0.10, 0.20, 0.30), [1f, 0f]),
                CreateVideoFrame(2, 2, new AiBoundingBox(0.70, 0.12, 0.86, 0.32), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "low-iou-same-face"));

        Assert.Single(batch.Faces);
        var appearance = Assert.Single(batch.FaceAppearances);
        Assert.Equal(2, appearance.SampleCount);
        var segment = Assert.Single(batch.Segments);
        Assert.Equal(1d, segment.StartSeconds);
        Assert.Equal(3d, segment.EndSeconds);
    }

    [Fact]
    public async Task Prepare_VideoTrackerKeepsConcurrentDifferentEmbeddingsSeparate()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "concurrent-different-faces",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(
                    1,
                    1,
                    [
                        (new AiBoundingBox(0.10, 0.10, 0.30, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.55, 0.10, 0.75, 0.32), (IReadOnlyList<float>)new float[] { 0f, 1f }),
                    ]),
                CreateVideoFrame(
                    2,
                    2,
                    [
                        (new AiBoundingBox(0.12, 0.10, 0.32, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.57, 0.10, 0.77, 0.32), (IReadOnlyList<float>)new float[] { 0f, 1f }),
                    ]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "concurrent-different-faces"));

        Assert.Equal(2, batch.Faces.Count);
        Assert.Equal(2, batch.FaceAppearances.Count);
        Assert.All(batch.FaceAppearances, appearance => Assert.Equal(2, appearance.SampleCount));
    }

    [Fact]
    public async Task Prepare_KeepsSimilarLookingCoPerformersSeparateWhenTheyShareFrames()
    {
        // Two performers on screen together whose embeddings sit in the range that the same-asset
        // relaxations were built for (0.55 cosine — a plausible score for two people of similar
        // appearance). Being detected in the same frames is proof they are two people, so neither the
        // match loop nor reconciliation may fold them together, however close the vectors are.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "co-performers",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(
                    1,
                    1,
                    [
                        (new AiBoundingBox(0.10, 0.10, 0.30, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.55, 0.10, 0.75, 0.32), (IReadOnlyList<float>)new float[] { 0.55f, 0.8351647f }),
                    ]),
                CreateVideoFrame(
                    2,
                    2,
                    [
                        (new AiBoundingBox(0.12, 0.10, 0.32, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.57, 0.10, 0.77, 0.32), (IReadOnlyList<float>)new float[] { 0.55f, 0.8351647f }),
                    ]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "co-performers"));
        var snapshot = await store.LoadAsync();

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(2, batch.Faces.Count);
        Assert.Equal(2, batch.FaceAppearances.Count);
        Assert.Contains(batch.Notes, note => note.Contains("identityConcurrencyBlocks=1", StringComparison.Ordinal));
    }

    [Fact]
    public async Task Prepare_ReanalysisKeepsCoPerformersSeparate()
    {
        // Re-analysing the same video must not undo what the first run established. Before the fix the
        // first reconciliation pass of the second run treated both stored identities as fragments of the
        // video being processed and merged them at the relaxed same-asset floor, before this run's
        // same-frame evidence existed, then minted a new face for the second performer.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "co-performers",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(
                    1,
                    1,
                    [
                        (new AiBoundingBox(0.10, 0.10, 0.30, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.55, 0.10, 0.75, 0.32), (IReadOnlyList<float>)new float[] { 0.55f, 0.8351647f }),
                    ]),
                CreateVideoFrame(
                    2,
                    2,
                    [
                        (new AiBoundingBox(0.12, 0.10, 0.32, 0.32), (IReadOnlyList<float>)new float[] { 1f, 0f }),
                        (new AiBoundingBox(0.57, 0.10, 0.77, 0.32), (IReadOnlyList<float>)new float[] { 0.55f, 0.8351647f }),
                    ]),
            ],
        };

        await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "co-performers"));
        var firstKeys = (await store.LoadAsync()).Identities.Select(static identity => identity.FaceKey).Order().ToArray();
        Assert.Equal(2, firstKeys.Length);

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "co-performers"));
        var snapshot = await store.LoadAsync();
        Assert.Equal(firstKeys, snapshot.Identities.Select(static identity => identity.FaceKey).Order().ToArray());

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(2, batch.Faces.Count);
        Assert.Equal(2, batch.FaceAppearances.Count);
    }

    [Fact]
    public async Task Prepare_KeepsTwoFacesInOneImageSeparateWhenTheyLookAlike()
    {
        // An image is a single moment, so two detections in it are always two people — one shared frame
        // is all the evidence there will ever be, and it is enough.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.image.detection", "Image Face Detection", AiMediaKinds.Image, "detection", "asset", "regions"),
            new AiCapabilityClaim("faces.image.embedding", "Image Face Identity Embeddings", AiMediaKinds.Image, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Image,
            AssetId = "two-similar-faces",
            AssetAnalysis = new AiAnalysisNode
            {
                Detections =
                [
                    new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.96, new AiBoundingBox(0.05, 0.10, 0.35, 0.45)),
                    new AiDetectionObservation("face_detector_torchexport", 1, "face", 0.95, new AiBoundingBox(0.55, 0.10, 0.85, 0.45)),
                ],
                RegionBranches =
                [
                    new AiRegionBranch(
                        "regions__face_detector_torchexport",
                        0,
                        new AiAnalysisNode
                        {
                            Embeddings = [new AiEmbeddingObservation("face_embedding_torchexport", "region", [1f, 0f], 24.0, 0)],
                        }),
                    new AiRegionBranch(
                        "regions__face_detector_torchexport",
                        1,
                        new AiAnalysisNode
                        {
                            Embeddings = [new AiEmbeddingObservation("face_embedding_torchexport", "region", [0.55f, 0.8351647f], 24.0, 1)],
                        }),
                ],
            },
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Image, claims, result, "two-similar-faces"));
        var snapshot = await store.LoadAsync();

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Equal(2, batch.Faces.Count);
    }

    [Fact]
    public async Task Prepare_DoesNotMarkBrieflyPresentFaceAsPresentInVideo()
    {
        // A long video with a main face (present for the majority) and a second, different face that
        // only appears for ~2 seconds — the mis-attributed-single-detection / intro-cameo shape. The
        // brief face must not be marked present even though it would otherwise clear promotion.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var frames = new List<AiTemporalSlice>();
        for (var i = 0; i < 10; i++)
        {
            frames.Add(CreateVideoFrame(i + 1, i, new AiBoundingBox(0.20, 0.20, 0.40, 0.40), [1f, 0f]));
        }

        // Different person, present only at 20s and 21s (~2s total).
        frames.Add(CreateVideoFrame(11, 20, new AiBoundingBox(0.60, 0.20, 0.80, 0.40), [0f, 1f]));
        frames.Add(CreateVideoFrame(12, 21, new AiBoundingBox(0.60, 0.20, 0.80, 0.40), [0f, 1f]));

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "brief-presence-video",
            DurationSeconds = 60,
            FrameIntervalSeconds = 1,
            Frames = frames,
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "brief-presence-video"));

        var face = Assert.Single(batch.Faces);
        Assert.All(batch.FaceAppearances, appearance => Assert.Equal(face.FaceKey, appearance.RefKey));
        // The brief face's detections are still recorded, just not attributed to a present face.
        Assert.Contains(batch.Detections, detection => detection.RefKey is null);
    }

    [Fact]
    public async Task Prepare_DoesNotCreateIdentityForUsableNonAnchorFace()
    {
        // A face that clears the identity floor (strong norm + confident detection) but never produces an
        // anchor-grade embedding — here because the detection is too small to anchor — can still match an
        // existing identity, but must not mint a new one. Tiny crops are the dominant source of junk faces
        // the user just deletes.
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        var request = BuildImageRequest(
            "image-tiny-crop",
            detectionScore: 0.96,
            embeddingNorm: 24.0,
            vector: [1f, 0f],
            // Area below MinimumNormalizedAnchorArea (0.01): 0.05 * 0.06 = 0.003.
            boundingBox: new AiBoundingBox(0.10, 0.10, 0.15, 0.16));

        var batch = await service.PrepareAsync(request);
        var snapshot = await store.LoadAsync();

        Assert.Empty(batch.Faces);
        Assert.Empty(snapshot.Identities);
        Assert.Single(batch.Detections);
        Assert.Null(batch.Detections[0].RefKey);
    }

    [Fact]
    public async Task Prepare_MatchesNonAnchorFaceOntoExistingIdentity()
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-0001",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    PromotionReason = "image",
                    QualityScore = 32.0,
                    AssetIds = ["image-original"],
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
            ],
        });
        var service = CreateService(store, ShortVideoPromotionSettings());
        var request = BuildImageRequest(
            "image-soft-profile",
            detectionScore: 0.96,
            embeddingNorm: 24.0,
            vector: [1f, 0f],
            embeddingMetadata: new Dictionary<string, string>
            {
                ["pose_quality"] = "0.68",
                ["image_quality"] = "0.40",
            });

        var batch = await service.PrepareAsync(request);
        var snapshot = await store.LoadAsync();

        var face = Assert.Single(batch.Faces);
        Assert.Equal("face-0001", face.FaceKey);
        var identity = Assert.Single(snapshot.Identities);
        Assert.Contains("image-soft-profile", identity.AssetIds);
    }

    [Fact]
    public async Task Prepare_UsesQualityMetadataForCoverAndCentroidSelection()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "video-quality-rank",
            FrameIntervalSeconds = 1,
            Frames =
            [
                new AiTemporalSlice(
                    "frame",
                    1,
                    1,
                    1,
                    1,
                    new AiAnalysisNode
                    {
                        Detections =
                        [
                            new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.92, new AiBoundingBox(0.20, 0.20, 0.34, 0.34)),
                        ],
                        RegionBranches =
                        [
                            new AiRegionBranch(
                                "regions__face_detector_torchexport",
                                0,
                                new AiAnalysisNode
                                {
                                    Embeddings =
                                    [
                                        new AiEmbeddingObservation(
                                            "face_embedding_torchexport",
                                            "region",
                                            [1f, 0f],
                                            18.0,
                                            0,
                                            Metadata: new Dictionary<string, string>
                                            {
                                                ["pose_quality"] = "0.95",
                                                ["image_quality"] = "0.95",
                                            }),
                                    ],
                                }),
                        ],
                    }),
                new AiTemporalSlice(
                    "frame",
                    2,
                    2,
                    2,
                    2,
                    new AiAnalysisNode
                    {
                        Detections =
                        [
                            new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.98, new AiBoundingBox(0.19, 0.19, 0.37, 0.37)),
                        ],
                        RegionBranches =
                        [
                            new AiRegionBranch(
                                "regions__face_detector_torchexport",
                                0,
                                new AiAnalysisNode
                                {
                                    Embeddings =
                                    [
                                        new AiEmbeddingObservation(
                                            "face_embedding_torchexport",
                                            "region",
                                            [0f, 1f],
                                            26.0,
                                            0,
                                            Metadata: new Dictionary<string, string>
                                            {
                                                ["pose_quality"] = "0.71",
                                                ["image_quality"] = "0.19",
                                            }),
                                    ],
                                }),
                        ],
                    }),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-quality-rank"));

        var face = Assert.Single(batch.Faces);
        Assert.Equal(new AiBoundingBox(0.20, 0.20, 0.34, 0.34), face.CoverBoundingBox);

        var embedding = Assert.Single(batch.Embeddings);
        Assert.True(embedding.Vector[0] > 0.95f, $"Expected weighted centroid to stay near the sharper frontal sample, got [{embedding.Vector[0]}, {embedding.Vector[1]}].");
        Assert.True(embedding.Vector[1] < 0.3f, $"Expected weighted centroid to down-rank the weaker sample, got [{embedding.Vector[0]}, {embedding.Vector[1]}].");
    }

    [Fact]
    public async Task Prepare_VideoTrackPersistsOnlyRepresentativeDetectionKeyframes()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "video-keyframes",
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(1, 1, new AiBoundingBox(0.20, 0.20, 0.36, 0.36)),
                CreateVideoFrame(2, 2, new AiBoundingBox(0.20, 0.20, 0.36, 0.36)),
                CreateVideoFrame(3, 3, new AiBoundingBox(0.202, 0.201, 0.362, 0.361)),
                CreateVideoFrame(4, 4, new AiBoundingBox(0.24, 0.20, 0.40, 0.36)),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-keyframes"));

        Assert.Single(batch.Faces);
        Assert.Equal(2, batch.Detections.Count);
        Assert.Equal([1d, 4d], batch.Detections.Select(static detection => detection.ObservedAtSeconds).ToArray());

        var segment = Assert.Single(batch.Segments);
        Assert.Equal(1d, segment.StartSeconds);
        Assert.Equal(5d, segment.EndSeconds);
    }

    [Fact]
    public async Task Prepare_VideoTrackRetainsTemporalKeyframesForLongStableBoxes()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, new AiFacesSettings
        {
            PromotionMinimumVideoSamples = 2,
            DetectionKeyframeMaxGapSeconds = 2.5,
            MaxDetectionKeyframesPerTrack = 20,
        });
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "video-keyframe-gap",
            FrameIntervalSeconds = 1,
            Frames = Enumerable.Range(1, 10)
                .Select(frame => CreateVideoFrame(frame, frame, new AiBoundingBox(0.20, 0.20, 0.36, 0.36)))
                .ToArray(),
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-keyframe-gap"));

        Assert.Single(batch.Faces);
        Assert.Equal([1d, 4d, 7d, 10d], batch.Detections.Select(static detection => detection.ObservedAtSeconds).ToArray());

        var segment = Assert.Single(batch.Segments);
        Assert.Equal("4", segment.Metadata?["retainedSpatialSampleCount"]);
        Assert.Equal("2.5", segment.Metadata?["detectionKeyframeMaxGapSec"]);
    }

    [Fact]
    public async Task Prepare_SplitsFaceSegmentsAcrossLargeObservationGapsInSameAssetCluster()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];

        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = "video-split-segments",
            FrameIntervalSeconds = 2,
            Frames =
            [
                CreateVideoFrame(1, 1, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), [1f, 0f]),
                CreateVideoFrame(2, 3, new AiBoundingBox(0.21, 0.20, 0.37, 0.36), [1f, 0f]),
                CreateVideoFrame(40, 80, new AiBoundingBox(0.58, 0.18, 0.74, 0.36), [1f, 0f]),
                CreateVideoFrame(41, 82, new AiBoundingBox(0.59, 0.18, 0.75, 0.36), [1f, 0f]),
            ],
        };

        var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-split-segments"));

        Assert.Single(batch.Faces);
        Assert.Equal(2, batch.Segments.Count);
        Assert.Equal([(1d, 5d), (80d, 84d)], batch.Segments.Select(static segment => (segment.StartSeconds, segment.EndSeconds ?? segment.StartSeconds)).ToArray());
        Assert.Equal(2, batch.Segments.Select(static segment => segment.Metadata!["trackKey"]).Distinct(StringComparer.Ordinal).Count());
        Assert.All(batch.Detections, detection => Assert.Contains(":span-", detection.GroupKey, StringComparison.Ordinal));
    }

    [Fact]
    public async Task Prepare_UsesConfiguredClusterMatchThresholdToCreateNewIdentity()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, new AiFacesSettings
        {
            IdentityMatchThreshold = 0.99,
            IdentityAmbiguityMargin = 0.01,
            // Pin consolidation above the test vectors' similarity so reconciliation doesn't
            // immediately re-merge the two identities this test expects to stay distinct.
            ConsolidationSimilarityThreshold = 0.99,
            ConsolidationPromotedSimilarityThreshold = 0.99,
        });

        var firstBatch = await service.PrepareAsync(BuildImageRequest("image-first", 0.95, 24.0, [1f, 0f]));
        var secondBatch = await service.PrepareAsync(BuildImageRequest("image-second", 0.95, 24.0, [0.88f, 0.475f]));
        var snapshot = await store.LoadAsync();

        Assert.Equal(2, snapshot.Identities.Count);
        Assert.Single(firstBatch.Faces);
        Assert.Single(secondBatch.Faces);
        Assert.NotEqual(firstBatch.Faces[0].FaceKey, secondBatch.Faces[0].FaceKey);
    }

    [Fact]
    public async Task Prepare_UsesReferencePackMatchToPromoteAndLabelIdentity()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), $"ai-faces-prep-reference-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            var referencePackStore = await CreateReferencePackStoreAsync(tempRoot);
            var store = new InMemoryFaceIdentityStore();
            var service = CreateService(store, referencePackStore: referencePackStore);

            var batch = await service.PrepareAsync(BuildImageRequest("image-reference-seed", 0.95, 24.0, [1f, 0f]));
            var snapshot = await store.LoadAsync();

            var face = Assert.Single(batch.Faces);
            Assert.Equal("Reference Performer", face.Label);
            Assert.False(face.IsProvisional);
            Assert.NotNull(face.Metadata);
            Assert.Equal("reference-performer-1", face.Metadata!["referenceExternalId"]);

            var identity = Assert.Single(snapshot.Identities);
            Assert.Equal(StoredFaceIdentityLifecycle.Promoted, identity.LifecycleStatus);
            Assert.Equal("reference", identity.PromotionReason);
            Assert.Equal("reference-performer-1", identity.ReferenceExternalId);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task Prepare_ReplacesMalformedStoredCoverWhenMatchingIdentity()
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-0001",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    QualityScore = 32.0,
                    CoverAssetId = "stale-image",
                    CoverBoundingBox = new StoredBoundingBox(0.31, 0.14, 0.07, 0.16),
                    Anchors =
                    [
                        new StoredFaceAnchor
                        {
                            ModelKey = "arcface_512",
                            QualityScore = 32.0,
                            Vector = [1f, 0f],
                        },
                    ],
                },
            ],
        });

        var service = CreateService(store);

        var batch = await service.PrepareAsync(BuildImageRequest("fresh-image", 0.95, 24.0, [1f, 0f]));

        var face = Assert.Single(batch.Faces);
        Assert.Equal("face-0001", face.FaceKey);
        Assert.Equal("fresh-image", face.CoverAssetId);
        Assert.Equal(new AiBoundingBox(0.1, 0.1, 0.3, 0.4), face.CoverBoundingBox);

        var snapshot = await store.LoadAsync();
        var identity = Assert.Single(snapshot.Identities);
        Assert.Equal("fresh-image", identity.CoverAssetId);
        Assert.NotNull(identity.CoverBoundingBox);
        Assert.True(identity.CoverBoundingBox!.X2 > identity.CoverBoundingBox.X1);
        Assert.True(identity.CoverBoundingBox.Y2 > identity.CoverBoundingBox.Y1);
    }

    [Fact]
    public async Task CreateAsync_RepairsWidthHeightStyleBoundingBoxForImageCover()
    {
        var imagePath = Path.Combine(Path.GetTempPath(), $"ai-face-cover-test-{Guid.NewGuid():N}.png");

        try
        {
            using (var image = new Image<Rgba32>(100, 100, new Rgba32(255, 255, 255)))
            {
                for (var y = 14; y < 30; y++)
                {
                    for (var x = 31; x < 38; x++)
                    {
                        image[x, y] = new Rgba32(255, 0, 0);
                    }
                }

                await image.SaveAsPngAsync(imagePath);
            }

            var result = await AiFaceCoverGenerator.CreateAsync(new FaceCoverSource(imagePath, new AiBoundingBox(0.31, 0.14, 0.07, 0.16), ObservedAtSeconds: null), configuration: null, zipFileReader: null);
            await using var coverStream = result.Cover;

            Assert.NotNull(coverStream);

            using var cover = await Image.LoadAsync<Rgba32>(coverStream!);
            var centerPixel = cover[cover.Width / 2, cover.Height / 2];

            Assert.Equal(768, cover.Width);
            Assert.Equal(768, cover.Height);
            Assert.True(centerPixel.R > 200 && centerPixel.G < 80 && centerPixel.B < 80,
                $"Expected repaired crop center to land on the red face marker, got R={centerPixel.R}, G={centerPixel.G}, B={centerPixel.B}.");
        }
        finally
        {
            if (File.Exists(imagePath))
            {
                File.Delete(imagePath);
            }
        }
    }

    [Fact]
    public async Task CreateAsync_ReturnsNullForBlankBlackImageCover()
    {
        var imagePath = Path.Combine(Path.GetTempPath(), $"ai-face-cover-blank-{Guid.NewGuid():N}.png");

        try
        {
            using (var image = new Image<Rgba32>(100, 100, new Rgba32(0, 0, 0)))
            {
                await image.SaveAsPngAsync(imagePath);
            }

            var result = await AiFaceCoverGenerator.CreateAsync(new FaceCoverSource(imagePath, new AiBoundingBox(0.20, 0.20, 0.36, 0.36), ObservedAtSeconds: null), configuration: null, zipFileReader: null);
            await using var coverStream = result.Cover;

            Assert.Null(coverStream);
            Assert.Contains("blank", result.FailureReason, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (File.Exists(imagePath))
            {
                File.Delete(imagePath);
            }
        }
    }

    [FfmpegFact]
    public async Task CreateAsync_CropsTheVideoFrameAtTheGivenTimestamp()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), $"ai-face-cover-video-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);

        try
        {
            var videoPath = Path.Combine(tempRoot, "sample.mp4");
            TestVideos.CreateTwoColorVideo(videoPath, new Rgba32(220, 30, 30), new Rgba32(30, 200, 30), switchAtSeconds: 2, totalSeconds: 4);
            var box = new AiBoundingBox(0.25, 0.15, 0.75, 0.85);

            var early = await AiFaceCoverGenerator.CreateAsync(new FaceCoverSource(videoPath, box, ObservedAtSeconds: 0.5), configuration: null, zipFileReader: null);
            var late = await AiFaceCoverGenerator.CreateAsync(new FaceCoverSource(videoPath, box, ObservedAtSeconds: 3.0), configuration: null, zipFileReader: null);

            await using var earlyCover = early.Cover;
            await using var lateCover = late.Cover;
            Assert.NotNull(earlyCover);
            Assert.NotNull(lateCover);
            using var earlyImage = await Image.LoadAsync<Rgba32>(earlyCover!);
            using var lateImage = await Image.LoadAsync<Rgba32>(lateCover!);
            var earlyPixel = earlyImage[earlyImage.Width / 2, earlyImage.Height / 2];
            var latePixel = lateImage[lateImage.Width / 2, lateImage.Height / 2];
            Assert.True(earlyPixel.R > 180 && earlyPixel.G < 80, $"Expected the frame at 0.5 s to be red, got RGB({earlyPixel.R}, {earlyPixel.G}, {earlyPixel.B}).");
            Assert.True(latePixel.G > 160 && latePixel.R < 80, $"Expected the frame at 3 s to be green, got RGB({latePixel.R}, {latePixel.G}, {latePixel.B}).");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public async Task Prepare_VideoRunStoresTheBestSampleTimestampWithTheCover()
    {
        var store = new InMemoryFaceIdentityStore();
        var service = CreateService(store, ShortVideoPromotionSettings());

        var batch = await service.PrepareAsync(BuildTwoFrameVideoRequest("video-cover-time"));

        var face = Assert.Single(batch.Faces);
        Assert.Equal(LargeCoverBox, face.CoverBoundingBox);
        Assert.Equal("1", face.Metadata!["coverObservedAtSeconds"]);
        var identity = Assert.Single((await store.LoadAsync()).Identities);
        Assert.Equal("video-cover-time", identity.CoverAssetId);
        Assert.Equal(1.0, identity.CoverObservedAtSeconds);
    }

    [Fact]
    public async Task Prepare_ImageRunStoresNoCoverTimestamp()
    {
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities = [StoredCoverIdentity("video-earlier", new StoredBoundingBox(0.1, 0.1, 0.3, 0.4), coverQuality: 0.0, seconds: 42.0, modelKey: "arcface_512")],
        });
        var service = CreateService(store);

        var batch = await service.PrepareAsync(BuildImageRequest("image-cover", 0.95, 24.0, [1f, 0f]));

        // The still outscored the video sample, so the video's timestamp must not stay paired with the still.
        var face = Assert.Single(batch.Faces);
        Assert.Equal("image-cover", face.CoverAssetId);
        Assert.False(face.Metadata!.ContainsKey("coverObservedAtSeconds"));
        var identity = Assert.Single((await store.LoadAsync()).Identities);
        Assert.Equal("image-cover", identity.CoverAssetId);
        Assert.Null(identity.CoverObservedAtSeconds);
    }

    [Theory]
    [InlineData("video-legacy", 1.0)]
    [InlineData("video-other", null)]
    public async Task Prepare_VideoRunAddsTheMissingTimestampToAStoredSampleFromTheSameVideo(string assetId, double? expectedSeconds)
    {
        // Identities stored before timestamps existed keep a video sample's file and box only. A later run of that
        // video that sees the same box recovers the time; a run of another video can't and leaves it unknown.
        var store = new InMemoryFaceIdentityStore();
        await store.SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities = [StoredCoverIdentity("video-legacy", new StoredBoundingBox(LargeCoverBox.X1, LargeCoverBox.Y1, LargeCoverBox.X2, LargeCoverBox.Y2), coverQuality: 1_000_000.0, seconds: null)],
        });
        var service = CreateService(store, ShortVideoPromotionSettings());

        var batch = await service.PrepareAsync(BuildTwoFrameVideoRequest(assetId));

        var face = Assert.Single(batch.Faces);
        Assert.Equal("video-legacy", face.CoverAssetId);
        Assert.Equal(expectedSeconds?.ToString("R", System.Globalization.CultureInfo.InvariantCulture), face.Metadata!.GetValueOrDefault("coverObservedAtSeconds"));
        var identity = Assert.Single((await store.LoadAsync()).Identities);
        Assert.Equal("video-legacy", identity.CoverAssetId);
        Assert.Equal(1_000_000.0, identity.CoverQualityScore);
        Assert.Equal(expectedSeconds, identity.CoverObservedAtSeconds);
    }

    private static readonly AiBoundingBox LargeCoverBox = new(0.18, 0.18, 0.40, 0.40);

    // Two frames of one face: a larger box at 1 s, which wins the cover, then a smaller one at 2 s.
    private static AiDispatchRequest BuildTwoFrameVideoRequest(string assetId)
    {
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
            new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
        ];
        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Video,
            AssetId = assetId,
            FrameIntervalSeconds = 1,
            Frames =
            [
                CreateVideoFrame(1, 1, LargeCoverBox),
                CreateVideoFrame(2, 2, new AiBoundingBox(0.20, 0.20, 0.36, 0.36)),
            ],
        };

        return AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, assetId);
    }

    private static StoredFaceIdentity StoredCoverIdentity(string coverAssetId, StoredBoundingBox box, double coverQuality, double? seconds, string modelKey = "face_embedding_torchexport")
        => new()
        {
            FaceKey = "face-0001",
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            QualityScore = 32.0,
            CoverAssetId = coverAssetId,
            CoverBoundingBox = box,
            CoverQualityScore = coverQuality,
            CoverObservedAtSeconds = seconds,
            AssetIds = [coverAssetId],
            Anchors = [new StoredFaceAnchor { ModelKey = modelKey, QualityScore = 32.0, Vector = [1f, 0f] }],
        };

        [Fact]
        public async Task Prepare_VideoTrackCreatesIdentityWhenBranchDetectionIndexLivesInOtherBlock()
        {
                using var document = JsonDocument.Parse(
                        """
                        {
                            "asset_id": "video-23",
                            "frame_interval_seconds": 60,
                            "frames": [
                                {
                                    "frame_index": 120,
                                    "time_seconds": 120,
                                    "analysis": {
                                        "capabilities": {
                                            "detection": {
                                                "face_detections": [
                                                    {
                                                        "bbox": [0.3163, 0.1435, 0.3897, 0.3070],
                                                        "score": 0.874,
                                                        "detector": "face_rec_detector"
                                                    }
                                                ]
                                            }
                                        },
                                        "region_branches": {
                                            "regions__face_detector_torchexport": [
                                                {
                                                    "capabilities": {
                                                        "embedding": {
                                                            "face_embeddings": [
                                                                {
                                                                    "vector": [1.0, 0.0],
                                                                    "norm": 22.5,
                                                                    "embedder": "face_rec_embedder"
                                                                }
                                                            ]
                                                        }
                                                    },
                                                    "other": {
                                                        "detection_index": 0
                                                    }
                                                }
                                            ]
                                        }
                                    }
                                },
                                {
                                    "frame_index": 121,
                                    "time_seconds": 121,
                                    "analysis": {
                                        "capabilities": {
                                            "detection": {
                                                "face_detections": [
                                                    {
                                                        "bbox": [0.3163, 0.1435, 0.3897, 0.3070],
                                                        "score": 0.874,
                                                        "detector": "face_rec_detector"
                                                    }
                                                ]
                                            }
                                        },
                                        "region_branches": {
                                            "regions__face_detector_torchexport": [
                                                {
                                                    "capabilities": {
                                                        "embedding": {
                                                            "face_embeddings": [
                                                                {
                                                                    "vector": [1.0, 0.0],
                                                                    "norm": 22.5,
                                                                    "embedder": "face_rec_embedder"
                                                                }
                                                            ]
                                                        }
                                                    },
                                                    "other": {
                                                        "detection_index": 0
                                                    }
                                                }
                                            ]
                                        }
                                    }
                                }
                            ]
                        }
                        """);

                var result = AiAnalyzeResultParser.Parse(AiMediaKinds.Video, document.RootElement);
                var embeddings = result.Frames[0].Analysis.EnumerateAllEmbeddings().ToArray();

                Assert.Single(embeddings);
                Assert.Equal(0, embeddings[0].DetectionIndex);

                var store = new InMemoryFaceIdentityStore();
                var service = CreateService(store, ShortVideoPromotionSettings());
                IReadOnlyList<AiCapabilityClaim> claims =
                [
                        new AiCapabilityClaim("faces.video.detection", "Video Face Detection", AiMediaKinds.Video, "detection", "frame", "frames"),
                        new AiCapabilityClaim("faces.video.embedding", "Video Face Identity Embeddings", AiMediaKinds.Video, "embedding", "region", "regions", FromDetection: "face_detector_torchexport"),
                ];

                var batch = await service.PrepareAsync(AiTestData.CreateRequest(AiMediaKinds.Video, claims, result, "video-23"));

                Assert.Single(batch.Faces);
                Assert.Single(batch.Embeddings);
                Assert.Single(batch.Detections);
        }

    private static AiDispatchRequest BuildImageRequest(
        string assetId,
        double detectionScore,
        double embeddingNorm,
        IReadOnlyList<float> vector,
        IReadOnlyDictionary<string, string>? embeddingMetadata = null,
        AiBoundingBox? boundingBox = null)
    {
        var bbox = boundingBox ?? new AiBoundingBox(0.1, 0.1, 0.3, 0.4);
        IReadOnlyList<AiCapabilityClaim> claims =
        [
            new AiCapabilityClaim("faces.image.detection", "Image Face Detection", AiMediaKinds.Image, "detection", "asset", "regions"),
            new AiCapabilityClaim("faces.image.embedding", "Image Face Identity Embeddings", AiMediaKinds.Image, "embedding", "region", "regions", FromDetection: "face"),
        ];
        var result = new AiAnalyzeResult
        {
            MediaKind = AiMediaKinds.Image,
            AssetId = assetId,
            AssetAnalysis = new AiAnalysisNode
            {
                Detections = [new AiDetectionObservation("scrfd_face", 0, "face", detectionScore, bbox)],
                RegionBranches =
                [
                    new AiRegionBranch(
                        "regions__face",
                        0,
                        new AiAnalysisNode
                        {
                            Embeddings = [new AiEmbeddingObservation("arcface_512", "region", vector, embeddingNorm, 0, Metadata: embeddingMetadata)],
                        }),
                ],
            },
        };

        return AiTestData.CreateRequest(AiMediaKinds.Image, claims, result, assetId);
    }

    private static AiTemporalSlice CreateVideoFrame(int frameIndex, double timeSeconds, AiBoundingBox boundingBox, IReadOnlyList<float>? vector = null)
        => new(
            "frame",
            frameIndex,
            timeSeconds,
            timeSeconds,
            timeSeconds,
            new AiAnalysisNode
            {
                Detections =
                [
                    new AiDetectionObservation("face_detector_torchexport", 0, "face", 0.97, boundingBox),
                ],
                RegionBranches =
                [
                    new AiRegionBranch(
                        "regions__face_detector_torchexport",
                        0,
                        new AiAnalysisNode
                        {
                            Embeddings =
                            [
                                new AiEmbeddingObservation("face_embedding_torchexport", "region", vector ?? [1f, 0f], 24.0, 0),
                            ],
                        }),
                ],
            });

    private static AiTemporalSlice CreateVideoFrame(int frameIndex, double timeSeconds, IReadOnlyList<(AiBoundingBox BoundingBox, IReadOnlyList<float> Vector)> faces)
        => new(
            "frame",
            frameIndex,
            timeSeconds,
            timeSeconds,
            timeSeconds,
            new AiAnalysisNode
            {
                Detections = faces
                    .Select((face, index) => new AiDetectionObservation("face_detector_torchexport", index, "face", 0.97, face.BoundingBox))
                    .ToArray(),
                RegionBranches = faces
                    .Select((face, index) => new AiRegionBranch(
                        "regions__face_detector_torchexport",
                        index,
                        new AiAnalysisNode
                        {
                            Embeddings =
                            [
                                new AiEmbeddingObservation("face_embedding_torchexport", "region", face.Vector, 24.0, index),
                            ],
                        }))
                    .ToArray(),
            });

    private static AiFacePreparationService CreateService(
        InMemoryFaceIdentityStore store,
        AiFacesSettings? settings = null,
        AiFaceReferencePackStore? referencePackStore = null,
        AiFaceLinkedPerformers? linkedPerformers = null)
    {
        AiFacesSettingsRuntime.Attach(new InMemoryAiFacesSettingsStore(settings));
        return new AiFacePreparationService(
            store,
            new AiAssetFaceClusterer(),
            new AiFaceIdentityReconciler(),
            referencePackStore,
            exclusionStore: null,
            linkedPerformers is null ? null : (_, _) => Task.FromResult(linkedPerformers));
    }

    private static AiFacesSettings ShortVideoPromotionSettings()
        => new()
        {
            PromotionMinimumVideoSamples = 2,
        };

    private static async Task<AiFaceReferencePackStore> CreateReferencePackStoreAsync(string root)
    {
        var archivePath = Path.Combine(root, "reference-pack.saie");
        CreateArchive(
            archivePath,
            new
            {
                version = 1,
                embedder = "test-face-embedder",
                embedding_dim = 2,
                pack_id = "test-reference-pack",
                source_endpoint = "https://stashdb.org/graphql",
                performer_count = 2,
                created_at = "2026-03-24T02:43:03Z",
            },
            [
                new
                {
                    stashdb_id = "reference-performer-1",
                    name = "Reference Performer",
                    aliases = Array.Empty<string>(),
                    disambiguation = (string?)null,
                    sample_count = 4,
                    quality_score = 20.0,
                    image_url = "https://stashdb.org/images/reference-1.jpg",
                },
                new
                {
                    stashdb_id = "reference-performer-2",
                    name = "Other Performer",
                    aliases = Array.Empty<string>(),
                    disambiguation = (string?)null,
                    sample_count = 4,
                    quality_score = 20.0,
                    image_url = "https://stashdb.org/images/reference-2.jpg",
                },
            ],
            [1f, 0f, 0f, 1f],
            2,
            2);

        var store = new AiFaceReferencePackStore(Path.Combine(root, "reference"), new SaieArchiveReader());
        store.Attach(new TestExtensionStore());
        await using var source = File.OpenRead(archivePath);
        var stagedPath = await store.StageUploadAsync(source, Path.GetFileName(archivePath));
        await store.ImportStagedAsync(stagedPath, Path.GetFileName(archivePath));
        return store;
    }

    private static void CreateArchive(string path, object manifest, IReadOnlyList<object> performers, IReadOnlyList<float> centroids, int rows, int columns)
    {
        using var file = File.Create(path);
        using var archive = new ZipArchive(file, ZipArchiveMode.Create, leaveOpen: false);

        var manifestEntry = archive.CreateEntry("manifest.json", CompressionLevel.Fastest);
        using (var writer = new StreamWriter(manifestEntry.Open(), Encoding.UTF8, leaveOpen: false))
        {
            writer.Write(JsonSerializer.Serialize(manifest));
        }

        var performersEntry = archive.CreateEntry("performers.jsonl", CompressionLevel.Fastest);
        using (var writer = new StreamWriter(performersEntry.Open(), Encoding.UTF8, leaveOpen: false))
        {
            foreach (var performer in performers)
            {
                writer.WriteLine(JsonSerializer.Serialize(performer));
            }
        }

        var centroidsEntry = archive.CreateEntry("centroids.npy", CompressionLevel.NoCompression);
        using var stream = centroidsEntry.Open();
        WriteNpy(stream, centroids, rows, columns);
    }

    private static void WriteNpy(Stream stream, IReadOnlyList<float> values, int rows, int columns)
    {
        using var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true);

        writer.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 0x01, 0x00 });

        var header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {columns}), }}";
        var preambleLength = 10;
        var paddingLength = 16 - ((preambleLength + header.Length + 1) % 16);
        if (paddingLength == 16)
        {
            paddingLength = 0;
        }

        var paddedHeader = header + new string(' ', paddingLength) + '\n';
        var headerBytes = Encoding.ASCII.GetBytes(paddedHeader);

        writer.Write((ushort)headerBytes.Length);
        writer.Write(headerBytes);

        foreach (var value in values)
        {
            writer.Write(value);
        }
    }

    private sealed class TestExtensionStore : Cove.Plugins.IExtensionStore
    {
        private readonly Dictionary<string, string> _entries = new(StringComparer.OrdinalIgnoreCase);

        public Task<string?> GetAsync(string key, CancellationToken ct = default)
            => Task.FromResult<string?>(_entries.TryGetValue(key, out var value) ? value : null);

        public Task SetAsync(string key, string value, CancellationToken ct = default)
        {
            _entries[key] = value;
            return Task.CompletedTask;
        }

        public Task DeleteAsync(string key, CancellationToken ct = default)
        {
            _entries.Remove(key);
            return Task.CompletedTask;
        }

        public Task<Dictionary<string, string>> GetAllAsync(CancellationToken ct = default)
            => Task.FromResult(new Dictionary<string, string>(_entries, StringComparer.OrdinalIgnoreCase));
    }

    private sealed class InMemoryAiFacesSettingsStore(AiFacesSettings? settings = null) : IAiFacesSettingsStore
    {
        private AiFacesSettings _settings = (settings ?? new AiFacesSettings()).Normalize();

        public Task<AiFacesSettings> LoadAsync(CancellationToken ct = default)
            => Task.FromResult(new AiFacesSettings
            {
                IdentityMatchThreshold = _settings.IdentityMatchThreshold,
                IdentityAmbiguityMargin = _settings.IdentityAmbiguityMargin,
                AssetClusterSimilarityThreshold = _settings.AssetClusterSimilarityThreshold,
                AssetClusterAmbiguityMargin = _settings.AssetClusterAmbiguityMargin,
                ReferenceMatchThreshold = _settings.ReferenceMatchThreshold,
                ReferenceAmbiguityMargin = _settings.ReferenceAmbiguityMargin,
                PromotionMinimumVideoSamples = _settings.PromotionMinimumVideoSamples,
                PromotionMinimumVideoEvidenceSeconds = _settings.PromotionMinimumVideoEvidenceSeconds,
                PromotionMinimumSparseVideoSamples = _settings.PromotionMinimumSparseVideoSamples,
                SparseVideoPromotionFrameIntervalSeconds = _settings.SparseVideoPromotionFrameIntervalSeconds,
                ConsolidationSimilarityThreshold = _settings.ConsolidationSimilarityThreshold,
                ConsolidationSameAssetSimilarityThreshold = _settings.ConsolidationSameAssetSimilarityThreshold,
                ConsolidationAmbiguityMargin = _settings.ConsolidationAmbiguityMargin,
                DetectionKeyframeIoUThreshold = _settings.DetectionKeyframeIoUThreshold,
                MaxDetectionKeyframesPerTrack = _settings.MaxDetectionKeyframesPerTrack,
                DetectionKeyframeMaxGapSeconds = _settings.DetectionKeyframeMaxGapSeconds,
            }.Normalize());

        public Task SaveAsync(AiFacesSettings settings, CancellationToken ct = default)
        {
            _settings = settings.Normalize();
            return Task.CompletedTask;
        }
    }

    // In-memory IFaceIdentityStore for unit tests. Loads the full snapshot into a deep-cloned working
    // copy on Begin and writes it back on Commit (so a test fails if prep forgets to commit). LoadAsync/
    // SaveAsync remain as test seed/assert helpers.
    private sealed class InMemoryFaceIdentityStore : IFaceIdentityStore
    {
        private FaceIdentitySnapshot _snapshot = new();

        public Task<FaceIdentitySnapshot> LoadAsync(CancellationToken ct = default)
            => Task.FromResult(_snapshot);

        public Task SaveAsync(FaceIdentitySnapshot snapshot, CancellationToken ct = default)
        {
            _snapshot = snapshot;
            return Task.CompletedTask;
        }

        public Task<FaceIdentityTransaction> BeginIncrementalAsync(
            IReadOnlyList<IReadOnlyList<float>> queryVectors,
            IReadOnlyCollection<string> referenceExternalIds,
            int candidateK,
            CancellationToken ct = default)
            => Begin();

        public Task<FaceIdentityTransaction> BeginFullAsync(CancellationToken ct = default)
            => Begin();

        public Task<FaceIdentityTransaction> BeginForFaceKeysAsync(IReadOnlyCollection<string> faceKeys, CancellationToken ct = default)
            => Begin();

        public Task DeleteByFaceKeyAsync(string faceKey, CancellationToken ct = default)
        {
            _snapshot.Identities.RemoveAll(identity => string.Equals(identity.FaceKey, faceKey, StringComparison.Ordinal));
            return Task.CompletedTask;
        }

        public Task ClearAllAsync(CancellationToken ct = default)
        {
            _snapshot = new FaceIdentitySnapshot();
            return Task.CompletedTask;
        }

        private Task<FaceIdentityTransaction> Begin()
            => Task.FromResult<FaceIdentityTransaction>(new InMemoryTransaction(Clone(_snapshot), committed => _snapshot = committed));

        private static FaceIdentitySnapshot Clone(FaceIdentitySnapshot source)
            => new()
            {
                NextIdentityOrdinal = source.NextIdentityOrdinal,
                SeenTogether = [.. source.SeenTogether],
                Identities = source.Identities.Select(static identity => new StoredFaceIdentity
                {
                    FaceKey = identity.FaceKey,
                    Label = identity.Label,
                    LifecycleStatus = identity.LifecycleStatus,
                    PromotionReason = identity.PromotionReason,
                    ReferenceExternalId = identity.ReferenceExternalId,
                    ReferenceDisplayName = identity.ReferenceDisplayName,
                    ReferencePackId = identity.ReferencePackId,
                    ReferenceSuggestionId = identity.ReferenceSuggestionId,
                    QualityScore = identity.QualityScore,
                    CoverAssetId = identity.CoverAssetId,
                    CoverBoundingBox = identity.CoverBoundingBox,
                    CoverQualityScore = identity.CoverQualityScore,
                    CoverObservedAtSeconds = identity.CoverObservedAtSeconds,
                    ObservationCount = identity.ObservationCount,
                    AssetIds = [.. identity.AssetIds],
                    Anchors = identity.Anchors.Select(static anchor => new StoredFaceAnchor
                    {
                        ModelKey = anchor.ModelKey,
                        QualityScore = anchor.QualityScore,
                        Vector = [.. anchor.Vector],
                    }).ToList(),
                }).ToList(),
            };

        private sealed class InMemoryTransaction(FaceIdentitySnapshot snapshot, Action<FaceIdentitySnapshot> commit) : FaceIdentityTransaction
        {
            private readonly Action<FaceIdentitySnapshot> _commit = commit;

            public override FaceIdentitySnapshot Snapshot { get; } = snapshot;

            public override Task CommitAsync(CancellationToken ct = default)
            {
                _commit(Snapshot);
                return Task.CompletedTask;
            }

            public override ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
}