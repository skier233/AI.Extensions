using AI.Faces;

using Cove.Core.Entities;
using Cove.Core.Interfaces;
using Cove.Data;
using Cove.Data.Repositories;
using Cove.Data.Services;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;

using Pgvector;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceSuggesterTests
{
    [Fact]
    public async Task IdentifyUploadSearchesEachDetectionWithoutChangingSnapshots()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        float[] vector = [1, ..new float[511]];
        db.Faces.Add(new Face { Id = 1 });
        db.Embeddings.Add(CreateFaceEmbedding(1, vector));
        SeedSnapshotsFromEmbeddings(db);
        await db.SaveChangesAsync();
        db.ChangeTracker.Clear();

        var result = new AI.Extensions.Abstractions.AiAnalyzeResult
        {
            MediaKind = "image",
            AssetAnalysis = new()
            {
                Detections = [
                    new("face_detections", 0, "face", .91, new(.1, .2, .5, .8)),
                    new("face_detections", 1, "face", .85, new(110, 30, 190, 80)),
                    new("face_detections", 2, "face", .93, new(10, 10, 20, 20))
                ],
                Embeddings = [
                    new("face_embeddings", "region", [0, 1, ..new float[510]], 22, 2),
                    new("face_embeddings", "region", vector, 22, 0)
                ]
            }
        };
        var probes = await AiFaceIdentificationProvider.SearchAsync(db, result, 200, 100, .5, default);
        Assert.Equal(3, probes.Count);
        Assert.Equal(new FaceBox(20, 20, 80, 60), probes[0].BoundingBox);
        Assert.Equal(1, Assert.Single(probes[0].Candidates).FaceId);
        Assert.Equal(new FaceBox(110, 30, 80, 50), probes[1].BoundingBox);
        Assert.Empty(probes[1].Candidates);
        Assert.Empty(probes[2].Candidates);
        Assert.False(db.ChangeTracker.HasChanges());
    }

    [Fact]
    public async Task BatchKeepsLocalSimilarityAndEvidenceSeparateForEachSource()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        db.Performers.AddRange(new Performer { Id = 1, Name = "First" }, new Performer { Id = 2, Name = "Second" });
        db.Faces.AddRange(new Face { Id = 1 }, new Face { Id = 2 },
            new Face { Id = 3, PerformerId = 1 }, new Face { Id = 4, PerformerId = 2 });
        db.Embeddings.AddRange(CreateFaceEmbedding(1, [1, 0]), CreateFaceEmbedding(2, [0, 1]),
            CreateFaceEmbedding(3, [0.9f, 0.1f]), CreateFaceEmbedding(4, [0.1f, 0.9f]));
        SeedSnapshotsFromEmbeddings(db);
        await db.SaveChangesAsync();

        var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
        var results = await suggester.SuggestForBatchAsync([1, 2], 5, new FaceSuggestionOptions());
        foreach (var id in new[] { 1, 2 })
        {
            Assert.Equal(id, results[id][0].PerformerId);
            Assert.Equal(id + 2, Assert.Single(results[id][0].Evidence).FaceId);
        }
    }

    // Linking face 3 to performer 1: face 1 looks like it and its stored suggestion is weak, so it is re-scored;
    // face 2 looks like it too but already has a suggestion no score from one more look could beat; face 4
    // looks nothing like it. Unlinking face 3 instead re-scores the faces whose stored top is performer 1: with
    // four faces every face is in every search's nearest 40, so face 4 counts too.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LinkChangesReScoreOnlyTheFacesTheyCanChange(bool unlink)
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var computed = DateTime.UtcNow;
        db.Performers.AddRange(new Performer { Id = 1, Name = "Linked" }, new Performer { Id = 2, Name = "Other" });
        db.Faces.AddRange(
            new Face { Id = 1, TopSuggestionComputedAt = computed, TopSuggestionLocalPerformerId = 2, TopSuggestionPerformerId = 2, TopSuggestionConfidence = 20 },
            new Face { Id = 2, TopSuggestionComputedAt = computed, TopSuggestionLocalPerformerId = unlink ? 1 : 2, TopSuggestionPerformerId = unlink ? 1 : 2, TopSuggestionConfidence = 99 },
            new Face { Id = 3, PerformerId = unlink ? null : 1 },
            new Face { Id = 4, TopSuggestionComputedAt = computed, TopSuggestionLocalPerformerId = 1, TopSuggestionPerformerId = 1, TopSuggestionConfidence = 5 });
        db.Embeddings.AddRange(CreateFaceEmbedding(1, [1, 0.05f]), CreateFaceEmbedding(2, [1, -0.05f]),
            CreateFaceEmbedding(3, [1, 0]), CreateFaceEmbedding(4, [-1, 0]));
        SeedSnapshotsFromEmbeddings(db);
        await db.SaveChangesAsync();

        var suggester = scope.ServiceProvider.GetRequiredService<AiFaceSuggester>();
        var change = unlink ? new FaceLinkChange(3, 1, null) : new FaceLinkChange(3, null, 1);
        var rescore = await suggester.FindFacesToRescoreAsync([change], CancellationToken.None);

        Assert.Equal(unlink ? [2, 4] : [1], rescore.Order());
    }

    [Fact]
    public void LocalScoreCeilingIsAtLeastAnyScoreWithThatBestSimilarity()
    {
        foreach (var best in new[] { 0.3f, 0.45f, 0.55f, 0.7f, 0.9f })
            Assert.True(AiFaceSuggester.LocalScoreCeiling(best) >= AiFaceSuggester.Calibrate((best * 0.5f + best * 0.35f + 0.15f) * 100f, AiFaceSuggester.LocalCalibration));
    }

    [Theory]
    [InlineData(46f, 47f, 82f)]
    [InlineData(51f, 49.5f, 98f)]
    public void CalibrationPutsBothSourcesOnTheMeasuredScale(float localRaw, float referenceRaw, float lowest)
    {
        // Equal raw scores meant very different odds per source; calibrated, both read the measured share right.
        var local = AiFaceSuggester.Calibrate(localRaw, AiFaceSuggester.LocalCalibration);
        var reference = AiFaceSuggester.Calibrate(referenceRaw, AiFaceSuggester.ReferenceCalibration);
        Assert.InRange(local, lowest - 5f, 99f);
        Assert.True(reference < local);
        Assert.True(AiFaceSuggester.Calibrate(100f, AiFaceSuggester.LocalCalibration) < 100f);
        Assert.Equal(0f, AiFaceSuggester.Calibrate(0f, AiFaceSuggester.ReferenceCalibration));
    }

    [Fact]
    public void ReferenceNeighborsReuseEqualVectorsOnlyWithinOnePack()
    {
        SaieReferencePack Pack(float[] centroid) => new(
            new SaieManifest(1, "model", 2, "pack", null, 1, null),
            [new SaieReferenceIdentity(0, "person", "Person", [], null, 1, 1, null)], centroid);
        var pack = Pack([1, 0]);
        var first = AiFaceSuggester.FindNearestReferenceMatches([1, 0], pack, 12);
        Assert.Single(first);
        Assert.Same(first, AiFaceSuggester.FindNearestReferenceMatches([1, 0], pack, 12));
        Assert.Empty(AiFaceSuggester.FindNearestReferenceMatches([0, 1], pack, 12));
        Assert.Empty(AiFaceSuggester.FindNearestReferenceMatches([1, 0], Pack([0, 1]), 12));
    }

    [Fact]
    public async Task SuggestAsync_RanksPerformersAndSuppressesRejectedMatches()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.AddRange(
                new Performer { Id = 11, Name = "Performer Alpha", ImageBlobId = "alpha-cover" },
                new Performer { Id = 22, Name = "Performer Beta" });
            db.Faces.AddRange(
                new Face { Id = 1, Label = "Target Face", PrimarySourceKey = "face-0001" },
                new Face { Id = 2, Label = "Alpha Match A", PerformerId = 11, PrimarySourceKey = "face-0002" },
                new Face { Id = 3, Label = "Alpha Match B", PerformerId = 11, PrimarySourceKey = "face-0003" },
                new Face { Id = 4, Label = "Beta Match", PerformerId = 22, PrimarySourceKey = "face-0004" });
            db.Embeddings.AddRange(
                CreateFaceEmbedding(1, [1f, 0f]),
                CreateFaceEmbedding(2, [0.98f, 0.02f]),
                CreateFaceEmbedding(3, [0.96f, 0.04f]),
                CreateFaceEmbedding(4, [0.71f, 0.69f]));
            // Retained observations of the source must not fill the entire neighbor window.
            db.Embeddings.AddRange(Enumerable.Range(0, 45).Select(_ => CreateFaceEmbedding(1, [1f, 0f])));
            db.Detections.AddRange(
                CreateFaceDetection(2, DetectionHostType.Image, 101, 0.96f),
                CreateFaceDetection(3, DetectionHostType.Video, 202, 0.93f, observedAtSec: 14.0),
                CreateFaceDetection(4, DetectionHostType.Image, 303, 0.88f));

            SeedSnapshotsFromEmbeddings(db);
            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestions = await suggester.SuggestForAsync(1, 5);

            Assert.Equal(2, suggestions.Count);
            Assert.Equal(11, suggestions[0].PerformerId);
            Assert.Equal("Performer Alpha", suggestions[0].PerformerName);
            Assert.True(suggestions[0].Confidence > suggestions[1].Confidence);
            Assert.Equal([2, 3], suggestions[0].Evidence.Select(item => item.FaceId).OrderBy(id => id).ToArray());
            Assert.Contains("2 of this performer's saved faces", suggestions[0].Why, StringComparison.Ordinal);
            Assert.NotNull(suggestions[0].CoverImageUrl);
        }
    }

    [Fact]
    public async Task SuggestAsync_ReturnsReferenceIdentityWithSyntheticSuggestionIdWhenLocalMatchesAreMissing()
    {
        var referenceRoot = Path.Combine(Path.GetTempPath(), $"ai-face-suggester-reference-{Guid.NewGuid():N}");
        Directory.CreateDirectory(referenceRoot);

        await using var provider = CreateProvider(referenceRoot);

        try
        {
            await using (var scope = provider.CreateAsyncScope())
            {
                var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
                db.Faces.Add(new Face { Id = 10, Label = "Reference Target", PrimarySourceKey = "face-0010" });
                db.Embeddings.Add(CreateFaceEmbedding(10, [1f, 0f]));
                await db.SaveChangesAsync();

                var packStore = scope.ServiceProvider.GetRequiredService<AiFaceReferencePackStore>();
                var archivePath = CreateReferenceArchive(
                    referenceRoot,
                    new
                    {
                        version = 1,
                        embedder = "nsfw_ai_server:image_pipeline_dynamic_v4",
                        embedding_dim = 2,
                        pack_id = "stashdb-pack",
                        source_endpoint = "https://stashdb.org/graphql",
                        performer_count = 1,
                        created_at = "2026-03-24T02:43:03Z",
                    },
                    [
                        new
                        {
                            stashdb_id = "stashdb-performer-1",
                            name = "Reference Performer",
                            aliases = new[] { "Ref Alias" },
                            disambiguation = (string?)null,
                            sample_count = 3,
                            quality_score = 22.0,
                            image_url = "https://stashdb.org/images/reference.jpg",
                        },
                    ],
                    [1f, 0f],
                    1,
                    2);

                await using var stream = File.OpenRead(archivePath);
                var stagedPath = await packStore.StageUploadAsync(stream, Path.GetFileName(archivePath));
                await packStore.ImportStagedAsync(stagedPath, Path.GetFileName(archivePath), null, CancellationToken.None);
            }

            await using (var scope = provider.CreateAsyncScope())
            {
                var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
                var suggestions = await suggester.SuggestForAsync(10, 5);

                var suggestion = Assert.Single(suggestions);
                Assert.Equal(AiFaceReferenceSuggestionIds.FromOrdinal(0), suggestion.PerformerId);
                Assert.Equal("Reference Performer", suggestion.PerformerName);
                Assert.Equal("https://stashdb.org/images/reference.jpg", suggestion.CoverImageUrl);
                Assert.Empty(suggestion.Evidence);
                Assert.Contains("Found in https://stashdb.org", suggestion.Why, StringComparison.OrdinalIgnoreCase);
            }
        }
        finally
        {
            if (Directory.Exists(referenceRoot))
                Directory.Delete(referenceRoot, recursive: true);
        }
    }

    [Fact]
    public async Task SuggestAsync_ShowsTheReferencePhotoForALocalPerformerWithoutAnImage()
    {
        var referenceRoot = Path.Combine(Path.GetTempPath(), $"ai-face-suggester-photo-{Guid.NewGuid():N}");
        Directory.CreateDirectory(referenceRoot);
        await using var provider = CreateProvider(referenceRoot);

        try
        {
            await using (var scope = provider.CreateAsyncScope())
            {
                var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
                // The performer has no image but carries the site id of a reference-pack identity.
                db.Performers.Add(new Performer
                {
                    Id = 11, Name = "Local Name",
                    RemoteIds = [new PerformerRemoteId { Endpoint = "https://stashdb.org/graphql", RemoteId = "stashdb-performer-1" }],
                });
                db.Videos.Add(new Video { Id = 3077, Title = "Video 3077" });
                db.Set<VideoPerformer>().Add(new VideoPerformer { VideoId = 3077, PerformerId = 11 });
                db.Faces.Add(new Face { Id = 1, Label = "Target Face", PrimarySourceKey = "face-0001" });
                db.Embeddings.Add(CreateFaceEmbedding(1, [1f, 0f]));
                db.Detections.Add(CreateFaceDetection(1, DetectionHostType.Video, 3077, 0.97f, observedAtSec: 5.0));
                SeedSnapshotsFromEmbeddings(db);
                await db.SaveChangesAsync();

                var packStore = scope.ServiceProvider.GetRequiredService<AiFaceReferencePackStore>();
                // The reference identity looks nothing like the face, so only the site id ties it to the performer.
                var archivePath = CreateReferenceArchive(
                    referenceRoot,
                    new
                    {
                        version = 1,
                        embedder = "nsfw_ai_server:image_pipeline_dynamic_v4",
                        embedding_dim = 2,
                        pack_id = "stashdb-pack",
                        source_endpoint = "https://stashdb.org/graphql",
                        performer_count = 1,
                        created_at = "2026-03-24T02:43:03Z",
                    },
                    [
                        new
                        {
                            stashdb_id = "stashdb-performer-1",
                            name = "Reference Name",
                            aliases = Array.Empty<string>(),
                            disambiguation = (string?)null,
                            sample_count = 3,
                            quality_score = 22.0,
                            image_url = "https://stashdb.org/images/reference.jpg",
                        },
                    ],
                    [0f, 1f],
                    1,
                    2);
                await using var stream = File.OpenRead(archivePath);
                var stagedPath = await packStore.StageUploadAsync(stream, Path.GetFileName(archivePath));
                await packStore.ImportStagedAsync(stagedPath, Path.GetFileName(archivePath), null, CancellationToken.None);
            }

            await using (var scope = provider.CreateAsyncScope())
            {
                var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
                var suggestion = (await suggester.SuggestForAsync(1, 5)).Single(s => s.PerformerId == 11);

                Assert.Equal("https://stashdb.org/images/reference.jpg", suggestion.CoverImageUrl);
                Assert.False(suggestion.LocalPerformerHasImage);
            }
        }
        finally
        {
            if (Directory.Exists(referenceRoot))
                Directory.Delete(referenceRoot, recursive: true);
        }
    }

    [Fact]
    public async Task SuggestAsync_PrefersExclusiveVideoPerformerWhenFaceHostsAllPointToSamePerformer()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.AddRange(
                new Performer { Id = 11, Name = "Mia Melon" },
                new Performer { Id = 22, Name = "Other Performer" });
            db.Videos.Add(new Video { Id = 3077, Title = "Video 3077" });
            db.Set<VideoPerformer>().Add(new VideoPerformer { VideoId = 3077, PerformerId = 11 });
            db.Faces.AddRange(
                new Face { Id = 1, Label = "Target Face", PrimarySourceKey = "face-0001" },
                new Face { Id = 2, Label = "Weak Other Match", PerformerId = 22, PrimarySourceKey = "face-0002" });
            db.Embeddings.AddRange(
                CreateFaceEmbedding(1, [1f, 0f]),
                CreateFaceEmbedding(2, [0.15f, 0.85f]));
            db.Detections.AddRange(
                CreateFaceDetection(1, DetectionHostType.Video, 3077, 0.97f, observedAtSec: 5.0),
                CreateFaceDetection(2, DetectionHostType.Video, 4040, 0.62f, observedAtSec: 12.0));

            SeedSnapshotsFromEmbeddings(db);
            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestions = await suggester.SuggestForAsync(1, 5);

            Assert.Equal(2, suggestions.Count);
            Assert.Equal(11, suggestions[0].PerformerId);
            Assert.Equal("Mia Melon", suggestions[0].PerformerName);
            Assert.Contains("Already tagged on 1 video or image", suggestions[0].Why, StringComparison.Ordinal);
            Assert.True(suggestions[0].Confidence > suggestions[1].Confidence);
            Assert.Equal(22, suggestions[1].PerformerId);
        }
    }

    [Fact]
    public async Task SuggestAsync_ReturnsHostPerformerSuggestionWithoutFaceEmbeddingMatches()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.Add(new Performer { Id = 77, Name = "Video Performer" });
            db.Videos.AddRange(
                new Video { Id = 7001, Title = "Tagged Video A" },
                new Video { Id = 7002, Title = "Tagged Video B" });
            db.Set<VideoPerformer>().AddRange(
                new VideoPerformer { VideoId = 7001, PerformerId = 77 },
                new VideoPerformer { VideoId = 7002, PerformerId = 77 });
            db.Faces.Add(new Face { Id = 5, Label = "No Embedding Face", PrimarySourceKey = "face-0005" });
            db.Detections.AddRange(
                CreateFaceDetection(5, DetectionHostType.Video, 7001, 0.91f, observedAtSec: 12.0),
                CreateFaceDetection(5, DetectionHostType.Video, 7002, 0.88f, observedAtSec: 48.0));

            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestions = await suggester.SuggestForAsync(5, 5);

            var suggestion = Assert.Single(suggestions);
            Assert.Equal(77, suggestion.PerformerId);
            Assert.Equal("Video Performer", suggestion.PerformerName);
            Assert.Contains("Already tagged on 2 videos or images", suggestion.Why, StringComparison.Ordinal);
            Assert.Contains("every video and image with this face points to this performer", suggestion.Why, StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task SuggestAsync_KeepsSingleHostOnlySuggestionConfidenceWeak()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.Add(new Performer { Id = 78, Name = "Only Video Performer" });
            db.Videos.Add(new Video { Id = 7101, Title = "Single Tagged Video" });
            db.Set<VideoPerformer>().Add(new VideoPerformer { VideoId = 7101, PerformerId = 78 });
            db.Faces.Add(new Face { Id = 6, Label = "Single Host Face", PrimarySourceKey = "face-0006" });
            db.Detections.Add(CreateFaceDetection(6, DetectionHostType.Video, 7101, 0.91f, observedAtSec: 12.0));

            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestion = Assert.Single(await suggester.SuggestForAsync(6, 5));

            Assert.Equal(78, suggestion.PerformerId);
            Assert.Equal(40f, suggestion.Confidence);
            Assert.Contains("Already tagged on 1 video or image", suggestion.Why, StringComparison.Ordinal);
        }
    }

    // A tag another face already explains says nothing about this face: the two images are tagged with a performer
    // only because the other face in them is linked to that performer.
    [Fact]
    public async Task SuggestAsync_IgnoresPerformerTagExplainedByAnotherLinkedFaceOnTheSameImage()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.AddRange(
                new Performer { Id = 31, Name = "Tagged Co-star" },
                new Performer { Id = 32, Name = "Looks Like This Face" });
            db.Images.AddRange(
                new Image { Id = 9001, Title = "Shared Image A" },
                new Image { Id = 9002, Title = "Shared Image B" });
            db.Set<ImagePerformer>().AddRange(
                new ImagePerformer { ImageId = 9001, PerformerId = 31 },
                new ImagePerformer { ImageId = 9002, PerformerId = 31 });
            db.Faces.AddRange(
                new Face { Id = 1, Label = "Target Face", PrimarySourceKey = "face-0001" },
                new Face { Id = 2, Label = "Co-star Face", PerformerId = 31, PrimarySourceKey = "face-0002" },
                new Face { Id = 3, Label = "Same Person Elsewhere", PerformerId = 32, PrimarySourceKey = "face-0003" });
            db.FaceAppearances.AddRange(
                CreateAppearance(1, FaceAppearanceHostType.Image, 9001),
                CreateAppearance(1, FaceAppearanceHostType.Image, 9002),
                CreateAppearance(2, FaceAppearanceHostType.Image, 9001),
                CreateAppearance(2, FaceAppearanceHostType.Image, 9002),
                CreateAppearance(3, FaceAppearanceHostType.Image, 9003));
            db.Embeddings.AddRange(
                CreateFaceEmbedding(1, [1f, 0f]),
                CreateFaceEmbedding(2, [0f, 1f]),
                CreateFaceEmbedding(3, [0.8f, 0.6f]));

            SeedSnapshotsFromEmbeddings(db);
            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestions = await suggester.SuggestForAsync(1, 5);

            Assert.Equal(32, suggestions[0].PerformerId);
            Assert.DoesNotContain(suggestions, static suggestion => suggestion.Why.Contains("tagged", StringComparison.OrdinalIgnoreCase));
        }
    }

    // Only the explained tag is set aside. A second performer tagged on the same video, with no linked face of
    // their own there, is still evidence for the unlinked face.
    [Fact]
    public async Task SuggestAsync_KeepsPerformerTagThatNoOtherLinkedFaceExplains()
    {
        await using var provider = CreateProvider();

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            db.Performers.AddRange(
                new Performer { Id = 41, Name = "Explained Performer" },
                new Performer { Id = 42, Name = "Unexplained Performer" });
            db.Videos.Add(new Video { Id = 9101, Title = "Two Performer Video" });
            db.Set<VideoPerformer>().AddRange(
                new VideoPerformer { VideoId = 9101, PerformerId = 41 },
                new VideoPerformer { VideoId = 9101, PerformerId = 42 });
            db.Faces.AddRange(
                new Face { Id = 1, Label = "Target Face", PrimarySourceKey = "face-0001" },
                new Face { Id = 2, Label = "Explained Performer Face", PerformerId = 41, PrimarySourceKey = "face-0002" },
                // A merged face is a tombstone: its link explains nothing.
                new Face { Id = 4, Label = "Merged Away", PerformerId = 42, MergedIntoFaceId = 2, PrimarySourceKey = "face-0004" });
            db.FaceAppearances.AddRange(
                CreateAppearance(1, FaceAppearanceHostType.Video, 9101),
                CreateAppearance(2, FaceAppearanceHostType.Video, 9101),
                CreateAppearance(4, FaceAppearanceHostType.Video, 9101));

            await db.SaveChangesAsync();
        }

        await using (var scope = provider.CreateAsyncScope())
        {
            var suggester = scope.ServiceProvider.GetRequiredService<IFaceSuggester>();
            var suggestion = Assert.Single(await suggester.SuggestForAsync(1, 5));

            Assert.Equal(42, suggestion.PerformerId);
            Assert.Contains("Already tagged on 1 video or image", suggestion.Why, StringComparison.Ordinal);
        }
    }

    private static FaceAppearance CreateAppearance(int faceId, FaceAppearanceHostType hostType, int hostId)
        => new() { FaceId = faceId, HostType = hostType, HostId = hostId, SampleCount = 1, SourceKey = "ai-faces" };

    private static ServiceProvider CreateProvider(string? referenceRoot = null)
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-suggester-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        var extensionStore = new TestExtensionStore();
        referenceRoot ??= Path.Combine(Path.GetTempPath(), $"ai-face-suggester-pack-{Guid.NewGuid():N}");
        Directory.CreateDirectory(referenceRoot);

        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<DbContext>(static sp => sp.GetRequiredService<CoveContext>());
        services.AddScoped<IFaceRepository, FaceRepository>();
        services.AddScoped<IEmbeddingRepository, EmbeddingRepository>();
        services.AddScoped<IDetectionRepository, DetectionRepository>();
        services.AddScoped<IVideoRepository, VideoRepository>();
        services.AddScoped<IImageRepository, ImageRepository>();
        services.AddScoped<IPerformerRepository, PerformerRepository>();
        services.AddSingleton<SaieArchiveReader>();
        services.AddSingleton(services =>
        {
            var store = new AiFaceReferencePackStore(referenceRoot, services.GetRequiredService<SaieArchiveReader>());
            store.Attach(extensionStore);
            return store;
        });
        services.AddSingleton(_ =>
        {
            var store = new AiFaceReferenceSuggestionDecisionStore();
            store.Attach(extensionStore);
            return store;
        });
        services.AddScoped<IEmbeddingService, EmbeddingService>();
        services.AddScoped<AiFaceReferencePerformerResolver>();
        services.AddScoped<AiFaceSuggester>();
        services.AddScoped<IFaceSuggester>(static sp => sp.GetRequiredService<AiFaceSuggester>());

        return services.BuildServiceProvider();
    }

    // Local suggestions search face snapshots (AI Faces' anchors). Give each face with seeded Cove vectors an
    // identity whose snapshots are those vectors, as a run would have stored them.
    private static void SeedSnapshotsFromEmbeddings(CoveContext db)
    {
        var faces = db.ChangeTracker.Entries<Face>().Select(static entry => entry.Entity).ToDictionary(static face => face.Id);
        foreach (var group in db.ChangeTracker.Entries<Embedding>().Select(static entry => entry.Entity)
                     .Where(static embedding => embedding.HostType == EmbeddingHostType.Face).GroupBy(static embedding => embedding.HostId))
        {
            var face = faces[group.Key];
            face.PrimarySourceKey ??= $"face-{face.Id:0000}";
            var identity = new StoredFaceIdentity
            {
                FaceKey = face.PrimarySourceKey,
                LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                Anchors = group.Select(static embedding => new StoredFaceAnchor
                {
                    ModelKey = "face_embedding_torchexport",
                    QualityScore = 20,
                    Vector = [.. embedding.Vector.ToArray()],
                }).ToList(),
            };
            db.Set<ExtAiFacesIdentityEntity>().Add(DbFaceIdentityStore.NewEntity(identity, DateTime.UtcNow));
        }
    }

    private static Embedding CreateFaceEmbedding(int faceId, IReadOnlyList<float> vector)
        => new()
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            SourceKey = "ext:ai.faces",
            Dim = vector.Count,
            Vector = new Vector(vector.ToArray()),
        };

    private static Detection CreateFaceDetection(int faceId, DetectionHostType hostType, int hostId, float score, double? observedAtSec = null)
        => new()
        {
            HostType = hostType,
            HostId = hostId,
            ObservedAtSec = observedAtSec,
            FrameWidth = 1,
            FrameHeight = 1,
            Class = "face",
            Score = score,
            X = 0.1f,
            Y = 0.1f,
            W = 0.3f,
            H = 0.3f,
            RefKind = "face",
            RefId = faceId,
            SourceKey = "ext:ai.faces",
        };

    private static string CreateReferenceArchive(string root, object manifest, IReadOnlyList<object> performers, IReadOnlyList<float> centroids, int rows, int columns)
    {
        var path = Path.Combine(root, $"reference-{Guid.NewGuid():N}.saie");

        using var file = File.Create(path);
        using var archive = new System.IO.Compression.ZipArchive(file, System.IO.Compression.ZipArchiveMode.Create, leaveOpen: false);

        var manifestEntry = archive.CreateEntry("manifest.json", System.IO.Compression.CompressionLevel.Fastest);
        using (var writer = new StreamWriter(manifestEntry.Open()))
        {
            writer.Write(System.Text.Json.JsonSerializer.Serialize(manifest));
        }

        var performersEntry = archive.CreateEntry("performers.jsonl", System.IO.Compression.CompressionLevel.Fastest);
        using (var writer = new StreamWriter(performersEntry.Open()))
        {
            foreach (var performer in performers)
                writer.WriteLine(System.Text.Json.JsonSerializer.Serialize(performer));
        }

        var centroidsEntry = archive.CreateEntry("centroids.npy", System.IO.Compression.CompressionLevel.NoCompression);
        using (var stream = centroidsEntry.Open())
        {
            WriteNpy(stream, centroids, rows, columns);
        }

        return path;
    }

    private static void WriteNpy(Stream stream, IReadOnlyList<float> values, int rows, int columns)
    {
        using var writer = new BinaryWriter(stream, System.Text.Encoding.ASCII, leaveOpen: true);

        writer.Write(new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y', 0x01, 0x00 });

        var header = $"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {columns}), }}";
        var preambleLength = 10;
        var paddingLength = 16 - ((preambleLength + header.Length + 1) % 16);
        if (paddingLength == 16)
            paddingLength = 0;

        var paddedHeader = header + new string(' ', paddingLength) + '\n';
        var headerBytes = System.Text.Encoding.ASCII.GetBytes(paddedHeader);

        writer.Write((ushort)headerBytes.Length);
        writer.Write(headerBytes);

        foreach (var value in values)
            writer.Write(value);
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

}
