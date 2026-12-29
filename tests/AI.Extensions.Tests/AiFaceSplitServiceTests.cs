using System.Text.Json;

using AI.Faces;

using Cove.Core.Entities;
using Cove.Core.Interfaces;
using Cove.Data;
using Cove.Data.Repositories;
using Cove.Data.Services;
using Cove.Plugins;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;

using Pgvector;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceSplitServiceTests
{
    private const string SourceKey = "ext:ai.faces";

    [Fact]
    public async Task Split_MovesTheNamedTrackOffTheFaceWithinOneVideo()
    {
        // Jane and a second performer both landed on one face inside video 101, plus Jane alone in 102.
        // Not-present cannot help here — it works per host — so the second performer's track is split off.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var extensionStore = new TestExtensionStore();
        var identityStore = new InMemoryFaceIdentityStore(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 2,
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-0001",
                    Label = "Jane",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    PromotionReason = "video-evidence",
                    AssetIds = ["video-101", "video-102"],
                    Anchors =
                    [
                        new StoredFaceAnchor { ModelKey = "m", QualityScore = 20, Vector = [1f, 0f] },
                        new StoredFaceAnchor { ModelKey = "m", QualityScore = 18, Vector = [0f, 1f] },
                    ],
                },
            ],
        });
        await using var provider = CreateProvider(extensionStore, identityStore);

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-1", vector: [1f, 0f]);
            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-2", vector: [0f, 1f]);
            AddTrack(db, faceId, hostId: 102, runId: "run-102", groupKey: "asset-face-1", vector: [0.99f, 0.0447f]);
            await db.SaveChangesAsync();
        }

        var exclusionStore = provider.GetRequiredService<AiFaceIdentityExclusionStore>();
        var service = new AiFaceSplitService(provider.GetRequiredService<IServiceScopeFactory>(), exclusionStore);

        var result = await service.SplitAsync(faceId, "video", 101, ["asset-face-2"]);

        Assert.True(result.FaceFound);
        Assert.True(result.GroupKeysMatched);
        Assert.True(result.CreatedNewFace);
        Assert.True(result.RecordedIdentitySplit);
        Assert.Equal(1, result.MovedAppearanceCount);
        Assert.Equal(1, result.MovedDetectionCount);
        Assert.Equal(1, result.MovedSegmentCount);
        Assert.Equal(1, result.MovedEmbeddingCount);
        Assert.NotEqual(faceId, result.TargetFaceId);

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();

            // The other track on the same video, and the other video, stay put.
            var appearances = await db.FaceAppearances.ToListAsync();
            Assert.Equal(faceId, appearances.Single(a => a.HostId == 101 && a.GroupKey == "asset-face-1").FaceId);
            Assert.Equal(faceId, appearances.Single(a => a.HostId == 102).FaceId);
            Assert.Equal(result.TargetFaceId, appearances.Single(a => a.HostId == 101 && a.GroupKey == "asset-face-2").FaceId);

            var movedDetection = await db.Detections.SingleAsync(d => d.GroupKey == "asset-face-2");
            Assert.Equal(result.TargetFaceId, (int)movedDetection.RefId!.Value);

            var movedSegment = await db.Segments.SingleAsync(s => s.Title == "asset-face-2");
            Assert.Equal(result.TargetFaceId, (int)movedSegment.RefId!.Value);

            var movedEmbedding = await db.Embeddings.SingleAsync(e =>
                e.Meta!.RootElement.GetProperty("trackKey").GetString() == "asset-face-2");
            Assert.Equal(result.TargetFaceId, movedEmbedding.HostId);
        }

        // The identity graph learned the split, so a re-run cannot rebuild the tangle: the wrong person's
        // anchor left the source identity and seeds the new one.
        var snapshot = await identityStore.LoadAsync();
        var source = snapshot.Identities.Single(identity => identity.FaceKey == "face-0001");
        var created = snapshot.Identities.Single(identity => identity.FaceKey != "face-0001");
        Assert.Equal([1f, 0f], Assert.Single(source.Anchors).Vector);
        Assert.Equal([0f, 1f], Assert.Single(created.Anchors).Vector);
        Assert.Equal(result.TargetFaceKey, created.FaceKey);

        var exclusions = await exclusionStore.LoadAsync();
        Assert.True(exclusions.Excludes("face-0001", created.FaceKey));
    }

    [Fact]
    public async Task Split_GivesTheNewFaceAnIdentityWhenTheMovedPersonLooksLikeManyOthers()
    {
        // The usual real case: the person being moved off Jane's face looks nothing like Jane but like
        // plenty of other identities in the library, so Jane's identity is not among the identities
        // nearest to the moved samples.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var extensionStore = new TestExtensionStore();
        var lookalikes = Enumerable.Range(100, 21).Select(static ordinal => new StoredFaceIdentity
        {
            FaceKey = $"face-{ordinal:0000}",
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = "video-evidence",
            AssetIds = [$"video-{ordinal}"],
            Anchors = [new StoredFaceAnchor { ModelKey = "m", QualityScore = 20, Vector = [0.2f, 0f, 0.98f] }],
        });
        var identityStore = new InMemoryFaceIdentityStore(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 200,
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-0001",
                    Label = "Jane",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    PromotionReason = "video-evidence",
                    AssetIds = ["video-101", "video-102"],
                    Anchors = [new StoredFaceAnchor { ModelKey = "m", QualityScore = 20, Vector = [1f, 0f, 0f] }],
                },
                .. lookalikes,
            ],
        });
        await using var provider = CreateProvider(extensionStore, identityStore);

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-1", vector: [1f, 0f, 0f]);
            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-2", vector: [0f, 0f, 1f]);
            AddTrack(db, faceId, hostId: 102, runId: "run-102", groupKey: "asset-face-1", vector: [0.99f, 0.0447f, 0f]);
            await db.SaveChangesAsync();
        }

        var exclusionStore = provider.GetRequiredService<AiFaceIdentityExclusionStore>();
        var service = new AiFaceSplitService(provider.GetRequiredService<IServiceScopeFactory>(), exclusionStore);

        var result = await service.SplitAsync(faceId, "video", 101, ["asset-face-2"]);

        Assert.True(result.CreatedNewFace);
        Assert.True(result.RecordedIdentitySplit);
        var snapshot = await identityStore.LoadAsync();
        var created = Assert.Single(snapshot.Identities, identity => identity.FaceKey == result.TargetFaceKey);
        Assert.Equal([0f, 0f, 1f], Assert.Single(created.Anchors).Vector);
        Assert.Equal([1f, 0f, 0f], Assert.Single(snapshot.Identities.Single(identity => identity.FaceKey == "face-0001").Anchors).Vector);
        Assert.Equal(23, snapshot.Identities.Count);

        var exclusions = await exclusionStore.LoadAsync();
        Assert.True(exclusions.Excludes("face-0001", result.TargetFaceKey));
    }

    [Fact]
    public async Task Split_RefusesToEmptyTheFace()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(new FaceIdentitySnapshot()));

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-1", vector: [1f, 0f]);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFaceIdentityExclusionStore>());

        var result = await service.SplitAsync(faceId, "video", 101, ["asset-face-1"]);

        Assert.True(result.WouldEmptyFace);
        Assert.Equal(0, result.MovedAppearanceCount);
    }

    [Fact]
    public async Task GetHostTracks_ListsTheFacesTracksOnThatHostOnly()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(new FaceIdentitySnapshot()));

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-1", vector: [1f, 0f], firstSeen: 1);
            AddTrack(db, faceId, hostId: 101, runId: "run-101", groupKey: "asset-face-2", vector: [0f, 1f], firstSeen: 5);
            AddTrack(db, faceId, hostId: 102, runId: "run-102", groupKey: "asset-face-1", vector: [1f, 0f], firstSeen: 2);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFaceIdentityExclusionStore>());

        var tracks = await service.GetHostTracksAsync(faceId, "video", 101);

        Assert.Equal(["asset-face-1", "asset-face-2"], tracks.Select(track => track.GroupKey));
        Assert.All(tracks, track => Assert.NotNull(track.RepresentativeBoundingBox));
    }

    [Fact]
    public async Task GetHostTracks_GroupsTheAppearancesByWhoTheyLookLike()
    {
        // Jane appears three times and a second performer twice. Every pair here scores above the
        // consolidation floor — which is exactly why the two ended up on one face — so similarity alone
        // would put all five in one group. Being on screen together is what forces them apart.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(new FaceIdentitySnapshot()));

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            // Jane: 0-10s, 20-30s, 60-70s.
            AddTrack(db, faceId, 101, "run-101", "jane-a", [1f, 0f], firstSeen: 0, lastSeen: 10);
            AddTrack(db, faceId, 101, "run-101", "jane-b", [0.99f, 0.1411f], firstSeen: 20, lastSeen: 30);
            AddTrack(db, faceId, 101, "run-101", "jane-c", [0.97f, 0.2431f], firstSeen: 60, lastSeen: 70);
            // The other performer, on screen at the same time as Jane's first two clips.
            AddTrack(db, faceId, 101, "run-101", "other-a", [0.87f, 0.4931f], firstSeen: 2, lastSeen: 9);
            AddTrack(db, faceId, 101, "run-101", "other-b", [0.86f, 0.5104f], firstSeen: 22, lastSeen: 29);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFaceIdentityExclusionStore>());

        var tracks = await service.GetHostTracksAsync(faceId, "video", 101);
        var groupByKey = tracks.ToDictionary(track => track.GroupKey, track => track.SuggestedGroup);

        // Jane's three clips land together and the other performer's two land together, without the two
        // people being mixed.
        Assert.Equal(groupByKey["jane-a"], groupByKey["jane-b"]);
        Assert.Equal(groupByKey["jane-a"], groupByKey["jane-c"]);
        Assert.Equal(groupByKey["other-a"], groupByKey["other-b"]);
        Assert.NotEqual(groupByKey["jane-a"], groupByKey["other-a"]);

        // Group 0 is the dominant person, so the pre-selected "odd ones out" are the other performer.
        Assert.Equal(0, groupByKey["jane-a"]);
        Assert.Equal(1, groupByKey["other-a"]);
    }

    [Fact]
    public async Task GetHostTracks_KeepsOneNonOverlappingPersonInASingleGroup()
    {
        // The common case: one performer whose run was broken into several clips. Nothing should be
        // proposed for separation, so the dialog offers no pre-selection.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(new FaceIdentitySnapshot()));

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, 101, "run-101", "a", [1f, 0f], firstSeen: 0, lastSeen: 5);
            AddTrack(db, faceId, 101, "run-101", "b", [0.99f, 0.1411f], firstSeen: 10, lastSeen: 15);
            AddTrack(db, faceId, 101, "run-101", "c", [0.98f, 0.1987f], firstSeen: 20, lastSeen: 25);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFaceIdentityExclusionStore>());

        var tracks = await service.GetHostTracksAsync(faceId, "video", 101);

        Assert.All(tracks, track => Assert.Equal(0, track.SuggestedGroup));
    }

    [Fact]
    public async Task GetHostTracks_SeparatesADissimilarAppearanceEvenWithoutOverlap()
    {
        // Two people who are never on screen together still separate when they simply do not look alike,
        // so the grouping is not relying on the time constraint alone.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(new FaceIdentitySnapshot()));

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddTrack(db, faceId, 101, "run-101", "jane-a", [1f, 0f], firstSeen: 0, lastSeen: 5);
            AddTrack(db, faceId, 101, "run-101", "jane-b", [0.99f, 0.1411f], firstSeen: 10, lastSeen: 15);
            // Well below the 0.72 consolidation floor, and never on screen with the others.
            AddTrack(db, faceId, 101, "run-101", "stranger", [0f, 1f], firstSeen: 30, lastSeen: 35);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFaceIdentityExclusionStore>());

        var tracks = await service.GetHostTracksAsync(faceId, "video", 101);
        var groupByKey = tracks.ToDictionary(track => track.GroupKey, track => track.SuggestedGroup);

        Assert.Equal(groupByKey["jane-a"], groupByKey["jane-b"]);
        Assert.NotEqual(groupByKey["jane-a"], groupByKey["stranger"]);
        Assert.Equal(0, groupByKey["jane-a"]);
    }

    [Fact]
    public async Task Split_CreatesAnUnlinkedFaceWhenTheBestMatchHasTheSourcePerformer()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var identityStore = new InMemoryFaceIdentityStore(LinkedPerformerSnapshot());
        await using var provider = CreateProvider(new TestExtensionStore(), identityStore);
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.True(result.CreatedNewFace);
        Assert.False(result.MergedIntoExistingFace);
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var target = await db.Faces.SingleAsync(face => face.Id == result.TargetFaceId);
        Assert.Null(target.PerformerId);
        Assert.Equal(target.Id, (await db.FaceAppearances.SingleAsync(a => a.GroupKey == "wrong")).FaceId);
    }

    [Fact]
    public async Task Split_UsesAWeakerMatchWhenTheBestMatchHasTheSourcePerformer()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.False(result.CreatedNewFace);
        Assert.True(result.MergedIntoExistingFace);
        Assert.Equal(faces.WeakerId, result.TargetFaceId);
    }

    [Fact]
    public async Task Split_KeepsTheBestMatchWhenTheSourceIsUnlinked()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: false, weakerMatch: true);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.True(result.MergedIntoExistingFace);
        Assert.Equal(faces.SamePerformerId, result.TargetFaceId);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Split_FindsAMatchBehindManyCloserSamplesOfTheSourcePerformer(bool samplesOnSource)
    {
        // Either the source face or another face of its performer can have more close samples than one
        // search returns.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var crowdedFaceId = samplesOnSource ? faces.SourceId : faces.SamePerformerId;
            for (var index = 0; index < 150; index++)
            {
                AddTrack(db, crowdedFaceId, 1000 + index, $"run-crowd-{index}", "crowd", [0f, 0.1f, 0.995f]);
            }

            await db.SaveChangesAsync();
        }

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.Equal(faces.WeakerId, result.TargetFaceId);
    }

    [Fact]
    public async Task Split_UsesAFaceAnEarlierSplitTookOffTheSource()
    {
        // The earlier split recorded that this face is not the source's person. That makes it the likely
        // home for more samples of the same wrong person, not a face to avoid.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);
        await provider.GetRequiredService<AiFaceIdentityExclusionStore>()
            .AddAsync([new AiFaceIdentityExclusionPair("face-0001", "face-0003")]);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.Equal(faces.WeakerId, result.TargetFaceId);
    }

    [Fact]
    public async Task Split_KeepsALaterRunFromMergingTheNewFaceIntoThePerformer()
    {
        // The new face resembles the performer's other face enough to merge with it, so skipping that face
        // as a destination is not enough: the next run would move the samples there after all.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var identityStore = new InMemoryFaceIdentityStore(LinkedPerformerSnapshot());
        await using var provider = CreateProvider(new TestExtensionStore(), identityStore);
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.True(result.CreatedNewFace);
        var snapshot = await identityStore.LoadAsync();
        var exclusions = await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync();
        var links = AiFaceLinkedPerformers.FromLinks([new("face-0001", faces.PerformerId), new("face-0002", faces.PerformerId)]);
        var report = new AiFaceIdentityReconciler().Reconcile(
            snapshot,
            referencePack: null,
            new AiFacesSettings().Normalize(),
            applyReferenceMatches: false,
            new AiFaceReconciliationContext(exclusions, CurrentAssetId: null, links) { LinksLowerMergeFloor = false });

        Assert.DoesNotContain(result.TargetFaceKey!, report.MergedFaceKeyMap.Keys);
        Assert.DoesNotContain(result.TargetFaceKey!, report.MergedFaceKeyMap.Values);
        Assert.Contains(snapshot.Identities, identity => identity.FaceKey == result.TargetFaceKey);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(150)]
    public async Task Split_KeepsAChosenFaceApartFromThePerformersWeakerMatches(int chosenFaceSamples)
    {
        // The unlinked face matches best, but the performer's other face matches too. The moved anchor makes
        // the chosen face resemble that one, so a later run must not merge them.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            for (var index = 0; index < chosenFaceSamples; index++)
            {
                AddTrack(db, faces.WeakerId!.Value, 1000 + index, $"run-chosen-{index}", "track", [0f, 0f, 1f]);
            }

            await db.SaveChangesAsync();
        }

        var result = await SplitWrongTrackAsync(provider, faces.SourceId);

        Assert.Equal(faces.WeakerId, result.TargetFaceId);
        var exclusions = await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync();
        Assert.True(exclusions.Excludes("face-0003", "face-0002"));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Split_KeepsANamedPersonOffTheCloserFacesOfOthers(bool namedPerformerMatches)
    {
        // The unlinked face and the source performer's other face both match better than the named
        // performer's own face, but the user has said who it is.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);
        var (mariaId, mariaFaceId, newFaceId) = await SeedNamedPerformerAsync(provider, namedPerformerMatches);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = mariaId });
        Assert.Equal(namedPerformerMatches, result.MergedIntoExistingFace);
        Assert.Equal(!namedPerformerMatches, result.CreatedNewFace);
        if (namedPerformerMatches)
        {
            Assert.Equal(mariaFaceId, result.TargetFaceId);
        }
        else
        {
            Assert.DoesNotContain(result.TargetFaceId, new[] { faces.SourceId, faces.SamePerformerId, faces.WeakerId!.Value, mariaFaceId, newFaceId });
        }

        // The source performer's other matching face is still kept apart from where the samples went.
        var exclusions = await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync();
        Assert.True(exclusions.Excludes("face-0001", result.TargetFaceKey));
        Assert.True(exclusions.Excludes("face-0002", result.TargetFaceKey));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task Split_UsesTheMovesNewFaceOnlyWhenTheNamedPersonHasNoMatch(bool namedPerformerMatches, bool usesNewFace)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true);
        var (mariaId, mariaFaceId, newFaceId) = await SeedNamedPerformerAsync(provider, namedPerformerMatches);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = mariaId, NewFaceId = newFaceId });

        Assert.False(result.CreatedNewFace);
        Assert.Equal(usesNewFace ? newFaceId : mariaFaceId, result.TargetFaceId);
    }

    [Fact]
    public async Task Split_DoesNotKeepFacesApartWhenTheNamedPersonIsTheSourcePerformer()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = faces.PerformerId });

        Assert.Equal(faces.SamePerformerId, result.TargetFaceId);
        var exclusions = await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync();
        Assert.False(exclusions.Excludes("face-0001", "face-0002"));
    }

    [Fact]
    public async Task Editor_PassesTheNamedPersonOnWhenSplitting()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true, weakerMatch: true);
        var (mariaId, mariaFaceId, _) = await SeedNamedPerformerAsync(provider, matches: true);
        var scopes = provider.GetRequiredService<IServiceScopeFactory>();
        IFaceOccurrenceEditor editor = new ExtensionFaceOccurrenceEditor(
            new AiFaceSplitService(scopes, provider.GetRequiredService<AiFaceIdentityExclusionStore>()),
            new AiFaceNotPresentService(scopes, new AiFacePresenceSuppressionStore()));

        var result = await editor.SplitAsync(faces.SourceId, "video", 101, ["wrong"], new FaceOccurrenceTarget { PerformerId = mariaId });

        Assert.Equal(mariaFaceId, result.TargetFaceId);
    }

    [Fact]
    public async Task Split_DoesNotUseANewFaceThatNowBelongsToSomeoneElse()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true);
        var (mariaId, _, _) = await SeedNamedPerformerAsync(provider, matches: false);

        var result = await SplitWrongTrackAsync(provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = mariaId, NewFaceId = faces.SamePerformerId });

        Assert.True(result.CreatedNewFace);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Split_DoesNotUseAHiddenFaceOfTheNamedPerson(bool ignored)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: true);
        var (mariaId, mariaFaceId, newFaceId) = await SeedNamedPerformerAsync(provider, matches: true);
        await ChangeFaceAsync(provider, mariaFaceId, face =>
        {
            face.Ignored = ignored;
            face.MergedIntoFaceId = ignored ? null : newFaceId;
        });

        var result = await SplitWrongTrackAsync(provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = mariaId });

        Assert.True(result.CreatedNewFace);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Split_DoesNotUseANewFaceThatIsMergedAwayOrTheSource(bool mergedAway)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: false);
        var (mariaId, mariaFaceId, newFaceId) = await SeedNamedPerformerAsync(provider, matches: false);
        await ChangeFaceAsync(provider, newFaceId, face => face.MergedIntoFaceId = mariaFaceId);

        var result = await SplitWrongTrackAsync(
            provider, faces.SourceId, new FaceOccurrenceTarget { PerformerId = mariaId, NewFaceId = mergedAway ? newFaceId : faces.SourceId });

        Assert.True(result.CreatedNewFace);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Split_ForgetsThatTheTargetWasNotPresentOnlyWhenAPersonIsNamed(bool namesPerson)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore(), new InMemoryFaceIdentityStore(LinkedPerformerSnapshot()));
        var faces = await SeedLinkedPerformerAsync(provider, sourceLinked: false);
        var suppressions = new AiFacePresenceSuppressionStore();
        suppressions.Attach(new TestExtensionStore());
        await suppressions.AddAsync([new("face-0002", "video", 101), new("face-0002", "video", 555)]);
        var service = new AiFaceSplitService(
            provider.GetRequiredService<IServiceScopeFactory>(), provider.GetRequiredService<AiFaceIdentityExclusionStore>(), suppressions);

        var result = await service.SplitAsync(
            faces.SourceId, "video", 101, ["wrong"], namesPerson ? new FaceOccurrenceTarget { PerformerId = faces.PerformerId } : null);

        Assert.Equal(faces.SamePerformerId, result.TargetFaceId);
        Assert.Equal(!namesPerson, (await suppressions.GetSuppressedFaceKeysAsync("video", 101)).Contains("face-0002"));
        Assert.Contains("face-0002", await suppressions.GetSuppressedFaceKeysAsync("video", 555));
    }

    private static async Task ChangeFaceAsync(ServiceProvider provider, int faceId, Action<Face> change)
    {
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        change(await db.Faces.SingleAsync(face => face.Id == faceId));
        await db.SaveChangesAsync();
    }

    private static async Task<(int PerformerId, int FaceId, int NewFaceId)> SeedNamedPerformerAsync(ServiceProvider provider, bool matches)
    {
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var maria = new Performer { Name = "Maria" };
        db.Performers.Add(maria);
        await db.SaveChangesAsync();
        var face = new Face { PrimarySourceKey = "face-0004", PerformerId = maria.Id };
        var newFace = new Face { PrimarySourceKey = "face-0005" };
        db.Faces.AddRange(face, newFace);
        await db.SaveChangesAsync();
        AddTrack(db, face.Id, 104, "run-104", "track", matches ? [0f, 0.7f, 0.714f] : [0f, 1f, 0f]);
        await db.SaveChangesAsync();
        return (maria.Id, face.Id, newFace.Id);
    }

    private sealed record LinkedPerformerFaces(int PerformerId, int SourceId, int SamePerformerId, int? WeakerId);

    // Jane's main face holds one track of someone else. Her second face also holds that other person, so it
    // is the closest match for the track.
    private static async Task<LinkedPerformerFaces> SeedLinkedPerformerAsync(
        ServiceProvider provider, bool sourceLinked, bool weakerMatch = false)
    {
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var jane = new Performer { Name = "Jane" };
        db.Performers.Add(jane);
        await db.SaveChangesAsync();

        var source = new Face { PrimarySourceKey = "face-0001", PerformerId = sourceLinked ? jane.Id : null };
        var samePerformer = new Face { PrimarySourceKey = "face-0002", PerformerId = jane.Id };
        var weaker = weakerMatch ? new Face { PrimarySourceKey = "face-0003" } : null;
        db.Faces.AddRange(source, samePerformer);
        if (weaker is not null)
        {
            db.Faces.Add(weaker);
        }

        await db.SaveChangesAsync();
        AddTrack(db, source.Id, 101, "run-101", "own", [1f, 0f, 0f]);
        AddTrack(db, source.Id, 101, "run-101", "wrong", [0f, 0f, 1f]);
        AddTrack(db, samePerformer.Id, 102, "run-102", "track", [0f, 0.1f, 0.995f]);
        if (weaker is not null)
        {
            AddTrack(db, weaker.Id, 103, "run-103", "track", [0f, 0.6f, 0.8f]);
        }

        await db.SaveChangesAsync();
        return new LinkedPerformerFaces(jane.Id, source.Id, samePerformer.Id, weaker?.Id);
    }

    private static FaceIdentitySnapshot LinkedPerformerSnapshot()
        => new()
        {
            NextIdentityOrdinal = 10,
            Identities =
            [
                Identity("face-0001", "video-101", [1f, 0f, 0f], [0f, 0f, 1f]),
                Identity("face-0002", "video-102", [0f, 0.1f, 0.995f]),
            ],
        };

    private static StoredFaceIdentity Identity(string faceKey, string assetId, params float[][] anchors)
        => new()
        {
            FaceKey = faceKey,
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = "video-evidence",
            AssetIds = [assetId],
            Anchors = anchors.Select(static vector => new StoredFaceAnchor { ModelKey = "m", QualityScore = 20, Vector = [.. vector] }).ToList(),
        };

    private static Task<AiFaceSplitResult> SplitWrongTrackAsync(ServiceProvider provider, int sourceFaceId, FaceOccurrenceTarget? named = null)
        => new AiFaceSplitService(
                provider.GetRequiredService<IServiceScopeFactory>(),
                provider.GetRequiredService<AiFaceIdentityExclusionStore>())
            .SplitAsync(sourceFaceId, "video", 101, ["wrong"], named);

    private static void AddTrack(
        CoveContext db,
        int faceId,
        int hostId,
        string runId,
        string groupKey,
        IReadOnlyList<float> vector,
        double firstSeen = 1,
        double? lastSeen = null)
    {
        db.FaceAppearances.Add(new FaceAppearance
        {
            FaceId = faceId,
            HostType = FaceAppearanceHostType.Video,
            HostId = hostId,
            GroupKey = groupKey,
            FirstSeenAtSec = firstSeen,
            LastSeenAtSec = lastSeen ?? firstSeen + 3,
            SampleCount = 4,
            SourceKey = SourceKey,
            SourceRunId = runId,
        });
        db.Detections.Add(new Detection
        {
            HostType = DetectionHostType.Video,
            HostId = hostId,
            FrameWidth = 1,
            FrameHeight = 1,
            Class = "face",
            Score = 0.95f,
            X = 0.1f,
            Y = 0.1f,
            W = 0.3f,
            H = 0.3f,
            RefKind = "face",
            RefId = faceId,
            GroupKey = groupKey,
            SourceKey = SourceKey,
            SourceRunId = runId,
        });
        db.Segments.Add(new Segment
        {
            HostType = SegmentHostType.Video,
            HostId = hostId,
            StartSec = firstSeen,
            EndSec = firstSeen + 3,
            Kind = "face",
            RefId = faceId,
            Title = groupKey,
            Payload = JsonDocument.Parse($$"""{"trackKey":"{{groupKey}}"}"""),
            SourceKey = SourceKey,
            SourceRunId = runId,
        });
        db.Embeddings.Add(new Embedding
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            Dim = vector.Count,
            Vector = new Vector(vector.ToArray()),
            Meta = JsonDocument.Parse($$"""{"trackKey":"{{groupKey}}"}"""),
            SourceKey = SourceKey,
            SourceRunId = runId,
        });
    }

    private static ServiceProvider CreateProvider(IExtensionStore extensionStore, IFaceIdentityStore identityStore)
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-split-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<IFaceRepository, FaceRepository>();
        services.AddScoped<IEmbeddingRepository, EmbeddingRepository>();
        services.AddScoped<IDetectionRepository, DetectionRepository>();
        services.AddScoped<ISegmentRepository, SegmentRepository>();
        services.AddScoped<IEmbeddingService, EmbeddingService>();
        services.AddSingleton(identityStore);
        services.AddSingleton(_ =>
        {
            var store = new AiFaceIdentityExclusionStore();
            store.Attach(extensionStore);
            return store;
        });
        return services.BuildServiceProvider();
    }

    private sealed class FixedSettingsStore : IAiFacesSettingsStore
    {
        public Task<AiFacesSettings> LoadAsync(CancellationToken ct = default)
            => Task.FromResult(new AiFacesSettings().Normalize());

        public Task SaveAsync(AiFacesSettings settings, CancellationToken ct = default)
            => Task.CompletedTask;
    }

    private sealed class InMemoryFaceIdentityStore(FaceIdentitySnapshot seed) : IFaceIdentityStore
    {
        private FaceIdentitySnapshot _snapshot = seed;

        public Task<FaceIdentitySnapshot> LoadAsync(CancellationToken ct = default)
            => Task.FromResult(_snapshot);

        // Like the DB store, an incremental load holds only the candidateK identities nearest to the query
        // vectors, and a face-key load only those keys; a test seeding fewer identities than candidateK
        // therefore sees them all, as before.
        public Task<FaceIdentityTransaction> BeginIncrementalAsync(
            IReadOnlyList<IReadOnlyList<float>> queryVectors,
            IReadOnlyCollection<string> referenceExternalIds,
            int candidateK,
            CancellationToken ct = default)
            => Begin(_snapshot.Identities
                .OrderByDescending(identity => identity.Anchors
                    .SelectMany(anchor => queryVectors.Select(query => Dot(anchor.Vector, query)))
                    .DefaultIfEmpty(double.MinValue)
                    .Max())
                .Take(candidateK));

        public Task<FaceIdentityTransaction> BeginFullAsync(CancellationToken ct = default) => Begin(_snapshot.Identities);

        public Task<FaceIdentityTransaction> BeginForFaceKeysAsync(IReadOnlyCollection<string> faceKeys, CancellationToken ct = default)
            => Begin(_snapshot.Identities.Where(identity => faceKeys.Contains(identity.FaceKey, StringComparer.Ordinal)));

        private static double Dot(IReadOnlyList<float> left, IReadOnlyList<float> right)
            => left.Zip(right, static (l, r) => (double)l * r).Sum();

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

        // Commit writes back what the transaction loaded (changed, removed or added) and keeps every
        // identity it never loaded, as the DB store's diff does.
        private Task<FaceIdentityTransaction> Begin(IEnumerable<StoredFaceIdentity> loaded)
        {
            var loadedKeys = loaded.Select(static identity => identity.FaceKey).ToHashSet(StringComparer.Ordinal);
            var working = Clone(_snapshot, loadedKeys);
            return Task.FromResult<FaceIdentityTransaction>(new InMemoryTransaction(working, committed => _snapshot = new FaceIdentitySnapshot
            {
                NextIdentityOrdinal = committed.NextIdentityOrdinal,
                Identities = _snapshot.Identities
                    .Where(identity => !loadedKeys.Contains(identity.FaceKey))
                    .Concat(committed.Identities)
                    .ToList(),
            }));
        }

        private static FaceIdentitySnapshot Clone(FaceIdentitySnapshot source, IReadOnlySet<string> keys)
            => new()
            {
                NextIdentityOrdinal = source.NextIdentityOrdinal,
                SeenTogether = [.. source.SeenTogether],
                Identities = source.Identities.Where(identity => keys.Contains(identity.FaceKey)).Select(static identity => new StoredFaceIdentity
                {
                    FaceKey = identity.FaceKey,
                    Label = identity.Label,
                    LifecycleStatus = identity.LifecycleStatus,
                    PromotionReason = identity.PromotionReason,
                    ReferenceExternalId = identity.ReferenceExternalId,
                    QualityScore = identity.QualityScore,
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
            public override FaceIdentitySnapshot Snapshot { get; } = snapshot;

            public override Task CommitAsync(CancellationToken ct = default)
            {
                commit(Snapshot);
                return Task.CompletedTask;
            }

            public override ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }

    private sealed class TestExtensionStore : IExtensionStore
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
