using AI.Faces;

using Cove.Core.Entities;
using Cove.Data;
using Cove.Plugins;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceLinkedPerformerConsolidationServiceTests
{
    [Fact]
    public async Task HeldReview_RequiresIndependentFilesAndRechecksOnlyTheConfirmedPair()
    {
        await using var provider = CreateProvider();
        float[] vector = new float[512];
        vector[0] = 1;
        await SeedIdentitiesAsync(provider, Identity("main", vector, 40), Identity("held", vector), Identity("other", vector, 65));
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var performer = new Performer { Name = "Performer" };
        var main = new Face { PrimarySourceKey = "main", Performer = performer };
        var held = new Face { PrimarySourceKey = "held", Performer = performer };
        var other = new Face { PrimarySourceKey = "other", Performer = performer };
        db.AddRange(main, held, other);
        await db.SaveChangesAsync();
        var service = provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>();
        var memory = provider.GetRequiredService<AiFaceDoubtfulLinkStore>();
        await memory.SaveAsync(performer.Id, ["held", "other"]);
        var hostId = 0;
        void Appearance(Face face, int image, string asset, string track)
        {
            db.Add(new FaceAppearance
            {
                FaceId = face.Id, HostType = FaceAppearanceHostType.Image, HostId = image, SourceKey = "ext:ai.faces",
                SourceRunId = "run", GroupKey = track, Payload = System.Text.Json.JsonSerializer.SerializeToDocument(new { assetId = asset, refKey = asset == "repaired" ? "borrowed" : face.PrimarySourceKey, runId = "run", trackKey = track }),
            });
        }
        void Sample(string assetId, string hostRefKey = "main", bool recovered = false)
        {
            var track = "track-" + ++hostId;
            if (assetId != "deleted")
                db.Add(new Image { Id = hostId });
            Appearance(main, hostId, assetId, track);
            if (assetId == "shared")
            {
                Appearance(held, hostId, assetId, "held-track");
                Appearance(other, hostId, assetId, "other-track");
            }
            var meta = new Dictionary<string, string> { ["trackKey"] = track, ["assetId"] = assetId, ["hostRefKey"] = hostRefKey, ["norm"] = "21" };
            if (recovered) meta.Add("recovery", "repair");
            db.Add(new Embedding
            {
                HostType = EmbeddingHostType.Face, HostId = main.Id, SourceRunId = "run", SourceKey = "ext:ai.faces",
                Modality = EmbeddingModality.Face, Kind = "face.embed.v1", KindFamily = "face.v1",
                Dim = 512, Vector = new Pgvector.Vector(vector), Meta = System.Text.Json.JsonSerializer.SerializeToDocument(meta),
            });
        }
        Sample("one");
        Sample("one");
        Sample("deleted");
        Sample("shared");
        Sample("borrowed", "old-fragment");
        Sample("repaired", recovered: true);
        Sample("asset-held");
        await db.SaveChangesAsync();
        async Task<Cove.Core.Interfaces.HeldFace> Inspect() =>
            (await service.InspectAsync(performer.Id, default)).Single(r => r.FaceId == held.Id);
        Assert.Equal("insufficient", (await Inspect()).Reason);
        Assert.False(await service.MergeAsync(performer.Id, held.Id, main.Id, default));
        Sample("two", recovered: true);
        await db.SaveChangesAsync();
        Assert.Equal("ready", (await Inspect()).Reason);
        Assert.Equal("direction", (await service.InspectAsync(performer.Id, default)).Single(r => r.FaceId == other.Id).Reason);
        Assert.False(await service.MergeAsync(performer.Id, held.Id, other.Id, default));
        var ambiguous = new Face { PrimarySourceKey = "held" };
        db.Add(ambiguous);
        await db.SaveChangesAsync();
        Assert.False(await service.MergeAsync(performer.Id, held.Id, main.Id, default));
        db.Remove(ambiguous);
        await db.SaveChangesAsync();
        var exclusions = provider.GetRequiredService<AiFaceIdentityExclusionStore>();
        await exclusions.AddAsync([AiFaceIdentityExclusionPair.TryCreate("main", "held")!.Value]);
        Assert.Equal("separated", (await Inspect()).Reason);
        Assert.False(await service.MergeAsync(performer.Id, held.Id, main.Id, default));
        await exclusions.RemoveAsync("held");
        held.PerformerId = null;
        await db.SaveChangesAsync();
        Assert.False(await service.MergeAsync(performer.Id, held.Id, main.Id, default));
        held.PerformerId = performer.Id;
        await db.SaveChangesAsync();
        Assert.True(await service.MergeAsync(performer.Id, held.Id, main.Id, default));
        Assert.Equal("other", Assert.Single(await memory.LoadAsync(performer.Id)));
        await db.Entry(other).ReloadAsync();
        Assert.Null(other.MergedIntoFaceId);
        await db.Entry(held).ReloadAsync();
        Assert.Equal(main.Id, held.MergedIntoFaceId);
    }

    [Fact]
    public async Task ConsolidateAsync_MergesAPerformersLooseFragmentsIntoItsMainFaceOnly()
    {
        await using var provider = CreateProvider();
        await SeedIdentitiesAsync(
            provider,
            Identity("face-main", [1f, 0f, 0f], observations: 40),
            Identity("face-frag-a", [0.45f, 0.893f, 0f]),
            Identity("face-frag-b", [0.45f, -0.893f, 0f]),
            // Looks almost exactly like the main face, but is linked to someone else.
            Identity("face-other-performer", [0.999f, 0.04f, 0f]),
            // Also a lookalike, but nobody has linked it yet; this task leaves unlinked faces alone.
            Identity("face-unlinked", [0.998f, 0f, 0.06f]));

        int performerId, otherPerformerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            var other = new Performer { Name = "Other performer" };
            db.Performers.AddRange(performer, other);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            otherPerformerId = other.Id;

            var faces = new[]
            {
                new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId },
                new Face { Label = "face-frag-a", PrimarySourceKey = "face-frag-a", PerformerId = performerId },
                new Face { Label = "face-frag-b", PrimarySourceKey = "face-frag-b", PerformerId = performerId },
                new Face { Label = "face-other-performer", PrimarySourceKey = "face-other-performer", PerformerId = otherPerformerId },
                new Face { Label = "face-unlinked", PrimarySourceKey = "face-unlinked" },
                new Face { Label = "external", PrimarySourceKey = "external-key", PerformerId = performerId },
                new Face { Label = "restored", PrimarySourceKey = "face-restored", PerformerId = performerId },
                // Left behind by a move before moves created identities: linked, but with no identity at all.
                new Face { Label = "face-split-0a1b", PrimarySourceKey = "face-split-0a1b", PerformerId = performerId },
            };
            db.Faces.AddRange(faces);
            await db.SaveChangesAsync();

            var hostId = 100;
            db.FaceAppearances.AddRange(faces.Select(face => new FaceAppearance
            {
                FaceId = face.Id,
                HostType = FaceAppearanceHostType.Video,
                HostId = hostId++,
                SourceKey = face.PrimarySourceKey == "external-key" ? "another-provider" : "ext:ai.faces",
                SampleCount = 1,
            }));
            await db.SaveChangesAsync();
        }

        // A restored face has no stored identity. Its exclusion must follow a fragment into the survivor.
        await provider.GetRequiredService<AiFaceIdentityExclusionStore>().AddAsync([new("face-restored", "face-frag-a")]);
        var result = await provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>().ConsolidateAsync(progress: null);

        await using var verificationScope = provider.CreateAsyncScope();
        var verificationDb = verificationScope.ServiceProvider.GetRequiredService<CoveContext>();
        var byKey = await verificationDb.Faces.ToDictionaryAsync(static face => face.PrimarySourceKey!);
        var main = byKey["face-main"];
        Assert.Null(main.MergedIntoFaceId);
        Assert.Null(byKey["external-key"].MergedIntoFaceId);
        Assert.Null(byKey["face-restored"].MergedIntoFaceId);
        Assert.Equal(main.Id, byKey["face-frag-a"].MergedIntoFaceId);
        Assert.Equal(main.Id, byKey["face-frag-b"].MergedIntoFaceId);
        Assert.Equal(main.Id, byKey["face-split-0a1b"].MergedIntoFaceId);
        Assert.Null(byKey["face-other-performer"].MergedIntoFaceId);
        Assert.Null(byKey["face-unlinked"].MergedIntoFaceId);
        Assert.Equal(performerId, main.PerformerId);
        Assert.Equal(otherPerformerId, byKey["face-other-performer"].PerformerId);

        var mainAppearances = await verificationDb.FaceAppearances.Where(appearance => appearance.FaceId == main.Id).ToListAsync();
        Assert.Equal(4, mainAppearances.Count);
        Assert.Equal(4, main.AppearanceCount);

        var identityKeys = await verificationDb.Set<ExtAiFacesIdentityEntity>().Select(static identity => identity.FaceKey).ToListAsync();
        Assert.Equal(["face-main", "face-other-performer", "face-unlinked"], identityKeys.Order(StringComparer.Ordinal));

        // Only the performer with more than one linked face needs a pass.
        Assert.Equal(1, result.PerformerCount);
        Assert.Equal(2, result.MergedIdentityCount);
        Assert.Equal(3, result.MergedPersistedFaceCount);
    }

    [Fact]
    public async Task ConsolidateAsync_LeavesALinkedFaceThatMostlyShowsSomeoneElseOutOfTheMerge()
    {
        // A face linked to the performer by mistake: nine of its snapshots are another person and three
        // are the performer. A genuine fragment resembles those three far more than the main face, and
        // would be pulled into the mistaken face if it took part.
        await using var provider = CreateProvider();
        var someoneElse = Enumerable.Range(0, 9)
            .Select(static index => new[] { 0f, 0f, (float)Math.Sqrt(1 - (0.01 * index * 0.01 * index)), 0.01f * index })
            .ToArray();
        float[] performerLook = [0.5f, 0.866f, 0f, 0f];
        await SeedIdentitiesAsync(
            provider,
            Identity("face-main", [1f, 0f, 0f, 0f], observations: 40),
            Identity("face-mixed", [.. someoneElse, performerLook, performerLook, performerLook], observations: 30),
            Identity("face-frag", [[0.5f, 0.86f, 0.1f, 0f]]));

        int performerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            db.Performers.Add(performer);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            db.Faces.AddRange(
                new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId },
                new Face { Label = "face-mixed", PrimarySourceKey = "face-mixed", PerformerId = performerId },
                new Face { Label = "face-frag", PrimarySourceKey = "face-frag", PerformerId = performerId });
            await db.SaveChangesAsync();
        }

        var result = await provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>().ConsolidateAsync(progress: null);

        await using var verificationScope = provider.CreateAsyncScope();
        var verificationDb = verificationScope.ServiceProvider.GetRequiredService<CoveContext>();
        var byKey = await verificationDb.Faces.ToDictionaryAsync(static face => face.PrimarySourceKey!);
        Assert.Equal(byKey["face-main"].Id, byKey["face-frag"].MergedIntoFaceId);
        Assert.Null(byKey["face-mixed"].MergedIntoFaceId);
        Assert.Equal(performerId, byKey["face-mixed"].PerformerId);
        Assert.Equal(1, result.UnmergedForReviewFaceCount);
    }

    [Fact]
    public async Task ConsolidatePerformerAsync_MergesOnlyThatPerformersFacesAndLeavesDoubtfulLinksOut()
    {
        // face-chain looks nothing like the main face, so it is left out as doubtful even though it resembles
        // face-frag, which joins the main face: resembling another fragment does not confirm a link. The other
        // performer's fragment is not this performer's business.
        await using var provider = CreateProvider();
        await SeedIdentitiesAsync(
            provider,
            Identity("face-main", [1f, 0f, 0f], observations: 40),
            Identity("face-frag", [0.45f, 0.893f, 0f]),
            Identity("face-chain", [0f, 0.9f, 0.436f]),
            Identity("face-other-main", [0f, 0f, 1f], observations: 40),
            Identity("face-other-frag", [0f, 0.45f, 0.893f]));

        int performerId, otherPerformerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            var other = new Performer { Name = "Other performer" };
            db.Performers.AddRange(performer, other);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            otherPerformerId = other.Id;
            var faces = new[]
            {
                new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId },
                new Face { Label = "face-frag", PrimarySourceKey = "face-frag", PerformerId = performerId },
                new Face { Label = "face-chain", PrimarySourceKey = "face-chain", PerformerId = performerId },
                new Face { Label = "face-other-main", PrimarySourceKey = "face-other-main", PerformerId = otherPerformerId },
                new Face { Label = "face-other-frag", PrimarySourceKey = "face-other-frag", PerformerId = otherPerformerId },
            };
            db.Faces.AddRange(faces);
            await db.SaveChangesAsync();
            var hostId = 100;
            db.FaceAppearances.AddRange(faces.Select(face => new FaceAppearance
            {
                FaceId = face.Id,
                HostType = FaceAppearanceHostType.Video,
                HostId = hostId++,
                SourceKey = "ext:ai.faces",
                SampleCount = 1,
            }));
            await db.SaveChangesAsync();
        }

        var result = await provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>().ConsolidatePerformerAsync(performerId);

        await using var verificationScope = provider.CreateAsyncScope();
        var byKey = await verificationScope.ServiceProvider.GetRequiredService<CoveContext>().Faces.ToDictionaryAsync(static face => face.PrimarySourceKey!);
        var main = byKey["face-main"];
        Assert.Null(main.MergedIntoFaceId);
        Assert.Equal(main.Id, byKey["face-frag"].MergedIntoFaceId);
        Assert.Null(byKey["face-chain"].MergedIntoFaceId);
        Assert.Null(byKey["face-other-main"].MergedIntoFaceId);
        Assert.Null(byKey["face-other-frag"].MergedIntoFaceId);
        Assert.Equal(1, result.MergedPersistedFaceCount);
        Assert.Equal(1, result.UnmergedForReviewFaceCount);
    }

    [Fact]
    public async Task ConsolidatePerformerAsync_KeepsADoubtfulLinkOutOnLaterPassesUntilItIsLinkedAgain()
    {
        // The first pass folds face-frag into the main face and leaves face-chain out. The main face then holds
        // face-frag's snapshot, which face-chain resembles, so judging face-chain afresh would merge it after all.
        await using var provider = CreateProvider();
        await SeedIdentitiesAsync(
            provider,
            Identity("face-main", [1f, 0f, 0f], observations: 40),
            Identity("face-frag", [0.45f, 0.893f, 0f]),
            Identity("face-chain", [0f, 0.9f, 0.436f]));

        int performerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            db.Performers.Add(performer);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            db.Faces.AddRange(
                new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId },
                new Face { Label = "face-frag", PrimarySourceKey = "face-frag", PerformerId = performerId },
                new Face { Label = "face-chain", PrimarySourceKey = "face-chain", PerformerId = performerId });
            await db.SaveChangesAsync();
        }

        var service = provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>();
        var first = await service.ConsolidatePerformerAsync(performerId);
        Assert.Equal((1, 1), (first.MergedPersistedFaceCount, first.UnmergedForReviewFaceCount));

        var second = await service.ConsolidatePerformerAsync(performerId);
        Assert.Equal((0, 1), (second.MergedPersistedFaceCount, second.UnmergedForReviewFaceCount));
        await using (var scope = provider.CreateAsyncScope())
        {
            var chain = await scope.ServiceProvider.GetRequiredService<CoveContext>().Faces.SingleAsync(static face => face.PrimarySourceKey == "face-chain");
            Assert.Null(chain.MergedIntoFaceId);

            // Unlinking the face forgets the verdict on the next pass; linking it again judges it afresh.
            chain.PerformerId = null;
            await scope.ServiceProvider.GetRequiredService<CoveContext>().SaveChangesAsync();
        }

        await service.ConsolidatePerformerAsync(performerId);
        Assert.Empty(await provider.GetRequiredService<AiFaceDoubtfulLinkStore>().LoadAsync(performerId));
    }

    [Fact]
    public async Task ConsolidatePerformerAsync_LeavesOutALinkedFaceWithoutSnapshotsWhoseAppearancesShowSomeoneElse()
    {
        // Neither face has an identity, so neither has snapshots; both are judged by the appearance embeddings
        // Cove stored for them. One shows the performer and joins the main face, the other shows someone else.
        await using var provider = CreateProvider();
        await SeedIdentitiesAsync(provider, Identity("face-main", [1f, 0f, 0f], observations: 40));

        int performerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            db.Performers.Add(performer);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            var main = new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId };
            var same = new Face { Label = "face-split-same", PrimarySourceKey = "face-split-same", PerformerId = performerId };
            var other = new Face { Label = "face-split-other", PrimarySourceKey = "face-split-other", PerformerId = performerId };
            db.Faces.AddRange(main, same, other);
            await db.SaveChangesAsync();
            db.Embeddings.AddRange(
                StoredEmbedding(same.Id, [0.8f, 0.6f, 0f]),
                StoredEmbedding(same.Id, [0.9f, 0.436f, 0f]),
                StoredEmbedding(other.Id, [0f, 0f, 1f]),
                StoredEmbedding(other.Id, [0f, 0.1f, 0.995f]));
            await db.SaveChangesAsync();
        }

        var service = provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>();
        var result = await service.ConsolidatePerformerAsync(performerId);
        // Remembered like any other doubtful link, so a later pass leaves it out as well.
        var later = await service.ConsolidatePerformerAsync(performerId);

        await using var verificationScope = provider.CreateAsyncScope();
        var byKey = await verificationScope.ServiceProvider.GetRequiredService<CoveContext>().Faces.ToDictionaryAsync(static face => face.PrimarySourceKey!);
        Assert.Equal(byKey["face-main"].Id, byKey["face-split-same"].MergedIntoFaceId);
        Assert.Null(byKey["face-split-other"].MergedIntoFaceId);
        Assert.Equal((1, 1), (result.MergedPersistedFaceCount, result.UnmergedForReviewFaceCount));
        Assert.Equal((0, 1), (later.MergedPersistedFaceCount, later.UnmergedForReviewFaceCount));
    }

    private static Embedding StoredEmbedding(int faceId, float[] unitVector)
        => new()
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            Dim = unitVector.Length,
            Vector = new Pgvector.Vector(unitVector),
            SourceKey = "ext:ai.faces",
            SourceRunId = "run-1",
        };

    [Fact]
    public async Task ConsolidatePerformerAsync_WaitsForAnAiRunThatIsStillWritingFaces()
    {
        await using var provider = CreateProvider();
        await SeedIdentitiesAsync(
            provider,
            Identity("face-main", [1f, 0f, 0f], observations: 40),
            Identity("face-frag", [0.45f, 0.893f, 0f]));
        int performerId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var performer = new Performer { Name = "Performer" };
            db.Performers.Add(performer);
            await db.SaveChangesAsync();
            performerId = performer.Id;
            db.Faces.AddRange(
                new Face { Label = "face-main", PrimarySourceKey = "face-main", PerformerId = performerId },
                new Face { Label = "face-frag", PrimarySourceKey = "face-frag", PerformerId = performerId });
            await db.SaveChangesAsync();
        }

        var gate = provider.GetRequiredService<AiFaceIdentityWorkGate>();
        var run = await gate.EnterRunAsync();
        var merge = provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>().ConsolidatePerformerAsync(performerId);

        Assert.NotSame(merge, await Task.WhenAny(merge, Task.Delay(300)));
        await using (var scope = provider.CreateAsyncScope())
        {
            Assert.Equal(0, await scope.ServiceProvider.GetRequiredService<CoveContext>().Faces.CountAsync(static face => face.MergedIntoFaceId != null));
        }

        // A run that starts while the merge waits goes after it, so runs cannot keep a merge waiting forever.
        var laterRun = gate.EnterRunAsync();
        run.Dispose();
        Assert.Equal(1, (await merge).MergedPersistedFaceCount);
        (await laterRun).Dispose();
    }

    [Fact]
    public async Task WorkGate_LetsRunsWorkTogetherAndAMergeWorkAlone()
    {
        var gate = new AiFaceIdentityWorkGate();
        var firstRun = await gate.EnterRunAsync();
        var secondRun = await gate.EnterRunAsync();

        var merge = gate.EnterMergeAsync();
        var laterRun = gate.EnterRunAsync();
        firstRun.Dispose();
        await Task.Delay(50);
        Assert.False(merge.IsCompleted);
        secondRun.Dispose();
        var mergeWork = await merge;
        await Task.Delay(50);
        Assert.False(laterRun.IsCompleted);
        mergeWork.Dispose();
        (await laterRun).Dispose();

        // A wait that is cancelled leaves the gate usable.
        var held = await gate.EnterMergeAsync();
        using var cancellation = new CancellationTokenSource(50);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => gate.EnterRunAsync(cancellation.Token));
        using var mergeCancellation = new CancellationTokenSource(50);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => gate.EnterMergeAsync(mergeCancellation.Token));
        held.Dispose();
        (await gate.EnterRunAsync()).Dispose();
        (await gate.EnterMergeAsync()).Dispose();
    }

    [Fact]
    public async Task PersistedMerge_RefusesFacesLinkedToDifferentPerformers()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var first = new Performer { Name = "First" };
        var second = new Performer { Name = "Second" };
        db.Performers.AddRange(first, second);
        await db.SaveChangesAsync();
        db.Faces.AddRange(
            new Face { Label = "target", PrimarySourceKey = "face-target", PerformerId = first.Id },
            new Face { Label = "other-performer", PrimarySourceKey = "face-other", PerformerId = second.Id },
            new Face { Label = "same-performer", PrimarySourceKey = "face-same", PerformerId = first.Id },
            new Face { Label = "unlinked", PrimarySourceKey = "face-unlinked" });
        await db.SaveChangesAsync();

        var faceRepo = scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IFaceRepository>();
        var result = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo,
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IEmbeddingRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IDetectionRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.ISegmentRepository>(),
            "ext:ai.faces",
            new Dictionary<string, string> { ["face-other"] = "face-target", ["face-same"] = "face-target", ["face-unlinked"] = "face-target" },
            CancellationToken.None);
        await faceRepo.SaveChangesAsync();

        var byKey = await db.Faces.ToDictionaryAsync(static face => face.PrimarySourceKey!);
        Assert.Equal(2, result.MergedPersistedFaceCount);
        Assert.Null(byKey["face-other"].MergedIntoFaceId);
        Assert.Equal(second.Id, byKey["face-other"].PerformerId);
        Assert.Equal(byKey["face-target"].Id, byKey["face-same"].MergedIntoFaceId);
        Assert.Equal(byKey["face-target"].Id, byKey["face-unlinked"].MergedIntoFaceId);
    }

    // Cove records which face put a performer on a video. After that face is merged away the record has to
    // follow its appearances, or unlinking the face it was merged into leaves the performer on the video.
    [Fact]
    public async Task PersistedMerge_MovesThePerformerTagOfAMergedFaceToTheFaceItWasMergedInto()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var performer = new Performer { Name = "Linked" };
        var video = new Video { Title = "Shared video" };
        var target = new Face { Label = "target", PrimarySourceKey = "face-target" };
        var duplicate = new Face { Label = "duplicate", PrimarySourceKey = "face-duplicate" };
        db.AddRange(performer, video, target, duplicate);
        await db.SaveChangesAsync();
        db.FaceAppearances.Add(new FaceAppearance { FaceId = duplicate.Id, HostType = FaceAppearanceHostType.Video, HostId = video.Id, SourceKey = "ext:ai.faces" });
        await db.SaveChangesAsync();

        var propagation = scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IFacePerformerPropagationService>();
        foreach (var face in new[] { target, duplicate })
        {
            await propagation.ApplyLinkChangeAsync(face.Id, null, performer.Id);
            face.PerformerId = performer.Id;
        }
        await db.SaveChangesAsync();
        Assert.True(await db.Set<VideoPerformer>().AnyAsync(link => link.VideoId == video.Id && link.PerformerId == performer.Id));

        var faceRepo = scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IFaceRepository>();
        var result = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo,
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IEmbeddingRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IDetectionRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.ISegmentRepository>(),
            "ext:ai.faces",
            new Dictionary<string, string> { ["face-duplicate"] = "face-target" },
            CancellationToken.None);
        await faceRepo.SaveChangesAsync();
        Assert.Equal([(FaceAppearanceHostType.Video, video.Id)], result.HostsToReconcile);
        await AiFacePersistedFaceMerger.CompleteAsync(scope.ServiceProvider, result);
        await faceRepo.SaveChangesAsync();

        // Still tagged while the face it was merged into is linked, and gone once that face is unlinked.
        Assert.True(await db.Set<VideoPerformer>().AnyAsync(link => link.VideoId == video.Id && link.PerformerId == performer.Id));
        await propagation.ApplyLinkChangeAsync(target.Id, performer.Id, null);
        target.PerformerId = null;
        await db.SaveChangesAsync();
        Assert.False(await db.Set<VideoPerformer>().AnyAsync(link => link.VideoId == video.Id && link.PerformerId == performer.Id));
    }

    // One merge can bring a linked and an unlinked face into a face that had no link. That face takes over the
    // link, so the unlinked face's video is the performer's too; and only the linked face's record says the link
    // came from it, so undoing the other merge leaves the link alone.
    [Fact]
    public async Task PersistedMerge_TagsTheVideosOfAnUnlinkedFaceMergedAlongsideALinkedOne()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var performer = new Performer { Name = "Linked" };
        var linkedVideo = new Video { Title = "The linked face's video" };
        var unlinkedVideo = new Video { Title = "The unlinked face's video" };
        var target = new Face { Label = "target", PrimarySourceKey = "face-target" };
        var linked = new Face { Label = "linked", PrimarySourceKey = "face-linked" };
        var unlinked = new Face { Label = "unlinked", PrimarySourceKey = "face-unlinked" };
        db.AddRange(performer, linkedVideo, unlinkedVideo, target, linked, unlinked);
        await db.SaveChangesAsync();
        db.FaceAppearances.AddRange(
            new FaceAppearance { FaceId = linked.Id, HostType = FaceAppearanceHostType.Video, HostId = linkedVideo.Id, SourceKey = "ext:ai.faces" },
            new FaceAppearance { FaceId = unlinked.Id, HostType = FaceAppearanceHostType.Video, HostId = unlinkedVideo.Id, SourceKey = "ext:ai.faces" });
        await db.SaveChangesAsync();
        var propagation = scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IFacePerformerPropagationService>();
        await propagation.ApplyLinkChangeAsync(linked.Id, null, performer.Id);
        linked.PerformerId = performer.Id;
        await db.SaveChangesAsync();

        var faceRepo = scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IFaceRepository>();
        var result = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo,
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IEmbeddingRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.IDetectionRepository>(),
            scope.ServiceProvider.GetRequiredService<Cove.Core.Interfaces.ISegmentRepository>(),
            "ext:ai.faces",
            new Dictionary<string, string> { ["face-linked"] = "face-target", ["face-unlinked"] = "face-target" },
            CancellationToken.None,
            db);
        await faceRepo.SaveChangesAsync();
        await AiFacePersistedFaceMerger.CompleteAsync(scope.ServiceProvider, result);
        await faceRepo.SaveChangesAsync();

        Assert.Equal(performer.Id, target.PerformerId);
        Assert.Equal(
            new[] { linkedVideo.Id, unlinkedVideo.Id }.Order(),
            (await db.Set<VideoPerformer>().Where(link => link.PerformerId == performer.Id).Select(link => link.VideoId).ToArrayAsync()).Order());
        Assert.Equal(
            [(linked.Id, (int?)performer.Id), (unlinked.Id, null)],
            result.Records.Select(static record => (record.MergedFaceId, record.TargetGainedPerformerId)).OrderByDescending(static entry => entry.TargetGainedPerformerId.HasValue).ToArray());
    }

    [Fact]
    public async Task MergeQueue_MergesAPerformerOnlyAfterNoFaceWasLinkedToItForTheQuietPeriod()
    {
        await using var provider = CreateProvider();
        var jobs = new RecordingJobService();
        var clock = new ManualClock();
        var queue = new AiFaceLinkedPerformerMergeQueue(
            jobs,
            provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>(),
            TimeSpan.FromSeconds(30),
            () => clock.Now,
            clock.Delay);

        Assert.Null(queue.GetStatus(1));
        await queue.RequestAsync(0);
        Assert.True(queue.Pump.IsCompleted);

        // A burst of links waits: nothing is merged while the user may still unlink a face linked by mistake.
        await queue.RequestAsync(1);
        await queue.RequestAsync(2);
        await clock.WaitForDelayAsync();
        Assert.Empty(jobs.Work);

        Assert.Equal("waiting", queue.GetStatus(1)?.State);
        Assert.Equal(30, queue.GetStatus(1)?.QuietSeconds);
        Assert.Null(queue.GetStatus(3));

        // A further link to a waiting performer starts its wait again, so the first wait ending merges nothing.
        clock.Advance(TimeSpan.FromSeconds(20));
        await queue.RequestAsync(1);
        await queue.RequestAsync(2);
        clock.Advance(TimeSpan.FromSeconds(10));
        clock.CompleteDelay();
        await clock.WaitForDelayAsync();
        Assert.Empty(jobs.Work);

        // Once the performers have been quiet for the whole period, one job merges them all.
        clock.Advance(TimeSpan.FromSeconds(20));
        clock.CompleteDelay();
        await jobs.WaitForWorkAsync(1);
        await jobs.Work[0](new NullJobProgress(), CancellationToken.None);
        await queue.Pump;
        Assert.Single(jobs.Work);

        Assert.Equal("completed", queue.GetStatus(1)?.State);
        Assert.Equal("completed", queue.GetStatus(2)?.State);
        clock.Advance(TimeSpan.FromMinutes(6));
        Assert.Null(queue.GetStatus(1));

        // A later link starts over.
        await queue.RequestAsync(3);
        await clock.WaitForDelayAsync();
        clock.Advance(TimeSpan.FromSeconds(30));
        clock.CompleteDelay();
        await jobs.WaitForWorkAsync(2);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => jobs.Work[1](new NullJobProgress(), new CancellationToken(true)));
        await queue.Pump;
        Assert.Equal("failed", queue.GetStatus(3)?.State);
    }

    [Fact]
    public async Task MergeQueue_LinkDuringActivationPreservesRecoveredPerformers()
    {
        await using var provider = CreateProvider();
        var store = new TestExtensionStore();
        var clock = new ManualClock();
        var queue = new AiFaceLinkedPerformerMergeQueue(new RecordingJobService(),
            provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>(),
            TimeSpan.FromSeconds(30), () => clock.Now, clock.Delay);
        await store.SetAsync("pending-linked-performer-checks", "[1]");
        var loading = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        store.WaitForRead = loading.Task;
        var activation = queue.RestoreAsync(store);
        var link = queue.RequestAsync(2);
        Assert.False(link.IsCompleted);
        loading.SetResult();
        await Task.WhenAll(activation, link);
        Assert.Equal("waiting", queue.GetStatus(1)?.State);
        Assert.Equal("waiting", queue.GetStatus(2)?.State);
        await queue.StopAsync();
        Assert.Equal("[1,2]", await store.GetAsync("pending-linked-performer-checks"));
    }

    [Fact]
    public async Task MergeQueue_RestoresWaitingChecksButNeverReplaysTheOldJob()
    {
        await using var provider = CreateProvider();
        var store = new TestExtensionStore();
        var jobs = new RecordingJobService();
        var clock = new ManualClock();
        AiFaceLinkedPerformerMergeQueue Create() => new(jobs,
            provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>(),
            TimeSpan.FromSeconds(30), () => clock.Now, clock.Delay);

        var first = Create();
        await first.RestoreAsync(store);
        Assert.True(await first.EnsureQueuedAsync(1));
        await first.RequestAsync(1);
        await first.RequestAsync(2);
        await clock.WaitForDelayAsync();
        clock.Advance(TimeSpan.FromSeconds(30));
        clock.CompleteDelay();
        await jobs.WaitForWorkAsync(1);
        await first.StopAsync();
        Assert.False(await first.EnsureQueuedAsync(3));

        var restarted = Create();
        await restarted.RestoreAsync(store);
        await clock.WaitForDelayAsync();
        Assert.Equal("waiting", restarted.GetStatus(1)?.State);
        Assert.Equal("waiting", restarted.GetStatus(2)?.State);
        await jobs.Work[0](new NullJobProgress(), CancellationToken.None);
        Assert.NotEqual("completed", first.GetStatus(1)?.State);
        Assert.Single(jobs.Work);
        clock.Advance(TimeSpan.FromSeconds(30));
        clock.CompleteDelay();
        await jobs.WaitForWorkAsync(2);
        await jobs.Work[1](new NullJobProgress(), CancellationToken.None);
        await restarted.Pump;
        Assert.Equal("completed", restarted.GetStatus(1)?.State);
        Assert.Equal("completed", restarted.GetStatus(2)?.State);
        Assert.Empty(await store.GetAllAsync());
        await restarted.StopAsync();
        var last = Create();
        await last.RestoreAsync(store);
        Assert.Null(last.GetStatus(1));
        Assert.True(last.Pump.IsCompleted);
    }

    private sealed class ManualClock
    {
        private readonly Lock _lock = new();
        private TaskCompletionSource? _pendingDelay;
        private TaskCompletionSource _delayRequested = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public DateTimeOffset Now { get; private set; } = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);

        public void Advance(TimeSpan by) => Now += by;

        public Task Delay(TimeSpan wait)
        {
            lock (_lock)
            {
                _pendingDelay = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                _delayRequested.TrySetResult();
                return _pendingDelay.Task;
            }
        }

        public Task WaitForDelayAsync()
        {
            lock (_lock)
            {
                return _delayRequested.Task.WaitAsync(TimeSpan.FromSeconds(10));
            }
        }

        public void CompleteDelay()
        {
            lock (_lock)
            {
                var pending = _pendingDelay ?? throw new InvalidOperationException("No delay is pending.");
                _pendingDelay = null;
                _delayRequested = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                pending.SetResult();
            }
        }
    }

    private sealed class RecordingJobService : Cove.Core.Interfaces.IJobService
    {
        public List<Func<Cove.Core.Interfaces.IJobProgress, CancellationToken, Task>> Work { get; } = [];

        public string Enqueue(string type, string description, Func<Cove.Core.Interfaces.IJobProgress, CancellationToken, Task> work, bool exclusive = true)
        {
            lock (Work)
            {
                Work.Add(work);
                return $"job-{Work.Count}";
            }
        }

        public async Task WaitForWorkAsync(int count)
        {
            for (var attempt = 0; attempt < 1000; attempt++)
            {
                lock (Work)
                {
                    if (Work.Count >= count)
                    {
                        return;
                    }
                }

                await Task.Delay(10);
            }

            throw new TimeoutException($"Expected {count} job(s).");
        }

        public bool Cancel(string jobId) => false;
        public bool ReorderQueued(string jobId, string? beforeJobId) => false;
        public Cove.Core.Interfaces.JobInfo? GetJob(string jobId) => null;
        public IReadOnlyList<Cove.Core.Interfaces.JobInfo> GetAllJobs() => [];
        public IReadOnlyList<Cove.Core.Interfaces.JobInfo> GetJobHistory() => [];
    }

    private sealed class NullJobProgress : Cove.Core.Interfaces.IJobProgress
    {
        public void Report(double progress, string? subTask = null) { }
    }

    private static async Task SeedIdentitiesAsync(ServiceProvider provider, params StoredFaceIdentity[] identities)
    {
        var extensionStore = new TestExtensionStore();
        provider.GetRequiredService<StoreBackedFaceIdentityStateStore>().Attach(extensionStore);
        provider.GetRequiredService<StoreBackedAiFacesSettingsStore>().Attach(extensionStore);
        provider.GetRequiredService<AiFaceIdentityExclusionStore>().Attach(extensionStore);
        provider.GetRequiredService<AiFaceDoubtfulLinkStore>().Attach(extensionStore);
        await provider.GetRequiredService<IFaceIdentityStateStore>().SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = identities.Length + 1,
            Identities = identities.ToList(),
        });
    }

    private static StoredFaceIdentity Identity(string faceKey, IReadOnlyList<float> vector, int observations = 4)
        => Identity(faceKey, [vector], observations);

    private static StoredFaceIdentity Identity(string faceKey, IReadOnlyList<IReadOnlyList<float>> vectors, int observations = 4)
        => new()
        {
            FaceKey = faceKey,
            Label = faceKey,
            LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
            PromotionReason = "video-evidence",
            ObservationCount = observations,
            AssetIds = [$"asset-{faceKey}"],
            Anchors = vectors.Select(static vector => new StoredFaceAnchor
            {
                ModelKey = "face_embedding_torchexport",
                QualityScore = 20.0,
                Vector = vector.ToList(),
            }).ToList(),
        };

    private static ServiceProvider CreateProvider(bool failPropagation = false)
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-linked-consolidation-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<DbContext>(static sp => sp.GetRequiredService<CoveContext>());
        services.AddSingleton<StoreBackedFaceIdentityStateStore>();
        services.AddSingleton<IFaceIdentityStateStore>(static services => services.GetRequiredService<StoreBackedFaceIdentityStateStore>());
        services.AddSingleton<IFaceIdentityStore, DbFaceIdentityStore>();
        services.AddSingleton<StoreBackedAiFacesSettingsStore>();
        services.AddSingleton<IAiFacesSettingsStore>(static services => services.GetRequiredService<StoreBackedAiFacesSettingsStore>());
        services.AddSingleton<AiFaceIdentityReconciler>();
        services.AddSingleton<AiFaceLinkedPerformerConsolidationService>();
        services.AddSingleton<AiFaceIdentityExclusionStore>();
        services.AddSingleton<AiFaceDoubtfulLinkStore>();
        services.AddSingleton<AiFaceIdentityWorkGate>();
        services.AddScoped<Cove.Core.Interfaces.IFaceRepository, Cove.Data.Repositories.FaceRepository>();
        services.AddScoped<Cove.Core.Interfaces.IFacePerformerPropagationService>(static sp => new Cove.Data.Services.FacePerformerPropagationService(sp.GetRequiredService<CoveContext>()));
        services.AddScoped<Cove.Core.Interfaces.IEmbeddingRepository, Cove.Data.Repositories.EmbeddingRepository>();
        services.AddScoped<Cove.Core.Interfaces.IDetectionRepository, Cove.Data.Repositories.DetectionRepository>();
        services.AddScoped<Cove.Core.Interfaces.ISegmentRepository, Cove.Data.Repositories.SegmentRepository>();
        if (failPropagation)
        {
            services.AddSingleton<Cove.Core.Interfaces.IFacePerformerPropagationService>(new FailingPropagation());
        }
        return services.BuildServiceProvider();
    }

    [Fact]
    public async Task ConsolidateAsync_PreservesAnExclusionWhenTagRefreshFailsAfterTheMerge()
    {
        await using var provider = CreateProvider(failPropagation: true);
        await SeedIdentitiesAsync(provider,
            Identity("face-main", [1f, 0f, 0f], observations: 40),
            Identity("face-frag", [1f, 0f, 0f]));
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var performer = new Performer { Name = "Performer" };
        var fragment = new Face { PrimarySourceKey = "face-frag", Performer = performer };
        db.Faces.AddRange(fragment, new Face { PrimarySourceKey = "face-main", Performer = performer });
        await db.SaveChangesAsync();
        db.FaceAppearances.Add(new FaceAppearance
        {
            FaceId = fragment.Id, HostType = FaceAppearanceHostType.Video, HostId = 100, SourceKey = "ext:ai.faces",
        });
        await db.SaveChangesAsync();
        var store = provider.GetRequiredService<AiFaceIdentityExclusionStore>();
        await store.AddAsync([new("face-frag", "face-other")]);

        var service = provider.GetRequiredService<AiFaceLinkedPerformerConsolidationService>();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => service.ConsolidatePerformerAsync(performer.Id));

        Assert.Equal("Tag refresh failed", error.Message);
        Assert.True((await store.LoadAsync()).Excludes("face-main", "face-other"));
    }

    private sealed class FailingPropagation : Cove.Core.Interfaces.IFacePerformerPropagationService
    {
        public Task ApplyLinkChangeAsync(int faceId, int? oldPerformerId, int? newPerformerId, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public Task ReconcileHostAsync(FaceAppearanceHostType hostType, int hostId, CancellationToken cancellationToken = default)
            => throw new InvalidOperationException("Tag refresh failed");
    }

    private sealed class TestExtensionStore : IExtensionStore
    {
        private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);

        public Task WaitForRead { get; set; } = Task.CompletedTask;
        public async Task<string?> GetAsync(string key, CancellationToken ct = default)
        {
            await WaitForRead;
            return _values.GetValueOrDefault(key);
        }

        public Task SetAsync(string key, string value, CancellationToken ct = default)
        {
            _values[key] = value;
            return Task.CompletedTask;
        }

        public Task DeleteAsync(string key, CancellationToken ct = default)
        {
            _values.Remove(key);
            return Task.CompletedTask;
        }

        public Task<Dictionary<string, string>> GetAllAsync(CancellationToken ct = default)
            => Task.FromResult(new Dictionary<string, string>(_values, StringComparer.Ordinal));
    }
}
