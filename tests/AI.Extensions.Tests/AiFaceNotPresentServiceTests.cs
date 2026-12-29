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

public sealed class AiFaceNotPresentServiceTests
{
    [Fact]
    public async Task MarkNotPresent_SplitsWrongPersonOccurrenceIntoNewFaceAndRecordsSuppression()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var extensionStore = new TestExtensionStore();
        await using var provider = CreateProvider(extensionStore);

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            // Jane in videos 101 & 102; a different person (Emily) wrongly lumped into the same face from
            // video 103.
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddOccurrence(db, faceId, hostId: 101, runId: "run-101", vector: [1f, 0f]);
            AddOccurrence(db, faceId, hostId: 102, runId: "run-102", vector: [0.99f, 0.0447f]);
            AddOccurrence(db, faceId, hostId: 103, runId: "run-103", vector: [0f, 1f]);
            await db.SaveChangesAsync();
        }

        var suppressionStore = provider.GetRequiredService<AiFacePresenceSuppressionStore>();
        var service = new AiFaceNotPresentService(provider.GetRequiredService<IServiceScopeFactory>(), suppressionStore);

        var result = await service.MarkNotPresentAsync(faceId, "video", 103);

        Assert.True(result.FaceFound);
        Assert.True(result.HostHadFace);
        Assert.Equal(1, result.MovedHostCount);
        Assert.True(result.CreatedNewFace);
        Assert.False(result.SourceFaceEmptied);
        Assert.NotNull(result.TargetFaceId);
        Assert.NotEqual(faceId, result.TargetFaceId);

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var appearances = await db.FaceAppearances.OrderBy(a => a.HostId).ToListAsync();

            Assert.Equal(faceId, appearances.Single(a => a.HostId == 101).FaceId);
            Assert.Equal(faceId, appearances.Single(a => a.HostId == 102).FaceId);
            Assert.Equal(result.TargetFaceId, appearances.Single(a => a.HostId == 103).FaceId);

            // The wrong-person embedding moved with its occurrence.
            var movedEmbedding = await db.Embeddings.SingleAsync(e => e.SourceRunId == "run-103");
            Assert.Equal(result.TargetFaceId, movedEmbedding.HostId);

            var newFace = await db.Faces.SingleAsync(f => f.Id == result.TargetFaceId);
            Assert.StartsWith("face-split-", newFace.PrimarySourceKey);
        }

        var suppressed = await suppressionStore.GetSuppressedFaceKeysAsync("video", 103);
        Assert.Contains("face-0001", suppressed);
    }

    [Fact]
    public async Task MarkNotPresent_ReturnsNoFaceOnHostWhenFaceNotPresentThere()
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var extensionStore = new TestExtensionStore();
        await using var provider = CreateProvider(extensionStore);

        int faceId;
        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "Jane", PrimarySourceKey = "face-0001" };
            db.Faces.Add(face);
            await db.SaveChangesAsync();
            faceId = face.Id;

            AddOccurrence(db, faceId, hostId: 101, runId: "run-101", vector: [1f, 0f]);
            await db.SaveChangesAsync();
        }

        var service = new AiFaceNotPresentService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFacePresenceSuppressionStore>());

        var result = await service.MarkNotPresentAsync(faceId, "video", 999);

        Assert.True(result.FaceFound);
        Assert.False(result.HostHadFace);
    }

    [Fact]
    public async Task MarkNotPresent_CreatesAnUnlinkedFaceWhenTheBestMatchHasTheSourcePerformer()
    {
        var (result, _, _, target) = await MarkOnlyOccurrenceAsync(sourceLinked: true, weakerMatch: false);

        Assert.True(result.CreatedNewFace);
        Assert.False(result.MergedIntoTarget);
        Assert.True(result.SourceFaceEmptied);
        Assert.Null(target.PerformerId);
    }

    [Fact]
    public async Task MarkNotPresent_UsesAWeakerMatchWhenTheBestMatchHasTheSourcePerformer()
    {
        var (result, _, weakerId, _) = await MarkOnlyOccurrenceAsync(sourceLinked: true, weakerMatch: true);

        Assert.True(result.MergedIntoTarget);
        Assert.Equal(weakerId, result.TargetFaceId);
    }

    [Fact]
    public async Task MarkNotPresent_KeepsTheBestMatchWhenTheSourceIsUnlinked()
    {
        var (result, samePerformerId, _, _) = await MarkOnlyOccurrenceAsync(sourceLinked: false, weakerMatch: true);

        Assert.True(result.MergedIntoTarget);
        Assert.Equal(samePerformerId, result.TargetFaceId);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Editor_PassesTheNamedPersonOnWhenMarkingNotPresent(bool offersNewFace)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(new TestExtensionStore());
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var maria = new Performer { Name = "Maria" };
        db.Performers.Add(maria);
        await db.SaveChangesAsync();
        var source = new Face { PrimarySourceKey = "face-0001" };
        var closer = new Face { PrimarySourceKey = "face-0002" };
        var expected = new Face { PrimarySourceKey = "face-0003", PerformerId = offersNewFace ? null : maria.Id };
        db.Faces.AddRange(source, closer, expected);
        await db.SaveChangesAsync();
        AddOccurrence(db, source.Id, hostId: 101, runId: "run-101", vector: [0f, 1f]);
        AddOccurrence(db, closer.Id, hostId: 102, runId: "run-102", vector: [0.1f, 0.995f]);
        AddOccurrence(db, expected.Id, hostId: 103, runId: "run-103", vector: offersNewFace ? [1f, 0f] : [0.6f, 0.8f]);
        await db.SaveChangesAsync();
        var scopes = provider.GetRequiredService<IServiceScopeFactory>();
        var exclusions = new AiFaceIdentityExclusionStore();
        IFaceOccurrenceEditor editor = new ExtensionFaceOccurrenceEditor(
            new AiFaceSplitService(scopes, exclusions),
            new AiFaceNotPresentService(scopes, provider.GetRequiredService<AiFacePresenceSuppressionStore>()));

        var result = await editor.MarkNotPresentAsync(
            source.Id, "video", 101, new FaceOccurrenceTarget { PerformerId = maria.Id, NewFaceId = offersNewFace ? expected.Id : null });

        Assert.Equal(expected.Id, result.TargetFaceId);
        Assert.False(result.CreatedNewFace);
    }

    [Fact]
    public async Task MarkNotPresent_KeepsANamedPersonOffTheCloserFacesOfOthers()
    {
        var extensionStore = new TestExtensionStore();
        var (result, samePerformerId, weakerId, _) = await MarkOnlyOccurrenceAsync(
            sourceLinked: true, weakerMatch: true, extensionStore, named: new FaceOccurrenceTarget { PerformerId = 999 });

        Assert.True(result.CreatedNewFace);
        Assert.NotEqual(samePerformerId, result.TargetFaceId);
        Assert.NotEqual(weakerId, result.TargetFaceId);

        // Neither the source nor its performer's other matching face may take the samples back in a later run.
        var suppressed = await SuppressionStore(extensionStore).GetSuppressedFaceKeysAsync("video", 101);
        Assert.Contains("face-0001", suppressed);
        Assert.Contains("face-0002", suppressed);
    }

    [Fact]
    public async Task MarkNotPresent_LeavesNothingThatContradictsANamedSourcePerformer()
    {
        // The user once said that Jane's other face is not in video 101, and now says that Jane is there.
        var extensionStore = new TestExtensionStore();
        await SuppressionStore(extensionStore).AddAsync(
            [new("face-0002", "video", 101), new("face-0002", "video", 555), new("face-0009", "video", 101)]);

        var (result, samePerformerId, _, _) = await MarkOnlyOccurrenceAsync(
            sourceLinked: true, weakerMatch: false, extensionStore, namesSourcePerformer: true);

        Assert.Equal(samePerformerId, result.TargetFaceId);
        var store = SuppressionStore(extensionStore);
        Assert.Equal(["face-0009"], await store.GetSuppressedFaceKeysAsync("video", 101));
        Assert.Equal(["face-0002"], await store.GetSuppressedFaceKeysAsync("video", 555));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task MarkNotPresent_ForgetsRecordsOfTheNamedPersonOnEveryMovedVideo(bool namesPerson)
    {
        // Emily is wrongly on Jane's face in videos 101 and 102, which move together. Both of Emily's faces were
        // once marked as not present there, and only one of them can be the destination.
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        var extensionStore = new TestExtensionStore();
        await using var provider = CreateProvider(extensionStore);
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var emily = new Performer { Name = "Emily" };
        db.Performers.Add(emily);
        await db.SaveChangesAsync();
        var source = new Face { PrimarySourceKey = "face-0001" };
        var target = new Face { PrimarySourceKey = "face-0002", PerformerId = emily.Id };
        var other = new Face { PrimarySourceKey = "face-0003", PerformerId = emily.Id };
        db.Faces.AddRange(source, target, other);
        await db.SaveChangesAsync();
        AddOccurrence(db, source.Id, hostId: 101, runId: "run-101", vector: [0f, 1f]);
        AddOccurrence(db, source.Id, hostId: 102, runId: "run-102", vector: [0.0447f, 0.99f]);
        AddOccurrence(db, source.Id, hostId: 103, runId: "run-103", vector: [1f, 0f]);
        AddOccurrence(db, source.Id, hostId: 104, runId: "run-104", vector: [0.99f, 0.0447f]);
        AddOccurrence(db, source.Id, hostId: 105, runId: "run-105", vector: [0.98f, 0.0447f]);
        AddOccurrence(db, target.Id, hostId: 201, runId: "run-201", vector: [0f, 1f]);
        await db.SaveChangesAsync();
        var store = SuppressionStore(extensionStore);
        await store.AddAsync(
            from faceKey in new[] { "face-0002", "face-0003", "face-0009" }
            from hostId in new[] { 101, 102, 555 }
            select new AiFacePresenceSuppression(faceKey, "video", hostId));
        var service = new AiFaceNotPresentService(provider.GetRequiredService<IServiceScopeFactory>(), store);

        var result = await service.MarkNotPresentAsync(
            source.Id, "video", 101, namesPerson ? new FaceOccurrenceTarget { PerformerId = emily.Id } : null);

        Assert.Equal(2, result.MovedHostCount);
        Assert.Equal(target.Id, result.TargetFaceId);
        string[] expected = namesPerson ? ["face-0001", "face-0009"] : ["face-0001", "face-0002", "face-0003", "face-0009"];
        Assert.Equal(expected, (await store.GetSuppressedFaceKeysAsync("video", 101)).Order());
        Assert.Equal(expected, (await store.GetSuppressedFaceKeysAsync("video", 102)).Order());
        Assert.Equal(["face-0002", "face-0003", "face-0009"], (await store.GetSuppressedFaceKeysAsync("video", 555)).Order());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MarkNotPresent_KeepsALaterRunFromAttachingThePerformersOtherFace(bool otherFaceIsOnHost)
    {
        // The next run would match the moved samples to the performer's other face. A face that is already on
        // the video was not part of the user's decision, so it stays allowed there.
        var extensionStore = new TestExtensionStore();
        await MarkOnlyOccurrenceAsync(sourceLinked: true, weakerMatch: false, extensionStore, otherFaceIsOnHost);

        var suppressionStore = new AiFacePresenceSuppressionStore();
        suppressionStore.Attach(extensionStore);
        var suppressed = await suppressionStore.GetSuppressedFaceKeysAsync("video", 101);
        Assert.Contains("face-0001", suppressed);
        Assert.Equal(!otherFaceIsOnHost, suppressed.Contains("face-0002"));
    }

    // A face whose only occurrence is someone else, beside a closer face of the same performer. Cove sends
    // a separation here when it would leave the source face empty.
    private static async Task<(AiFaceNotPresentResult Result, int SamePerformerId, int? WeakerId, Face Target)> MarkOnlyOccurrenceAsync(
        bool sourceLinked, bool weakerMatch, TestExtensionStore? extensionStore = null, bool otherFaceIsOnHost = false,
        FaceOccurrenceTarget? named = null, bool namesSourcePerformer = false)
    {
        AiFacesSettingsRuntime.Attach(new FixedSettingsStore());
        await using var provider = CreateProvider(extensionStore ?? new TestExtensionStore());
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
        AddOccurrence(db, source.Id, hostId: 101, runId: "run-101", vector: [0f, 1f]);
        AddOccurrence(db, samePerformer.Id, hostId: 102, runId: "run-102", vector: [0.1f, 0.995f]);
        if (otherFaceIsOnHost)
        {
            AddOccurrence(db, samePerformer.Id, hostId: 101, runId: "run-101", vector: [0.1f, 0.995f]);
        }

        if (weaker is not null)
        {
            AddOccurrence(db, weaker.Id, hostId: 103, runId: "run-103", vector: [0.6f, 0.8f]);
        }

        await db.SaveChangesAsync();
        var service = new AiFaceNotPresentService(
            provider.GetRequiredService<IServiceScopeFactory>(),
            provider.GetRequiredService<AiFacePresenceSuppressionStore>());

        var result = await service.MarkNotPresentAsync(
            source.Id, "video", 101, namesSourcePerformer ? new FaceOccurrenceTarget { PerformerId = jane.Id } : named);

        var target = await db.Faces.AsNoTracking().SingleAsync(face => face.Id == result.TargetFaceId);
        return (result, samePerformer.Id, weaker?.Id, target);
    }

    private static AiFacePresenceSuppressionStore SuppressionStore(IExtensionStore extensionStore)
    {
        var store = new AiFacePresenceSuppressionStore();
        store.Attach(extensionStore);
        return store;
    }

    private static void AddOccurrence(CoveContext db, int faceId, int hostId, string runId, IReadOnlyList<float> vector)
    {
        db.FaceAppearances.Add(new FaceAppearance
        {
            FaceId = faceId,
            HostType = FaceAppearanceHostType.Video,
            HostId = hostId,
            SourceKey = "ext:ai.faces",
            SourceRunId = runId,
            SampleCount = 4,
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
            SourceKey = "ext:ai.faces",
            SourceRunId = runId,
        });
        db.Embeddings.Add(new Embedding
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            SourceKey = "ext:ai.faces",
            SourceRunId = runId,
            Dim = vector.Count,
            Vector = new Vector(vector.ToArray()),
        });
    }

    private static ServiceProvider CreateProvider(IExtensionStore extensionStore)
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-not-present-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<IFaceRepository, FaceRepository>();
        services.AddScoped<IEmbeddingRepository, EmbeddingRepository>();
        services.AddScoped<IDetectionRepository, DetectionRepository>();
        services.AddScoped<ISegmentRepository, SegmentRepository>();
        services.AddScoped<IEmbeddingService, EmbeddingService>();
        services.AddSingleton(_ =>
        {
            var store = new AiFacePresenceSuppressionStore();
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
