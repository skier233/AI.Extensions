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

public sealed class AiFaceMergeUndoServiceTests
{
    private const string SourceKey = "ext:ai.faces";

    [Fact]
    public async Task KeepApartAsync_WaitsForAnActiveRunAndRemembersAManualUndoOnce()
    {
        await using var provider = CreateProvider();
        var undo = provider.GetRequiredService<AiFaceMergeUndoService>();
        var gate = provider.GetRequiredService<AiFaceIdentityWorkGate>();
        var run = await gate.EnterRunAsync();
        var pending = undo.KeepApartAsync("face-source", "face-target");
        Assert.False(pending.IsCompleted);
        run.Dispose();
        await pending;
        await undo.KeepApartAsync("face-source", "face-target");

        var exclusions = await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync();
        Assert.Single(exclusions.Pairs);
        Assert.True(exclusions.Excludes("face-source", "face-target"));
    }

    // A merge AI Faces made can be taken back: everything the merge moved returns to the merged face, the
    // performer tags follow, and the two faces are kept apart afterwards.
    [Fact]
    public async Task TryUndoAsync_GivesTheMergedFaceBackWhatTheMergeMovedAndKeepsTheTwoApart()
    {
        await using var provider = CreateProvider();
        await using var scope = provider.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
        var performer = new Performer { Name = "Linked" };
        var mergedVideo = new Video { Title = "The merged face's video" };
        var targetVideo = new Video { Title = "The target's video" };
        var target = new Face { Label = "target", PrimarySourceKey = "face-target" };
        var merged = new Face { Label = "merged", PrimarySourceKey = "face-merged" };
        db.AddRange(performer, mergedVideo, targetVideo, target, merged);
        await db.SaveChangesAsync();
        AddEvidence(db, merged.Id, mergedVideo.Id, [0f, 1f, 0f, 0f]);
        AddEvidence(db, target.Id, targetVideo.Id, [1f, 0f, 0f, 0f]);
        await db.SaveChangesAsync();
        var propagation = scope.ServiceProvider.GetRequiredService<IFacePerformerPropagationService>();
        foreach (var face in new[] { target, merged })
        {
            await propagation.ApplyLinkChangeAsync(face.Id, null, performer.Id);
            face.PerformerId = performer.Id;
        }
        await db.SaveChangesAsync();
        await provider.GetRequiredService<IFaceIdentityStateStore>().SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = 3,
            // As after the merge: one identity, holding a snapshot from each face.
            Identities =
            [
                new StoredFaceIdentity
                {
                    FaceKey = "face-target",
                    LifecycleStatus = StoredFaceIdentityLifecycle.Promoted,
                    ObservationCount = 2,
                    Anchors =
                    [
                        new StoredFaceAnchor { ModelKey = "model", QualityScore = 20, Vector = [20f, 0f, 0f, 0f] },
                        new StoredFaceAnchor { ModelKey = "model", QualityScore = 20, Vector = [0f, 20f, 0f, 0f] },
                    ],
                },
            ],
        });

        var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
        var mergeResult = await AiFacePersistedFaceMerger.ApplyAsync(
            faceRepo,
            scope.ServiceProvider.GetRequiredService<IEmbeddingRepository>(),
            scope.ServiceProvider.GetRequiredService<IDetectionRepository>(),
            scope.ServiceProvider.GetRequiredService<ISegmentRepository>(),
            SourceKey,
            new Dictionary<string, string> { ["face-merged"] = "face-target" },
            CancellationToken.None,
            db,
            "Merged in a test");
        await faceRepo.SaveChangesAsync();
        await AiFacePersistedFaceMerger.CompleteAsync(scope.ServiceProvider, mergeResult);
        await faceRepo.SaveChangesAsync();
        Assert.Equal(target.Id, merged.MergedIntoFaceId);
        Assert.Equal(2, await db.FaceAppearances.CountAsync(row => row.FaceId == target.Id));

        var undo = provider.GetRequiredService<AiFaceMergeUndoService>();
        var description = Assert.Single(await undo.DescribeAsync([merged.Id, target.Id]));
        Assert.Equal((merged.Id, "Merged in a test"), (description.MergedFaceId, description.Cause));
        // A merge into another face than the record names is not this provider's to undo.
        Assert.False((await undo.TryUndoAsync(merged.Id, target.Id + 100)).Handled);

        var outcome = await undo.TryUndoAsync(merged.Id, target.Id);
        Assert.True(outcome.Succeeded, outcome.Error);

        db.ChangeTracker.Clear();
        var faces = await db.Faces.AsNoTracking().ToDictionaryAsync(static face => face.Id);
        Assert.Null(faces[merged.Id].MergedIntoFaceId);
        Assert.Equal(performer.Id, faces[merged.Id].PerformerId);
        Assert.Equal(mergedVideo.Id, (await db.FaceAppearances.AsNoTracking().SingleAsync(row => row.FaceId == merged.Id)).HostId);
        Assert.Equal(targetVideo.Id, (await db.FaceAppearances.AsNoTracking().SingleAsync(row => row.FaceId == target.Id)).HostId);
        Assert.Equal(mergedVideo.Id, (await db.Detections.AsNoTracking().SingleAsync(row => row.RefId == merged.Id)).HostId);
        Assert.Equal(mergedVideo.Id, (await db.Segments.AsNoTracking().SingleAsync(row => row.RefId == merged.Id)).HostId);
        Assert.Single(await db.Embeddings.AsNoTracking().Where(row => row.HostId == merged.Id).ToListAsync());
        Assert.Single(await db.Embeddings.AsNoTracking().Where(row => row.HostId == target.Id).ToListAsync());

        // Each face is recognised by its own appearances again, and neither by the other's.
        var identities = (await provider.GetRequiredService<IFaceIdentityStore>().BeginForFaceKeysAsync(["face-merged", "face-target"])).Snapshot.Identities
            .ToDictionary(static identity => identity.FaceKey);
        Assert.All(identities["face-merged"].Anchors, static anchor => Assert.Equal([0f, 20f, 0f, 0f], anchor.Vector));
        Assert.NotEmpty(identities["face-merged"].Anchors);
        Assert.Equal([20f, 0f, 0f, 0f], Assert.Single(identities["face-target"].Anchors).Vector);

        // Nothing merges them straight back: they are recorded as different people, and the merged face stays out
        // of its performer's merges until it is linked again.
        Assert.True((await provider.GetRequiredService<AiFaceIdentityExclusionStore>().LoadAsync()).Excludes("face-merged", "face-target"));
        Assert.Contains("face-merged", await provider.GetRequiredService<AiFaceDoubtfulLinkStore>().LoadAsync(performer.Id));
        Assert.Empty(await undo.DescribeAsync([merged.Id]));
        Assert.False((await undo.TryUndoAsync(merged.Id, target.Id)).Handled);

        // The performer tag on the merged face's video is the merged face's again: unlinking it takes it off.
        var mergedFace = await db.Faces.SingleAsync(face => face.Id == merged.Id);
        await propagation.ApplyLinkChangeAsync(merged.Id, performer.Id, null);
        mergedFace.PerformerId = null;
        await db.SaveChangesAsync();
        Assert.Equal([targetVideo.Id], await db.Set<VideoPerformer>().Where(link => link.PerformerId == performer.Id).Select(link => link.VideoId).ToArrayAsync());
    }

    private static void AddEvidence(CoveContext db, int faceId, int videoId, float[] unitVector)
    {
        db.FaceAppearances.Add(new FaceAppearance { FaceId = faceId, HostType = FaceAppearanceHostType.Video, HostId = videoId, GroupKey = "track", SourceKey = SourceKey });
        db.Detections.Add(new Detection
        {
            HostType = DetectionHostType.Video,
            HostId = videoId,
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
            SourceKey = SourceKey,
        });
        db.Segments.Add(new Segment { HostType = SegmentHostType.Video, HostId = videoId, StartSec = 0, EndSec = 3, Kind = "face", RefId = faceId, SourceKey = SourceKey });
        db.Embeddings.Add(new Embedding
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            Dim = unitVector.Length,
            Vector = new Vector(unitVector),
            Meta = JsonDocument.Parse("""{"norm":"20"}"""),
            SourceKey = SourceKey,
        });
    }

    private static ServiceProvider CreateProvider()
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-merge-undo-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<DbContext>(static sp => sp.GetRequiredService<CoveContext>());
        services.AddSingleton<StoreBackedFaceIdentityStateStore>();
        services.AddSingleton<IFaceIdentityStateStore>(static sp => sp.GetRequiredService<StoreBackedFaceIdentityStateStore>());
        services.AddSingleton<IFaceIdentityStore, DbFaceIdentityStore>();
        services.AddSingleton<StoreBackedAiFacesSettingsStore>();
        services.AddSingleton<IAiFacesSettingsStore>(static sp => sp.GetRequiredService<StoreBackedAiFacesSettingsStore>());
        services.AddSingleton<AiFaceDoubtfulLinkStore>();
        services.AddSingleton<AiFaceIdentityExclusionStore>();
        services.AddSingleton<AiFaceMergeRecordStore>();
        services.AddSingleton<AiFaceIdentityWorkGate>();
        services.AddSingleton<AiFaceMergeUndoService>();
        services.AddScoped<IFaceRepository, FaceRepository>();
        services.AddScoped<IEmbeddingRepository, EmbeddingRepository>();
        services.AddScoped<IDetectionRepository, DetectionRepository>();
        services.AddScoped<ISegmentRepository, SegmentRepository>();
        services.AddScoped<IFacePerformerPropagationService>(static sp => new FacePerformerPropagationService(sp.GetRequiredService<CoveContext>()));
        var provider = services.BuildServiceProvider();
        var store = new MemoryExtensionStore();
        provider.GetRequiredService<StoreBackedFaceIdentityStateStore>().Attach(store);
        provider.GetRequiredService<StoreBackedAiFacesSettingsStore>().Attach(store);
        provider.GetRequiredService<AiFaceDoubtfulLinkStore>().Attach(store);
        provider.GetRequiredService<AiFaceIdentityExclusionStore>().Attach(store);
        provider.GetRequiredService<AiFaceMergeRecordStore>().Attach(store);
        return provider;
    }

    private sealed class MemoryExtensionStore : IExtensionStore
    {
        private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);

        public Task<string?> GetAsync(string key, CancellationToken ct = default)
            => Task.FromResult(_values.TryGetValue(key, out var value) ? value : null);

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
