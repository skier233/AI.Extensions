using System.Text.Json;

using AI.Faces;

using Cove.Core.Entities;
using Cove.Core.Interfaces;
using Cove.Data;
using Cove.Data.Services;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Diagnostics;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceMissingPerformerRepairServiceTests
{
    private const string SourceKey = "ext:ai.faces";
    private const string OwnershipId = "cove.face-performer-propagation";

    [Fact]
    public async Task RepairAsync_AddsThePerformerAfterAnUnlinkedClusterWasMergedAndTheFaceLinkOwnsIt()
    {
        await using var library = new Library();
        var performer = await library.PerformerAsync();
        var face = await library.FaceAsync("face-target", performer);
        await library.FaceAsync("face-merged", mergedInto: face);
        var image = await library.ImageAsync();
        var video = await library.VideoAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, image, "face-merged");
        await library.AppearAsync(face, FaceAppearanceHostType.Video, video, "face-merged");

        var result = await library.Service.RepairAsync(progress: null);

        Assert.Equal(new AiFaceMissingPerformerResult(2, 2, 0, 0, 0), result);
        Assert.Equal([performer], await library.ImagePerformersAsync(image));
        Assert.Equal([performer], await library.VideoPerformersAsync(video));

        // The face link owns what the repair added, so unlinking takes it off again.
        await library.UseAsync(async (db, services) =>
        {
            await services.GetRequiredService<IFacePerformerPropagationService>().ApplyLinkChangeAsync(face, performer, null);
            (await db.Faces.SingleAsync(row => row.Id == face)).PerformerId = null;
            await db.SaveChangesAsync();
        });
        Assert.Empty(await library.ImagePerformersAsync(image));
        Assert.Empty(await library.VideoPerformersAsync(video));
    }

    [Fact]
    public async Task RepairAsync_FollowsAChainOfMergesToTheFaceThatHoldsTheAppearance()
    {
        await using var library = new Library();
        var performer = await library.PerformerAsync();
        var face = await library.FaceAsync("face-target", performer);
        var middle = await library.FaceAsync("face-middle", mergedInto: face);
        await library.FaceAsync("face-first", mergedInto: middle);
        var image = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, image, "face-first");

        Assert.Equal(1, (await library.Service.RepairAsync(progress: null)).RepairedCount);
        Assert.Equal([performer], await library.ImagePerformersAsync(image));
    }

    [Fact]
    public async Task RepairAsync_ASecondRunFindsNothing()
    {
        await using var library = new Library();
        var (_, _, _) = await library.AffectedImageAsync();

        Assert.Equal(1, (await library.Service.RepairAsync(progress: null)).RepairedCount);
        var before = await library.OwnershipAsync();
        var second = await library.Service.RepairAsync(progress: null);

        Assert.Equal(new AiFaceMissingPerformerResult(0, 0, 0, 0, 0), second);
        Assert.Equal(before, await library.OwnershipAsync());
    }

    [Fact]
    public async Task RepairAsync_LeavesItemsThatNeedNothing()
    {
        await using var library = new Library();
        var performer = await library.PerformerAsync();
        var face = await library.FaceAsync("face-target", performer);
        await library.FaceAsync("face-merged", mergedInto: face);
        await library.FaceAsync("face-elsewhere", mergedInto: await library.FaceAsync("face-other"));
        await library.FaceAsync("face-separate");
        var ignored = await library.FaceAsync("face-ignored", performer, ignored: true);
        await library.FaceAsync("face-merged-into-ignored", mergedInto: ignored);
        var unlinked = await library.FaceAsync("face-unlinked");
        await library.FaceAsync("face-merged-into-unlinked", mergedInto: unlinked);

        // Already has the performer, added by hand: it must not become the face link's.
        var tagged = await library.ImageAsync(performer);
        await library.AppearAsync(face, FaceAppearanceHostType.Image, tagged, "face-merged");
        // Missing, but no merge explains it.
        var own = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, own, "face-target");
        var separate = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, separate, "face-separate");
        var elsewhere = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, elsewhere, "face-elsewhere");
        var noKey = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, noKey, refKey: null);
        // Another provider's appearance.
        var foreign = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, foreign, "face-merged", "ext:other");
        var onIgnored = await library.ImageAsync();
        await library.AppearAsync(ignored, FaceAppearanceHostType.Image, onIgnored, "face-merged-into-ignored");
        var onUnlinked = await library.ImageAsync();
        await library.AppearAsync(unlinked, FaceAppearanceHostType.Image, onUnlinked, "face-merged-into-unlinked");
        // Deleted media.
        await library.AppearAsync(face, FaceAppearanceHostType.Image, 9001, "face-merged");
        await library.AppearAsync(face, FaceAppearanceHostType.Video, 9002, "face-merged");

        Assert.Equal(new AiFaceMissingPerformerResult(0, 0, 0, 0, 0), await library.Service.RepairAsync(progress: null));

        Assert.Equal([performer], await library.ImagePerformersAsync(tagged));
        foreach (var image in new[] { own, separate, elsewhere, noKey, foreign, onIgnored, onUnlinked, 9001 })
            Assert.Empty(await library.ImagePerformersAsync(image));
        Assert.Empty(await library.OwnershipAsync());
    }

    [Fact]
    public async Task RepairAsync_AddsBothPerformersOfTwoLinkedFacesOnOneImageAndCountsItOnce()
    {
        await using var library = new Library();
        var first = await library.PerformerAsync();
        var second = await library.PerformerAsync();
        var firstFace = await library.FaceAsync("face-1", first);
        var secondFace = await library.FaceAsync("face-2", second);
        await library.FaceAsync("face-1-merged", mergedInto: firstFace);
        await library.FaceAsync("face-2-merged", mergedInto: secondFace);
        var image = await library.ImageAsync();
        await library.AppearAsync(firstFace, FaceAppearanceHostType.Image, image, "face-1-merged");
        await library.AppearAsync(secondFace, FaceAppearanceHostType.Image, image, "face-2-merged");

        Assert.Equal(new AiFaceMissingPerformerResult(1, 1, 0, 0, 0), await library.Service.RepairAsync(progress: null));
        Assert.Equal([first, second], await library.ImagePerformersAsync(image));
    }

    [Fact]
    public async Task RepairAsync_SkipsAnItemWhosePerformerWasRemovedByHand()
    {
        await using var library = new Library();
        var (image, _, _) = await library.AffectedImageAsync();
        await library.Service.RepairAsync(progress: null);
        // Cove's image editor deletes the link and leaves the ownership row.
        await library.UseAsync(async (db, _) =>
        {
            db.RemoveRange(await db.Set<ImagePerformer>().Where(row => row.ImageId == image).ToListAsync());
            await db.SaveChangesAsync();
        });

        Assert.Equal(new AiFaceMissingPerformerResult(1, 0, 0, 1, 0), await library.Service.RepairAsync(progress: null));
        Assert.Empty(await library.ImagePerformersAsync(image));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RepairAsync_SkipsAnItemWhereAnotherFacesMissingPerformerWouldBeAddedToo(bool ignored)
    {
        await using var library = new Library();
        var (image, _, _) = await library.AffectedImageAsync();
        // No merge explains this one, and reconciling adds the performer of every linked face, ignored ones included.
        var other = await library.FaceAsync("face-other", await library.PerformerAsync(), ignored: ignored);
        await library.AppearAsync(other, FaceAppearanceHostType.Image, image, "face-other");

        Assert.Equal(new AiFaceMissingPerformerResult(1, 0, 0, 0, 1), await library.Service.RepairAsync(progress: null));
        Assert.Empty(await library.ImagePerformersAsync(image));
    }

    [Fact]
    public async Task RepairAsync_SkipsAnItemWhereAnotherPerformerWouldBeRemoved()
    {
        await using var library = new Library();
        var (image, _, _) = await library.AffectedImageAsync();
        var stale = await library.PerformerAsync();
        await library.UseAsync(async (db, _) =>
        {
            db.Add(new ImagePerformer { ImageId = image, PerformerId = stale });
            db.Add(new ExtensionData { ExtensionId = OwnershipId, Key = $"performer-assignment:777:{stale}:image:{image}", Value = "{}" });
            await db.SaveChangesAsync();
        });

        Assert.Equal(new AiFaceMissingPerformerResult(1, 0, 0, 0, 1), await library.Service.RepairAsync(progress: null));
        Assert.Equal([stale], await library.ImagePerformersAsync(image));
    }

    [Fact]
    public async Task RepairAsync_CountsAFailedItemAndRepairsTheOthersInItsBatch()
    {
        await using var library = new Library();
        var (image, face, performer) = await library.AffectedImageAsync();
        // The later item fails, when the first one's performer is already waiting to be saved.
        var failing = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, failing, "face-merged");
        library.FailingHostId = failing;

        Assert.Equal(new AiFaceMissingPerformerResult(2, 1, 1, 0, 0), await library.Service.RepairAsync(progress: null));
        Assert.Equal([performer], await library.ImagePerformersAsync(image));
        Assert.Empty(await library.ImagePerformersAsync(failing));
    }

    [Fact]
    public async Task RepairAsync_RespectsAnEditMadeBeforeAFailedBatchIsRetried()
    {
        await using var library = new Library();
        var (image, face, _) = await library.AffectedImageAsync();
        // The first image also shows another performer, which its face link owns.
        var other = await library.PerformerAsync();
        var otherFace = await library.FaceAsync("face-other", other);
        await library.AppearAsync(otherFace, FaceAppearanceHostType.Image, image, "face-other");
        await library.UseAsync(async (db, _) =>
        {
            db.Add(new ImagePerformer { ImageId = image, PerformerId = other });
            db.Add(new ExtensionData { ExtensionId = OwnershipId, Key = $"performer-assignment:{otherFace}:{other}:image:{image}", Value = "{}" });
            await db.SaveChangesAsync();
        });
        var failing = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, failing, "face-merged");
        library.FailingHostId = failing;
        var edited = false;
        library.OnFailure = () =>
        {
            if (edited) return;
            edited = true;
            library.UseAsync(async (db, _) =>
            {
                db.Remove(await db.Set<ImagePerformer>().SingleAsync(row => row.ImageId == image && row.PerformerId == other));
                await db.SaveChangesAsync();
            }).GetAwaiter().GetResult();
        };

        Assert.Equal(new AiFaceMissingPerformerResult(2, 0, 1, 1, 0), await library.Service.RepairAsync(progress: null));

        Assert.True(edited);
        Assert.Empty(await library.ImagePerformersAsync(image));
    }

    [Fact]
    public async Task RepairAsync_FinishesTheSaveItIsCancelledIn()
    {
        await using var library = new Library();
        var (image, _, performer) = await library.AffectedImageAsync();
        using var cancellation = new CancellationTokenSource();
        // Cove saves the performer first and the performer's image count after it.
        library.OnSaved = cancellation.Cancel;

        try
        {
            await library.Service.RepairAsync(progress: null, cancellation.Token);
        }
        catch (OperationCanceledException)
        {
        }

        library.OnSaved = null;
        Assert.True(cancellation.IsCancellationRequested);
        Assert.Equal([performer], await library.ImagePerformersAsync(image));
        await library.UseAsync(async (db, _) => Assert.Equal(1, (await db.Set<Performer>().SingleAsync(row => row.Id == performer)).ImageCount));
    }

    [Fact]
    public async Task RepairAsync_KeepsFinishedBatchesWhenCancelledAndContinuesOnTheNextRun()
    {
        await using var library = new Library();
        var (_, face, _) = await library.AffectedImageAsync();
        for (var index = 1; index < AiFaceMissingPerformerRepairService.BatchSize + 5; index++)
            await library.AppearAsync(face, FaceAppearanceHostType.Image, await library.ImageAsync(), "face-merged");
        using var cancellation = new CancellationTokenSource();
        var progress = new RecordingProgress { OnReport = percent => { if (percent is > 0 and < 1) cancellation.Cancel(); } };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => library.Service.RepairAsync(progress, cancellation.Token));

        Assert.Equal(AiFaceMissingPerformerRepairService.BatchSize, (await library.OwnershipAsync()).Count);
        Assert.Equal(5, (await library.Service.RepairAsync(progress: null)).RepairedCount);
    }

    [Fact]
    public void Extension_ListsTheTaskOnTheExtensionTasksPage()
    {
        var job = Assert.Single(new AiFacesExtension().Jobs, job => job.Id == AiFacesExtension.RepairMissingPerformersJobId);

        Assert.True(job.ShowInTaskList);
        Assert.False(job.SupportsParameters);
    }

    [Fact]
    public async Task RepairAsync_RespectsEditsMadeWhileItRuns()
    {
        await using var library = new Library();
        var (_, face, performer) = await library.AffectedImageAsync();
        for (var index = 1; index < AiFaceMissingPerformerRepairService.BatchSize; index++)
            await library.AppearAsync(face, FaceAppearanceHostType.Image, await library.ImageAsync(), "face-merged");
        // Two images left for the second batch. The first also shows another performer, which its face link owns.
        var other = await library.PerformerAsync();
        var otherFace = await library.FaceAsync("face-other", other);
        var removedFrom = await library.ImageAsync(other);
        await library.AppearAsync(face, FaceAppearanceHostType.Image, removedFrom, "face-merged");
        await library.AppearAsync(otherFace, FaceAppearanceHostType.Image, removedFrom, "face-other");
        var addedTo = await library.ImageAsync();
        await library.AppearAsync(face, FaceAppearanceHostType.Image, addedTo, "face-merged");
        await library.UseAsync(async (db, _) =>
        {
            db.Add(new ExtensionData { ExtensionId = OwnershipId, Key = $"performer-assignment:{otherFace}:{other}:image:{removedFrom}", Value = "{}" });
            await db.SaveChangesAsync();
        });
        var edited = false;
        var progress = new RecordingProgress
        {
            OnReport = percent =>
            {
                if (edited || percent is <= 0 or >= 1) return;
                edited = true;
                library.UseAsync(async (db, _) =>
                {
                    db.Remove(await db.Set<ImagePerformer>().SingleAsync(row => row.ImageId == removedFrom && row.PerformerId == other));
                    db.Add(new ImagePerformer { ImageId = addedTo, PerformerId = performer });
                    await db.SaveChangesAsync();
                }).GetAwaiter().GetResult();
            },
        };

        var size = AiFaceMissingPerformerRepairService.BatchSize;
        Assert.Equal(new AiFaceMissingPerformerResult(size + 2, size, 0, 1, 0), await library.Service.RepairAsync(progress));

        Assert.True(edited);
        Assert.Empty(await library.ImagePerformersAsync(removedFrom));
        Assert.Equal([performer], await library.ImagePerformersAsync(addedTo));
        Assert.DoesNotContain(await library.OwnershipAsync(), key => key.EndsWith($":image:{addedTo}", StringComparison.Ordinal));
    }

    [Fact]
    public async Task RepairAsync_IgnoresFacesMergedIntoEachOther()
    {
        await using var library = new Library();
        var face = await library.FaceAsync("face-target", await library.PerformerAsync());
        var first = await library.FaceAsync("face-first");
        var second = await library.FaceAsync("face-second", mergedInto: first);
        await library.UseAsync(async (db, _) =>
        {
            (await db.Faces.SingleAsync(row => row.Id == first)).MergedIntoFaceId = second;
            await db.SaveChangesAsync();
        });
        await library.AppearAsync(face, FaceAppearanceHostType.Image, await library.ImageAsync(), "face-first");

        Assert.Equal(0, (await library.Service.RepairAsync(progress: null)).CheckedCount);
    }

    [Fact]
    public async Task Extension_TheTaskRepairs()
    {
        await using var library = new Library();
        var (image, _, performer) = await library.AffectedImageAsync();
        var extension = new AiFacesExtension();
        // InitializeAsync also starts unrelated background work; the tasks need only the services.
        typeof(AiFacesExtension).GetField("_services", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .SetValue(extension, library.Services);

        await extension.RunJobAsync(AiFacesExtension.RepairMissingPerformersJobId, null, new RecordingProgress(), CancellationToken.None);
        Assert.Equal([performer], await library.ImagePerformersAsync(image));
    }

    private sealed class Library : IAsyncDisposable
    {
        private readonly ServiceProvider _provider;
        private int _performers;

        public Library()
        {
            var services = new ServiceCollection();
            var databaseName = $"ai-face-missing-performers-{Guid.NewGuid():N}";
            var databaseRoot = new InMemoryDatabaseRoot();
            services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot)
                .AddInterceptors(new SavedInterceptor(() => OnSaved?.Invoke())));
            services.AddScoped<DbContext>(static sp => sp.GetRequiredService<CoveContext>());
            services.AddScoped<IFacePerformerPropagationService>(sp => new FailingPropagation(
                new FacePerformerPropagationService(sp.GetRequiredService<CoveContext>()), () => FailingHostId, () => OnFailure?.Invoke()));
            services.AddSingleton<AiFaceIdentityWorkGate>();
            services.AddSingleton<AiFaceMissingPerformerRepairService>();
            _provider = services.BuildServiceProvider();
        }

        public IServiceProvider Services => _provider;

        public int? FailingHostId { get; set; }

        public Action? OnFailure { get; set; }

        public Action? OnSaved { get; set; }

        public AiFaceMissingPerformerRepairService Service => _provider.GetRequiredService<AiFaceMissingPerformerRepairService>();

        public async Task UseAsync(Func<CoveContext, IServiceProvider, Task> work)
        {
            await using var scope = _provider.CreateAsyncScope();
            await work(scope.ServiceProvider.GetRequiredService<CoveContext>(), scope.ServiceProvider);
        }

        public async Task<(int Image, int Face, int Performer)> AffectedImageAsync()
        {
            var performer = await PerformerAsync();
            var face = await FaceAsync("face-target", performer);
            await FaceAsync("face-merged", mergedInto: face);
            var image = await ImageAsync();
            await AppearAsync(face, FaceAppearanceHostType.Image, image, "face-merged");
            return (image, face, performer);
        }

        public async Task<int> PerformerAsync()
        {
            var performer = new Performer { Name = $"Performer {++_performers}" };
            await AddAsync(performer);
            return performer.Id;
        }

        public async Task<int> FaceAsync(string key, int? performer = null, int? mergedInto = null, bool ignored = false)
        {
            var face = new Face { Label = key, PrimarySourceKey = key, PerformerId = performer, MergedIntoFaceId = mergedInto, Ignored = ignored };
            await AddAsync(face);
            return face.Id;
        }

        public async Task<int> ImageAsync(params int[] performers)
        {
            var image = new Image { Title = "Image" };
            await AddAsync(image);
            foreach (var performer in performers)
                await AddAsync(new ImagePerformer { ImageId = image.Id, PerformerId = performer });
            return image.Id;
        }

        public async Task<int> VideoAsync()
        {
            var video = new Video { Title = "Video" };
            await AddAsync(video);
            return video.Id;
        }

        public Task AppearAsync(int face, FaceAppearanceHostType hostType, int hostId, string? refKey, string sourceKey = SourceKey)
            => AddAsync(new FaceAppearance
            {
                FaceId = face,
                HostType = hostType,
                HostId = hostId,
                GroupKey = "track",
                SourceKey = sourceKey,
                Payload = refKey is null ? null : JsonSerializer.SerializeToDocument(new { refKind = "face", refKey }),
            });

        public async Task<List<int>> ImagePerformersAsync(int image)
        {
            List<int> performers = [];
            await UseAsync(async (db, _) => performers = await db.Set<ImagePerformer>().Where(row => row.ImageId == image)
                .Select(row => row.PerformerId).OrderBy(id => id).ToListAsync());
            return performers;
        }

        public async Task<List<int>> VideoPerformersAsync(int video)
        {
            List<int> performers = [];
            await UseAsync(async (db, _) => performers = await db.Set<VideoPerformer>().Where(row => row.VideoId == video)
                .Select(row => row.PerformerId).OrderBy(id => id).ToListAsync());
            return performers;
        }

        public async Task<List<string>> OwnershipAsync()
        {
            List<string> keys = [];
            await UseAsync(async (db, _) => keys = await db.ExtensionData.Where(row => row.ExtensionId == OwnershipId)
                .Select(row => row.Key).OrderBy(key => key).ToListAsync());
            return keys;
        }

        public ValueTask DisposeAsync() => _provider.DisposeAsync();

        private Task AddAsync(object entity) => UseAsync(async (db, _) =>
        {
            db.Add(entity);
            await db.SaveChangesAsync();
        });
    }

    private sealed class FailingPropagation(IFacePerformerPropagationService inner, Func<int?> failingHostId, Action onFailure) : IFacePerformerPropagationService
    {
        public Task ApplyLinkChangeAsync(int faceId, int? oldPerformerId, int? newPerformerId, CancellationToken cancellationToken = default)
            => inner.ApplyLinkChangeAsync(faceId, oldPerformerId, newPerformerId, cancellationToken);

        public Task ReconcileHostAsync(FaceAppearanceHostType hostType, int hostId, CancellationToken cancellationToken = default)
        {
            if (hostId != failingHostId())
                return inner.ReconcileHostAsync(hostType, hostId, cancellationToken);
            onFailure();
            throw new InvalidOperationException("This item cannot be saved.");
        }
    }

    private sealed class SavedInterceptor(Action onSaved) : SaveChangesInterceptor
    {
        public override ValueTask<int> SavedChangesAsync(SaveChangesCompletedEventData eventData, int result, CancellationToken cancellationToken = default)
        {
            onSaved();
            return ValueTask.FromResult(result);
        }
    }

    private sealed class RecordingProgress : Cove.Plugins.IJobProgress
    {
        public List<string> Messages { get; } = [];

        public Action<double>? OnReport { get; init; }

        public void Report(double percent, string? message = null)
        {
            Messages.Add(message ?? string.Empty);
            OnReport?.Invoke(percent);
        }
    }
}
