using System.Text.Json;

using AI.Faces;

using Cove.Core.Entities;
using Cove.Data;
using Cove.Plugins;

using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Storage;
using Microsoft.Extensions.DependencyInjection;

using Pgvector;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFaceAnchorRebuildServiceTests
{
    [Fact]
    public async Task RebuildAsync_AddsAStoredLookTheSnapshotsMissedAndSkipsWeakEmbeddings()
    {
        // The face's twelve snapshots are all close-ups of look A. Cove stored tracks of look A, of look B
        // (clear, norm 19) and of look C (blurred, norm 12, below the snapshot floor of 16).
        await using var provider = CreateProvider();
        var lookA = Enumerable.Range(0, 12)
            .Select(static index => new StoredFaceAnchor { ModelKey = "face_embeddings", QualityScore = 30 - index, Vector = Scale([1f, 0.01f * index, 0f, 0f], 22f) })
            .ToList();
        var untouched = new StoredFaceAnchor { ModelKey = "face_embeddings", QualityScore = 20, Vector = Scale([1f, 0f, 0f, 0f], 20f) };
        await SeedIdentitiesAsync(
            provider,
            new StoredFaceIdentity { FaceKey = "face-0001", LifecycleStatus = StoredFaceIdentityLifecycle.Promoted, Anchors = lookA },
            new StoredFaceIdentity { FaceKey = "face-0002", LifecycleStatus = StoredFaceIdentityLifecycle.Promoted, Anchors = [untouched] });

        await using (var scope = provider.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<CoveContext>();
            var face = new Face { Label = "face-0001", PrimarySourceKey = "face-0001" };
            var faceWithoutTracks = new Face { Label = "face-0002", PrimarySourceKey = "face-0002" };
            db.Faces.AddRange(face, faceWithoutTracks);
            await db.SaveChangesAsync();
            for (var index = 0; index < 5; index++)
            {
                db.Embeddings.Add(TrackEmbedding(face.Id, [1f, 0.02f * index, 0f, 0f], norm: 21));
            }

            for (var index = 0; index < 3; index++)
            {
                db.Embeddings.Add(TrackEmbedding(face.Id, [0.1f * index, 0f, 1f, 0f], norm: 19));
            }

            for (var index = 0; index < 2; index++)
            {
                db.Embeddings.Add(TrackEmbedding(face.Id, [0f, 0.1f * index, 0f, 1f], norm: 12));
            }

            await db.SaveChangesAsync();
        }

        var result = await provider.GetRequiredService<AiFaceAnchorRebuildService>().RebuildAsync(progress: null);

        Assert.Equal(2, result.FaceCount);
        Assert.Equal(1, result.RebuiltFaceCount);
        await using var transaction = await provider.GetRequiredService<IFaceIdentityStore>().BeginFullAsync();
        var snapshot = transaction.Snapshot;
        var rebuilt = snapshot.Identities.Single(identity => identity.FaceKey == "face-0001");
        Assert.Equal(12, rebuilt.Anchors.Count);
        var lookB = Assert.Single(rebuilt.Anchors, anchor => Unit(anchor.Vector)[2] > 0.9);
        Assert.Equal(19.0, Length(lookB.Vector), precision: 3);
        Assert.Equal("face_embeddings", lookB.ModelKey);
        Assert.DoesNotContain(rebuilt.Anchors, anchor => Unit(anchor.Vector)[3] > 0.5);
        Assert.Equal(Scale([1f, 0f, 0f, 0f], 20f), Assert.Single(snapshot.Identities.Single(identity => identity.FaceKey == "face-0002").Anchors).Vector);
    }

    private static Embedding TrackEmbedding(int faceId, float[] direction, double norm)
        => new()
        {
            HostType = EmbeddingHostType.Face,
            HostId = faceId,
            Kind = "face.embed.v1",
            KindFamily = "face.v1",
            Modality = EmbeddingModality.Face,
            Dim = direction.Length,
            Vector = new Vector(Unit(direction)),
            Meta = JsonDocument.Parse($$"""{"norm":"{{norm.ToString(System.Globalization.CultureInfo.InvariantCulture)}}"}"""),
            SourceKey = "ext:ai.faces",
            SourceRunId = "run-1",
        };

    private static float[] Unit(IReadOnlyList<float> vector)
    {
        var length = (float)Length(vector);
        return vector.Select(value => value / length).ToArray();
    }

    private static double Length(IReadOnlyList<float> vector) => Math.Sqrt(vector.Sum(static value => (double)value * value));

    private static List<float> Scale(float[] direction, float norm) => Unit(direction).Select(value => value * norm).ToList();

    private static async Task SeedIdentitiesAsync(ServiceProvider provider, params StoredFaceIdentity[] identities)
    {
        var extensionStore = new TestExtensionStore();
        provider.GetRequiredService<StoreBackedFaceIdentityStateStore>().Attach(extensionStore);
        provider.GetRequiredService<StoreBackedAiFacesSettingsStore>().Attach(extensionStore);
        await provider.GetRequiredService<IFaceIdentityStateStore>().SaveAsync(new FaceIdentitySnapshot
        {
            NextIdentityOrdinal = identities.Length + 1,
            Identities = identities.ToList(),
        });
    }

    private static ServiceProvider CreateProvider()
    {
        var services = new ServiceCollection();
        var databaseName = $"ai-face-anchor-rebuild-{Guid.NewGuid():N}";
        var databaseRoot = new InMemoryDatabaseRoot();
        services.AddDbContext<CoveContext>(options => options.UseInMemoryDatabase(databaseName, databaseRoot));
        services.AddScoped<DbContext>(static sp => sp.GetRequiredService<CoveContext>());
        services.AddSingleton<StoreBackedFaceIdentityStateStore>();
        services.AddSingleton<IFaceIdentityStateStore>(static services => services.GetRequiredService<StoreBackedFaceIdentityStateStore>());
        services.AddSingleton<IFaceIdentityStore, DbFaceIdentityStore>();
        services.AddSingleton<StoreBackedAiFacesSettingsStore>();
        services.AddSingleton<IAiFacesSettingsStore>(static services => services.GetRequiredService<StoreBackedAiFacesSettingsStore>());
        services.AddSingleton<AiFaceAnchorRebuildService>();
        services.AddScoped<Cove.Core.Interfaces.IFaceRepository, Cove.Data.Repositories.FaceRepository>();
        services.AddScoped<Cove.Core.Interfaces.IEmbeddingRepository, Cove.Data.Repositories.EmbeddingRepository>();
        return services.BuildServiceProvider();
    }

    private sealed class TestExtensionStore : IExtensionStore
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
