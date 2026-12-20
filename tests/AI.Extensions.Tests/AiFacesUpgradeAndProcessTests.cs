using AI.Faces;
using AI.Review;
using Cove.Core.Interfaces;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFacesUpgradeAndProcessTests
{
    [Fact]
    public async Task SuggestionScaleUpgrade_RecomputesStoredSuggestionsOnce()
    {
        var maintenance = new CountingMaintenance();
        var scopes = new ServiceCollection().AddSingleton<IFaceTopSuggestionMaintenance>(maintenance)
            .BuildServiceProvider().GetRequiredService<IServiceScopeFactory>();
        var store = new MemoryStore();
        var ct = CancellationToken.None;

        await AiFaceSuggestionScale.UpgradeAsync(store, scopes, null, ct);
        await AiFaceSuggestionScale.UpgradeAsync(store, scopes, null, ct);

        Assert.Equal(1, maintenance.AllUnlinked);
        Assert.Equal(AiFaceSuggestionScale.Current.ToString(), await store.GetAsync(AiFaceSuggestionScale.StoreKey, ct));
    }

    [Theory]
    [InlineData("/media/a \"quoted\" name.mp4")]
    [InlineData("/media/ends with backslash\\\" -y /tmp/x.jpg")]
    public void FrameArguments_KeepEachPathOneArgument(string videoPath)
    {
        var faces = AiFaceCoverGenerator.FrameExtractionArguments(videoPath, 12.5, downscale: true);
        Assert.Equal(videoPath, faces[faces.ToList().IndexOf("-i") + 1]);
        Assert.Equal("pipe:1", faces[^1]);
        Assert.Equal("12.5", faces[faces.ToList().IndexOf("-ss") + 1]);

        const string output = "/generated/frame \"1\".jpg";
        var review = AiReviewFrameService.FrameArguments(videoPath, 3, output, width: 640, quality: 4);
        Assert.Equal(videoPath, review[review.ToList().IndexOf("-i") + 1]);
        Assert.Equal(output, review[^1]);
        Assert.Contains("scale=640:-2", review);
    }

    private sealed class CountingMaintenance : IFaceTopSuggestionMaintenance
    {
        public int AllUnlinked { get; private set; }
        public Task InvalidateAsync(IReadOnlyCollection<int> faceIds, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task InvalidateAllUnlinkedAsync(CancellationToken cancellationToken = default)
        {
            AllUnlinked++;
            return Task.CompletedTask;
        }
        public Task InvalidateForLinkChangeAsync(int faceId, CancellationToken cancellationToken = default) => Task.CompletedTask;
    }

    private sealed class MemoryStore : Cove.Plugins.IExtensionStore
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
