using System.Text.Json;

using AI.Faces;

using Xunit;

namespace AI.Extensions.Tests;

public sealed class AiFacesSettingsTests
{
    [Theory]
    [InlineData(0.70, 0.60)]
    [InlineData(0.66, 0.66)]
    public async Task LoadAsync_MovesTheOldPromotedMergeDefaultButKeepsAChosenValue(double stored, double expected)
    {
        var extensionStore = new TestExtensionStore();
        await extensionStore.SetAsync("settings", $$"""{"consolidationPromotedSimilarityThreshold":{{stored.ToString(System.Globalization.CultureInfo.InvariantCulture)}}}""");
        var store = new StoreBackedAiFacesSettingsStore();
        store.Attach(extensionStore);

        var settings = await store.LoadAsync();

        Assert.Equal(expected, settings.ConsolidationPromotedSimilarityThreshold);
        Assert.Equal(AiFacesSettings.CurrentSettingsRevision, settings.SettingsRevision);
    }

    [Fact]
    public async Task LoadAsync_LeavesAnUpgradedChoiceOfTheOldDefaultAlone()
    {
        // Someone who sets 0.70 after the upgrade meant it.
        var extensionStore = new TestExtensionStore();
        var store = new StoreBackedAiFacesSettingsStore();
        store.Attach(extensionStore);
        await store.SaveAsync(new AiFacesSettings { ConsolidationPromotedSimilarityThreshold = 0.70 });

        Assert.Equal(0.70, (await store.LoadAsync()).ConsolidationPromotedSimilarityThreshold);
    }

    [Fact]
    public void WithChanges_KeepsEverySettingTheChangesDoNotName()
    {
        var stored = new AiFacesSettings
        {
            IdentityMatchThreshold = 0.47,
            LinkedPerformerConsolidationSimilarityThreshold = 0.35,
            LinkedPerformerResemblanceThreshold = 0.25,
            AnchorMinimumEmbeddingNorm = 14,
            ConsolidationPromotedSimilarityThreshold = 0.66,
            UpdateExistingPerformersFromMetadataServers = false,
        };

        // What the settings page sends: only the settings it shows, in camel case.
        using var changes = JsonDocument.Parse("""{"identityMatchThreshold":0.52,"linkedPerformerResemblanceThreshold":0.28,"notASetting":1,"anchorMinimumEmbeddingNorm":null}""");
        var saved = stored.WithChanges(changes.RootElement);

        Assert.Equal(0.52, saved.IdentityMatchThreshold);
        Assert.Equal(0.28, saved.LinkedPerformerResemblanceThreshold);
        Assert.Equal(0.35, saved.LinkedPerformerConsolidationSimilarityThreshold);
        Assert.Equal(14, saved.AnchorMinimumEmbeddingNorm);
        Assert.Equal(0.66, saved.ConsolidationPromotedSimilarityThreshold);
        Assert.False(saved.UpdateExistingPerformersFromMetadataServers);
        Assert.Equal(0.47, stored.IdentityMatchThreshold);
    }

    [Fact]
    public void WithChanges_ClampsValuesAndRefusesWhatIsNotAnObjectOfSettings()
    {
        using var outOfRange = JsonDocument.Parse("""{"LinkedPerformerResemblanceThreshold":7}""");
        Assert.Equal(1.0, new AiFacesSettings().WithChanges(outOfRange.RootElement).LinkedPerformerResemblanceThreshold);

        using var notAnObject = JsonDocument.Parse("[]");
        Assert.Throws<JsonException>(() => new AiFacesSettings().WithChanges(notAnObject.RootElement));
        using var wrongType = JsonDocument.Parse("""{"identityMatchThreshold":"high"}""");
        Assert.Throws<JsonException>(() => new AiFacesSettings().WithChanges(wrongType.RootElement));
    }

    private sealed class TestExtensionStore : Cove.Plugins.IExtensionStore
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

public sealed class AiFacesTaskContextTests
{
    private static readonly AsyncLocal<string?> Caller = new();

    [Fact]
    public async Task RunWithoutCallerAsync_DoesNotCarryTheStartersContextIntoTheWork()
    {
        Caller.Value = "the user who started the task";
        string? seenByWork = "unset";

        await AiFacesTaskContext.RunWithoutCallerAsync(() =>
        {
            seenByWork = Caller.Value;
            return Task.CompletedTask;
        });

        Assert.Null(seenByWork);
        Assert.Equal("the user who started the task", Caller.Value);
    }

}
