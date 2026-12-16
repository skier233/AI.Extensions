using System.Text.Json;

using Cove.Plugins;

namespace AI.Faces;

/// <summary>
/// Remembers, per performer, the linked faces a merge left out because they mostly did not resemble the performer's
/// main face (see <see cref="AiFaceLinkedPerformerConsolidationService"/>).
///
/// The verdict has to outlive the pass that reached it. A merge adds the snapshots of the faces it folds in to the
/// main face, so a left-out face that resembles one of those would pass the same check on the next pass and be
/// merged after all: resembling another fragment would confirm the link through the back door. A remembered face
/// stays out until it is no longer linked to that performer; linking it again starts afresh.
/// </summary>
internal sealed class AiFaceDoubtfulLinkStore
{
    private const string StoreKey = "doubtful-performer-links";

    private static readonly JsonSerializerOptions SerializerOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = false,
    };

    private readonly SemaphoreSlim _gate = new(1, 1);
    private IExtensionStore? _store;

    public void Attach(IExtensionStore store) => _store = store;

    /// <summary>The face keys remembered as doubtful for the performer.</summary>
    public async Task<IReadOnlySet<string>> LoadAsync(int performerId, CancellationToken ct = default)
    {
        await _gate.WaitAsync(ct);
        try
        {
            var all = await LoadAllAsync(ct);
            return all.TryGetValue(performerId, out var faceKeys)
                ? faceKeys.ToHashSet(StringComparer.Ordinal)
                : new HashSet<string>(StringComparer.Ordinal);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>Replaces what is remembered for the performer; an empty set forgets the performer.</summary>
    public async Task SaveAsync(int performerId, IReadOnlyCollection<string> faceKeys, CancellationToken ct = default)
    {
        if (_store is null)
        {
            return;
        }

        await _gate.WaitAsync(ct);
        try
        {
            var all = await LoadAllAsync(ct);
            var next = faceKeys.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
            all.TryGetValue(performerId, out var current);
            if ((current ?? []).SequenceEqual(next, StringComparer.Ordinal))
            {
                return;
            }

            if (next.Length == 0)
            {
                all.Remove(performerId);
            }
            else
            {
                all[performerId] = next;
            }

            await _store.SetAsync(StoreKey, JsonSerializer.Serialize(all, SerializerOptions), ct);
        }
        finally
        {
            _gate.Release();
        }
    }

    private async Task<Dictionary<int, string[]>> LoadAllAsync(CancellationToken ct)
    {
        if (_store is null)
        {
            return [];
        }

        var payload = await _store.GetAsync(StoreKey, ct);
        return string.IsNullOrWhiteSpace(payload)
            ? []
            : JsonSerializer.Deserialize<Dictionary<int, string[]>>(payload, SerializerOptions) ?? [];
    }
}
