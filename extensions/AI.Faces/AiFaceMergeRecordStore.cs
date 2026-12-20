using System.Globalization;
using System.Text.Json;

using Cove.Plugins;

namespace AI.Faces;

/// <summary>
/// What one merge of a persisted face moved to the face it was merged into, by row id, so the merge can
/// be undone later: only rows named here, and still on that face, are given back.
/// </summary>
internal sealed record AiFaceMergeRecord(
    int MergedFaceId,
    int TargetFaceId,
    string MergedFaceKey,
    string TargetFaceKey,
    int[] AppearanceIds,
    int[] DetectionIds,
    int[] SegmentIds,
    int[] EmbeddingIds,
    // Set when the target had no link and took over the merged face's.
    int? TargetGainedPerformerId,
    DateTime MergedAt,
    string Cause);

/// <summary>Keeps one <see cref="AiFaceMergeRecord"/> per merged face in the extension's own store.</summary>
internal sealed class AiFaceMergeRecordStore
{
    private const string KeyPrefix = "face-merge-record:";

    private IExtensionStore? _store;

    public void Attach(IExtensionStore store) => _store = store;

    public async Task<AiFaceMergeRecord?> LoadAsync(int mergedFaceId, CancellationToken ct = default)
    {
        if (_store is null || await _store.GetAsync(Key(mergedFaceId), ct) is not { Length: > 0 } json)
        {
            return null;
        }

        try
        {
            return JsonSerializer.Deserialize<AiFaceMergeRecord>(json);
        }
        catch (JsonException)
        {
            // An unreadable record is the same as none: the merge cannot be undone.
            return null;
        }
    }

    public Task SaveAsync(AiFaceMergeRecord record, CancellationToken ct = default)
        => _store is null
            ? Task.CompletedTask
            : _store.SetAsync(Key(record.MergedFaceId), JsonSerializer.Serialize(record), ct);

    public Task DeleteAsync(int mergedFaceId, CancellationToken ct = default)
        => _store is null ? Task.CompletedTask : _store.DeleteAsync(Key(mergedFaceId), ct);

    private static string Key(int mergedFaceId)
        => string.Create(CultureInfo.InvariantCulture, $"{KeyPrefix}{mergedFaceId}");
}
