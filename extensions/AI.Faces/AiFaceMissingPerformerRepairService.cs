using System.Globalization;

using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

using PluginJobProgress = Cove.Plugins.IJobProgress;

namespace AI.Faces;

/// <param name="CheckedCount">Images and videos that lack the performer of a face merged into a linked one.</param>
/// <param name="RemovedLaterCount">Skipped because the performer was removed after a face link added it, by hand or by a metadata update.</param>
/// <param name="OtherChangesCount">Skipped because Cove would also add or remove a performer no merge explains.</param>
internal sealed record AiFaceMissingPerformerResult(
    int CheckedCount,
    int RepairedCount,
    int FailedCount,
    int RemovedLaterCount,
    int OtherChangesCount)
{
    public string RepairSummary
        => CheckedCount == 0
            ? "No image or video lacks a performer because of an older face merge."
            : $"Checked {CheckedCount} image(s) and video(s): repaired {RepairedCount}, failed {FailedCount}. {Skipped}";

    private string Skipped
        => $"Skipped: {RemovedLaterCount} whose performer was removed after a face link added it, {OtherChangesCount} where other performers would change too.";
}

/// <summary>
/// Adds the performers that AI Faces before 0.9.0 left off images and videos. When a run merged an unlinked face into
/// a linked one, the merged face's appearances moved, but only the item being processed got the performer.
/// <see cref="AiFacePersistedFaceMerger"/> now reconciles every item a merge moves; this repairs the older ones from
/// what is stored, without running AI.
///
/// Cove's propagation service does the repair, so the face link owns the performer and unlinking removes it. That
/// service brings all of an item's faces in line, so an item where it would do anything else than add the performers
/// a merge left off is skipped.
/// </summary>
internal sealed class AiFaceMissingPerformerRepairService(IServiceScopeFactory scopeFactory, AiFaceIdentityWorkGate workGate)
{
    internal const int BatchSize = 25;

    private const string FaceSourceKey = "ext:ai.faces";
    // Where Cove records that a face link put a performer on an item, as performer-assignment:face:performer:kind:item.
    // Removing the performer from the item, by hand or with a metadata update, leaves the record behind.
    private const string OwnershipExtensionId = "cove.face-performer-propagation";
    private const string OwnershipKeyPrefix = "performer-assignment:";

    public async Task<AiFaceMissingPerformerResult> RepairAsync(PluginJobProgress? progress, CancellationToken ct = default)
    {
        progress?.Report(0, "Finding images and videos without their face's performer...");
        var (hosts, result) = await ScanAsync(ct);
        var done = 0;
        foreach (var batch in hosts.Chunk(BatchSize))
        {
            ct.ThrowIfCancellationRequested();
            result = Add(result, await RepairBatchAsync(batch, ct));
            done += batch.Length;
            progress?.Report((double)done / hosts.Count, $"Adding missing performers: {done} of {hosts.Count}...");
        }

        progress?.Report(1, result.RepairSummary);
        return result;
    }

    private async Task<AiFaceMissingPerformerResult> RepairBatchAsync(Host[] planned, CancellationToken ct)
    {
        // An AI run reconciles the item it writes; both adding the same performer at once would fail one of them.
        using var work = await workGate.EnterMergeAsync(ct);
        return await RepairHostsAsync(planned, ct);
    }

    private async Task<AiFaceMissingPerformerResult> RepairHostsAsync(IReadOnlyCollection<Host> planned, CancellationToken ct)
    {
        // Someone may have edited these items since they were last looked at, so decide again before each attempt.
        var (current, result) = await ScanAsync(ct, planned);
        if (current.Count == 0)
        {
            return result;
        }

        try
        {
            await ReconcileAsync(current, ct);
            return result with { RepairedCount = current.Count };
        }
        catch (Exception exception) when (exception is not OperationCanceledException && current.Count == 1)
        {
            await LogAsync(exception, "AI.Faces could not add the missing performers to {HostType} {HostId}.", current[0].Type, current[0].Id);
            return result with { FailedCount = 1 };
        }
        catch (Exception exception) when (exception is not OperationCanceledException)
        {
            // One item can keep the whole batch from being saved. Repair them one by one, so only that one is left out.
            await LogAsync(exception, "AI.Faces could not add the missing performers to {Count} items at once and tries them one by one.", current.Count);
        }

        foreach (var host in current)
        {
            result = Add(result, await RepairHostsAsync([host], ct));
        }

        return result;
    }

    private static AiFaceMissingPerformerResult Add(AiFaceMissingPerformerResult result, AiFaceMissingPerformerResult outcome)
        => result with
        {
            RepairedCount = result.RepairedCount + outcome.RepairedCount,
            FailedCount = result.FailedCount + outcome.FailedCount,
            RemovedLaterCount = result.RemovedLaterCount + outcome.RemovedLaterCount,
            OtherChangesCount = result.OtherChangesCount + outcome.OtherChangesCount,
        };

    private async Task ReconcileAsync(IReadOnlyList<Host> hosts, CancellationToken ct)
    {
        await using var scope = scopeFactory.CreateAsyncScope();
        var propagation = scope.ServiceProvider.GetRequiredService<IFacePerformerPropagationService>();
        foreach (var host in hosts)
        {
            await propagation.ReconcileHostAsync(host.Type, host.Id, ct);
        }

        // Cove saves the performers' image and video counts after the performers, so cancelling in between would leave
        // the counts wrong. Finish the save; the task stops before the next batch.
        await scope.ServiceProvider.GetRequiredService<DbContext>().SaveChangesAsync(CancellationToken.None);
    }

    private async Task LogAsync(Exception exception, string message, params object[] values)
    {
        await using var scope = scopeFactory.CreateAsyncScope();
        scope.ServiceProvider.GetService<ILogger<AiFaceMissingPerformerRepairService>>()?.LogWarning(exception, message, values);
    }

    private async Task<(IReadOnlyList<Host> Repairable, AiFaceMissingPerformerResult Result)> ScanAsync(CancellationToken ct, IReadOnlyCollection<Host>? only = null)
    {
        await using var scope = scopeFactory.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var missing = await FindMissingAfterMergeAsync(db, only, ct);
        if (missing.Count == 0)
        {
            return ([], new AiFaceMissingPerformerResult(0, 0, 0, 0, 0));
        }

        var wanted = await LoadLinkedPerformersAsync(db, missing.Keys, ct);
        var present = await LoadPresentPerformersAsync(db, missing.Keys, ct);
        var owned = await LoadOwnedPerformersAsync(db, missing.Keys, ct);

        var repairable = new List<Host>();
        var removedLater = 0;
        var otherChanges = 0;
        foreach (var (host, performers) in missing)
        {
            var added = wanted[host].Except(present[host]).ToArray();
            if (added.Intersect(owned[host]).Any())
            {
                removedLater++;
            }
            else if (added.Except(performers).Any() || owned[host].Intersect(present[host]).Except(wanted[host]).Any())
            {
                otherChanges++;
            }
            else
            {
                repairable.Add(host);
            }
        }

        return (repairable, new AiFaceMissingPerformerResult(missing.Count, 0, 0, removedLater, otherChanges));
    }

    /// <summary>The performers missing from each existing item although a face merged into a linked one appears there.</summary>
    private static async Task<Dictionary<Host, HashSet<int>>> FindMissingAfterMergeAsync(DbContext db, IReadOnlyCollection<Host>? only, CancellationToken ct)
    {
        var appearances = db.Set<FaceAppearance>().AsNoTracking();
        if (only is not null)
        {
            var (images, videos) = Ids(only);
            appearances = appearances.Where(appearance => (appearance.HostType == FaceAppearanceHostType.Image && images.Contains(appearance.HostId))
                || (appearance.HostType == FaceAppearanceHostType.Video && videos.Contains(appearance.HostId)));
        }

        // Without the read filters, which make this scan of every appearance many times slower: the task has no caller.
        var rows = await (
            from appearance in appearances.IgnoreQueryFilters()
            join face in db.Set<Face>() on appearance.FaceId equals face.Id
            where appearance.SourceKey == FaceSourceKey && appearance.Payload != null
                && face.PerformerId != null && face.MergedIntoFaceId == null && !face.Ignored
                && ((appearance.HostType == FaceAppearanceHostType.Image
                        && db.Set<Image>().Any(image => image.Id == appearance.HostId)
                        && !db.Set<ImagePerformer>().Any(link => link.ImageId == appearance.HostId && link.PerformerId == face.PerformerId))
                    || (appearance.HostType == FaceAppearanceHostType.Video
                        && db.Set<Video>().Any(video => video.Id == appearance.HostId)
                        && !db.Set<VideoPerformer>().Any(link => link.VideoId == appearance.HostId && link.PerformerId == face.PerformerId)))
            orderby appearance.HostType, appearance.HostId
            select new { appearance.HostType, appearance.HostId, appearance.Payload, FaceId = face.Id, PerformerId = face.PerformerId!.Value })
            .ToListAsync(ct);
        var missing = new Dictionary<Host, HashSet<int>>();
        if (rows.Count == 0)
        {
            return missing;
        }

        // A merge keeps only its own step: a face merged into one that was merged later still names the middle face.
        var merged = await db.Set<Face>().AsNoTracking()
            .Where(static face => face.MergedIntoFaceId != null)
            .Select(static face => new { face.Id, face.PrimarySourceKey, TargetId = face.MergedIntoFaceId!.Value })
            .ToListAsync(ct);
        var targets = merged.ToDictionary(static face => face.Id, static face => face.TargetId);
        var mergedIds = merged.Where(static face => face.PrimarySourceKey != null)
            .ToLookup(static face => face.PrimarySourceKey!, static face => face.Id, StringComparer.OrdinalIgnoreCase);
        foreach (var row in rows)
        {
            if (AiFaceEvidenceMatcher.Text(row.Payload, "refKey") is not { } key
                || !mergedIds[key].Any(id => FinalTarget(id, targets) == row.FaceId))
            {
                continue;
            }

            var host = new Host(row.HostType, row.HostId);
            if (!missing.TryGetValue(host, out var performers))
            {
                missing[host] = performers = [];
            }

            performers.Add(row.PerformerId);
        }

        return missing;
    }

    private static int FinalTarget(int faceId, Dictionary<int, int> targets)
    {
        // Bounded, because faces merged into each other exist in real libraries.
        for (var step = 0; step < targets.Count && targets.TryGetValue(faceId, out var target); step++)
        {
            faceId = target;
        }

        return faceId;
    }

    /// <summary>The performers reconciling wants on each item: those of every linked face there, ignored ones included.</summary>
    private static async Task<ILookup<Host, int>> LoadLinkedPerformersAsync(DbContext db, IReadOnlyCollection<Host> hosts, CancellationToken ct)
    {
        var (images, videos) = Ids(hosts);
        var rows = await (
            from appearance in db.Set<FaceAppearance>().IgnoreQueryFilters().AsNoTracking()
            join face in db.Set<Face>() on appearance.FaceId equals face.Id
            where face.PerformerId != null && face.MergedIntoFaceId == null
                && ((appearance.HostType == FaceAppearanceHostType.Image && images.Contains(appearance.HostId))
                    || (appearance.HostType == FaceAppearanceHostType.Video && videos.Contains(appearance.HostId)))
            select new { appearance.HostType, appearance.HostId, PerformerId = face.PerformerId!.Value })
            .Distinct().ToListAsync(ct);
        return rows.ToLookup(static row => new Host(row.HostType, row.HostId), static row => row.PerformerId);
    }

    private static async Task<ILookup<Host, int>> LoadPresentPerformersAsync(DbContext db, IReadOnlyCollection<Host> hosts, CancellationToken ct)
    {
        var (images, videos) = Ids(hosts);
        var onImages = await db.Set<ImagePerformer>().AsNoTracking().Where(link => images.Contains(link.ImageId))
            .Select(static link => new { HostId = link.ImageId, link.PerformerId }).ToListAsync(ct);
        var onVideos = await db.Set<VideoPerformer>().AsNoTracking().Where(link => videos.Contains(link.VideoId))
            .Select(static link => new { HostId = link.VideoId, link.PerformerId }).ToListAsync(ct);
        return onImages.Select(static link => (Host: new Host(FaceAppearanceHostType.Image, link.HostId), link.PerformerId))
            .Concat(onVideos.Select(static link => (Host: new Host(FaceAppearanceHostType.Video, link.HostId), link.PerformerId)))
            .ToLookup(static link => link.Host, static link => link.PerformerId);
    }

    /// <summary>The performers Cove recorded as put on each item by a face link, whether or not they are still there.</summary>
    private static async Task<ILookup<Host, int>> LoadOwnedPerformersAsync(DbContext db, IReadOnlyCollection<Host> hosts, CancellationToken ct)
    {
        var keys = await db.Set<ExtensionData>().AsNoTracking()
            .Where(static row => row.ExtensionId == OwnershipExtensionId && row.Key.StartsWith(OwnershipKeyPrefix))
            .Select(static row => row.Key)
            .ToListAsync(ct);
        var wanted = hosts.ToHashSet();
        return keys.Select(ParseOwnership)
            .Where(owner => owner is { } parsed && wanted.Contains(parsed.Host))
            .ToLookup(static owner => owner!.Value.Host, static owner => owner!.Value.PerformerId);
    }

    private static (Host Host, int PerformerId)? ParseOwnership(string key)
    {
        var parts = key.Split(':');
        FaceAppearanceHostType? type = parts.Length != 5 ? null : parts[3] switch
        {
            "image" => FaceAppearanceHostType.Image,
            "video" => FaceAppearanceHostType.Video,
            _ => null,
        };
        return type is { } hostType
            && int.TryParse(parts[2], NumberStyles.None, CultureInfo.InvariantCulture, out var performerId)
            && int.TryParse(parts[4], NumberStyles.None, CultureInfo.InvariantCulture, out var hostId)
                ? (new Host(hostType, hostId), performerId)
                : null;
    }

    private static (int[] Images, int[] Videos) Ids(IReadOnlyCollection<Host> hosts)
        => ([.. hosts.Where(static host => host.Type == FaceAppearanceHostType.Image).Select(static host => host.Id)],
            [.. hosts.Where(static host => host.Type == FaceAppearanceHostType.Video).Select(static host => host.Id)]);

    private readonly record struct Host(FaceAppearanceHostType Type, int Id);
}
