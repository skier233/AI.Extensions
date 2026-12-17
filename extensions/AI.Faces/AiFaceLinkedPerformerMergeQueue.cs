using System.Text.Json;
using IExtensionStore = Cove.Plugins.IExtensionStore;
using Cove.Core.Interfaces;
using Microsoft.Extensions.Logging;

namespace AI.Faces;

/// <summary>
/// Merges a performer's linked faces in the background after a user links faces to that performer, so a batch of
/// reviewed faces can be consolidated when the evidence supports it.
///
/// A performer is merged only once no face has been linked to it for <see cref="DefaultQuietPeriod"/>. A merge
/// cannot be taken back by unlinking: the merged face's appearances are then part of the performer's main face.
/// The wait leaves the user that long to unlink a face linked by mistake, with the same effect an unlink always
/// had, and lets a flow that links several faces and then combines them itself finish first. It also turns a burst
/// of links into one merge instead of one per link.
///
/// One job runs at a time and works through the performers that are due, one after another, so two merges of the
/// same performer never overlap. Pending checks survive restart and receive a fresh quiet period.
/// </summary>
internal sealed class AiFaceLinkedPerformerMergeQueue : IFaceConsolidationStatusProvider, IFaceConsolidationQueue
{
    public const string JobType = "ai-faces-merge-linked";

    public static readonly TimeSpan DefaultQuietPeriod = TimeSpan.FromSeconds(30);

    private readonly ILogger<AiFaceLinkedPerformerMergeQueue>? _logger;
    private readonly IJobService _jobService;
    private readonly AiFaceLinkedPerformerConsolidationService _consolidationService;
    private readonly TimeSpan _quietPeriod;
    private readonly Func<DateTimeOffset> _now;
    private readonly Func<TimeSpan, Task> _delay;

    private readonly Lock _lock = new();
    private readonly Dictionary<int, DateTimeOffset> _dueByPerformerId = [];
    private bool _pumping;
    private int? _running;
    private readonly Queue<(int PerformerId, DateTimeOffset At, FaceConsolidationStatus Status)> _recent = new();

    public FaceConsolidationStatus? GetStatus(int performerId)
    {
        lock (_lock)
        {
            // A new link during a check takes precedence over that check's eventual result.
            if (_dueByPerformerId.ContainsKey(performerId))
                return _pumping ? new("waiting", QuietSeconds: (int)_quietPeriod.TotalSeconds) : new("failed");
            if (_running == performerId)
                return new("running");

            var cutoff = _now() - TimeSpan.FromMinutes(5);
            return _recent.LastOrDefault(item => item.PerformerId == performerId && item.At > cutoff).Status;
        }
    }

    public AiFaceLinkedPerformerMergeQueue(IJobService jobService, AiFaceLinkedPerformerConsolidationService consolidationService,
        ILogger<AiFaceLinkedPerformerMergeQueue> logger)
        : this(jobService, consolidationService, DefaultQuietPeriod, static () => DateTimeOffset.UtcNow, static wait => Task.Delay(wait))
    {
        _logger = logger;
    }

    // For tests, which supply the clock.
    internal AiFaceLinkedPerformerMergeQueue(
        IJobService jobService,
        AiFaceLinkedPerformerConsolidationService consolidationService,
        TimeSpan quietPeriod,
        Func<DateTimeOffset> now,
        Func<TimeSpan, Task> delay)
    {
        _jobService = jobService;
        _consolidationService = consolidationService;
        _quietPeriod = quietPeriod;
        _now = now;
        _delay = delay;
    }

    /// <summary>The background loop that waits out quiet periods and starts jobs; completed when nothing is waiting.</summary>
    internal Task Pump { get; private set; } = Task.CompletedTask;

    // Only waiting performers survive restart. Start a fresh quiet period on activation
    // and reload the current links and exclusions when the check actually runs.
    private const string PendingKey = "pending-linked-performer-checks";
    private readonly SemaphoreSlim _changes = new(1, 1);
    private readonly CancellationTokenSource _stop = new();
    private IExtensionStore? _store;

    public async Task RestoreAsync(IExtensionStore store, CancellationToken ct = default)
    {
        await _changes.WaitAsync(ct);
        try
        {
            var json = await store.GetAsync(PendingKey, ct);
            var ids = json is null ? [] : JsonSerializer.Deserialize<int[]>(json) ?? [];
            if (_dueByPerformerId.Keys.Except(ids).Any())
                await store.SetAsync(PendingKey, JsonSerializer.Serialize(ids.Union(_dueByPerformerId.Keys)), ct);
            _store = store;
            lock (_lock)
            {
                foreach (var id in ids.Where(id => id > 0))
                    _dueByPerformerId[id] = _now() + _quietPeriod;
                StartPump();
            }
        }
        catch (JsonException ex)
        {
            _store = store;
            _logger?.LogWarning(ex, "Skipped unreadable pending face checks. Run the linked face merge task to check them again.");
        }
        finally
        {
            _changes.Release();
        }
    }

    public async Task StopAsync(CancellationToken ct = default)
    {
        await _changes.WaitAsync(ct);
        try
        {
            _stop.Cancel();
        }
        finally
        {
            _changes.Release();
        }
        await Pump.WaitAsync(ct);
    }

    public Task RequestAsync(int performerId) => EnsureQueuedAsync(performerId);

    public async Task<bool> EnsureQueuedAsync(int performerId)
    {
        if (performerId <= 0)
            return false;

        await _changes.WaitAsync();
        try
        {
            if (_stop.IsCancellationRequested)
                return false;

            // Repeated links only reset the clock. The stored set is unchanged.
            if (!_dueByPerformerId.ContainsKey(performerId) && _store != null)
                await _store.SetAsync(PendingKey, JsonSerializer.Serialize(_dueByPerformerId.Keys.Append(performerId)));

            lock (_lock)
            {
                _dueByPerformerId[performerId] = _now() + _quietPeriod;
                StartPump();
                return _store != null;
            }
        }
        finally
        {
            _changes.Release();
        }
    }

    private void StartPump()
    {
        if (_pumping || _dueByPerformerId.Count == 0)
            return;
        _pumping = true;
        // Never inherit a reviewer's media visibility or record the link request as the job retry.
        Pump = AiFacesTaskContext.RunWithoutCallerAsync(PumpAsync);
    }

    private async Task<int?> TakeDueAsync()
    {
        await _changes.WaitAsync();
        try
        {
            if (_stop.IsCancellationRequested)
                return null;
            var now = _now();
            var id = _dueByPerformerId.FirstOrDefault(entry => entry.Value <= now).Key;
            if (id == 0)
                return null;

            // Claim before starting. Never automatically replay a partially applied merge
            // or an explicitly cancelled check after a restart.
            if (_store != null)
            {
                if (_dueByPerformerId.Count == 1)
                    await _store.DeleteAsync(PendingKey);
                else
                    await _store.SetAsync(PendingKey, JsonSerializer.Serialize(_dueByPerformerId.Keys.Where(key => key != id)));
            }
            lock (_lock)
            {
                _dueByPerformerId.Remove(id);
                _running = id;
            }
            return id;
        }
        finally
        {
            _changes.Release();
        }
    }

    private async Task PumpAsync()
    {
        try
        {
            while (true)
            {
                TimeSpan wait;
                lock (_lock)
                {
                    if (_stop.IsCancellationRequested || _dueByPerformerId.Count == 0)
                    {
                        _pumping = false;
                        return;
                    }

                    wait = _dueByPerformerId.Values.Min() - _now();
                }

                if (wait > TimeSpan.Zero)
                {
                    await _delay(wait).WaitAsync(_stop.Token);
                    continue;
                }

                var finished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                _jobService.Enqueue(
                    JobType,
                    "AI Faces: Merge newly linked faces",
                    (progress, ct) => MergeDuePerformersAsync(progress, finished, ct),
                    exclusive: false);
                try
                {
                    await finished.Task.WaitAsync(_stop.Token);
                }
                catch (OperationCanceledException) when (_stop.IsCancellationRequested)
                {
                    // A queued job may never start during shutdown. Wait only for active work.
                    lock (_lock)
                        if (_running is null)
                            return;
                    await finished.Task;
                }
            }
        }
        catch
        {
            // Nobody awaits the loop. Whatever is still waiting is picked up when the next link restarts it.
            lock (_lock)
            {
                _pumping = false;
            }
        }
    }

    private async Task MergeDuePerformersAsync(IJobProgress progress, TaskCompletionSource finished, CancellationToken ct)
    {
        var performers = 0;
        var mergedFaces = 0;
        var leftOut = 0;
        try
        {
            while (true)
            {
                int performerId;
                try
                {
                    if (await TakeDueAsync() is not int due)
                        return;
                    performerId = due;
                }
                catch (Exception ex)
                {
                    // A failed store write leaves the check pending. Stop the pump instead of
                    // immediately enqueuing more jobs for the same overdue performer.
                    finished.TrySetException(ex);
                    throw;
                }

                AiFaceLinkedPerformerConsolidationResult result;
                var status = new FaceConsolidationStatus("failed");
                try
                {
                    result = await _consolidationService.ConsolidatePerformerAsync(performerId, ct);
                    status = new("completed", Merged: result.MergedPersistedFaceCount > 0,
                        KeptForReview: result.UnmergedForReviewFaceCount > 0);
                }
                finally
                {
                    lock (_lock)
                    {
                        _running = null;
                        _recent.Enqueue((performerId, _now(), status));
                        if (_recent.Count > 256)
                            _recent.Dequeue();
                    }
                }
                performers++;
                mergedFaces += result.MergedPersistedFaceCount;
                leftOut += result.UnmergedForReviewFaceCount;
                progress.Report(0.5, $"Merged {mergedFaces} newly linked face(s) across {performers} performer(s); "
                    + $"left out {leftOut} linked face(s) that mostly do not resemble their performer.");
            }
        }
        finally
        {
            // Also after a failure or a cancel: the performer being merged is dropped, and the loop starts another
            // job for the rest.
            finished.TrySetResult();
        }
    }
}
