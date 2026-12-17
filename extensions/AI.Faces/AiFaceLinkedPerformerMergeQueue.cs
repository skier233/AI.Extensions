using Cove.Core.Interfaces;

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
/// same performer never overlap. Performers still waiting when Cove stops are not merged; the next link to them,
/// or the merge task, picks them up.
/// </summary>
internal sealed class AiFaceLinkedPerformerMergeQueue : IFaceConsolidationStatusProvider
{
    public const string JobType = "ai-faces-merge-linked";

    public static readonly TimeSpan DefaultQuietPeriod = TimeSpan.FromSeconds(30);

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

    public AiFaceLinkedPerformerMergeQueue(IJobService jobService, AiFaceLinkedPerformerConsolidationService consolidationService)
        : this(jobService, consolidationService, DefaultQuietPeriod, static () => DateTimeOffset.UtcNow, static wait => Task.Delay(wait))
    {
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

    public void Request(int performerId)
    {
        if (performerId <= 0)
        {
            return;
        }

        lock (_lock)
        {
            // A further link to a waiting performer starts its quiet period again.
            _dueByPerformerId[performerId] = _now() + _quietPeriod;
            if (_pumping)
            {
                return;
            }

            _pumping = true;

            // The event arrives on the linking user's request. A job started there would run with that user's read
            // scopes, so a merge would leave behind the evidence on media the user cannot see, and the job would
            // record the link request as its own retry. Starting from a clean execution context avoids both: the
            // job runs with no principal and has no request to replay.
            Pump = AiFacesTaskContext.RunWithoutCallerAsync(PumpAsync);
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
                    if (_dueByPerformerId.Count == 0)
                    {
                        _pumping = false;
                        return;
                    }

                    wait = _dueByPerformerId.Values.Min() - _now();
                }

                if (wait > TimeSpan.Zero)
                {
                    await _delay(wait);
                    continue;
                }

                var finished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                _jobService.Enqueue(
                    JobType,
                    "AI Faces: Merge newly linked faces",
                    (progress, ct) => MergeDuePerformersAsync(progress, finished, ct),
                    exclusive: false);
                await finished.Task;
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
                lock (_lock)
                {
                    var now = _now();
                    var due = _dueByPerformerId.Where(entry => entry.Value <= now).Select(static entry => (int?)entry.Key).FirstOrDefault();
                    if (due is null)
                    {
                        return;
                    }

                    performerId = due.Value;
                    _dueByPerformerId.Remove(performerId);
                    _running = performerId;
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
