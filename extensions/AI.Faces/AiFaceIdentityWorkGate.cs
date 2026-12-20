namespace AI.Faces;

/// <summary>
/// Keeps AI runs and merges of a performer's faces from changing faces at the same time.
///
/// Both decide under the identity store's own gate and then write Cove's face rows after releasing it. A run
/// that decided an appearance belongs to a face, and wrote it after a merge had folded that face away, would
/// attach the appearance to the hidden merged face. Any number of runs may work at once; a merge works alone,
/// and waits for the runs that are under way while new runs wait for it. Two runs can still meet the same
/// race between themselves when one of them merges identities; this gate does not change that.
/// </summary>
internal sealed class AiFaceIdentityWorkGate
{
    // Held by a waiting or working merge; a run only passes through it, so runs queue up behind a merge
    // instead of starving it.
    private readonly SemaphoreSlim _turnstile = new(1, 1);
    // Held while any run works, or by the working merge.
    private readonly SemaphoreSlim _room = new(1, 1);
    private readonly SemaphoreSlim _runCountGate = new(1, 1);
    private int _runs;

    /// <summary>Entered by an AI run for as long as it decides and writes.</summary>
    public async Task<IDisposable> EnterRunAsync(CancellationToken ct = default)
    {
        await _turnstile.WaitAsync(ct);
        _turnstile.Release();

        await _runCountGate.WaitAsync(ct);
        try
        {
            if (_runs == 0)
            {
                await _room.WaitAsync(ct);
            }

            _runs++;
        }
        finally
        {
            _runCountGate.Release();
        }

        return new Releaser(ExitRun);
    }

    /// <summary>Entered by a merge for as long as it decides and writes.</summary>
    public async Task<IDisposable> EnterMergeAsync(CancellationToken ct = default)
    {
        await _turnstile.WaitAsync(ct);
        try
        {
            await _room.WaitAsync(ct);
        }
        catch
        {
            _turnstile.Release();
            throw;
        }

        return new Releaser(() =>
        {
            _room.Release();
            _turnstile.Release();
        });
    }

    private void ExitRun()
    {
        _runCountGate.Wait();
        try
        {
            if (--_runs == 0)
            {
                _room.Release();
            }
        }
        finally
        {
            _runCountGate.Release();
        }
    }

    private sealed class Releaser(Action release) : IDisposable
    {
        private Action? _release = release;

        public void Dispose() => Interlocked.Exchange(ref _release, null)?.Invoke();
    }
}
