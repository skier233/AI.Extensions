namespace AI.Faces;

internal static class AiFacesTaskContext
{
    /// <summary>
    /// Runs library-wide work without the execution context of whoever started it. Cove hides rows on media
    /// the current user may not read, and a task started from the task list would otherwise inherit that user:
    /// a merge would then move only the appearances that user can see and leave the rest on the merged-away
    /// face. Work that rewrites whole faces has to see all of each face, as an AI run does.
    /// </summary>
    public static Task RunWithoutCallerAsync(Func<Task> work)
    {
        using (ExecutionContext.SuppressFlow())
        {
            return Task.Run(work);
        }
    }
}
