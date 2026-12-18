using System.Globalization;
using Cove.Core.Interfaces;
using Cove.Plugins;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace AI.Faces;

/// <summary>
/// Cove stores each unlinked face's top suggestion with its confidence, and only recomputes it when told to. When
/// the meaning of a confidence changes, every stored one is on the old scale, so the faces list, its confidence
/// filter and the performer review would mix old and new numbers. This asks Cove once to recompute them all.
/// </summary>
internal static class AiFaceSuggestionScale
{
    /// <summary>1: confidence is calibrated against how often a match of that score was right.</summary>
    internal const int Current = 1;
    internal const string StoreKey = "suggestion-scale";

    private static readonly TimeSpan RetryDelay = TimeSpan.FromSeconds(30);
    private const int Attempts = 20;

    /// <summary>
    /// Recomputes every stored suggestion unless the store says they are already on <see cref="Current"/>. The
    /// scale is recorded only once Cove accepted the request, so a failure is retried, and at the next start.
    /// </summary>
    internal static async Task UpgradeAsync(IExtensionStore store, IServiceScopeFactory scopes, ILogger? logger, CancellationToken ct)
    {
        if (int.TryParse(await store.GetAsync(StoreKey, ct), NumberStyles.Integer, CultureInfo.InvariantCulture, out var stored)
            && stored >= Current)
            return;

        for (var attempt = 1; ; attempt++)
        {
            try
            {
                using var scope = scopes.CreateScope();
                var maintenance = scope.ServiceProvider.GetService<IFaceTopSuggestionMaintenance>()
                    ?? throw new InvalidOperationException("Cove offers no face suggestion maintenance service.");
                await maintenance.InvalidateAllUnlinkedAsync(ct);
                await store.SetAsync(StoreKey, Current.ToString(CultureInfo.InvariantCulture), ct);
                logger?.LogInformation(
                    "Face suggestion confidence changed meaning; Cove is recomputing every unlinked face's top suggestion in the background");
                return;
            }
            catch (Exception exception) when (exception is not OperationCanceledException && attempt < Attempts)
            {
                // Typically Cove's database is still starting. Stored suggestions keep their old numbers meanwhile.
                logger?.LogDebug(exception, "Could not yet ask Cove to recompute face suggestions (attempt {Attempt})", attempt);
                await Task.Delay(RetryDelay, ct);
            }
        }
    }
}
