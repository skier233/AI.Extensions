using System.Globalization;
using System.Text.Json;

using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed record AiFaceAnchorRebuildResult(int FaceCount, int RebuiltFaceCount);

/// <summary>
/// Rebuilds every face's snapshots (anchors) from all of its stored track embeddings, keeping every look the
/// tracks show up to the selector's ceiling (<see cref="AiFaceAnchorSelector.SelectForIdentity(IReadOnlyList{StoredFaceAnchor}, IReadOnlyList{IReadOnlyList{float}})"/>).
/// Faces merged before that ceiling existed were cut to twelve snapshots; their tracks are still in Cove, so a
/// rebuild gives them back the looks the merge dropped.
///
/// An AI run only ever sees a face's current snapshots and the track in hand, so a face whose snapshots were
/// trimmed by quality for a long time cannot win back the looks it dropped. Cove keeps one embedding per
/// tracked appearance, merges included, so the face's whole history is there to choose from without any
/// re-scan. The current snapshots stay candidates; a stored embedding becomes one only when its ArcFace norm
/// reaches <see cref="AiFacesSettings.AnchorMinimumEmbeddingNorm"/>, so near-generic faces, which resemble
/// many people a little, are never kept to recognise others. Every stored embedding, weak ones included,
/// still counts as an appearance the snapshots should recognise.
/// </summary>
internal sealed class AiFaceAnchorRebuildService(IServiceScopeFactory scopeFactory)
{
    private const string FaceSourceKey = "ext:ai.faces";
    private const string NormMetadataKey = "norm";
    private const int FacesPerBatch = 200;

    private readonly IServiceScopeFactory _scopeFactory = scopeFactory;

    public async Task<AiFaceAnchorRebuildResult> RebuildAsync(Cove.Plugins.IJobProgress? progress, CancellationToken ct = default)
    {
        List<(int FaceId, string FaceKey)> faces;
        await using (var scope = _scopeFactory.CreateAsyncScope())
        {
            var faceRepo = scope.ServiceProvider.GetRequiredService<IFaceRepository>();
            faces = (await faceRepo.FindFacesAsync(new FaceFilter { IsMerged = false }, tracking: false, ct))
                .Where(static face => !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
                .Select(static face => (face.Id, face.PrimarySourceKey!))
                .ToList();
        }

        var rebuilt = 0;
        for (var start = 0; start < faces.Count; start += FacesPerBatch)
        {
            ct.ThrowIfCancellationRequested();
            rebuilt += await RebuildBatchAsync(faces.Skip(start).Take(FacesPerBatch).ToList(), ct);
            var done = Math.Min(start + FacesPerBatch, faces.Count);
            progress?.Report((double)done / Math.Max(1, faces.Count), $"Rebuilt the snapshots of {rebuilt} of {done} face(s) checked.");
        }

        return new AiFaceAnchorRebuildResult(faces.Count, rebuilt);
    }

    private async Task<int> RebuildBatchAsync(IReadOnlyList<(int FaceId, string FaceKey)> batch, CancellationToken ct)
    {
        await using var scope = _scopeFactory.CreateAsyncScope();
        var workGate = scope.ServiceProvider.GetService<AiFaceIdentityWorkGate>();
        using var work = workGate is null ? null : await workGate.EnterMergeAsync(ct);
        var settings = await scope.ServiceProvider.GetRequiredService<IAiFacesSettingsStore>().LoadAsync(ct);
        var embeddings = await scope.ServiceProvider.GetRequiredService<IEmbeddingRepository>().FindAsync(new EmbeddingFilter
        {
            HostType = EmbeddingHostType.Face,
            HostIds = batch.Select(static face => face.FaceId).ToArray(),
            SourceKey = FaceSourceKey,
            Modality = EmbeddingModality.Face,
        }, ct);
        var embeddingsByFaceKey = embeddings
            .GroupBy(static embedding => embedding.HostId)
            .Join(batch, static group => group.Key, static face => face.FaceId, static (group, face) => (face.FaceKey, Embeddings: group.ToList()))
            .GroupBy(static entry => entry.FaceKey, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.SelectMany(static entry => entry.Embeddings).ToList(), StringComparer.Ordinal);
        if (embeddingsByFaceKey.Count == 0)
        {
            return 0;
        }

        var store = scope.ServiceProvider.GetRequiredService<IFaceIdentityStore>();
        await using var transaction = await store.BeginForFaceKeysAsync(embeddingsByFaceKey.Keys.ToArray(), ct);
        var rebuilt = 0;
        foreach (var identity in transaction.Snapshot.Identities)
        {
            if (embeddingsByFaceKey.TryGetValue(identity.FaceKey, out var faceEmbeddings)
                && Rebuild(identity, faceEmbeddings, settings))
            {
                rebuilt++;
            }
        }

        if (rebuilt > 0)
        {
            await transaction.CommitAsync(ct);
        }

        return rebuilt;
    }

    internal static bool Rebuild(StoredFaceIdentity identity, IReadOnlyList<Embedding> embeddings, AiFacesSettings settings)
    {
        var dimension = identity.Anchors.FirstOrDefault()?.Vector.Count;
        var modelKey = identity.Anchors.FirstOrDefault()?.ModelKey ?? string.Empty;
        var tracks = embeddings
            .Select(static embedding => (Unit: embedding.Vector.ToArray(), Norm: ReadNorm(embedding.Meta), AssetId: ReadAssetId(embedding.Meta)))
            .Where(track => track.Unit.Length > 0 && (dimension is null || track.Unit.Length == dimension))
            .ToList();
        if (tracks.Count == 0)
        {
            return false;
        }

        // Stored snapshots carry the raw embedding, whose length is the ArcFace norm, while Cove keeps unit
        // vectors with the norm alongside; scale back so both kinds of snapshot look alike to every reader.
        var candidates = identity.Anchors
            .Concat(tracks
                .Where(track => track.Norm >= settings.AnchorMinimumEmbeddingNorm)
                .Select(track => new StoredFaceAnchor
                {
                    ModelKey = modelKey,
                    QualityScore = track.Norm,
                    Vector = track.Unit.Select(value => (float)(value * track.Norm)).ToList(),
                    AssetId = track.AssetId,
                }))
            .ToList();
        IReadOnlyList<IReadOnlyList<float>> targets = [.. identity.Anchors.Select(static anchor => anchor.Vector), .. tracks.Select(static track => track.Unit)];
        var selected = AiFaceAnchorSelector.SelectForIdentity(candidates, targets);
        if (selected.Count == identity.Anchors.Count && selected.All(identity.Anchors.Contains))
        {
            return false;
        }

        identity.Anchors = selected;
        return true;
    }

    internal static string? ReadAssetId(JsonDocument? meta)
        => meta is not null
           && meta.RootElement.ValueKind == JsonValueKind.Object
           && meta.RootElement.TryGetProperty("assetId", out var value)
           && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    // Cove stores the norm as a string in the embedding metadata; an embedding without one is never a candidate.
    internal static double ReadNorm(JsonDocument? meta)
    {
        if (meta is null
            || meta.RootElement.ValueKind != JsonValueKind.Object
            || !meta.RootElement.TryGetProperty(NormMetadataKey, out var value))
        {
            return 0.0;
        }

        if (value.ValueKind == JsonValueKind.Number)
        {
            return value.TryGetDouble(out var number) ? number : 0.0;
        }

        return value.ValueKind == JsonValueKind.String
               && double.TryParse(value.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed)
            ? parsed
            : 0.0;
    }
}
