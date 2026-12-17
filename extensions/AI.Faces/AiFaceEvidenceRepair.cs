using System.Text.Json;

using AI.Core;
using AI.Extensions.Abstractions;

using Cove.Core.Entities;
using Cove.Core.Interfaces;
using IExtensionStoreFactory = Cove.Plugins.IExtensionStoreFactory;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;

namespace AI.Faces;

internal sealed class AiFaceEvidenceRepair(IServiceScopeFactory scopes, AiFaceIdentityWorkGate gate)
{
    internal const string JobType = "ai-faces-repair-evidence";
    private readonly object _queueLock = new();

    internal record Gap(int Id, int FaceId, FaceAppearanceHostType HostType, int HostId, string Run);
    internal record FileKey(FaceAppearanceHostType Type, int Id, string Run);

    // Keep path, biometric data and identity details out of both the preview and job history.
    internal async Task<List<Gap>> ScanAsync(CancellationToken ct)
    {
        using var scope = scopes.CreateScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        return await Missing(db).ToListAsync(ct);
    }

    private static IQueryable<Gap> Missing(DbContext db)
        => db.Database.SqlQuery<Gap>($"""
            SELECT a."Id", a."FaceId", a."HostType", a."HostId", a."SourceRunId" AS "Run"
            FROM face_appearances a
            JOIN faces f ON f."Id" = a."FaceId"
            JOIN ai_runs r ON r."RunKey" = a."SourceRunId" AND r."TargetId" = a."HostId"
              AND r."TargetType" = a."HostType" AND r."Status" = {(int)AiRunStatus.Completed}
            WHERE a."SourceKey" = 'ext:ai.faces' AND NOT f."Ignored" AND f."MergedIntoFaceId" IS NULL
              AND a."Payload"->>'refKey' = f."PrimarySourceKey" AND r."Models" IS NOT NULL
              AND a."Payload"->>'trackKey' = a."GroupKey" AND a."Payload"->>'runId' = a."SourceRunId"
              AND a."Payload"->>'assetId' IS NOT NULL AND a."Payload"->>'bestBbox' IS NOT NULL
              AND NOT EXISTS (
                SELECT 1 FROM embeddings e WHERE e."HostType" = {(int)EmbeddingHostType.Face}
                  AND e."HostId" = a."FaceId" AND e."SourceRunId" = a."SourceRunId"
                  AND e."SourceKey" = 'ext:ai.faces' AND e."Kind" = 'face.embed.v1'
                  AND e."Meta"->>'assetId' = a."Payload"->>'assetId'
                  AND e."Meta"->>'trackKey' = a."GroupKey")
            ORDER BY a."Id"
            """);

    internal static JobInfo? Active(IJobService jobs)
        => jobs.GetAllJobs().FirstOrDefault(j => j.Type == JobType && j.Status is JobStatus.Pending or JobStatus.Running);

    internal string Start(IJobService jobs, List<Gap> gaps, bool trial)
    {
        lock (_queueLock)
        {
            if (Active(jobs) is { } active) return active.Id;
            var files = gaps.GroupBy(g => new FileKey(g.HostType, g.HostId, g.Run));
            var selected = (trial ? files.Shuffle().Take(1) : files).ToArray();
            return jobs.Enqueue(JobType, "Repair missing face evidence",
                (progress, ct) => RunAsync(selected, progress, ct), exclusive: false);
        }
    }

    private async Task RunAsync(IGrouping<FileKey, Gap>[] files, IJobProgress progress, CancellationToken ct)
    {
        using var scope = scopes.CreateScope();
        var services = scope.ServiceProvider;
        var store = services.GetRequiredService<IExtensionStoreFactory>().CreateStore("cove.community.ai.core");
        var json = await store.GetAsync("settings", ct);
        if (string.IsNullOrWhiteSpace(json))
            throw new InvalidOperationException("Configure the AI Core connection before repairing face evidence.");
        var settings = JsonSerializer.Deserialize<AiCoreConnectionSettings>(json, JsonSerializerOptions.Web)!.Normalize();
        using var http = services.GetRequiredService<IHttpClientFactory>().CreateClient();
        http.Timeout = Timeout.InfiniteTimeSpan;
        var client = new NsfwAiServerClient(http, new AiModelCatalogCache(TimeProvider.System));
        int added = 0, skipped = 0, failed = 0, consecutiveErrors = 0;
        string Summary() => $"Restored {added} {(added == 1 ? "track" : "tracks")}. " +
            $"Skipped {skipped} uncertain or changed {(skipped == 1 ? "track" : "tracks")}. " +
            $"{failed} {(failed == 1 ? "file" : "files")} failed.";
        for (var i = 0; i < files.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            progress.Report((double)i / files.Length, $"Checking file {i + 1} of {files.Length}. {Summary()}");
            try
            {
                var count = await ProcessAsync(files[i], client, settings, ct);
                added += count;
                skipped += files[i].Count() - count;
                consecutiveErrors = 0;
            }
            catch (Exception ex) when (!ct.IsCancellationRequested &&
                ex is HttpRequestException or TaskCanceledException or JsonException)
            {
                failed++;
                if (++consecutiveErrors >= 3 || files.Length == 1)
                    throw new InvalidOperationException($"Check AI Core connectivity and loaded face models. {Summary()}");
            }
        }
        progress.SetSummary(Summary());
    }

    private async Task<int> ProcessAsync(IGrouping<FileKey, Gap> gaps, INsfwAiServerClient client,
        AiCoreConnectionSettings settings, CancellationToken ct)
    {
        var file = gaps.Key;
        using var scope = scopes.CreateScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var run = await db.Set<AiRun>().AsNoTracking().SingleOrDefaultAsync(r => r.RunKey == file.Run, ct);
        if (run?.Request == null || run.Models == null || run.TargetId != file.Id ||
            (int)run.TargetType != (int)file.Type || run.Status != AiRunStatus.Completed) return 0;
        var image = file.Type == FaceAppearanceHostType.Image;
        var request = run.Request.RootElement;
        var path = image
            ? request.TryGetProperty("Paths", out var paths) && paths.ValueKind == JsonValueKind.Array && paths.GetArrayLength() == 1
                ? paths[0].GetString() : null
            : AiFaceEvidenceMatcher.Text(run.Request, "Path");
        if (string.IsNullOrWhiteSpace(path)) return 0;
        Task<bool> IsCurrentFile() => image
            ? db.Set<ImageFile>().AnyAsync(f => f.ImageId == file.Id && f.Path == path && f.ModTime <= run.StartedAt, ct)
            : db.Set<VideoFile>().AnyAsync(f => f.VideoId == file.Id && f.Path == path && f.ModTime <= run.StartedAt, ct);
        if (!await IsCurrentFile()) return 0;
        var selectedIds = gaps.Select(g => g.Id).ToArray();
        var outstanding = await Missing(db).Where(g => selectedIds.Contains(g.Id)).ToListAsync(ct);
        if (!outstanding.Any(gaps.Contains)) return 0;
        var mapped = AiPathMapper.MapPath(settings.PathMappings, path);
        var response = await AnalyzeAsync(client, settings, run, mapped, image, ct);
        if (response is null) return 0;
        var result = AiAnalyzeResultParser.Parse(image ? AiMediaKinds.Image : AiMediaKinds.Video, response.Value);
        if (result.AssetId != mapped && result.AssetId != path) return 0;
        var detector = Model(run.Models.RootElement, "FaceDetection")!;
        var embedder = Model(run.Models.RootElement, "FaceEmbedding")!;
        var samples = AiFaceEvidenceMatcher.Samples(result).Select(s =>
            s.Detection.Metadata?.GetValueOrDefault("detector") == detector.Name &&
            s.Embedding?.Metadata?.GetValueOrDefault("embedder") == embedder.Name &&
            s.Embedding.SourceBranchKey == "regions__" + detector.Config ? s : s with { Embedding = null }).ToArray();

        // No network access while holding the writer gate. Lock and re-read the source rows so
        // removal, re-analysis, merges and a second repair cannot leave stale or duplicate evidence.
        using var work = await gate.EnterMergeAsync(ct);
        var repaired = await db.Database.CreateExecutionStrategy().ExecuteAsync(async () =>
        {
            db.ChangeTracker.Clear();
            await using var tx = await db.Database.BeginTransactionAsync(ct);
            var originals = await db.Set<FaceAppearance>().FromSqlInterpolated($"""
                SELECT a.* FROM face_appearances a JOIN faces f ON f."Id" = a."FaceId"
                WHERE a."HostType" = {(int)file.Type} AND a."HostId" = {file.Id}
                  AND a."SourceRunId" = {file.Run} AND a."SourceKey" = 'ext:ai.faces'
                ORDER BY a."Id" FOR UPDATE OF a, f
                """).AsNoTracking().ToListAsync(ct);
            if (!await IsCurrentFile()) return new List<int>();
            var ids = originals.Select(a => a.FaceId).ToArray();
            var active = await db.Set<Face>().Where(f => ids.Contains(f.Id) && !f.Ignored && f.MergedIntoFaceId == null)
                .ToDictionaryAsync(f => f.Id, f => f.PrimarySourceKey, ct);
            var existing = await db.Set<Embedding>().Where(e => e.HostType == EmbeddingHostType.Face &&
                ids.Contains(e.HostId) && e.SourceRunId == file.Run && e.SourceKey == "ext:ai.faces" && e.Kind == "face.embed.v1")
                .Select(e => new { e.HostId, e.Meta }).ToListAsync(ct);
            var changed = new List<int>();
            foreach (var (a, evidence) in AiFaceEvidenceMatcher.Match(originals, samples))
            {
                if ((evidence.AssetId != path && evidence.AssetId != mapped) ||
                    !active.TryGetValue(a.FaceId, out var origin) || origin != evidence.HostRefKey ||
                    !gaps.Any(g => g.Id == a.Id && g.FaceId == a.FaceId) ||
                    existing.Any(e => e.HostId == a.FaceId && AiFaceEvidenceMatcher.Text(e.Meta, "assetId") == evidence.AssetId &&
                        AiFaceEvidenceMatcher.Text(e.Meta, "trackKey") == a.GroupKey)) continue;
                db.Add(AiFacesPersistenceService.CreateEmbedding(a.FaceId, evidence, file.Run));
                changed.Add(a.FaceId);
            }
            await db.SaveChangesAsync(ct);
            await tx.CommitAsync(ct);
            return changed;
        });
        if (repaired.Count > 0)
            await scope.ServiceProvider.GetRequiredService<IFaceTopSuggestionMaintenance>()
                .InvalidateAsync(repaired.Distinct().ToArray(), CancellationToken.None);
        return repaired.Count;
    }

    internal static async Task<JsonElement?> AnalyzeAsync(INsfwAiServerClient client, AiCoreConnectionSettings settings,
        AiRun run, string mapped, bool image, CancellationToken ct)
    {
        if (run.Models?.RootElement is not { ValueKind: JsonValueKind.Array } models) return null;
        var detector = Model(models, "FaceDetection");
        var embedder = Model(models, "FaceEmbedding");
        if (detector == null || embedder == null) return null;
        List<AnalyzeWantRequest> want =
        [
            new() { Capability = "detection", Scope = image ? "asset" : "frame", Models = [detector.Config] },
            new() { Capability = "embedding", Scope = "region", Models = [embedder.Config], FromDetection = detector.Config }
        ];
        var response = image
            ? await client.AnalyzeImagesAsync(settings, new() { Paths = [mapped], Want = want, LoadPolicy = settings.DefaultLoadPolicy }, ct)
            : await client.AnalyzeVideoAsync(settings, new() { Path = mapped, Want = want, LoadPolicy = settings.DefaultLoadPolicy,
                FrameInterval = run.FrameIntervalSec, VrVideo = run.Vr ?? false }, ct);
        return Compatible(response, detector, embedder) ? response : null;
    }

    internal record ModelIdentity(string Config, string Name, int Id, string Version);

    internal static bool Compatible(JsonElement response, ModelIdentity detector, ModelIdentity embedder)
    {
        bool Same(JsonElement models) => Model(models, "FaceDetection") == detector && Model(models, "FaceEmbedding") == embedder;
        if (response.ValueKind != JsonValueKind.Object) return false;
        var hasOuter = response.TryGetProperty("models", out var outer);
        if (hasOuter && !Same(outer)) return false;
        if (!response.TryGetProperty("result", out var result)) return hasOuter;
        if (result.ValueKind == JsonValueKind.Array)
        {
            if (result.GetArrayLength() != 1) return false;
            result = result[0];
        }
        if (result.ValueKind != JsonValueKind.Object) return false;
        return result.TryGetProperty("models", out var inner) ? Same(inner) : hasOuter;
    }

    internal static ModelIdentity? Model(JsonElement models, string type)
    {
        if (models.ValueKind != JsonValueKind.Array) return null;
        var matches = models.EnumerateArray().Where(m => m.ValueKind == JsonValueKind.Object &&
            m.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String && t.GetString() == type).ToArray();
        if (matches.Length != 1) return null;
        var model = matches[0];
        static string? Field(JsonElement model, string key) =>
            model.TryGetProperty(key, out var field) && field.ValueKind is JsonValueKind.String or JsonValueKind.Number
                ? field.ToString() : null;
        return Field(model, "config_name") is { Length: > 0 } config && Field(model, "name") is { Length: > 0 } name &&
               int.TryParse(Field(model, "identifier"), out var id) && Field(model, "version") is { Length: > 0 } version
            ? new(config, name, id, version) : null;
    }
}
