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
            var selected = files.ToArray();
            return jobs.Enqueue(JobType, "Repair missing face evidence",
                (progress, ct) => RunAsync(selected, trial, progress, ct), exclusive: false);
        }
    }

    private async Task RunAsync(IGrouping<FileKey, Gap>[] files, bool trial, IJobProgress progress, CancellationToken ct)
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
        var image = files[0].Key.Type == FaceAppearanceHostType.Image;
        var batchSize = image ? settings.ImageBatchSize : 1;
        var parallel = new ParallelOptions
        {
            CancellationToken = ct,
            MaxDegreeOfParallelism = image ? settings.MaxInFlight : 1
        };
        var sync = new object();
        int completed = 0, attempted = 0, added = 0, skipped = 0, failed = 0, consecutiveErrors = 0;
        string Summary() => $"Restored {added} {(added == 1 ? "track" : "tracks")}. " +
            $"Skipped {skipped} uncertain or changed {(skipped == 1 ? "track" : "tracks")}. " +
            $"{failed} {(failed == 1 ? "file" : "files")} failed.";

        void Record(int count, int restored, int uncertain, int errors, bool sent = true)
        {
            lock (sync)
            {
                completed += count;
                added += restored;
                skipped += uncertain;
                failed += errors;
                progress.Report((double)completed / files.Length, $"Checked {completed} of {files.Length} files. {Summary()}");
                if (!sent) return;
                attempted += count;
                consecutiveErrors = errors > 0 ? consecutiveErrors + 1 : 0;
                if (consecutiveErrors >= 3 || failed == files.Length)
                    throw new InvalidOperationException($"Check AI Core connectivity and loaded face models. {Summary()}");
            }
        }

        // A mapping can collapse different local paths onto one server asset. Check across
        // the whole selection before partitioning, including when batches contain one image.
        var ambiguous = new HashSet<string>(StringComparer.Ordinal);
        if (image)
        {
            var ids = files.Select(g => g.Key.Id).Distinct().ToArray();
            var db = services.GetRequiredService<DbContext>();
            var images = db.Set<ImageFile>().Where(f => f.ImageId.HasValue);
            // A mapped path may also collide with an image that already has complete evidence.
            if (settings.PathMappings.Count == 0) images = images.Where(f => ids.Contains(f.ImageId!.Value));
            var paths = await images
                .Select(f => f.Path).ToListAsync(ct);
            ambiguous = AmbiguousPaths(paths, settings);
        }
        if (trial) files = [files[Random.Shared.Next(files.Length)]];
        progress.Report(0, $"Checking {files.Length} files in batches of up to {Math.Min(batchSize, files.Length)}.");
        await Parallel.ForEachAsync(files.Chunk(batchSize), parallel, async (chunk, token) =>
        {
            var pending = await PrepareAsync(chunk, settings, ambiguous, token);
            var excluded = chunk.Length - pending.Count;
            if (excluded > 0)
                Record(excluded, 0, chunk.Sum(g => g.Count()) - pending.Sum(p => p.Gaps.Count()), 0, sent: false);

            // Never combine different model versions. Paths identify images even when the server
            // returns partial or reordered results. A colliding mapping has no unique owner.
            foreach (var group in pending.GroupBy(p => p.Models))
            {
                var targets = group.ToArray();
                var paths = targets.Select(p => p.Mapped).ToArray();
                IReadOnlyDictionary<string, JsonElement> results;
                try
                {
                    results = await AnalyzeAsync(client, settings, group.Key, paths, image ? null : targets.Single().Run, token);
                }
                catch (Exception ex) when (!token.IsCancellationRequested &&
                    ex is HttpRequestException or TaskCanceledException or JsonException)
                {
                    Record(targets.Length, 0, 0, targets.Length);
                    continue;
                }

                foreach (var target in targets)
                {
                    token.ThrowIfCancellationRequested();
                    if (!results.TryGetValue(target.Mapped, out var response))
                    {
                        Record(1, 0, target.Gaps.Count(), 0);
                        continue;
                    }
                    if (response.TryGetProperty("error", out var error) && error.ValueKind != JsonValueKind.Null)
                    {
                        Record(1, 0, 0, 1);
                        continue;
                    }
                    try
                    {
                        var count = await StoreAsync(target, response, token);
                        Record(1, count, target.Gaps.Count() - count, 0);
                    }
                    catch (JsonException)
                    {
                        Record(1, 0, 0, 1);
                    }
                }
            }
        });
        if (attempted > 0 && attempted == failed)
            throw new InvalidOperationException($"Check AI Core connectivity and loaded face models. {Summary()}");
        progress.SetSummary(Summary());
    }

    internal record ModelPair(ModelIdentity Detector, ModelIdentity Embedder);
    private record Target(IGrouping<FileKey, Gap> Gaps, AiRun Run, string Path, string Mapped, ModelPair Models);

    internal static HashSet<string> AmbiguousPaths(IEnumerable<string> paths, AiCoreConnectionSettings settings)
        => paths.Select(path => AiPathMapper.MapPath(settings.PathMappings, path))
            .CountBy(mapped => mapped, StringComparer.Ordinal).Where(pair => pair.Value > 1)
            .Select(pair => pair.Key).ToHashSet(StringComparer.Ordinal);

    private async Task<List<Target>> PrepareAsync(IGrouping<FileKey, Gap>[] chunk,
        AiCoreConnectionSettings settings, IReadOnlySet<string> ambiguous, CancellationToken ct)
    {
        using var scope = scopes.CreateScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var keys = chunk.Select(g => g.Key.Run).ToArray();
        var runs = await db.Set<AiRun>().AsNoTracking().Where(r => keys.Contains(r.RunKey) && r.Status == AiRunStatus.Completed)
            .ToDictionaryAsync(r => r.RunKey, ct);
        var selectedIds = chunk.SelectMany(g => g).Select(g => g.Id).ToArray();
        var outstanding = (await Missing(db).Where(g => selectedIds.Contains(g.Id)).ToListAsync(ct)).ToHashSet();
        var pending = new List<Target>();
        foreach (var gaps in chunk)
        {
            var file = gaps.Key;
            if (!gaps.Any(outstanding.Contains) || !runs.TryGetValue(file.Run, out var run) ||
                run.Request?.RootElement is not { ValueKind: JsonValueKind.Object } request ||
                run.Models == null || run.TargetId != file.Id || (int)run.TargetType != (int)file.Type ||
                Model(run.Models.RootElement, "FaceDetection") is not { } detector ||
                Model(run.Models.RootElement, "FaceEmbedding") is not { } embedder) continue;
            var path = file.Type == FaceAppearanceHostType.Image
                ? request.TryGetProperty("Paths", out var paths) && paths.ValueKind == JsonValueKind.Array &&
                    paths.GetArrayLength() == 1 && paths[0].ValueKind == JsonValueKind.String ? paths[0].GetString() : null
                : AiFaceEvidenceMatcher.Text(run.Request, "Path");
            if (string.IsNullOrWhiteSpace(path)) continue;
            var target = new Target(gaps, run, path, AiPathMapper.MapPath(settings.PathMappings, path), new(detector, embedder));
            if (!ambiguous.Contains(target.Mapped) && await IsCurrentFile(db, target, ct)) pending.Add(target);
        }
        return pending.GroupBy(p => p.Mapped, StringComparer.Ordinal).Where(g => g.Count() == 1).Select(g => g.Single()).ToList();
    }

    private static Task<bool> IsCurrentFile(DbContext db, Target target, CancellationToken ct)
        => target.Gaps.Key.Type == FaceAppearanceHostType.Image
            ? db.Set<ImageFile>().AnyAsync(f => f.ImageId == target.Run.TargetId && f.Path == target.Path && f.ModTime <= target.Run.StartedAt, ct)
            : db.Set<VideoFile>().AnyAsync(f => f.VideoId == target.Run.TargetId && f.Path == target.Path && f.ModTime <= target.Run.StartedAt, ct);

    private async Task<int> StoreAsync(Target target, JsonElement response, CancellationToken ct)
    {
        var (gaps, _, path, mapped, models) = target;
        var (detector, embedder) = models;
        var file = gaps.Key;
        using var scope = scopes.CreateScope();
        var db = scope.ServiceProvider.GetRequiredService<DbContext>();
        var image = file.Type == FaceAppearanceHostType.Image;
        var result = AiAnalyzeResultParser.Parse(image ? AiMediaKinds.Image : AiMediaKinds.Video, response);
        if (result.AssetId != mapped && result.AssetId != path) return 0;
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
            if (!await IsCurrentFile(db, target, ct)) return new List<int>();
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

    internal static async Task<IReadOnlyDictionary<string, JsonElement>> AnalyzeAsync(INsfwAiServerClient client,
        AiCoreConnectionSettings settings, ModelPair models, string[] paths, AiRun? video, CancellationToken ct)
    {
        var (detector, embedder) = models;
        List<AnalyzeWantRequest> want =
        [
            new() { Capability = "detection", Scope = video == null ? "asset" : "frame", Models = [detector.Config] },
            new() { Capability = "embedding", Scope = "region", Models = [embedder.Config], FromDetection = detector.Config }
        ];
        if (video != null)
        {
            var path = paths.Single();
            var response = await client.AnalyzeVideoAsync(settings, new() { Path = path, Want = want,
                LoadPolicy = settings.DefaultLoadPolicy, FrameInterval = video.FrameIntervalSec, VrVideo = video.Vr ?? false }, ct);
            return Compatible(response, detector, embedder) ? new Dictionary<string, JsonElement> { [path] = response } : new Dictionary<string, JsonElement>();
        }

        var batch = await client.AnalyzeImagesAsync(settings, new() { Paths = [.. paths], Want = want,
            LoadPolicy = settings.DefaultLoadPolicy }, ct);
        return ImageResults(batch, models, paths);
    }

    internal static Dictionary<string, JsonElement> ImageResults(JsonElement batch, ModelPair models, string[] paths)
    {
        var results = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        if (batch.ValueKind != JsonValueKind.Object) return results;
        var outer = batch.TryGetProperty("models", out var catalog);
        var mismatch = outer && (Model(catalog, "FaceDetection") != models.Detector ||
            Model(catalog, "FaceEmbedding") != models.Embedder);
        var payload = batch.TryGetProperty("result", out var nested) ? nested : batch;
        var items = payload.ValueKind == JsonValueKind.Array ? payload.EnumerateArray().ToArray() : [payload];
        var expected = paths.CountBy(p => p, StringComparer.Ordinal).ToDictionary();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var item in items)
        {
            if (item.ValueKind != JsonValueKind.Object || !item.TryGetProperty("asset_id", out var asset) ||
                asset.ValueKind != JsonValueKind.String || asset.GetString() is not { } key || expected.GetValueOrDefault(key) != 1)
                continue;
            if (!seen.Add(key))
            {
                results.Remove(key);
                continue;
            }
            if (item.TryGetProperty("error", out var error) && error.ValueKind != JsonValueKind.Null)
            {
                results.Add(key, item);
                continue;
            }
            if (mismatch || item.TryGetProperty("result", out _)) continue;
            if (item.TryGetProperty("models", out _) ? !Compatible(item, models.Detector, models.Embedder) : !outer) continue;
            results.Add(key, item);
        }
        return results;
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
