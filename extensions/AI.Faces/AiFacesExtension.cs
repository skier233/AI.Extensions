using AI.Extensions.Abstractions;

using System.IO;

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Routing;

using Cove.Core.Auth;
using Cove.Core.Interfaces;
using Cove.Plugins;
using Cove.Sdk;

using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace AI.Faces;

public sealed class AiFacesExtension : FullExtensionBase, IPermissionContributor
{
    public const string WriteSettingsPermission = "cove.community.ai.faces.settings.write";
    public const string UploadReferencePermission = "cove.community.ai.faces.reference.upload";
    public const string DeleteReferencePermission = "cove.community.ai.faces.reference.delete";
    public const string ApplyReferencePermission = "cove.community.ai.faces.reference.apply";
    public const string BackfillCoversJobId = "backfill-face-covers";
    public const string ConsolidateLinkedFacesJobId = "consolidate-linked-faces";
    public const string RebuildFaceSnapshotsJobId = "rebuild-face-snapshots";
    public const string RepairMissingPerformersJobId = "repair-missing-merged-performers";

    // Published by Cove after a user links faces to a performer (the event's entity is the performer). Matched by
    // name, so this builds against Cove releases that never send it; there it simply never arrives.

    private IServiceProvider? _services;

    // Id, Name, Version, Description, Author, Url, Categories, MinCoveVersion and Dependencies are
    // sourced from extension.json by FullExtensionBase — not duplicated here.

    public override void ConfigureServices(IServiceCollection services, ExtensionContext context)
    {
        // Persist reference packs outside the extension's own (id-named) install directory. That
        // directory is replaced wholesale on an extension update, which previously deleted imported
        // .saie packs; the ".ai-faces-data" sibling under the shared extensions data root survives
        // updates. The legacy location is passed so existing single-pack installs migrate forward.
        var legacyReferenceRoot = Path.Combine(context.DataDirectory, Id, "reference");
        var referenceRoot = Path.Combine(context.DataDirectory, ".ai-faces-data", "reference");

        // The legacy blob store is retained only so DbFaceIdentityStore can perform the one-time import of
        // the old `face-identity-snapshot` into the relational identity tables.
        services.AddSingleton<StoreBackedFaceIdentityStateStore>();
        services.AddSingleton<IFaceIdentityStateStore>(static services => services.GetRequiredService<StoreBackedFaceIdentityStateStore>());
        services.AddSingleton<IFaceIdentityStore, DbFaceIdentityStore>();
        services.AddSingleton<StoreBackedAiFacesSettingsStore>();
        services.AddSingleton<IAiFacesSettingsStore>(static services => services.GetRequiredService<StoreBackedAiFacesSettingsStore>());
        services.AddSingleton<SaieArchiveReader>();
        services.AddSingleton(services => new AiFaceReferencePackStore(referenceRoot, services.GetRequiredService<SaieArchiveReader>(), legacyReferenceRoot));
        services.AddSingleton<AiFaceReferenceSuggestionDecisionStore>();
        services.AddSingleton<AiFacePresenceSuppressionStore>();
        services.AddSingleton<AiFaceIdentityExclusionStore>();
        services.AddSingleton<AiFaceDoubtfulLinkStore>();
        services.AddSingleton<AiFaceMergeRecordStore>();
        services.AddSingleton<AiFaceNotPresentService>();
        services.AddSingleton<AiFaceSplitService>();
        services.AddSingleton<IFaceLifecycleParticipant, AiFacesDeleteParticipant>();
        services.AddSingleton<AiAssetFaceClusterer>();
        services.AddSingleton<AiFaceIdentityReconciler>();
        services.AddSingleton<AiFaceReferenceBackfillService>();
        services.AddSingleton<AiFaceCoverBackfillService>();
        services.AddSingleton<AiFaceMissingPerformerRepairService>();
        services.AddSingleton<AiFaceIdentityWorkGate>();
        services.AddSingleton<AiFaceEvidenceRepair>();
        services.AddHttpClient();
        services.AddSingleton<AiFaceLinkedPerformerConsolidationService>();
        services.AddSingleton<IHeldFaceReview>(sp => sp.GetRequiredService<AiFaceLinkedPerformerConsolidationService>());
        services.AddSingleton<IFaceReviewEvidenceProvider, AiFaceReviewEvidenceProvider>();
        services.AddSingleton<AiFaceAnchorRebuildService>();
        services.AddSingleton(static services => new AiFacePreparationService(
            services.GetRequiredService<IFaceIdentityStore>(),
            services.GetRequiredService<AiAssetFaceClusterer>(),
            services.GetRequiredService<AiFaceIdentityReconciler>(),
            services.GetRequiredService<AiFaceReferencePackStore>(),
            services.GetRequiredService<AiFaceIdentityExclusionStore>(),
            AiFaceLinkedPerformerLoader.Create(services.GetRequiredService<IServiceScopeFactory>())));
        services.AddSingleton<IAiFaceCoverQueue, AiFaceCoverQueue>();
        services.AddSingleton<AiFacesPersistenceService>();
        services.AddSingleton<IAiCapabilityContributor, AiFacesContributor>();
        services.AddScoped<AiFaceReferencePerformerResolver>();
        // Register the real scoped implementations as concrete types, then expose them across the
        // extension-isolation boundary as singleton bridges that the host consumes via the service
        // exchange (see ExtensionFaceContributions and InitializeAsync's PublishContributions calls).
        services.AddScoped<AiFaceReferenceSuggestionDecisionHandler>();
        services.AddSingleton<IFaceSuggestionDecisionHandler, ExtensionFaceSuggestionDecisionHandler>();
        services.AddScoped<AiFaceSuggester>();
        services.AddSingleton<IFaceIdentificationProvider, AiFaceIdentificationProvider>();
        services.AddSingleton<IFaceSuggester, ExtensionFaceSuggester>();
        services.AddSingleton<IFaceLinkImpactProvider, ExtensionFaceLinkImpactProvider>();
        services.AddSingleton<IFaceOccurrenceEditor, ExtensionFaceOccurrenceEditor>();
        services.AddSingleton<IFaceMergeUndoer, AiFaceMergeUndoService>();
    }

    public override async Task InitializeAsync(IServiceProvider services, CancellationToken ct = default)
    {
        _services = services;
        // Build the snapshot search index off the startup path; until it exists the same queries scan exactly.
        var anchorIndexLogger = services.GetService<ILoggerFactory>()?.CreateLogger("AI.Faces.AnchorIndex");
        _ = Task.Run(async () =>
        {
            try
            {
                await AiFaceAnchorSearch.EnsureIndexAsync(services.GetRequiredService<IServiceScopeFactory>(), anchorIndexLogger, CancellationToken.None);
            }
            catch (Exception exception)
            {
                anchorIndexLogger?.LogWarning(exception, "Could not build the face snapshot index; snapshot searches scan the table until it is built");
            }
        }, CancellationToken.None);
        PublishContributions<IAiCapabilityContributor>(services);
        // These contracts are consumed by Cove host services (FacesController, AiDataPurgeService),
        // which since the extensions-runtime redesign can only see sibling/extension services through
        // the cross-extension exchange. Without publishing them the host falls back to the empty
        // suggester and no face ever lists a suggestion.
        PublishContributions<IFaceSuggester>(services);
        PublishContributions<IFaceIdentificationProvider>(services);
        PublishContributions<IFaceLinkImpactProvider>(services);
        PublishContributions<IFaceSuggestionDecisionHandler>(services);
        PublishContributions<IFaceLifecycleParticipant>(services);
        // Face occurrence editing (host-tracks / split / not-present) is surfaced by the host's own
        // FacesController at /api/faces/..., so its UI never has to know which extension provides it.
        PublishContributions<IFaceOccurrenceEditor>(services);
        PublishContributions<IFaceMergeUndoer>(services);
        PublishContributions<IHeldFaceReview>(services);
        PublishContributions<IFaceReviewEvidenceProvider>(services);
        services.GetRequiredService<StoreBackedFaceIdentityStateStore>().Attach(Store);
        services.GetRequiredService<StoreBackedAiFacesSettingsStore>().Attach(Store);
        AiFacesSettingsRuntime.Attach(services.GetRequiredService<IAiFacesSettingsStore>());
        services.GetRequiredService<AiFaceReferencePackStore>().Attach(Store);
        var suggestionScaleLogger = services.GetService<ILoggerFactory>()?.CreateLogger("AI.Faces.SuggestionScale");
        var suggestionStore = Store;
        _ = Task.Run(async () =>
        {
            try
            {
                await AiFaceSuggestionScale.UpgradeAsync(suggestionStore, services.GetRequiredService<IServiceScopeFactory>(), suggestionScaleLogger, CancellationToken.None);
            }
            catch (Exception exception)
            {
                suggestionScaleLogger?.LogWarning(exception,
                    "Could not ask Cove to recompute face suggestions after their confidence changed meaning; stored ones keep old numbers until the next start");
            }
        }, CancellationToken.None);
        services.GetRequiredService<AiFaceReferenceSuggestionDecisionStore>().Attach(Store);
        services.GetRequiredService<AiFacePresenceSuppressionStore>().Attach(Store);
        services.GetRequiredService<AiFaceIdentityExclusionStore>().Attach(Store);
        services.GetRequiredService<AiFaceDoubtfulLinkStore>().Attach(Store);
        services.GetRequiredService<AiFaceMergeRecordStore>().Attach(Store);
        // Linking no longer merges a performer's faces automatically; drop checks an earlier version left waiting.
        await Store.DeleteAsync("pending-linked-performer-checks", ct);
    }

    // Listed under Settings → Operations → Extension Tasks; the host runs it as a cancellable job with progress.
    protected override void DefineJobs()
    {
        Job(
            BackfillCoversJobId,
            "Build missing face covers",
            RunCoverBackfillAsync,
            "Builds a cover for every face without one from its stored best sample, without re-running AI. A video frame stored before AI Faces recorded frame times is skipped until an AI run of that face records one.",
            supportsParameters: false,
            showInTaskList: true);
        Job(
            ConsolidateLinkedFacesJobId,
            "Combine look-alike faces of performers split into many faces",
            RunLinkedFaceConsolidationAsync,
            "For each performer, merges the faces linked to them that show the same look, so a performer the AI split into many faces keeps a handful; a few faces per performer is normal. Faces that look different stay separate and are listed for review. Faces linked to different performers are never merged, and faces you separated stay separate. Linking faces never runs this on its own.",
            supportsParameters: false,
            showInTaskList: true);
        Job(
            RebuildFaceSnapshotsJobId,
            "Re-pick face snapshots (once, after upgrading)",
            RunFaceSnapshotRebuildAsync,
            "Chooses each face's reference snapshots again from every appearance Cove stored for it, keeping the ones that between them recognise the most of its looks rather than the sharpest close-ups. Faces then match more of their own appearances in new videos and split less. Nothing is re-scanned.",
            supportsParameters: false,
            showInTaskList: true);
        // The task list has no preview or confirmation, so counting is a task of its own to run first.
        Job(
            RepairMissingPerformersJobId,
            "Add performers missing after older face merges (once, after upgrading)",
            RunMissingPerformerRepairAsync,
            "AI Faces before 0.9.0 could merge an unlinked face into a linked one without adding the performer to all of its images and videos. This adds them, without re-running AI. Items are skipped if you removed a performer that a face link had added; if the performer came from elsewhere, Cove keeps no record and it can be added again. Unlinking the face removes the performer again.",
            supportsParameters: false,
            showInTaskList: true);
    }

    private Task RunMissingPerformerRepairAsync(IReadOnlyDictionary<string, string>? parameters, Cove.Plugins.IJobProgress progress, CancellationToken ct)
    {
        var services = _services ?? throw new InvalidOperationException("AI Faces is not initialized.");
        var service = services.GetRequiredService<AiFaceMissingPerformerRepairService>();
        return AiFacesTaskContext.RunWithoutCallerAsync(() => service.RepairAsync(progress, ct));
    }

    private async Task RunLinkedFaceConsolidationAsync(IReadOnlyDictionary<string, string>? parameters, Cove.Plugins.IJobProgress progress, CancellationToken ct)
    {
        var services = _services ?? throw new InvalidOperationException("AI Faces is not initialized.");
        var service = services.GetRequiredService<AiFaceLinkedPerformerConsolidationService>();
        await AiFacesTaskContext.RunWithoutCallerAsync(() => service.ConsolidateAsync(progress, ct));
    }

    private async Task RunFaceSnapshotRebuildAsync(IReadOnlyDictionary<string, string>? parameters, Cove.Plugins.IJobProgress progress, CancellationToken ct)
    {
        var services = _services ?? throw new InvalidOperationException("AI Faces is not initialized.");
        var service = services.GetRequiredService<AiFaceAnchorRebuildService>();
        await AiFacesTaskContext.RunWithoutCallerAsync(() => service.RebuildAsync(progress, ct));
    }

    private async Task RunCoverBackfillAsync(IReadOnlyDictionary<string, string>? parameters, Cove.Plugins.IJobProgress progress, CancellationToken ct)
    {
        var services = _services ?? throw new InvalidOperationException("AI Faces is not initialized.");
        await services.GetRequiredService<AiFaceCoverBackfillService>().BackfillAsync(progress, ct);
    }

    public override UIManifest GetUIManifest()
        => ManifestBuilder()
            .AddSettingsTab(
                "extensions/ai/faces",
                "AI Faces",
                order: 120,
                icon: "database",
                parentTabKey: "extensions/ai",
                description: "Face recognition extension settings.",
                searchKeywords: ["ai faces", "faces", "reference pack", "clustering", "identity"],
                aliases: ["extensions-ai-faces"])
            .AddSettingsSection("extensions/ai/faces", "AI Faces", "AiFacesSettingsPanel", order: 60)
            .Build();

    public IEnumerable<PermissionDefinition> ContributePermissions()
    {
        var source = $"extension:{Id}";
        return
        [
            // Every AI Faces route needs faces.read, so the permissions to change what they show include it.
            new(WriteSettingsPermission, "AI Faces", "Change AI Faces settings.", Dangerous: true, Implies: [Permissions.FacesRead], Source: source, GrantToAdminsByDefault: true),
            new(UploadReferencePermission, "AI Faces", "Upload and import AI.Faces .saie reference packs.", Dangerous: true, Implies: [Permissions.FacesRead], Source: source, GrantToAdminsByDefault: true),
            new(DeleteReferencePermission, "AI Faces", "Remove the active AI.Faces reference pack.", Dangerous: true, Implies: [Permissions.FacesRead], Source: source, GrantToAdminsByDefault: true),
            new(ApplyReferencePermission, "AI Faces", "Accept or reject AI.Faces reference identity suggestions.", Dangerous: true, Implies: [Cove.Core.Auth.Permissions.FacesWrite, Cove.Core.Auth.Permissions.PerformersWrite], Source: source, GrantToAdminsByDefault: true),
        ];
    }

    public override void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        // Deny by default: without Cove metadata the host lets an extension's routes through unauthenticated, which
        // exposed the settings and reference packs to anonymous callers. Writes keep their own stricter checks.
        var group = endpoints.MapGroup("/api/ext/ai-faces").WithTags("AI.Faces").RequireCovePermission(Permissions.FacesRead);

        group.MapGet("/evidence/repair", async (AiFaceEvidenceRepair repair, IJobService jobs, ICurrentPrincipalAccessor principal, CancellationToken ct) =>
        {
            if (!CanRepair(principal)) return Results.NoContent();
            if (AiFaceEvidenceRepair.Active(jobs) is { } job) return Results.Ok(new { jobId = job.Id });
            var gaps = await repair.ScanAsync(ct);
            return Results.Ok(gaps.GroupBy(g => g.HostType).Select(group => new
            {
                media = group.Key.ToString().ToLowerInvariant(),
                files = group.Select(g => (g.HostId, g.Run)).Distinct().Count(),
                tracks = group.Count()
            }));
        });

        group.MapPost("/evidence/repair", async (string media, bool trial, int tracks, AiFaceEvidenceRepair repair, IJobService jobs,
            ICurrentPrincipalAccessor principal, CancellationToken ct) =>
        {
            if (!CanRepair(principal)) return Results.Forbid();
            if (media is not ("image" or "video")) return Results.BadRequest();
            var gaps = (await repair.ScanAsync(ct)).Where(g => g.HostType.ToString().Equals(media, StringComparison.OrdinalIgnoreCase)).ToList();
            if (gaps.Count == 0) return Results.NoContent();
            if (!trial && gaps.Count != tracks)
                return Results.Conflict(new { error = "The number of tracks changed. Refresh the preview before starting." });
            var jobId = repair.Start(jobs, gaps, trial);
            return Results.Accepted($"/api/jobs/{jobId}", new { jobId });
        });

        group.MapGet("/settings", async (IAiFacesSettingsStore settingsStore, CancellationToken ct) =>
            Results.Ok(await settingsStore.LoadAsync(ct)));

        group.MapPut("/settings", async ([FromBody] System.Text.Json.JsonElement changes, IAiFacesSettingsStore settingsStore, ICurrentPrincipalAccessor principalAccessor, CancellationToken ct) =>
        {
            if (RequirePermission(principalAccessor, WriteSettingsPermission) is { } denied)
                return denied;

            try
            {
                // The settings page sends only the settings it shows; the others keep their stored values.
                var normalized = (await settingsStore.LoadAsync(ct)).WithChanges(changes);
                await settingsStore.SaveAsync(normalized, ct);
                return Results.Ok(normalized);
            }
            catch (System.Text.Json.JsonException ex)
            {
                return Results.Problem(
                    title: "AI.Faces settings are not valid",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status400BadRequest);
            }
            catch (Exception ex)
            {
                return Results.Problem(
                    title: "AI.Faces settings update failed",
                    detail: ex.Message,
                    statusCode: StatusCodes.Status500InternalServerError);
            }
        });

        // Back-compat: returns the first active pack as a single status object, matching the original
        // single-pack contract the settings panel consumes.
        group.MapGet("/reference/status", async (AiFaceReferencePackStore packStore, CancellationToken ct) =>
            Results.Ok(await packStore.GetStatusAsync(ct)));

        // Full multi-pack listing (one entry per imported site pack).
        group.MapGet("/reference/packs", async (AiFaceReferencePackStore packStore, CancellationToken ct) =>
            Results.Ok(await packStore.GetStatusesAsync(ct)));

        group.MapDelete("/reference", async (string? packId, AiFaceReferencePackStore packStore, IFaceTopSuggestionMaintenance suggestionMaintenance, ICurrentPrincipalAccessor principalAccessor, CancellationToken ct) =>
        {
            if (RequirePermission(principalAccessor, DeleteReferencePermission) is { } denied)
                return denied;

            // packId omitted -> clear every pack; otherwise remove just that site's pack.
            await packStore.ClearAsync(packId, ct);
            // Removing a pack changes every unlinked face's reference matches, so invalidate the
            // materialized top-suggestion projection; the host recomputes it off the request path.
            await suggestionMaintenance.InvalidateAllUnlinkedAsync(ct);
            return Results.NoContent();
        });

        group.MapPost("/reference/import", async (HttpRequest request, IJobService jobService, AiFaceReferencePackStore packStore, AiFaceReferenceBackfillService backfillService, IServiceScopeFactory scopeFactory, ICurrentPrincipalAccessor principalAccessor, CancellationToken ct) =>
            {
                if (RequirePermission(principalAccessor, UploadReferencePermission) is { } denied)
                    return denied;

                if (!request.HasFormContentType)
                    return Results.BadRequest(new { error = "Upload must use multipart/form-data." });

                var form = await request.ReadFormAsync(ct);
                var file = form.Files.Count > 0 ? form.Files[0] : null;
                if (file is null || file.Length <= 0)
                    return Results.BadRequest(new { error = "A .saie file is required." });

                if (!file.FileName.EndsWith(".saie", StringComparison.OrdinalIgnoreCase))
                    return Results.BadRequest(new { error = "Only .saie reference packs are supported." });

                await using var uploadStream = file.OpenReadStream();
                var stagedPath = await packStore.StageUploadAsync(uploadStream, file.FileName, ct);
                var originalFileName = Path.GetFileName(file.FileName);

                var jobId = jobService.Enqueue(
                    "ai-faces-reference-import",
                    $"Importing AI.Faces reference pack {originalFileName}",
                    async (progress, jobCt) =>
                    {
                        var status = await packStore.ImportStagedAsync(stagedPath, originalFileName, progress, jobCt);
                        var packs = await packStore.GetActivePacksAsync(jobCt);
                        var pack = packs.FirstOrDefault(candidate => string.Equals(candidate.Manifest.PackId, status.PackId, StringComparison.OrdinalIgnoreCase));
                        if (pack is null)
                        {
                            return;
                        }

                        progress.Report(0.98, "Reconciling existing face identities...");
                        await backfillService.BackfillAsync(pack, jobCt);

                        // A new/updated pack changes every unlinked face's reference matches. Invalidate
                        // the materialized top-suggestion projection so the host recomputes it off the
                        // request path. Resolve from a fresh scope since the job outlives the request.
                        using var maintenanceScope = scopeFactory.CreateScope();
                        var suggestionMaintenance = maintenanceScope.ServiceProvider.GetService<IFaceTopSuggestionMaintenance>();
                        if (suggestionMaintenance is not null)
                            await suggestionMaintenance.InvalidateAllUnlinkedAsync(jobCt);
                    },
                    exclusive: false);

                return Results.Accepted($"/api/jobs/{jobId}", new { jobId });
            })
            .WithMetadata(
                new RequestSizeLimitAttribute(512L * 1024 * 1024),
                new RequestFormLimitsAttribute { MultipartBodyLengthLimit = 512L * 1024 * 1024 });

        // Face occurrence editing (this face's tracks on a host, separating one out, marking it not
        // present) is NOT exposed here. Those are host concerns with a host UI, so they live on
        // Cove's own /api/faces/{id}/... routes and reach this extension through IFaceOccurrenceEditor
        // (see ExtensionFaceOccurrenceEditor). Routing them through an ai-faces-specific path would
        // force Cove's UI to hardcode this extension's id and lock out any alternative provider.
    }

    // Extension-owned identity graph schema. Maps the persistence entities into the host CoveContext
    // (queried via the injected DbContext) and creates the backing tables via a raw migration. The
    // provisional/promoted identity graph used to live in a single serialized `face-identity-snapshot`
    // blob, which had to be fully loaded, globally re-merged, and re-saved on every asset — O(N^2+) per
    // asset and unbounded in N. These tables move it to relational, pgvector-backed storage so reconcile
    // can load only similarity candidates and persist deltas. See DbFaceIdentityStore.
    public override void ConfigureModel(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<ExtAiFacesIdentityEntity>(entity =>
        {
            entity.ToTable("ext_ai_faces_identity");
            entity.HasKey(item => item.Id);
            entity.Property(item => item.Id).HasColumnName("id");
            entity.Property(item => item.FaceKey).HasColumnName("face_key");
            entity.Property(item => item.Ordinal).HasColumnName("ordinal");
            entity.Property(item => item.Label).HasColumnName("label");
            entity.Property(item => item.LifecycleStatus).HasColumnName("lifecycle_status");
            entity.Property(item => item.PromotionReason).HasColumnName("promotion_reason");
            entity.Property(item => item.ReferenceExternalId).HasColumnName("reference_external_id");
            entity.Property(item => item.ReferenceDisplayName).HasColumnName("reference_display_name");
            entity.Property(item => item.ReferencePackId).HasColumnName("reference_pack_id");
            entity.Property(item => item.ReferenceSuggestionId).HasColumnName("reference_suggestion_id");
            entity.Property(item => item.QualityScore).HasColumnName("quality_score");
            entity.Property(item => item.CoverAssetId).HasColumnName("cover_asset_id");
            entity.Property(item => item.CoverX1).HasColumnName("cover_x1");
            entity.Property(item => item.CoverY1).HasColumnName("cover_y1");
            entity.Property(item => item.CoverX2).HasColumnName("cover_x2");
            entity.Property(item => item.CoverY2).HasColumnName("cover_y2");
            entity.Property(item => item.CoverObservedAtSeconds).HasColumnName("cover_observed_at_seconds");
            entity.Property(item => item.CoverQualityScore).HasColumnName("cover_quality_score");
            entity.Property(item => item.ObservationCount).HasColumnName("observation_count");
            entity.Property(item => item.AssetIdsJson).HasColumnName("asset_ids_json");
            entity.Property(item => item.CreatedAt).HasColumnName("created_at");
            entity.Property(item => item.UpdatedAt).HasColumnName("updated_at");
            entity.HasIndex(item => item.FaceKey).IsUnique();
            entity.HasIndex(item => item.ReferenceExternalId);
            entity.HasMany(item => item.Anchors)
                .WithOne()
                .HasForeignKey(anchor => anchor.IdentityId)
                .OnDelete(DeleteBehavior.Cascade);
        });

        modelBuilder.Entity<ExtAiFacesIdentityAnchorEntity>(entity =>
        {
            entity.ToTable("ext_ai_faces_identity_anchor");
            entity.HasKey(item => item.Id);
            entity.Property(item => item.Id).HasColumnName("id");
            entity.Property(item => item.IdentityId).HasColumnName("identity_id");
            entity.Property(item => item.ModelKey).HasColumnName("model_key");
            entity.Property(item => item.QualityScore).HasColumnName("quality_score");
            entity.Property(item => item.AssetId).HasColumnName("asset_id");
            entity.Property(item => item.Vector).HasColumnName("vector");
            entity.HasIndex(item => item.IdentityId);
        });

        modelBuilder.Entity<ExtAiFacesSeenTogetherEntity>(entity =>
        {
            entity.ToTable("ext_ai_faces_seen_together");
            entity.HasKey(item => new { item.LeftFaceKey, item.RightFaceKey });
            entity.Property(item => item.LeftFaceKey).HasColumnName("left_face_key");
            entity.Property(item => item.RightFaceKey).HasColumnName("right_face_key");
            entity.HasIndex(item => item.RightFaceKey);
        });
    }

    protected override void DefineMigrations()
    {
        // Raw SQL owns the exact column types (notably the pgvector `vector` column, which EF maps but
        // does not create). The anchor table is small (bounded by distinct people, not detections) and
        // candidate lookups are scoped to it, so a sequential cosine scan is fast; an ANN index can be
        // added later once the face embedder's dimension is pinned.
        Migration("001_create_identity_graph", """
            CREATE TABLE IF NOT EXISTS ext_ai_faces_identity (
                id integer GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                face_key text NOT NULL,
                ordinal integer NOT NULL,
                label text NULL,
                lifecycle_status text NOT NULL,
                promotion_reason text NULL,
                reference_external_id text NULL,
                reference_display_name text NULL,
                reference_pack_id text NULL,
                reference_suggestion_id integer NULL,
                quality_score double precision NOT NULL,
                cover_asset_id text NULL,
                cover_x1 double precision NULL,
                cover_y1 double precision NULL,
                cover_x2 double precision NULL,
                cover_y2 double precision NULL,
                cover_quality_score double precision NOT NULL,
                observation_count integer NOT NULL,
                asset_ids_json text NOT NULL,
                created_at timestamp with time zone NOT NULL,
                updated_at timestamp with time zone NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ix_ext_ai_faces_identity_face_key ON ext_ai_faces_identity (face_key);
            CREATE INDEX IF NOT EXISTS ix_ext_ai_faces_identity_reference_external_id ON ext_ai_faces_identity (reference_external_id);

            CREATE TABLE IF NOT EXISTS ext_ai_faces_identity_anchor (
                id integer GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                identity_id integer NOT NULL REFERENCES ext_ai_faces_identity (id) ON DELETE CASCADE,
                model_key text NOT NULL,
                quality_score double precision NOT NULL,
                vector vector NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_ext_ai_faces_identity_anchor_identity_id ON ext_ai_faces_identity_anchor (identity_id);
            """);

        // When the cover sample is a video frame, its time in that video, so the frame can be found again. Identities
        // stored before this column existed keep null until a run records a new best sample or sees the stored one.
        Migration("002_add_identity_cover_time", """
            ALTER TABLE ext_ai_faces_identity ADD COLUMN IF NOT EXISTS cover_observed_at_seconds double precision NULL;
            """);

        // Identity pairs seen in the same frame, kept so a later run never merges two people it once saw
        // side by side. Keys are face keys rather than identity ids: a pair outlives a merge by moving to the
        // surviving face, and a face the user merged in Cove keeps its identity row for undo.
        Migration("003_add_seen_together_pairs", """
            CREATE TABLE IF NOT EXISTS ext_ai_faces_seen_together (
                left_face_key text NOT NULL,
                right_face_key text NOT NULL,
                PRIMARY KEY (left_face_key, right_face_key)
            );
            CREATE INDEX IF NOT EXISTS ix_ext_ai_faces_seen_together_right_face_key ON ext_ai_faces_seen_together (right_face_key);
            """);

        // Which file each anchor came from, so Cove's stored face vectors can be the anchors themselves, each
        // attributed to the file it shows. Existing anchors keep null until a run or merge replaces them.
        Migration("004_add_anchor_asset", """
            ALTER TABLE ext_ai_faces_identity_anchor ADD COLUMN IF NOT EXISTS asset_id text NULL;
            """);
    }

    private static bool CanRepair(ICurrentPrincipalAccessor accessor)
        => accessor.Current is { ReadRestrictedEntityKinds.Count: 0, ReadGrantedEntityKinds.Count: 0 } principal && principal.Has(Permissions.All);

    private static IResult? RequirePermission(ICurrentPrincipalAccessor principalAccessor, string permission)
    {
        var principal = principalAccessor.Current;
        if (principal?.Has(permission) == true)
            return null;

        if (principal is null || principal.Kind == PrincipalKind.Anonymous)
            return Results.Unauthorized();

        return Results.Json(
            new { code = "FORBIDDEN", message = $"Permission '{permission}' is required." },
            statusCode: StatusCodes.Status403Forbidden);
    }
}

internal sealed class AiFacesContributor(
    AiFacePreparationService preparationService,
    AiFacesPersistenceService persistenceService,
    AiFaceIdentityWorkGate? workGate = null) : IAiCapabilityContributor
{
    internal const string FaceDetectionModel = "face_detector_torchexport";
    internal const string FaceEmbeddingModel = "face_embedding_torchexport";

    private readonly AiFacePreparationService _preparationService = preparationService;
    private readonly AiFacesPersistenceService _persistenceService = persistenceService;
    private readonly AiFaceIdentityWorkGate? _workGate = workGate;

    private static readonly AiCapabilityDescriptor Descriptor = new(
        "cove.community.ai.faces",
        "AI Faces",
        [
            new AiCapabilityClaim(
                "faces.image.detection",
                "Image Face Detection",
                AiMediaKinds.Image,
                "detection",
                "asset",
                "regions",
                PreferredModels: [FaceDetectionModel],
                Description: "Detect faces in still images so face embeddings can be attached to concrete regions.")
            {
                CapabilityId = "faces",
                ModelBindingSlotId = "detector",
            },
            new AiCapabilityClaim(
                "faces.image.embedding",
                "Image Face Identity Embeddings",
                AiMediaKinds.Image,
                "embedding",
                "region",
                "regions",
                PreferredModels: [FaceEmbeddingModel],
                FromDetection: FaceDetectionModel,
                Description: "Extract face-region embeddings from still images.")
            {
                CapabilityId = "faces",
                ModelBindingSlotId = "embedder",
            },
            new AiCapabilityClaim(
                "faces.video.detection",
                "Video Face Detection",
                AiMediaKinds.Video,
                "detection",
                "frame",
                "frames",
                PreferredModels: [FaceDetectionModel],
                Description: "Detect faces across sampled video frames before identity matching.")
            {
                CapabilityId = "faces",
                ModelBindingSlotId = "detector",
            },
            new AiCapabilityClaim(
                "faces.video.embedding",
                "Video Face Identity Embeddings",
                AiMediaKinds.Video,
                "embedding",
                "region",
                "regions",
                PreferredModels: [FaceEmbeddingModel],
                FromDetection: FaceDetectionModel,
                Description: "Extract face-region embeddings across analyzed video frames.")
            {
                CapabilityId = "faces",
                ModelBindingSlotId = "embedder",
            },
        ])
    {
        Capabilities =
        [
            new AiCapabilityFeature(
                "faces",
                "Facial Recognition",
                ["faces.image.detection", "faces.image.embedding", "faces.video.detection", "faces.video.embedding"],
                [
                    new AiModelBindingSlot(
                        "detector",
                        "Face detector",
                        "detection",
                        RequiredCapabilities: ["detection"],
                        RequiredScopes: ["asset", "frame"],
                        RequiredCategories: ["face_detections"],
                        DefaultModels: [FaceDetectionModel]),
                    new AiModelBindingSlot(
                        "embedder",
                        "Face embedder",
                        "embedding",
                        RequiredCapabilities: ["embedding"],
                        RequiredScopes: ["region"],
                        RequiredCategories: ["face_embeddings"],
                        DefaultModels: [FaceEmbeddingModel]),
                ],
                "Detect and identify faces as one atomic workflow."),
        ],
    };

    public AiCapabilityDescriptor Describe() => Descriptor;

    public async Task<AiDispatchResult> DispatchAsync(AiDispatchRequest request, CancellationToken ct = default)
    {
        // Held from deciding which faces the detections belong to until they are written, so a merge of a
        // performer's faces cannot fold one of those faces away in between.
        using var work = _workGate is null ? null : await _workGate.EnterRunAsync(ct);
        var outcome = await _preparationService.PrepareWithReportAsync(request, ct);
        var batch = outcome.Batch;
        var notes = new List<string>(batch.Notes);
        notes.AddRange(await _persistenceService.PersistAsync(request, batch, outcome.MergedFaceKeyMap, ct));

        return new AiDispatchResult(
            Descriptor.ExtensionId,
            request.Claims.Count,
            batch.ToPreparedCounts(),
            notes);
    }
}

