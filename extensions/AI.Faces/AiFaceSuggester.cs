using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.Extensions.Caching.Memory;
using Microsoft.Extensions.Logging;
using Cove.Core.DTOs;
using Cove.Core.Entities;
using Cove.Core.Interfaces;

using Microsoft.EntityFrameworkCore;

namespace AI.Faces;

internal sealed partial class AiFaceSuggester(
    IFaceRepository faceRepository,
    IEmbeddingRepository embeddingRepository,
    IDetectionRepository detectionRepository,
    IVideoRepository videoRepository,
    IImageRepository imageRepository,
    IEmbeddingService embeddingService,
    AiFaceReferencePackStore referencePackStore,
    AiFaceReferenceSuggestionDecisionStore referenceSuggestionDecisionStore,
    AiFaceReferencePerformerResolver referencePerformerResolver,
    DbContext db,
    ILogger<AiFaceSuggester>? logger = null) : IFaceSuggester
{
    private const int SourceEmbeddingCount = 4;
    // Measured on a real library: querying with 1 snapshot found 337 correct performers at 99% precision,
    // 4 found 376 and 12 found 379, so 8 keeps nearly all the gain at two thirds of the cost of 12.
    private const int SnapshotQueryCount = 8;
    private const int CandidateK = 40;
    private const int ReferenceCandidateK = 12;
    private const int EvidencePerSuggestion = 3;
    // When two or more distinct reference identities each clear this confidence for the same face we
    // treat them as conflicting and damp them so neither auto-links; the user decides.
    // On the calibrated scale; a raw 55 under the old scoring, where this check started, now reads about 81.
    private const float ReferenceConflictConfidence = 80f;
    private const float ReferenceConflictDampening = 0.85f;

    public Task<IReadOnlyList<FaceSuggestionDto>> SuggestForAsync(int faceId, int maxResults, CancellationToken cancellationToken = default)
        => SuggestForAsync(faceId, maxResults, new FaceSuggestionOptions(), cancellationToken);

    public async Task<IReadOnlyList<FaceSuggestionDto>> SuggestForAsync(int faceId, int maxResults, FaceSuggestionOptions options, CancellationToken cancellationToken = default)
    {
        var batch = await SuggestForBatchAsync([faceId], maxResults, options, cancellationToken);
        return batch.TryGetValue(faceId, out var suggestions) ? suggestions : [];
    }

    public async Task<IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>>> SuggestForBatchAsync(
        IReadOnlyCollection<int> faceIds,
        int maxResults,
        FaceSuggestionOptions options,
        CancellationToken cancellationToken = default)
    {
        maxResults = Math.Clamp(maxResults, 1, 10);
        var distinctFaceIds = faceIds.Where(static id => id > 0).Distinct().ToArray();
        if (distinctFaceIds.Length == 0)
            return new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        var timer = Stopwatch.StartNew();
        var eligibleFaces = await faceRepository.FindFacesAsync(new FaceFilter
        {
            Ids = distinctFaceIds,
            HasPerformer = false,
            IsMerged = false,
        }, tracking: false, cancellationToken);
        var eligibleFaceIds = eligibleFaces.Select(static f => f.Id).ToArray();
        if (eligibleFaceIds.Length == 0)
            return new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        var allSourceEmbeddings = await embeddingRepository.FindAsync(new EmbeddingFilter
        {
            HostType = EmbeddingHostType.Face,
            HostIds = eligibleFaceIds,
            Modality = EmbeddingModality.Face,
        }, cancellationToken);

        var sourceEmbeddingsByFaceId = allSourceEmbeddings
            .OrderByDescending(static e => e.CreatedAt)
            .ThenByDescending(static e => e.Id)
            .GroupBy(static e => e.HostId)
            .ToDictionary(static g => g.Key, static g => (IReadOnlyList<Embedding>)g.Take(SourceEmbeddingCount).ToArray());

        var sourcesMs = timer.ElapsedMilliseconds;
        var referenceSuggestionsByFaceId = options.IncludeReferenceMatches && sourceEmbeddingsByFaceId.Count > 0
            ? await BuildReferenceSuggestionsByFaceAsync(sourceEmbeddingsByFaceId, maxResults, cancellationToken)
            : new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        var referencesMs = timer.ElapsedMilliseconds;
        var rawByFace = await FindLocalMatchesAsync(eligibleFaces, cancellationToken);

        var searchMs = timer.ElapsedMilliseconds;
        // Metadata-server ids of the performers the suggestions name, for performers without an image of their own.
        var remoteIdsByPerformerId = new Dictionary<int, PerformerRemoteId[]>();
        var candidates = await LoadCandidatesAsync(rawByFace.Values.SelectMany(static rows => rows), cancellationToken, remoteIdsByPerformerId);
        var suggestionsByFaceId = new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();
        foreach (var (faceId, rawMatches) in rawByFace)
        {
            var localSuggestions = BuildLocalSuggestions(rawMatches, candidates);
            referenceSuggestionsByFaceId.TryGetValue(faceId, out var referenceSuggestions);
            suggestionsByFaceId[faceId] = MergeAndRankSuggestions(localSuggestions, referenceSuggestions ?? []);
        }

        var rankingMs = timer.ElapsedMilliseconds;
        var results = await ApplyHostEvidenceBoostForBatchAsync(eligibleFaceIds, suggestionsByFaceId, maxResults, cancellationToken, remoteIdsByPerformerId);
        results = await FillMissingPerformerImagesAsync(results, remoteIdsByPerformerId, cancellationToken);
        logger?.LogDebug("Face suggestions for {Count} faces. Sources {Sources}ms, references {References}ms, local search {Search}ms, ranking {Ranking}ms, host evidence {Evidence}ms",
            eligibleFaceIds.Length, sourcesMs, referencesMs - sourcesMs, searchMs - referencesMs, rankingMs - searchMs, timer.ElapsedMilliseconds - rankingMs);
        return results;
    }

    private async Task<IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>>> ApplyHostEvidenceBoostForBatchAsync(
        IReadOnlyCollection<int> faceIds,
        IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>> suggestionsByFaceId,
        int maxResults,
        CancellationToken cancellationToken,
        Dictionary<int, PerformerRemoteId[]>? remoteIdsByPerformerId = null)
    {
        var distinctFaceIds = faceIds.Where(static id => id > 0).Distinct().ToArray();
        if (distinctFaceIds.Length == 0)
            return new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        var videoAppearances = await faceRepository.FindAppearancesAsync(new FaceAppearanceFilter
        {
            FaceIds = distinctFaceIds,
            HostType = FaceAppearanceHostType.Video,
        }, cancellationToken);
        var videoIdsByFaceId = videoAppearances
            .GroupBy(static a => a.FaceId)
            .ToDictionary(static g => g.Key, static g => g.Select(static a => a.HostId).Distinct().ToList());

        var facesMissingVideoAppearances = distinctFaceIds.Where(faceId => !videoIdsByFaceId.ContainsKey(faceId)).ToArray();
        if (facesMissingVideoAppearances.Length > 0)
        {
            var videoDetections = await detectionRepository.FindAsync(new DetectionFilter
            {
                RefKind = "face",
                RefIds = facesMissingVideoAppearances.Select(static id => (long)id).ToArray(),
                HostType = DetectionHostType.Video,
            }, cancellationToken);
            foreach (var group in videoDetections.GroupBy(static d => (int)d.RefId!.Value))
                videoIdsByFaceId[group.Key] = group.Select(static d => d.HostId).Distinct().ToList();
        }

        var imageAppearances = await faceRepository.FindAppearancesAsync(new FaceAppearanceFilter
        {
            FaceIds = distinctFaceIds,
            HostType = FaceAppearanceHostType.Image,
        }, cancellationToken);
        var imageIdsByFaceId = imageAppearances
            .GroupBy(static a => a.FaceId)
            .ToDictionary(static g => g.Key, static g => g.Select(static a => a.HostId).Distinct().ToList());

        var facesMissingImageAppearances = distinctFaceIds.Where(faceId => !imageIdsByFaceId.ContainsKey(faceId)).ToArray();
        if (facesMissingImageAppearances.Length > 0)
        {
            var imageDetections = await detectionRepository.FindAsync(new DetectionFilter
            {
                RefKind = "face",
                RefIds = facesMissingImageAppearances.Select(static id => (long)id).ToArray(),
                HostType = DetectionHostType.Image,
            }, cancellationToken);
            foreach (var group in imageDetections.GroupBy(static d => (int)d.RefId!.Value))
                imageIdsByFaceId[group.Key] = group.Select(static d => d.HostId).Distinct().ToList();
        }

        var allVideoIds = videoIdsByFaceId.Values.SelectMany(static ids => ids).Distinct().ToArray();
        var allImageIds = imageIdsByFaceId.Values.SelectMany(static ids => ids).Distinct().ToArray();

        var videoPerformers = allVideoIds.Length > 0
            ? await videoRepository.GetVideoPerformersAsync(allVideoIds, cancellationToken)
            : [];
        var imagePerformers = allImageIds.Length > 0
            ? await imageRepository.GetImagePerformersAsync(allImageIds, cancellationToken)
            : [];

        if (remoteIdsByPerformerId is not null)
        {
            foreach (var performer in videoPerformers.Select(static vp => vp.Performer).Concat(imagePerformers.Select(static ip => ip.Performer)))
            {
                if (performer is not null && string.IsNullOrWhiteSpace(performer.ImageBlobId) && performer.RemoteIds.Count > 0)
                    remoteIdsByPerformerId.TryAdd(performer.Id, [.. performer.RemoteIds]);
            }
        }

        var videoPerformerEvidenceByHostId = videoPerformers
            .Where(static vp => vp.Performer != null)
            .Select(vp => new HostPerformerEvidence(
                vp.PerformerId, vp.Performer!.Name, vp.Performer.UpdatedAt,
                !string.IsNullOrWhiteSpace(vp.Performer.ImageBlobId),
                vp.Performer.RemoteIds.Count == 0,
                $"video:{vp.VideoId}"))
            .GroupBy(static evidence => int.Parse(evidence.HostKey["video:".Length..]))
            .ToDictionary(static g => g.Key, static g => g.ToArray());
        var imagePerformerEvidenceByHostId = imagePerformers
            .Where(static ip => ip.Performer != null)
            .Select(ip => new HostPerformerEvidence(
                ip.PerformerId, ip.Performer!.Name, ip.Performer.UpdatedAt,
                !string.IsNullOrWhiteSpace(ip.Performer.ImageBlobId),
                ip.Performer.RemoteIds.Count == 0,
                $"image:{ip.ImageId}"))
            .GroupBy(static evidence => int.Parse(evidence.HostKey["image:".Length..]))
            .ToDictionary(static g => g.Key, static g => g.ToArray());

        var explainedPerformerIdsByHostKey = await LoadPerformersExplainedByLinkedFacesAsync(
            videoPerformerEvidenceByHostId.Keys.ToArray(),
            imagePerformerEvidenceByHostId.Keys.ToArray(),
            cancellationToken);

        var boostedByFaceId = new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();
        foreach (var faceId in distinctFaceIds)
        {
            var videoIds = videoIdsByFaceId.GetValueOrDefault(faceId) ?? [];
            var imageIds = imageIdsByFaceId.GetValueOrDefault(faceId) ?? [];
            var hostKeys = videoIds.Select(static id => $"video:{id}")
                .Concat(imageIds.Select(static id => $"image:{id}"))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
            var hostPerformers = videoIds
                .SelectMany(id => videoPerformerEvidenceByHostId.GetValueOrDefault(id) ?? [])
                .Concat(imageIds.SelectMany(id => imagePerformerEvidenceByHostId.GetValueOrDefault(id) ?? []))
                .Where(evidence => !explainedPerformerIdsByHostKey.TryGetValue(evidence.HostKey, out var explained)
                    || !explained.Contains(evidence.PerformerId))
                .ToArray();
            suggestionsByFaceId.TryGetValue(faceId, out var suggestions);
            var boosted = ApplyHostEvidenceBoost(suggestions ?? [], hostPerformers, hostKeys, maxResults);
            if (boosted.Count > 0)
                boostedByFaceId[faceId] = boosted;
        }

        return boostedByFaceId;
    }

    // A performer tagged on a video or image is evidence for an unlinked face there only while no other face accounts
    // for the tag. Once another face on the same video or image is linked to that performer, the tag is explained
    // (linking a face is itself what tags its videos and images), and the unlinked face is more likely someone else:
    // two faces of one performer on the same video or image are rare. Counting the tag anyway suggests the co-star
    // for every other face in the picture, with a confidence that can outrank a real visual match.
    //
    // Every face the suggester scores is unlinked, so any linked face on the host is another face. Looks only at
    // stored appearances; a linked face known to a host through detections alone does not explain its tag.
    private async Task<IReadOnlyDictionary<string, HashSet<int>>> LoadPerformersExplainedByLinkedFacesAsync(
        IReadOnlyCollection<int> taggedVideoIds,
        IReadOnlyCollection<int> taggedImageIds,
        CancellationToken cancellationToken)
    {
        var explained = new Dictionary<string, HashSet<int>>(StringComparer.OrdinalIgnoreCase);
        if (taggedVideoIds.Count == 0 && taggedImageIds.Count == 0)
            return explained;

        var linkedFaces = db.Set<Face>().AsNoTracking()
            .Where(static face => face.PerformerId != null && face.MergedIntoFaceId == null);
        var rows = await db.Set<FaceAppearance>().AsNoTracking()
            .Where(appearance =>
                (appearance.HostType == FaceAppearanceHostType.Video && taggedVideoIds.Contains(appearance.HostId))
                || (appearance.HostType == FaceAppearanceHostType.Image && taggedImageIds.Contains(appearance.HostId)))
            .Join(linkedFaces, static appearance => appearance.FaceId, static face => face.Id,
                static (appearance, face) => new { appearance.HostType, appearance.HostId, PerformerId = face.PerformerId!.Value })
            .Distinct()
            .ToListAsync(cancellationToken);

        foreach (var row in rows)
        {
            var hostKey = row.HostType == FaceAppearanceHostType.Video ? $"video:{row.HostId}" : $"image:{row.HostId}";
            if (!explained.TryGetValue(hostKey, out var performerIds))
                explained[hostKey] = performerIds = [];
            performerIds.Add(row.PerformerId);
        }

        return explained;
    }

    private static IReadOnlyList<FaceSuggestionDto> ApplyHostEvidenceBoost(
        IReadOnlyList<FaceSuggestionDto> suggestions,
        IReadOnlyList<HostPerformerEvidence> hostPerformers,
        IReadOnlyCollection<string> hostKeys,
        int maxResults)
    {
        if (hostKeys.Count == 0)
            return suggestions.Take(maxResults).ToList();

        if (hostPerformers.Count == 0)
            return suggestions.Take(maxResults).ToList();

        var performerHostKeys = hostPerformers.GroupBy(item => item.PerformerId)
            .ToDictionary(g => g.Key, g => g.Select(item => item.HostKey).Distinct(StringComparer.OrdinalIgnoreCase).ToArray());
        var performerDetailsById = hostPerformers.GroupBy(item => item.PerformerId)
            .ToDictionary(g => g.Key, g => g.OrderByDescending(item => item.PerformerUpdatedAt).First());
        var normalizedNameHostKeys = hostPerformers
            .GroupBy(item => NormalizeName(item.PerformerName), StringComparer.OrdinalIgnoreCase)
            .Where(static g => !string.IsNullOrWhiteSpace(g.Key))
            .ToDictionary(g => g.Key, g => g.Select(item => item.HostKey).Distinct(StringComparer.OrdinalIgnoreCase).ToArray(), StringComparer.OrdinalIgnoreCase);
        var solePerformerHostKeys = hostPerformers
            .GroupBy(item => item.HostKey, StringComparer.OrdinalIgnoreCase)
            .Where(static g => g.Select(item => item.PerformerId).Distinct().Count() == 1)
            .Select(static g => g.Key)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        var performerCountByHostKey = hostPerformers
            .GroupBy(item => item.HostKey, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Select(item => item.PerformerId).Distinct().Count(), StringComparer.OrdinalIgnoreCase);
        var exclusivePerformerId = performerHostKeys.Count == 1 && performerHostKeys.Values.Single().Length == hostKeys.Count
            ? performerHostKeys.Keys.Single() : (int?)null;

        var boostedSuggestions = suggestions
            .Select(suggestion => ApplyVideoEvidenceBoost(suggestion, performerHostKeys, normalizedNameHostKeys, solePerformerHostKeys, hostKeys.Count, exclusivePerformerId))
            .ToList();

        var existingLocalPerformerIds = boostedSuggestions
            .Select(ResolveLocalPerformerId)
            .Where(static id => id.HasValue)
            .Select(static id => id!.Value)
            .ToHashSet();

        foreach (var performerId in performerHostKeys.Keys)
        {
            if (existingLocalPerformerIds.Contains(performerId) || !performerDetailsById.TryGetValue(performerId, out var performer))
                continue;

            boostedSuggestions.Add(BuildHostEvidenceSuggestion(
                performer,
                performerHostKeys[performerId].Length,
                hostKeys.Count,
                performerHostKeys[performerId].Count(solePerformerHostKeys.Contains),
                performerHostKeys[performerId].Select(hk => performerCountByHostKey.GetValueOrDefault(hk, 1)).DefaultIfEmpty(1).Average(),
                exclusivePerformerId == performerId));
        }

        return boostedSuggestions
            .GroupBy(GetSuggestionKey, StringComparer.OrdinalIgnoreCase)
            .Select(static g => g.OrderByDescending(item => item.Confidence).ThenByDescending(item => item.Evidence.Count).ThenBy(item => item.PerformerName).First())
            .OrderByDescending(static s => s.Confidence).ThenByDescending(static s => s.Evidence.Count).ThenBy(static s => s.PerformerName)
            .Take(maxResults)
            .ToList();
    }

    // Local matches come from face snapshots, not Cove's per-track vectors: each face queries with its first
    // SnapshotQueryCount snapshots (they are stored in coverage order, so these are its most representative
    // looks) and searches every other face's snapshots. A hit on a face the user merged into another counts for
    // the face it was merged into, whose looks it still is.
    private async Task<Dictionary<int, List<RawFaceMatch>>> FindLocalMatchesAsync(IReadOnlyList<Face> faces, CancellationToken cancellationToken)
    {
        var rawByFace = faces.ToDictionary(static face => face.Id, static _ => new List<RawFaceMatch>());
        var faceIdByKey = faces.Where(static face => !string.IsNullOrWhiteSpace(face.PrimarySourceKey))
            .GroupBy(static face => face.PrimarySourceKey!, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.First().Id, StringComparer.Ordinal);
        if (faceIdByKey.Count == 0)
            return rawByFace;

        var keys = faceIdByKey.Keys.ToArray();
        var identities = await db.Set<ExtAiFacesIdentityEntity>().AsNoTracking()
            .Where(identity => keys.Contains(identity.FaceKey))
            .Select(identity => new { identity.Id, identity.FaceKey })
            .ToListAsync(cancellationToken);
        var identityIds = identities.Select(static identity => identity.Id).ToArray();
        var snapshots = (await db.Set<ExtAiFacesIdentityAnchorEntity>().AsNoTracking()
                .Where(anchor => identityIds.Contains(anchor.IdentityId))
                .Select(anchor => new { anchor.Id, anchor.IdentityId, anchor.Vector })
                .ToListAsync(cancellationToken))
            .GroupBy(static anchor => anchor.IdentityId)
            .ToDictionary(static group => group.Key, static group => group.OrderBy(static anchor => anchor.Id)
                .Take(SnapshotQueryCount).Select(static anchor => anchor.Vector.ToArray()).ToArray());

        var hitsByFace = new Dictionary<int, List<AiFaceAnchorSearch.AnchorMatch>>();
        foreach (var identity in identities)
        {
            var faceId = faceIdByKey[identity.FaceKey];
            if (!snapshots.TryGetValue(identity.Id, out var queries))
                continue;
            var hits = hitsByFace[faceId] = [];
            foreach (var query in queries)
                hits.AddRange(await AiFaceAnchorSearch.NearestAsync(db, query, CandidateK, identity.Id, cancellationToken));
        }

        var faceIdByIdentity = await ResolveFacesOfIdentitiesAsync(db,
            hitsByFace.Values.SelectMany(static hits => hits).Select(static hit => hit.IdentityId).Distinct().ToArray(),
            cancellationToken);
        foreach (var (faceId, hits) in hitsByFace)
        {
            rawByFace[faceId].AddRange(hits
                .Where(hit => faceIdByIdentity.TryGetValue(hit.IdentityId, out var matchedFaceId) && matchedFaceId != faceId)
                .Select(hit => new RawFaceMatch(faceIdByIdentity[hit.IdentityId], ClampSimilarity(hit.Similarity))));
        }

        return rawByFace;
    }

    internal static async Task<Dictionary<int, int>> ResolveFacesOfIdentitiesAsync(DbContext db, IReadOnlyCollection<int> identityIds, CancellationToken cancellationToken)
    {
        if (identityIds.Count == 0)
            return [];
        var keyByIdentity = await db.Set<ExtAiFacesIdentityEntity>().AsNoTracking()
            .Where(identity => identityIds.Contains(identity.Id))
            .ToDictionaryAsync(static identity => identity.Id, static identity => identity.FaceKey, cancellationToken);
        var keys = keyByIdentity.Values.Distinct(StringComparer.Ordinal).ToArray();
        var faces = await db.Set<Face>().AsNoTracking()
            .Where(face => face.PrimarySourceKey != null && keys.Contains(face.PrimarySourceKey))
            .Select(face => new { face.Id, face.PrimarySourceKey, face.MergedIntoFaceId })
            .ToListAsync(cancellationToken);
        var mergedInto = faces.ToDictionary(static face => face.Id, static face => face.MergedIntoFaceId);
        // Follow merge chains; a few hops is plenty, and a cycle cannot loop forever.
        for (var hop = 0; hop < 8; hop++)
        {
            var missing = mergedInto.Values.Where(target => target is { } id && !mergedInto.ContainsKey(id)).Select(static target => target!.Value).Distinct().ToArray();
            if (missing.Length == 0)
                break;
            foreach (var face in await db.Set<Face>().AsNoTracking().Where(face => missing.Contains(face.Id))
                         .Select(face => new { face.Id, face.MergedIntoFaceId }).ToListAsync(cancellationToken))
                mergedInto[face.Id] = face.MergedIntoFaceId;
        }

        int Survivor(int faceId)
        {
            for (var hop = 0; hop < 8 && mergedInto.TryGetValue(faceId, out var target) && target is { } next; hop++)
                faceId = next;
            return faceId;
        }

        var faceIdByKey = faces.GroupBy(static face => face.PrimarySourceKey!, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.First().Id, StringComparer.Ordinal);
        return keyByIdentity
            .Where(entry => faceIdByKey.ContainsKey(entry.Value))
            .ToDictionary(static entry => entry.Key, entry => Survivor(faceIdByKey[entry.Value]));
    }

    private async Task<Dictionary<int, CandidateFaceMatch>> LoadCandidatesAsync(IEnumerable<RawFaceMatch> rawMatches, CancellationToken cancellationToken, Dictionary<int, PerformerRemoteId[]>? remoteIdsByPerformerId = null)
    {
        var candidateFaceIds = rawMatches.Select(static m => m.FaceId).Distinct().ToArray();
        if (candidateFaceIds.Length == 0) return [];
        var candidateFaces = await faceRepository.FindFacesAsync(new FaceFilter
        {
            Ids = candidateFaceIds,
            HasPerformer = true,
            Ignored = false,
            IsMerged = false,
            IncludePerformer = true,
        }, tracking: false, cancellationToken);

        if (candidateFaces.Count == 0) return [];
        // A linked neighbour may have thousands of detections. Only transfer the best
        // visible evidence per face, even when a batch shares many of the same neighbours.
        var matchedFaceIds = candidateFaces.Select(static f => (long)f.Id).ToArray();
        var bestDetectionsByFaceId = await db.Set<Detection>().AsNoTracking()
            .Where(d => d.RefKind == "face" && d.RefId.HasValue && matchedFaceIds.Contains(d.RefId.Value))
            .GroupBy(d => d.RefId!.Value)
            .Select(g => g.OrderByDescending(d => d.Score).ThenByDescending(d => d.UpdatedAt).ThenBy(d => d.Id).First())
            .ToDictionaryAsync(d => (int)d.RefId!.Value, cancellationToken);

        if (remoteIdsByPerformerId is not null)
        {
            foreach (var performer in candidateFaces.Select(static c => c.Performer))
            {
                if (performer is not null && string.IsNullOrWhiteSpace(performer.ImageBlobId) && performer.RemoteIds.Count > 0)
                    remoteIdsByPerformerId.TryAdd(performer.Id, [.. performer.RemoteIds]);
            }
        }

        return candidateFaces.ToDictionary(static c => c.Id, candidate => new CandidateFaceMatch(
            candidate.Id, candidate.PerformerId!.Value,
            candidate.Performer?.Name ?? $"Performer #{candidate.PerformerId.Value}",
            candidate.Performer?.UpdatedAt,
            !string.IsNullOrWhiteSpace(candidate.Performer?.ImageBlobId),
            candidate.Performer?.RemoteIds.Count == 0,
            candidate.UpdatedAt,
            !string.IsNullOrWhiteSpace(candidate.CoverBlobId),
            0f, bestDetectionsByFaceId.GetValueOrDefault(candidate.Id)));
    }

    private static IReadOnlyList<FaceSuggestionDto> BuildLocalSuggestions(
        IReadOnlyList<RawFaceMatch> rawMatches, Dictionary<int, CandidateFaceMatch> candidates)
    {
        var suggestionInputs = rawMatches.Where(match => candidates.ContainsKey(match.FaceId))
            .Select(match => candidates[match.FaceId] with { Similarity = match.Similarity })
            .ToArray();

        if (suggestionInputs.Length == 0) return [];

        return suggestionInputs
            .GroupBy(static m => new { m.PerformerId, m.PerformerName })
            .Select(static g => BuildLocalSuggestion(g.Key.PerformerId, g.Key.PerformerName, g))
            .ToList();
    }

    private async Task<IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>>> BuildReferenceSuggestionsByFaceAsync(
        IReadOnlyDictionary<int, IReadOnlyList<Embedding>> sourceEmbeddingsByFaceId,
        int maxResults,
        CancellationToken cancellationToken)
    {
        var packs = await referencePackStore.GetActivePacksAsync(cancellationToken);
        if (packs.Count == 0)
            return new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        var rejectedByFaceId = await referenceSuggestionDecisionStore.GetRejectedAsync(sourceEmbeddingsByFaceId.Keys.ToArray(), cancellationToken);

        // Flatten the work into independent (face, pack, source vector) scans. Each scan is a brute-force
        // KNN over the whole pack and is by far the dominant cost on this path (one full pass over a large
        // reference pack per source embedding), so scoring them is what we parallelize below. Every scan
        // only reads immutable pack data and writes its own result slot, so no synchronization is needed.
        var scoreQueries = new List<ReferenceScoreQuery>();
        foreach (var (faceId, sourceEmbeddings) in sourceEmbeddingsByFaceId)
        {
            var sourceVectors = sourceEmbeddings.Select(static e => e.Vector.ToArray()).ToArray();
            for (var packIndex = 0; packIndex < packs.Count; packIndex++)
            {
                var pack = packs[packIndex];
                if (pack.Identities.Count == 0)
                    continue;

                foreach (var sourceVector in sourceVectors.Where(v => v.Length == pack.Manifest.EmbeddingDim))
                    scoreQueries.Add(new ReferenceScoreQuery(faceId, packIndex, pack, sourceVector));
            }
        }

        // Score each face's source embeddings against every active pack, tagging matches with the pack
        // (by its stable index) they came from. The scans run across all cores; results are reassembled
        // in the original (face, pack, source-vector) order so output ordering stays deterministic.
        var perQueryMatches = new List<RawReferenceMatch>[scoreQueries.Count];
        Parallel.For(
            0,
            scoreQueries.Count,
            new ParallelOptions { CancellationToken = cancellationToken },
            i =>
            {
                var query = scoreQueries[i];
                rejectedByFaceId.TryGetValue(query.FaceId, out var rejectedIdentityIds);
                perQueryMatches[i] = FindNearestReferenceMatches(query.SourceVector, query.Pack, ReferenceCandidateK)
                    .Where(match => rejectedIdentityIds is null || !rejectedIdentityIds.Contains(match.Identity.ExternalId))
                    .Select(match => match with { PackIndex = query.PackIndex, Pack = query.Pack })
                    .ToList();
            });

        var matchesByFaceId = new Dictionary<int, List<RawReferenceMatch>>();
        for (var i = 0; i < scoreQueries.Count; i++)
        {
            if (perQueryMatches[i].Count == 0)
                continue;

            var faceId = scoreQueries[i].FaceId;
            if (!matchesByFaceId.TryGetValue(faceId, out var faceMatches)) { faceMatches = []; matchesByFaceId[faceId] = faceMatches; }
            faceMatches.AddRange(perQueryMatches[i]);
        }

        if (matchesByFaceId.Count == 0)
            return new Dictionary<int, IReadOnlyList<FaceSuggestionDto>>();

        // Resolve reference identities to local performers per pack, because each pack targets its own
        // site/endpoint and the same external id means different people on different sites.
        var performerMatchesByPack = new Dictionary<int, IReadOnlyDictionary<string, AiFaceReferencePerformerMatch>>();
        var allMatches = matchesByFaceId.Values.SelectMany(static m => m).ToArray();
        for (var packIndex = 0; packIndex < packs.Count; packIndex++)
        {
            var index = packIndex;
            var identities = allMatches.Where(m => m.PackIndex == index)
                .Select(static m => m.Identity)
                .DistinctBy(static i => i.ExternalId, StringComparer.OrdinalIgnoreCase)
                .ToArray();
            performerMatchesByPack[index] = identities.Length == 0
                ? new Dictionary<string, AiFaceReferencePerformerMatch>(StringComparer.OrdinalIgnoreCase)
                : await referencePerformerResolver.ResolveAsync(identities, packs[index].Manifest.SourceEndpoint, cancellationToken);
        }

        // Linking a reference match refreshes the resolved local performer from its metadata server when
        // the user keeps "Update existing performers from metadata servers" enabled. Stamp each reference
        // suggestion so the compare UI can hide the now-irrelevant "use face image" option in that case.
        var refreshFromMetadata = (await AiFacesSettingsRuntime.LoadAsync(cancellationToken)).UpdateExistingPerformersFromMetadataServers;

        return matchesByFaceId.ToDictionary(
            pair => pair.Key,
            pair => (IReadOnlyList<FaceSuggestionDto>)BuildReferenceSuggestionsForFace(pair.Value, performerMatchesByPack, maxResults)
                .Select(suggestion => suggestion with { ReferenceWillRefreshFromMetadata = refreshFromMetadata })
                .ToList());
    }

    private static IReadOnlyList<FaceSuggestionDto> BuildReferenceSuggestionsForFace(
        IReadOnlyList<RawReferenceMatch> faceMatches,
        IReadOnlyDictionary<int, IReadOnlyDictionary<string, AiFaceReferencePerformerMatch>> performerMatchesByPack,
        int maxResults)
    {
        // Group matches that point at the same performer. A resolved local performer groups by its id;
        // an unresolved identity groups by site endpoint + external id so the same site identity seen in
        // two packs merges (strong corroborating evidence) while genuinely different people stay apart.
        var groups = faceMatches
            .Select(match =>
            {
                AiFaceReferencePerformerMatch? performer = null;
                if (performerMatchesByPack.TryGetValue(match.PackIndex, out var perfMatches))
                    perfMatches.TryGetValue(match.Identity.ExternalId, out performer);
                var key = performer is not null
                    ? $"perf:{performer.PerformerId}"
                    : $"ref:{NormalizeName(match.Pack?.Manifest.SourceEndpoint)}|{match.Identity.ExternalId.ToUpperInvariant()}";
                return (Key: key, Match: match, Performer: performer);
            })
            .GroupBy(static item => item.Key, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        var suggestions = groups
            .Select(group => BuildReferenceSuggestion(
                group.Select(static item => item.Match).ToArray(),
                group.Select(static item => item.Performer).FirstOrDefault(static p => p is not null),
                group.Select(static item => item.Match.PackIndex).Distinct().Count()))
            .ToList();

        // Conflict: more than one distinct strong reference identity competes for this face. Damp each
        // so none auto-links, and surface them all for the user to choose between.
        if (suggestions.Count(static s => s.Confidence >= ReferenceConflictConfidence) > 1)
        {
            // One stable id shared by every competing match for this face, so the UI can group them
            // into a single "possible duplicate" choice instead of showing them as rival suggestions.
            // The conflict itself is surfaced through ConflictGroupId (the UI groups the competing matches
            // and offers the use-one / merge choice), so the evidence text stays clean — no instructional
            // "or merge them" blurb that would just duplicate that UI.
            var conflictGroupId = Guid.NewGuid().ToString("N");
            suggestions = suggestions
                .Select(s => s.Confidence >= ReferenceConflictConfidence
                    ? s with
                    {
                        Confidence = MathF.Round(s.Confidence * ReferenceConflictDampening, 1),
                        ConflictGroupId = conflictGroupId,
                    }
                    : s)
                .ToList();
        }

        return suggestions
            .OrderByDescending(static s => s.Confidence).ThenBy(static s => s.PerformerName)
            .Take(maxResults).ToList();
    }

    // A local performer without an image of its own is shown with the reference photo of the same person: the
    // reference-pack identity whose site id the performer carries. A reference match that resolved to the
    // performer already carries that photo and its profile link; keep them when a local match outranks it.
    private async Task<IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>>> FillMissingPerformerImagesAsync(
        IReadOnlyDictionary<int, IReadOnlyList<FaceSuggestionDto>> results,
        IReadOnlyDictionary<int, PerformerRemoteId[]> remoteIdsByPerformerId,
        CancellationToken cancellationToken)
    {
        var missing = results.Values.SelectMany(static list => list)
            .Where(s => s.CoverImageUrl is null && ResolveLocalPerformerId(s) is int id && remoteIdsByPerformerId.ContainsKey(id))
            .Select(static s => ResolveLocalPerformerId(s)!.Value)
            .ToHashSet();
        if (missing.Count == 0)
            return results;

        var packs = await referencePackStore.GetActivePacksAsync(cancellationToken);
        var photos = new Dictionary<int, (string ImageUrl, string? ProfileUrl)>();
        foreach (var performerId in missing)
        {
            foreach (var remote in remoteIdsByPerformerId[performerId])
            {
                var pack = packs.FirstOrDefault(p => string.Equals(p.Manifest.SourceEndpoint, remote.Endpoint, StringComparison.OrdinalIgnoreCase)
                    && p.FindIdentity(remote.RemoteId)?.ImageUrl is not null);
                if (pack?.FindIdentity(remote.RemoteId) is { ImageUrl: { } imageUrl } identity)
                {
                    photos[performerId] = (imageUrl, BuildReferenceProfileUrl(pack.Manifest.SourceEndpoint, identity.ExternalId));
                    break;
                }
            }
        }
        if (photos.Count == 0)
            return results;

        return results.ToDictionary(
            static pair => pair.Key,
            pair => (IReadOnlyList<FaceSuggestionDto>)pair.Value.Select(s =>
                s.CoverImageUrl is null && ResolveLocalPerformerId(s) is int id && photos.TryGetValue(id, out var photo)
                    ? s with { CoverImageUrl = photo.ImageUrl, ExternalUrl = s.ExternalUrl ?? photo.ProfileUrl }
                    : s).ToList());
    }

    private static List<FaceSuggestionDto> MergeAndRankSuggestions(IEnumerable<FaceSuggestionDto> local, IEnumerable<FaceSuggestionDto> reference)
        => local.Concat(reference)
            .GroupBy(GetSuggestionKey, StringComparer.OrdinalIgnoreCase)
            .Select(static g =>
            {
                var best = g.OrderByDescending(static s => s.Confidence).ThenByDescending(static s => s.Evidence.Count).ThenBy(static s => s.PerformerName).First();
                // A local match can outrank the reference match of the same performer; keep the reference
                // photo and profile link so a performer without an image still shows one.
                var reference = g.FirstOrDefault(static s => s.ExternalUrl is not null);
                return reference is null || ReferenceEquals(reference, best) ? best : best with
                {
                    CoverImageUrl = best.CoverImageUrl ?? reference.CoverImageUrl,
                    ExternalUrl = best.ExternalUrl ?? reference.ExternalUrl,
                };
            })
            .OrderByDescending(static s => s.Confidence).ThenByDescending(static s => s.Evidence.Count).ThenBy(static s => s.PerformerName)
            .ToList();

    private static FaceSuggestionDto ApplyVideoEvidenceBoost(FaceSuggestionDto suggestion, IReadOnlyDictionary<int, string[]> performerHostKeys, IReadOnlyDictionary<string, string[]> normalizedNameHostKeys, ISet<string> solePerformerHostKeys, int totalHostCount, int? exclusivePerformerId)
    {
        var localPerformerId = ResolveLocalPerformerId(suggestion);
        var normalizedName = NormalizeName(suggestion.PerformerName);
        var matchedHostKeys = localPerformerId.HasValue && performerHostKeys.TryGetValue(localPerformerId.Value, out var localHostKeys)
            ? localHostKeys
            : normalizedNameHostKeys.GetValueOrDefault(normalizedName) ?? [];

        if (matchedHostKeys.Length == 0) return suggestion;

        var soleHostKeys = matchedHostKeys.Where(solePerformerHostKeys.Contains).ToArray();
        var fullCoverage = totalHostCount > 0 && matchedHostKeys.Length == totalHostCount;
        var boost = MathF.Min(6f, matchedHostKeys.Length * 2f);
        if (soleHostKeys.Length > 0) boost += MathF.Min(4f, soleHostKeys.Length * 2f);
        if (fullCoverage) boost += 4f;
        if (totalHostCount > 1 && exclusivePerformerId.HasValue && localPerformerId == exclusivePerformerId.Value) boost += 3f;

        var hostSummary = matchedHostKeys.Length == 1 ? "already tagged on 1 video or image with this face" : $"already tagged on {matchedHostKeys.Length} videos or images with this face";
        var fullCoverageSummary = fullCoverage ? "; tagged on every video and image with this face" : string.Empty;
        var soleSummary = soleHostKeys.Length > 0 ? (soleHostKeys.Length == 1 ? "; the only performer on 1 of them" : $"; the only performer on {soleHostKeys.Length} of them") : string.Empty;

        return suggestion with
        {
            // The file evidence is not part of the measured curves, so it may lift a match but never to certainty.
            Confidence = MathF.Min(99f, suggestion.Confidence + boost),
            Why = $"{suggestion.Why}; also {hostSummary}{fullCoverageSummary}{soleSummary}",
        };
    }

    private static FaceSuggestionDto BuildHostEvidenceSuggestion(HostPerformerEvidence performer, int matchedHostCount, int totalHostCount, int soleHostCount, double averagePerformerCountOnMatchedHosts, bool exclusive)
    {
        var coverageRatio = totalHostCount <= 0 ? 0f : matchedHostCount / (float)totalHostCount;
        var soleRatio = matchedHostCount <= 0 ? 0f : soleHostCount / (float)matchedHostCount;
        var repeatedHostBonus = MathF.Min(20f, Math.Max(0, matchedHostCount - 1) * 6f);
        var coverageBonus = totalHostCount > 1 ? coverageRatio * 8f : 0f;
        var soleConsistencyBonus = totalHostCount > 1 ? soleRatio * 6f : 0f;
        var confidence = ComputeHostEvidenceBaseConfidence(averagePerformerCountOnMatchedHosts) + repeatedHostBonus + coverageBonus + soleConsistencyBonus + (exclusive && totalHostCount > 1 ? 4f : 0f);
        confidence = MathF.Round(MathF.Min(72f, confidence), 1);
        var hostSummary = matchedHostCount == 1 ? "1 video or image" : $"{matchedHostCount} videos or images";
        var coverageSummary = totalHostCount > matchedHostCount ? $" of the {totalHostCount} that contain this face" : totalHostCount == 1 ? string.Empty : " that contain this face";
        var why = $"Already tagged on {hostSummary}{coverageSummary} where this face appears";
        if (soleHostCount > 0) why += soleHostCount == 1 ? "; the only performer on 1 of them" : $"; the only performer on {soleHostCount} of them";
        if (exclusive) why += "; every video and image with this face points to this performer";

        return new FaceSuggestionDto(performer.PerformerId, performer.PerformerName,
            BuildPerformerCoverUrl(performer.PerformerId, performer.PerformerUpdatedAt, performer.PerformerHasImage),
            confidence, why, [],
            LocalPerformerId: performer.PerformerId,
            LocalPerformerHasImage: performer.PerformerHasImage,
            LocalPerformerIsLocalOnly: performer.PerformerIsLocalOnly);
    }

    private static float ComputeHostEvidenceBaseConfidence(double averagePerformerCount)
        => averagePerformerCount <= 1.25 ? 40f : averagePerformerCount <= 2.25 ? 30f : averagePerformerCount >= 4.0 ? 20f : 25f;

    private static int? ResolveLocalPerformerId(FaceSuggestionDto suggestion)
        => suggestion.LocalPerformerId ?? (suggestion.PerformerId > 0 ? suggestion.PerformerId : null);

    private static FaceSuggestionDto BuildLocalSuggestion(int performerId, string performerName, IEnumerable<CandidateFaceMatch> matches)
    {
        var groupedMatches = matches.ToArray();
        var bestPerFace = groupedMatches.GroupBy(static m => m.FaceId)
            .Select(static g => g.OrderByDescending(static m => m.Similarity).First())
            .OrderByDescending(static m => m.Similarity).ToArray();
        var evidence = bestPerFace.Take(EvidencePerSuggestion)
            .Select(static m => new FaceSuggestionEvidenceDto(m.FaceId, BuildFaceCoverUrl(m.FaceId, m.FaceUpdatedAt, m.FaceHasCoverImage) ?? BuildThumbnailUrl(m.Detection), m.Similarity))
            .ToArray();
        var topSimilarity = bestPerFace.Max(static m => m.Similarity);
        var meanSimilarity = bestPerFace.Take(Math.Min(3, bestPerFace.Length)).Average(static m => m.Similarity);
        var uniqueFaceCount = bestPerFace.Length;
        var observationCount = groupedMatches.Length;
        var confidence = ComputeConfidence(topSimilarity, meanSimilarity, uniqueFaceCount, observationCount);
        var why = BuildWhy(uniqueFaceCount, observationCount, topSimilarity, meanSimilarity);
        return new FaceSuggestionDto(performerId, performerName,
            BuildPerformerCoverUrl(performerId, groupedMatches[0].PerformerUpdatedAt, groupedMatches[0].PerformerHasImage),
            confidence, why, evidence,
            LocalPerformerId: performerId,
            LocalPerformerHasImage: groupedMatches[0].PerformerHasImage,
            LocalPerformerIsLocalOnly: groupedMatches[0].PerformerIsLocalOnly);
    }

    private static FaceSuggestionDto BuildReferenceSuggestion(IReadOnlyList<RawReferenceMatch> matches, AiFaceReferencePerformerMatch? performerMatch, int supportingPackCount)
    {
        var ordered = matches.OrderByDescending(static m => m.Similarity).ToArray();
        var top = ordered[0];
        var identity = top.Identity;
        var manifest = top.Pack!.Manifest;
        var topSimilarity = ordered[0].Similarity;
        var meanSimilarity = ordered.Take(Math.Min(3, ordered.Length)).Average(static m => m.Similarity);
        var confidence = ComputeReferenceConfidence(topSimilarity, meanSimilarity, ordered.Length);
        // Independent packs from different sites agreeing on the same performer is the strongest signal
        // available, so boost when more than one pack corroborates. The measured curve already includes it.
        if (supportingPackCount > 1)
            confidence = MathF.Min(100f, confidence + MathF.Min(12f, (supportingPackCount - 1) * 8f));
        confidence = Calibrate(confidence, ReferenceCalibration);

        var photoSummary = ordered.Length == 1 ? "1 reference photo" : $"{ordered.Length} reference photos";
        var sourceDisplay = BuildSourceDisplay(manifest.SourceEndpoint);
        var packSummary = supportingPackCount > 1 ? $"; confirmed by {supportingPackCount} reference sources" : string.Empty;
        var why = performerMatch is null
            ? $"Found in {sourceDisplay}; {Math.Round(topSimilarity * 100)}% best and {Math.Round(meanSimilarity * 100)}% average visual similarity across {photoSummary}{packSummary}"
            : $"Matches an existing performer from {sourceDisplay}; {Math.Round(topSimilarity * 100)}% best and {Math.Round(meanSimilarity * 100)}% average visual similarity across {photoSummary}{packSummary}";
        return new FaceSuggestionDto(
            performerMatch?.PerformerId ?? AiFaceReferenceSuggestionIds.FromIdentity(top.PackIndex, identity.Ordinal),
            performerMatch?.PerformerName ?? identity.DisplayName,
            performerMatch is null ? identity.ImageUrl : BuildPerformerCoverUrl(performerMatch.PerformerId, performerMatch.PerformerUpdatedAt, performerMatch.LocalPerformerHasImage) ?? identity.ImageUrl,
            confidence, why, [],
            LocalPerformerId: performerMatch?.PerformerId,
            ExternalUrl: BuildReferenceProfileUrl(manifest.SourceEndpoint, identity.ExternalId),
            LocalPerformerHasImage: performerMatch?.LocalPerformerHasImage ?? false,
            LocalPerformerIsLocalOnly: performerMatch?.LocalPerformerIsLocalOnly ?? false,
            // The originating server endpoint + this server's id, so accepting a match that resolved to an
            // existing local performer can still record the remote id (and scrape) on the host side.
            ReferenceEndpoint: manifest.SourceEndpoint,
            ReferenceExternalId: identity.ExternalId);
    }

    // The confidence shown is the share of suggestions at that score that were right, measured on a real
    // library. The raw scores below rank well but were on different scales per source: a local match scoring 51
    // was right 98% of the time and one scoring 45 only 47%, while a reference match was right about 80% of the
    // time anywhere from 49 to 62. Each raw score is mapped through its source's measured curve.
    //
    // Local: half of each performer's faces linked, the other half and every face of a never-linked performer
    // queried (534 + 1,182 faces; any suggestion for the latter is wrong). Reference: the three packs against every
    // labelled face; a suggestion counted as right only when its StashDB/FansDB id is one the performer has, so
    // faces of performers with no id count every suggestion as wrong. That understates the curve rather than
    // overstating it. The curves never reach 100: nothing measured was certain.
    internal static readonly (float Raw, float Right)[] LocalCalibration =
    [
        (30f, 1f), (35f, 3f), (38f, 6f), (39f, 10f), (40f, 15f), (42f, 30f), (43.5f, 46f), (45.5f, 82f),
        (47f, 87f), (49.5f, 97f), (54f, 98.6f), (100f, 99f),
    ];

    internal static readonly (float Raw, float Right)[] ReferenceCalibration =
    [
        (35f, 10f), (40f, 40f), (42f, 52f), (45f, 72f), (50f, 78f), (55f, 81f), (63f, 82f), (67f, 84f),
        (70f, 89f), (72f, 92f), (75f, 95f), (82f, 97f), (100f, 98f),
    ];

    internal static float Calibrate(float raw, (float Raw, float Right)[] curve)
    {
        if (raw <= curve[0].Raw)
            return MathF.Round(curve[0].Right * Math.Max(0f, raw) / curve[0].Raw, 1);
        for (var index = 1; index < curve.Length; index++)
        {
            if (raw <= curve[index].Raw)
            {
                var (lowRaw, lowRight) = curve[index - 1];
                var (highRaw, highRight) = curve[index];
                return MathF.Round(lowRight + ((raw - lowRaw) / (highRaw - lowRaw) * (highRight - lowRight)), 1);
            }
        }

        return curve[^1].Right;
    }

    private static float ComputeConfidence(float topSimilarity, double meanSimilarity, int uniqueFaceCount, int observationCount)
    {
        var faceCountWeight = Math.Min(1.0, uniqueFaceCount / 3.0);
        var observationWeight = Math.Min(1.0, observationCount / 6.0);
        var raw = Math.Clamp((topSimilarity * 0.5f) + ((float)meanSimilarity * 0.35f) + ((float)faceCountWeight * 0.1f) + ((float)observationWeight * 0.05f), 0f, 1f) * 100f;
        return Calibrate(raw, LocalCalibration);
    }

    private static float ComputeReferenceConfidence(float topSimilarity, double meanSimilarity, int observationCount)
    {
        var observationWeight = Math.Min(1.0, observationCount / 4.0);
        return Math.Clamp((topSimilarity * 0.65f) + ((float)meanSimilarity * 0.3f) + ((float)observationWeight * 0.05f), 0f, 1f) * 100f;
    }

    private static string BuildWhy(int uniqueFaceCount, int observationCount, float topSimilarity, double meanSimilarity)
    {
        var faceSummary = uniqueFaceCount == 1 ? "1 of this performer's saved faces" : $"{uniqueFaceCount} of this performer's saved faces";
        var observationSummary = observationCount == 1 ? "1 comparison" : $"{observationCount} comparisons";
        return $"Looks like {faceSummary}; {Math.Round(topSimilarity * 100)}% best and {Math.Round(meanSimilarity * 100)}% average visual similarity across {observationSummary}";
    }

    // A short, human-readable form of the reference source's URL for evidence text — e.g.
    // "https://stashdb.org" rather than the opaque internal pack id. Strips the GraphQL suffix so the
    // displayed value is the site a user would recognise.
    private static string BuildSourceDisplay(string? sourceEndpoint)
    {
        if (string.IsNullOrWhiteSpace(sourceEndpoint)) return "a reference database";
        var url = sourceEndpoint.Trim().TrimEnd('/');
        if (url.EndsWith("/graphql", StringComparison.OrdinalIgnoreCase)) url = url[..^"/graphql".Length];
        return url;
    }

    private static string? BuildReferenceProfileUrl(string? sourceEndpoint, string externalId)
    {
        if (string.IsNullOrWhiteSpace(sourceEndpoint) || string.IsNullOrWhiteSpace(externalId)) return null;
        var baseUrl = sourceEndpoint.Trim().TrimEnd('/');
        if (baseUrl.EndsWith("/graphql", StringComparison.OrdinalIgnoreCase)) baseUrl = baseUrl[..^"/graphql".Length];
        return $"{baseUrl}/performers/{Uri.EscapeDataString(externalId)}";
    }

    private static string NormalizeName(string? value) => string.IsNullOrWhiteSpace(value) ? string.Empty : value.Trim().ToUpperInvariant();
    private static float ClampSimilarity(float similarity) => Math.Clamp(similarity, 0f, 1f);

    private static string? BuildPerformerCoverUrl(int performerId, DateTime? updatedAt, bool hasImage)
        => hasImage && updatedAt.HasValue ? $"/api/performers/{performerId}/image?max=640&v={Uri.EscapeDataString(updatedAt.Value.ToString("o"))}" : null;

    private static string? BuildThumbnailUrl(Detection? detection)
        => detection is null ? null : $"/api/stream/detection/{detection.Id}/crop?max=320";

    private static string? BuildFaceCoverUrl(int faceId, DateTime? updatedAt, bool hasCoverImage)
        => hasCoverImage && updatedAt.HasValue ? $"/api/faces/{faceId}/image?max=640&v={Uri.EscapeDataString(updatedAt.Value.ToString("o"))}" : null;

    // A replacement archive gets a different immutable pack instance, even with the same pack ID.
    // Only cache raw hits. Rejections, performer resolution and conflict ranking stay request-specific.
    private static readonly ConditionalWeakTable<SaieReferencePack, MemoryCache> ReferenceNeighbors = new();

    internal static IReadOnlyList<RawReferenceMatch> FindNearestReferenceMatches(float[] sourceVector, SaieReferencePack pack, int candidateCount)
    {
        var cache = ReferenceNeighbors.GetValue(pack, static _ => new MemoryCache(new MemoryCacheOptions { SizeLimit = 8192 }));
        var hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(sourceVector.AsSpan())));
        return cache.GetOrCreate((hash, candidateCount), entry =>
        {
            entry.Size = 1;
            return ScanReferencePack(sourceVector, pack, candidateCount);
        })!;
    }

    private static IReadOnlyList<RawReferenceMatch> ScanReferencePack(float[] sourceVector, SaieReferencePack pack, int candidateCount)
    {
        if (candidateCount <= 0) return [];
        var sourceNorm = SaieReferencePack.Norm(sourceVector);
        if (sourceNorm <= 0f) return [];
        var best = new List<RawReferenceMatch>(candidateCount);
        for (var ordinal = 0; ordinal < pack.Identities.Count; ordinal++)
        {
            var similarity = pack.CosineSimilarityTo(ordinal, sourceVector, sourceNorm);
            if (similarity <= 0f) continue;
            if (best.Count == candidateCount && similarity <= best[0].Similarity) continue;
            var match = new RawReferenceMatch(pack.Identities[ordinal], similarity);
            if (best.Count < candidateCount) { best.Add(match); best.Sort(static (l, r) => l.Similarity.CompareTo(r.Similarity)); continue; }
            best[0] = match;
            best.Sort(static (l, r) => l.Similarity.CompareTo(r.Similarity));
        }
        return best.OrderByDescending(static m => m.Similarity).ToArray();
    }

    private static string GetSuggestionKey(FaceSuggestionDto suggestion) => $"performer:{suggestion.PerformerId}";

    private sealed record ReferenceScoreQuery(int FaceId, int PackIndex, SaieReferencePack Pack, float[] SourceVector);

    private sealed record RawFaceMatch(int FaceId, float Similarity);
    internal sealed record RawReferenceMatch(SaieReferenceIdentity Identity, float Similarity, int PackIndex = 0, SaieReferencePack? Pack = null);
    private sealed record CandidateFaceMatch(int FaceId, int PerformerId, string PerformerName, DateTime? PerformerUpdatedAt, bool PerformerHasImage, bool PerformerIsLocalOnly, DateTime? FaceUpdatedAt, bool FaceHasCoverImage, float Similarity, Detection? Detection);
    private sealed record HostPerformerEvidence(int PerformerId, string PerformerName, DateTime? PerformerUpdatedAt, bool PerformerHasImage, bool PerformerIsLocalOnly, string HostKey);
}
