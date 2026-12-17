using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

using AI.Extensions.Abstractions;

namespace AI.Core;

public sealed class AiRunImagesRequest
{
    public List<string> Paths { get; init; } = [];

    public string? EntityType { get; init; }

    public int? EntityId { get; init; }

    public string? PresetId { get; init; }

    public List<string>? CapabilityIds { get; init; }

    public List<string>? ClaimIds { get; init; }

    public string? PipelineName { get; init; }

    public double? Threshold { get; init; }

    public bool? ReturnConfidence { get; init; }

    public List<string>? CategoriesToSkip { get; init; }

    public string? LoadPolicy { get; init; }

    public bool? DispatchResults { get; init; }

    public List<string>? ForceClaimIds { get; init; }
}

public sealed record AiRunImageTarget(string Path, string? EntityType, int? EntityId);

public sealed class AiRunVideoRequest
{
    public string Path { get; init; } = string.Empty;

    public string? EntityType { get; init; }

    public int? EntityId { get; init; }

    public string? PresetId { get; init; }

    public List<string>? CapabilityIds { get; init; }

    public List<string>? ClaimIds { get; init; }

    public string? PipelineName { get; init; }

    public double? FrameInterval { get; init; }

    public double? Threshold { get; init; }

    public bool? ReturnConfidence { get; init; }

    public bool VrVideo { get; init; }

    public List<string>? CategoriesToSkip { get; init; }

    public string? LoadPolicy { get; init; }

    public bool? DispatchResults { get; init; }

    public List<string>? ForceClaimIds { get; init; }

    /// <summary>
    /// The Cove file behind <see cref="Path"/>, set only by AI Core's own queue, which resolved it. Passed to planning
    /// contributors. Never read from a request body, and left out of the request an AI run records.
    /// </summary>
    [JsonIgnore]
    public int? FileId { get; init; }
}

public sealed class AiRunAudioRequest
{
    public List<string> Paths { get; init; } = [];

    public string? EntityType { get; init; }

    public int? EntityId { get; init; }

    public string? PresetId { get; init; }

    public List<string>? CapabilityIds { get; init; }

    public List<string>? ClaimIds { get; init; }

    public string? PipelineName { get; init; }

    public double? Threshold { get; init; }

    public string? LoadPolicy { get; init; }

    public bool? DispatchResults { get; init; }

    public List<string>? ForceClaimIds { get; init; }
}

public enum AiRunPlanDecision
{
    Skip = 1,
    Run = 2,
    Rerun = 3,
}

public sealed record AiRunPlanItem(
    string ClaimId,
    string ExtensionId,
    string Capability,
    string Scope,
    IReadOnlyList<string> DesiredModels,
    IReadOnlyList<string> ExecutionModels,
    AiRunPlanDecision Decision,
    IReadOnlyList<string> Reasons,
    bool Forced);

public sealed record AiRunResponse(
    string RunId,
    string MediaKind,
    IReadOnlyList<AiCapabilityClaim> Claims,
    JsonElement Analysis,
    IReadOnlyList<AiDispatchResult> DispatchResults,
    IReadOnlyList<AiRunPlanItem> Plan
);

public sealed record AiQueueRunRequest
{
    public string MediaKind { get; init; } = AiMediaKinds.Video;

    public string? EntityType { get; init; }

    public List<int> EntityIds { get; init; } = [];

    public List<string> Paths { get; init; } = [];

    public string? PresetId { get; init; }

    public List<string>? CapabilityIds { get; init; }

    public List<string>? ClaimIds { get; init; }

    public string? PipelineName { get; init; }

    public double? FrameInterval { get; init; }

    public double? Threshold { get; init; }

    public bool? ReturnConfidence { get; init; }

    public bool VrVideo { get; init; }

    public List<string>? CategoriesToSkip { get; init; }

    public string? LoadPolicy { get; init; }

    public bool? DispatchResults { get; init; }

    public List<string>? ForceClaimIds { get; init; }

    public AiQueueRunRequest Normalize()
    {
        var normalizedEntityType = NormalizeEntityType(EntityType);
        var inferredMediaKind = InferMediaKind(normalizedEntityType);
        var normalizedMediaKind = string.IsNullOrWhiteSpace(MediaKind)
            ? inferredMediaKind ?? AiMediaKinds.Video
            : MediaKind.Trim().ToLowerInvariant();

        if (normalizedMediaKind is not (AiMediaKinds.Image or AiMediaKinds.Video or AiMediaKinds.Audio))
        {
            throw new ArgumentException($"Unsupported media kind '{MediaKind}'.", nameof(MediaKind));
        }

        var normalizedIds = (EntityIds ?? [])
            .Where(static id => id > 0)
            .Distinct()
            .ToList();

        var normalizedPaths = (Paths ?? [])
            .Where(static path => !string.IsNullOrWhiteSpace(path))
            .Select(static path => path.Trim())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (normalizedIds.Count == 0 && normalizedPaths.Count == 0)
        {
            throw new ArgumentException("At least one path or entity id is required.", nameof(Paths));
        }

        if (normalizedIds.Count > 0 && normalizedEntityType is null)
        {
            throw new ArgumentException("EntityType is required when EntityIds are supplied.", nameof(EntityType));
        }

        if (normalizedEntityType == "image" && normalizedMediaKind != AiMediaKinds.Image)
        {
            throw new ArgumentException("Image selections can only be queued with media kind 'image'.", nameof(MediaKind));
        }

        if ((normalizedEntityType == "video") && normalizedMediaKind == AiMediaKinds.Image)
        {
            throw new ArgumentException("Video selections do not support media kind 'image'.", nameof(MediaKind));
        }

        var normalizedClaimIds = NormalizeStringList(ClaimIds);
        var normalizedCapabilityIds = NormalizeStringList(CapabilityIds)
            .Select(static id => id.ToLowerInvariant())
            .ToList();
        var normalizedForceClaimIds = NormalizeStringList(ForceClaimIds);
        var normalizedCategoriesToSkip = NormalizeStringList(CategoriesToSkip);

        return this with
        {
            MediaKind = normalizedMediaKind,
            EntityType = normalizedEntityType,
            EntityIds = normalizedIds,
            Paths = normalizedPaths,
            PresetId = string.IsNullOrWhiteSpace(PresetId) ? null : PresetId.Trim().ToLowerInvariant(),
            CapabilityIds = normalizedCapabilityIds.Count == 0 ? null : normalizedCapabilityIds,
            ClaimIds = normalizedClaimIds.Count == 0 ? null : normalizedClaimIds,
            PipelineName = string.IsNullOrWhiteSpace(PipelineName) ? null : PipelineName.Trim(),
            ForceClaimIds = normalizedForceClaimIds.Count == 0 ? null : normalizedForceClaimIds,
            CategoriesToSkip = normalizedCategoriesToSkip.Count == 0 ? null : normalizedCategoriesToSkip,
            LoadPolicy = string.IsNullOrWhiteSpace(LoadPolicy) ? null : LoadPolicy.Trim(),
        };
    }

    public static AiQueueRunRequest FromJobParameters(IReadOnlyDictionary<string, string>? parameters)
    {
        if (parameters is null || parameters.Count == 0)
        {
            throw new ArgumentException("AI job parameters are required.", nameof(parameters));
        }

        return new AiQueueRunRequest
        {
            MediaKind = GetValue(parameters, "mediaKind") ?? GetValue(parameters, "media_kind") ?? AiMediaKinds.Video,
            EntityType = GetValue(parameters, "entityType") ?? GetValue(parameters, "entity_type"),
            EntityIds = ParseIntList(GetValue(parameters, "entityIds") ?? GetValue(parameters, "entity_ids") ?? GetValue(parameters, "ids")),
            Paths = ParseDelimitedList(GetValue(parameters, "paths") ?? GetValue(parameters, "path")),
            PresetId = GetValue(parameters, "presetId") ?? GetValue(parameters, "preset_id"),
            CapabilityIds = ParseDelimitedList(GetValue(parameters, "capabilityIds") ?? GetValue(parameters, "capability_ids")),
            ClaimIds = ParseDelimitedList(GetValue(parameters, "claimIds") ?? GetValue(parameters, "claim_ids")),
            PipelineName = GetValue(parameters, "pipelineName") ?? GetValue(parameters, "pipeline_name"),
            ForceClaimIds = ParseDelimitedList(GetValue(parameters, "forceClaimIds") ?? GetValue(parameters, "force_claim_ids")),
            FrameInterval = ParseNullableDouble(GetValue(parameters, "frameInterval") ?? GetValue(parameters, "frame_interval")),
            Threshold = ParseNullableDouble(GetValue(parameters, "threshold")),
            ReturnConfidence = ParseNullableBool(GetValue(parameters, "returnConfidence") ?? GetValue(parameters, "return_confidence")),
            VrVideo = ParseNullableBool(GetValue(parameters, "vrVideo") ?? GetValue(parameters, "vr_video")) ?? false,
            CategoriesToSkip = ParseDelimitedList(GetValue(parameters, "categoriesToSkip") ?? GetValue(parameters, "categories_to_skip")),
            LoadPolicy = GetValue(parameters, "loadPolicy") ?? GetValue(parameters, "load_policy"),
            DispatchResults = ParseNullableBool(GetValue(parameters, "dispatchResults") ?? GetValue(parameters, "dispatch_results")),
        }.Normalize();
    }

    public static AiQueueRunRequest FromActionPayload(JsonElement payload)
    {
        if (payload.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("AI action payload must be a JSON object.", nameof(payload));
        }

        return new AiQueueRunRequest
        {
            MediaKind = ReadString(payload, "mediaKind", "media_kind")
                ?? InferMediaKind(NormalizeEntityType(ReadString(payload, "entityType", "entity_type", "pageType", "page_type")))
                ?? AiMediaKinds.Video,
            EntityType = ReadString(payload, "entityType", "entity_type", "pageType", "page_type"),
            EntityIds = ReadIntList(payload, "entityIds", "entity_ids", "selectedIds", "selected_ids", "ids", "entityId", "entity_id"),
            Paths = ReadStringList(payload, "paths", "path"),
            PresetId = ReadString(payload, "presetId", "preset_id"),
            CapabilityIds = ReadStringList(payload, "capabilityIds", "capability_ids"),
            ClaimIds = ReadStringList(payload, "claimIds", "claim_ids"),
            PipelineName = ReadString(payload, "pipelineName", "pipeline_name"),
            ForceClaimIds = ReadStringList(payload, "forceClaimIds", "force_claim_ids"),
            FrameInterval = ReadNullableDouble(payload, "frameInterval", "frame_interval"),
            Threshold = ReadNullableDouble(payload, "threshold"),
            ReturnConfidence = ReadNullableBool(payload, "returnConfidence", "return_confidence"),
            VrVideo = ReadNullableBool(payload, "vrVideo", "vr_video") ?? false,
            CategoriesToSkip = ReadStringList(payload, "categoriesToSkip", "categories_to_skip"),
            LoadPolicy = ReadString(payload, "loadPolicy", "load_policy"),
            DispatchResults = ReadNullableBool(payload, "dispatchResults", "dispatch_results"),
        }.Normalize();
    }

    private static string? GetValue(IReadOnlyDictionary<string, string> parameters, string key)
        => parameters.TryGetValue(key, out var value) ? value : null;

    private static List<string> NormalizeStringList(List<string>? values)
        => (values ?? [])
            .Where(static value => !string.IsNullOrWhiteSpace(value))
            .Select(static value => value.Trim())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();

    private static List<string> ParseDelimitedList(string? raw)
        => string.IsNullOrWhiteSpace(raw)
            ? []
            : raw.Split([',', '\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Where(static item => !string.IsNullOrWhiteSpace(item))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();

    private static List<int> ParseIntList(string? raw)
        => ParseDelimitedList(raw)
            .Select(static item => int.TryParse(item, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value) ? value : (int?)null)
            .Where(static value => value.HasValue && value.Value > 0)
            .Select(static value => value!.Value)
            .Distinct()
            .ToList();

    private static double? ParseNullableDouble(string? raw)
        => double.TryParse(raw, NumberStyles.Float | NumberStyles.AllowThousands, CultureInfo.InvariantCulture, out var value)
            ? value
            : null;

    private static bool? ParseNullableBool(string? raw)
        => bool.TryParse(raw, out var value)
            ? value
            : null;

    private static string? NormalizeEntityType(string? entityType)
    {
        var normalized = entityType?.Trim().ToLowerInvariant();
        return normalized switch
        {
            "video" or "videos" => "video",
            "image" or "images" => "image",
            null or "" => null,
            _ => normalized,
        };
    }

    private static string? InferMediaKind(string? entityType)
        => entityType switch
        {
            "image" => AiMediaKinds.Image,
            "video" => AiMediaKinds.Video,
            _ => null,
        };

    private static string? ReadString(JsonElement payload, params string[] propertyNames)
    {
        foreach (var propertyName in propertyNames)
        {
            if (!TryGetPropertyIgnoreCase(payload, propertyName, out var property))
            {
                continue;
            }

            if (property.ValueKind == JsonValueKind.String)
            {
                var value = property.GetString();
                if (!string.IsNullOrWhiteSpace(value))
                {
                    return value.Trim();
                }
            }

            if (property.ValueKind is JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False)
            {
                return property.ToString();
            }
        }

        return null;
    }

    private static List<string> ReadStringList(JsonElement payload, params string[] propertyNames)
    {
        foreach (var propertyName in propertyNames)
        {
            if (!TryGetPropertyIgnoreCase(payload, propertyName, out var property))
            {
                continue;
            }

            if (property.ValueKind == JsonValueKind.Array)
            {
                return property.EnumerateArray()
                    .Select(static item => item.ValueKind == JsonValueKind.String ? item.GetString() : item.ToString())
                    .Where(static item => !string.IsNullOrWhiteSpace(item))
                    .Select(static item => item!.Trim())
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .ToList();
            }

            if (property.ValueKind == JsonValueKind.String)
            {
                return ParseDelimitedList(property.GetString());
            }
        }

        return [];
    }

    private static List<int> ReadIntList(JsonElement payload, params string[] propertyNames)
    {
        foreach (var propertyName in propertyNames)
        {
            if (!TryGetPropertyIgnoreCase(payload, propertyName, out var property))
            {
                continue;
            }

            if (property.ValueKind == JsonValueKind.Array)
            {
                return property.EnumerateArray()
                    .Select(static item => item.ValueKind == JsonValueKind.Number && item.TryGetInt32(out var numericValue)
                        ? numericValue
                        : int.TryParse(item.ToString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedValue)
                            ? parsedValue
                            : (int?)null)
                    .Where(static value => value.HasValue && value.Value > 0)
                    .Select(static value => value!.Value)
                    .Distinct()
                    .ToList();
            }

            if (property.ValueKind is JsonValueKind.Number or JsonValueKind.String)
            {
                return ParseIntList(property.ToString());
            }
        }

        return [];
    }

    private static double? ReadNullableDouble(JsonElement payload, params string[] propertyNames)
    {
        foreach (var propertyName in propertyNames)
        {
            if (!TryGetPropertyIgnoreCase(payload, propertyName, out var property))
            {
                continue;
            }

            if (property.ValueKind == JsonValueKind.Number && property.TryGetDouble(out var numericValue))
            {
                return numericValue;
            }

            if (property.ValueKind == JsonValueKind.String)
            {
                return ParseNullableDouble(property.GetString());
            }
        }

        return null;
    }

    private static bool? ReadNullableBool(JsonElement payload, params string[] propertyNames)
    {
        foreach (var propertyName in propertyNames)
        {
            if (!TryGetPropertyIgnoreCase(payload, propertyName, out var property))
            {
                continue;
            }

            if (property.ValueKind == JsonValueKind.True)
            {
                return true;
            }

            if (property.ValueKind == JsonValueKind.False)
            {
                return false;
            }

            if (property.ValueKind == JsonValueKind.String)
            {
                return ParseNullableBool(property.GetString());
            }
        }

        return null;
    }

    private static bool TryGetPropertyIgnoreCase(JsonElement payload, string propertyName, out JsonElement property)
    {
        foreach (var candidate in payload.EnumerateObject())
        {
            if (string.Equals(candidate.Name, propertyName, StringComparison.OrdinalIgnoreCase))
            {
                property = candidate.Value;
                return true;
            }
        }

        property = default;
        return false;
    }
}

public sealed record AiResolvedRunTarget(
    string UnitId,
    string Label,
    string Path,
    int? EntityId = null,
    string? EntityType = null
)
{
    /// <summary>The Cove file behind <see cref="Path"/>, when the target was resolved from an entity.</summary>
    public int? FileId { get; init; }
}

public sealed record AiQueuedRunResponse(
    string JobId,
    string Description,
    int TargetCount,
    string MediaKind,
    IReadOnlyList<string> ClaimIds
);
