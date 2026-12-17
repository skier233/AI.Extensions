using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

using AI.Extensions.Abstractions;

namespace AI.Core;

public sealed record AiCoreConnectionSettings
{
    public const int DefaultRequestTimeoutSeconds = 900;

    public const int LegacyDefaultRequestTimeoutSeconds = 120;

    public const int DefaultModelCacheSeconds = 600;

    public string ServerBaseUrl { get; init; } = "http://127.0.0.1:8000";

    public string DefaultLoadPolicy { get; init; } = AiLoadPolicies.UseLoaded;

    public double? DefaultThreshold { get; init; }

    public int RequestTimeoutSeconds { get; init; } = DefaultRequestTimeoutSeconds;

    /// <summary>
    /// How long the model catalog/loaded listings are cached, in seconds, so batch runs don't
    /// re-fetch them for every item. Set to 0 to disable caching.
    /// </summary>
    public int ModelCacheSeconds { get; init; } = DefaultModelCacheSeconds;

    public int MaxInFlight { get; init; } = 2;

    public const int DefaultImageBatchSize = 288;

    /// <summary>
    /// How many images are sent to the AI server in a single analyze call. The server processes a batch
    /// far more efficiently than one request per image (internal concurrency), and one batch counts as a
    /// single "in flight" unit (≈ one video). Set to 1 to disable batching.
    /// </summary>
    public int ImageBatchSize { get; init; } = DefaultImageBatchSize;

    public bool DispatchResultsByDefault { get; init; } = true;

    public List<AiPathMapping> PathMappings { get; init; } = [];

    public List<AiCapabilityModelBinding> CapabilityModelBindings { get; init; } = [];

    public List<AiRunPreset> RunPresets { get; init; } = [];

    public List<AiCustomPipelineDefinition> CustomPipelines { get; init; } = [];

    public List<AiModelSupersessionRule> ModelSupersessions { get; init; } = [];

    public AiCoreConnectionSettings Normalize()
    {
        var trimmedBaseUrl = (ServerBaseUrl ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(trimmedBaseUrl))
        {
            throw new ArgumentException("ServerBaseUrl is required.", nameof(ServerBaseUrl));
        }

        if (!Uri.TryCreate(trimmedBaseUrl, UriKind.Absolute, out var baseUri) ||
            (baseUri.Scheme != Uri.UriSchemeHttp && baseUri.Scheme != Uri.UriSchemeHttps))
        {
            throw new ArgumentException("ServerBaseUrl must be an absolute HTTP or HTTPS URL.", nameof(ServerBaseUrl));
        }

        var normalizedLoadPolicy = string.IsNullOrWhiteSpace(DefaultLoadPolicy)
            ? AiLoadPolicies.UseLoaded
            : DefaultLoadPolicy.Trim();

        if (!AiLoadPolicies.All.Contains(normalizedLoadPolicy))
        {
            throw new ArgumentException(
                $"DefaultLoadPolicy must be one of: {string.Join(", ", AiLoadPolicies.All.OrderBy(static item => item))}.",
                nameof(DefaultLoadPolicy));
        }

        var normalizedMappings = (PathMappings ?? [])
            .Where(static mapping => !string.IsNullOrWhiteSpace(mapping.FromPrefix) && !string.IsNullOrWhiteSpace(mapping.ToPrefix))
            .Select(static mapping => mapping.Normalize())
            .DistinctBy(static mapping => mapping.FromPrefix, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var normalizedCapabilityBindings = (CapabilityModelBindings ?? [])
            .Where(static binding => !string.IsNullOrWhiteSpace(binding.CapabilityId)
                && !string.IsNullOrWhiteSpace(binding.SlotId)
                && !string.IsNullOrWhiteSpace(binding.Model))
            .Select(static binding => binding.Normalize())
            .DistinctBy(static binding => $"{binding.CapabilityId}\u001F{binding.SlotId}\u001F{binding.Scope ?? string.Empty}\u001F{binding.Category ?? string.Empty}", StringComparer.OrdinalIgnoreCase)
            .ToList();

        var normalizedRunPresets = (RunPresets ?? [])
            .Where(static preset => !string.IsNullOrWhiteSpace(preset.PresetId)
                && !string.IsNullOrWhiteSpace(preset.DisplayName))
            .Select(static preset => preset.Normalize())
            .DistinctBy(static preset => preset.PresetId, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var normalizedCustomPipelines = (CustomPipelines ?? [])
            .Where(static pipeline => !string.IsNullOrWhiteSpace(pipeline.PipelineName))
            .Select(static pipeline => pipeline.Normalize())
            .DistinctBy(static pipeline => pipeline.PipelineName, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var normalizedRequestTimeoutSeconds = RequestTimeoutSeconds switch
        {
            < 0 => 0,
            LegacyDefaultRequestTimeoutSeconds => DefaultRequestTimeoutSeconds,
            _ => RequestTimeoutSeconds,
        };

        var normalizedModelSupersessions = (ModelSupersessions ?? [])
            .Where(static rule => !string.IsNullOrWhiteSpace(rule.Capability)
                && !string.IsNullOrWhiteSpace(rule.Scope)
                && rule.Models is { Count: > 1 })
            .Select(static rule => rule.Normalize())
            .DistinctBy(static rule => $"{rule.Capability}\u001F{rule.Scope}\u001F{rule.Category ?? string.Empty}", StringComparer.OrdinalIgnoreCase)
            .ToList();

        return this with
        {
            ServerBaseUrl = baseUri.ToString().TrimEnd('/'),
            DefaultLoadPolicy = normalizedLoadPolicy,
            RequestTimeoutSeconds = normalizedRequestTimeoutSeconds,
            ModelCacheSeconds = Math.Max(0, ModelCacheSeconds),
            MaxInFlight = Math.Max(1, MaxInFlight),
            ImageBatchSize = Math.Clamp(ImageBatchSize, 1, 1000),
            PathMappings = normalizedMappings,
            CapabilityModelBindings = normalizedCapabilityBindings,
            RunPresets = normalizedRunPresets,
            CustomPipelines = normalizedCustomPipelines,
            ModelSupersessions = normalizedModelSupersessions,
        };
    }
}

public sealed record AiCapabilityModelBinding
{
    public string CapabilityId { get; init; } = string.Empty;

    public string SlotId { get; init; } = string.Empty;

    public string? Scope { get; init; }

    public string? Category { get; init; }

    public string Model { get; init; } = string.Empty;

    public AiCapabilityModelBinding Normalize()
        => this with
        {
            CapabilityId = (CapabilityId ?? string.Empty).Trim().ToLowerInvariant(),
            SlotId = (SlotId ?? string.Empty).Trim().ToLowerInvariant(),
            Scope = string.IsNullOrWhiteSpace(Scope) ? null : Scope.Trim().ToLowerInvariant(),
            Category = string.IsNullOrWhiteSpace(Category) ? null : Category.Trim(),
            Model = (Model ?? string.Empty).Trim(),
        };
}

public sealed record AiRunPreset
{
    public string PresetId { get; init; } = string.Empty;

    public string DisplayName { get; init; } = string.Empty;

    public List<string> CapabilityIds { get; init; } = [];

    public List<string> ClaimIds { get; init; } = [];

    public string? PipelineName { get; init; }

    public List<string>? CategoriesToSkip { get; init; }

    public string? LoadPolicy { get; init; }

    public AiRunPreset Normalize()
    {
        var normalizedLoadPolicy = string.IsNullOrWhiteSpace(LoadPolicy) ? null : LoadPolicy.Trim();
        if (normalizedLoadPolicy is not null && !AiLoadPolicies.All.Contains(normalizedLoadPolicy))
        {
            throw new ArgumentException($"Unsupported preset load policy '{normalizedLoadPolicy}'.", nameof(LoadPolicy));
        }

        return this with
        {
            PresetId = (PresetId ?? string.Empty).Trim().ToLowerInvariant(),
            DisplayName = (DisplayName ?? string.Empty).Trim(),
            CapabilityIds = AiCoreModelNormalization.NormalizeStringList(CapabilityIds).Select(static id => id.ToLowerInvariant()).ToList(),
            ClaimIds = AiCoreModelNormalization.NormalizeStringList(ClaimIds),
            PipelineName = string.IsNullOrWhiteSpace(PipelineName) ? null : PipelineName.Trim(),
            CategoriesToSkip = AiCoreModelNormalization.NormalizeStringList(CategoriesToSkip),
            LoadPolicy = normalizedLoadPolicy,
        };
    }
}

public sealed record AiCustomPipelineDefinition
{
    public string PipelineName { get; init; } = string.Empty;

    public string DisplayName { get; init; } = string.Empty;

    public string MediaKind { get; init; } = AiMediaKinds.Video;

    public string? CapabilityId { get; init; }

    public string? Description { get; init; }

    public List<string> CapabilityIds { get; init; } = [];

    public List<string> ClaimIds { get; init; } = [];

    public bool UseAllFullImageModels { get; init; }

    public List<string> FullImageModels { get; init; } = [];

    public List<string> DetectorModels { get; init; } = [];

    public Dictionary<string, List<string>> RegionModels { get; init; } = new(StringComparer.OrdinalIgnoreCase);

    public bool UseAllAudioModels { get; init; }

    public List<string> AudioModels { get; init; } = [];

    public AiCustomPipelineDefinition Normalize()
    {
        var normalizedName = (PipelineName ?? string.Empty).Trim();
        if (string.IsNullOrWhiteSpace(normalizedName))
        {
            throw new ArgumentException("PipelineName is required.", nameof(PipelineName));
        }

        if (!normalizedName.All(static ch => char.IsLetterOrDigit(ch) || ch is '_' or '-' or '.'))
        {
            throw new ArgumentException("PipelineName may only contain letters, digits, '.', '_' and '-'.", nameof(PipelineName));
        }

        var normalizedMediaKind = (MediaKind ?? string.Empty).Trim().ToLowerInvariant();
        if (normalizedMediaKind is not (AiMediaKinds.Image or AiMediaKinds.Video or AiMediaKinds.Audio))
        {
            throw new ArgumentException($"Unsupported custom pipeline media kind '{MediaKind}'.", nameof(MediaKind));
        }

        return this with
        {
            PipelineName = normalizedName,
            DisplayName = string.IsNullOrWhiteSpace(DisplayName) ? normalizedName : DisplayName.Trim(),
            MediaKind = normalizedMediaKind,
            CapabilityId = string.IsNullOrWhiteSpace(CapabilityId) ? $"custom.{normalizedName.ToLowerInvariant()}" : CapabilityId.Trim().ToLowerInvariant(),
            Description = string.IsNullOrWhiteSpace(Description) ? null : Description.Trim(),
            CapabilityIds = AiCoreModelNormalization.NormalizeStringList(CapabilityIds).Select(static id => id.ToLowerInvariant()).ToList(),
            ClaimIds = AiCoreModelNormalization.NormalizeStringList(ClaimIds),
            FullImageModels = AiCoreModelNormalization.NormalizeStringList(FullImageModels),
            DetectorModels = AiCoreModelNormalization.NormalizeStringList(DetectorModels),
            RegionModels = NormalizeRegionModels(RegionModels),
            AudioModels = AiCoreModelNormalization.NormalizeStringList(AudioModels),
        };
    }

    private static Dictionary<string, List<string>> NormalizeRegionModels(Dictionary<string, List<string>>? regionModels)
    {
        var normalized = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in regionModels ?? [])
        {
            if (string.IsNullOrWhiteSpace(entry.Key))
            {
                continue;
            }

            var modelNames = AiCoreModelNormalization.NormalizeStringList(entry.Value);
            if (modelNames.Count > 0)
            {
                normalized[entry.Key.Trim()] = modelNames;
            }
        }

        return normalized;
    }
}

public sealed class AiCustomPipelineSyncResponse
{
    public string PipelineName { get; init; } = string.Empty;

    public string MediaKind { get; init; } = string.Empty;

    public bool Reloaded { get; init; }

    public List<string> LoadedPipelines { get; init; } = [];
}

internal static class AiCoreModelNormalization
{
    public static List<string> NormalizeStringList(IEnumerable<string>? values)
        => (values ?? [])
            .Where(static value => !string.IsNullOrWhiteSpace(value))
            .Select(static value => value.Trim())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
}

public sealed record AiModelSupersessionRule
{
    public string Capability { get; init; } = string.Empty;

    public string Scope { get; init; } = string.Empty;

    public string? Category { get; init; }

    public List<string> Models { get; init; } = [];

    public AiModelSupersessionRule Normalize()
    {
        return this with
        {
            Capability = (Capability ?? string.Empty).Trim().ToLowerInvariant(),
            Scope = (Scope ?? string.Empty).Trim().ToLowerInvariant(),
            Category = string.IsNullOrWhiteSpace(Category) ? null : Category.Trim(),
            Models = (Models ?? [])
                .Where(static model => !string.IsNullOrWhiteSpace(model))
                .Select(static model => model.Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList(),
        };
    }
}

public sealed record AiPathMapping
{
    public string FromPrefix { get; init; } = string.Empty;

    public string ToPrefix { get; init; } = string.Empty;

    public AiPathMapping Normalize()
    {
        return this with
        {
            FromPrefix = NormalizePrefix(FromPrefix),
            ToPrefix = NormalizePrefix(ToPrefix),
        };
    }

    private static string NormalizePrefix(string prefix)
    {
        var trimmed = (prefix ?? string.Empty).Trim();
        if (trimmed.Length <= 1)
        {
            return trimmed;
        }

        return trimmed.TrimEnd('\\', '/');
    }
}

public sealed class AiModelCatalogEnvelope
{
    public List<AiModelCatalogEntry> Models { get; init; } = [];
}

public sealed class AiModelCatalogEntry
{
    public string ConfigName { get; init; } = string.Empty;

    public string Name { get; init; } = string.Empty;

    public int? Identifier { get; init; }

    [JsonConverter(typeof(FlexibleStringJsonConverter))]
    public string? Version { get; init; }

    public List<string> Categories { get; init; } = [];

    public string? Type { get; init; }

    public List<string> Capabilities { get; init; } = [];

    public List<string> SupportedScopes { get; init; } = [];

    public bool Active { get; init; }

    public bool Loaded { get; init; }

    public string? Info { get; init; }

    public int? ImageSize { get; init; }

    public bool ArtifactAvailable { get; init; } = true;

    public string? ArtifactPath { get; init; }

    public bool Incompatible { get; init; }

    public string? IncompatibilityReason { get; init; }
}

public sealed class FlexibleStringJsonConverter : JsonConverter<string?>
{
    public override string? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
        {
            return null;
        }

        using var document = JsonDocument.ParseValue(ref reader);
        return document.RootElement.ValueKind == JsonValueKind.Null
            ? null
            : document.RootElement.ToString();
    }

    public override void Write(Utf8JsonWriter writer, string? value, JsonSerializerOptions options)
    {
        if (value is null)
        {
            writer.WriteNullValue();
            return;
        }

        writer.WriteStringValue(value);
    }
}

public class AiModelSelectionRequest
{
    public List<string> Models { get; init; } = [];
}

public sealed class AnalyzeWantRequest
{
    public string? Capability { get; init; }

    public List<string>? Capabilities { get; init; }

    public string? Scope { get; init; }

    public List<string>? Scopes { get; init; }

    public List<string>? Models { get; init; }

    public string? FromDetection { get; init; }
}

public sealed class ImageAnalyzeRequest
{
    public List<string> Paths { get; init; } = [];

    public string? PipelineName { get; init; }

    public double? Threshold { get; init; }

    public bool ReturnConfidence { get; init; } = true;

    public List<string>? CategoriesToSkip { get; init; }

    public List<AnalyzeWantRequest>? Want { get; init; }

    public string LoadPolicy { get; init; } = AiLoadPolicies.UseLoaded;
}

public sealed class VideoAnalyzeRequest
{
    public string Path { get; init; } = string.Empty;

    public string? PipelineName { get; init; }

    public double? FrameInterval { get; init; }

    public double? Threshold { get; init; }

    public bool ReturnConfidence { get; init; } = true;

    public bool VrVideo { get; init; }

    public List<string>? CategoriesToSkip { get; init; }

    public List<AnalyzeWantRequest>? Want { get; init; }

    public string LoadPolicy { get; init; } = AiLoadPolicies.UseLoaded;
}

public sealed class AudioAnalyzeRequest
{
    public List<string> Paths { get; init; } = [];

    public string? PipelineName { get; init; }

    public double? Threshold { get; init; }

    public List<AnalyzeWantRequest>? Want { get; init; }

    public string LoadPolicy { get; init; } = AiLoadPolicies.UseLoaded;
}

public sealed class TextEncodeRequest
{
    public string Text { get; init; } = string.Empty;

    public string KindFamily { get; init; } = string.Empty;
}

public sealed class TextEncodeResponse
{
    public List<float> Vector { get; init; } = [];

    public int Dim { get; init; }

    public string? ModelKey { get; init; }
}
