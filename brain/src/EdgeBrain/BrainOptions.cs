using System.ComponentModel.DataAnnotations;
using System.Text.RegularExpressions;

namespace EdgeBrain;

public sealed record BrainOptions
{
    public const string SectionName = "Brain";

    [Required(AllowEmptyStrings = false)]
    public string LlamaServerExe { get; init; } = string.Empty;

    [Required(AllowEmptyStrings = false)]
    public string ModelPath { get; init; } = string.Empty;

    [Required(AllowEmptyStrings = false)]
    public string LlamaHost { get; init; } = string.Empty;

    [Range(1, 65535)]
    public int LlamaPort { get; init; }

    [Range(512, int.MaxValue)]
    public int CtxSize { get; init; }

    [Range(0, 999)]
    public int GpuLayers { get; init; }

    [Required(AllowEmptyStrings = false)]
    public string BrainUrl { get; init; } = string.Empty;

    [Range(0.0, 2.0)]
    public double Temperature { get; init; }

    [Range(1, 600)]
    public int RequestTimeoutSeconds { get; init; }

    private static readonly Regex ExplicitPort = new(@"^http://(\[[^\]]+\]|[^/:\s]+):(\d{1,5})(/|$)", RegexOptions.CultureInvariant);

    public static bool IsValidBrainUrl(string? url)
    {
        if (string.IsNullOrWhiteSpace(url) || !Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme != Uri.UriSchemeHttp)
        {
            return false;
        }

        var match = ExplicitPort.Match(url);
        return match.Success && int.TryParse(match.Groups[2].Value, out var port) && port is >= 1 and <= 65535;
    }
}
