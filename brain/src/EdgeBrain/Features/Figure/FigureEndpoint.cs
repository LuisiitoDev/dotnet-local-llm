using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Figure;

public sealed record FigureRequest(double[][]? Puntos, double Ancho, double Alto);

public sealed record FigureTimings(
    [property: JsonPropertyName("reglas_ms")] double ReglasMs,
    [property: JsonPropertyName("gemma_ms")] double GemmaMs,
    [property: JsonPropertyName("total_ms")] double TotalMs);

public sealed record FigureResponse(
    string Figura,
    double[]? Centro,
    double? Radio,
    double[][]? Vertices,
    string? Mensaje = null,
    string? Prompt = null,
    FigureTimings? Tiempos = null);

public static class FigureEndpoint
{
    internal const int MaxInputPoints = 5000;
    internal const int MaxMensajeLength = 200;
    internal static readonly TimeSpan MessageTimeout = TimeSpan.FromSeconds(6);

    public static IEndpointRouteBuilder MapFigure(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/figure", HandleAsync);
        return endpoints;
    }

    // Shared by the plain and the streaming endpoint. Returns the 4xx problem, or null when the request is valid.
    internal static ProblemHttpResult? Validate(FigureRequest? request)
    {
        var points = request?.Puntos;
        if (points is null || points.Length < 2 || !points.All(IsFinitePair))
        {
            return TypedResults.Problem(
                "Puntos must be at least two [x,y] pairs of finite numbers.",
                statusCode: StatusCodes.Status400BadRequest);
        }

        if (points.Length > MaxInputPoints)
        {
            return TypedResults.Problem(
                $"Puntos has more than {MaxInputPoints} points.",
                statusCode: StatusCodes.Status413PayloadTooLarge);
        }

        if (request is null || !(request.Ancho > 0 && double.IsFinite(request.Ancho) && request.Alto > 0 && double.IsFinite(request.Alto)))
        {
            return TypedResults.Problem("Ancho and alto must be positive numbers.", statusCode: StatusCodes.Status400BadRequest);
        }

        return null;
    }

    private static async Task<Results<Ok<FigureResponse>, ProblemHttpResult>> HandleAsync(
        FigureRequest? request,
        AIAgent agent,
        CancellationToken ct)
    {
        if (Validate(request) is { } problem)
        {
            return problem;
        }

        var total = Stopwatch.StartNew();
        var rules = Stopwatch.StartNew();
        var figure = FigureRules.Describe(FigureRules.Measure(request!.Puntos!));
        var rulesMs = rules.Elapsed.TotalMilliseconds;

        var prompt = BuildPrompt(figure);
        var (mensaje, gemmaMs) = await DescribeAsync(agent, prompt, ct);

        return TypedResults.Ok(figure with
        {
            Mensaje = mensaje,
            Prompt = prompt,
            Tiempos = new FigureTimings(rulesMs, gemmaMs, total.Elapsed.TotalMilliseconds),
        });
    }

    // The sentence is optional: if the model fails or is slow, the shape is still returned with mensaje null.
    internal static async Task<(string? Mensaje, double ElapsedMs)> DescribeAsync(AIAgent agent, string prompt, CancellationToken ct)
    {
        var clock = Stopwatch.StartNew();
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(MessageTimeout);
        try
        {
            var response = await agent.RunAsync(prompt, cancellationToken: timeout.Token);
            var text = response.Text?.Trim();
            var mensaje = string.IsNullOrWhiteSpace(text) || text.Length > MaxMensajeLength ? null : text;
            return (mensaje, clock.Elapsed.TotalMilliseconds);
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !ct.IsCancellationRequested)
        {
            // Model output and exception text are neither returned nor logged.
            return (null, clock.Elapsed.TotalMilliseconds);
        }
    }

    internal static string BuildPrompt(FigureResponse figure) =>
        "Write ONE short sentence in English (max 15 words) describing this detected shape. " +
        "No lists, no quotes, do not explain the process. Data: " +
        JsonSerializer.Serialize(new { figura = figure.Figura, centro = figure.Centro, radio = figure.Radio, vertices = figure.Vertices }) +
        ". Style example: I see a circle with a radius of about 100.";

    private static bool IsFinitePair(double[]? point) =>
        point is { Length: 2 } && point.All(double.IsFinite);
}
