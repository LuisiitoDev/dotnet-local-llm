using System.Text.Json;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Figure;

public sealed record FigureRequest(double[][]? Puntos, double Ancho, double Alto);

public sealed record FigureResponse(
    string Figura,
    double[]? Centro,
    double? Radio,
    double[][]? Vertices,
    string? Mensaje = null);

public static class FigureEndpoint
{
    private const int MaxInputPoints = 5000;
    private const int MaxMensajeLength = 200;
    private static readonly TimeSpan MessageTimeout = TimeSpan.FromSeconds(6);

    public static IEndpointRouteBuilder MapFigure(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/figure", HandleAsync);
        return endpoints;
    }

    private static async Task<Results<Ok<FigureResponse>, ProblemHttpResult>> HandleAsync(
        FigureRequest? request,
        AIAgent agent,
        CancellationToken ct)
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

        var figure = FigureRules.Describe(FigureRules.Measure(points));
        var mensaje = await DescribeAsync(agent, figure, ct);
        return TypedResults.Ok(figure with { Mensaje = mensaje });
    }

    // The sentence is optional: if the model fails or is slow, the shape is still returned with mensaje null.
    internal static async Task<string?> DescribeAsync(AIAgent agent, FigureResponse figure, CancellationToken ct)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(MessageTimeout);
        try
        {
            var response = await agent.RunAsync(BuildPrompt(figure), cancellationToken: timeout.Token);
            var text = response.Text?.Trim();
            return string.IsNullOrWhiteSpace(text) || text.Length > MaxMensajeLength ? null : text;
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !ct.IsCancellationRequested)
        {
            // Model output and exception text are neither returned nor logged.
            return null;
        }
    }

    internal static string BuildPrompt(FigureResponse figure) =>
        "Escribe UNA frase corta en español (máximo 15 palabras) que describa esta figura detectada. " +
        "Sin listas, sin comillas, sin explicar el proceso. Datos: " +
        JsonSerializer.Serialize(new { figura = figure.Figura, centro = figure.Centro, radio = figure.Radio, vertices = figure.Vertices }) +
        ". Ejemplo de estilo: Detecto un círculo de radio 100.";

    private static bool IsFinitePair(double[]? point) =>
        point is { Length: 2 } && point.All(double.IsFinite);
}
