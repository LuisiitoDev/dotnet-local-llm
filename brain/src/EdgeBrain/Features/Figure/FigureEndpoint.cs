using System.Globalization;
using System.Text.Json;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Figure;

public sealed record FigureRequest(double[][]? Puntos, double Ancho, double Alto);

public sealed record FigureResponse(string Figura, double[]? Centro, double? Radio, double[][]? Vertices);

internal sealed record ModelFigure(string? Figura, double[]? Centro, double? Radio, double[][]? Vertices);

public static class FigureEndpoint
{
    private const int MaxInputPoints = 5000;
    private const int MaxModelPoints = 30;

    private static readonly string[] Shapes = ["circulo", "cuadrado", "rectangulo", "triangulo", "linea", "desconocida"];
    private static readonly JsonSerializerOptions ParseOptions = new() { PropertyNameCaseInsensitive = true };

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

        if (!(request!.Ancho > 0 && double.IsFinite(request.Ancho) && request.Alto > 0 && double.IsFinite(request.Alto)))
        {
            return TypedResults.Problem("Ancho and alto must be positive numbers.", statusCode: StatusCodes.Status400BadRequest);
        }

        var prompt = BuildPrompt(Reduce(points, MaxModelPoints), request.Ancho, request.Alto);

        try
        {
            var response = await agent.RunAsync(prompt, cancellationToken: ct);
            return TypedResults.Ok(ParseReply(response.Text));
        }
        catch (Exception ex) when (IsModelFailure(ex, ct))
        {
            // The exception text can carry model server output: it is neither returned nor logged.
            return TypedResults.Problem("The model did not answer.", statusCode: StatusCodes.Status502BadGateway);
        }
    }

    internal static double[][] Reduce(double[][] points, int max)
    {
        if (points.Length <= max)
        {
            return points;
        }

        var step = (double)points.Length / max;
        return Enumerable.Range(0, max).Select(i => points[(int)(i * step)]).ToArray();
    }

    internal static string BuildPrompt(double[][] points, double ancho, double alto) =>
        $"Canvas {ancho.ToString(CultureInfo.InvariantCulture)} x {alto.ToString(CultureInfo.InvariantCulture)}. " +
        $"Points: {JsonSerializer.Serialize(points)}. " +
        "Identify the 2D shape formed by these points. Use \"cuadrado\" for a four-sided shape with equal sides, \"rectangulo\" for other four-sided shapes. Reply with ONLY one JSON object, no markdown, with keys: " +
        "\"figura\" (one of: circulo, cuadrado, rectangulo, triangulo, linea, desconocida), " +
        "\"centro\" ([x,y] or null), \"radio\" (number or null, circles only), " +
        "\"vertices\" ([[x,y],...] or null, polygons only).";

    // The model reply is untrusted: anything that does not fit the contract becomes null or "desconocida".
    internal static FigureResponse ParseReply(string text)
    {
        var unknown = new FigureResponse("desconocida", null, null, null);
        var start = text.IndexOf('{', StringComparison.Ordinal);
        var end = text.LastIndexOf('}');
        if (start < 0 || end <= start)
        {
            return unknown;
        }

        ModelFigure? model;
        try
        {
            model = JsonSerializer.Deserialize<ModelFigure>(text[start..(end + 1)], ParseOptions);
        }
        catch (JsonException)
        {
            return unknown;
        }

        if (model?.Figura is not { } figura || !Shapes.Contains(figura))
        {
            return unknown;
        }

        var centro = model.Centro is { Length: 2 } c && c.All(double.IsFinite) ? c : null;
        double? radio = model.Radio is { } r && double.IsFinite(r) && r > 0 ? r : null;
        var vertices = model.Vertices is { Length: >= 2 } v && v.All(IsFinitePair) ? v : null;
        return new FigureResponse(figura, centro, radio, vertices);
    }

    private static bool IsFinitePair(double[]? point) =>
        point is { Length: 2 } && point.All(double.IsFinite);

    private static bool IsModelFailure(Exception ex, CancellationToken ct) =>
        ex is HttpRequestException or System.ClientModel.ClientResultException or TimeoutException
        || (ex is OperationCanceledException && !ct.IsCancellationRequested);
}
