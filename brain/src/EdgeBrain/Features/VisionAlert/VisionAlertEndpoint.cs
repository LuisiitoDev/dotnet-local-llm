using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.VisionAlert;

public sealed record VisionAlertRequest(string? Objeto, double? Confianza);

public sealed record VisionAlertResponse(string Objeto, double Confianza);

public static class VisionAlertEndpoint
{
    private const int MaxObjectLength = 100;

    public static IEndpointRouteBuilder MapVisionAlert(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/vision-alert", Handle);
        return endpoints;
    }

    private static Results<Ok<VisionAlertResponse>, ProblemHttpResult> Handle(VisionAlertRequest? request)
    {
        var objeto = request?.Objeto?.Trim();
        if (string.IsNullOrEmpty(objeto) || objeto.Length > MaxObjectLength)
        {
            return TypedResults.Problem(
                $"Objeto is required and must be at most {MaxObjectLength} characters.",
                statusCode: StatusCodes.Status400BadRequest);
        }

        if (request?.Confianza is not { } confianza || !double.IsFinite(confianza) || confianza < 0 || confianza > 1)
        {
            return TypedResults.Problem("Confianza must be a number from 0 to 1.", statusCode: StatusCodes.Status400BadRequest);
        }

        return TypedResults.Ok(new VisionAlertResponse(objeto, confianza));
    }
}
