using System.Text.Json;
using EdgeBrain.Agent;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.VisionAlert;

public sealed record VisionAlertRequest(string? Objeto, double? Confianza);

public sealed record VisionAlertResponse(string Objeto, double Confianza, string? Alerta = null);

public static class VisionAlertEndpoint
{
    private const int MaxObjectLength = 100;
    private const int MaxAlertaLength = 200;
    private static readonly TimeSpan AlertTimeout = TimeSpan.FromSeconds(6);

    public static IEndpointRouteBuilder MapVisionAlert(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/vision-alert", HandleAsync);
        return endpoints;
    }

    // Shared with the streaming endpoint: returns the 4xx problem, or null when the request is valid.
    internal static ProblemHttpResult? Validate(VisionAlertRequest? request)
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

        return null;
    }

    internal static string BuildPrompt(string objeto, double confianza) =>
        "Write ONE short alert sentence in English (max 15 words) about this detection. " +
        "No lists, no quotes, do not explain the process. Data: " +
        JsonSerializer.Serialize(new { objeto, confianza }) +
        ". Style example: Alert: a person detected with 87% confidence.";

    internal static bool IsValidAlerta(string text) => text.Length > 0 && text.Length <= MaxAlertaLength;

    private static async Task<Results<Ok<VisionAlertResponse>, ProblemHttpResult>> HandleAsync(
        VisionAlertRequest? request,
        AIAgent agent,
        CancellationToken ct)
    {
        if (Validate(request) is { } problem)
        {
            return problem;
        }

        var objeto = request!.Objeto!.Trim();
        var confianza = request.Confianza!.Value;
        var prompt = BuildPrompt(objeto, confianza);

        // The alert is optional: on failure or timeout it is null and the detection is still returned.
        var reply = await AgentStreaming.RunAsync(agent, prompt, _ => Task.CompletedTask, AlertTimeout, ct);
        var alerta = reply.Error is null && IsValidAlerta(reply.Text) ? reply.Text : null;
        return TypedResults.Ok(new VisionAlertResponse(objeto, confianza, alerta));
    }
}
