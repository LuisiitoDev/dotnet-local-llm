using EdgeBrain.Agent;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.VisionAlert;

// Same request and same final JSON as /api/vision-alert, as Server-Sent Events:
//   event: prompt  data: {"prompt":...,"objeto":...,"confianza":...}
//   event: token   data: {"text":"<delta>"}                                  (zero or more)
//   event: error   data: {"reason":"timeout"|"model_error"|"empty"|"too_long"}   (only on failure)
//   event: done    data: <same JSON as /api/vision-alert>                    (alerta is null on failure)
public static class VisionAlertStreamEndpoint
{
    private static readonly TimeSpan AlertTimeout = TimeSpan.FromSeconds(6);

    public static IEndpointRouteBuilder MapVisionAlertStream(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/vision-alert/stream", HandleAsync);
        return endpoints;
    }

    private static async Task<IResult> HandleAsync(
        VisionAlertRequest? request,
        AIAgent agent,
        HttpContext context,
        CancellationToken ct)
    {
        if (VisionAlertEndpoint.Validate(request) is { } problem)
        {
            return problem;
        }

        var objeto = request!.Objeto!.Trim();
        var confianza = request.Confianza!.Value;
        var prompt = VisionAlertEndpoint.BuildPrompt(objeto, confianza);

        ServerSentEvents.Start(context);
        await ServerSentEvents.WriteAsync(context, "prompt", new { prompt, objeto, confianza }, ct);

        var reply = await AgentStreaming.RunAsync(
            agent,
            prompt,
            text => ServerSentEvents.WriteAsync(context, "token", new { text }, ct),
            AlertTimeout,
            ct);

        var error = reply.Error;
        if (error is null && reply.Text.Length == 0)
        {
            error = "empty";
        }
        else if (error is null && !VisionAlertEndpoint.IsValidAlerta(reply.Text))
        {
            error = "too_long";
        }

        var alerta = error is null ? reply.Text : null;
        if (error is not null)
        {
            await ServerSentEvents.WriteAsync(context, "error", new { reason = error }, ct);
        }

        await ServerSentEvents.WriteAsync(context, "done", new VisionAlertResponse(objeto, confianza, alerta), ct);
        return Results.Empty;
    }
}
