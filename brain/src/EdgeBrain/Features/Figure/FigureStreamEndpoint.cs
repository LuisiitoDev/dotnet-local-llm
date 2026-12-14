using EdgeBrain.Agent;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Figure;

// Same request and same final JSON as /api/figure, as Server-Sent Events:
//   event: prompt  data: {"prompt":...,"figura":...,"centro":...,"radio":...,"vertices":...}
//   event: token   data: {"text":"<delta>"}              (zero or more, as llama-server streams them)
//   event: error   data: {"reason":"timeout"|"model_error"|"empty"|"too_long"}   (only on failure)
//   event: done    data: <same JSON as /api/figure>       (mensaje is null on failure)
public static class FigureStreamEndpoint
{
    public static IEndpointRouteBuilder MapFigureStream(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/api/figure/stream", HandleAsync);
        return endpoints;
    }

    private static async Task<IResult> HandleAsync(
        FigureRequest? request,
        AIAgent agent,
        HttpContext context,
        CancellationToken ct)
    {
        if (FigureEndpoint.Validate(request) is { } problem)
        {
            return problem;
        }

        var total = System.Diagnostics.Stopwatch.StartNew();
        var rules = System.Diagnostics.Stopwatch.StartNew();
        var figure = FigureRules.Describe(FigureRules.Measure(request!.Puntos!));
        var rulesMs = rules.Elapsed.TotalMilliseconds;
        var prompt = FigureEndpoint.BuildPrompt(figure);

        ServerSentEvents.Start(context);
        await ServerSentEvents.WriteAsync(context, "prompt", new
        {
            prompt,
            figura = figure.Figura,
            centro = figure.Centro,
            radio = figure.Radio,
            vertices = figure.Vertices,
        }, ct);

        var reply = await AgentStreaming.RunAsync(
            agent,
            prompt,
            text => ServerSentEvents.WriteAsync(context, "token", new { text }, ct),
            FigureEndpoint.MessageTimeout,
            ct);

        var error = reply.Error;
        string? mensaje = null;
        if (error is null)
        {
            if (reply.Text.Length == 0)
            {
                error = "empty";
            }
            else if (reply.Text.Length > FigureEndpoint.MaxMensajeLength)
            {
                error = "too_long";
            }
            else
            {
                mensaje = reply.Text;
            }
        }

        if (error is not null)
        {
            await ServerSentEvents.WriteAsync(context, "error", new { reason = error }, ct);
        }

        var done = figure with
        {
            Mensaje = mensaje,
            Prompt = prompt,
            Tiempos = new FigureTimings(rulesMs, reply.ElapsedMs, total.Elapsed.TotalMilliseconds),
        };
        await ServerSentEvents.WriteAsync(context, "done", done, ct);
        return Results.Empty;
    }
}
