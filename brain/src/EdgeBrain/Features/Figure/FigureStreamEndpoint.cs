using System.Diagnostics;
using System.Text;
using System.Text.Json;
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
    private static readonly JsonSerializerOptions EventOptions = new(JsonSerializerDefaults.Web);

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

        var total = Stopwatch.StartNew();
        var rules = Stopwatch.StartNew();
        var figure = FigureRules.Describe(FigureRules.Measure(request!.Puntos!));
        var rulesMs = rules.Elapsed.TotalMilliseconds;
        var prompt = FigureEndpoint.BuildPrompt(figure);

        context.Response.ContentType = "text/event-stream";
        context.Response.Headers.CacheControl = "no-cache";
        await WriteAsync(context, "prompt", new
        {
            prompt,
            figura = figure.Figura,
            centro = figure.Centro,
            radio = figure.Radio,
            vertices = figure.Vertices,
        }, ct);

        var clock = Stopwatch.StartNew();
        var reply = new StringBuilder();
        string? error = null;
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(FigureEndpoint.MessageTimeout);
        try
        {
            await foreach (var update in agent.RunStreamingAsync(prompt, cancellationToken: timeout.Token))
            {
                if (string.IsNullOrEmpty(update.Text))
                {
                    continue;
                }

                reply.Append(update.Text);
                await WriteAsync(context, "token", new { text = update.Text }, ct);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !ct.IsCancellationRequested)
        {
            // Model output and exception text are neither returned nor logged.
            error = ex is OperationCanceledException ? "timeout" : "model_error";
        }

        var text = reply.ToString().Trim();
        string? mensaje = null;
        if (error is null)
        {
            if (text.Length == 0)
            {
                error = "empty";
            }
            else if (text.Length > FigureEndpoint.MaxMensajeLength)
            {
                error = "too_long";
            }
            else
            {
                mensaje = text;
            }
        }

        if (error is not null)
        {
            await WriteAsync(context, "error", new { reason = error }, ct);
        }

        var done = figure with
        {
            Mensaje = mensaje,
            Prompt = prompt,
            Tiempos = new FigureTimings(rulesMs, clock.Elapsed.TotalMilliseconds, total.Elapsed.TotalMilliseconds),
        };
        await WriteAsync(context, "done", done, ct);
        return Results.Empty;
    }

    private static async Task WriteAsync(HttpContext context, string name, object data, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(data, EventOptions);
        await context.Response.WriteAsync($"event: {name}\ndata: {json}\n\n", ct);
        await context.Response.Body.FlushAsync(ct);
    }
}
