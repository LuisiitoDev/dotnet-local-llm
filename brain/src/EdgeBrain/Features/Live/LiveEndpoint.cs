using System.Text.Json;
using EdgeBrain.Features.Figure;

namespace EdgeBrain.Features.Live;

public static class LiveEndpoint
{
    private static readonly JsonSerializerOptions EventOptions = new(JsonSerializerDefaults.Web);

    public static IEndpointRouteBuilder MapLive(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapGet("/", () => Results.Content(LivePage.Html, "text/html; charset=utf-8"));
        endpoints.MapGet("/api/live/events", StreamAsync);
        return endpoints;
    }

    // Server-Sent Events: the last events first, then each new /api/figure call as it happens.
    private static async Task StreamAsync(HttpContext context, FigureTelemetry telemetry, CancellationToken ct)
    {
        context.Response.ContentType = "text/event-stream";
        context.Response.Headers.CacheControl = "no-cache";

        var subscription = telemetry.Subscribe();
        try
        {
            foreach (var figureEvent in telemetry.Recent())
            {
                await WriteAsync(context, figureEvent, ct);
            }

            await foreach (var figureEvent in subscription.Reader.ReadAllAsync(ct))
            {
                await WriteAsync(context, figureEvent, ct);
            }
        }
        catch (OperationCanceledException)
        {
            // The browser closed the page.
        }
        finally
        {
            telemetry.Unsubscribe(subscription);
        }
    }

    private static async Task WriteAsync(HttpContext context, FigureEvent figureEvent, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(figureEvent, EventOptions);
        await context.Response.WriteAsync($"data: {json}\n\n", ct);
        await context.Response.Body.FlushAsync(ct);
    }
}
