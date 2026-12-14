using System.Text.Json;
using Microsoft.AspNetCore.Http;

namespace EdgeBrain.Agent;

// Writes Server-Sent Events: "event: <name>" and one "data: <json>" line per event.
public static class ServerSentEvents
{
    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web);

    public static void Start(HttpContext context)
    {
        context.Response.ContentType = "text/event-stream";
        context.Response.Headers.CacheControl = "no-cache";
    }

    public static async Task WriteAsync(HttpContext context, string name, object data, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(data, Options);
        await context.Response.WriteAsync($"event: {name}\ndata: {json}\n\n", ct);
        await context.Response.Body.FlushAsync(ct);
    }
}
