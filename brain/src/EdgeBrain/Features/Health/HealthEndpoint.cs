using EdgeBrain.Agent;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Health;

public sealed record HealthResponse(string Brain, bool Llm);

public static class HealthEndpoint
{
    public static IEndpointRouteBuilder MapHealth(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapGet("/health", HandleAsync);
        return endpoints;
    }

    private static async Task<Ok<HealthResponse>> HandleAsync(LlamaHealth llama, CancellationToken ct) =>
        TypedResults.Ok(new HealthResponse("ok", await llama.IsUpAsync(ct)));
}
