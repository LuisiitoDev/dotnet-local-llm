using System.ClientModel;
using Microsoft.Agents.AI;
using Microsoft.AspNetCore.Http.HttpResults;

namespace EdgeBrain.Features.Inference;

public static class InferEndpoint
{
    private const int MaxPromptLength = 2000;

    public static IEndpointRouteBuilder MapInference(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/v1/infer", HandleAsync);
        return endpoints;
    }

    private static async Task<Results<Ok<InferResponse>, ProblemHttpResult>> HandleAsync(
        InferRequest? request,
        AIAgent agent,
        CancellationToken ct)
    {
        var prompt = request?.Prompt;
        if (string.IsNullOrWhiteSpace(prompt))
        {
            return TypedResults.Problem("The prompt is required.", statusCode: StatusCodes.Status400BadRequest);
        }

        if (prompt.Length > MaxPromptLength)
        {
            return TypedResults.Problem(
                $"The prompt is longer than {MaxPromptLength} characters.",
                statusCode: StatusCodes.Status413PayloadTooLarge);
        }

        try
        {
            var response = await agent.RunAsync(prompt, cancellationToken: ct);
            return TypedResults.Ok(new InferResponse(response.Text));
        }
        catch (Exception ex) when (IsModelFailure(ex, ct))
        {
            // The exception text can carry model server output: it is neither returned nor logged.
            return TypedResults.Problem("The model did not answer.", statusCode: StatusCodes.Status502BadGateway);
        }
    }

    private static bool IsModelFailure(Exception ex, CancellationToken ct) =>
        ex is HttpRequestException or ClientResultException or TimeoutException
        || (ex is OperationCanceledException && !ct.IsCancellationRequested);
}
