using System.ClientModel;
using System.ClientModel.Primitives;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using OpenAI;

namespace EdgeBrain.Agent;

public static class BrainAgent
{
    public const string AgentName = "edge-brain";

    public const string SystemPrompt =
        "You are the edge-ai brain, a short-answer assistant for a home sensor. " +
        "Reply briefly in the language the user writes (Spanish or English). " +
        "You have no tools yet: do not claim to perform any action.";

    public static IServiceCollection AddBrainAgent(this IServiceCollection services, BrainOptions options)
    {
        var llamaBaseUrl = $"http://{options.LlamaHost}:{options.LlamaPort}";

        services.AddHttpClient<LlamaHealth>(client =>
        {
            client.BaseAddress = new Uri(llamaBaseUrl);
            client.Timeout = TimeSpan.FromSeconds(options.RequestTimeoutSeconds);
        });

        services.AddSingleton<IChatClient>(_ =>
        {
            var openAiOptions = new OpenAIClientOptions
            {
                Endpoint = new Uri($"{llamaBaseUrl}/v1"),
                NetworkTimeout = TimeSpan.FromSeconds(options.RequestTimeoutSeconds),
                RetryPolicy = new ClientRetryPolicy(maxRetries: 0),
            };

            return new OpenAIClient(new ApiKeyCredential("not-used"), openAiOptions)
                .GetChatClient("local")
                .AsIChatClient();
        });

        services.AddSingleton<AIAgent>(sp => sp.GetRequiredService<IChatClient>().AsAIAgent(
            new ChatClientAgentOptions
            {
                Name = AgentName,
                ChatOptions = new ChatOptions
                {
                    Instructions = SystemPrompt,
                    Temperature = (float)options.Temperature,
                },
            }));

        return services;
    }
}
