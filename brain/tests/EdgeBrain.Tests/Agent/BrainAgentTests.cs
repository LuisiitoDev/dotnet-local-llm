using System.Net;
using EdgeBrain.Agent;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Xunit;

namespace EdgeBrain.Tests.Agent;

public sealed class BrainAgentTests
{
    [Fact]
    public void SystemPromptNamesSupportedLanguages()
    {
        Assert.Contains("Spanish", BrainAgent.SystemPrompt);
        Assert.Contains("English", BrainAgent.SystemPrompt);
    }

    [Fact]
    public async Task ReplyTextComesBackFromRunAsync()
    {
        var fake = new FakeChatClient { ReplyText = "hola" };
        await using var provider = BuildProvider(fake, temperature: 0.1);

        var response = await provider.GetRequiredService<AIAgent>().RunAsync("hi", cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal("hola", response.Text);
    }

    [Fact]
    public async Task InstructionsAndTemperatureReachTheChatClient()
    {
        var fake = new FakeChatClient();
        await using var provider = BuildProvider(fake, temperature: 0.1);

        await provider.GetRequiredService<AIAgent>().RunAsync("hi", cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(BrainAgent.SystemPrompt, fake.LastOptions?.Instructions);
        Assert.Equal<float?>(0.1f, fake.LastOptions?.Temperature);
    }

    [Fact]
    public async Task ClientExceptionPropagates()
    {
        var fake = new FakeChatClient { ThrowOnCall = new HttpRequestException("boom") };
        await using var provider = BuildProvider(fake, temperature: 0.25);

        await Assert.ThrowsAsync<HttpRequestException>(() => provider.GetRequiredService<AIAgent>().RunAsync("hi", cancellationToken: TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(HttpStatusCode.OK, true)]
    [InlineData(HttpStatusCode.InternalServerError, false)]
    public async Task LlamaHealthIsUpOnlyOn200(HttpStatusCode status, bool expected)
    {
        HttpRequestMessage? seen = null;
        var health = CreateHealth(request =>
        {
            seen = request;
            return Task.FromResult(new HttpResponseMessage(status));
        });

        Assert.Equal(expected, await health.IsUpAsync(CancellationToken.None));
        Assert.NotNull(seen);
        Assert.Equal(HttpMethod.Get, seen.Method);
        Assert.Equal(new Uri("http://127.0.0.1:8081/health"), seen.RequestUri);
    }

    [Fact]
    public void LlamaHealthClientUsesConfiguredTimeout()
    {
        var services = new ServiceCollection();
        services.AddBrainAgent(TestOptions(temperature: 0.1));
        using var provider = services.BuildServiceProvider();

        var client = provider.GetRequiredService<IHttpClientFactory>().CreateClient(nameof(LlamaHealth));

        Assert.Equal(TimeSpan.FromSeconds(60), client.Timeout);
        Assert.Equal(new Uri("http://127.0.0.1:8081"), client.BaseAddress);
    }

    [Fact]
    public async Task LlamaHealthIsDownOnTimeout()
    {
        var health = CreateHealth(_ => throw new TaskCanceledException("timeout"));

        Assert.False(await health.IsUpAsync(CancellationToken.None));
    }

    private static ServiceProvider BuildProvider(FakeChatClient fake, double temperature)
    {
        var services = new ServiceCollection();
        services.AddBrainAgent(TestOptions(temperature));
        services.Replace(ServiceDescriptor.Singleton<IChatClient>(fake));
        return services.BuildServiceProvider();
    }

    private static LlamaHealth CreateHealth(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond)
    {
        var handler = new DelegateHandler(respond);
        return new LlamaHealth(new HttpClient(handler) { BaseAddress = new Uri("http://127.0.0.1:8081") });
    }

    private static BrainOptions TestOptions(double temperature) => new()
    {
        LlamaServerExe = "tools/llama/llama-server.exe",
        ModelPath = "models/gemma-4-e4b-Q5_K_M.gguf",
        LlamaHost = "127.0.0.1",
        LlamaPort = 8081,
        CtxSize = 8192,
        GpuLayers = 99,
        BrainUrl = "http://127.0.0.1:5080",
        Temperature = temperature,
        RequestTimeoutSeconds = 60,
    };

    private sealed class DelegateHandler(Func<HttpRequestMessage, Task<HttpResponseMessage>> respond) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            respond(request);
    }
}
