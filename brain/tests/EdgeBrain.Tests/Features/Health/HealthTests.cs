using System.Net;
using EdgeBrain.Agent;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace EdgeBrain.Tests.Features.Health;

public sealed class HealthTests
{
    [Theory]
    [InlineData(HttpStatusCode.OK, """{"brain":"ok","llm":true}""")]
    [InlineData(HttpStatusCode.ServiceUnavailable, """{"brain":"ok","llm":false}""")]
    public async Task HealthReportsLlamaState(HttpStatusCode llamaStatus, string expected)
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddHttpClient<LlamaHealth>()
                .ConfigurePrimaryHttpMessageHandler(() => new StatusHandler(llamaStatus))));
        using var client = factory.CreateClient();

        var response = await client.GetAsync("/health", TestContext.Current.CancellationToken);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal(expected, await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken));
    }

    private sealed class StatusHandler(HttpStatusCode status) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(status));
    }
}
