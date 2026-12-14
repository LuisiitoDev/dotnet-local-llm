using System.Net;
using System.Text;
using EdgeBrain.Features.Figure;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace EdgeBrain.Tests.Features.Live;

public sealed class LiveTests
{
    [Fact]
    public async Task LivePageIsServedWithTheEventStreamUrl()
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        using var client = baseFactory.CreateClient();

        var response = await client.GetAsync("/", TestContext.Current.CancellationToken);
        var body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text/html", response.Content.Headers.ContentType?.MediaType);
        Assert.Contains("/api/live/events", body);
        Assert.Contains("EventSource", body);
    }

    [Fact]
    public void TelemetryKeepsOnlyTheLastTwentyEvents()
    {
        var telemetry = new FigureTelemetry();

        for (var i = 0; i < 25; i++)
        {
            telemetry.Publish(Event($"prompt-{i}"));
        }

        var recent = telemetry.Recent();
        Assert.Equal(FigureTelemetry.Capacity, recent.Length);
        Assert.Equal("prompt-5", recent[0].Prompt);
        Assert.Equal("prompt-24", recent[^1].Prompt);
    }

    [Fact]
    public async Task FigureCallIsPublishedWithItsPromptAndReply()
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton<IChatClient>(new FakeChatClient { ReplyText = "Detecto un círculo de radio 50" })));
        using var client = factory.CreateClient();
        var json = """{"puntos":[[0,0],[10,0],[10,10],[0,10]],"ancho":20,"alto":20}""";
        using var content = new StringContent(json, Encoding.UTF8, "application/json");

        await client.PostAsync("/api/figure", content, TestContext.Current.CancellationToken);

        var published = Assert.Single(factory.Services.GetRequiredService<FigureTelemetry>().Recent());
        Assert.Contains("Datos:", published.Prompt);
        Assert.Equal("Detecto un círculo de radio 50", published.Reply);
        Assert.Null(published.Error);
        Assert.Equal(4, published.PuntosRecibidos);
        Assert.True(published.TotalMs >= published.RulesMs);
    }

    private static FigureEvent Event(string prompt) =>
        new(DateTimeOffset.UtcNow, 100, 100, [[0, 0], [1, 1]], 2,
            new FigureResponse("linea", [0, 0], null, null), prompt, null, "timeout", 0, 0, 0);
}
