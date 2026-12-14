using System.Net;
using System.Text;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace EdgeBrain.Tests.Features.Figure;

public sealed class FigureStreamTests
{
    private const string CircleJson = """{"puntos":[[150,100],[100,150],[50,100],[100,50]],"ancho":200,"alto":200}""";

    [Fact]
    public async Task StreamsPromptTokensThenDone()
    {
        var (status, mediaType, events) = await PostAsync(new FakeChatClient { ReplyText = "I see a circle." });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("text/event-stream", mediaType);
        Assert.Equal("prompt", events[0].Name);
        Assert.Contains("Data:", events[0].Data);
        Assert.Contains(events, e => e.Name == "token");
        Assert.Equal("done", events[^1].Name);
        Assert.Contains("\"mensaje\":\"I see a circle.\"", events[^1].Data);
        Assert.Contains("\"tiempos\"", events[^1].Data);
        Assert.DoesNotContain(events, e => e.Name == "error");
    }

    [Fact]
    public async Task ModelFailureSendsErrorAndDoneWithNullMensaje()
    {
        var (status, _, events) = await PostAsync(new FakeChatClient { ThrowOnCall = new HttpRequestException("down") });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("prompt", events[0].Name);
        Assert.Contains(events, e => e.Name == "error" && e.Data.Contains("model_error"));
        Assert.Equal("done", events[^1].Name);
        Assert.Contains("\"mensaje\":null", events[^1].Data);
    }

    [Fact]
    public async Task InvalidRequestIsBadRequestBeforeStreaming()
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        using var client = baseFactory.CreateClient();
        using var content = new StringContent("""{"puntos":[[1,1]],"ancho":10,"alto":10}""", Encoding.UTF8, "application/json");

        var response = await client.PostAsync("/api/figure/stream", content, TestContext.Current.CancellationToken);

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    private static async Task<(HttpStatusCode Status, string? MediaType, List<(string Name, string Data)> Events)> PostAsync(FakeChatClient chat)
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton<IChatClient>(chat)));
        using var client = factory.CreateClient();
        using var content = new StringContent(CircleJson, Encoding.UTF8, "application/json");

        var response = await client.PostAsync("/api/figure/stream", content, TestContext.Current.CancellationToken);
        var body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, response.Content.Headers.ContentType?.MediaType, ParseEvents(body));
    }

    private static List<(string Name, string Data)> ParseEvents(string body)
    {
        var events = new List<(string Name, string Data)>();
        foreach (var block in body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
        {
            var name = block.Split('\n').First(l => l.StartsWith("event: ", StringComparison.Ordinal))[7..];
            var data = block.Split('\n').First(l => l.StartsWith("data: ", StringComparison.Ordinal))[6..];
            events.Add((name, data));
        }

        return events;
    }
}
