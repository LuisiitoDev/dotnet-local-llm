using System.Net;
using System.Text;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace EdgeBrain.Tests.Features.VisionAlert;

public sealed class VisionAlertTests
{
    private const string Json = """{"objeto":"persona","confianza":0.87}""";

    [Fact]
    public async Task ReturnsEnglishAlertaFromTheModel()
    {
        var (status, body) = await PostAsync("/api/vision-alert", Json, new FakeChatClient { ReplyText = "Alert: a person detected." });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains("\"objeto\":\"persona\"", body);
        Assert.Contains("\"confianza\":0.87", body);
        Assert.Contains("\"alerta\":\"Alert: a person detected.\"", body);
    }

    [Fact]
    public async Task ModelFailureKeepsDetectionWithAlertaNull()
    {
        var (status, body) = await PostAsync("/api/vision-alert", Json, new FakeChatClient { ThrowOnCall = new HttpRequestException("down") });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains("\"objeto\":\"persona\"", body);
        Assert.Contains("\"alerta\":null", body);
    }

    [Theory]
    [InlineData("""{"objeto":"","confianza":0.5}""")]
    [InlineData("""{"objeto":"persona","confianza":2}""")]
    public async Task InvalidRequestIsBadRequest(string json)
    {
        var (status, _) = await PostAsync("/api/vision-alert", json, new FakeChatClient());

        Assert.Equal(HttpStatusCode.BadRequest, status);
    }

    [Fact]
    public async Task StreamSendsPromptTokensThenDone()
    {
        var (status, mediaType, raw) = await SendAsync("/api/vision-alert/stream", Json, new FakeChatClient { ReplyText = "Alert: a person." });
        var events = ParseEvents(raw);

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("text/event-stream", mediaType);
        Assert.Equal("prompt", events[0].Name);
        Assert.Contains(events, e => e.Name == "token");
        Assert.Equal("done", events[^1].Name);
        Assert.Contains("\"alerta\":\"Alert: a person.\"", events[^1].Data);
        Assert.DoesNotContain(events, e => e.Name == "error");
    }

    [Fact]
    public async Task StreamFailureSendsErrorAndDoneWithAlertaNull()
    {
        var (_, _, raw) = await SendAsync("/api/vision-alert/stream", Json, new FakeChatClient { ThrowOnCall = new HttpRequestException("down") });
        var events = ParseEvents(raw);

        Assert.Contains(events, e => e.Name == "error" && e.Data.Contains("model_error"));
        Assert.Equal("done", events[^1].Name);
        Assert.Contains("\"alerta\":null", events[^1].Data);
    }

    private static async Task<(HttpStatusCode Status, string Body)> PostAsync(string path, string json, FakeChatClient chat)
    {
        var (status, _, body) = await SendAsync(path, json, chat);
        return (status, body);
    }

    private static async Task<(HttpStatusCode Status, string? MediaType, string Body)> SendAsync(string path, string json, FakeChatClient chat)
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton<IChatClient>(chat)));
        using var client = factory.CreateClient();
        using var content = new StringContent(json, Encoding.UTF8, "application/json");

        var response = await client.PostAsync(path, content, TestContext.Current.CancellationToken);
        var body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, response.Content.Headers.ContentType?.MediaType, body);
    }

    private static List<(string Name, string Data)> ParseEvents(string body)
    {
        var events = new List<(string Name, string Data)>();
        foreach (var block in body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
        {
            var lines = block.Split('\n');
            var name = lines.FirstOrDefault(l => l.StartsWith("event: ", StringComparison.Ordinal));
            var data = lines.FirstOrDefault(l => l.StartsWith("data: ", StringComparison.Ordinal));
            if (name is not null && data is not null)
            {
                events.Add((name[7..], data[6..]));
            }
        }

        return events;
    }
}
