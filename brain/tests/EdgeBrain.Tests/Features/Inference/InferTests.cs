using System.ClientModel;
using System.Collections.Concurrent;
using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Xunit;

namespace EdgeBrain.Tests.Features.Inference;

public sealed class InferTests
{
    [Fact]
    public async Task PromptReturnsModelText()
    {
        var (status, _, body) = await PostAsync("""{"prompt":"hi"}""", new FakeChatClient { ReplyText = "hola" });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("""{"text":"hola"}""", body);
    }

    [Theory]
    [InlineData("\u00BFQu\u00E9 hora es en Espa\u00F1a, se\u00F1or?", "Son las tres, se\u00F1or. \u00BFAlgo m\u00E1s?")]
    [InlineData("What time is it?", "It is three o'clock.")]
    public async Task PromptAndReplyRoundTripUnchanged(string prompt, string reply)
    {
        var chat = new FakeChatClient { ReplyText = reply };
        var json = JsonSerializer.Serialize(new { prompt });

        var (status, _, body) = await PostAsync(json, chat);

        Assert.Equal(HttpStatusCode.OK, status);
        var userMessage = Assert.Single(chat.LastMessages!, message => message.Role == ChatRole.User);
        Assert.Equal(prompt, userMessage.Text);
        using var document = JsonDocument.Parse(body);
        Assert.Equal(reply, document.RootElement.GetProperty("text").GetString());
    }

    [Theory]
    [InlineData("")]
    [InlineData("{}")]
    [InlineData("""{"prompt":""}""")]
    [InlineData("""{"prompt":"   "}""")]
    public async Task MissingOrEmptyPromptIsBadRequest(string json)
    {
        var (status, mediaType, _) = await PostAsync(json, new FakeChatClient());

        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("application/problem+json", mediaType);
    }

    [Theory]
    [InlineData(2000, HttpStatusCode.OK)]
    [InlineData(2001, HttpStatusCode.RequestEntityTooLarge)]
    public async Task PromptLengthIsLimited(int length, HttpStatusCode expected)
    {
        var (status, _, _) = await PostAsync($$"""{"prompt":"{{new string('a', length)}}"}""", new FakeChatClient());

        Assert.Equal(expected, status);
    }

    [Theory]
    [InlineData(typeof(HttpRequestException))]
    [InlineData(typeof(ClientResultException))]
    [InlineData(typeof(TaskCanceledException))]
    public async Task ModelFailureIsBadGateway(Type exceptionType)
    {
        const string secret = "secret model output";
        Exception exception = exceptionType == typeof(ClientResultException)
            ? new ClientResultException(secret, response: null)
            : (Exception)Activator.CreateInstance(exceptionType, secret)!;

        var (status, mediaType, body) = await PostAsync(
            """{"prompt":"hi"}""", new FakeChatClient { ThrowOnCall = exception });

        Assert.Equal(HttpStatusCode.BadGateway, status);
        Assert.Equal("application/problem+json", mediaType);
        Assert.DoesNotContain("secret", body);
    }

    [Fact]
    public async Task RequestIsLoggedOnceWithoutPromptOrReply()
    {
        var logs = new CapturingLoggerProvider();

        await PostAsync("""{"prompt":"private-prompt"}""", new FakeChatClient { ReplyText = "private-reply" }, logs);

        var line = Assert.Single(logs.Lines, l => l.Contains("/v1/infer"));
        Assert.Contains("POST", line);
        Assert.Contains("StatusCode: 200", line);
        Assert.Contains("Duration", line);
        Assert.DoesNotContain(logs.Lines, l => l.Contains("private-"));
    }

    private static async Task<(HttpStatusCode Status, string? MediaType, string Body)> PostAsync(
        string json,
        FakeChatClient chat,
        ILoggerProvider? logs = null)
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
        {
            services.AddSingleton<IChatClient>(chat);
            if (logs is not null)
            {
                services.AddSingleton(logs);
            }
        }));
        using var client = factory.CreateClient();
        using var content = new StringContent(json, Encoding.UTF8, "application/json");

        var response = await client.PostAsync("/v1/infer", content, TestContext.Current.CancellationToken);
        var body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);

        return (response.StatusCode, response.Content.Headers.ContentType?.MediaType, body);
    }

    private sealed class CapturingLoggerProvider : ILoggerProvider, ILogger
    {
        public ConcurrentQueue<string> Lines { get; } = new();

        public ILogger CreateLogger(string categoryName) => this;

        public IDisposable? BeginScope<TState>(TState state)
            where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(
            LogLevel logLevel,
            EventId eventId,
            TState state,
            Exception? exception,
            Func<TState, Exception?, string> formatter) =>
            Lines.Enqueue(formatter(state, exception) + exception);

        public void Dispose()
        {
        }
    }
}
