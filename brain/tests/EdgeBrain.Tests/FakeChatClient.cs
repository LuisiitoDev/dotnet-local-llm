using Microsoft.Extensions.AI;

namespace EdgeBrain.Tests;

internal sealed class FakeChatClient : IChatClient
{
    public string ReplyText { get; init; } = "ok";

    public Exception? ThrowOnCall { get; init; }

    public ChatOptions? LastOptions { get; private set; }

    public IReadOnlyList<ChatMessage>? LastMessages { get; private set; }

    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        LastMessages = messages.ToArray();
        LastOptions = options;

        if (ThrowOnCall is not null)
        {
            return Task.FromException<ChatResponse>(ThrowOnCall);
        }

        return Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, ReplyText)));
    }

    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LastMessages = messages.ToArray();
        LastOptions = options;

        if (ThrowOnCall is not null)
        {
            throw ThrowOnCall;
        }

        var middle = ReplyText.Length / 2;
        yield return new ChatResponseUpdate(ChatRole.Assistant, ReplyText[..middle]);
        yield return new ChatResponseUpdate(ChatRole.Assistant, ReplyText[middle..]);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
