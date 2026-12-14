using System.Diagnostics;
using System.Text;
using Microsoft.Agents.AI;

namespace EdgeBrain.Agent;

public sealed record StreamedReply(string Text, string? Error, double ElapsedMs);

public static class AgentStreaming
{
    // Streams the agent reply token by token. Failures and timeouts come back as Error, never as exceptions.
    public static async Task<StreamedReply> RunAsync(
        AIAgent agent,
        string prompt,
        Func<string, Task> onToken,
        TimeSpan timeout,
        CancellationToken ct)
    {
        var clock = Stopwatch.StartNew();
        var reply = new StringBuilder();
        string? error = null;
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct);
        linked.CancelAfter(timeout);
        try
        {
            await foreach (var update in agent.RunStreamingAsync(prompt, cancellationToken: linked.Token))
            {
                if (string.IsNullOrEmpty(update.Text))
                {
                    continue;
                }

                reply.Append(update.Text);
                await onToken(update.Text);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !ct.IsCancellationRequested)
        {
            // Model output and exception text are neither returned nor logged.
            error = ex is OperationCanceledException ? "timeout" : "model_error";
        }

        return new StreamedReply(reply.ToString().Trim(), error, clock.Elapsed.TotalMilliseconds);
    }
}
