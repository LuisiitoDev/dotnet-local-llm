using System.Net;

namespace EdgeBrain.Agent;

public sealed class LlamaHealth(HttpClient httpClient)
{
    public async Task<bool> IsUpAsync(CancellationToken ct)
    {
        try
        {
            using var response = await httpClient.GetAsync("health", ct);
            return response.StatusCode == HttpStatusCode.OK;
        }
        catch (HttpRequestException)
        {
            return false;
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            // HttpClient timeout, not a caller cancellation.
            return false;
        }
    }
}
