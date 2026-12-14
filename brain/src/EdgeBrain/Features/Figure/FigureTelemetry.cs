using System.Threading.Channels;

namespace EdgeBrain.Features.Figure;

public sealed record FigureEvent(
    DateTimeOffset At,
    double Ancho,
    double Alto,
    double[][] Puntos,
    int PuntosRecibidos,
    FigureResponse Figura,
    string Prompt,
    string? Reply,
    string? Error,
    double RulesMs,
    double GemmaMs,
    double TotalMs);

// In-memory only: the last events for the live page, plus live subscribers. Registered as a singleton.
public sealed class FigureTelemetry
{
    public const int Capacity = 20;
    private const int SubscriberBuffer = 50;

    private readonly object _gate = new();
    private readonly Queue<FigureEvent> _recent = new();
    private readonly List<Channel<FigureEvent>> _subscribers = [];

    public void Publish(FigureEvent figureEvent)
    {
        lock (_gate)
        {
            _recent.Enqueue(figureEvent);
            while (_recent.Count > Capacity)
            {
                _recent.Dequeue();
            }

            foreach (var subscriber in _subscribers)
            {
                subscriber.Writer.TryWrite(figureEvent);
            }
        }
    }

    public FigureEvent[] Recent()
    {
        lock (_gate)
        {
            return _recent.ToArray();
        }
    }

    public Channel<FigureEvent> Subscribe()
    {
        var channel = Channel.CreateBounded<FigureEvent>(new BoundedChannelOptions(SubscriberBuffer)
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
        });
        lock (_gate)
        {
            _subscribers.Add(channel);
        }

        return channel;
    }

    public void Unsubscribe(Channel<FigureEvent> channel)
    {
        lock (_gate)
        {
            _subscribers.Remove(channel);
        }

        channel.Writer.TryComplete();
    }
}
