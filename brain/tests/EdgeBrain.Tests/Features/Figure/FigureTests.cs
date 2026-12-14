using System.Net;
using System.Text;
using EdgeBrain.Features.Figure;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace EdgeBrain.Tests.Features.Figure;

public sealed class FigureTests
{
    [Theory]
    [InlineData("circulo")]
    [InlineData("cuadrado")]
    [InlineData("rectangulo")]
    [InlineData("triangulo")]
    [InlineData("linea")]
    public void RulesClassifyEachShape(string expected)
    {
        var points = expected switch
        {
            "circulo" => Circle(25, 320, 240, 100),
            "cuadrado" => Outline((50, 50), (150, 50), (150, 150), (50, 150)),
            "rectangulo" => Outline((50, 50), (250, 50), (250, 150), (50, 150)),
            "triangulo" => Outline((100, 50), (200, 200), (0, 200)),
            _ => Enumerable.Range(0, 20).Select(i => new[] { 50.0 + i * 5, 50.0 + i * 2 }).ToArray(),
        };

        var figure = FigureRules.Describe(FigureRules.Measure(points));

        Assert.Equal(expected, figure.Figura);
    }

    [Fact]
    public void CircleReturnsCenterAndRadius()
    {
        var figure = FigureRules.Describe(FigureRules.Measure(Circle(36, 100, 100, 50)));

        Assert.Equal("circulo", figure.Figura);
        Assert.Equal(100, figure.Centro![0], precision: 1);
        Assert.Equal(100, figure.Centro[1], precision: 1);
        Assert.Equal(50, figure.Radio!.Value, precision: 1);
        Assert.Null(figure.Vertices);
    }

    [Fact]
    public void SquareReturnsFourCorners()
    {
        var figure = FigureRules.Describe(FigureRules.Measure(Outline((50, 50), (150, 50), (150, 150), (50, 150))));

        Assert.Equal("cuadrado", figure.Figura);
        Assert.Equal(4, figure.Vertices!.Length);
        Assert.Null(figure.Radio);
    }

    [Fact]
    public async Task MensajeIsTheModelSentence()
    {
        var (status, body) = await PostAsync(new FakeChatClient { ReplyText = "I see a circle with a radius of about 100." });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains("\"figura\":\"circulo\"", body);
        Assert.Contains("\"mensaje\":\"I see a circle with a radius of about 100.\"", body);
    }

    [Fact]
    public async Task ResponseIncludesPromptAndTimings()
    {
        var (status, body) = await PostAsync(new FakeChatClient { ReplyText = "I see a circle with a radius of about 100." });

        Assert.Equal(HttpStatusCode.OK, status);
        using var document = System.Text.Json.JsonDocument.Parse(body);
        var root = document.RootElement;
        Assert.Equal("circulo", root.GetProperty("figura").GetString());
        Assert.Contains("Data:", root.GetProperty("prompt").GetString());
        var tiempos = root.GetProperty("tiempos");
        var reglas = tiempos.GetProperty("reglas_ms").GetDouble();
        var gemma = tiempos.GetProperty("gemma_ms").GetDouble();
        var total = tiempos.GetProperty("total_ms").GetDouble();
        Assert.True(reglas >= 0 && gemma >= 0);
        Assert.True(total >= reglas + gemma - 1);
    }

    [Fact]
    public async Task ModelFailureKeepsShapeAndMensajeNull()
    {
        var (status, body) = await PostAsync(new FakeChatClient { ThrowOnCall = new HttpRequestException("down") });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains("\"figura\":\"circulo\"", body);
        Assert.Contains("\"mensaje\":null", body);
    }

    [Fact]
    public async Task OverlongMensajeIsDropped()
    {
        var (status, body) = await PostAsync(new FakeChatClient { ReplyText = new string('a', 201) });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Contains("\"mensaje\":null", body);
    }

    private static double[][] Circle(int n, double cx, double cy, double r) =>
        Enumerable.Range(0, n)
            .Select(i => new[] { cx + r * Math.Cos(2 * Math.PI * i / n), cy + r * Math.Sin(2 * Math.PI * i / n) })
            .ToArray();

    private static double[][] Outline(params (double X, double Y)[] corners)
    {
        var points = new List<double[]>();
        for (var i = 0; i < corners.Length; i++)
        {
            var a = corners[i];
            var b = corners[(i + 1) % corners.Length];
            for (var k = 0; k < 8; k++)
            {
                points.Add([a.X + (b.X - a.X) * k / 8, a.Y + (b.Y - a.Y) * k / 8]);
            }
        }

        return points.ToArray();
    }

    private static async Task<(HttpStatusCode Status, string Body)> PostAsync(FakeChatClient chat)
    {
        await using var baseFactory = new WebApplicationFactory<Program>();
        await using var factory = baseFactory.WithWebHostBuilder(builder => builder.ConfigureTestServices(services =>
            services.AddSingleton<IChatClient>(chat)));
        using var client = factory.CreateClient();
        var circle = Circle(25, 320, 240, 100);
        var json = System.Text.Json.JsonSerializer.Serialize(new { puntos = circle, ancho = 640, alto = 480 });
        using var content = new StringContent(json, Encoding.UTF8, "application/json");

        var response = await client.PostAsync("/api/figure", content, TestContext.Current.CancellationToken);
        var body = await response.Content.ReadAsStringAsync(TestContext.Current.CancellationToken);
        return (response.StatusCode, body);
    }
}
