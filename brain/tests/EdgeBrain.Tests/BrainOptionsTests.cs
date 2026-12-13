using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Xunit;

namespace EdgeBrain.Tests;

public sealed class BrainOptionsTests
{
    [Fact]
    public void DefaultsBind()
    {
        using var factory = new WebApplicationFactory<Program>();

        var options = factory.Services.GetRequiredService<IOptions<BrainOptions>>().Value;

        Assert.Equal("tools/llama/llama-server.exe", options.LlamaServerExe);
        Assert.Equal("models/gemma-4-e4b-Q5_K_M.gguf", options.ModelPath);
        Assert.Equal("127.0.0.1", options.LlamaHost);
        Assert.Equal(8081, options.LlamaPort);
        Assert.Equal(8192, options.CtxSize);
        Assert.Equal(99, options.GpuLayers);
        Assert.Equal("http://127.0.0.1:5080", options.BrainUrl);
        Assert.Equal(0.25, options.Temperature);
        Assert.Equal(60, options.RequestTimeoutSeconds);
    }

    [Theory]
    [InlineData("ModelPath", "")]
    [InlineData("LlamaPort", "0")]
    [InlineData("Temperature", "3")]
    [InlineData("BrainUrl", "not-a-url")]
    public void InvalidValueFailsOnStartNamingTheKey(string key, string value)
    {
        using var factory = new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
            builder.ConfigureAppConfiguration((_, config) =>
                config.AddInMemoryCollection(new Dictionary<string, string?> { [$"Brain:{key}"] = value })));

        var ex = Assert.ThrowsAny<Exception>(() => factory.CreateClient());

        Assert.Contains(key, ex.ToString());
    }
}
