using Xunit;
using System.Net;
using Microsoft.AspNetCore.Mvc.Testing;

namespace EdgeBrain.Tests;

public sealed class AppStartsTests
{
    [Fact]
    public async Task RootReturnsNotFoundWhenNothingIsMapped()
    {
        await using var factory = new WebApplicationFactory<Program>();
        using var client = factory.CreateClient();

        var response = await client.GetAsync("/", TestContext.Current.CancellationToken);

        Assert.Equal(HttpStatusCode.NotFound, response.StatusCode);
    }
}
