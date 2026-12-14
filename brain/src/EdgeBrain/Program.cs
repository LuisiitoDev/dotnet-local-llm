using EdgeBrain;
using EdgeBrain.Agent;
using EdgeBrain.Features.Health;
using EdgeBrain.Features.Figure;
using EdgeBrain.Features.Inference;
using EdgeBrain.Features.Live;
using EdgeBrain.Features.VisionAlert;
using Microsoft.AspNetCore.HttpLogging;

var builder = WebApplication.CreateSlimBuilder(args);

var repoRoot = FindRepoRoot(AppContext.BaseDirectory);
builder.Configuration.AddJsonFile(Path.Combine(repoRoot, "config", "brain.json"), optional: false);

builder.Services.AddOptions<BrainOptions>()
    .BindConfiguration(BrainOptions.SectionName)
    .ValidateDataAnnotations()
    .Validate(
        options => BrainOptions.IsValidBrainUrl(options.BrainUrl),
        "Brain:BrainUrl must be an absolute http URL with an explicit port 1-65535.")
    .ValidateOnStart();

var brainOptions = builder.Configuration.GetSection(BrainOptions.SectionName).Get<BrainOptions>()
    ?? throw new InvalidOperationException($"Config section '{BrainOptions.SectionName}' is missing.");
builder.Services.AddBrainAgent(brainOptions);
builder.Services.AddSingleton<FigureTelemetry>();

builder.WebHost.UseUrls(builder.Configuration["Brain:BrainUrl"] ?? string.Empty);

// One line per request (never bodies): it replaces the framework's own request logs.
builder.Services.AddHttpLogging(options =>
{
    options.LoggingFields = HttpLoggingFields.RequestMethod | HttpLoggingFields.RequestPath
        | HttpLoggingFields.ResponseStatusCode | HttpLoggingFields.Duration;
    options.CombineLogs = true;
});
builder.Logging.AddFilter("Microsoft.AspNetCore", LogLevel.Warning);
builder.Logging.AddFilter("Microsoft.AspNetCore.HttpLogging", LogLevel.Information);

var app = builder.Build();

app.UseHttpLogging();
app.MapHealth();
app.MapInference();
app.MapVisionAlert();
app.MapFigure();
app.MapLive();

app.Run();

static string FindRepoRoot(string startDirectory)
{
    var directory = new DirectoryInfo(startDirectory);
    while (directory is not null)
    {
        if (File.Exists(Path.Combine(directory.FullName, "global.json")))
        {
            return directory.FullName;
        }

        directory = directory.Parent;
    }

    throw new InvalidOperationException($"Repo root (global.json) not found above '{startDirectory}'.");
}

public partial class Program;
