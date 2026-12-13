namespace EdgeBrain.Features.Inference;

public sealed record InferRequest(string? Prompt);

public sealed record InferResponse(string Text);
