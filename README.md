# dotnet-local-llm

A small .NET 10 HTTP service that puts a local LLM behind two endpoints. It runs
[llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (CUDA build) with an
OpenAI-compatible Chat Completions API, and uses the Microsoft Agent Framework to talk to it.

- `GET /health` returns whether the brain is up and whether llama-server answers.
- `POST /v1/infer` with `{"prompt":"..."}` returns `{"text":"..."}` from the model.

Tested on Windows 11 with an NVIDIA GTX 1080 Ti and Gemma 4 E4B (Q5_K_M). Nothing here is Windows-only
except the PowerShell scripts.

## Requirements

- Windows 11 and PowerShell 7.
- .NET SDK 10.0.100 or later in the 10.0 band (`global.json` pins it, with `latestFeature` roll-forward).
- A llama.cpp release with a CUDA 12.4 build of `llama-server.exe`. Do not use CUDA 13 builds on Pascal GPUs.
- A GGUF model file. The model is **not** in this repo.

## Layout you must create

The config paths are relative to the repo root (`config/brain.json`):

```
tools/llama/llama-server.exe     llama.cpp CUDA 12.4 build
models/gemma-4-e4b-Q5_K_M.gguf   your GGUF model
```

## Run it

```powershell
# 1. Start llama-server on 127.0.0.1:8081 (prints the command with -PrintOnly)
pwsh brain/scripts/start-llama.ps1

# 2. In another terminal, start the brain on 127.0.0.1:5080
pwsh brain/scripts/start-brain.ps1

# 3. Check it
Invoke-RestMethod http://127.0.0.1:5080/health
Invoke-RestMethod http://127.0.0.1:5080/v1/infer -Method Post -ContentType application/json -Body '{"prompt":"Say hello in one sentence."}'

# Optional: latency and tokens/s with both servers running
pwsh brain/scripts/measure-inference.ps1
```

Settings live in `config/brain.json` (context size, GPU layers, ports, temperature, timeouts). The brain
binds only to `BrainUrl`. Keep it on localhost unless you have a reason not to.

## Build and test

```powershell
dotnet build brain/EdgeBrain.slnx -warnaserror
dotnet test brain/EdgeBrain.slnx
```

Tests use fakes (`IChatClient`, `HttpMessageHandler`). They need no GPU and no model.

## License

MIT. See [LICENSE](LICENSE).
