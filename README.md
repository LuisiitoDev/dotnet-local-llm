# local-ai-lab

A home lab demo in two parts:

- `brain/`: a small .NET 10 HTTP service on a Windows PC that puts a local LLM behind HTTP endpoints.
- `python/`: a detector on a Mac that draws with your index fingertip on the camera image, sends the stroke
  to the brain and shows Gemma's reply live on a local web page. See [Mac detector](#mac-detector-python).

The brain runs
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

## Mac detector (python/)

Runs on an Apple silicon Mac with a camera. It needs the brain running on the PC and reachable on the LAN
(port 5080).

```bash
cd python
python3.12 -m venv .venv
.venv/bin/pip install coremltools "opencv-python<4.12" "mediapipe==0.10.21" "numpy<2" requests pillow ultralytics pyyaml
```

Keep mediapipe at 0.10.21: it is the last release with `mp.solutions` (hands), which the detector uses.
Newer releases (0.10.30 and up, including 1.x) removed it and the detector stops at startup. 0.10.21 needs
numpy below 2 and has no wheels for Python 3.13, so use Python 3.12.

- Start: double-click `python/Detector.command` in Finder (or `open python/Detector.command`). It opens
  http://localhost:8000/, which is the whole app: draw with only your index finger up, then wait for the reply.
  The page has Clear and Stop buttons. The log goes to `$TMPDIR/edge-ai-detector.log`.
- Record a 30-second WhatsApp story of the demo: double-click `python/Record Story.command` (needs Google Chrome
  and Screen Recording permission for Terminal). The MP4 lands on the Desktop.
- The PC address defaults to the one in `detector_ane.py`. Set `BRAIN_HOST=<pc-ip>` to use another one.
- YOLO weights (`yolov8n.pt`) download on first run and are exported to Core ML next to the script. They are not
  in git.
- Tests: `cd python && .venv/bin/pip install pytest && .venv/bin/python -m pytest`.

The page binds to 127.0.0.1 only, because it shows the camera and has no password.

## License

MIT. See [LICENSE](LICENSE).
