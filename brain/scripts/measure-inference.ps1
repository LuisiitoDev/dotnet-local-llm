# Inference measurements (P0-14). Run with llama-server and the brain already started.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$config = (Get-Content -Raw -LiteralPath (Join-Path $root 'config/brain.json') | ConvertFrom-Json).Brain
$brain = $config.BrainUrl.TrimEnd('/') -replace '0\.0\.0\.0', '127.0.0.1'
$llama = "http://$($config.LlamaHost):$($config.LlamaPort)"

Write-Host "== Health"
Invoke-RestMethod "$brain/health" | ConvertTo-Json -Compress

Write-Host "`n== Brain /v1/infer x5 (same prompt; 2nd vs 1st = prompt cache)"
$body = @{ prompt = 'Say hello in one short sentence.' } | ConvertTo-Json
1..5 | ForEach-Object {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $r = Invoke-RestMethod "$brain/v1/infer" -Method Post -ContentType 'application/json' -Body $body
  $sw.Stop()
  "{0}: {1} ms -> {2}" -f $_, $sw.ElapsedMilliseconds, $r.text
}

Write-Host "`n== llama-server tok/s x5 (128 tokens)"
$lbody = @{ messages = @(@{ role = 'user'; content = 'Write a short paragraph about cameras.' }); max_tokens = 128 } | ConvertTo-Json -Depth 4
1..5 | ForEach-Object {
  $t = (Invoke-RestMethod "$llama/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $lbody).timings
  "{0}: prompt {1:N1} tok/s, eval {2:N1} tok/s ({3} tokens)" -f $_, $t.prompt_per_second, $t.predicted_per_second, $t.predicted_n
}

Write-Host "`n== GPU"
nvidia-smi --query-gpu=driver_version,memory.used,memory.total,temperature.gpu --format=csv

Write-Host "`n== Versions"
& (Join-Path $root $config.LlamaServerExe) --version 2>&1 | Select-Object -First 2
"dotnet $(dotnet --version)"
