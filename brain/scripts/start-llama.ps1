[CmdletBinding()]
param(
    [switch]$PrintOnly
)

$ErrorActionPreference = 'Stop'

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$config = (Get-Content -Raw -LiteralPath (Join-Path $root 'config/brain.json') | ConvertFrom-Json).Brain

$exe = Join-Path $root $config.LlamaServerExe
$model = Join-Path $root $config.ModelPath

$exeFound = Test-Path -LiteralPath $exe -PathType Leaf
$modelFound = Test-Path -LiteralPath $model -PathType Leaf

foreach ($check in @(@{ Found = $exeFound; Path = $exe }, @{ Found = $modelFound; Path = $model })) {
    if ($check.Found) {
        continue
    }
    if ($PrintOnly) {
        Write-Warning "file not found: $($check.Path)"
    }
    else {
        [Console]::Error.WriteLine("ERROR: file not found: $($check.Path)")
        exit 1
    }
}

$arguments = @(
    '-m', $model,
    '-c', $config.CtxSize,
    '-ngl', $config.GpuLayers,
    '--host', $config.LlamaHost,
    '--port', $config.LlamaPort,
    '--jinja',
    '--reasoning', 'off'
)

if ($PrintOnly) {
    Write-Output ('"{0}" -m "{1}" -c {2} -ngl {3} --host {4} --port {5} --jinja' -f $exe, $model, $config.CtxSize, $config.GpuLayers, $config.LlamaHost, $config.LlamaPort)
    exit 0
}

& $exe @arguments
exit $LASTEXITCODE
