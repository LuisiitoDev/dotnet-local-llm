$ErrorActionPreference = 'Stop'

$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path

dotnet run --project (Join-Path $root 'brain/src/EdgeBrain') -c Release
exit $LASTEXITCODE
