param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
foreach ($step in @('download_data.py', 'clean_data.py')) {
    & $Python (Join-Path $PSScriptRoot ('src/' + $step))
    if ($LASTEXITCODE -ne 0) { throw "Analysis step failed ($LASTEXITCODE): $step" }
}
