param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
foreach ($step in @('run_deepening.py', 'analyze_retest.py', 'validate_deepening.py', 'report_deepening.py')) {
    & $Python (Join-Path $PSScriptRoot ('src/' + $step))
    if ($LASTEXITCODE -ne 0) { throw "Analysis step failed ($LASTEXITCODE): $step" }
}
