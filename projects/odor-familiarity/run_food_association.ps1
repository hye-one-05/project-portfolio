param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
foreach ($step in @('run_food_association.py', 'report_food_association.py', 'validate_food_association.py')) {
    & $Python (Join-Path $PSScriptRoot ('src/' + $step))
    if ($LASTEXITCODE -ne 0) { throw "Analysis step failed ($LASTEXITCODE): $step" }
}
