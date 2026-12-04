param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
foreach ($step in @('run_food_definition_sensitivity.py', 'report_food_definition_sensitivity.py', 'validate_food_definition_sensitivity.py')) {
    & $Python (Join-Path $PSScriptRoot ('src/' + $step))
    if ($LASTEXITCODE -ne 0) { throw "Analysis step failed ($LASTEXITCODE): $step" }
}
