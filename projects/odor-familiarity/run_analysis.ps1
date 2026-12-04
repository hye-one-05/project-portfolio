param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
foreach ($step in @('fit_models.py', 'validate_models.py', 'make_figures.py', 'write_analysis_report.py')) {
    & $Python (Join-Path $PSScriptRoot ('src/' + $step))
    if ($LASTEXITCODE -ne 0) { throw "Analysis step failed ($LASTEXITCODE): $step" }
}
