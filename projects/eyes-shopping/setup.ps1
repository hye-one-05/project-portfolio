[CmdletBinding()]
param([string]$PythonExecutable = '', [switch]$WithOCR)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$eyesWindows = [System.Environment]::OSVersion.Platform -eq 'Win32NT'
$eyesVenvPython = if ($eyesWindows) { Join-Path $PSScriptRoot '.venv/Scripts/python.exe' } else { Join-Path $PSScriptRoot '.venv/bin/python' }
if (-not (Test-Path -LiteralPath $eyesVenvPython)) {
    if ($PythonExecutable) { & $PythonExecutable -m venv .venv }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { & py -3.12 -m venv .venv }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { & python -m venv .venv }
    else { throw 'Install Python 3.12 or pass -PythonExecutable with its absolute path.' }
    if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
}
& $eyesVenvPython -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3,12) else 1)"
if ($LASTEXITCODE -ne 0) { throw 'This dependency lock targets Python 3.12. Choose a Python 3.12 executable.' }
& $eyesVenvPython -m pip install --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Basic dependency installation failed.' }
if ($WithOCR) {
    & $eyesVenvPython -m pip install --disable-pip-version-check -r requirements-ocr.txt
    if ($LASTEXITCODE -ne 0) { throw 'Optional CPU OCR dependency installation failed.' }
    & $eyesVenvPython (Join-Path $PSScriptRoot 'scripts/prepare_ocr.py')
    if ($LASTEXITCODE -ne 0) { throw 'Required Korean OCR models could not be prepared. Basic saved examples still work.' }
    & $eyesVenvPython (Join-Path $PSScriptRoot 'scripts/prepare_front_english.py')
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Optional English quantity OCR is unavailable. Korean OCR remains ready.' }
}
& $eyesVenvPython (Join-Path $PSScriptRoot 'run.py') --check
if ($LASTEXITCODE -ne 0) { throw 'The basic app is not ready. Check the missing modules above.' }
Write-Output 'Setup complete. Run start.cmd or .venv/Scripts/python.exe run.py.'
if (-not $WithOCR) { Write-Output 'New-photo OCR is optional: rerun setup.ps1 -WithOCR when needed.' }
