[CmdletBinding()]
param([int]$Port = 8765, [switch]$Live, [switch]$NoBrowser, [switch]$Check)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$eyesWindows = [System.Environment]::OSVersion.Platform -eq 'Win32NT'
$eyesPython = if ($eyesWindows) { Join-Path $PSScriptRoot '.venv/Scripts/python.exe' } else { Join-Path $PSScriptRoot '.venv/bin/python' }
if (-not (Test-Path -LiteralPath $eyesPython)) { throw 'Run setup.ps1 first to create the project environment.' }
$eyesRunArgs = @((Join-Path $PSScriptRoot 'run.py'),'--port',[string]$Port)
if ($Live) { $eyesRunArgs += '--live' }
if ($NoBrowser) { $eyesRunArgs += '--no-browser' }
if ($Check) { $eyesRunArgs += '--check' }
& $eyesPython @eyesRunArgs
exit $LASTEXITCODE
