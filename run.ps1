# Run a script from src/ with the project's Python environment.
#   .\run.ps1 center_rl_agent.py tests
# Uses .venv\Scripts\python.exe, or the interpreter named by $env:MEDICAL_RL_PYTHON.
$ErrorActionPreference = 'Stop'
if ($args.Count -lt 1) { throw 'Usage: .\run.ps1 <script.py> [arguments]' }
$python = if ($env:MEDICAL_RL_PYTHON) { $env:MEDICAL_RL_PYTHON } else { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Python environment missing. See docs/setup.md to create .venv.' }
$env:PYTHONIOENCODING = 'utf-8'
$env:TORCH_HOME = Join-Path $PSScriptRoot 'models\pretrained'
Push-Location (Join-Path $PSScriptRoot 'src')
$script = Get-Item -LiteralPath $args[0]
if ($script.DirectoryName -ne (Get-Location).Path -or $script.Extension -ne '.py') {
    Pop-Location
    throw 'Pass the filename of a Python script inside src/.'
}
try { & $python @args; $resultCode = $LASTEXITCODE } finally { Pop-Location }
exit $resultCode
