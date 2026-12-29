param()

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repoRoot '.venv-engineering\Scripts\python.exe'
$logs = Join-Path $repoRoot '.runlogs\engineering'
$frontEnd = Join-Path $repoRoot 'frontend'
$wslEnv = Join-Path $repoRoot 'backend\orchestration\.env'
$ragEnv = Join-Path $repoRoot 'backend\rag_system\.env'
$frontEnv = Join-Path $frontEnd '.env.local'

if (-not (Test-Path -LiteralPath $python)) {
    throw 'Engineering dependencies are not installed. Run .\scripts\install-engineering.ps1 first.'
}
foreach ($config in @($wslEnv, $ragEnv, $frontEnv)) {
    if (-not (Test-Path -LiteralPath $config)) {
        throw "Missing local configuration file: $config. Run the installer first."
    }
}

$llmProviderLine = Get-Content -LiteralPath $wslEnv | Where-Object { $_ -match '^\s*LLM_PROVIDER=' } | Select-Object -First 1
$llmProvider = if ($llmProviderLine) { ($llmProviderLine -replace '^\s*LLM_PROVIDER=', '').Trim().Trim('"').Trim("'") } else { 'ollama' }
if ($llmProvider -eq 'ollama') {
    $llmReady = $false
    try {
        $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2
        $llmReady = $true
    } catch { $llmReady = $false }
    if (-not $llmReady) {
        $ollama = Get-Command ollama.exe -ErrorAction SilentlyContinue
        if (-not $ollama) { throw 'LLM_PROVIDER is ollama but ollama.exe is not installed or on PATH.' }
        $ollamaLogs = Join-Path $repoRoot '.runlogs\engineering'
        New-Item -ItemType Directory -Force -Path $ollamaLogs | Out-Null
        Start-Process -FilePath $ollama.Source -ArgumentList 'serve' -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $ollamaLogs 'ollama.out.log') `
            -RedirectStandardError (Join-Path $ollamaLogs 'ollama.err.log') | Out-Null
    }
}

$ports = 5173, 8000, 8088
$busy = foreach ($port in $ports) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { $port }
}
if ($busy) { throw "These ports are already in use: $($busy -join ', '). Stop the current app before starting it." }

New-Item -ItemType Directory -Force -Path $logs | Out-Null
function Start-EngineeringProcess([string]$Name, [string]$Executable, [string[]]$Arguments, [string]$WorkingDirectory) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $stdout = Join-Path $logs "$Name-$stamp.out.log"
    $stderr = Join-Path $logs "$Name-$stamp.err.log"
    Start-Process -FilePath $Executable -ArgumentList $Arguments -WorkingDirectory $WorkingDirectory `
        -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr | Out-Null
}

Start-EngineeringProcess 'orchestration-api' $python @(
    '-m', 'uvicorn', 'orchestration.api.main:app', '--app-dir', 'backend/orchestration',
    '--host', '127.0.0.1', '--port', '8000', '--env-file', 'backend/orchestration/.env'
) $repoRoot
Start-EngineeringProcess 'knowledge-api' $python @(
    '-m', 'uvicorn', 'src.api.app:app', '--app-dir', 'backend/rag_system',
    '--host', '127.0.0.1', '--port', '8088', '--env-file', 'backend/rag_system/.env'
) $repoRoot
$npm = Get-Command npm.cmd -ErrorAction Stop
Start-EngineeringProcess 'engineering-frontend' $npm.Source @(
    'run', 'dev', '--', '--host', '127.0.0.1', '--port', '5173', '--strictPort'
) $frontEnd

$ready = $false
$deadline = (Get-Date).AddSeconds(30)
do {
    Start-Sleep -Seconds 1
    try {
        $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
        $ready = $health.status -eq 'ok'
    } catch { $ready = $false }
} while (-not $ready -and (Get-Date) -lt $deadline)

if (-not $ready) { throw "Orchestration API did not become healthy. Review logs in $logs." }
Write-Host 'Engineering app started:' -ForegroundColor Green
Write-Host '  UI:             http://127.0.0.1:5173/studio/design'
Write-Host '  Orchestration:  http://127.0.0.1:8000'
Write-Host '  Knowledge API:  http://127.0.0.1:8088'
Write-Host "  Logs:           $logs"
