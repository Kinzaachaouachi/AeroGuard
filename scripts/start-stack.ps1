param(
    [string]$Python = (Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'),
    [string]$ServicesPython = (Join-Path $PSScriptRoot '..\.venv-services\Scripts\python.exe')
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$frontend = Join-Path $repo 'frontend'
$studio = Join-Path $frontend 'engineering-studio'
$logs = Join-Path $repo '.runlogs\full-stack'
New-Item -ItemType Directory -Force -Path $logs | Out-Null

if (-not (Test-Path -LiteralPath $Python)) { throw "Research Python environment not found: $Python" }
if (-not (Test-Path -LiteralPath $ServicesPython)) { throw "Service Python environment not found: $ServicesPython" }
foreach ($config in '.env','backend/orchestration/.env','backend/rag_system/.env') {
    if (-not (Test-Path -LiteralPath (Join-Path $repo $config))) { throw "Missing local configuration: $config" }
}
if (-not (Test-Path -LiteralPath (Join-Path $frontend 'node_modules\vite\bin\vite.js'))) { throw 'Run npm ci in frontend first.' }
if (-not (Test-Path -LiteralPath (Join-Path $studio 'node_modules\vite\bin\vite.js'))) { throw 'Run npm ci in frontend/engineering-studio first.' }

$ports = 5173, 5174, 8000, 8001, 8002, 8088
$busy = foreach ($port in $ports) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { $port }
}
if ($busy) { throw "Ports already in use: $($busy -join ', '). Stop the current stack before starting this one." }

function Start-LoggedProcess([string]$Name, [string]$File, [string[]]$Arguments, [string]$WorkingDirectory) {
    $out = Join-Path $logs "$Name.out.log"
    $err = Join-Path $logs "$Name.err.log"
    Start-Process -FilePath $File -ArgumentList $Arguments -WorkingDirectory $WorkingDirectory `
        -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err | Out-Null
}

Start-LoggedProcess 'research-api' $Python @('-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8001') $repo
Start-LoggedProcess 'orchestration-api' $ServicesPython @('-m','uvicorn','orchestration.api.main:app','--app-dir','backend/orchestration','--host','127.0.0.1','--port','8002','--env-file','backend/orchestration/.env') $repo
Start-LoggedProcess 'knowledge-api' $ServicesPython @('-m','uvicorn','src.api.app:app','--host','127.0.0.1','--port','8088','--env-file','.env') (Join-Path $repo 'backend/rag_system')
Start-LoggedProcess 'api-gateway' $ServicesPython @('-m','uvicorn','backend.gateway.app:app','--host','127.0.0.1','--port','8000') $repo
$node = (Get-Command node.exe).Source
Start-LoggedProcess 'research-frontend' $node @((Join-Path $frontend 'node_modules\vite\bin\vite.js'),'--host','127.0.0.1','--port','5173','--strictPort') $frontend
Start-LoggedProcess 'engineering-studio' $node @((Join-Path $studio 'node_modules\vite\bin\vite.js'),'--host','127.0.0.1','--port','5174','--strictPort') $studio

Write-Output 'AeroGuard stack started. Public app: http://127.0.0.1:5173 | API gateway: http://127.0.0.1:8000'
Write-Output "Service logs: $logs"
