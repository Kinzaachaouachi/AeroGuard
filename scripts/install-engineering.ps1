[CmdletBinding()]
param(
    [switch]$PlanOnly,
    [switch]$SkipFreeCAD,
    [switch]$SkipLocalModelDownload
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$localTools = Join-Path $env:LOCALAPPDATA 'AeroGuard\engineering-tools'
$snapshot = Join-Path $repoRoot 'data\snapshots\orchestrator-2026-12-29.sqlite3'

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-WingetInstall([string]$PackageId, [string[]]$ExtraArguments = @()) {
    if ($PlanOnly) {
        Write-Host "PLAN: winget install --id $PackageId --exact --source winget $($ExtraArguments -join ' ')"
        return
    }
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "winget is required to install $PackageId. Install Microsoft's App Installer, reopen PowerShell, and rerun this script."
    }
    & $winget.Source install --id $PackageId --exact --source winget --silent `
        --accept-source-agreements --accept-package-agreements --disable-interactivity @ExtraArguments
    if ($LASTEXITCODE -ne 0) {
        throw "winget failed to install $PackageId (exit code $LASTEXITCODE)."
    }
}

function Initialize-EnvFile([string]$RelativePath, [string]$ExampleRelativePath) {
    $destination = Join-Path $repoRoot $RelativePath
    if (Test-Path -LiteralPath $destination) { return }
    $example = Join-Path $repoRoot $ExampleRelativePath
    if (-not (Test-Path -LiteralPath $example)) {
        throw "Missing environment template: $ExampleRelativePath"
    }
    if (-not $PlanOnly) {
        Copy-Item -LiteralPath $example -Destination $destination
    }
    if ($PlanOnly) {
        Write-Host "PLAN: create local config from $ExampleRelativePath"
    } else {
        Write-Host "Created local config from $ExampleRelativePath"
    }
}

function Set-EnvValue([string]$RelativePath, [string]$Name, [string]$Value) {
    $path = Join-Path $repoRoot $RelativePath
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Cannot configure $Name because $RelativePath does not exist."
    }
    $lines = @(Get-Content -LiteralPath $path)
    $escaped = $Value.Replace('"', '\"')
    $replacement = "$Name=`"$escaped`""
    $match = $false
    for ($index = 0; $index -lt $lines.Count; $index++) {
        if ($lines[$index] -match "^\s*$([regex]::Escape($Name))=") {
            $lines[$index] = $replacement
            $match = $true
        }
    }
    if (-not $match) { $lines += $replacement }
    if (-not $PlanOnly) {
        Set-Content -LiteralPath $path -Value $lines -Encoding utf8
    }
}

function Get-EnvValue([string]$RelativePath, [string]$Name, [string]$DefaultValue = '') {
    $path = Join-Path $repoRoot $RelativePath
    if (-not (Test-Path -LiteralPath $path)) { return $DefaultValue }
    $line = Get-Content -LiteralPath $path | Where-Object { $_ -match "^\s*$([regex]::Escape($Name))=" } | Select-Object -First 1
    if (-not $line) { return $DefaultValue }
    $value = ($line -replace "^\s*$([regex]::Escape($Name))=", '').Trim()
    if ($value.Length -ge 2 -and $value.StartsWith('"') -and $value.EndsWith('"')) {
        $value = $value.Substring(1, $value.Length - 2)
    }
    return $value
}

function Find-FreeCadCommand {
    $command = Get-Command freecadcmd.exe, FreeCADCmd.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { return $command.Source }
    $roots = @(
        (Join-Path $env:LOCALAPPDATA 'Programs'),
        $env:ProgramFiles,
        ${env:ProgramFiles(x86)}
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
    foreach ($root in $roots) {
        $match = Get-ChildItem -LiteralPath $root -Filter FreeCADCmd.exe -File -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($match) { return $match.FullName }
    }
    return $null
}

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$Label) {
    if ($PlanOnly) {
        Write-Host "PLAN: $Executable $($Arguments -join ' ')"
        return
    }
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Label failed (exit code $LASTEXITCODE)." }
}

if ($env:OS -ne 'Windows_NT') {
    throw 'This installer currently targets Windows 10/11 with PowerShell 5.1 or later.'
}

Write-Step 'Install prerequisites'
$wingetCommand = Get-Command winget.exe -ErrorAction SilentlyContinue
if (-not $wingetCommand -and -not $PlanOnly) {
    throw "winget is missing. Install Microsoft's App Installer, then rerun scripts\install-engineering.ps1."
}

$pythonLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
$python310 = $null
if ($pythonLauncher) {
    try {
        $candidate = & $pythonLauncher.Source -3.10 -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $candidate) { $python310 = [string]$candidate | Select-Object -First 1 }
    } catch { $python310 = $null }
}
if (-not $python310) {
    $knownPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe'
    if (Test-Path -LiteralPath $knownPython) { $python310 = $knownPython }
}
if (-not $python310) {
    Invoke-WingetInstall 'Python.Python.3.10'
    if (-not $PlanOnly) {
        $env:PATH = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310') + ';' +
            (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\Scripts') + ';' + $env:PATH
        $python310 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe'
        if (-not (Test-Path -LiteralPath $python310)) {
            throw 'Python 3.10 was installed. Reopen PowerShell so the Python launcher is refreshed, then rerun this script.'
        }
    }
}

$node = Get-Command node.exe -ErrorAction SilentlyContinue
$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $node -or -not $npm) {
    Invoke-WingetInstall 'OpenJS.NodeJS.LTS'
    if (-not $PlanOnly) {
        $nodeInstall = Join-Path $env:ProgramFiles 'nodejs'
        if (Test-Path -LiteralPath $nodeInstall) { $env:PATH = "$nodeInstall;$env:PATH" }
        $node = Get-Command node.exe -ErrorAction SilentlyContinue
        $npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if (-not $node -or -not $npm) {
            throw 'Node.js LTS was installed. Reopen PowerShell so PATH is refreshed, then rerun this script.'
        }
    }
}

$cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
if (-not $cargo) {
    Invoke-WingetInstall 'Rustlang.Rustup'
    if (-not $PlanOnly) {
        $cargoBin = Join-Path $HOME '.cargo\bin'
        $env:PATH = "$cargoBin;$env:PATH"
        $cargo = Get-Command cargo.exe -ErrorAction SilentlyContinue
        if (-not $cargo) { throw 'Rustup was installed. Reopen PowerShell and rerun this script.' }
    }
}

Write-Step 'Initialize and build the pinned Sculta engine'
if (-not $PlanOnly) {
    & git -C $repoRoot submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the Sculta Git submodule.' }
}
$scultaRoot = Join-Path $repoRoot 'backend\vendor\sculta'
$scultaExe = Join-Path $scultaRoot 'target\release\sculta.exe'
if (-not $PlanOnly) {
    if (-not (Test-Path -LiteralPath (Join-Path $scultaRoot 'Cargo.toml'))) {
        throw "Sculta submodule was not initialized at $scultaRoot."
    }
    if (-not (Test-Path -LiteralPath $scultaExe)) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $vsPath = $null
        if (Test-Path -LiteralPath $vswhere) {
            $vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        }
        if (-not $vsPath) {
            Invoke-WingetInstall 'Microsoft.VisualStudio.2022.BuildTools' @(
                '--override', '--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
            )
            if (Test-Path -LiteralPath $vswhere) {
                $vsPath = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            }
        }
        if (-not $vsPath) { throw 'The Visual Studio C++ Build Tools workload is required to compile Sculta.' }
        $vcvars = Join-Path ([string]$vsPath) 'VC\Auxiliary\Build\vcvars64.bat'
        $cargoPath = (Get-Command cargo.exe -ErrorAction Stop).Source
        $buildCommand = 'call "{0}" -arch=amd64 && "{1}" build --locked --release --package sculta-cli' -f $vcvars, $cargoPath
        Push-Location $scultaRoot
        try { & $env:ComSpec /d /s /c $buildCommand }
        finally { Pop-Location }
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $scultaExe)) {
            throw 'Sculta failed to build. Check the Rust and Visual Studio C++ toolchain output above.'
        }
    }
}

Write-Step 'Install and locate the engineering tools'
if (-not $PlanOnly) { New-Item -ItemType Directory -Force -Path $localTools | Out-Null }

if (-not $SkipFreeCAD -and -not (Find-FreeCadCommand)) {
    Invoke-WingetInstall 'FreeCAD.FreeCAD'
}
$freecadExe = if ($SkipFreeCAD) { '' } else { Find-FreeCadCommand }
if (-not $PlanOnly -and -not $SkipFreeCAD -and -not $freecadExe) {
    throw 'FreeCAD was installed but FreeCADCmd.exe was not found. Rerun after its installer completes.'
}

$gmshExe = $null
$existingGmsh = Get-Command gmsh.exe -ErrorAction SilentlyContinue
if ($existingGmsh) { $gmshExe = $existingGmsh.Source }
$gmshVersion = '4.15.2'
$gmshDir = Join-Path $localTools "gmsh-$gmshVersion"
if (-not $gmshExe -and -not $PlanOnly) {
    $archiveName = "gmsh-$gmshVersion-Windows64.zip"
    $archive = Join-Path $localTools $archiveName
    $baseUrl = "https://gmsh.info/bin/Windows/$archiveName"
    Invoke-WebRequest -Uri $baseUrl -OutFile $archive -UseBasicParsing
    Invoke-WebRequest -Uri "$baseUrl.sha256" -OutFile "$archive.sha256" -UseBasicParsing
    $expectedHash = ((Get-Content -LiteralPath "$archive.sha256" -Raw).Trim() -split '\s+')[0].ToLowerInvariant()
    $actualHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) { throw 'Gmsh archive SHA-256 verification failed.' }
    New-Item -ItemType Directory -Force -Path $gmshDir | Out-Null
    Expand-Archive -LiteralPath $archive -DestinationPath $gmshDir -Force
    $gmshMatch = Get-ChildItem -LiteralPath $gmshDir -Filter gmsh.exe -File -Recurse | Select-Object -First 1
    if (-not $gmshMatch) { throw 'The verified Gmsh archive did not contain gmsh.exe.' }
    $gmshExe = $gmshMatch.FullName
}
if (-not $gmshExe -and $PlanOnly) {
    Write-Host "PLAN: download and verify Gmsh $gmshVersion from gmsh.info"
    $gmshExe = Join-Path $gmshDir 'gmsh.exe'
}

$ccxExe = $null
$existingCcX = Get-Command ccx.exe, ccx_static.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if ($existingCcX) { $ccxExe = $existingCcX.Source }
if (-not $ccxExe -and -not $PlanOnly) {
    $calculixVersion = '2.23.0'
    $calculixDir = Join-Path $localTools "calculix-$calculixVersion"
    $calculixArchive = Join-Path $localTools "CalculiX-$calculixVersion-win-x64.zip"
    $calculixUrl = "https://github.com/calculix/CalculiX-Windows/raw/60c9a10/releases/CalculiX-$calculixVersion-win-x64.zip"
    Invoke-WebRequest -Uri $calculixUrl -OutFile $calculixArchive -UseBasicParsing
    New-Item -ItemType Directory -Force -Path $calculixDir | Out-Null
    Expand-Archive -LiteralPath $calculixArchive -DestinationPath $calculixDir -Force
    $ccxMatch = Get-ChildItem -LiteralPath $calculixDir -Filter ccx*.exe -File -Recurse |
        Sort-Object { if ($_.Name -match 'static') { 0 } else { 1 } } | Select-Object -First 1
    if (-not $ccxMatch) { throw 'The CalculiX archive did not contain a CCX executable.' }
    $ccxExe = $ccxMatch.FullName
}
if (-not $ccxExe -and $PlanOnly) {
    Write-Host 'PLAN: download pinned CalculiX Windows 2.23.0 package'
    $ccxExe = Join-Path $localTools 'calculix-2.23.0\bin\ccx.exe'
}

$wslExe = Join-Path $env:WINDIR 'System32\wsl.exe'
$openfoamDistro = ''
$openfoamBashrc = ''
if (Test-Path -LiteralPath $wslExe) {
    if (-not $PlanOnly) {
        $distros = @(& $wslExe --list --quiet 2>$null | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ })
        $ubuntu = $distros | Where-Object { $_ -match '^Ubuntu' } | Select-Object -First 1
        if ($ubuntu) {
            $openfoamDistro = $ubuntu
            $bashrc = & $wslExe -d $ubuntu -- bash -lc 'for p in /usr/lib/openfoam/openfoam14/etc/bashrc /opt/openfoam14/etc/bashrc /usr/lib/openfoam/openfoam13/etc/bashrc /opt/openfoam13/etc/bashrc; do if test -r "$p"; then echo "$p"; exit 0; fi; done; exit 1' 2>$null
            if ($LASTEXITCODE -eq 0) { $openfoamBashrc = ([string]$bashrc).Trim() }
        }
    } else {
        Write-Host 'PLAN: inspect an installed Ubuntu WSL distribution for OpenFOAM'
    }
}
if (-not $openfoamBashrc) {
    Write-Warning 'OpenFOAM needs WSL 2, Ubuntu, and OpenFOAM installed separately. CAD and Sculta geometry remain available without it.'
}

Write-Step 'Prepare local configuration and database'
Initialize-EnvFile '.env' '.env.example'
Initialize-EnvFile 'backend/orchestration/.env' 'backend/orchestration/.env.example'
Initialize-EnvFile 'backend/rag_system/.env' 'backend/rag_system/.env.example'
Initialize-EnvFile 'frontend/.env.local' 'frontend/.env.example'
if (-not $PlanOnly) {
    Set-EnvValue 'backend/orchestration/.env' 'SCULTA_CMD' $scultaExe
    Set-EnvValue 'backend/orchestration/.env' 'FREECAD_CMD' ([string]$freecadExe)
    Set-EnvValue 'backend/orchestration/.env' 'GMSH_CMD' ([string]$gmshExe)
    Set-EnvValue 'backend/orchestration/.env' 'CCX_CMD' ([string]$ccxExe)
    Set-EnvValue 'backend/orchestration/.env' 'OPENFOAM_WSL_EXE' $(if ($openfoamBashrc) { $wslExe } else { '' })
    Set-EnvValue 'backend/orchestration/.env' 'OPENFOAM_WSL_DISTRO' $openfoamDistro
    Set-EnvValue 'backend/orchestration/.env' 'OPENFOAM_BASHRC' $openfoamBashrc
    $runtimeDb = Join-Path $repoRoot 'data\orchestrator.db'
    if (-not (Test-Path -LiteralPath $runtimeDb) -and (Test-Path -LiteralPath $snapshot)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $runtimeDb) | Out-Null
        Copy-Item -LiteralPath $snapshot -Destination $runtimeDb
    }
}

$llmProvider = Get-EnvValue 'backend/orchestration/.env' 'LLM_PROVIDER' 'ollama'
$llmModel = Get-EnvValue 'backend/orchestration/.env' 'LLM_MODEL' 'gemma3:4b'
if ($llmProvider -eq 'ollama') {
    Write-Step 'Prepare the configured local language model'
    $ollama = Get-Command ollama.exe -ErrorAction SilentlyContinue
    if (-not $ollama) {
        Invoke-WingetInstall 'Ollama.Ollama'
        if (-not $PlanOnly) {
            $ollamaCandidates = @(
                (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'),
                (Join-Path $env:ProgramFiles 'Ollama\ollama.exe')
            )
            $ollamaPath = $ollamaCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
            if ($ollamaPath) { $env:PATH = (Split-Path -Parent $ollamaPath) + ';' + $env:PATH }
            $ollama = Get-Command ollama.exe -ErrorAction SilentlyContinue
            if (-not $ollama) { throw 'Ollama was installed. Reopen PowerShell and rerun this script.' }
        }
    }
    if ($PlanOnly) {
        Write-Host "PLAN: ensure Ollama serves and pull the configured model '$llmModel'"
    } elseif (-not $SkipLocalModelDownload) {
        $ollamaExe = $ollama.Source
        $serverReady = $false
        try {
            $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2
            $serverReady = $true
        } catch { $serverReady = $false }
        if (-not $serverReady) {
            $ollamaOut = Join-Path $repoRoot '.runlogs\ollama-install.out.log'
            $ollamaErr = Join-Path $repoRoot '.runlogs\ollama-install.err.log'
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ollamaOut) | Out-Null
            Start-Process -FilePath $ollamaExe -ArgumentList 'serve' -WindowStyle Hidden `
                -RedirectStandardOutput $ollamaOut -RedirectStandardError $ollamaErr | Out-Null
            $deadline = (Get-Date).AddSeconds(30)
            do {
                Start-Sleep -Seconds 1
                try {
                    $null = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2
                    $serverReady = $true
                } catch { $serverReady = $false }
            } while (-not $serverReady -and (Get-Date) -lt $deadline)
        }
        if (-not $serverReady) { throw 'Ollama did not become ready at http://127.0.0.1:11434.' }
        $modelList = & $ollamaExe list 2>$null | Out-String
        if ($modelList -notmatch [regex]::Escape($llmModel)) {
            & $ollamaExe pull $llmModel
            if ($LASTEXITCODE -ne 0) { throw "Ollama failed to download model '$llmModel'." }
        }
    } else {
        Write-Warning "Skipped model download. Run 'ollama pull $llmModel' before using AI requirements chat."
    }
}

Write-Step 'Install Python and JavaScript dependencies'
$servicePython = Join-Path $repoRoot '.venv-engineering\Scripts\python.exe'
if (-not $PlanOnly) {
    if (-not (Test-Path -LiteralPath $servicePython)) {
        & $python310 -m venv (Join-Path $repoRoot '.venv-engineering')
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the engineering Python environment.' }
    }
    Invoke-Checked $servicePython @('-m', 'pip', 'install', '--upgrade', 'pip') 'pip upgrade'
    Invoke-Checked $servicePython @('-m', 'pip', 'install', '-r', (Join-Path $repoRoot 'requirements-engineering.txt')) 'engineering Python dependency install'
    Push-Location (Join-Path $repoRoot 'frontend')
    try { Invoke-Checked $npm.Source @('ci') 'frontend npm ci' }
    finally { Pop-Location }
    Push-Location (Join-Path $repoRoot 'frontend\engineering-studio')
    try { Invoke-Checked $npm.Source @('ci') 'engineering studio npm ci' }
    finally { Pop-Location }
} else {
    Write-Host 'PLAN: create .venv-engineering with Python 3.10 and install requirements-engineering.txt'
    Write-Host 'PLAN: run npm ci in frontend and frontend/engineering-studio'
}

Write-Host "`nEngineering setup complete. Start the app with: .\scripts\start-engineering.ps1" -ForegroundColor Green
Write-Host 'Only credentials or provider-specific local values need manual editing in the generated .env files.'
