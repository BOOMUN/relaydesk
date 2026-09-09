$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$healthUrl = "http://127.0.0.1:8000/api/health"
$frontendDist = Join-Path $projectRoot "frontend\dist\index.html"
$logDir = Join-Path $projectRoot "data\logs"
$apiErrorLog = Join-Path $logDir "api.error.log"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

function Write-Step {
    param([string]$Message)
    Write-Host ("[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $Message)
}

function Test-RelayDeskHealthy {
    try {
        $response = Invoke-WebRequest -Uri $healthUrl -UseBasicParsing -TimeoutSec 3
        return ($response.StatusCode -eq 200 -and $response.Content -match '"status"\s*:\s*"ok"')
    }
    catch {
        return $false
    }
}

function Test-DockerEngine {
    & cmd.exe /d /c "docker info >nul 2>&1"
    return ($LASTEXITCODE -eq 0)
}

function Start-EvolutionInfrastructure {
    Write-Step "Starting local infrastructure (Redis / PostgreSQL / Evolution API)..."
    if (-not (Test-DockerEngine)) {
        $dockerDesktopCandidates = @(
            "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe",
            "${env:ProgramFiles(x86)}\Docker\Docker\Docker Desktop.exe"
        )
        $dockerDesktop = $dockerDesktopCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if ($dockerDesktop) {
            Write-Step "Docker Desktop is not running. Starting Docker Desktop..."
            Start-Process -FilePath $dockerDesktop | Out-Null
            for ($attempt = 1; $attempt -le 90; $attempt++) {
                Start-Sleep -Seconds 2
                if (Test-DockerEngine) {
                    break
                }
            }
        }
        if (-not (Test-DockerEngine)) {
            throw "Docker engine is not ready. Please start Docker Desktop manually and run this again."
        }
    }
    & (Join-Path $projectRoot "scripts\start-evolution.ps1")
    Write-Step "Infrastructure is ready (Evolution API http://127.0.0.1:8081, Redis 127.0.0.1:6380)."
}

try {
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    if (-not (Test-Path -LiteralPath $python)) {
        throw "Python virtual environment not found: $python"
    }

    if (-not (Test-Path -LiteralPath $frontendDist)) {
        Write-Step "Frontend build not found. Building frontend..."
        Push-Location (Join-Path $projectRoot "frontend")
        try {
            npm.cmd run build
            if ($LASTEXITCODE -ne 0) {
                throw "Frontend build failed."
            }
        }
        finally {
            Pop-Location
        }
    }

    # Local startup uses SQLite even when .env points to the production database.
    # These variables only affect this process and its child processes.
    $env:AGENTDESK_DATABASE_URL = "sqlite:///./data/agentdesk.db"
    $env:AGENTDESK_AUTH_SECURITY_ENABLED = "false"

    Start-EvolutionInfrastructure

    if (Test-RelayDeskHealthy) {
        Write-Step "RelayDesk is already running."
        Write-Host "http://127.0.0.1:8000" -ForegroundColor Green
        exit 0
    }

    Write-Step "Starting RelayDesk API and background tasks..."
    & (Join-Path $projectRoot "scripts\start-api.ps1")

    Write-Step "Waiting for RelayDesk to become healthy..."
    for ($attempt = 1; $attempt -le 180; $attempt++) {
        if (Test-RelayDeskHealthy) {
            Write-Step "RelayDesk is ready."
            Write-Host "http://127.0.0.1:8000" -ForegroundColor Green
            exit 0
        }
        if ($attempt % 15 -eq 0) {
            Write-Step ("Still waiting for RelayDesk... {0} seconds" -f $attempt)
        }
        Start-Sleep -Seconds 1
    }

    Write-Host "" -ForegroundColor Red
    Write-Host "RelayDesk did not become healthy within 180 seconds." -ForegroundColor Red
    if (Test-Path -LiteralPath $apiErrorLog) {
        Write-Host "API startup log:" -ForegroundColor Yellow
        Get-Content -LiteralPath $apiErrorLog -Tail 60
    }
    exit 1
}
catch {
    Write-Host "" -ForegroundColor Red
    Write-Host ("ERROR: {0}" -f $_.Exception.Message) -ForegroundColor Red
    exit 1
}
