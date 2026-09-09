param([switch]$SkipReindex)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)))
$expectedRoot = [IO.Path]::GetFullPath('C:\Users\Administrator\PycharmProjects\agent')
if ($projectRoot -ne $expectedRoot) { throw 'Unexpected deployment directory.' }
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$runtimeDir = Join-Path $projectRoot 'data\runtime'
$logDir = Join-Path $projectRoot 'data\logs'
New-Item -ItemType Directory -Force -Path $runtimeDir, $logDir | Out-Null
Set-Location -LiteralPath $projectRoot

$projectPattern = [regex]::Escape($projectRoot) + '[\\/]'
$ownedProcesses = @(Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match $projectPattern -and
    ($_.CommandLine -match '-m uvicorn backend.app.main:app' -or
     $_.CommandLine -match '-m backend.app.webhook_worker' -or
     $_.CommandLine -match '-m backend.app.knowledge_worker' -or
     $_.CommandLine -match '-m backend.app.knowledge_scheduler')
})
$listener = Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue
if ($listener -and $listener.OwningProcess -notin $ownedProcesses.ProcessId) {
    throw 'Port 8000 belongs to another process. No processes were stopped.'
}

& $pythonPath scripts/optimization_admin.py backup
if ($LASTEXITCODE -ne 0) { throw 'Database backup failed.' }
& $pythonPath scripts/optimization_admin.py probe
if ($LASTEXITCODE -ne 0) { throw 'Model capability check failed; existing API has not been stopped.' }
foreach ($ownedProcess in $ownedProcesses) {
    if (Get-Process -Id $ownedProcess.ProcessId -ErrorAction SilentlyContinue) {
        try { Stop-Process -Id $ownedProcess.ProcessId -ErrorAction Stop }
        catch { if (Get-Process -Id $ownedProcess.ProcessId -ErrorAction SilentlyContinue) { throw } }
    }
}
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    if (-not (Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 500
}
if (Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue) { throw 'Old API port did not close.' }

# Keep the database actually used by the existing local service. The previous
# .env PostgreSQL endpoint is unavailable; switching to it would hide live data.
$envPath = Join-Path $projectRoot '.env'
$envContent = [IO.File]::ReadAllText($envPath)
$localSettings = @{
    AGENTDESK_DATABASE_URL = 'sqlite:///./data/agentdesk.db'
    AGENTDESK_HOST = '127.0.0.1'
    AGENTDESK_PORT = '8000'
    AGENTDESK_SEED_DEMO_DATA = 'false'
    AGENTDESK_ORDER_LOOKUP_ENABLED = 'false'
    AGENTDESK_AGENT_LEARNING_MODE = 'review'
    AGENTDESK_WEBHOOK_PROCESSING_MODE = 'durable'
    AGENTDESK_KNOWLEDGE_QUEUE_MODE = 'redis'
}
foreach ($entry in $localSettings.GetEnumerator()) {
    $line = $entry.Key + '=' + $entry.Value
    $pattern = '(?m)^' + [regex]::Escape($entry.Key) + '=.*$'
    if ([regex]::IsMatch($envContent, $pattern)) {
        $envContent = [regex]::Replace($envContent, $pattern, $line)
    } else {
        $envContent = $envContent.TrimEnd() + "`r`n" + $line + "`r`n"
    }
}
[IO.File]::WriteAllText($envPath, $envContent, [Text.UTF8Encoding]::new($false))
$env:AGENTDESK_DATABASE_URL = 'sqlite:///./data/agentdesk.db'
$env:AGENTDESK_SEED_DEMO_DATA = 'false'
$deploymentId = [guid]::NewGuid().ToString('N')
$env:AGENTDESK_DEPLOYMENT_ID = $deploymentId

& $pythonPath scripts/optimization_admin.py prepare
if ($LASTEXITCODE -ne 0) { throw 'Schema preparation failed.' }
& $pythonPath scripts/optimization_admin.py activate
if ($LASTEXITCODE -ne 0) { throw 'AI profile activation failed.' }
if (-not $SkipReindex) {
    & $pythonPath scripts/optimization_admin.py reindex
    if ($LASTEXITCODE -ne 0) { throw 'Knowledge index rebuild failed.' }
}

$apiProcess = Start-Process -FilePath $pythonPath `
    -ArgumentList '-u', '-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', '8000' `
    -WorkingDirectory $projectRoot -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDir 'api.log') `
    -RedirectStandardError (Join-Path $logDir 'api.error.log') -PassThru
Set-Content -LiteralPath (Join-Path $runtimeDir 'api.pid') -Value $apiProcess.Id -Encoding ascii

$ready = $false
for ($attempt = 0; $attempt -lt 120; $attempt++) {
    try {
        $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2
        if ($health.status -eq 'ok' -and $health.deployment_id -eq $deploymentId) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 500
}
if (-not $ready) { throw 'API did not become healthy. Inspect data/logs/api.error.log.' }

$workerProcess = Start-Process -FilePath $pythonPath `
    -ArgumentList '-u', '-m', 'backend.app.webhook_worker' `
    -WorkingDirectory $projectRoot -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logDir 'webhook-worker.log') `
    -RedirectStandardError (Join-Path $logDir 'webhook-worker.error.log') -PassThru
Set-Content -LiteralPath (Join-Path $runtimeDir 'webhook-worker.pid') -Value $workerProcess.Id -Encoding ascii
Start-Sleep -Seconds 2
$workerProcess.Refresh()
if ($workerProcess.HasExited) { throw 'Webhook worker exited during startup.' }
$workerReady = $false
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    $heartbeatPath = Join-Path $runtimeDir 'webhook-worker-health.json'
    if (Test-Path -LiteralPath $heartbeatPath) {
        try {
            $heartbeat = Get-Content -LiteralPath $heartbeatPath -Raw | ConvertFrom-Json
            if ($heartbeat.deployment_id -eq $deploymentId) { $workerReady = $true; break }
        } catch { }
    }
    Start-Sleep -Milliseconds 500
}
if (-not $workerReady) { throw 'Webhook worker did not report a healthy iteration.' }
$knowledgeProcesses = @{}
foreach ($taskName in @('knowledge_worker', 'knowledge_scheduler')) {
    $taskProcess = Start-Process -FilePath $pythonPath `
        -ArgumentList '-u', '-m', ('backend.app.' + $taskName) `
        -WorkingDirectory $projectRoot -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logDir ($taskName + '.log')) `
        -RedirectStandardError (Join-Path $logDir ($taskName + '.error.log')) -PassThru
    $knowledgeProcesses[$taskName] = $taskProcess.Id
    Set-Content -LiteralPath (Join-Path $runtimeDir ($taskName + '.pid')) -Value $taskProcess.Id -Encoding ascii
    Start-Sleep -Seconds 2
    $taskProcess.Refresh()
    if ($taskProcess.HasExited) { throw ($taskName + ' exited during startup.') }
}
@{ release = 'consultation-v3-20260908'; deployment_id = $deploymentId; deployed_at = (Get-Date).ToString('o'); api_pid = $apiProcess.Id; worker_pid = $workerProcess.Id; knowledge_tasks = $knowledgeProcesses; database = $health.database } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runtimeDir 'deployment.json') -Encoding utf8
Write-Output 'Local API is healthy. Webhook recovery and knowledge synchronization workers started.'
