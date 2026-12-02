param(
    [string]$RemoteHost = "51.170.240.239",
    [string]$RemoteUser = "opc",
    [string]$KeyPath = "$env:USERPROFILE\.ssh\oracle_brain.key",
    [int]$BrainPort = 8766,
    [int]$VizPort = 8765,
    [switch]$NoBrowser,
    [switch]$WithAudioBridge
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path -LiteralPath $KeyPath)) {
    throw "No se encontró la llave SSH: $KeyPath"
}

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $VenvPy) {
    $PyExe = $VenvPy
} else {
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PyCmd) {
        throw "No se encontró Python (.venv ni en PATH)."
    }
    $PyExe = $PyCmd.Source
}

$SshProc = $null
$AudioProc = $null

try {
    Write-Host "[Cloud] Abriendo túnel SSH -> ${RemoteUser}@${RemoteHost} (127.0.0.1:${BrainPort} [Cerebro Bicameral Estéreo])..."
    $SshArgs = @(
        "-i", $KeyPath,
        "-N",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "StrictHostKeyChecking=accept-new",
        "-L", "127.0.0.1:${BrainPort}:127.0.0.1:${BrainPort}",
        "${RemoteUser}@${RemoteHost}"
    )
    $SshProc = Start-Process -FilePath "ssh" -ArgumentList $SshArgs -WindowStyle Hidden -PassThru

    $StatusUrl = "http://127.0.0.1:${BrainPort}/status"
    $Deadline = (Get-Date).AddSeconds(15)
    $Connected = $false
    while ((Get-Date) -lt $Deadline) {
        if ($SshProc.HasExited) {
            throw "El túnel SSH terminó inesperadamente (exit code $($SshProc.ExitCode)). Revisa la llave o conectividad."
        }
        try {
            $Resp = Invoke-WebRequest -Uri $StatusUrl -UseBasicParsing -TimeoutSec 2
            if ($Resp.StatusCode -eq 200) {
                $Connected = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 350
        }
    }

    if (-not $Connected) {
        throw "El túnel SSH abrió, pero brain_daemon.py no responde en $StatusUrl. Ejecuta .\deploy_cloud.ps1 primero."
    }

    Write-Host "[Cloud] Cerebro Bicameral conectado en ws://127.0.0.1:${BrainPort}/ws (Tutor LLM + Audición Estéreo activos)"

    if ($WithAudioBridge) {
        Write-Host "[Cloud] Iniciando puente local de micrófono/altavoz -> 127.0.0.1:${BrainPort}..."
        $AudioArgs = @(
            (Join-Path $RepoRoot "main.py"),
            "--attach-live",
            "--no-tui",
            "--live-host", "127.0.0.1",
            "--live-port", "$BrainPort"
        )
        $AudioProc = Start-Process -FilePath $PyExe -ArgumentList $AudioArgs -WorkingDirectory $RepoRoot -PassThru
    }

    Write-Host "[Cloud] Iniciando frontend local 3D en http://127.0.0.1:${VizPort}/ (Cerebro:${BrainPort} + Tutor LLM)..."
    $VizArgs = @(
        (Join-Path $RepoRoot "visualizer_3d\server.py"),
        "--attach-live",
        "--live-host", "127.0.0.1",
        "--live-port", "$BrainPort",
        "--host", "127.0.0.1",
        "--port", "$VizPort"
    )
    if (-not $NoBrowser) {
        $VizArgs += "--open"
    }

    & $PyExe @VizArgs
} finally {
    if ($AudioProc -and -not $AudioProc.HasExited) {
        Write-Host "[Cloud] Deteniendo puente de audio local..."
        Stop-Process -Id $AudioProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($SshProc -and -not $SshProc.HasExited) {
        Write-Host "[Cloud] Cerrando túnel SSH..."
        Stop-Process -Id $SshProc.Id -Force -ErrorAction SilentlyContinue
    }
}
