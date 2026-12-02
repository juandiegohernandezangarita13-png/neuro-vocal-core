param(
    [string]$RemoteHost = "51.170.240.239",
    [string]$RemoteUser = "opc",
    [string]$KeyPath = "$env:USERPROFILE\.ssh\oracle_brain.key",
    [string]$RemoteDir = "~/neuro-vocal-core",
    [switch]$ForceBuild,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path -LiteralPath $KeyPath)) {
    throw "No se encontró la llave SSH: $KeyPath"
}

$Target = "${RemoteUser}@${RemoteHost}"
$SshBase = @("-i", $KeyPath, "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes")
$ScpBase = @("-i", $KeyPath, "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes")

Write-Host "[Deploy] 1/4 Sincronizando código hacia ${Target}:${RemoteDir}..."
& ssh @SshBase $Target "mkdir -p ${RemoteDir}/core ${RemoteDir}/neuro_rust_core/src ${RemoteDir}/visualizer_3d ${RemoteDir}/logs ${RemoteDir}/checkpoints"
if ($LASTEXITCODE -ne 0) { throw "Error preparando directorios remotos." }

# Root Python entrypoints
$RootFiles = @("brain_daemon.py", "bench_rtf.py", "llm_peer.py") | ForEach-Object { Join-Path $RepoRoot $_ } | Where-Object { Test-Path $_ }
& scp @ScpBase @RootFiles "${Target}:${RemoteDir}/"
if ($LASTEXITCODE -ne 0) { throw "Error subiendo archivos raíz." }

# core/
$CoreFiles = Get-ChildItem -Path (Join-Path $RepoRoot "core") -Filter "*.py" -File | ForEach-Object { $_.FullName }
& scp @ScpBase @CoreFiles "${Target}:${RemoteDir}/core/"
if ($LASTEXITCODE -ne 0) { throw "Error subiendo core/." }

# neuro_rust_core/
& scp @ScpBase (Join-Path $RepoRoot "neuro_rust_core\Cargo.toml") "${Target}:${RemoteDir}/neuro_rust_core/"
& scp @ScpBase (Join-Path $RepoRoot "neuro_rust_core\src\lib.rs") "${Target}:${RemoteDir}/neuro_rust_core/src/"
if ($LASTEXITCODE -ne 0) { throw "Error subiendo neuro_rust_core/." }

# visualizer_3d/
$VizFiles = @("server.py", "index.html", "style.css", "app.js") | ForEach-Object { Join-Path $RepoRoot "visualizer_3d\$_" } | Where-Object { Test-Path $_ }
& scp @ScpBase @VizFiles "${Target}:${RemoteDir}/visualizer_3d/"
if ($LASTEXITCODE -ne 0) { throw "Error subiendo visualizer_3d/." }

$ForceFlag = if ($ForceBuild) { "1" } else { "0" }
$SkipFlag = if ($SkipBuild) { "1" } else { "0" }

Write-Host "[Deploy] 2/4 Verificando/compilando neuro_rust_core en ARM64 y reiniciando Cerebro A (8766) + Cerebro B (8767) con setsid..."
$RemoteScript = @'
set -euo pipefail
cd ~/neuro-vocal-core
mkdir -p logs checkpoints

PY_BIN=".venv/bin/python"
MATURIN_BIN=".venv/bin/maturin"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3)"
fi
if [ -f "$HOME/.cargo/env" ]; then
  source "$HOME/.cargo/env"
fi

HASH_FILE="neuro_rust_core/.last_arm_build.sha256"
CUR_HASH="$(sha256sum neuro_rust_core/Cargo.toml neuro_rust_core/src/lib.rs | sha256sum | awk '{print $1}')"
OLD_HASH="$(cat "$HASH_FILE" 2>/dev/null || true)"

if [ "__SKIP__" != "1" ] && { [ "__FORCE__" = "1" ] || [ "$CUR_HASH" != "$OLD_HASH" ]; }; then
  echo "[ARM] Cambios detectados en neuro_rust_core -> compilando con RUSTFLAGS='-C target-cpu=native'..."
  (
    cd neuro_rust_core
    if [ -x "../$MATURIN_BIN" ]; then
      VIRTUAL_ENV="$HOME/neuro-vocal-core/.venv" RUSTFLAGS="-C target-cpu=native" "../$MATURIN_BIN" develop --release
    else
      VIRTUAL_ENV="$HOME/neuro-vocal-core/.venv" RUSTFLAGS="-C target-cpu=native" maturin develop --release
    fi
  )
  echo "$CUR_HASH" > "$HASH_FILE"
else
  echo "[ARM] neuro_rust_core sin cambios; se omite recompilación."
fi

echo "[ARM] Reiniciando demonio único Bicameral Estéreo (8766, setsid, RAYON=4)..."
pkill -f "brain_daemon.py" 2>/dev/null || true
sleep 1.2

RAYON_NUM_THREADS=4 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  setsid "$PY_BIN" brain_daemon.py --headless --host 127.0.0.1 --port 8766 \
  --checkpoint checkpoints/brain_live.safetensors --agent-id A \
  </dev/null >logs/brain_a.log 2>&1 &

echo "[ARM] Esperando /status en 8766 (Cerebro Bicameral Unificado)..."
OK_A=0
for i in $(seq 1 45); do
  if curl -fsS http://127.0.0.1:8766/status >/tmp/status_a.json 2>/dev/null; then
    OK_A=1
    break
  fi
  sleep 1
done

if [ "$OK_A" -ne 1 ]; then
  echo "[ARM] ERROR: OK_A=$OK_A"
  echo "--- logs/brain_a.log ---"
  tail -n 40 logs/brain_a.log || true
  exit 1
fi

"$PY_BIN" -c '
import json
d = json.load(open("/tmp/status_a.json"))
print("[OK] Cerebro Bicameral (8766): state={} neurons={} synapses={} callosum_fibers={} bicameral={} rust={} rtf={}".format(
    d.get("state"), d.get("num_neurons"), d.get("num_synapses"), d.get("callosum_fibers"), d.get("bicameral_mode"), d.get("rust_enabled"), d.get("rtf")
))
'
'@

$RemoteScript = $RemoteScript.Replace("__FORCE__", $ForceFlag).Replace("__SKIP__", $SkipFlag).Replace("`r`n", "`n").TrimStart([char]0xFEFF)
$TmpSh = [System.IO.Path]::GetTempFileName()
try {
    [System.IO.File]::WriteAllText($TmpSh, $RemoteScript, [System.Text.UTF8Encoding]::new($false))
    & scp @ScpBase $TmpSh "${Target}:/tmp/neuro_deploy.sh"
    if ($LASTEXITCODE -ne 0) { throw "Error subiendo script remoto." }
    & ssh @SshBase $Target "bash /tmp/neuro_deploy.sh && rm -f /tmp/neuro_deploy.sh"
    if ($LASTEXITCODE -ne 0) { throw "Error durante el despliegue/reinicio remoto en Oracle Cloud." }
} finally {
    Remove-Item -LiteralPath $TmpSh -Force -ErrorAction SilentlyContinue
}

Write-Host "[Deploy] 4/4 Despliegue y verificación completados en Oracle Cloud (8766 único persistente)."
