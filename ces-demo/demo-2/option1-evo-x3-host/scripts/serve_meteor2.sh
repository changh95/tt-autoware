#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# serve_meteor2.sh - Lifecycle manager for the METEOR-2 FastAPI/uvicorn inference server
# on BOS Eagle-N A0 (5x4 worker grid, /dev/bos/0) attached to GMKtec EVO-X3 via OCuLink.
#
# Usage:
#   ./scripts/serve_meteor2.sh <command> [options]
#
# Commands:
#   preflight     Verify host KMD, /dev/bos/0, 1 GiB hugepages, Docker image, tt-metal-e2, and free NPU ownership
#   start         Start dedicated server container (ttaw-bos-meteor2-server) and wait until GET /health == ok
#   stop          Gracefully stop server container (SIGTERM via `docker stop -t 30`; NEVER kill -9 / docker kill)
#   status        Show container state, /dev/bos/0 ownership, and live /health summary
#   health        Fetch raw JSON from GET http://127.0.0.1:<port>/health
#   smoke         Run full smoke & FP32 reference accuracy check (synthetic_8cam) against the running server
#   bench         Run standalone bos_bench.py accuracy + determinism + latency benchmark (requires NPU free)
#   logs          Print recent server logs (`--follow` to stream)
#
# Options:
#   --variant gather|npu     METEOR-2 form (default: gather)
#   --fused 1|0              Enable fused megakernels (default: 1 = Wave 1-4I rb3 v5, ~95 ms device)
#   --port PORT              HTTP listen port on host (default: 20000)
#   --wait SEC               Seconds to wait for /health == ok on start (default: 360)
#   --image IMAGE            BOS runtime Docker image (default: bos-a0-dev:ubuntu22.04)
#   --tt-metal-dir DIR       Host path to built tt-metal-e2 (auto-detected if omitted)
#   --hf-cache-dir DIR       Host Hugging Face cache dir (auto-detected if omitted)
#   --tt-cache-dir DIR       Persistent host tt-metal JIT kernel cache dir
#   --name NAME              Docker container name (default: ttaw-bos-meteor2-server)
#   --follow                 Stream logs (for `logs` command)
#   --iters N                Benchmark iterations (for `bench` command; default: 10)
#   -h, --help               Show this help text
#
# Safety Rules (enforced):
#   * NEVER runs assert_npu_reset.
#   * NEVER starts two NPU processes concurrently (refuses with exit 3 if another process owns /dev/bos/0).
#   * NEVER uses `kill -9` or `docker kill` (graceful SIGTERM / `docker stop -t 30` only).
#   * Mounts meteor2/ read-only (:ro) with PYTHONDONTWRITEBYTECODE=1 so the git tree stays spotless.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPTION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
METEOR2_DIR="$OPTION_DIR/meteor2"

CMD="${1:-}"
if [[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]]; then
  sed -n '3,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
  exit 0
fi
shift

VARIANT="${METEOR2_VARIANT:-gather}"
FUSED="${METEOR2_FUSED:-1}"
PORT="${METEOR2_PORT:-20000}"
WAIT_S=360
IMAGE="${BOS_A0_IMAGE:-bos-a0-dev:ubuntu22.04}"
TT_METAL_DIR="${BOS_TT_METAL_DIR:-}"
HF_CACHE_DIR="${BOS_HF_CACHE_DIR:-}"
TT_CACHE_DIR="${BOS_TT_CACHE_DIR:-$HOME/.cache/tt-autoware/bos-a0-tt-metal-cache}"
CONTAINER_NAME="${BOS_SERVER_CONTAINER:-ttaw-bos-meteor2-server}"
FOLLOW=0
BENCH_ITERS=10

log() { printf '[bos-meteor2 %s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf '[bos-meteor2] ERROR: %b\n' "$1" >&2; exit "${2:-1}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)      VARIANT="${2:?}"; shift 2 ;;
    --fused)        FUSED="${2:?}"; shift 2 ;;
    --port)         PORT="${2:?}"; shift 2 ;;
    --wait)         WAIT_S="${2:?}"; shift 2 ;;
    --image)        IMAGE="${2:?}"; shift 2 ;;
    --tt-metal-dir) TT_METAL_DIR="${2:?}"; shift 2 ;;
    --hf-cache-dir) HF_CACHE_DIR="${2:?}"; shift 2 ;;
    --tt-cache-dir) TT_CACHE_DIR="${2:?}"; shift 2 ;;
    --name)         CONTAINER_NAME="${2:?}"; shift 2 ;;
    --follow|-f)    FOLLOW=1; shift ;;
    --iters)        BENCH_ITERS="${2:?}"; shift 2 ;;
    -h|--help)      sed -n '3,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)              die "Unknown option: $1" 2 ;;
  esac
done

case "$VARIANT" in gather|npu) ;; *) die "--variant must be gather or npu" 2 ;; esac
case "$FUSED" in 0|1) ;; *) die "--fused must be 0 or 1" 2 ;; esac
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT >= 1024 && PORT <= 65535 )) || die "--port must be 1024..65535" 2

# Auto-detect tt-metal-e2 and HF cache directories
if [[ -z "$TT_METAL_DIR" ]]; then
  for cand in \
    "$HOME/experiments/BOS/tt-metal-e2" \
    "$HOME/BOS/tt-metal-e2" \
    "/opt/bos/tt-metal-e2"; do
    if [[ -d "$cand/python_env" ]]; then
      TT_METAL_DIR="$cand"
      break
    fi
  done
fi

if [[ -z "$HF_CACHE_DIR" ]]; then
  for cand in \
    "$HOME/experiments/BOS/.hf_cache" \
    "${HF_HOME:-$HOME/.cache/huggingface}" \
    "$HOME/.cache/huggingface"; do
    if [[ -d "$cand/hub/models--AutowareFoundation--meteor2" ]]; then
      HF_CACHE_DIR="$cand"
      break
    fi
  done
  HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
fi

# Detect any process currently holding /dev/bos/0 or running METEOR-2 / ttnn inside another container
find_npu_holders() {
  local holders=()
  if command -v fuser >/dev/null 2>&1 && [[ -e /dev/bos/0 ]]; then
    local pids
    pids="$(fuser /dev/bos/0 2>/dev/null || true)"
    for p in $pids; do
      holders+=("host-pid:${p}($(ps -p "$p" -o comm= 2>/dev/null || echo unknown))")
    done
  fi
  if command -v docker >/dev/null 2>&1; then
    local cid cname devs top_out
    while read -r cid cname; do
      [[ -z "$cid" ]] && continue
      [[ "$cname" == "$CONTAINER_NAME" ]] && continue
      devs="$(docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$cid" 2>/dev/null || true)"
      if [[ "$devs" == *"/dev/bos"* ]]; then
        top_out="$(docker top "$cid" -eo pid,args 2>/dev/null | grep -E 'uvicorn|tt_meteor2|bos_bench|ttnn|meteor2' | grep -v grep || true)"
        if [[ -n "$top_out" ]]; then
          holders+=("container:${cname}(${top_out%%$'\n'*})")
        fi
      fi
    done < <(docker ps --format '{{.ID}} {{.Names}}' 2>/dev/null || true)
  fi
  if [[ "${#holders[@]}" -gt 0 ]]; then
    printf '%s\n' "${holders[@]}"
  fi
}

port_in_use() {
  if command -v ss >/dev/null 2>&1; then
    local out
    out="$(ss -tln "sport = :$PORT" 2>/dev/null | tail -n +2 || true)"
    grep -q ":$PORT" <<<"$out"
  else
    curl -fsS -m 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1
  fi
}

container_running() {
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)" == "true" ]]
}

do_preflight() {
  local ok=1
  check_ok()   { printf '  [PASS] %s\n' "$*"; }
  check_warn() { printf '  [WARN] %s\n' "$*"; }
  check_fail() { printf '  [FAIL] %s\n' "$*"; ok=0; }

  echo "=== BOS Eagle-N A0 / EVO-X3 Preflight ==="
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    check_ok "Docker daemon reachable ($(docker version --format '{{.Server.Version}}' 2>/dev/null || echo ok))"
  else
    check_fail "Docker daemon not reachable (check docker group / service)"
  fi

  if [[ -e /dev/bos/0 ]]; then
    check_ok "NPU device node present: $(ls -l /dev/bos/0)"
  else
    check_fail "/dev/bos/0 missing (check bos-kmd DKMS & OCuLink connection; run host/setup_evo_x3_host.sh)"
  fi

  if grep -q '^bos ' /proc/modules 2>/dev/null; then
    check_ok "Kernel module 'bos' loaded ($(dkms status 2>/dev/null | grep '^bos/' || echo active))"
  else
    check_fail "Kernel module 'bos' not loaded"
  fi

  if grep -q 'pci=noats' /proc/cmdline 2>/dev/null; then
    check_fail "FORBIDDEN 'pci=noats' detected in /proc/cmdline (causes OCuLink DMA deadlock)"
  else
    check_ok "Kernel cmdline clean (no pci=noats)"
  fi

  local nr_hp free_hp
  nr_hp="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo 0)"
  free_hp="$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages 2>/dev/null || echo 0)"
  if grep -q ' /dev/hugepages-1G ' /proc/mounts 2>/dev/null && (( nr_hp >= 1 )); then
    check_ok "/dev/hugepages-1G mounted (nr_hugepages=${nr_hp}, free_hugepages=${free_hp})"
  else
    check_fail "/dev/hugepages-1G missing or nr_hugepages=0 (run host/setup_evo_x3_host.sh and reboot)"
  fi

  if docker image inspect "$IMAGE" >/dev/null 2>&1; then
    check_ok "BOS runtime image present: $IMAGE"
  else
    check_fail "BOS runtime image '$IMAGE' missing (build from docker/Dockerfile.bos-a0)"
  fi

  if [[ -n "$TT_METAL_DIR" && -x "$TT_METAL_DIR/python_env/bin/python3" ]]; then
    check_ok "tt-metal-e2 python_env present: $TT_METAL_DIR"
  else
    check_fail "tt-metal-e2 python_env not found (set --tt-metal-dir or BOS_TT_METAL_DIR)"
  fi

  if [[ -d "$HF_CACHE_DIR/hub/models--AutowareFoundation--meteor2" ]]; then
    check_ok "METEOR-2 weights cached: $HF_CACHE_DIR"
  else
    check_warn "METEOR-2 weights not yet cached in $HF_CACHE_DIR (will download from Hugging Face on first start)"
  fi

  local holders
  holders="$(find_npu_holders || true)"
  if [[ -n "$holders" ]]; then
    check_warn "Another NPU user is currently active on /dev/bos/0: ${holders//$'\n'/; }"
  else
    check_ok "/dev/bos/0 has no conflicting active NPU process"
  fi

  if container_running; then
    check_ok "Server container '$CONTAINER_NAME' is currently RUNNING"
  else
    check_ok "Server container '$CONTAINER_NAME' is stopped (ready to start)"
  fi

  [[ "$ok" -eq 1 ]] && return 0 || return 3
}

do_start() {
  if container_running; then
    local body
    body="$(curl -fsS -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)"
    if grep -q '"status" *: *"ok"' <<<"$body"; then
      log "Server '$CONTAINER_NAME' is already running and healthy on :${PORT}"
      printf '%s\n' "$body"
      return 0
    fi
    die "Container '$CONTAINER_NAME' is running but :${PORT}/health is not ok; inspect with '$0 logs' or stop first with '$0 stop'" 3
  fi

  [[ -e /dev/bos/0 ]] || die "/dev/bos/0 not found; run '$0 preflight'" 3
  [[ -n "$TT_METAL_DIR" && -x "$TT_METAL_DIR/python_env/bin/python3" ]] || die "tt-metal-e2 not found; pass --tt-metal-dir DIR" 3
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Docker image '$IMAGE' not found; build from docker/Dockerfile.bos-a0" 3

  local holders
  holders="$(find_npu_holders || true)"
  if [[ -n "$holders" ]]; then
    die "REFUSED: another process owns /dev/bos/0 (never run two NPU processes concurrently):\n  ${holders}\nStop it gracefully with SIGTERM first (NEVER kill -9 or assert_npu_reset)." 3
  fi
  if port_in_use; then
    die "REFUSED: TCP port ${PORT} is already in use on host. Stop the existing server gracefully or pass --port." 3
  fi

  mkdir -p "$HF_CACHE_DIR" "$TT_CACHE_DIR"
  docker rm "$CONTAINER_NAME" >/dev/null 2>&1 || true

  log "Starting '$CONTAINER_NAME' (variant=${VARIANT}, fused=${FUSED}, dispatch=worker, port=${PORT})"
  log "  meteor2    : $METEOR2_DIR (mounted :ro)"
  log "  tt-metal   : $TT_METAL_DIR"
  log "  hf cache   : $HF_CACHE_DIR"
  log "  jit cache  : $TT_CACHE_DIR"

  docker run -d \
    --name "$CONTAINER_NAME" \
    --init \
    --network host \
    --ipc host \
    --stop-timeout 30 \
    --cap-add ALL \
    --security-opt seccomp=unconfined \
    --security-opt apparmor=unconfined \
    --device /dev/bos/0:/dev/bos/0 \
    -v /dev/hugepages-1G:/dev/hugepages-1G \
    -v /sys/bus/pci/devices/:/sys/bus/pci/devices/ \
    -v /dev/mem:/dev/mem \
    -v "$TT_METAL_DIR:/workspace/tt-metal-e2" \
    -v "$METEOR2_DIR:/workspace/meteor2:ro" \
    -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
    -v "$TT_CACHE_DIR:/root/.cache/tt-metal-cache" \
    -w /workspace/tt-metal-e2 \
    -e ARCH_NAME=blackhole \
    -e TT_METAL_HOME=/workspace/tt-metal-e2 \
    -e HF_HOME=/root/.cache/huggingface \
    -e PATH=/workspace/tt-metal-e2/python_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e PYTHONPATH=/workspace/meteor2:/workspace/tt-metal-e2 \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e METEOR2_VARIANT="$VARIANT" \
    -e METEOR2_FUSED="$FUSED" \
    -e METEOR2_DISPATCH=worker \
    -e METEOR2_NUM_CQS=1 \
    -e OPENBLAS_NUM_THREADS=1 \
    -e OMP_NUM_THREADS=1 \
    -e MKL_NUM_THREADS=1 \
    "$IMAGE" \
    /workspace/tt-metal-e2/python_env/bin/python3 -B -m uvicorn \
      --host 0.0.0.0 --port "$PORT" --lifespan on tt_meteor2.server.app:app >/dev/null

  log "Waiting up to ${WAIT_S}s for GET http://127.0.0.1:${PORT}/health == ok ..."
  local start_s now_s elapsed body
  start_s="$(date +%s)"
  while :; do
    if ! container_running; then
      log "ERROR: Server container '$CONTAINER_NAME' exited unexpectedly during startup. Last 40 log lines:"
      docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
      return 4
    fi
    body="$(curl -fsS -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)"
    if grep -q '"status" *: *"ok"' <<<"$body"; then
      elapsed=$(( $(date +%s) - start_s ))
      log "READY in ${elapsed}s! /health -> $body"
      return 0
    fi
    if grep -q '"status" *: *"error"' <<<"$body"; then
      log "ERROR: Server reported error in /health: $body"
      docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
      return 4
    fi
    now_s="$(date +%s)"
    elapsed=$(( now_s - start_s ))
    if (( elapsed >= WAIT_S )); then
      log "ERROR: Timed out after ${WAIT_S}s waiting for /health == ok. Last 30 log lines:"
      docker logs --tail 30 "$CONTAINER_NAME" >&2 || true
      return 4
    fi
    if (( elapsed > 0 && elapsed % 15 == 0 )); then
      log "  still booting (${elapsed}s/${WAIT_S}s): loading weights / compiling Tensix kernels / capturing trace ..."
    fi
    sleep 2
  done
}

do_stop() {
  if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    if container_running; then
      log "Gracefully stopping '$CONTAINER_NAME' (SIGTERM via docker stop -t 30) ..."
      docker stop -t 30 "$CONTAINER_NAME" >/dev/null
    fi
    docker rm "$CONTAINER_NAME" >/dev/null 2>&1 || true
    log "Stopped and removed '$CONTAINER_NAME'."
  else
    log "Container '$CONTAINER_NAME' does not exist (already stopped)."
  fi
}

do_status() {
  echo "Container : $CONTAINER_NAME ($(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || echo 'absent'))"
  echo "Endpoint  : http://127.0.0.1:${PORT}/health"
  local body
  body="$(curl -fsS -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)"
  if [[ -n "$body" ]]; then
    echo "Health    : $body"
  else
    echo "Health    : unreachable"
  fi
  local holders
  holders="$(find_npu_holders || true)"
  echo "Other NPU : ${holders:-none}"
}

do_health() {
  curl -fsS -m 5 "http://127.0.0.1:${PORT}/health"
  echo ""
}

do_smoke() {
  python3 -B "$METEOR2_DIR/tt_meteor2/server/smoke_test.py" \
    --url "http://127.0.0.1:${PORT}" \
    --wait 30 \
    --expect-dispatch worker \
    --expect-grid 5x4
}

do_bench() {
  if container_running; then
    die "REFUSED: server '$CONTAINER_NAME' is currently holding /dev/bos/0. Stop it first ('$0 stop') before running bos_bench.py." 3
  fi
  local holders
  holders="$(find_npu_holders || true)"
  if [[ -n "$holders" ]]; then
    die "REFUSED: another process owns /dev/bos/0: ${holders}" 3
  fi
  mkdir -p "$HF_CACHE_DIR" "$TT_CACHE_DIR"
  log "Running bos_bench.py on BOS Eagle-N A0 (variant=${VARIANT}, fused=${FUSED}, iters=${BENCH_ITERS}) ..."
  docker run --rm --init \
    --network host \
    --ipc host \
    --cap-add ALL \
    --security-opt seccomp=unconfined \
    --security-opt apparmor=unconfined \
    --device /dev/bos/0:/dev/bos/0 \
    -v /dev/hugepages-1G:/dev/hugepages-1G \
    -v /sys/bus/pci/devices/:/sys/bus/pci/devices/ \
    -v /dev/mem:/dev/mem \
    -v "$TT_METAL_DIR:/workspace/tt-metal-e2" \
    -v "$METEOR2_DIR:/workspace/meteor2:ro" \
    -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
    -v "$TT_CACHE_DIR:/root/.cache/tt-metal-cache" \
    -w /workspace/tt-metal-e2 \
    -e ARCH_NAME=blackhole \
    -e TT_METAL_HOME=/workspace/tt-metal-e2 \
    -e HF_HOME=/root/.cache/huggingface \
    -e PATH=/workspace/tt-metal-e2/python_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e PYTHONPATH=/workspace/meteor2:/workspace/tt-metal-e2 \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e METEOR2_VARIANT="$VARIANT" \
    -e METEOR2_FUSED="$FUSED" \
    -e METEOR2_DISPATCH=worker \
    -e METEOR2_NUM_CQS=1 \
    -e OPENBLAS_NUM_THREADS=1 \
    -e OMP_NUM_THREADS=1 \
    -e MKL_NUM_THREADS=1 \
    "$IMAGE" \
    /workspace/tt-metal-e2/python_env/bin/python3 -B /workspace/meteor2/scripts/bos_bench.py \
      --variant "$VARIANT" --iters "$BENCH_ITERS" --device-iters "$BENCH_ITERS"
}

do_logs() {
  if [[ "$FOLLOW" -eq 1 ]]; then
    docker logs -f --tail 100 "$CONTAINER_NAME"
  else
    docker logs --tail 100 "$CONTAINER_NAME"
  fi
}

case "$CMD" in
  preflight) do_preflight ;;
  start)     do_start ;;
  stop)      do_stop ;;
  status)    do_status ;;
  health)    do_health ;;
  smoke)     do_smoke ;;
  bench)     do_bench ;;
  logs)      do_logs ;;
  *)         die "Unknown command '$CMD' (expected: preflight|start|stop|status|health|smoke|bench|logs)" 2 ;;
esac
