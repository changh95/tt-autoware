#!/usr/bin/env bash
# ces_serve.sh - Multi-chip-aware server manager for the QuietBox2 CES Demo
#                (VisionPilot 3-in-1 on Chip 0 :20000 + AutoE2E Reactive v1.0 on Chip 2 :20001).
#
# Safety invariants (carried forward from scripts/tt/ttserve.sh and extended for multi-chip p300c):
#   * Per-chip flock file (/tmp/ttaw-ces-chip<N>.lock), held by a detached lock-holder for the
#     entire lifetime of the container (`docker wait`). Chip 0 and Chip 2 run concurrently without
#     blocking each other, while two processes can never open the same chip simultaneously.
#   * Host port published on loopback ONLY (`127.0.0.1:<PORT>`); Docker bridge network (`ttaw`)
#     provides container-to-container URLs (`http://<container>:<PORT>`).
#   * Graceful shutdown ONLY: waits for any active JIT boot to settle, then `docker stop -t 120`
#     (SIGTERM + 120 s grace). NEVER `kill -9`, NEVER `docker kill`, NEVER `tt-smi -r`.
#   * Never reads secrets (`~/.env`, `~/.cache/huggingface/token`).
#
# Usage:
#   ces-demo/demo-1/scripts/ces_serve.sh preflight [vision-pilot|auto-e2e|all] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh start     <vision-pilot|auto-e2e|all> [--wait [SEC]] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh wait      <vision-pilot|auto-e2e|all> [SEC] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh status    [vision-pilot|auto-e2e|all] [--json] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh health    [vision-pilot|auto-e2e|all] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh smoke     <vision-pilot|auto-e2e|all> [-n N] [options]
#   ces-demo/demo-1/scripts/ces_serve.sh stop      <vision-pilot|auto-e2e|all> [options]
#
# Options (override ces-demo/demo-1/config/ces_demo.ini):
#   --config PATH          Path to ces_demo.ini
#   --chip N               Override Blackhole chip index (0..3; single-model commands only)
#   --port P               Override TCP port (single-model commands only)
#   --dispatch MODE        eth | worker | auto (ETH on p150/p300c, worker fallback if ETH conflicts)
#   --num-cqs N            1 | 2 (VisionPilot=1, AutoE2E=2 default)
#   --launcher MODE        docker (default, multi-chip safe) | tt-model
#   --device-select MODE   visible_devices | device_id | all_devices_vis
#   --attach-net NET       Docker bridge network (default from ces_demo.ini: ttaw; "" disables)
#   --wait [SECONDS]       With `start`: wait until /health == ok (default boot_timeout_s)
#   --dry-run              Print planned commands and exit 0 without touching Docker or devices
#   -h, --help             Show this help text
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SELF")"
CES_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_PY="$SCRIPT_DIR/ces_config.py"
CONFIG_FILE="${CES_DEMO_CONFIG:-$CES_ROOT/config/ces_demo.ini}"

CES_HOME="${CES_HOME:-${TTAW_HOME:-$HOME/ttaw-phase0}/ces-demo}"
RUN_DIR="$CES_HOME/run/serve"
LOG_DIR="$CES_HOME/logs/serve"
SHIM_DIR="$RUN_DIR/shim"
CACHE_ROOT="${CES_CACHE_ROOT:-$HOME/.cache/tt-model}"
HF_CACHE_ROOT="${HF_HOME:-$HOME/.cache/huggingface}"
TTM_BIN="${TTM_BIN:-${TTAW_HOME:-$HOME/ttaw-phase0}/venv/tt-model/bin/tt-model}"
if [ -z "${TT_SMI_BIN:-}" ]; then
  if [ -x "$HOME/.tenstorrent-venv/bin/tt-smi" ]; then
    TT_SMI_BIN="$HOME/.tenstorrent-venv/bin/tt-smi"
  else
    TT_SMI_BIN="$(command -v tt-smi 2>/dev/null || true)"
  fi
fi

# CLI overrides
OPT_CHIP=""
OPT_PORT=""
OPT_DISPATCH=""
OPT_NUM_CQS=""
OPT_LAUNCHER=""
OPT_DEVICE_SELECT=""
OPT_ATTACH_NET=""
OPT_ATTACH_NET_SET=0
OPT_WAIT=0
OPT_WAIT_SEC=""
OPT_JSON=0
OPT_SMOKE_N=5
OPT_DRY=0
PF_LOCKED=0

log()  { printf '[ces_serve %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
hlog() { printf '[ces_holder %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die()  { printf '[ces_serve] ERROR: %s\n' "$*" >&2; exit 1; }
now()  { date +%s.%N; }
dur()  { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", b-a}'; }
usage(){ sed -n '2,/^set -euo/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }

# --------------------------------------------------------------------------- config loading
load_host_cfg() {
  local kv
  kv="$(python3 -B "$CONFIG_PY" host --config "$CONFIG_FILE" --shell)" \
    || die "failed to read host config from $CONFIG_FILE"
  eval "$kv"
  ATTACH_NET="${CFG_NETWORK}"
  [ "$OPT_ATTACH_NET_SET" = 1 ] && ATTACH_NET="$OPT_ATTACH_NET"
  LAUNCHER="${OPT_LAUNCHER:-$CFG_DEFAULT_LAUNCHER}"
  DEVICE_SELECT="${OPT_DEVICE_SELECT:-$CFG_DEVICE_SELECT_MODE}"
  EXPECT_KMD="${CES_EXPECT_KMD-${CFG_EXPECT_KMD}}"
  EXPECT_FW="${CES_EXPECT_FW-${CFG_EXPECT_FW}}"
}

load_model_cfg() {
  local target="$1" kv
  unset "${!MOD_@}" 2>/dev/null || true
  kv="$(python3 -B "$CONFIG_PY" model "$target" --config "$CONFIG_FILE" --shell)" \
    || die "unknown CES model: $target"
  eval "$kv"
  M_KEY="$MOD_KEY"
  M_REPO="$MOD_REPO"
  M_PKG="$MOD_PACKAGE"
  M_IMAGE="$MOD_IMAGE"
  M_APP="$MOD_APP"
  M_PROFILE="$MOD_PROFILE"
  M_CONTAINER="$MOD_CONTAINER"
  M_CHIP="${OPT_CHIP:-$MOD_CHIP}"
  M_PORT="${OPT_PORT:-$MOD_PORT}"
  M_ENV_PREFIX="$MOD_ENV_PREFIX"
  M_DISPATCH="${OPT_DISPATCH:-$MOD_DISPATCH}"
  M_NUM_CQS="${OPT_NUM_CQS:-$MOD_NUM_CQS}"
  M_WEIGHTS_REPO="$MOD_WEIGHTS_REPO"
  M_WEIGHTS_REV="$MOD_WEIGHTS_REVISION"
  M_LOCK_FILE="${CFG_CHIP_LOCK_TEMPLATE/\{chip\}/$M_CHIP}"
  M_CACHE_DIR="$CACHE_ROOT/$M_PKG"
  M_STATE_FILE="$RUN_DIR/$M_CONTAINER.state"
  M_VP_NETWORK="${MOD_EXTRA_VP_NETWORK:-}"
  M_VP_FOLD_CACHE="${MOD_EXTRA_VP_FOLD_CACHE:-}"
}

expand_targets() {
  local raw="${1:-all}"
  case "$raw" in
    all) echo "vision-pilot auto-e2e" ;;
    vp|visionpilot|vision_pilot|vision-pilot|vision_pilot-p150) echo "vision-pilot" ;;
    ae|autoe2e|auto_e2e|auto-e2e|auto_e2e-p150) echo "auto-e2e" ;;
    *) die "unknown model target '$raw' (expected vision-pilot, auto-e2e, or all)" ;;
  esac
}

# --------------------------------------------------------------------------- state file helpers
declare -A ST=()
st_load() {
  ST=(); local k v
  [ -f "$M_STATE_FILE" ] || return 0
  while IFS='=' read -r k v; do [ -n "$k" ] && ST["$k"]="$v"; done <"$M_STATE_FILE"
  return 0
}
st_save() {
  mkdir -p "$RUN_DIR"
  local k tmp="$M_STATE_FILE.$$.tmp"
  : >"$tmp"
  for k in "${!ST[@]}"; do printf '%s=%s\n' "$k" "${ST[$k]}" >>"$tmp"; done
  mv -f "$tmp" "$M_STATE_FILE"
}
st_setm() {
  st_load
  local kv
  for kv in "$@"; do ST["${kv%%=*}"]="${kv#*=}"; done
  st_save
}
st_get() { st_load; echo "${ST[${1:?}]:-}"; }

holder_alive() {
  local pid="${1:-}" cmd
  [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  cmd="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
  [[ "$cmd" == *ces_serve.sh*__holder* ]]
}

# --------------------------------------------------------------------------- runtime helpers
health_json() {
  curl -s --max-time 3 "http://127.0.0.1:${M_PORT}/health" 2>/dev/null || true
}

health_status() {
  local j; j="$(health_json)"
  [ -n "$j" ] || { echo unreachable; return; }
  python3 -c 'import json,sys
try: print(json.loads(sys.argv[1]).get("status","?"))
except Exception: print("unparsable")' "$j"
}

container_state() {
  local o
  if o="$(docker inspect -f '{{.State.Status}}' "$M_CONTAINER" 2>&1)"; then echo "$o"
  elif grep -qiE 'no such (object|container)' <<<"$o"; then echo gone
  else echo ERR; fi
}

lock_state_for() {
  local lf="$1"
  [ -e "$lf" ] || { echo "free (no lock file yet)"; return; }
  local ino line
  ino="$(stat -c %i "$lf")"
  line="$(awk -v ino="$ino" '$2=="FLOCK" { split($6,a,":"); if (a[3]==ino) { print "held (" $4 ", pid " $5 ")"; exit } }' /proc/locks)"
  echo "${line:-free}"
}

lock_fd_leak() {
  local lf="$1" f lid
  [ -e "$lf" ] || return 1
  lid="$(stat -L -c '%d:%i' "$lf" 2>/dev/null)" || return 1
  for f in /proc/$$/fd/*; do
    [ "${f##*/}" -gt 2 ] 2>/dev/null || continue
    [ "$(stat -L -c '%d:%i' "$f" 2>/dev/null || true)" = "$lid" ] && { echo "${f##*/}"; return 0; }
  done
  return 1
}

jit_bytes() {
  local b
  b="$(du -sb "$M_CACHE_DIR" 2>/dev/null | awk '{print $1}' || true)"
  echo "${b:-0}"
}

fmt_bytes() {
  awk -v b="${1:-0}" 'BEGIN{split("B KB MB GB TB",u); i=1; while (b>=1024 && i<5) {b/=1024; i++} printf "%.1f %s", b, u[i]}'
}

make_loopback_shim() {
  mkdir -p "$SHIM_DIR"
  local real tmp
  real="$(command -v docker)" || die "docker not found on PATH"
  tmp="$SHIM_DIR/docker.$$.tmp"
  cat >"$tmp" <<EOF
#!/usr/bin/env bash
# Generated by ces_serve.sh: pins published port of \`docker run\` to 127.0.0.1.
REAL='$real'
if [ "\${1:-}" = run ]; then
  args=(); prev=""
  for a in "\$@"; do
    if [ "\$prev" = --publish ] || [ "\$prev" = -p ]; then
      [[ "\$a" =~ ^[0-9]+:[0-9]+(/[a-z]+)?\$ ]] && a="127.0.0.1:\$a"
    elif [[ "\$a" =~ ^--publish=[0-9]+:[0-9]+(/[a-z]+)?\$ ]]; then
      a="--publish=127.0.0.1:\${a#--publish=}"
    fi
    args+=("\$a"); prev="\$a"
  done
  exec "\$REAL" "\${args[@]}"
fi
exec "\$REAL" "\$@"
EOF
  chmod +x "$tmp"; mv -f "$tmp" "$SHIM_DIR/docker"
}

# Build the exact `docker run` command array (stored in global DOCKER_CMD) for launcher=docker.
# Verified on QuietBox2 (p300c x2, Docker 29.9.2): keep host minor node `/dev/tenstorrent/<chip>`
# so UMD's `/dev/shm` mutexes (`CHIP_IN_USE_<chip>_PCIe`) stay isolated under `--ipc host`, while
# `TT_METAL_VISIBLE_DEVICES=0` selects logical device 0 (the single mapped chip inside the container).
build_docker_run_cmd() {
  DOCKER_CMD=(
    docker run -d
    --name "$M_CONTAINER"
    --init
    --user "$(id -u):$(id -g)"
    --ipc host
    --stop-signal SIGTERM
    --stop-timeout "${CFG_STOP_GRACE_S}"
    --publish "127.0.0.1:${M_PORT}:${M_PORT}"
    --mount "type=bind,src=/dev/hugepages-1G,dst=/dev/hugepages-1G"
    --volume "${HF_CACHE_ROOT}:/hf"
    --env "HF_HOME=/hf"
    --volume "${M_CACHE_DIR}/cache:/cache"
    --env "TT_METAL_CACHE=/cache"
    --volume "${M_CACHE_DIR}/weights:/weight-cache"
    --env "TT_DIT_CACHE_DIR=/weight-cache"
    --volume "${M_CACHE_DIR}/tensors:/tensor-cache"
    --env "TT_CACHE_PATH=/tensor-cache"
    --env "HF_HUB_DISABLE_IMPLICIT_TOKEN=1"
    --env "HF_MODEL=${M_WEIGHTS_REPO}"
    --env "TT_MODEL_WEIGHTS_REVISION=${M_WEIGHTS_REV}"
    --env "MESH_DEVICE=P150"
    --env "TT_MESH_GRAPH_DESC_PATH=/opt/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"
    --env "TT_MESH_SHAPE=1x1"
    --env "${M_ENV_PREFIX}_DISPATCH=${M_DISPATCH}"
    --env "${M_ENV_PREFIX}_NUM_CQS=${M_NUM_CQS}"
    --env "OMP_WAIT_POLICY=PASSIVE"
    --env "GOMP_SPINCOUNT=0"
    --env "OMP_NUM_THREADS=2"
    --env "MKL_NUM_THREADS=2"
    --env "OPENBLAS_NUM_THREADS=2"
  )
  # Pin Chip 0/1 model containers off Dual-CARLA's exclusive cores (Chip 2: 0-2,8-10; Chip 3: 3-5,11-13):
  #   - vision-pilot (Chip 0, latency-sensitive 20+ Hz): core 6 (6,14), isolated from AutoE2E 500ms bursts
  #   - auto-e2e (Chip 1, 100%-core 487ms bursts @ 2 Hz): dedicated core 7 (7,15)
  # Configurable via CES_MODEL_CPUS (set "" to disable).
  local model_cpus=""
  if [ "${CES_MODEL_CPUS+x}" = "x" ]; then
    model_cpus="$CES_MODEL_CPUS"
  elif [ "$(nproc 2>/dev/null || echo 0)" -ge 16 ]; then
    case "$M_CONTAINER" in
      *auto-e2e*) model_cpus="7,15" ;;
      *)          model_cpus="6,14" ;;
    esac
  fi
  if [ -n "$model_cpus" ]; then
    DOCKER_CMD+=(--cpuset-cpus="${model_cpus}")
  fi
  if [ -n "$M_VP_NETWORK" ]; then
    DOCKER_CMD+=(--env "VP_NETWORK=${M_VP_NETWORK}")
  fi
  if [ -n "$M_VP_FOLD_CACHE" ]; then
    DOCKER_CMD+=(--env "VP_FOLD_CACHE=${M_VP_FOLD_CACHE}")
  fi
  if [ -n "$ATTACH_NET" ]; then
    DOCKER_CMD+=(--network "$ATTACH_NET")
  fi
  case "$DEVICE_SELECT" in
    visible_devices)
      # Map ONLY the assigned Blackhole device node preserving its minor index (isolates UMD /dev/shm
      # mutexes across concurrent containers) and select logical device 0 inside the container.
      DOCKER_CMD+=(--device "/dev/tenstorrent/${M_CHIP}:/dev/tenstorrent/${M_CHIP}"
                   --env "TT_METAL_VISIBLE_DEVICES=0")
      ;;
    device_id)
      # Map only the assigned device node and pass its physical index via TT_DEVICE_ID.
      DOCKER_CMD+=(--device "/dev/tenstorrent/${M_CHIP}:/dev/tenstorrent/${M_CHIP}"
                   --env "TT_DEVICE_ID=${M_CHIP}")
      ;;
    all_devices_vis)
      # Map all /dev/tenstorrent nodes and isolate strictly through TT_METAL_VISIBLE_DEVICES.
      DOCKER_CMD+=(--device /dev/tenstorrent:/dev/tenstorrent
                   --env "TT_METAL_VISIBLE_DEVICES=${M_CHIP}")
      ;;
    *)
      die "unsupported device_select_mode: $DEVICE_SELECT"
      ;;
  esac
  DOCKER_CMD+=(
    "$M_IMAGE"
    python -m uvicorn --host 0.0.0.0 --port "$M_PORT" --lifespan on "$M_APP"
  )
}

# --------------------------------------------------------------------------- preflight (chip-scoped!)
preflight_one() {
  local fails=0 v o dev_busy=0 dev_node="/dev/tenstorrent/${M_CHIP}"
  ok()   { printf '  [ ok ] %-13s %s\n' "$1" "$2"; }
  bad()  { printf '  [FAIL] %-13s %s\n' "$1" "$2"; fails=$((fails+1)); }
  note() { printf '  [note] %-13s %s\n' "$1" "$2"; }

  # 1) Real Docker >= min_docker_major
  if v="$(docker version --format '{{.Server.Version}}|{{.Server.Platform.Name}}' 2>&1)"; then
    local ver="${v%%|*}" plat="${v#*|}"
    if [ "${ver%%.*}" -ge "${CFG_MIN_DOCKER_MAJOR}" ] 2>/dev/null && ! grep -qi podman <<<"$plat"; then
      ok docker "server $ver ($plat)"
    else
      bad docker "server '$ver' platform '$plat': need real Docker >= ${CFG_MIN_DOCKER_MAJOR}"
    fi
  else
    bad docker "cannot reach Docker daemon: ${v:0:180}"
  fi

  # 2) Image present locally
  if docker image inspect "$M_IMAGE" >/dev/null 2>&1; then
    ok image "$M_IMAGE present"
  else
    bad image "$M_IMAGE not loaded locally (pull via tt-model pull $M_REPO --revision $MOD_REVISION)"
  fi

  # 3) Kernel module tenstorrent
  v="$(modinfo -F version tenstorrent 2>/dev/null || cat /sys/module/tenstorrent/version 2>/dev/null || true)"
  if [ -z "$v" ]; then bad kmd "kernel module 'tenstorrent' not found"
  elif [ -n "$EXPECT_KMD" ] && [ "$v" != "$EXPECT_KMD" ]; then
    bad kmd "tenstorrent $v != expected $EXPECT_KMD (set CES_EXPECT_KMD= to override)"
  else ok kmd "tenstorrent $v"; fi

  # 4) Target chip device node
  if [ -c "$dev_node" ]; then ok device "$dev_node present"
  else bad device "$dev_node missing"; fi

  # 5) 1 GiB hugepages
  if grep -qE '^[^ ]+ /dev/hugepages-1G hugetlbfs ' /proc/mounts; then
    local free total hp=/sys/kernel/mm/hugepages/hugepages-1048576kB
    free="$(cat "$hp/free_hugepages" 2>/dev/null || echo 0)"
    total="$(cat "$hp/nr_hugepages" 2>/dev/null || echo 0)"
    if [ "$free" -ge 1 ]; then ok hugepages "$free/$total 1G pages free (minimum 1 per server)"
    else bad hugepages "0/$total 1G hugepages free"; fi
  else
    bad hugepages "/dev/hugepages-1G not mounted"
  fi

  # 6) Chip-scoped container collision check: ONLY refuse if another container maps THIS chip's device node!
  local any_other_tt=0
  if o="$(docker ps -q 2>/dev/null)"; then
    local id row cname devs conflict="" others=""
    for id in $o; do
      row="$(docker inspect -f '{{.Name}}|{{range .HostConfig.Devices}}{{.PathOnHost}},{{end}}' "$id" 2>/dev/null || true)"
      cname="${row%%|*}"; cname="${cname#/}"; devs="${row#*|}"
      if [ "$cname" = "$M_CONTAINER" ]; then
        conflict+="$cname (same container already running); "
      elif [[ ",$devs," == *",$dev_node,"* ]] || [[ ",$devs," == *",/dev/tenstorrent,"* ]]; then
        conflict+="$cname (maps $dev_node); "
      elif [[ "$devs" == */dev/tenstorrent/* ]]; then
        others+="$cname; "
        any_other_tt=1
      fi
    done
    [ -z "$others" ] || note other-chips "concurrent server(s) on other chips allowed: $others"
    if [ -z "$conflict" ]; then ok chip-iso "no running container holds $dev_node"
    else bad chip-iso "chip conflict on $dev_node: $conflict"; fi
  else
    bad chip-iso "docker ps failed"
  fi

  # 7) fuser on THIS chip only
  if [ -z "$(fuser "$dev_node" 2>/dev/null || true)" ]; then
    ok fuser "$dev_node unused"
  else
    dev_busy=1
    bad fuser "$dev_node in use: $(fuser -v "$dev_node" 2>&1 | tr '\n' ' ')"
  fi

  # 8) Port check
  o="$(ss -ltnH "sport = :${M_PORT}" 2>/dev/null || true)"
  if [ -n "$o" ]; then bad port "tcp/${M_PORT} already listening"
  else ok port "tcp/${M_PORT} free"; fi

  # 9) Docker network check
  if [ -n "$ATTACH_NET" ]; then
    if docker network inspect "$ATTACH_NET" >/dev/null 2>&1; then
      ok network "docker network '$ATTACH_NET' exists"
    else
      bad network "docker network '$ATTACH_NET' missing (create with: docker network create $ATTACH_NET)"
    fi
  fi

  note lock "$M_LOCK_FILE: $(lock_state_for "$M_LOCK_FILE")"

  # 10) Firmware check (only when no Blackhole chip is busy and under momentary flock if unlocked)
  if [ -n "$EXPECT_FW" ] && [ -n "$TT_SMI_BIN" ] && [ -x "$TT_SMI_BIN" ]; then
    if [ "$dev_busy" = 1 ] || [ "$any_other_tt" = 1 ]; then
      note tt-smi "skipped live telemetry (chip busy or concurrent TT container active)"
    else
      local snap="" rc=0
      if [ "$PF_LOCKED" = 1 ]; then
        snap="$(timeout 60 "$TT_SMI_BIN" -s 2>/dev/null)" || rc=$?
      else
        snap="$( ( flock -n 9 || exit 7; timeout 60 "$TT_SMI_BIN" -s 2>/dev/null 9>&- ) 9>>"$M_LOCK_FILE" )" || rc=$?
      fi
      if [ "$rc" = 7 ]; then
        note tt-smi "skipped live telemetry (lock held on chip $M_CHIP)"
      elif [ "$rc" != 0 ] || [ -z "$snap" ]; then
        bad tt-smi "tt-smi -s failed (rc=$rc)"
      else
        local fw
        fw="$(python3 -c 'import json,sys
t=sys.stdin.read(); d=json.loads(t[t.index("{"):])
fws=sorted({str(x.get("firmwares",{}).get("fw_bundle_version","")) for x in d.get("device_info",[])})
print("|".join(fws))' <<<"$snap" 2>/dev/null || true)"
        if [ "$fw" = "$EXPECT_FW" ]; then ok tt-smi "fw_bundle=$fw"
        else bad tt-smi "fw_bundle=$fw != expected $EXPECT_FW (set CES_EXPECT_FW= to override)"; fi
      fi
    fi
  else
    note tt-smi "fw pin skipped (EXPECT_FW='${EXPECT_FW}' tt-smi='${TT_SMI_BIN:-none}')"
  fi
  return "$fails"
}

# --------------------------------------------------------------------------- boot settle & graceful stop
wait_boot_settle() {
  local say="${1:-log}" hs ph waited=0 limit="${CFG_BOOT_STOP_WAIT_S}"
  hs="$(health_status)"
  { [ "$hs" = ok ] || [ "$hs" = error ]; } && return 0
  ph="$(st_get phase)"; [ "$ph" = stopping ] && ph="$(st_get phase_before_stop)"
  [ "$ph" = ready ] && return 0
  "$say" "$M_CONTAINER still booting (/health=$hs): waiting up to ${limit}s before SIGTERM"
  while [ "$waited" -lt "$limit" ]; do
    hs="$(health_status)"
    { [ "$hs" = ok ] || [ "$hs" = error ]; } && break
    [ "$(container_state)" = running ] || break
    sleep 5; waited=$((waited + 5))
    [ $((waited % 60)) -eq 0 ] && "$say" "  $M_CONTAINER booting (${waited}s, /health=$hs)"
  done
}

graceful_stop_container() {
  local say="${1:-log}"
  wait_boot_settle "$say"
  "$say" "graceful SIGTERM: docker stop -t ${CFG_STOP_GRACE_S} $M_CONTAINER"
  docker stop -t "${CFG_STOP_GRACE_S}" "$M_CONTAINER" >/dev/null 2>&1 || true
  docker rm "$M_CONTAINER" >/dev/null 2>&1 || true
}

# --------------------------------------------------------------------------- detached lock-holder
STOPREQ=0; FLOCK_PID=""; WAIT_PID=""
holder_on_signal() {
  STOPREQ=1
  hlog "SIGTERM received: requesting graceful container shutdown (never kill -9)"
  [ -n "$FLOCK_PID" ] && kill "$FLOCK_PID" 2>/dev/null || true
  [ -n "$WAIT_PID" ] && kill "$WAIT_PID" 2>/dev/null || true
  return 0
}
holder_fail() {
  hlog "FAILED: $*"
  st_setm phase=failed "message=$*" "t_exit=$(now)"
  exit "${2:-1}"
}

holder_main() {
  set +e +u
  local target="$1"
  load_host_cfg
  load_model_cfg "$target"
  trap holder_on_signal TERM INT HUP
  st_setm "holder_pid=$$" phase=waiting_lock "t_holder=$(now)"
  hlog "pid $$ waiting for per-chip lock $M_LOCK_FILE (chip $M_CHIP, port $M_PORT)"

  exec {LOCKFD}>>"$M_LOCK_FILE" || holder_fail "cannot open $M_LOCK_FILE" 3
  flock -w "${CFG_LOCK_WAIT_S}" "$LOCKFD" &
  FLOCK_PID=$!
  wait "$FLOCK_PID"; local rc=$?
  while kill -0 "$FLOCK_PID" 2>/dev/null; do wait "$FLOCK_PID"; rc=$?; done
  FLOCK_PID=""
  if [ "$STOPREQ" = 1 ]; then
    hlog "aborted while waiting for lock"; st_setm phase=aborted "t_exit=$(now)"; exit 0
  fi
  [ "$rc" = 0 ] || holder_fail "lock timeout on $M_LOCK_FILE (rc=$rc)" 3
  PF_LOCKED=1
  st_setm "t_lock=$(now)" phase=preflight
  hlog "acquired per-chip lock $M_LOCK_FILE (fd $LOCKFD)"

  preflight_one
  [ $? -eq 0 ] || holder_fail "preflight failed inside lock on chip $M_CHIP" 4
  [ "$STOPREQ" = 1 ] && { hlog "aborted before container start"; st_setm phase=aborted "t_exit=$(now)"; exit 0; }

  mkdir -p "${M_CACHE_DIR}/cache" "${M_CACHE_DIR}/weights" "${M_CACHE_DIR}/tensors" "${HF_CACHE_ROOT}"
  st_setm "t_serve_start=$(now)" phase=serving "jit_bytes_start=$(jit_bytes)"

  if [ "$LAUNCHER" = "docker" ]; then
    build_docker_run_cmd
    hlog "launching container: ${DOCKER_CMD[*]}"
    "${DOCKER_CMD[@]}" {LOCKFD}>&- </dev/null
    rc=$?
    [ "$rc" = 0 ] || holder_fail "docker run failed (rc=$rc)" 5
  else
    make_loopback_shim
    hlog "launching via tt-model serve ($M_REPO --device-id $M_CHIP --port $M_PORT)"
    PATH="$SHIM_DIR:$PATH" TT_MODEL_READY_TIMEOUT="${CFG_BOOT_TIMEOUT_S}" \
      "$TTM_BIN" serve --no-update-check --device-id "$M_CHIP" --port "$M_PORT" --profile "$M_PROFILE" "$M_REPO" \
      {LOCKFD}>&- </dev/null
    rc=$?
    [ "$rc" = 0 ] || holder_fail "tt-model serve failed (rc=$rc)" 5
  fi

  # Wait until /health == ok (or container exits / boot_timeout_s expires)
  local waited=0 hs cs
  while [ "$waited" -lt "${CFG_BOOT_TIMEOUT_S}" ]; do
    [ "$STOPREQ" = 1 ] && break
    cs="$(container_state)"
    [ "$cs" = running ] || { docker logs --tail 60 "$M_CONTAINER" 2>&1 | sed 's/^/[container] /'; holder_fail "container exited during boot ($cs)" 5; }
    hs="$(health_status)"
    if [ "$hs" = ok ]; then break; fi
    if [ "$hs" = error ]; then
      docker logs --tail 60 "$M_CONTAINER" 2>&1 | sed 's/^/[container] /'
      graceful_stop_container hlog
      holder_fail "/health reported error during boot" 5
    fi
    sleep 2; waited=$((waited + 2))
  done

  if [ "$(health_status)" = ok ]; then
    # Verify loopback-only host binding
    local bind b badbind=0
    bind="$(docker port "$M_CONTAINER" "${M_PORT}/tcp" 2>/dev/null | tr '\n' ' ')"
    [ -n "$bind" ] || badbind=1
    for b in $bind; do case "$b" in 127.0.0.1:*) ;; *) badbind=1 ;; esac; done
    if [ "$badbind" = 1 ]; then
      hlog "FAILED: port binding '$bind' is not 127.0.0.1-only; stopping gracefully"
      graceful_stop_container hlog
      holder_fail "non-loopback port bind: $bind" 6
    fi
    if [ -n "$ATTACH_NET" ]; then
      docker network connect "$ATTACH_NET" "$M_CONTAINER" {LOCKFD}>&- >/dev/null 2>&1 || true
    fi
    curl -s --max-time 10 "http://127.0.0.1:${M_PORT}/info" >"$RUN_DIR/$M_CONTAINER.info.json" 2>/dev/null || true
    st_setm phase=ready "port_bind=${bind% }" "t_ready=$(now)" "jit_bytes_ready=$(jit_bytes)" "message="
    hlog "READY: $M_CONTAINER on chip $M_CHIP (${bind% }, net=$ATTACH_NET)"
  elif [ "$STOPREQ" != 1 ]; then
    st_setm phase=boot_timeout "message=ready wait exceeded ${CFG_BOOT_TIMEOUT_S}s; container still running"
    hlog "boot_timeout: keeping lock while container lives; use ces_serve.sh stop $M_KEY"
  fi

  # Hold lock until container disappears
  while :; do
    if [ "$STOPREQ" = 1 ]; then
      if [ "$(container_state)" = running ]; then
        local pb; pb="$(st_get phase)"
        st_setm phase=stopping "phase_before_stop=$pb"
        graceful_stop_container hlog
      fi
      STOPREQ=0
    fi
    cs="$(container_state)"
    [ "$cs" = running ] || break
    docker wait "$M_CONTAINER" {LOCKFD}>&- >"$RUN_DIR/$M_CONTAINER.exitcode" 2>/dev/null &
    WAIT_PID=$!
    wait "$WAIT_PID"
    while kill -0 "$WAIT_PID" 2>/dev/null; do wait "$WAIT_PID"; done
    WAIT_PID=""
  done
  local ec; ec="$(head -n1 "$RUN_DIR/$M_CONTAINER.exitcode" 2>/dev/null || true)"
  hlog "container $M_CONTAINER exited ($cs, code=${ec:-?}); releasing $M_LOCK_FILE"
  st_setm phase=exited "exit_code=${ec:-}" "t_exit=$(now)"
  exit 0
}

# --------------------------------------------------------------------------- commands
cmd_preflight() {
  local t rc=0
  for t in $(expand_targets "${1:-all}"); do
    load_model_cfg "$t"
    log "preflight $M_KEY (chip=$M_CHIP, port=$M_PORT, dispatch=$M_DISPATCH, launcher=$LAUNCHER)"
    if [ "$OPT_DRY" = 1 ]; then
      echo "  [dry-run] would check docker, $M_IMAGE, KMD=$EXPECT_KMD, FW=$EXPECT_FW, /dev/tenstorrent/$M_CHIP, tcp/$M_PORT, net=$ATTACH_NET, lock=$M_LOCK_FILE"
    else
      preflight_one || rc=1
    fi
  done
  return "$rc"
}

cmd_start_one() {
  local target="$1"
  load_model_cfg "$target"
  if [ "$OPT_DRY" = 1 ]; then
    build_docker_run_cmd
    echo "=== DRY-RUN start $M_KEY ==="
    echo "  repo:           $M_REPO ($MOD_REVISION_SHORT)"
    echo "  image:          $M_IMAGE"
    echo "  container:      $M_CONTAINER"
    echo "  chip / lock:    /dev/tenstorrent/$M_CHIP  |  $M_LOCK_FILE"
    echo "  port / net:     127.0.0.1:$M_PORT  |  http://$M_CONTAINER:$M_PORT (net=$ATTACH_NET)"
    echo "  dispatch / CQs: $M_DISPATCH / $M_NUM_CQS (launcher=$LAUNCHER, select=$DEVICE_SELECT)"
    if [ "$LAUNCHER" = "docker" ]; then
      printf '  command:       '; printf ' %q' "${DOCKER_CMD[@]}"; echo
    else
      echo "  command:        $TTM_BIN serve --no-update-check --device-id $M_CHIP --port $M_PORT --profile $M_PROFILE $M_REPO"
    fi
    return 0
  fi

  local fd
  if fd="$(lock_fd_leak "$M_LOCK_FILE")"; then
    die "fd $fd points at $M_LOCK_FILE: do not wrap ces_serve.sh in flock"
  fi
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  st_load
  if holder_alive "${ST[holder_pid]:-}"; then
    die "lock-holder for $M_CONTAINER already running (pid ${ST[holder_pid]}, phase ${ST[phase]:-?})"
  fi

  log "preflight for $M_KEY (chip=$M_CHIP, port=$M_PORT, dispatch=$M_DISPATCH)"
  preflight_one || die "preflight failed for $M_KEY; nothing was started"

  local ts hl jb
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  hl="$LOG_DIR/ces_${M_CONTAINER}_${ts}.log"
  jb="$(jit_bytes)"
  if [ "${jb:-0}" -lt "${CFG_COLD_CACHE_BYTES}" ]; then
    log "$M_KEY JIT cache empty ($M_CACHE_DIR) -> COLD boot (est ~${MOD_EST_COLD_S}s)"
  else
    log "$M_KEY JIT cache $(fmt_bytes "$jb") -> WARM boot"
  fi
  rm -f "$M_STATE_FILE" "$RUN_DIR/$M_CONTAINER.exitcode"
  ST=()
  st_setm "model=$M_KEY" "repo=$M_REPO" "container=$M_CONTAINER" "image=$M_IMAGE" \
    "chip=$M_CHIP" "port=$M_PORT" "dispatch=$M_DISPATCH" "num_cqs=$M_NUM_CQS" \
    "launcher=$LAUNCHER" "device_select=$DEVICE_SELECT" "attach_net=$ATTACH_NET" \
    "lock_file=$M_LOCK_FILE" "log=$hl" "t_spawn=$(now)" "phase=spawned"

  local hargs=(__holder "$M_KEY" --config "$CONFIG_FILE" --chip "$M_CHIP" --port "$M_PORT"
               --dispatch "$M_DISPATCH" --num-cqs "$M_NUM_CQS" --launcher "$LAUNCHER"
               --device-select "$DEVICE_SELECT" --attach-net "$ATTACH_NET")
  ( for fd in /proc/$BASHPID/fd/*; do fd="${fd##*/}"; [ "$fd" -gt 2 ] 2>/dev/null && eval "exec $fd>&-"; done
    exec setsid nohup bash "$SELF" "${hargs[@]}" </dev/null >>"$hl" 2>&1 ) &
  disown $! 2>/dev/null || true
  for _ in $(seq 1 50); do [ -n "$(st_get holder_pid)" ] && break; sleep 0.2; done
  log "$M_KEY lock-holder pid=$(st_get holder_pid) detached; log=$hl"
}

cmd_wait_one() {
  local target="$1" limit="${2:-$CFG_BOOT_TIMEOUT_S}"
  load_model_cfg "$target"
  if [ "$OPT_DRY" = 1 ]; then
    echo "  [dry-run] would wait up to ${limit}s for $M_KEY at http://127.0.0.1:$M_PORT/health"
    return 0
  fi
  local t0 ph hs el last=0
  t0="$(now)"
  while :; do
    st_load; ph="${ST[phase]:-?}"; hs="$(health_status)"; el="$(dur "$t0" "$(now)")"
    if [ "$ph" = ready ] && [ "$hs" = ok ]; then
      log "$M_KEY READY in ${el}s (http://127.0.0.1:$M_PORT | http://$M_CONTAINER:$M_PORT)"
      return 0
    fi
    case "$ph" in
      failed|exited|aborted)
        log "$M_KEY FAILED (phase=$ph): ${ST[message]:-}"
        tail -n 25 "${ST[log]:-/dev/null}" 2>/dev/null | sed 's/^/  | /'
        return 1 ;;
    esac
    if [ "$(dur "$t0" "$(now)" | cut -d. -f1)" -ge "$limit" ]; then
      log "$M_KEY wait timeout after ${limit}s (phase=$ph /health=$hs); boot continues under lock"
      return 2
    fi
    if [ $(( $(date +%s) - last )) -ge 20 ]; then
      log "$M_KEY waiting: phase=$ph container=$(container_state) /health=$hs (${el}s)"
      last=$(date +%s)
    fi
    sleep 2
  done
}

cmd_start() {
  local targets; targets="$(expand_targets "${1:?target required: vision-pilot|auto-e2e|all}")"
  if [ "$targets" = "vision-pilot auto-e2e" ] && { [ -n "$OPT_CHIP" ] || [ -n "$OPT_PORT" ]; }; then
    die "--chip / --port overrides apply to a single model, not 'all'"
  fi
  local t
  for t in $targets; do cmd_start_one "$t"; done
  if [ "$OPT_WAIT" = 1 ]; then
    local wsec="${OPT_WAIT_SEC:-$CFG_BOOT_TIMEOUT_S}" rc=0
    for t in $targets; do cmd_wait_one "$t" "$wsec" || rc=$?; done
    return "$rc"
  fi
}

cmd_wait() {
  local targets; targets="$(expand_targets "${1:?target required}")"
  local wsec="${OPT_WAIT_SEC:-$CFG_BOOT_TIMEOUT_S}" t rc=0
  for t in $targets; do cmd_wait_one "$t" "$wsec" || rc=$?; done
  return "$rc"
}

cmd_status() {
  local targets; targets="$(expand_targets "${1:-all}")"
  local t rc=0
  for t in $targets; do
    load_model_cfg "$t"
    if [ "$OPT_DRY" = 1 ]; then
      echo "=== DRY-RUN status $M_KEY (chip=$M_CHIP port=$M_PORT container=$M_CONTAINER lock=$M_LOCK_FILE) ==="
      continue
    fi
    st_load
    local cs hs pid alive=no orphan=no ls
    cs="$(container_state)"; hs="$(health_status)"
    pid="${ST[holder_pid]:-}"; ls="$(lock_state_for "$M_LOCK_FILE")"
    holder_alive "$pid" && alive=yes
    [ "$cs" = running ] && [ "$alive" = no ] && orphan=yes
    if [ "$OPT_JSON" = 1 ]; then
      python3 -c 'import json,sys
print(json.dumps({"model":sys.argv[1],"container":sys.argv[2],"chip":int(sys.argv[3]),
"port":int(sys.argv[4]),"state":sys.argv[5],"health":sys.argv[6],"holder_pid":sys.argv[7],
"holder_alive":sys.argv[8]=="yes","orphan":sys.argv[9]=="yes","lock":sys.argv[10]}, indent=2))' \
        "$M_KEY" "$M_CONTAINER" "$M_CHIP" "$M_PORT" "$cs" "$hs" "$pid" "$alive" "$orphan" "$ls"
    else
      echo "=== $M_KEY ($M_REPO @ $MOD_REVISION_SHORT) ==="
      echo "  chip/port:  /dev/tenstorrent/$M_CHIP  |  127.0.0.1:$M_PORT  |  http://$M_CONTAINER:$M_PORT"
      echo "  container:  $M_CONTAINER  state=$cs  /health=$hs"
      echo "  lock:       $M_LOCK_FILE ($ls)  holder_pid=${pid:-none} alive=$alive phase=${ST[phase]:-none}"
      echo "  log:        ${ST[log]:-none}"
      if [ "$orphan" = yes ]; then
        echo "  !!! ORPHAN: container running without lock-holder! Recover gracefully:"
        echo "  !!!   $SELF stop $M_KEY"
        rc=3
      fi
    fi
  done
  return "$rc"
}

cmd_health() {
  local targets; targets="$(expand_targets "${1:-all}")"
  local t rc=0
  for t in $targets; do
    load_model_cfg "$t"
    if [ "$OPT_DRY" = 1 ]; then
      echo "  [dry-run] GET http://127.0.0.1:$M_PORT/health  &  /info"
      continue
    fi
    local j st
    j="$(health_json)"
    st="$(health_status)"
    printf '%-14s port=%-5s status=%-12s %s\n' "$M_KEY" "$M_PORT" "$st" "${j:-<unreachable>}"
    [ "$st" = ok ] || rc=1
  done
  return "$rc"
}

cmd_smoke() {
  local targets; targets="$(expand_targets "${1:?target required}")"
  local t rc=0
  for t in $targets; do
    load_model_cfg "$t"
    local url="http://127.0.0.1:${M_PORT}"
    if [ "$OPT_DRY" = 1 ]; then
      echo "=== DRY-RUN smoke $M_KEY ($url, n=$OPT_SMOKE_N) ==="
      echo "  would extract server/smoke_test.py from $M_IMAGE (no device) and verify /health, /info, /predict"
      continue
    fi
    [ "$(container_state)" = running ] || die "$M_CONTAINER is not running"
    [ "$(health_status)" = ok ] || die "$M_KEY /health is '$(health_status)', not ok"
    local dir="$RUN_DIR/pkgcode/${M_IMAGE//[\/:]/_}"
    if [ ! -f "$dir/.done" ]; then
      log "extracting smoke_test.py from $M_IMAGE (no device mapped)"
      local smoke pkg
      smoke="$(docker run --rm --name "ttaw-ces-find-$$" --entrypoint sh "$M_IMAGE" -c 'ls -d /opt/tt-metal/tt_*/server/smoke_test.py | head -n1')" \
        || die "cannot inspect $M_IMAGE"
      pkg="${smoke%/server/smoke_test.py}"
      rm -rf "$dir.part"; mkdir -p "$dir.part"
      docker run --rm --name "ttaw-ces-ext-$$" --entrypoint tar "$M_IMAGE" -C "${pkg%/*}" -cf - "${pkg##*/}" \
        | tar -xf - --no-same-owner -C "$dir.part"
      echo "${pkg##*/}" >"$dir.part/.pkg"; touch "$dir.part/.done"
      rm -rf "$dir"; mv "$dir.part" "$dir"
    fi
    local pkg; pkg="$(cat "$dir/.pkg")"
    log "running $pkg/server/smoke_test.py against $url"
    python3 -I "$dir/$pkg/server/smoke_test.py" --url "$url" --wait 60 --out "$RUN_DIR/$M_CONTAINER.smoke.json" || rc=1
  done
  return "$rc"
}

cmd_stop() {
  local targets; targets="$(expand_targets "${1:?target required}")"
  local t rc=0
  for t in $targets; do
    load_model_cfg "$t"
    if [ "$OPT_DRY" = 1 ]; then
      echo "=== DRY-RUN stop $M_KEY ==="
      echo "  would wait for boot settle, run: docker stop -t ${CFG_STOP_GRACE_S} $M_CONTAINER && docker rm $M_CONTAINER"
      echo "  would verify lock $M_LOCK_FILE free and /dev/tenstorrent/$M_CHIP unused"
      continue
    fi
    st_load
    local pid="${ST[holder_pid]:-}" cs ts clog
    cs="$(container_state)"
    ts="$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$LOG_DIR"
    clog="$LOG_DIR/ces_${M_CONTAINER}_${ts}.container.log"
    log "stopping $M_KEY ($M_CONTAINER state=$cs holder=${pid:-none})"

    if [ "$cs" = running ]; then
      docker logs -t "$M_CONTAINER" >"$clog" 2>&1 || true
      graceful_stop_container log
      log "saved container log: $clog"
    elif [ "$cs" != gone ]; then
      docker rm "$M_CONTAINER" >/dev/null 2>&1 || true
    elif holder_alive "$pid"; then
      kill -TERM "$pid" 2>/dev/null || true
    fi

    if holder_alive "$pid"; then
      log "waiting up to ${CFG_STOP_WAIT_S}s for lock-holder pid=$pid to release $M_LOCK_FILE"
      local i
      for i in $(seq 1 "${CFG_STOP_WAIT_S}"); do
        holder_alive "$pid" || break
        sleep 1
      done
      if holder_alive "$pid"; then
        log "WARNING: holder pid=$pid still alive after ${CFG_STOP_WAIT_S}s (not sending SIGKILL)"
        rc=1
      fi
    fi

    if ( flock -n 9 ) 9>>"$M_LOCK_FILE"; then
      log "verified: $M_LOCK_FILE is free"
    else
      log "WARNING: $M_LOCK_FILE still held ($(lock_state_for "$M_LOCK_FILE"))"
      rc=1
    fi
    if [ -c "/dev/tenstorrent/$M_CHIP" ] && [ -n "$(fuser "/dev/tenstorrent/$M_CHIP" 2>/dev/null || true)" ]; then
      log "WARNING: /dev/tenstorrent/$M_CHIP still in use"
      rc=1
    fi
  done
  return "$rc"
}

# --------------------------------------------------------------------------- argument parsing
CMD="${1:-}"
[ $# -gt 0 ] && shift
case "$CMD" in
  -h|--help|help|"") usage; [ -n "$CMD" ] || exit 2; exit 0 ;;
esac

POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)        CONFIG_FILE="${2:?}"; shift 2 ;;
    --chip)          OPT_CHIP="${2:?}"; shift 2 ;;
    --port)          OPT_PORT="${2:?}"; shift 2 ;;
    --dispatch)      OPT_DISPATCH="${2:?}"; shift 2 ;;
    --num-cqs)       OPT_NUM_CQS="${2:?}"; shift 2 ;;
    --launcher)      OPT_LAUNCHER="${2:?}"; shift 2 ;;
    --device-select) OPT_DEVICE_SELECT="${2:?}"; shift 2 ;;
    --attach-net)    OPT_ATTACH_NET="${2-}"; OPT_ATTACH_NET_SET=1; shift 2 ;;
    --wait)          OPT_WAIT=1
                     if [[ "${2:-}" =~ ^[0-9]+$ ]]; then OPT_WAIT_SEC="$2"; shift 2; else shift; fi ;;
    --json)          OPT_JSON=1; shift ;;
    -n)              OPT_SMOKE_N="${2:?}"; shift 2 ;;
    --dry-run)       OPT_DRY=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               POS+=("$1"); shift ;;
  esac
done

load_host_cfg

case "$CMD" in
  preflight) cmd_preflight "${POS[0]:-all}" ;;
  start)     cmd_start "${POS[0]:-}" ;;
  wait)      [ -n "${POS[1]:-}" ] && OPT_WAIT_SEC="${POS[1]}"; cmd_wait "${POS[0]:-}" ;;
  status)    cmd_status "${POS[0]:-all}" ;;
  health)    cmd_health "${POS[0]:-all}" ;;
  smoke)     cmd_smoke "${POS[0]:-}" ;;
  stop)      cmd_stop "${POS[0]:-}" ;;
  __holder)  holder_main "${POS[0]:?}" ;;
  *)         usage >&2; die "unknown command: $CMD" ;;
esac
