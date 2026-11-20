#!/usr/bin/env bash
# ttserve.sh - serve, smoke-test and stop a Tenstorrent container package (tt-model) on a SHARED Blackhole chip,
#              holding the chip flock for the whole lifetime of the container.
#
# Usage:
#   scripts/tt/ttserve.sh preflight [<model> [<profile>]]       run the pre-flight checks only (read-only)
#   scripts/tt/ttserve.sh start  <model> [<profile>] [--wait [SECONDS]] [--attach-net NET]
#   scripts/tt/ttserve.sh wait   <model> [<profile>] [SECONDS]   poll until READY (default 1800 s); never stops anything
#   scripts/tt/ttserve.sh status [<model> [<profile>]] [--json]  container state, GET /health, lock state, ORPHAN warning
#                                                          (exit 3 for a single model when it is an ORPHAN, see below).
#                                                          `start --wait` / `wait` exit codes: 0 READY, 1 failed, 2 timeout, 4 READY but --attach-net failed
#   scripts/tt/ttserve.sh smoke  <model> [<profile>] [-n N] [--bin FILE [--fields x,y,z,time_lag] [--bin-n N]]
#                                                          package smoke_test.py + POST /predict timing (N warm requests of the
#                                                          package sample; --bin: also N requests of a raw float32 cloud sent as
#                                                          points.format=bin, for the CenterPoint package)
#   scripts/tt/ttserve.sh stop   <model> [<profile>]             graceful stop (SIGTERM, 120 s grace) + post-checks
#
# <model> is "diffusion-planner", "diffusion-planner-p150" or "changh95/diffusion-planner-p150" (the namespace
# defaults to $TTSERVE_NS, the "-p150" suffix is added when missing). The package must already be pulled
# (scripts/tt/install_tt_tooling.sh). Examples:
#   scripts/tt/ttserve.sh start diffusion-planner --wait 1500 && scripts/tt/ttserve.sh smoke diffusion-planner -n 20
#   scripts/tt/ttserve.sh stop diffusion-planner
#
# Design
#   start     pre-flight (below), then spawns a DETACHED lock-holder (setsid nohup bash ttserve.sh __holder ...).
#             The holder (1) takes `flock -w $TTSERVE_LOCK_WAIT` on $TTAW_CHIP_LOCK and keeps that fd open,
#             (2) re-runs the pre-flight inside the lock, (3) runs `tt-model serve --device-id 0 --port 20000` (the
#             server is published on 127.0.0.1 ONLY, see "Loopback"), (4) blocks on `docker wait <container>`.
#             The flock is therefore held from before the chip is opened until the container has exited, and it is
#             released by the holder's exit. Children never inherit the lock fd (they run with it closed), so a
#             stray child cannot keep the lock alive.
#             DO NOT wrap ttserve.sh in flock (`flock $TTAW_CHIP_LOCK ttserve.sh start ...`): it takes the lock itself. `start`
#             refuses when one of its own file descriptors points at the lock file, and the holder is spawned with every
#             fd > 2 closed, so no inherited lock fd can make it wait on a lock its own caller holds.
#   start --wait N   gives up after N s. If the holder is still QUEUED (phase waiting_lock/preflight: another experiment holds
#             the chip lock, nothing was started) the queued start is CANCELLED (holder SIGTERMed), so it cannot grab the chip
#             later. If the phase is already serving/ready the boot continues under the lock (`wait` never cancels anything).
#   --attach-net NET | TTSERVE_ATTACH_NET=NET   after the container exists (right after READY) run `docker network connect NET
#             <container>` so containers on NET (e.g. the Autoware simulation on the docker network 'ttaw', created by
#             scripts/autoware/run.sh) reach the server at http://<container>:<port> (status prints it). `start` refuses when
#             NET does not exist (this script never creates networks). The loopback publish (127.0.0.1) is unchanged. No-op when unset.
#   ORPHAN    the flock is tied to the container only through the holder process. If the holder is killed (kill -9, OOM killer)
#             the lock is released while the container keeps the chip, so a plain-flock user could open it. NEVER kill -9 the
#             holder (stop it only with `ttserve.sh stop`, which SIGTERMs). `status` and the pre-flight detect "container
#             running + holder dead" (lock free, or already taken by someone else), print ORPHAN and the exact recovery command (`ttserve.sh stop <model>`: it
#             stops the server gracefully with SIGTERM and verifies the chip is free again).
#   stop      `tt-model stop` (docker stop --timeout 120: SIGTERM, then SIGKILL after the grace) and waits for the
#             holder to exit, then verifies: no container, holder gone, flock free, fuser empty, free hugepages,
#             tt-smi firmware, kernel-log lines since start. Never kill -9, never docker kill, never tt-smi -r. Of the containers
#             only the one THIS script started (recorded as started_container in the state file) is judged; other tt-model-*
#             containers are not this script's business and are ignored.
#             If the server is still booting, stop WAITS (up to $TTSERVE_BOOT_STOP_WAIT) for the boot to finish
#             first: the server only handles SIGTERM after its startup completes, so an early stop would run into
#             the SIGKILL, and tt-model would then reset the chip (tt-smi -r), which is exactly what we avoid.
#   Pre-flight (refuses to start otherwise): real Docker >= 25 (not the podman shim); kernel module tenstorrent ==
#             $TTSERVE_EXPECT_KMD (2.11.0); tt-smi -s firmware bundle == $TTSERVE_EXPECT_FW (19.15.0.0) on every
#             device; fuser -v /dev/tenstorrent/<id> empty; >= 1 free 1G hugepage; no running ttaw- or tt-model-
#             container that can hold the chip (every tt-model-*, any container mapping /dev/tenstorrent*; other ttaw-*
#             containers such as the Autoware simulation are only noted; TTSERVE_STRICT_CONTAINERS=1 refuses on any
#             ttaw-* container as well); the serve port free. Set the EXPECT variables to "" to skip a version pin.
#             tt-smi -s is a chip read, so it runs ONLY while the chip lock is held (inside the holder; elsewhere under a
#             momentary non-blocking flock). When the lock is busy or fuser shows the device in use the read is skipped with
#             a notice and the pin is checked against the last good reading (cached in $TTAW_HOME/run/ttserve/tt-smi.last);
#             the holder re-checks it live inside the lock before the chip is opened.
#
# Loopback: tt-model (0ca9e40) composes `docker run --publish 20000:20000`, which binds every interface, and has no
#   option to change it. For the tt-model serve process ONLY, a generated `docker` wrapper first on PATH
#   (${TTAW_HOME}/run/ttserve/shim/docker) rewrites `--publish N:N` of `docker run` to `--publish 127.0.0.1:N:N` and
#   execs the real docker. After READY the holder checks `docker port`; anything but 127.0.0.1 is a failure.
#
# Environment overrides (defaults in parentheses):
#   TTAW_HOME (~/ttaw-phase0) state/logs/venvs; TTAW_CHIP_LOCK (from scripts/env.sh) the flock file
#   TTM_BIN ($TTAW_HOME/venv/tt-model/bin/tt-model)   TT_SMI_BIN (~/.tenstorrent-venv/bin/tt-smi, else PATH)
#   TTSERVE_NS (changh95)  TTSERVE_DEVICE_ID (0)  TTSERVE_PORT (20000)  TTSERVE_LOCK_WAIT (3600 s)
#   TTSERVE_BOOT_TIMEOUT (1500 s: bound on tt-model's ready watch; the container keeps running past it)
#   TTSERVE_BOOT_STOP_WAIT (2400 s)  TTSERVE_EXPECT_KMD (2.11.0)  TTSERVE_EXPECT_FW (19.15.0.0)
#   TTSERVE_MIN_HUGEPAGES (1)  TTSERVE_STOP_WAIT (300 s: wait for the holder after tt-model stop)
#   TTSERVE_ATTACH_NET (unset: no network attach; see --attach-net)
#
# Where things land (never inside the repo):
#   $TTAW_HOME/run/ttserve/<container>.{state,info.json,smoke.json,smoke.txt,bench.json}   current run records
#   $TTAW_HOME/run/ttserve/shim/docker                                                      generated wrapper
#   $TTAW_HOME/run/ttserve/tt-smi.last                                                      last live tt-smi -s firmware reading (pin check fallback)
#   $TTAW_HOME/run/pkgcode/<image>/<pkg>/                                                  package code extracted from the image (smoke)
#   $TTAW_HOME/logs/ttserve_<container>_<UTC time>.{log,container.log,stop.log}              holder, container and stop logs
#   ~/.cache/tt-model/<name>/{cache,weights,tensors}                                         tt-model's JIT / weight caches (kept across stops)
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
# shellcheck disable=SC1091
source "$(dirname "$SELF")/../env.sh"

TTM_BIN="${TTM_BIN:-$TTAW_HOME/venv/tt-model/bin/tt-model}"
TTM_PY="${TTM_PY:-$(dirname "$TTM_BIN")/python}"
TTSERVE_NS="${TTSERVE_NS:-changh95}"
TTSERVE_DEVICE_ID="${TTSERVE_DEVICE_ID:-0}"
TTSERVE_PORT="${TTSERVE_PORT:-20000}"
TTSERVE_LOCK_WAIT="${TTSERVE_LOCK_WAIT:-3600}"
TTSERVE_BOOT_TIMEOUT="${TTSERVE_BOOT_TIMEOUT:-1500}"
TTSERVE_BOOT_STOP_WAIT="${TTSERVE_BOOT_STOP_WAIT:-2400}"
TTSERVE_STOP_WAIT="${TTSERVE_STOP_WAIT:-300}"
TTSERVE_EXPECT_KMD="${TTSERVE_EXPECT_KMD-2.11.0}"
TTSERVE_EXPECT_FW="${TTSERVE_EXPECT_FW-19.15.0.0}"
TTSERVE_MIN_HUGEPAGES="${TTSERVE_MIN_HUGEPAGES:-1}"
ATTACH_NET="${TTSERVE_ATTACH_NET:-}"   # docker network to connect the server container to (--attach-net overrides)
PF_LOCKED=0                            # 1 inside the holder once it owns the chip lock: preflight_run may then read the chip
PF_POST=0                              # 1 in postcheck: only the container this script started counts as a chip holder
RUN_DIR="$TTAW_HOME/run/ttserve"
LOG_DIR="$TTAW_HOME/logs"
SHIM_DIR="$RUN_DIR/shim"
if [ -z "${TT_SMI_BIN:-}" ]; then
  if [ -x "$HOME/.tenstorrent-venv/bin/tt-smi" ]; then TT_SMI_BIN="$HOME/.tenstorrent-venv/bin/tt-smi"
  else TT_SMI_BIN="$(command -v tt-smi || true)"; fi
fi

log() { printf '[ttserve %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf '[ttserve] ERROR: %s\n' "$*" >&2; exit 1; }
now() { date +%s.%N; }
dur() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", b-a}'; }
usage() { sed -n '2,/^set -euo/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }

# ------------------------------------------------------------------------------------------- model resolution
# resolve_model <model> [<profile>] -> REPO NAME PROFILE CONTAINER IMAGE MANIFEST CACHE_DIR PROFILES STATE_FILE
resolve_model() {
  local m="${1:?model required}" prof="${2:-}"
  case "$m" in */*) REPO="$m" ;; *) REPO="$TTSERVE_NS/$m" ;; esac
  case "$REPO" in *-p150) ;; *) REPO="$REPO-p150" ;; esac
  [ -x "$TTM_PY" ] || die "tt-model venv not found ($TTM_BIN): run scripts/tt/install_tt_tooling.sh"
  local out k v
  out="$("$TTM_PY" -I -c '
import sys
from tt_kernel import container_cli as c, container, compat
repo, prof = sys.argv[1], sys.argv[2] or None
m = c.load_pulled(repo)
if m is None or m.container is None:
    sys.exit("not pulled")
spec = m.container
p = spec.resolve_profile(prof)
print("NAME=" + m.name)
print("PROFILE=" + p.name)
print("CONTAINER=" + container.container_name(m, p))
print("IMAGE=" + container.image_ref(m))
print("MANIFEST=" + str(c.pull_dir(repo) / "tt_kernel_manifest.json"))
print("CACHE_DIR=" + str(compat.cache_dir() / m.name))
print("PROFILES=" + ",".join(spec.profile_names()))
' "$REPO" "$prof" 2>&1)" || die "cannot resolve $REPO${prof:+ profile $prof}: $out (pulled? scripts/tt/install_tt_tooling.sh --models $REPO)"
  while IFS='=' read -r k v; do
    case "$k" in
      NAME) NAME="$v" ;; PROFILE) PROFILE="$v" ;; CONTAINER) CONTAINER="$v" ;; IMAGE) IMAGE="$v" ;;
      MANIFEST) MANIFEST="$v" ;; CACHE_DIR) CACHE_DIR="$v" ;; PROFILES) PROFILES="$v" ;;
    esac
  done <<<"$out"
  STATE_FILE="$RUN_DIR/$CONTAINER.state"
}

# --------------------------------------------------------------------------------------------- state file
# Plain key=value lines, rewritten atomically (tmp + mv). Values never contain newlines.
declare -A ST=()
st_load() { ST=(); local k v; [ -f "$STATE_FILE" ] || return 0
  while IFS='=' read -r k v; do [ -n "$k" ] && ST["$k"]="$v"; done <"$STATE_FILE"; return 0; }
st_save() { local k tmp="$STATE_FILE.$$.tmp"; : >"$tmp"
  for k in "${!ST[@]}"; do printf '%s=%s\n' "$k" "${ST[$k]}" >>"$tmp"; done
  mv -f "$tmp" "$STATE_FILE"; }
st_set() { local k="${1:?}"; shift; st_load; ST["$k"]="${*//$'\n'/ }"; st_save; }
st_setm() { st_load; local kv; for kv in "$@"; do ST["${kv%%=*}"]="${kv#*=}"; done; st_save; }
st_get() { st_load; echo "${ST[${1:?}]:-}"; }

holder_alive() { # <pid>: is it a ttserve.sh __holder process?
  local pid="${1:-}" cmd
  [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  cmd="$(tr '\0' ' ' <"/proc/$pid/cmdline")"
  [[ "$cmd" == *__holder* ]]
}

# ------------------------------------------------------------------------------------------------ helpers
health_json() { curl -s --max-time 3 "http://127.0.0.1:$TTSERVE_PORT/health" 2>/dev/null || true; }
health_status() { # prints ok|starting|error|unreachable
  local j; j="$(health_json)"
  [ -n "$j" ] || { echo unreachable; return; }
  python3 -c 'import json,sys
try: print(json.loads(sys.argv[1]).get("status","?"))
except Exception: print("unparsable")' "$j"
}
container_state() { # prints running|exited|created|...|gone|ERR
  local o
  if o="$(docker inspect -f '{{.State.Status}}' "$CONTAINER" 2>&1)"; then echo "$o"
  elif grep -qiE 'no such (object|container)' <<<"$o"; then echo gone
  else echo "ERR"; fi
}
lock_state() { # non-intrusive: look the flock up in /proc/locks instead of trying to take it
  [ -e "$TTAW_CHIP_LOCK" ] || { echo "free (no lock file yet)"; return; }
  local ino line; ino="$(stat -c %i "$TTAW_CHIP_LOCK")"
  line="$(awk -v ino="$ino" '$2=="FLOCK" { split($6,a,":"); if (a[3]==ino) { print "held (" $4 ", locker pid " $5 ")"; exit } }' /proc/locks)"
  echo "${line:-free}"
}
lock_fd_leak() { # prints the first fd of THIS process that points at the chip lock file; rc 0 if there is one
  local f lid; [ -e "$TTAW_CHIP_LOCK" ] || return 1
  lid="$(stat -L -c '%d:%i' "$TTAW_CHIP_LOCK" 2>/dev/null)" || return 1
  for f in /proc/$$/fd/*; do
    [ "${f##*/}" -gt 2 ] 2>/dev/null || continue
    [ "$(stat -L -c '%d:%i' "$f" 2>/dev/null || true)" = "$lid" ] && { echo "${f##*/}"; return 0; }
  done
  return 1
}
state_val() { grep -m1 "^$2=" "$1" 2>/dev/null | cut -d= -f2- || true; }   # <state file> <key>, no global state touched
orphan_cmd() { # <container>: rc 0 and the exact recovery command when this script's state file says: holder dead (callers check the container runs)
  # The lock state is NOT part of the test: with the holder dead the lock is free (a plain-flock user may open the chip now) or already
  # taken by someone else (the chip may then be used by two parties at once): both are reported, with the lock state in the text.
  local f="$RUN_DIR/$1.state" m p
  [ -f "$f" ] || return 1
  holder_alive "$(state_val "$f" holder_pid)" && return 1
  m="$(state_val "$f" model)"; p="$(state_val "$f" profile)"
  echo "$SELF stop ${m:-<model>}${p:+ $p}"
}
jit_bytes() { local b; b="$(du -sb "$CACHE_DIR" 2>/dev/null | awk '{print $1}' || true)"; echo "${b:-0}"; }
fmt_bytes() { awk -v b="${1:-0}" 'BEGIN{split("B KB MB GB TB",u); i=1; while (b>=1024 && i<5) {b/=1024; i++} printf "%.1f %s", b, u[i]}'; }

make_shim() {
  mkdir -p "$SHIM_DIR"
  local real; real="$(command -v docker)" || die "docker not found on PATH (source scripts/env.sh)"
  local tmp="$SHIM_DIR/docker.$$.tmp"
  cat >"$tmp" <<EOF
#!/usr/bin/env bash
# Generated by scripts/tt/ttserve.sh. Pins the published port of \`docker run\` to loopback; everything else passes
# through unchanged to the real docker ($real).
REAL='$real'
if [ "\${1:-}" = run ]; then
  args=(); prev=""
  for a in "\$@"; do
    if [ "\$prev" = --publish ] || [ "\$prev" = -p ]; then
      [[ "\$a" =~ ^[0-9]+:[0-9]+(/[a-z]+)?\$ ]] && a="127.0.0.1:\$a"
    elif [[ "\$a" =~ ^--publish=[0-9]+:[0-9]+(/[a-z]+)?\$ ]]; then a="--publish=127.0.0.1:\${a#--publish=}"
    fi
    args+=("\$a"); prev="\$a"
  done
  [ -n "\${TTSERVE_SHIM_DRYRUN:-}" ] && { printf '%s\n' "\${args[@]}"; exit 0; }
  exec "\$REAL" "\${args[@]}"
fi
exec "\$REAL" "\$@"
EOF
  chmod +x "$tmp"; mv -f "$tmp" "$SHIM_DIR/docker"
}

# -------------------------------------------------------------------------------------------- pre-flight
# preflight_run: prints one line per check, returns the number of failures. Order matters: everything that does
# not open the chip comes first, tt-smi -s (which reads the device telemetry over PCIe) last, and only under the chip
# lock (PF_LOCKED=1 inside the holder; elsewhere tt_smi_snapshot takes a momentary non-blocking flock itself).
TT_SMI_CACHE="$RUN_DIR/tt-smi.last"   # epoch;devices;description;fw_bundle;driver of the last live reading
tt_smi_snapshot() { # prints the tt-smi -s JSON. rc 0 ok, 1 failed/timed out, 7 chip lock busy (the chip was NOT read)
  if [ "$PF_LOCKED" = 1 ]; then timeout 90 "$TT_SMI_BIN" -s 2>/dev/null; return; fi
  ( flock -n 9 || exit 7; timeout 90 "$TT_SMI_BIN" -s 2>/dev/null 9>&- ) 9>>"$TTAW_CHIP_LOCK"
}
preflight_run() {
  local fails=0 dev="$TTSERVE_DEVICE_ID" v o dev_busy=0
  ok()   { printf '  [ ok ] %-12s %s\n' "$1" "$2"; }
  bad()  { printf '  [FAIL] %-12s %s\n' "$1" "$2"; fails=$((fails+1)); }
  note() { printf '  [note] %-12s %s\n' "$1" "$2"; }

  # docker: the real thing, >= 25, not the podman shim
  if v="$(docker version --format '{{.Server.Version}}|{{.Server.Platform.Name}}' 2>&1)"; then
    local ver="${v%%|*}" plat="${v#*|}" rootless=no
    o="$(docker info --format '{{range .SecurityOptions}}{{.}} {{end}}' 2>/dev/null || true)"
    case "$o" in *rootless*) rootless=yes ;; esac
    if [ "${ver%%.*}" -ge 25 ] 2>/dev/null && ! grep -qi podman <<<"$plat"; then
      ok docker "server $ver ($plat) rootless=$rootless DOCKER_HOST=${DOCKER_HOST:-default}"
    else bad docker "server '$ver' platform '$plat': need real Docker >= 25 (source scripts/env.sh puts it first on PATH)"; fi
  else bad docker "cannot reach the daemon: ${v:0:200}"; fi

  # kernel module
  v="$(modinfo -F version tenstorrent 2>/dev/null || cat /sys/module/tenstorrent/version 2>/dev/null || true)"
  if [ -z "$v" ]; then bad kmd "kernel module 'tenstorrent' not found"
  elif [ -n "$TTSERVE_EXPECT_KMD" ] && [ "$v" != "$TTSERVE_EXPECT_KMD" ]; then bad kmd "tenstorrent $v, expected $TTSERVE_EXPECT_KMD (TTSERVE_EXPECT_KMD= with an empty value skips this pin)"
  else ok kmd "tenstorrent $v"; fi

  [ -c "/dev/tenstorrent/$dev" ] && ok device "/dev/tenstorrent/$dev present" || bad device "/dev/tenstorrent/$dev missing"

  # hugepages: tt-metal needs the 1G hugetlbfs at exactly /dev/hugepages-1G
  if grep -qE '^[^ ]+ /dev/hugepages-1G hugetlbfs ' /proc/mounts; then
    local free total hp=/sys/kernel/mm/hugepages/hugepages-1048576kB
    free="$(cat $hp/free_hugepages 2>/dev/null || echo 0)"; total="$(cat $hp/nr_hugepages 2>/dev/null || echo 0)"
    if [ "$free" -ge "$TTSERVE_MIN_HUGEPAGES" ]; then ok hugepages "/dev/hugepages-1G mounted, $free of $total 1G pages free"
    else bad hugepages "only $free of $total 1G hugepages free (need $TTSERVE_MIN_HUGEPAGES)"; fi
  else bad hugepages "no hugetlbfs mounted at /dev/hugepages-1G"; fi

  # containers that can hold the chip. Default: every running tt-model-* container (tt-model's own naming, whoever started
  # it) and every running container of ANY name that maps a /dev/tenstorrent* device. Other ttaw-*
  # containers (e.g. the Autoware simulation, which must run next to the TT server) are reported, not refused.
  # TTSERVE_STRICT_CONTAINERS=1 applies the literal rule instead: any running ttaw-* or tt-model-* container refuses.
  # A chip-holding container whose lock-holder is dead while the lock is free is flagged ORPHAN with its recovery command.
  if o="$(docker ps -q 2>/dev/null)"; then
    local rows="" id row name devs oc others=""
    for id in $o; do
      row="$(docker inspect -f '{{.Name}}|{{range .HostConfig.Devices}}{{.PathOnHost}},{{end}}{{range .Mounts}}{{.Source}},{{end}}' "$id" 2>/dev/null || true)"
      name="${row%%|*}"; name="${name#/}"; devs="${row#*|}"
      if [ "$PF_POST" = 1 ] && [ "$name" != "${CONTAINER:-}" ]; then
        if [[ "$name" == tt-model-* ]] || [[ "$devs" == */dev/tenstorrent* ]]; then others+="$name; "; fi   # not ours: ignored after a stop
      elif [[ "$name" == tt-model-* ]] || [[ "$devs" == */dev/tenstorrent* ]]; then
        if oc="$(orphan_cmd "$name")"; then rows+="$name [chip user, ORPHAN: its lock-holder is dead, chip lock: $(lock_state); recover with: $oc]; "
        elif [ ! -f "$RUN_DIR/$name.state" ] && [ "$PF_LOCKED" != 1 ] && [[ "$(lock_state)" == free* ]]; then rows+="$name [chip user, no ttserve state and the chip lock is FREE]; "
        else rows+="$name [chip user]; "; fi
      elif [ "${TTSERVE_STRICT_CONTAINERS:-0}" = 1 ] && [[ "$name" == ttaw-* ]]; then rows+="$name [strict]; "
      elif [[ "$name" == ttaw-* ]]; then note containers "running without the chip, ignored: $name"
      fi
    done
    [ -z "$others" ] || note containers "other chip-holding container(s) running, not started by this script, ignored: $others"
    if [ -z "$rows" ]; then ok containers "no running container holds the chip"; else bad containers "refusing, a running container holds the chip: $rows"; fi
  else bad containers "docker ps failed"; fi

  # processes holding the device node (own processes and, where permitted, others')
  if [ -z "$(fuser "/dev/tenstorrent/$dev" 2>/dev/null || true)" ]; then ok fuser "/dev/tenstorrent/$dev not in use (fuser -v empty)"
  else dev_busy=1; bad fuser "in use: $(fuser -v "/dev/tenstorrent/$dev" 2>&1 | tr '\n' ' ')"; fi

  # port
  o="$(ss -ltnH "sport = :$TTSERVE_PORT" 2>/dev/null || true)"   # captured, not piped into grep -q (SIGPIPE + pipefail)
  if [ -n "$o" ]; then bad port "tcp/$TTSERVE_PORT already listening"
  else ok port "tcp/$TTSERVE_PORT free"; fi

  if [ -n "$ATTACH_NET" ]; then
    if docker network inspect "$ATTACH_NET" >/dev/null 2>&1; then ok net "docker network '$ATTACH_NET' exists (the server container will be attached to it)"
    else bad net "docker network '$ATTACH_NET' does not exist (scripts/autoware/run.sh creates 'ttaw'; this script never creates networks)"; fi
  fi

  note lock "$TTAW_CHIP_LOCK: $(lock_state)"

  # firmware: tt-smi -s is a read-only telemetry snapshot (JSON on stdout), but it is still a chip read: only while the
  # chip lock is held (see tt_smi_snapshot). If the lock is busy or fuser shows the device in use, skip the read with a
  # notice and check the pin against the last live reading instead.
  local n="" desc="" fw="" drv="" src="" skip="" rc=0 ts=""
  if [ -z "$TT_SMI_BIN" ] || [ ! -x "$TT_SMI_BIN" ]; then bad tt-smi "tt-smi not found (set TT_SMI_BIN)"
  else
    if [ "$dev_busy" = 1 ]; then skip="/dev/tenstorrent/$dev is in use (fuser)"
    else
      o="$(tt_smi_snapshot)" || rc=$?
      if [ "$rc" = 7 ]; then skip="the chip lock is $(lock_state)"
      elif [ "$rc" != 0 ]; then bad tt-smi "tt-smi -s failed or timed out"; skip="-"
      else
        v="$(python3 -c '
import json, sys
t = sys.stdin.read()
d = json.loads(t[t.index("{"):])
rows = [(x.get("board_info", {}).get("board_type"), x.get("firmwares", {}).get("fw_bundle_version")) for x in d.get("device_info", [])]
print(len(rows), " ".join("%s:fw=%s" % r for r in rows), "|".join(sorted({str(r[1]) for r in rows})), d.get("host_info", {}).get("Driver"), sep=";")
' <<<"$o" 2>&1)" || v=""
        if [ -z "$v" ]; then bad tt-smi "could not parse the snapshot"; skip="-"
        else
          n="${v%%;*}"; v="${v#*;}"; desc="${v%%;*}"; v="${v#*;}"; fw="${v%%;*}"; drv="${v#*;}"
          { mkdir -p "$RUN_DIR" && printf '%s;%s;%s;%s;%s\n' "$(date +%s)" "$n" "$desc" "$fw" "$drv" >"$TT_SMI_CACHE"; } 2>/dev/null || true
        fi
      fi
    fi
    if [ -n "$skip" ] && [ "$skip" != "-" ]; then
      if IFS=';' read -r ts n desc fw drv 2>/dev/null <"$TT_SMI_CACHE" && [ -n "$fw" ]; then
        src="cached $(date -d "@$ts" '+%F %T' 2>/dev/null || echo "$ts"); live read skipped: $skip"
      else n=""; note tt-smi "live read skipped ($skip) and no cached reading yet: the firmware pin is checked by the holder inside the lock" ; fi
    fi
    if [ -n "$n" ]; then
      if [ "$n" -lt 1 ]; then bad tt-smi "tt-smi sees no device"
      elif [ -n "$TTSERVE_EXPECT_FW" ] && [ "$fw" != "$TTSERVE_EXPECT_FW" ]; then bad tt-smi "firmware bundle $fw, expected $TTSERVE_EXPECT_FW ($desc${src:+; $src}; TTSERVE_EXPECT_FW= with an empty value skips this pin)"
      else ok tt-smi "$n device(s) $desc $drv${src:+ ($src)}"; fi
    fi
  fi
  return "$fails"
}

# ------------------------------------------------------------------------------------------------ holder
# The detached process that owns the chip lock. Runs only as `ttserve.sh __holder <repo> <profile>`.
hlog() { printf '[holder %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
STOPREQ=0; FLOCK_PID=""; WAIT_PID=""; SERVE_PID=""

# wait_boot_settle: a server that is still booting handles SIGTERM only after its startup finished (uvicorn runs the
# whole lifespan, JIT compile included, before it looks at the signal), so an early docker stop would end in SIGKILL
# after the 120 s grace and tt-model would then reset the chip. Poll until /health answers ok|error, the container is
# gone, or $TTSERVE_BOOT_STOP_WAIT passed. Prints what it did via $1 (a logger function).
wait_boot_settle() {
  local say="${1:-log}" hs ph waited=0
  hs="$(health_status)"
  { [ "$hs" = ok ] || [ "$hs" = error ]; } && return 0
  # the holder saw tt-model report READY (the log line "Application startup complete"): the server is past its startup.
  # A holder that was asked to stop has already moved on to phase=stopping and kept the phase it left in phase_before_stop.
  ph="$(st_get phase)"; [ "$ph" = stopping ] && ph="$(st_get phase_before_stop)"
  [ "$ph" = ready ] && { "$say" "holder phase is 'ready' (/health=$hs from here): not waiting for a boot"; return 0; }
  "$say" "server is not up yet (/health=$hs): waiting up to $TTSERVE_BOOT_STOP_WAIT s for the boot to settle before SIGTERM"
  while [ "$waited" -lt "$TTSERVE_BOOT_STOP_WAIT" ]; do
    hs="$(health_status)"; { [ "$hs" = ok ] || [ "$hs" = error ]; } && break
    [ "$(container_state)" = running ] || break
    sleep 5; waited=$((waited+5)); [ $((waited % 60)) -eq 0 ] && "$say" "  still booting after $waited s (/health=$hs)"
  done
  "$say" "boot settled after $waited s (/health=$hs, container=$(container_state))"
}

holder_on_signal() {
  STOPREQ=1; hlog "signal received: graceful stop requested (no kill -9, no docker kill)"
  [ -n "$FLOCK_PID" ] && kill "$FLOCK_PID" 2>/dev/null        # only waiting for the lock: nothing to protect
  [ -n "$WAIT_PID" ] && kill "$WAIT_PID" 2>/dev/null          # a docker wait client
  # tt-model serve is stopped only while no container exists yet (weight prefetch); once the container exists the
  # boot is left alone and the stop happens after it settled.
  if [ -n "$SERVE_PID" ] && [ "$(container_state)" = gone ]; then kill "$SERVE_PID" 2>/dev/null; fi
  return 0
}
holder_fail() { hlog "FAILED: $*"; st_setm phase=failed "message=$*" "t_exit=$(now)"; exit "${2:-1}"; }
graceful_stop() { # tt-model stop: SIGTERM + 120 s grace; never anything harsher
  wait_boot_settle hlog
  hlog "tt-model stop $REPO (profile $PROFILE)"
  "$TTM_BIN" stop --profile "$PROFILE" "$REPO" {LOCKFD}>&- </dev/null || hlog "tt-model stop returned $?"
}
attach_net() { # connect the container to the docker network requested by --attach-net / TTSERVE_ATTACH_NET; no-op when unset
  [ -n "$ATTACH_NET" ] || return 0
  local o
  if o="$(docker network connect "$ATTACH_NET" "$CONTAINER" 2>&1 {LOCKFD}>&-)"; then :
  else case "$o" in *"already exists"*) ;; *)
    hlog "WARNING: docker network connect $ATTACH_NET $CONTAINER failed: ${o:0:300}"
    st_setm "net_attached=" "net_attach_error=${o:0:200}"; return 1 ;; esac; fi
  st_setm "net_attached=$ATTACH_NET" "net_attach_error="
  hlog "attached $CONTAINER to docker network $ATTACH_NET: in-network URL http://$CONTAINER:$TTSERVE_PORT"
}
holder() {
  set +e +u
  local repo="$1" prof="$2" rc
  resolve_model "$repo" "$prof"
  ATTACH_NET="$(st_get attach_net)"
  trap holder_on_signal TERM INT HUP
  st_setm "holder_pid=$$" phase=waiting_lock "t_holder=$(now)"
  hlog "pid $$ waiting for $TTAW_CHIP_LOCK (up to $TTSERVE_LOCK_WAIT s)"

  exec {LOCKFD}>>"$TTAW_CHIP_LOCK" || holder_fail "cannot open $TTAW_CHIP_LOCK" 3
  # The flock child takes the lock on the open file description that LOCKFD keeps open in this shell, so the lock
  # outlives the child and is released only when this shell exits (or closes LOCKFD).
  flock -w "$TTSERVE_LOCK_WAIT" "$LOCKFD" &
  FLOCK_PID=$!
  wait "$FLOCK_PID"; rc=$?
  while kill -0 "$FLOCK_PID" 2>/dev/null; do wait "$FLOCK_PID"; rc=$?; done
  FLOCK_PID=""
  if [ "$STOPREQ" = 1 ]; then hlog "stop requested while waiting for the lock; nothing was started"; st_setm phase=aborted "t_exit=$(now)"; exit 0; fi
  [ "$rc" = 0 ] || holder_fail "could not take the chip lock within $TTSERVE_LOCK_WAIT s (rc=$rc)" 3
  PF_LOCKED=1   # we own the chip lock: the pre-flight may now read the chip (tt-smi -s)
  st_setm "t_lock=$(now)" phase=preflight
  hlog "chip lock held (fd $LOCKFD)"

  preflight_run
  [ $? -eq 0 ] || holder_fail "pre-flight failed inside the lock (see above); the chip was not opened" 4
  [ "$STOPREQ" = 1 ] && { hlog "stop requested before serve; nothing was started"; st_setm phase=aborted "t_exit=$(now)"; exit 0; }
  st_setm "t_serve_start=$(now)" phase=serving "started_container=$CONTAINER" "jit_bytes_start=$(jit_bytes)"
  hlog "tt-model serve $repo --profile $PROFILE --device-id $TTSERVE_DEVICE_ID --port $TTSERVE_PORT (ready watch bounded to $TTSERVE_BOOT_TIMEOUT s)"
  PATH="$SHIM_DIR:$PATH" TT_MODEL_READY_TIMEOUT="$TTSERVE_BOOT_TIMEOUT" \
    "$TTM_BIN" serve --no-update-check --device-id "$TTSERVE_DEVICE_ID" --port "$TTSERVE_PORT" --profile "$PROFILE" "$repo" \
    {LOCKFD}>&- </dev/null &
  SERVE_PID=$!
  wait "$SERVE_PID"; rc=$?
  while kill -0 "$SERVE_PID" 2>/dev/null; do wait "$SERVE_PID"; rc=$?; done
  SERVE_PID=""
  st_set t_serve_end "$(now)"
  hlog "tt-model serve exited rc=$rc"

  local cs; cs="$(container_state)"
  if [ "$rc" != 0 ]; then
    if [ "$cs" = running ]; then
      # The watch gave up (timeout) but the container is alive and may still finish booting. Never kill it: keep the
      # lock, keep waiting, and let `ttserve.sh stop` end it gracefully once it settles.
      hlog "tt-model serve failed but $CONTAINER is still running: keeping the lock; use 'ttserve.sh stop' (it waits for the boot to settle)"
      attach_net
      st_setm phase=boot_timeout "message=ready watch ended rc=$rc after $TTSERVE_BOOT_TIMEOUT s; container still running"
    elif [ "$STOPREQ" = 1 ] && [ "$cs" = gone ]; then
      hlog "serve interrupted by the stop request before a container existed"; st_setm phase=aborted "t_exit=$(now)"; exit 0
    else
      [ "$cs" != gone ] && { docker logs --tail 80 "$CONTAINER" 2>&1 | sed 's/^/[container] /'; graceful_stop; }
      holder_fail "tt-model serve failed (rc=$rc, container $cs)" 5
    fi
  else
    [ "$cs" = running ] || holder_fail "tt-model serve returned 0 but container is '$cs'" 5
    # the published address must be loopback only
    local bind b badbind=0 started t_started t_ready
    bind="$(docker port "$CONTAINER" "$TTSERVE_PORT/tcp" 2>/dev/null | tr '\n' ' ')"
    hlog "published: ${bind:-?}"
    [ -n "$bind" ] || badbind=1
    for b in $bind; do case "$b" in 127.0.0.1:*) ;; *) badbind=1 ;; esac; done
    if [ "$badbind" = 1 ]; then
      st_setm "port_bind=$bind" phase=failed "message=published on '$bind', expected 127.0.0.1 only"
      hlog "FAILED: not loopback-only; stopping gracefully"; graceful_stop; st_set t_exit "$(now)"; exit 6
    fi
    attach_net
    started="$(docker inspect -f '{{.State.StartedAt}}' "$CONTAINER" 2>/dev/null)"
    t_started="$(date -d "$started" +%s.%N 2>/dev/null)"
    t_ready="$(docker logs -t "$CONTAINER" 2>&1 | grep -m1 'Application startup complete' | awk '{print $1}' || true)"
    [ -n "$t_ready" ] && t_ready="$(date -d "$t_ready" +%s.%N 2>/dev/null)"
    curl -s --max-time 10 "http://127.0.0.1:$TTSERVE_PORT/info" >"$RUN_DIR/$CONTAINER.info.json" 2>/dev/null
    cp "$RUN_DIR/$CONTAINER.info.json" "$(st_get log | sed 's/\.log$//').info.json" 2>/dev/null
    st_setm phase=ready "port_bind=${bind% }" "t_container_started=${t_started:-}" "t_startup_complete=${t_ready:-}" "jit_bytes_ready=$(jit_bytes)" "message="
    hlog "READY; waiting on the container so the lock lives as long as it does"
  fi

  # Hold the lock until the container is gone (docker wait; the state is re-checked so a daemon hiccup cannot release
  # the lock while the container still runs).
  local gone_checks=0 pb
  while :; do
    if [ "$STOPREQ" = 1 ]; then
      if [ "$(container_state)" = running ]; then
        # remember where the server was (ready/boot_timeout/...): graceful_stop's wait_boot_settle must still short-circuit for a ready server
        pb="$(st_get phase)"; [ "$pb" = stopping ] && pb="$(st_get phase_before_stop)"
        st_setm phase=stopping "phase_before_stop=$pb"; graceful_stop
      fi
      STOPREQ=0
    fi
    cs="$(container_state)"
    case "$cs" in
      running) gone_checks=0 ;;
      gone) break ;;
      ERR) gone_checks=$((gone_checks+1)); [ "$gone_checks" -gt 30 ] && break; sleep 2; continue ;;
      *) break ;;   # exited / dead / created
    esac
    docker wait "$CONTAINER" {LOCKFD}>&- >"$RUN_DIR/$CONTAINER.exitcode" 2>/dev/null &
    WAIT_PID=$!
    wait "$WAIT_PID"
    while kill -0 "$WAIT_PID" 2>/dev/null; do wait "$WAIT_PID"; done
    WAIT_PID=""
  done
  local ec; ec="$(head -n1 "$RUN_DIR/$CONTAINER.exitcode" 2>/dev/null)"
  hlog "container $CONTAINER is $cs (exit code ${ec:-unknown}); releasing the chip lock"
  st_setm phase=exited "exit_code=${ec:-}" "t_exit=$(now)"
  exit 0   # closes LOCKFD: the lock is released here
}

# ----------------------------------------------------------------------------------------------- commands
parse_model_args() { # sets MODEL_ARG PROFILE_ARG and leaves the rest in REST
  MODEL_ARG="${1:-}"; [ -n "$MODEL_ARG" ] || { usage >&2; exit 2; }; shift
  PROFILE_ARG=""; REST=()
  if [ $# -gt 0 ] && [ "${1#-}" = "$1" ] && ! [[ "$1" =~ ^[0-9]+$ ]]; then PROFILE_ARG="$1"; shift; fi
  REST=("$@")
}

cmd_preflight() {
  if [ $# -gt 0 ]; then parse_model_args "$@"; resolve_model "$MODEL_ARG" "$PROFILE_ARG"; fi
  log "pre-flight (device $TTSERVE_DEVICE_ID, port $TTSERVE_PORT)"
  preflight_run && { log "pre-flight OK"; return 0; }
  log "pre-flight FAILED"; return 1
}

cmd_start() {
  parse_model_args "$@"; resolve_model "$MODEL_ARG" "$PROFILE_ARG"
  local wait_s=0 i=0 fd
  while [ $i -lt ${#REST[@]} ]; do
    case "${REST[$i]}" in
      --wait) wait_s="${TTSERVE_BOOT_TIMEOUT}"; [[ "${REST[$((i+1))]:-}" =~ ^[0-9]+$ ]] && { wait_s="${REST[$((i+1))]}"; i=$((i+1)); } ;;
      --attach-net) [ -n "${REST[$((i+1))]:-}" ] || die "--attach-net needs a docker network name"; ATTACH_NET="${REST[$((i+1))]}"; i=$((i+1)) ;;
      *) die "unknown option ${REST[$i]}" ;;
    esac; i=$((i+1))
  done
  if fd="$(lock_fd_leak)"; then
    die "fd $fd of this process points at the chip lock $TTAW_CHIP_LOCK (wrapped in 'flock'?). ttserve.sh takes the lock itself: do not wrap it in flock (the lock-holder would wait on its own caller's lock)"
  fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE is not loaded in docker: scripts/tt/install_tt_tooling.sh --models $REPO"
  if [ -n "$ATTACH_NET" ]; then
    [[ "$ATTACH_NET" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "bad docker network name '$ATTACH_NET'"
    docker network inspect "$ATTACH_NET" >/dev/null 2>&1 \
      || die "docker network '$ATTACH_NET' does not exist: nothing was started (scripts/autoware/run.sh creates 'ttaw'; this script never creates networks)"
  fi
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  st_load
  holder_alive "${ST[holder_pid]:-}" && die "a lock-holder for $CONTAINER is already running (pid ${ST[holder_pid]}, phase ${ST[phase]:-?}); see: ttserve.sh status"

  log "pre-flight for $REPO (profile $PROFILE, container $CONTAINER)"
  preflight_run || die "pre-flight failed: nothing was started and the lock was not taken"
  make_shim
  local jb; jb="$(jit_bytes)"
  if [ -z "$jb" ] || [ "$jb" -lt 65536 ]; then log "JIT cache $CACHE_DIR: empty -> this will be a COLD boot"
  else log "JIT cache $CACHE_DIR: $(fmt_bytes "$jb") -> this will be a WARM boot (only partly warm if this model/profile never booted from this cache: base and tiny of one package share it)"; fi

  local ts hl; ts="$(date -u +%Y%m%dT%H%M%SZ)"; hl="$LOG_DIR/ttserve_${CONTAINER}_$ts.log"
  rm -f "$STATE_FILE" "$RUN_DIR/$CONTAINER.exitcode"
  ST=(); st_setm "model=$REPO" "name=$NAME" "profile=$PROFILE" "container=$CONTAINER" "image=$IMAGE" "port=$TTSERVE_PORT" \
    "device=$TTSERVE_DEVICE_ID" "log=$hl" "cache_dir=$CACHE_DIR" "jit_bytes_at_start_call=${jb:-0}" "t_spawn=$(now)" "attach_net=$ATTACH_NET" \
    "t_spawn_iso=$(date -u +%Y-%m-%dT%H:%M:%SZ)" phase=spawned "loadavg_at_start=$(cut -d' ' -f1-3 /proc/loadavg)"
  # The holder runs with every fd > 2 closed (a lock fd inherited from a flock-wrapping caller would make it wait on its
  # own caller's lock for TTSERVE_LOCK_WAIT s; it opens the lock file itself).
  ( for fd in /proc/$BASHPID/fd/*; do fd="${fd##*/}"; [ "$fd" -gt 2 ] 2>/dev/null && eval "exec $fd>&-"; done
    exec setsid nohup bash "$SELF" __holder "$REPO" "$PROFILE" </dev/null >>"$hl" 2>&1 ) &
  local hp=$!
  disown "$hp" 2>/dev/null || true
  for _ in $(seq 1 50); do [ -n "$(st_get holder_pid)" ] && break; sleep 0.2; done
  log "lock-holder pid $(st_get holder_pid) detached (setsid nohup); log: $hl"
  log "state: $STATE_FILE"
  log "follow: ttserve.sh wait $MODEL_ARG | status ; stop: ttserve.sh stop $MODEL_ARG"
  if [ "$wait_s" -gt 0 ]; then cmd_wait_inner "$wait_s" 1; fi
}

cancel_queued() { # SIGTERM the holder (only for a holder that has not touched the chip: see the callers); rc 0 = it exited
  local pid i; pid="$(st_get holder_pid)"
  holder_alive "$pid" || return 1
  kill -TERM "$pid"
  for i in $(seq 1 60); do holder_alive "$pid" || return 0; sleep 1; done
  return 1
}
cmd_wait_inner() { # <timeout_s> [cancel_queued]: needs resolve_model done. exit 0 ready, 1 failed, 2 timeout
  local limit="$1" cancel="${2:-0}" t0 el ph hs last=0 spawn
  t0="$(now)"; st_load; spawn="${ST[t_spawn]:-$t0}"
  while :; do
    st_load; ph="${ST[phase]:-?}"; hs="$(health_status)"; el="$(dur "$spawn" "$(now)")"
    if [ "$ph" = ready ] && [ "$hs" = ok ]; then
      log "READY: phase=$ph /health=$hs, $el s after the start call"; boot_summary
      [ -n "${ST[attach_net]:-}${ST[net_attach_error]:-}" ] && log "in-network URL (docker network ${ST[attach_net]:-$ATTACH_NET}): http://$CONTAINER:${ST[port]:-$TTSERVE_PORT}${ST[net_attach_error]:+  WARNING: network attach FAILED: ${ST[net_attach_error]}}"
      if [ -n "${ST[net_attach_error]:-}" ]; then
        echo "[ttserve] ERROR: the server is READY but docker network attach to '$ATTACH_NET' FAILED: ${ST[net_attach_error]} (server left running; fix: docker network connect $ATTACH_NET $CONTAINER)" >&2
        return 4
      fi
      return 0
    fi
    case "$ph" in
      failed|exited|aborted) log "phase=$ph: ${ST[message]:-}"; tail -n 25 "${ST[log]:-/dev/null}" 2>/dev/null | sed 's/^/  | /'; return 1 ;;
    esac
    if [ "$(dur "$t0" "$(now)" | cut -d. -f1)" -ge "$limit" ]; then
      case "$ph" in
        waiting_lock|preflight)   # queued: another experiment holds the chip lock (or the in-lock pre-flight runs); nothing started
          if [ "$cancel" = 1 ] && [ "$(container_state)" = gone ]; then
            log "gave up WAITING after $limit s (phase=$ph, lock: $(lock_state)): CANCELLING the queued start so it cannot take the chip later (SIGTERM to holder pid ${ST[holder_pid]:-?})"
            if cancel_queued; then log "holder gone (phase $(st_get phase)); nothing was started, the chip was never opened: re-run 'start' when the chip is free"
            else log "WARNING: the holder did not exit (phase $(st_get phase), container $(container_state)): it is already past the lock, the boot continues; see 'ttserve.sh status', end it with 'ttserve.sh stop'"; fi
            return 2
          fi
          log "gave up WAITING after $limit s (phase=$ph, lock: $(lock_state)); the holder is still QUEUED and WILL take the chip when the lock frees: cancel it with 'ttserve.sh stop $MODEL_ARG'"; return 2 ;;
      esac
      log "gave up WAITING after $limit s (phase=$ph /health=$hs); nothing was stopped: the boot continues under the lock"; return 2
    fi
    if [ $(( $(date +%s) - last )) -ge 30 ]; then log "phase=$ph container=$(container_state) /health=$hs elapsed=${el}s"; last=$(date +%s); fi
    sleep 3
  done
}

boot_summary() {
  st_load
  local s="${ST[t_spawn]:-}" l="${ST[t_lock]:-}" p="${ST[t_serve_start]:-}" e="${ST[t_serve_end]:-}" c="${ST[t_container_started]:-}" r="${ST[t_startup_complete]:-}"
  [ -n "$s" ] && [ -n "$l" ] && echo "  lock wait (spawn -> lock held)         : $(dur "$s" "$l") s"
  [ -n "$l" ] && [ -n "$p" ] && echo "  in-lock pre-flight                     : $(dur "$l" "$p") s"
  [ -n "$p" ] && [ -n "$e" ] && echo "  tt-model serve (prefetch+run+ready)    : $(dur "$p" "$e") s"
  [ -n "$p" ] && [ -n "$c" ] && echo "  serve start -> container started       : $(dur "$p" "$c") s  (HF weight prefetch, docker run)"
  [ -n "$c" ] && [ -n "$r" ] && echo "  container started -> 'startup complete': $(dur "$c" "$r") s  (JIT + weights + traces)"
  [ -n "$s" ] && [ -n "$e" ] && echo "  start call -> serve returned (READY)   : $(dur "$s" "$e") s"
  [ -f "$RUN_DIR/$CONTAINER.info.json" ] && python3 -c '
import json, sys
i = json.load(open(sys.argv[1])); d = i.get("device") or {}
print("  /info device                           : dispatch=%s grid=%s cqs=%s fallback=%s" % (d.get("dispatch"), d.get("grid"), d.get("num_command_queues"), d.get("fallback")))
print("  /info boot_ms / warmup_ms              : %s / %s" % (i.get("boot_ms"), i.get("warmup_ms")))
' "$RUN_DIR/$CONTAINER.info.json" 2>/dev/null || true
  echo "  JIT cache $CACHE_DIR: $(fmt_bytes "${ST[jit_bytes_start]:-0}") at serve start -> $(fmt_bytes "${ST[jit_bytes_ready]:-0}") at ready"
  echo "  host loadavg at start call: ${ST[loadavg_at_start]:-?} (1/5/15 min)"
}

cmd_wait() {
  parse_model_args "$@"; resolve_model "$MODEL_ARG" "$PROFILE_ARG"
  cmd_wait_inner "${REST[0]:-1800}"
}

cmd_status() {
  local json=0 args=() a
  for a in "$@"; do [ "$a" = --json ] && json=1 || args+=("$a"); done
  if [ ${#args[@]} -eq 0 ]; then
    log "chip lock $TTAW_CHIP_LOCK: $(lock_state)"
    log "fuser /dev/tenstorrent/$TTSERVE_DEVICE_ID: $(fuser "/dev/tenstorrent/$TTSERVE_DEVICE_ID" 2>/dev/null | tr -s ' ' || true)"
    log "containers (ttaw-*, tt-model-*): $(docker ps -a --format '{{.Names}}={{.Status}}' | grep -E '^(ttaw-|tt-model-)' | tr '\n' ' ')"
    local f any=0 rc=0 name
    for f in "$RUN_DIR"/*.state; do [ -e "$f" ] || continue; any=1
      local m p; m="$(state_val "$f" model)"; p="$(state_val "$f" profile)"
      echo "---"; ( cmd_status_one "$m" "$p" "$json" ) || { [ $? = 3 ] && rc=3 || true; }; done
    [ "$any" = 1 ] || log "no ttserve state files in $RUN_DIR"
    # chip-holding containers this script knows nothing about, while nobody holds the lock
    for name in $(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^tt-model-' || true); do
      [ -f "$RUN_DIR/$name.state" ] || case "$(lock_state)" in free*) log "WARNING: $name is running without any ttserve state and the chip lock is FREE (not started by ttserve.sh?)" ;; esac
    done
    return "$rc"
  fi
  cmd_status_one "${args[0]}" "${args[1]:-}" "$json"
}
cmd_status_one() {
  resolve_model "$1" "${2:-}"; st_load
  local pid="${ST[holder_pid]:-}" hs cs; cs="$(container_state)"; hs="$(health_status)"
  local alive=no orphan=no net="${ST[attach_net]:-$ATTACH_NET}" netline="" nets
  holder_alive "$pid" && alive=yes
  # ORPHAN: the container keeps the chip but its lock-holder is dead and the lock is free (holder SIGKILLed / OOM-killed)
  [ "$cs" = running ] && [ "$alive" = no ] && orphan_cmd "$CONTAINER" >/dev/null && orphan=yes
  if [ -n "$net" ] && [ "$cs" = running ]; then
    nets="$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$CONTAINER" 2>/dev/null || true)"
    case " $nets" in *" $net "*) netline="connected" ;; *) netline="NOT connected (start with --attach-net $net / TTSERVE_ATTACH_NET=$net, or: docker network connect $net $CONTAINER)" ;; esac
  fi
  if [ "${3:-0}" = 1 ]; then
    python3 -c 'import json,sys; d=dict(l.rstrip("\n").split("=",1) for l in open(sys.argv[1]) if "=" in l)
d.update(container_state=sys.argv[2], health=sys.argv[3], holder_alive=sys.argv[4], lock=sys.argv[5], orphan=sys.argv[6] == "yes")
if sys.argv[7]: d.update(in_network_url="http://%s:%s" % (sys.argv[8], d.get("port", sys.argv[9])), in_network=sys.argv[7])
print(json.dumps(d, indent=1))' \
      "$STATE_FILE" "$cs" "$hs" "$alive" "$(lock_state)" "$orphan" "$netline" "$CONTAINER" "$TTSERVE_PORT"
    [ "$orphan" = no ] || return 3
    return 0
  fi
  echo "model:      $REPO (profile $PROFILE)"
  echo "container:  $CONTAINER  state=$cs  $(docker inspect -f 'started={{.State.StartedAt}} exit={{.State.ExitCode}} image={{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)"
  echo "published:  $(docker port "$CONTAINER" 2>/dev/null | tr '\n' ' ')"
  echo "/health:    $hs  (http://127.0.0.1:$TTSERVE_PORT/health)"
  echo "lock:       $(lock_state)   holder pid=${pid:-none} alive=$alive phase=${ST[phase]:-none} ${ST[message]:+message=${ST[message]}}"
  [ -z "$netline" ] || echo "in-network: http://$CONTAINER:${ST[port]:-$TTSERVE_PORT}  (docker network $net: $netline)"
  if [ "$orphan" = yes ]; then
    echo "!!! ORPHAN: $CONTAINER is RUNNING and holds the chip, but its lock-holder (pid ${pid:-none}) is dead; chip lock: $(lock_state)"
    case "$(lock_state)" in free*) echo "!!!         a plain-flock user could open the chip right now." ;; *) echo "!!!         the lock is held by someone else: the chip may be in use by two parties at once." ;; esac
    echo "!!!         Recover (graceful SIGTERM, then verifies the chip is free):"
    echo "!!!           $(orphan_cmd "$CONTAINER")"
    echo "!!!         never kill -9 the holder."
  fi
  echo "log:        ${ST[log]:-none}"
  echo "JIT cache:  $CACHE_DIR $(fmt_bytes "$(jit_bytes)")"
  [ "$orphan" = no ] || return 3
  return 0
}

pkg_code_dir() { # extract the package code from the image (once per image tag); prints the extraction dir
  local dir="$TTAW_HOME/run/pkgcode/${IMAGE//[\/:]/_}"
  if [ ! -f "$dir/.done" ]; then
    log "extracting the package code from $IMAGE into $dir (no device is passed to this container)" >&2
    local smoke pkg
    smoke="$(docker run --rm --name "ttaw-pkgfind-$$" --entrypoint sh "$IMAGE" -c 'ls -d /opt/tt-metal/tt_*/server/smoke_test.py | head -n1')" \
      || die "cannot look into $IMAGE"
    [ -n "$smoke" ] || die "no server/smoke_test.py in $IMAGE"
    pkg="${smoke%/server/smoke_test.py}"
    rm -rf "$dir.part"; mkdir -p "$dir.part"
    docker run --rm --name "ttaw-pkgextract-$$" --entrypoint tar "$IMAGE" -C "${pkg%/*}" -cf - "${pkg##*/}" \
      | tar -xf - --no-same-owner -C "$dir.part" || die "extracting $pkg from $IMAGE failed"
    echo "${pkg##*/}" >"$dir.part/.pkg"; touch "$dir.part/.done"
    rm -rf "$dir"; mv "$dir.part" "$dir"
  fi
  echo "$dir"
}

cmd_smoke() {
  parse_model_args "$@"; resolve_model "$MODEL_ARG" "$PROFILE_ARG"
  local n=1 i=0 binfile="" binfields="x,y,z,time_lag" binn=5
  while [ $i -lt ${#REST[@]} ]; do
    case "${REST[$i]}" in
      -n) n="${REST[$((i+1))]:?-n needs a number}"; i=$((i+1)) ;;
      --bin) binfile="${REST[$((i+1))]:?--bin needs a file}"; i=$((i+1)) ;;
      --fields) binfields="${REST[$((i+1))]:?--fields needs a comma list}"; i=$((i+1)) ;;
      --bin-n) binn="${REST[$((i+1))]:?--bin-n needs a number}"; i=$((i+1)) ;;
      *) die "unknown option ${REST[$i]}" ;;
    esac; i=$((i+1))
  done
  [ -z "$binfile" ] || [ -r "$binfile" ] || die "--bin $binfile is not readable"
  [ "$(container_state)" = running ] || die "$CONTAINER is not running (ttserve.sh start $MODEL_ARG --wait)"
  [ "$(health_status)" = ok ] || die "/health is '$(health_status)', not ok"
  local dir pkg; dir="$(pkg_code_dir)"; pkg="$(cat "$dir/.pkg")"
  local out="$RUN_DIR/$CONTAINER" ts; ts="$(date -u +%Y%m%dT%H%M%SZ)"
  local url="http://127.0.0.1:$TTSERVE_PORT"
  log "package smoke test: python3 $pkg/server/smoke_test.py --url $url --manifest <pulled manifest> --profile $PROFILE"
  local rc=0
  set +o pipefail
  python3 -I "$dir/$pkg/server/smoke_test.py" --url "$url" --wait 60 --manifest "$MANIFEST" --profile "$PROFILE" \
      --out "$out.smoke.json" 2>&1 | tee "$out.smoke.txt"
  rc="${PIPESTATUS[0]}"
  set -o pipefail
  cp "$out.smoke.txt" "$LOG_DIR/ttserve_${CONTAINER}_smoke_$ts.log"
  log "smoke_test.py exit code $rc"
  log "POST /predict with the package sample, $n warm request(s) after 1 untimed warm-up${binfile:+; then $binn requests of $binfile as format=bin}"
  python3 -I - "$dir/$pkg/server/smoke_test.py" "$url" "$n" "$out.bench.json" "$out.smoke.json" "$binfile" "$binfields" "$binn" <<'PY' || rc=$?
import base64, hashlib, importlib.util, json, math, os, sys, time
path, url, n, outp, resp_path, binfile, binfields, binn = sys.argv[1:9]
n, binn = int(n), int(binn)
spec = importlib.util.spec_from_file_location("pkg_smoke_test", path)
st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
client = st.ttaw_client
sample = st.DEFAULT_INPUT
def pct(v, q):  # linear interpolation between closest ranks (numpy default)
    v = sorted(v); k = (len(v) - 1) * q; f = math.floor(k); c = math.ceil(k)
    return v[f] + (v[c] - v[f]) * (k - f)
def stats(v): return {"mean": sum(v) / len(v), "p50": pct(v, .5), "p95": pct(v, .95), "min": min(v), "max": max(v)}
def one(req):
    t0 = time.perf_counter(); code, body = client.post(url, req); rtt = (time.perf_counter() - t0) * 1e3
    if code != 200: raise SystemExit("POST /predict -> HTTP %s: %s" % (code, str(body)[:300]))
    return body, rtt
def bench(req, count):                   # 1 untimed warm-up (the smoke test already issued one), then `count` timed
    load0 = os.getloadavg(); one(req)
    rows, rtts = [], []
    for _ in range(count):
        body, rtt = one(req); rows.append(body.get("timing_ms") or {}); rtts.append(rtt)
    return body, {"n": count, "loadavg_before": load0, "loadavg_after": os.getloadavg(), "cpu_count": os.cpu_count(),
                  "rtt_ms": stats(rtts), "timing_ms": {k: stats([r[k] for r in rows if k in r]) for k in sorted({k for r in rows for k in r})}}
def table(res):
    print("%d warm requests; host loadavg %s -> %s on %s CPUs" % (res["n"], " ".join("%.2f" % x for x in res["loadavg_before"]),
          " ".join("%.2f" % x for x in res["loadavg_after"]), res["cpu_count"]))
    print("%-12s %9s %9s %9s %9s %9s" % ("ms", "mean", "p50", "p95", "min", "max"))
    for k, s in [("rtt (client)", res["rtt_ms"])] + [(k, v) for k, v in res["timing_ms"].items()]:
        print("%-12s %9.2f %9.2f %9.2f %9.2f %9.2f" % (k, s["mean"], s["p50"], s["p95"], s["min"], s["max"]))

req = st.build_sample_request(sample)
body, res = bench(req, n)
info = client.get_json(url + "/info"); dev = info.get("device") or {}
res.update({"sample": str(sample), "sample_sha256": hashlib.sha256(open(sample, "rb").read()).hexdigest(), "url": url,
            "device": dev, "response_keys": sorted(body.keys()), "request_bytes": len(json.dumps(req))})
traj = body.get("trajectory")
if traj is not None:
    res["trajectory_shape"] = [len(traj), len(traj[0]) if traj else 0]; res["trajectory_columns"] = body.get("columns")
    res["trajectory_row0"] = traj[0]; res["trajectory_last"] = traj[-1]
if body.get("turn_indicator") is not None: res["turn_indicator"] = body["turn_indicator"].get("command_name")
if body.get("detections") is not None:
    res["num_detections"] = body.get("num_detections"); res["meta"] = body.get("meta")
print("sample: %s (sha256 %s...)" % (sample, res["sample_sha256"][:12]))
print("device: %s" % json.dumps(dev))
if traj is not None: print("trajectory: %d rows x %d columns %s" % (len(traj), len(traj[0]), body.get("columns")))
if body.get("detections") is not None: print("detections: %s; meta %s" % (body.get("num_detections"), json.dumps(body.get("meta"))))
print("timing_ms of the last response: %s" % json.dumps(body.get("timing_ms")))
table(res)

if binfile:                              # a raw float32 cloud as points.format=bin (N x len(fields) rows)
    raw = open(binfile, "rb").read(); fields = [f for f in binfields.split(",") if f]
    breq = {"points": {"format": "bin", "data": base64.b64encode(raw).decode("ascii"), "fields": fields}}
    bbody, bres = bench(breq, binn)
    bres.update({"file": binfile, "file_sha256": hashlib.sha256(raw).hexdigest(), "file_bytes": len(raw), "fields": fields,
                 "num_points": len(raw) // (4 * len(fields)), "request_bytes": len(json.dumps(breq)),
                 "num_detections": bbody.get("num_detections"), "meta": bbody.get("meta"), "last_timing_ms": bbody.get("timing_ms")})
    res["bin_cloud"] = bres
    print("--- format=bin cloud %s: %d points x %s, request %.1f MB; detections %s; meta %s" % (
          binfile, bres["num_points"], fields, bres["request_bytes"] / 1e6, bres["num_detections"], json.dumps(bres["meta"])))
    table(bres)
json.dump(res, open(outp, "w"), indent=1)
PY
  cp "$out.smoke.json" "$LOG_DIR/ttserve_${CONTAINER}_smoke_$ts.response.json" 2>/dev/null || true
  cp "$out.bench.json" "$LOG_DIR/ttserve_${CONTAINER}_smoke_$ts.bench.json" 2>/dev/null || true
  log "records: $out.smoke.json $out.smoke.txt $out.bench.json (copies: $LOG_DIR/ttserve_${CONTAINER}_smoke_$ts.*)"
  return "$rc"
}

cmd_stop() {
  parse_model_args "$@"; resolve_model "$MODEL_ARG" "$PROFILE_ARG"
  st_load
  local pid="${ST[holder_pid]:-}" ph="${ST[phase]:-none}" cs ts slog clog t0; ts="$(date -u +%Y%m%dT%H%M%SZ)"
  slog="$LOG_DIR/ttserve_${CONTAINER}_stop_$ts.log"; clog="$LOG_DIR/ttserve_${CONTAINER}_$ts.container.log"
  mkdir -p "$LOG_DIR"; t0="$(now)"
  cs="$(container_state)"
  log "stop $CONTAINER: container=$cs holder pid=${pid:-none} alive=$(holder_alive "$pid" && echo yes || echo no) phase=$ph"

  # Case 1: the holder is waiting for the lock, in pre-flight, or in tt-model's weight prefetch (no container yet):
  # nothing runs on the chip, ending the holder is safe (its trap also ends a serve that has not created the container).
  if holder_alive "$pid" && [ "$cs" = gone ] && { [ "$ph" = waiting_lock ] || [ "$ph" = preflight ] || [ "$ph" = serving ]; }; then
    log "no container yet: sending the holder SIGTERM"
    cancel_queued || die "holder pid $pid did not exit within 60 s (phase $(st_get phase), container $(container_state))"
    log "holder gone (phase $(st_get phase))"; postcheck "${ST[t_spawn]:-}"; return $?
  fi

  # Case 2: a container exists. If its server is still booting, wait for the boot to settle first (see wait_boot_settle).
  if [ "$cs" = running ]; then
    holder_alive "$pid" || log "ORPHAN recovery: $CONTAINER is running but its lock-holder is dead (killed?) and the chip lock is $(lock_state): stopping the server gracefully (SIGTERM, never kill -9)"
    wait_boot_settle log
    docker logs -t -f "$CONTAINER" >"$clog" 2>&1 &   # keep the log: it disappears with the container
    local logger=$! ts0; ts0="$(now)"
    log "tt-model stop $REPO --profile $PROFILE  (SIGTERM, 120 s grace; log $slog)"
    "$TTM_BIN" stop --profile "$PROFILE" "$REPO" 2>&1 | tee "$slog" || true
    log "tt-model stop took $(dur "$ts0" "$(now)") s"
    for _ in $(seq 1 30); do kill -0 "$logger" 2>/dev/null || break; sleep 1; done
    kill "$logger" 2>/dev/null || true; wait "$logger" 2>/dev/null || true
    log "container log saved: $clog"
    if grep -q 'clean shutdown' "$slog" && ! grep -qE 'mesh reset|killed|did not exit' "$slog"; then
      log "clean shutdown: SIGTERM honoured, no kill, no chip reset by tt-model"
    else log "WARNING: the stop was NOT clean (tt-model killed the server and/or reset the mesh): see $slog"; fi
    st_set stop_log "$slog"
  elif [ "$cs" != gone ]; then
    log "container is '$cs' (not running): removing it via tt-model stop"
    "$TTM_BIN" stop --profile "$PROFILE" "$REPO" 2>&1 | tee "$slog" || true
  else
    log "no container named $CONTAINER"
  fi

  # The holder exits (and so releases the flock) once the container is gone.
  if holder_alive "$pid"; then
    log "waiting for the lock-holder (pid $pid) to exit (up to $TTSERVE_STOP_WAIT s)"
    for _ in $(seq 1 "$TTSERVE_STOP_WAIT"); do holder_alive "$pid" || break; sleep 1; done
    if holder_alive "$pid"; then die "holder pid $pid is still alive after $TTSERVE_STOP_WAIT s (container: $(container_state)); not killing it"; fi
  fi
  log "total stop time $(dur "$t0" "$(now)") s; holder phase $(st_get phase), exit code '$(st_get exit_code)'"
  postcheck "${ST[t_spawn]:-}"
}

postcheck() { # <spawn epoch>
  local spawn="${1:-}" fails=0
  log "post-stop verification"
  local cs; cs="$(container_state)"
  if [ "$cs" = gone ]; then echo "  [ ok ] container    $CONTAINER removed"; else echo "  [FAIL] container    $CONTAINER is '$cs'"; fails=$((fails+1)); fi
  # Only the container THIS script started is judged (started_container in the state file, set by the holder when it runs
  # tt-model serve); every other tt-model-* container belongs to someone else and is ignored. Other ttaw-* ones are listed.
  local own left; own="$(st_get started_container)"; own="${own:-$CONTAINER}"
  left="$(docker ps -a --format '{{.Names}}={{.Status}}' | grep -E '^ttaw-' || true)"
  [ -z "$left" ] && echo "  [ ok ] containers   no ttaw-* container left (tt-model-* containers other than $own are not this script's and are ignored)" \
    || { echo "  [note] containers   other ttaw-* containers present (not judged): $(tr '\n' ' ' <<<"$left")"; }
  if ( flock -n 9 ) 9>>"$TTAW_CHIP_LOCK"; then echo "  [ ok ] flock        $TTAW_CHIP_LOCK acquired and released: free"
  else echo "  [FAIL] flock        $TTAW_CHIP_LOCK is still held: $(lock_state)"; fails=$((fails+1)); fi
  PF_POST=1; preflight_run || fails=$((fails+1)); PF_POST=0
  if [ -n "$spawn" ]; then
    local lines n
    lines="$(journalctl -k --no-pager -o short-iso --since "@${spawn%.*}" 2>/dev/null | grep -iE 'tenstorrent|tt-kmd|blackhole|tt_smi|tt-smi' || true)"
    n="$(grep -c . <<<"$lines" || true)"
    echo "  [info] kernel log   $n tenstorrent-related line(s) since the start call (journalctl -k; dmesg itself needs root):"
    [ -z "$lines" ] || head -n 20 <<<"$lines" | sed 's/^/           /'
  fi
  return "$fails"
}

# ---------------------------------------------------------------------------------------------- dispatch
sub="${1:-}"; [ $# -gt 0 ] && shift
case "$sub" in
  preflight) cmd_preflight "$@" ;;
  start)     cmd_start "$@" ;;
  wait)      cmd_wait "$@" ;;
  status)    cmd_status "$@" ;;
  smoke)     cmd_smoke "$@" ;;
  stop)      cmd_stop "$@" ;;
  __holder)  holder "$@" ;;
  __mkshim)  make_shim; echo "$SHIM_DIR/docker" ;;
  -h|--help|help|"") usage; [ -n "$sub" ] || exit 2 ;;
  *) echo "unknown command: $sub" >&2; usage >&2; exit 2 ;;
esac
