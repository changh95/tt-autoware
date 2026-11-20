#!/usr/bin/env bash
# sim_common.sh - shared helpers of run_planning_sim.sh and run_logging_sim.sh (source it, do not run it).
#
# Container lifecycle, background launch of the Autoware stack inside the container, readiness wait, graceful stop,
# provenance and a 1 Hz nvidia-smi sampler. Everything goes through scripts/autoware/run.sh (real rootless Docker, container
# name ttaw-aw-sim by default, GPU through CDI, CUDA_VISIBLE_DEVICES left unset; SIM_GPU=0: no GPU device, CUDA_VISIBLE_DEVICES empty).
#
# Conventions
#   host log root   $TTAW_HOME/logs/aw_sim            -> /ttaw_logs in the container
#   run directory   <log root>/<UTC timestamp>_<label>   (sim.log, drive.json, gpu.csv, provenance.txt, ...)
#   scripts         this directory                   -> /ttaw_scripts (read-only)
# shellcheck shell=bash

SIM_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SIM_SCRIPT_DIR/../env.sh"

SIM_NAME="${SIM_NAME:-ttaw-aw-sim}"
SIM_WS="${SIM_WS:-$TTAW_HOME/aw_ws}"
# SIM_GPU=0 (run_planning_sim.sh --no-gpu): the container gets no GPU device at all (run.sh --no-gpu) and CUDA_VISIBLE_DEVICES is set EMPTY in it;
# no host nvidia-smi sampling. Default 1 = GPU through CDI as before.
SIM_GPU="${SIM_GPU:-1}"
SIM_LOG_ROOT="${SIM_LOG_ROOT:-$TTAW_HOME/logs/aw_sim}"
SIM_X11=0
SIM_REUSE=0
SIM_KEEP=0
SIM_RUN_DIR=""
SIM_GPU_PID=""
SIM_STACK_UP=0
# DDS flavour for the container: relaxed = run.sh default (image config with a small receive buffer), unicast = cyclonedds_ttaw_unicast.xml
# (per-process unicast data ports), fastrtps = rmw_fastrtps_cpp. See run_logging_sim.sh --dds.
SIM_DDS="${SIM_DDS:-unicast}"
SIM_ENV=()

sim_log() { echo "[sim $(date +%H:%M:%S)] $*" >&2; }
sim_die() { echo "run_*_sim.sh: $*" >&2; exit 1; }

# sim_dds_env   fill SIM_ENV (K=V list given to the container and to every exec) from SIM_DDS (and CUDA_VISIBLE_DEVICES= from SIM_GPU=0)
sim_dds_env() {
  SIM_ENV=()
  case "$SIM_DDS" in
    relaxed) ;;
    unicast) SIM_ENV=(CYCLONEDDS_URI=file:///ttaw_scripts/cyclonedds_ttaw_unicast.xml) ;;
    fastrtps) SIM_ENV=(RMW_IMPLEMENTATION=rmw_fastrtps_cpp) ;;
    *) sim_die "--dds must be relaxed, unicast or fastrtps" ;;
  esac
  case "$SIM_GPU" in 1) ;; 0) SIM_ENV+=(CUDA_VISIBLE_DEVICES=) ;; *) sim_die "SIM_GPU must be 0 or 1" ;; esac
}

# sim_other_stacks   print the names of the running ttaw-aw-* containers other than $SIM_NAME (simulators, builds, probes), one per line;
# returns 2 when docker ps fails. run_planning_sim.sh --backend tt refuses to start while any exists (SC:68-71 would otherwise stop one of them).
sim_other_stacks() {
  local all; all="$(docker ps --filter 'name=^ttaw-aw-' --format '{{.Names}}' 2>/dev/null)" || return 2
  printf '%s\n' "$all" | grep -vx -e "$SIM_NAME" -e '' || true
}

# sim_exec CMD...   run a command inside the running container (ROS + Autoware + overlay sourced by run.sh)
sim_exec() {
  local e=() v
  for v in "${SIM_ENV[@]}"; do e+=(-e "$v"); done
  TTAW_AW_QUIET=1 "$SIM_SCRIPT_DIR/run.sh" --name "$SIM_NAME" --exec "${e[@]}" -- "$@"
}

# sim_kill_leftovers   kill every ROS / Autoware process (a previous stack, a bag player, a monitor) left in the container. A second stack
# running next to the first one doubles the CPU load (load average 75 on 32 cores observed) and breaks the timing-sensitive lidar decoding,
# so every run starts from an empty container. The bracketed patterns keep pkill from matching its own command line.
sim_kill_leftovers() {
  sim_exec bash -c "pkill -KILL -f '[/]opt/ros/humble/lib/|[/]opt/autoware/|[/]ws/install/|[r]os2 launch|[r]os2 bag|[m]onitor_sim_topics|[d]rive_planning_sim'; sleep 2; true" >/dev/null 2>&1 || true
}

# sim_container_up   start (or with SIM_REUSE=1 keep) the long-lived container
sim_container_up() {
  mkdir -p "$SIM_LOG_ROOT" "$SIM_WS"
  if [ "$SIM_REUSE" = 1 ] && [ "$(docker inspect -f '{{.State.Running}}' "$SIM_NAME" 2>/dev/null || echo false)" = true ]; then
    sim_log "reusing running container $SIM_NAME (killing any leftover ROS processes first)"
    sim_kill_leftovers
    return
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$SIM_NAME" 2>/dev/null || echo false)" = true ]; then
    sim_log "WARNING: stopping the running container $SIM_NAME (no --reuse); if another run_*_sim.sh is using it, that run is killed (one simulator at a time)"
    docker stop -t 30 "$SIM_NAME" >/dev/null
  fi
  local x11=(); [ "$SIM_X11" = 1 ] && x11=(--x11)
  local gpu=(); [ "$SIM_GPU" = 1 ] || gpu=(--no-gpu)
  local e=() v
  for v in "${SIM_ENV[@]}"; do e+=(-e "$v"); done
  sim_log "starting container $SIM_NAME (ws=$SIM_WS, dds=$SIM_DDS, gpu=$SIM_GPU)"
  TTAW_AW_QUIET=1 "$SIM_SCRIPT_DIR/run.sh" --detach --name "$SIM_NAME" --ws "$SIM_WS" "${gpu[@]}" "${x11[@]}" "${e[@]}" \
    -v "$SIM_SCRIPT_DIR:/ttaw_scripts:ro" -v "$SIM_LOG_ROOT:/ttaw_logs" >/dev/null
}

# sim_container_down   stop the stack and the container unless --keep
sim_container_down() {
  [ "$SIM_STACK_UP" = 1 ] && sim_stop_stack
  [ -n "$SIM_GPU_PID" ] && { kill "$SIM_GPU_PID" 2>/dev/null || true; SIM_GPU_PID=""; }
  if [ "$SIM_KEEP" = 1 ]; then
    sim_log "--keep: container $SIM_NAME left running (docker stop $SIM_NAME to end it; scripts/autoware/run.sh --name $SIM_NAME --exec -- ros2 topic list)"
  else
    docker stop -t 30 "$SIM_NAME" >/dev/null 2>&1 || true
    docker rm "$SIM_NAME" >/dev/null 2>&1 || true
  fi
}

# sim_new_run_dir LABEL   create <root>/<utc>_<label>; sets SIM_RUN_DIR (host) and SIM_RUN_CDIR (container)
sim_new_run_dir() {
  local stamp; stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  SIM_RUN_DIR="$SIM_LOG_ROOT/${stamp}_$1"
  SIM_RUN_CDIR="/ttaw_logs/${stamp}_$1"
  mkdir -p "$SIM_RUN_DIR"
  sim_log "run directory: $SIM_RUN_DIR"
}

# Packages whose prefix decides the BASELINE line (all exist in the image AND in the overlay built by build_overlay.sh).
SIM_PROV_PKGS="autoware_launch autoware_planning_launch autoware_diffusion_planner autoware_lidar_centerpoint autoware_trajectory_modifier"

# sim_baseline_verdict FILE   read the "  <package> <prefix>" lines of a provenance file and print ONE line:
#   BASELINE: yes ...      every package in SIM_PROV_PKGS resolved to an existing prefix under /ws/install (the overlay)
#   BASELINE: NO ...       resolved, but at least one is the prebuilt image (/opt/autoware) or another non-overlay prefix, and/or the
#                          "pkg" row of autoware_diffusion_planner (copied from overlay_fingerprint.txt, tab separated: pkg name version repo
#                          commit WORKTREE why prefix) says worktree = dirty: the planner is patched, i.e. the Phase 1 TT variant
#                          ("planner patched", with the first 12 hex digits of the patch sha256 line of overlay_sync.sh when recorded)
#   BASELINE: UNKNOWN ...  a package is missing from the file or "not found" (container not started, ros2 failed): nothing is claimed
# Provenance files without a planner row (every file written before Phase 1) keep their old verdicts.
sim_baseline_verdict() {
  local f="$1" p v bad="" pre="" wt="" psha="" why=""
  for p in $SIM_PROV_PKGS; do
    v="$(sed -n -E "/^  $p +/{s///p;q}" "$f" 2>/dev/null || true)"
    case "$v" in
      /ws/install/*) ;;
      /opt/autoware/*|/opt/ros/*) pre="$pre $p" ;;
      *) bad="$bad $p" ;;      # empty (line missing), "NOT FOUND ...", "Package ... not found", an error text
    esac
  done
  wt="$(awk -F'\t' '$1 ~ /^ *pkg$/ && $2 == "autoware_diffusion_planner" { print $6; exit }' "$f" 2>/dev/null || true)"
  if [ -n "$bad" ]; then echo "BASELINE: UNKNOWN (no existing prefix for:$bad; is the container up and the overlay built?)"; return; fi
  [ -z "$pre" ] || why="prebuilt image packages, not the overlay:$pre"
  if [ "$wt" = dirty ]; then
    psha="$(grep -m1 -oE '^  [0-9a-f]{64}  [^ ]*[.]patch' "$f" 2>/dev/null | awk '{ print substr($1, 1, 12) }' || true)"
    why="${why:+$why; }planner patched: autoware_diffusion_planner worktree is dirty, TT variant, patch sha256 ${psha:-not recorded}"
  fi
  if [ -n "$why" ]; then echo "BASELINE: NO ($why)"
  else echo "BASELINE: yes (overlay /ws/install shadows the image for all of: $SIM_PROV_PKGS)"; fi
}

# sim_provenance   which Autoware packages this run uses (overlay = pinned baseline, underlay = prebuilt image)
sim_provenance() {
  {
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "image: $(docker inspect -f '{{.Config.Image}} {{.Image}}' "$SIM_NAME" 2>/dev/null)"
    echo "ws: $SIM_WS"
    # the pkg rows of the two Phase 1 packages decide the "planner patched" verdict (tab separated, like in the fingerprint)
    [ -f "$SIM_WS/overlay_fingerprint.txt" ] && { echo "overlay_fingerprint:"; grep -E $'^(# (generated|image|manifest|underlay|mode)|repo|pkg\t(autoware_diffusion_planner|autoware_tt_client)\t)' "$SIM_WS/overlay_fingerprint.txt" | sed 's/^/  /'; }
    [ -f "$SIM_WS/overlay_patch.sha256" ] && { echo "overlay_patch_sha256 (written by overlay_sync.sh):"; sed 's/^/  /' "$SIM_WS/overlay_patch.sha256"; }
    echo "package prefixes (/ws/install = overlay built by build_overlay.sh at the pinned autoware_universe 9ceaccf, /opt/autoware = prebuilt image):"
    sim_exec bash -c 'for p in '"$SIM_PROV_PKGS"'; do d="$(ros2 pkg prefix $p 2>&1 | tail -1)"; [ -d "$d" ] || d="NOT FOUND ($d)"; printf "  %-34s %s\n" "$p" "$d"; done'
    echo "dds: $SIM_DDS ${SIM_ENV[*]:-}"
    if [ "$SIM_GPU" = 1 ]; then echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null)"
    else echo "gpu: none (container started with --no-gpu; the host GPU is not used)"; fi
    echo "CUDA_VISIBLE_DEVICES in container: [$(sim_exec bash -c 'echo ${CUDA_VISIBLE_DEVICES-unset}')]"
    [ "$SIM_GPU" = 1 ] || echo "nvidia device nodes in container: [$(sim_exec bash -c 'ls /dev/nvidia* 2>/dev/null | paste -sd" " -')]"
  } >"$SIM_RUN_DIR/provenance.txt" 2>&1 || true
  local verdict; verdict="$(sim_baseline_verdict "$SIM_RUN_DIR/provenance.txt")"
  echo "$verdict" >>"$SIM_RUN_DIR/provenance.txt"
  case "$verdict" in
    "BASELINE: yes"*) ;;
    "BASELINE: NO (planner patched"*) sim_log "NOTE: $verdict; this run is the Phase 1 TT variant (aw_ws_tt), not the TensorRT baseline" ;;
    "BASELINE: NO"*) sim_log "WARNING: $verdict; this run is NOT the pinned baseline (run scripts/autoware/build_overlay.sh first)" ;;
    *) sim_log "WARNING: $verdict; see provenance.txt" ;;
  esac
}

# sim_gpu_sampler_start  1 Hz nvidia-smi samples of the whole GPU into $SIM_RUN_DIR/gpu.csv (host side, no extra container)
sim_gpu_sampler_start() {
  [ "$SIM_GPU" = 1 ] || return 0          # --no-gpu: the host GPU is not part of the run
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,clocks.sm,power.draw,temperature.gpu --format=csv -l 1 \
    >"$SIM_RUN_DIR/gpu.csv" 2>/dev/null &
  SIM_GPU_PID=$!
}

# sim_gpu_summary  mean/max GPU utilisation + memory over the sampled window, and the compute processes seen by nvidia-smi
sim_gpu_summary() {
  [ -n "$SIM_GPU_PID" ] && { kill "$SIM_GPU_PID" 2>/dev/null || true; wait "$SIM_GPU_PID" 2>/dev/null || true; SIM_GPU_PID=""; }
  [ -s "$SIM_RUN_DIR/gpu.csv" ] || return 0
  python3 - "$SIM_RUN_DIR/gpu.csv" >"$SIM_RUN_DIR/gpu_summary.txt" <<'EOF'
import csv, sys, statistics
rows = list(csv.reader(open(sys.argv[1])))[1:]
def col(i, unit):
    out = []
    for r in rows:
        try: out.append(float(r[i].replace(unit, "").strip()))
        except (ValueError, IndexError): pass
    return out
for name, i, unit in (("gpu_util_pct", 1, "%"), ("mem_used_MiB", 3, "MiB"), ("sm_clock_MHz", 4, "MHz"), ("power_W", 5, "W")):
    v = col(i, unit)
    if v: print(f"{name}: n={len(v)} mean={statistics.mean(v):.1f} median={statistics.median(v):.1f} max={max(v):.1f}")
EOF
  cat "$SIM_RUN_DIR/gpu_summary.txt" >&2 || true
}

# sim_gpu_apps   record which processes nvidia-smi sees on the GPU (proves the container's processes use the 5090)
sim_gpu_apps() {
  [ "$SIM_GPU" = 1 ] || return 0
  { echo "--- nvidia-smi (host view) $(date -u +%T)"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
    echo "--- same pids inside the container namespace:"; sim_exec bash -c 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1 | head -20' 2>&1; } \
    >>"$SIM_RUN_DIR/gpu_apps.txt" || true
}

# sim_launch_bg NAME CMD...   start CMD in the container as a detached session leader, output to $SIM_RUN_DIR/NAME.log.
# setsid -f (not "cmd &" in a non-interactive shell, which would leave SIGINT ignored in the whole process tree and make
# a later Ctrl-C style shutdown impossible).
sim_launch_bg() {
  local name="$1"; shift
  local cmd inner; cmd="$(printf '%q ' "$@")"
  inner="echo \$\$ >$SIM_RUN_CDIR/$name.pid; exec $cmd >$SIM_RUN_CDIR/$name.log 2>&1 </dev/null"
  sim_exec bash -c "cd /ws && setsid -f bash -c $(printf '%q' "$inner")"
  SIM_STACK_UP=1
}

# sim_stop_bg NAME   SIGINT the process group of sim_launch_bg NAME (ros2 launch shuts nodes down), TERM/KILL after a grace period
sim_stop_bg() {
  local name="$1"
  sim_exec bash -c "
    pid=\$(cat $SIM_RUN_CDIR/$name.pid 2>/dev/null) || exit 0
    kill -0 \$pid 2>/dev/null || exit 0
    kill -INT -\$pid 2>/dev/null
    for i in \$(seq 1 40); do kill -0 \$pid 2>/dev/null || exit 0; sleep 1; done
    kill -TERM -\$pid 2>/dev/null; sleep 5; kill -KILL -\$pid 2>/dev/null; true" || true
}

sim_stop_stack() {
  sim_log "stopping the Autoware stack (SIGINT, up to 40 s)"
  sim_stop_bg launch
  # stragglers (rare): composable containers that ignore the first SIGINT
  sim_exec bash -c "pkill -INT -f '[c]omponent_container' ; sleep 1; true" >/dev/null 2>&1 || true
  sim_kill_leftovers
  SIM_STACK_UP=0
}

# sim_wait_stack SECONDS SERVICE...   wait until the launch process is alive and all SERVICEs exist; returns 1 on timeout/death
sim_wait_stack() {
  local limit="$1"; shift
  local t0=$SECONDS svc ok
  while [ $((SECONDS - t0)) -lt "$limit" ]; do
    if ! sim_exec bash -c "kill -0 \$(cat $SIM_RUN_CDIR/launch.pid) 2>/dev/null"; then
      sim_log "the launch process died; last log lines:"; tail -15 "$SIM_RUN_DIR/launch.log" >&2; return 1
    fi
    ok=1
    for svc in "$@"; do
      sim_exec bash -c "timeout 15 ros2 service list 2>/dev/null | grep -qx '$svc'" || { ok=0; break; }
    done
    if [ "$ok" = 1 ]; then sim_log "stack ready after $((SECONDS - t0)) s"; return 0; fi
    sleep 4
  done
  sim_log "stack not ready after ${limit} s"; return 1
}

# sim_error_summary NAME   count error lines per node in $SIM_RUN_DIR/NAME.log (the VehicleCmdFilter limiter messages and the
# costmap_generator tf errors before the first pose are stock behaviour and listed separately)
sim_error_summary() {
  local log="$SIM_RUN_DIR/$1.log"
  [ -f "$log" ] || return 0
  {
    echo "== lines containing [ERROR] / [FATAL] / 'process has died' / Traceback, by source (excluding known stock noise below) =="
    grep -E '\[ERROR\]|\[FATAL\]|process has died|Traceback' "$log" | grep -v 'VehicleCmdFilter' | grep -v 'Could not find a connection between' \
      | sed -E 's/^\[([a-zA-Z_0-9.-]+)-[0-9]+\].*\[(ERROR|FATAL)\].*\] \[([^]]*)\]:? ?(.{0,110}).*/\1 | \3 | \4/' | cut -c1-200 | sort | uniq -c | sort -rn | head -40
    echo "== stock noise: VehicleCmdFilter limiter messages: $(grep -c 'VehicleCmdFilter' "$log"); costmap_generator map->base_link tf errors (before the first pose): $(grep -c 'Could not find a connection between' "$log")"
    echo "== process died lines: $(grep -c 'process has died' "$log")"
  } >"$SIM_RUN_DIR/$1_errors.txt" 2>&1 || true
}
