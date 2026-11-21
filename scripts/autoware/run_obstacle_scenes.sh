#!/usr/bin/env bash
# run_obstacle_scenes.sh - the dummy cars and pedestrians scenes of Phase 2 for ONE backend (tensorrt on the GPU, or tt with --no-gpu; stock = the
# rule-based planner on the CPU, the baseline of docs/phase0/autoware.md, which needs neither a GPU nor a server).
#
# Reproduces the earlier obstacle matrix (docs/phase0/autoware.md, "Dummy cars and pedestrians"): for every scene a FRESH headless stack
#   run_planning_sim.sh --planner diffusion_planner --backend B [--no-gpu] --route short --no-drive     (stack up, nothing driven)
# then obstacle_scenario.py --scene S inside the container (it puts the ego on the short route, spawns the dummies, engages, measures the
# footprint gap to every object the planner sees, overlap, stopping, speed profile, arrival), then the stack and the container are stopped.
# One scene = one stack, so a scene never inherits objects, a route or an operation mode from the one before.
#
# Scenes (obstacle_scenario.py header has the geometry): none peds cars mixed blocked ped_block lead_slow, plus
#   traffic   the same headless stack with rviz_assist.py running (--traffic N --seed SEED --pcd-relay 0 --map-relay 0, no RViz): N roaming dummy
#             cars that keep their distance (IDM), and the ego drives the short route (obstacle_scenario.py --scene none, which measures every
#             object the planner sees). Order of events: ego initialised and route set (drive_planning_sim.py --no-engage), the assist is started
#             and given --traffic-wait s to bring all cars up, then the drive. obstacle_scenario.py and drive_planning_sim.py send a stock
#             "delete all objects" first, which the assist treats as the end of the traffic; for this scene the call is disabled in a tiny wrapper
#             (written to the run directory as traffic_scene_wrapper.py) so the traffic stays. Result = the obstacle_scenario.py report (arrived,
#             overlap, minimum gap to a car / pedestrian, speed profile) plus a "traffic" block: the number of COLLISION lines in the assist log
#             (the ego is not stopped by a collision, the simulator has no collision model), the first of them, whether all cars were up, seed.
#             The seed fixes which lanes the cars take, not the timing of their spawns relative to the ego: runs are repeatable, not identical.
#
# NOTE for rehearsals: the FAKE TT server of overlay/src/autoware_tt_client/test replays one fixed empty-scene answer. With any object in the scene the
#   node refuses it ("Inference failed: tt: predicted_agent_rows [] differ from the valid neighbour rows"), no trajectory is published and the engage is
#   never accepted (setup_failed). Against the fake only the scene "none" (and "traffic" with --traffic 0) can run; use --backend stock for a rehearsal
#   with objects.
#
# USAGE  scripts/autoware/run_obstacle_scenes.sh --backend tensorrt|tt|stock [options]
#   --backend B            required: tensorrt, tt or stock. tt implies --no-gpu (no GPU device, CUDA_VISIBLE_DEVICES empty in the container), workspace
#                          $TTAW_HOME/aw_ws_tt and the server http://tt-model-diffusion-planner-p150-default:20000 (run_planning_sim.sh defaults).
#                          stock = run_planning_sim.sh --planner stock --no-gpu: no TensorRT, no server, no GPU (chip-free rehearsals and the stock baseline)
#   --scenes LIST          space or comma separated, default: none peds cars mixed blocked ped_block lead_slow traffic
#   --out-dir DIR          default $TTAW_HOME/logs/phase2/scenes_<UTC>_<backend>. Gets obs_<backend>_<scene>.json (the per-scene report),
#                          <scene>.console.txt, scenes_summary.json, scenes.log and stacks/<UTC>_<label>/ (the run directories of the stacks:
#                          launch.log, provenance.txt, obstacle_<scene>.json/.out, rviz_assist.log, server_log_delta.txt)
#   --name NAME            container name (default ttaw-p2-scene; must start with ttaw-; removed after every scene)
#   --ws DIR  --tt-url URL   passed to run_planning_sim.sh (tt-url only with --backend tt)
#   --server-container C   tt: record the line count of `docker logs C` before and after every scene and keep the lines in between in
#                          <run dir>/server_log_delta.txt (what the server saw during the scene)
#   --timeout S            obstacle_scenario.py --timeout (seconds of driving, default 120)    --stuck S   its --stuck (default 15)
#   --wait S               stack start-up limit (run_planning_sim.sh --wait, default 150)
#   --seed N  --traffic N  traffic scene: assist seed (default 20261121) and number of cars (default 10)
#   --traffic-wait S       traffic scene: how long to wait for all cars to be up (default 60)
#   --label-prefix P       run label prefix (default p2; labels are P_<backend>_scene_<scene>)
#   --force                run a scene again although obs_<backend>_<scene>.json exists (default: skip it, so the script is resumable)
#   --allow-other-stacks   TTAW_SIM_ALLOW_OTHER_STACKS=1: start next to another ttaw-aw-* container (the owner's idle RViz session). A deviation,
#                          for chip-free plumbing tests only; timing-sensitive runs must not do this.
#
# OUTPUT  stdout: one line per scene  SCENE_RESULT scene=S rc=N status=ok|setup_failed|stack_failed|timeout|skipped run_dir=... report=...
#         rc is obstacle_scenario.py's exit code: 0 arrived without footprint overlap, 1 arrived with overlap or stopped before the goal, 2
#         setup failed. A report with rc 0 or 1 is a RESULT (an overlap or a stop is not a failure of the run).
# EXIT    0 every requested scene produced a report (rc 0 or 1) or was skipped; 3 at least one scene could not be run (stack did not start, setup
#         failed, timeout): nothing in the report is a result for that scene; 1 bad arguments.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SD/sim_common.sh"

ALL_SCENES="none peds cars mixed blocked ped_block lead_slow traffic"
BACKEND=""; SCENES="$ALL_SCENES"; OUT=""; NAME=ttaw-p2-scene; WS=""; TT_URL=""; SERVER_CONT=""
OBS_TIMEOUT=120; STUCK=15; WAIT=150; SEED=20261121; NTRAFFIC=10; TRAFFIC_WAIT=60; LPFX=p2; FORCE=0; ALLOW_OTHER=0
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "run_obstacle_scenes.sh: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --scenes) SCENES="${2:?}"; shift 2 ;;
    --out-dir) OUT="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --ws) WS="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --server-container) SERVER_CONT="${2:?}"; shift 2 ;;
    --timeout) OBS_TIMEOUT="${2:?}"; shift 2 ;;
    --stuck) STUCK="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    --traffic) NTRAFFIC="${2:?}"; shift 2 ;;
    --traffic-wait) TRAFFIC_WAIT="${2:?}"; shift 2 ;;
    --label-prefix) LPFX="${2:?}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --allow-other-stacks) ALLOW_OTHER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option '$1'" ;;
  esac
done
case "$BACKEND" in tensorrt|tt|stock) ;; *) die "--backend tensorrt|tt|stock is required" ;; esac
[[ "$NAME" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "container name '$NAME' must match ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*\$"
[[ "$NAME" =~ ^ttaw-aw- ]] && die "container names ttaw-aw-* belong to the owner's / chip window's simulators; use another name (default ttaw-p2-scene)"
[ -z "$TT_URL" ] || [ "$BACKEND" = tt ] || die "--tt-url needs --backend tt"
SCENES="${SCENES//,/ }"
for s in $SCENES; do
  case " $ALL_SCENES " in *" $s "*) ;; *) die "unknown scene '$s' (one of: $ALL_SCENES)" ;; esac
done
[ -n "$SCENES" ] || die "no scene requested"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/phase2/scenes_$(date -u +%Y%m%dT%H%M%SZ)_$BACKEND"
mkdir -p "$OUT/stacks" || die "cannot create $OUT"
OUT="$(cd "$OUT" && pwd)"
LOG="$OUT/scenes.log"
log() { echo "[scenes $(date +%H:%M:%S)] $*" | tee -a "$LOG" >&2; }

# ---- the container environment of this backend, exactly as run_planning_sim.sh sets it (sim_exec needs SIM_ENV and SIM_NAME)
SIM_NAME="$NAME"; SIM_DDS=unicast
if [ "$BACKEND" = tensorrt ]; then SIM_GPU=1; else SIM_GPU=0; fi
sim_dds_env
export TTAW_SIM_ALLOW_OTHER_STACKS="$ALLOW_OTHER"

CHILD=""
cleanup_container() {   # the container of this script (name checked above) and the stack in it; safe to call twice
  docker inspect "$NAME" >/dev/null 2>&1 || return 0
  if [ -n "${SIM_RUN_CDIR:-}" ] && [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ]; then
    SIM_STACK_UP=1; SIM_KEEP=0; sim_container_down      # SIGINT to the launch, leftovers killed, docker stop + rm
  fi
  docker stop -t 30 "$NAME" >/dev/null 2>&1 || true
  docker rm "$NAME" >/dev/null 2>&1 || true
}
on_exit() {
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
  cleanup_container
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# run_child LOGFILE CMD...  run in the background and wait, so a trapped signal is handled at once; sets RC
run_child() {
  local f="$1"; shift
  "$@" >"$f" 2>&1 </dev/null &
  CHILD=$!
  wait "$CHILD"; RC=$?
  CHILD=""
}

server_lines() { docker logs "$SERVER_CONT" 2>&1 | wc -l; }

[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)" = true ] && die "container $NAME is running already; remove it first (docker stop $NAME) or pick another --name"
docker rm "$NAME" >/dev/null 2>&1 || true

write_summary() {   # SCENE RC STATUS RUN_DIR REPORT START END
  python3 -I - "$OUT/scenes_summary.json" "$BACKEND" "$@" <<'EOF'
import json, os, sys
path, backend, scene, rc, status, run_dir, report, t0, t1 = sys.argv[1:10]
try:
    doc = json.load(open(path))
except (OSError, ValueError):
    doc = {"backend": backend, "scenes": []}
doc["scenes"] = [s for s in doc["scenes"] if s.get("scene") != scene] + [
    {"scene": scene, "rc": int(rc), "status": status, "run_dir": run_dir, "report": report, "start_epoch": float(t0), "end_epoch": float(t1)}]
tmp = path + ".tmp"
json.dump(doc, open(tmp, "w"), indent=1)
os.replace(tmp, path)
EOF
}

NFAIL=0
for SCENE in $SCENES; do
  REPORT="$OUT/obs_${BACKEND}_${SCENE}.json"
  if [ -s "$REPORT" ] && [ "$FORCE" = 0 ]; then
    log "scene $SCENE: $REPORT exists, skipped (--force runs it again)"
    echo "SCENE_RESULT scene=$SCENE rc=- status=skipped run_dir=- report=$REPORT"
    continue
  fi
  LABEL="${LPFX}_${BACKEND}_scene_${SCENE}"
  CON="$OUT/$SCENE.console.txt"
  T0="$(date +%s.%N)"
  RUN=""; SIM_RUN_DIR=""; SIM_RUN_CDIR=""; STATUS=ok; SRC=0; L0=""; TRAFFIC_UP=false
  log "scene $SCENE ($BACKEND): starting a fresh headless stack (container $NAME)"
  if [ "$BACKEND" = stock ]; then
    cmd=("$SD/run_planning_sim.sh" --planner stock --no-gpu --route short --no-drive --label "$LABEL" --name "$NAME" --wait "$WAIT")
  else
    cmd=("$SD/run_planning_sim.sh" --planner diffusion_planner --backend "$BACKEND" --route short --no-drive --label "$LABEL" --name "$NAME" --wait "$WAIT")
    [ "$BACKEND" = tt ] && cmd+=(--no-gpu)
  fi
  [ -n "$WS" ] && cmd+=(--ws "$WS")
  [ -n "$TT_URL" ] && cmd+=(--tt-url "$TT_URL")
  [ -n "$SERVER_CONT" ] && L0="$(server_lines)"
  SIM_LOG_ROOT="$OUT/stacks" run_child "$CON" "${cmd[@]}"
  RUN="$(sed -n 's/.*run directory: //p' "$CON" | head -1)"
  if [ "$RC" != 0 ] || [ -z "$RUN" ]; then
    STATUS=stack_failed; SRC=2
    log "scene $SCENE: the stack did not start (run_planning_sim.sh rc=$RC); last console lines:"; tail -5 "$CON" | sed 's/^/    /' | tee -a "$LOG" >&2
  else
    SIM_RUN_DIR="$RUN"; SIM_RUN_CDIR="/ttaw_logs/$(basename "$RUN")"
    echo "stack up after $(grep -o 'stack_start_s: [0-9]*' "$RUN/provenance.txt" 2>/dev/null | head -1)" >>"$LOG"
    OBS_OUT="$RUN/obstacle_$SCENE.json"
    if [ "$SCENE" = traffic ]; then
      # 1. ego on the start pose with the route set (this also sends the stock delete-all, before the assist exists)
      sim_exec python3 /ttaw_scripts/drive_planning_sim.py --route short --no-engage --report "$SIM_RUN_CDIR/traffic_setup.json" \
        >"$RUN/traffic_setup.out" 2>&1 </dev/null || { STATUS=setup_failed; SRC=2; log "scene traffic: the setup step failed, see $RUN/traffic_setup.out"; }
    fi
    if [ "$STATUS" = ok ] && [ "$SCENE" = traffic ]; then
      # 2. the assist: roaming cars, collision log; no RViz, no map relay
      sim_launch_bg rviz_assist python3 /ttaw_scripts/rviz_assist.py --traffic "$NTRAFFIC" --seed "$SEED" --pcd-relay 0 --map-relay 0 </dev/null
      TRAFFIC_UP=false; t_end=$((SECONDS + TRAFFIC_WAIT))
      while [ "$SECONDS" -lt "$t_end" ]; do
        if grep -q "cars are driving" "$RUN/rviz_assist.log" 2>/dev/null; then TRAFFIC_UP=true; break; fi
        sim_exec bash -c "kill -0 \$(cat $SIM_RUN_CDIR/rviz_assist.pid) 2>/dev/null" </dev/null || { log "scene traffic: rviz_assist.py died, see $RUN/rviz_assist.log"; break; }
        sleep 2
      done
      log "scene traffic: all $NTRAFFIC cars up: $TRAFFIC_UP"
      cat >"$RUN/traffic_scene_wrapper.py" <<EOF
# written by run_obstacle_scenes.sh: obstacle_scenario.py --scene none with the stock "delete all objects" switched off (it would end the traffic)
import runpy, sys
sys.path.insert(0, "/ttaw_scripts")
import drive_planning_sim as dps
dps.Driver.delete_dummies = lambda self: None
sys.argv = ["obstacle_scenario.py", "--scene", "none", "--label", "$BACKEND", "--timeout", "$OBS_TIMEOUT", "--stuck", "$STUCK", "--report", "$SIM_RUN_CDIR/obstacle_traffic.json"]
runpy.run_path("/ttaw_scripts/obstacle_scenario.py", run_name="__main__")
EOF
      scene_cmd=(python3 "$SIM_RUN_CDIR/traffic_scene_wrapper.py")
    else
      scene_cmd=(python3 /ttaw_scripts/obstacle_scenario.py --scene "$SCENE" --label "$BACKEND" --timeout "$OBS_TIMEOUT" --stuck "$STUCK" --report "$SIM_RUN_CDIR/obstacle_$SCENE.json")
    fi
    if [ "$STATUS" = ok ]; then
      log "scene $SCENE: ${scene_cmd[*]}"
      echo "${scene_cmd[*]}" >"$RUN/scene_command.txt"
      e=(); for v in "${SIM_ENV[@]}"; do e+=(-e "$v"); done
      TTAW_AW_QUIET=1 timeout -k 20 $((OBS_TIMEOUT + 360)) "$SD/run.sh" --name "$NAME" --exec "${e[@]}" -- "${scene_cmd[@]}" \
        >"$RUN/obstacle_$SCENE.out" 2>&1 </dev/null
      SRC=$?
      if [ "$SRC" = 124 ] || [ "$SRC" = 137 ]; then STATUS=timeout; log "scene $SCENE: timed out on the host side ($((OBS_TIMEOUT + 360)) s)"
      elif [ ! -s "$OBS_OUT" ]; then STATUS=setup_failed; SRC=2; log "scene $SCENE: no report written; see $RUN/obstacle_$SCENE.out"
      elif [ "$SRC" = 2 ]; then STATUS=setup_failed; log "scene $SCENE: obstacle_scenario.py setup failed (rc 2), see $OBS_OUT"
      fi
    fi
    if [ "$SCENE" = traffic ]; then
      sim_exec bash -c "kill -TERM \$(cat $SIM_RUN_CDIR/rviz_assist.pid) 2>/dev/null; sleep 1; true" </dev/null >/dev/null 2>&1 || true
    fi
    # the final report file (only for a real result: rc 0 or 1) with the traffic block
    if [ "$STATUS" = ok ]; then
      python3 -I - "$OBS_OUT" "$REPORT" "$SCENE" "$RUN/rviz_assist.log" "$SEED" "$NTRAFFIC" "$TRAFFIC_UP" "$RUN" <<'EOF'
import json, os, re, sys
src, dst, scene, assist_log, seed, ntraf, up, run_dir = sys.argv[1:9]
rep = json.load(open(src))
if scene == "traffic":
    lines = open(assist_log, errors="replace").read().splitlines() if os.path.exists(assist_log) else []
    coll = [l for l in lines if re.search(r"COLLISION #\d+", l)]
    rep["traffic"] = {"cars_requested": int(ntraf), "seed": int(seed), "all_cars_up_before_drive": up == "true",
                      "collision_lines": len(coll), "first_collision_lines": [re.sub(r"^.*?COLLISION", "COLLISION", l)[:200] for l in coll[:5]],
                      "assist_log": assist_log, "assist_log_lines": len(lines)}
rep["scene_runner"] = "run_obstacle_scenes.sh"
rep["run_dir"] = run_dir
tmp = dst + ".tmp"
json.dump(rep, open(tmp, "w"), indent=1)
os.replace(tmp, dst)
EOF
    fi
    if [ -n "$SERVER_CONT" ] && [ -n "$L0" ]; then
      L1="$(server_lines)"
      { echo "container=$SERVER_CONT before=$L0 after=$L1"; } >"$RUN/server_log_counts.txt"
      all="$(docker logs --timestamps "$SERVER_CONT" 2>&1)"
      if [ "$L1" -ge "$L0" ]; then printf '%s\n' "$all" | sed -n "$((L0 + 1)),${L1}p" >"$RUN/server_log_delta.txt"
      else echo "server log shrank (rotated?) during the scene; delta not available" >"$RUN/server_log_delta.txt"; fi
    fi
  fi
  # the stack and the container are gone before the next scene starts
  cleanup_container
  for _ in $(seq 1 60); do docker inspect "$NAME" >/dev/null 2>&1 || break; sleep 1; done
  T1="$(date +%s.%N)"
  [ "$STATUS" = ok ] || NFAIL=$((NFAIL + 1))
  write_summary "$SCENE" "$SRC" "$STATUS" "${RUN:--}" "$([ -s "$REPORT" ] && echo "$REPORT" || echo -)" "$T0" "$T1"
  log "scene $SCENE: status=$STATUS rc=$SRC report=$([ -s "$REPORT" ] && echo "$REPORT" || echo none)"
  echo "SCENE_RESULT scene=$SCENE rc=$SRC status=$STATUS run_dir=${RUN:--} report=$([ -s "$REPORT" ] && echo "$REPORT" || echo -)"
done
[ "$NFAIL" = 0 ] || exit 3
exit 0
