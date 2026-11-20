#!/usr/bin/env bash
# outage_rehearsal.sh - node-level outage rehearsal N (docs/phase1/design.md 7.3, work item P1-5b). Chip-free and GPU-free.
#
# What it does, in order (every container is --no-gpu; it removes what it started):
#   1. starts the P1-4 FAKE server (overlay/src/autoware_tt_client/test/fake_ttaw_server.py, replaying response_empty_scene.json) in the
#      container --fake on the ttaw network,
#   2. starts   run_planning_sim.sh --backend tt --no-gpu --route ROUTE --ws $TTAW_HOME/aw_ws_tt --tt-url http://FAKE:20000 --name SIM
#      in the background (the closed loop: patched planner node -> fake server, the rest of the Autoware planning stack unchanged),
#   3. starts outage_recorder.py inside the simulator container (timestamps of candidate trajectories, /planning/trajectory, control
#      command, ego speed, inference_status and validator diagnostics, MRM / operation mode),
#   4. waits for the trigger (ego faster than --trigger-speed, or --fallback-s after the engage),
#   5. the drill (design 7.3 "Drill (run B)", same commands, on the fake container):
#         docker network disconnect ttaw FAKE   ; stamp = date -u +%s.%N when the command returns
#         hold HOLD s (measured from that stamp)
#         docker network connect ttaw FAKE      ; stamp when the command returns
#      with docker inspect (id, StartedAt, networks, IP), the fake's own request counters, a loopback /health inside the fake container,
#      and what the simulator container sees (name resolution, TCP connect to the old IP) before, inside and after the hold,
#   6. keeps observing SETTLE s after the reconnect, lets the drive finish (drive timeout), stops the stack and removes both containers,
#   7. outage_analyze.py computes detection delay, recovery, trajectory gaps, diagnostics and the downstream reaction.
#
# USAGE  scripts/autoware/outage_rehearsal.sh [--hold 8] [--settle 20] [--route short] [--label NAME] [--no-drill]
#                                             [--trigger-speed 3] [--fallback-s 25] [--drive-timeout 90] [--fake NAME] [--sim NAME] [-- extra run_planning_sim.sh args]
#   --no-drill   everything except step 5 (a baseline run: does the loop work against the fake server at all)
#   --real NAME  (P1-7 run B, chip window W1) the server is the ALREADY RUNNING container NAME (the real tt-model container, started by
#                scripts/tt/ttserve.sh ... --attach-net ttaw). No fake is started; the drill runs on NAME; this script never stops, removes or
#                restarts it (its cleanup only reconnects it to the network if the drill left it disconnected). Extra records in real mode:
#                `flock -n LOCK true` from this shell at the start of the drill, mid-hold, end of the hold and after the settle time (the chip lock
#                must stay HELD: rc 1), the host loopback /health (--loopback-url, default http://127.0.0.1:20000/health) instead of the
#                fake's, and `docker logs --timestamps NAME` of the drill window (drill_server_log.txt). --tt-url defaults to http://NAME:20000.
#   --lock FILE  lock file for the --real flock checks (default $TTAW_CHIP_LOCK)
#   --loopback-url URL   health URL on the host loopback for --real (default http://127.0.0.1:20000/health)
# Output: the run directory of run_planning_sim.sh ($TTAW_HOME/logs/aw_sim/<UTC>_planning_diffusion_planner_tt_<route>_<label>/) gets
#   drill.txt, drill_*.json (inspect, fake stats), recorder.jsonl, loadavg.txt, outage_report.{txt,json}; the console is <run dir>.console.txt next to it.
# Environment: TTAW_SIM_ALLOW_OTHER_STACKS=1 is passed through to run_planning_sim.sh (see its header).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"

REAL=""; LOCKF=""; LOOPBACK="http://127.0.0.1:20000/health"; FAKE_OWNED=1; NEED_RECONNECT=0
FAKE=ttaw-p15b-fake; SIM=ttaw-p15b-psim; NET=ttaw; HOLD=8; SETTLE=20; ROUTE=short; LABEL="n$(date +%H%M%S)"; DRILL=1
TRIG_SPEED=3; FALLBACK=25; DRIVE_TIMEOUT=90; EXTRA=()
FAKE_DIR="$(cd "$SD/../../overlay/src/autoware_tt_client/test" && pwd)"
WS="$TTAW_HOME/aw_ws_tt"
while [ $# -gt 0 ]; do
  case "$1" in
    --hold) HOLD="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --route) ROUTE="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --no-drill) DRILL=0; shift ;;
    --trigger-speed) TRIG_SPEED="${2:?}"; shift 2 ;;
    --fallback-s) FALLBACK="${2:?}"; shift 2 ;;
    --drive-timeout) DRIVE_TIMEOUT="${2:?}"; shift 2 ;;
    --fake) FAKE="${2:?}"; shift 2 ;;
    --real) REAL="${2:?}"; shift 2 ;;
    --lock) LOCKF="${2:?}"; shift 2 ;;
    --loopback-url) LOOPBACK="${2:?}"; shift 2 ;;
    --sim) SIM="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "outage_rehearsal.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
done
log() { echo "[rehearsal $(date +%H:%M:%S)] $*" >&2; }
now() { date -u +%s.%N; }
if [ -n "$REAL" ]; then
  FAKE="$REAL"; FAKE_OWNED=0; : "${LOCKF:=${TTAW_CHIP_LOCK:-}}"
  [ "$(docker inspect -f '{{.State.Running}}' "$FAKE" 2>/dev/null)" = true ] || { echo "--real: container $FAKE is not running" >&2; exit 3; }
  [ -n "$LOCKF" ] || { echo "--real needs a lock file to check (--lock FILE or TTAW_CHIP_LOCK)" >&2; exit 2; }
  [[ "$SIM" =~ ^ttaw- ]] || { echo "container names must start with ttaw-" >&2; exit 2; }
  docker inspect "$SIM" >/dev/null 2>&1 && { echo "container $SIM exists; refusing" >&2; exit 3; }
else
  for c in "$FAKE" "$SIM"; do
    [[ "$c" =~ ^ttaw- ]] || { echo "container names must start with ttaw-" >&2; exit 2; }
    docker inspect "$c" >/dev/null 2>&1 && { echo "container $c exists; refusing (remove it yourself if it is a leftover of yours)" >&2; exit 3; }
  done
fi

RUN=""; SIMPID=""; REC_PID=""; LOAD_PID=""; CONSOLE="$TTAW_HOME/logs/aw_sim/rehearsal_${LABEL}.console.txt"
mkdir -p "$TTAW_HOME/logs/aw_sim"
cleanup() {
  [ -n "$LOAD_PID" ] && kill "$LOAD_PID" 2>/dev/null
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null
  if [ -n "$SIMPID" ] && kill -0 "$SIMPID" 2>/dev/null; then log "stopping run_planning_sim.sh (its trap stops the stack and the container)"; kill -TERM "$SIMPID" 2>/dev/null; wait "$SIMPID" 2>/dev/null; fi
  # the --real server is never stopped or removed; if the drill left it off the network, put it back
  if [ "$NEED_RECONNECT" = 1 ]; then log "cleanup: reconnecting $FAKE to $NET"; docker network connect "$NET" "$FAKE" 2>&1 | sed 's/^/  /' >&2; fi
  if docker inspect "$SIM" >/dev/null 2>&1; then docker stop -t 30 "$SIM" >/dev/null 2>&1; docker rm "$SIM" >/dev/null 2>&1; fi
  if [ "$FAKE_OWNED" = 1 ] && docker inspect "$FAKE" >/dev/null 2>&1; then docker stop -t 30 "$FAKE" >/dev/null 2>&1; docker rm "$FAKE" >/dev/null 2>&1; fi
}
trap cleanup EXIT
trap 'exit 130' INT; trap 'exit 143' TERM

py_get() {
  if [ "$FAKE_OWNED" = 1 ]; then
    docker exec "$FAKE" python3 -I -c 'import sys, urllib.request as u; sys.stdout.write(u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5).read().decode())' "$1"
  else   # the real server: only its loopback publish, from the host (never docker exec into the tt-model container)
    python3 -I -c 'import sys, urllib.request as u; sys.stdout.write(u.build_opener(u.ProxyHandler({})).open(sys.argv[1], timeout=5).read().decode())' "$LOOPBACK"
  fi
}
flock_check() {   # real mode: the chip lock must stay held (rc 1). `flock -n` on a FREE lock would take it for an instant and rc would be 0.
  local rc=0; flock -n "$LOCKF" true || rc=$?
  rec "flock_n_$1=rc$rc at $(now) ($([ "$rc" = 1 ] && echo 'HELD, as required' || echo 'NOT HELD or error'))"
}
inspect_line() { docker inspect -f 'id={{.Id}} started={{.State.StartedAt}} running={{.State.Running}} restarts={{.RestartCount}} nets={{range $k,$v := .NetworkSettings.Networks}}{{$k}}:{{$v.IPAddress}},{{end}}' "$FAKE" 2>&1; }

# ---- 1. the server: the fake (started here) or the real container (--real)
if [ "$FAKE_OWNED" = 1 ]; then
log "starting the fake server container $FAKE on $NET (no GPU)"
TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --detach --name "$FAKE" --ws "$WS" -v "$FAKE_DIR:/ttaw_fake:ro" -- \
  python3 -I -B /ttaw_fake/fake_ttaw_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --response /ttaw_fake/data/response_empty_scene.json >/dev/null || { echo "cannot start $FAKE" >&2; exit 4; }
for _ in $(seq 1 30); do py_get http://127.0.0.1:20000/health >/dev/null 2>&1 && break; sleep 0.5; done
py_get http://127.0.0.1:20000/health >/dev/null 2>&1 || { echo "fake server did not come up" >&2; exit 4; }
else
py_get >/dev/null 2>&1 || log "WARNING: --real: $LOOPBACK not answering"
fi
FAKE_IP0="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NET\").IPAddress}}" "$FAKE")"
log "server $FAKE up, $NET address $FAKE_IP0"

# ---- 2. the closed loop
log "starting run_planning_sim.sh --backend tt --no-gpu --route $ROUTE --tt-url http://$FAKE:20000 --name $SIM (console $CONSOLE)"
"$SD/run_planning_sim.sh" --backend tt --no-gpu --route "$ROUTE" --ws "$WS" --tt-url "http://$FAKE:20000" --name "$SIM" --label "$LABEL" \
  --drive-timeout "$DRIVE_TIMEOUT" "${EXTRA[@]}" >"$CONSOLE" 2>&1 &
SIMPID=$!
for _ in $(seq 1 120); do
  RUN="$(ls -d "$TTAW_HOME"/logs/aw_sim/*_"$LABEL" 2>/dev/null | tail -1)"
  [ -n "$RUN" ] && [ "$(docker inspect -f '{{.State.Running}}' "$SIM" 2>/dev/null)" = true ] && break
  kill -0 "$SIMPID" 2>/dev/null || { echo "run_planning_sim.sh ended early:" >&2; tail -20 "$CONSOLE" >&2; exit 5; }
  sleep 1
done
[ -n "$RUN" ] || { echo "no run directory for label $LABEL" >&2; exit 5; }
RUNB="$(basename "$RUN")"
log "run directory $RUN"
cp -f "$CONSOLE" "$RUN/console_start.txt" 2>/dev/null || true
( while :; do echo "$(now) $(cut -d' ' -f1-3 /proc/loadavg)"; sleep 5; done ) >"$RUN/loadavg.txt" 2>/dev/null &
LOAD_PID=$!

# ---- 3. recorder inside the simulator container (same DDS environment as sim_exec)
TTAW_AW_QUIET=1 "$SD/run.sh" --name "$SIM" --exec -e CYCLONEDDS_URI=file:///ttaw_scripts/cyclonedds_ttaw_unicast.xml -e CUDA_VISIBLE_DEVICES= -- \
  python3 /ttaw_scripts/outage_recorder.py --out "/ttaw_logs/$RUNB/recorder.jsonl" --trigger-file "/ttaw_logs/$RUNB/outage_trigger" \
  --trigger-speed "$TRIG_SPEED" --fallback-s "$FALLBACK" </dev/null >"$RUN/recorder.console" 2>&1 &
REC_PID=$!

# ---- 4. wait for the trigger
log "waiting for the trigger (ego speed >= $TRIG_SPEED m/s, or $FALLBACK s after the engage)"
for _ in $(seq 1 3000); do
  [ -f "$RUN/outage_trigger" ] && break
  kill -0 "$SIMPID" 2>/dev/null || { log "run_planning_sim.sh ended before the trigger"; break; }
  sleep 0.2
done
[ -f "$RUN/outage_trigger" ] && log "trigger: $(cat "$RUN/outage_trigger")" || log "NO TRIGGER"

# ---- 5. the drill
D="$RUN/drill.txt"; : >"$D"
rec() { echo "$*" >>"$D"; }
fake_stats() { [ "$FAKE_OWNED" = 1 ] && py_get http://127.0.0.1:20001/stats >"$RUN/drill_fake_stats_$1.json" 2>&1; return 0; }   # the fake's own records; none for the real server
if [ "$DRILL" = 1 ] && [ -f "$RUN/outage_trigger" ]; then
  rec "hold_requested_s=$HOLD"; rec "settle_s=$SETTLE"; rec "network=$NET"; rec "fake=$FAKE"; rec "sim=$SIM"
  rec "inspect_before=$(inspect_line)"
  docker network inspect "$NET" -f '{{range .Containers}}{{.Name}} {{.IPv4Address}}; {{end}}' >"$RUN/drill_network_before.txt" 2>&1
  fake_stats before
  docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' >"$RUN/drill_docker_stats_before.txt" 2>&1
  rec "loadavg_before=$(cut -d' ' -f1-3 /proc/loadavg)"
  [ "$FAKE_OWNED" = 0 ] && { rec "server_loopback_health_before=$(py_get 2>&1 | tr -d '\n' | cut -c1-200)"; flock_check start; }
  NEED_RECONNECT=$((1 - FAKE_OWNED)); T_D0="$(now)"
  docker network disconnect "$NET" "$FAKE"; rc_d=$?; T_D="$(now)"
  rec "t_disconnect_returned=$T_D"; rec "disconnect_rc=$rc_d"
  log "disconnected $FAKE from $NET at $T_D (rc $rc_d)"
  T_MID="$(awk -v t="$T_D" -v h="$HOLD" 'BEGIN{printf "%.6f", t + h/2}')"
  sleep "$(awk -v n="$(now)" -v t="$T_MID" 'BEGIN{d=t-n; print (d>0?d:0)}')"
  rec "mid_hold_stamp=$(now)"; rec "inspect_mid_hold=$(inspect_line)"
  [ "$FAKE_OWNED" = 0 ] && flock_check mid_hold
  fake_stats mid
  rec "fake_loopback_health_mid_hold=$(py_get http://127.0.0.1:20000/health 2>&1 | tr -d '\n' | cut -c1-200)"
  rec "sim_view_mid_hold=$(TTAW_AW_QUIET=1 "$SD/run.sh" --name "$SIM" --exec -- python3 -c "
import socket
for h in ('$FAKE', '$FAKE_IP0'):
    try:
        a = socket.getaddrinfo(h, 20000, socket.AF_INET, socket.SOCK_STREAM)[0][4]
        s = socket.socket(); s.settimeout(1.0); s.connect(a); print(h, 'connected'); s.close()
    except Exception as e:
        print(h, type(e).__name__, e)
" </dev/null 2>&1 | paste -sd'|' -)"
  T_END="$(awk -v t="$T_D" -v h="$HOLD" 'BEGIN{printf "%.6f", t + h}')"
  sleep "$(awk -v n="$(now)" -v t="$T_END" 'BEGIN{d=t-n; print (d>0?d:0)}')"
  fake_stats end_hold
  rec "inspect_end_hold=$(inspect_line)"
  [ "$FAKE_OWNED" = 0 ] && flock_check end_hold
  rec "t_connect_start=$(now)"
  docker network connect "$NET" "$FAKE"; rc_c=$?; T_C="$(now)"
  [ "$rc_c" = 0 ] && NEED_RECONNECT=0
  rec "t_connect_returned=$T_C"; rec "connect_rc=$rc_c"
  log "reconnected $FAKE to $NET at $T_C (rc $rc_c); actual hold $(awk -v a="$T_D" -v b="$T_C" 'BEGIN{printf "%.3f", b-a}') s"
  rec "inspect_after=$(inspect_line)"
  rec "loadavg_after_connect=$(cut -d' ' -f1-3 /proc/loadavg)"
  sleep "$SETTLE"
  rec "t_settle_end=$(now)"
  rec "inspect_final=$(inspect_line)"
  if [ "$FAKE_OWNED" = 0 ]; then
    flock_check after_settle
    rec "server_loopback_health_after=$(py_get 2>&1 | tr -d '\n' | cut -c1-200)"
    docker logs --timestamps --since "${T_D0%.*}" "$FAKE" >"$RUN/drill_server_log.txt" 2>&1   # the server's own log of the drill window (reads the log, touches nothing)
  fi
  fake_stats final
  docker network inspect "$NET" -f '{{range .Containers}}{{.Name}} {{.IPv4Address}}; {{end}}' >"$RUN/drill_network_after.txt" 2>&1
else
  log "no drill (--no-drill or no trigger)"; rec "drill=skipped"
  sleep "$SETTLE"
  fake_stats final
fi

# ---- 6. let the drive finish, then stop everything
log "waiting for run_planning_sim.sh to finish (drive timeout $DRIVE_TIMEOUT s)"
for _ in $(seq 1 $((DRIVE_TIMEOUT + 120))); do kill -0 "$SIMPID" 2>/dev/null || break; sleep 1; done
wait "$SIMPID" 2>/dev/null; SIM_RC=$?; SIMPID=""
rec "run_planning_sim_rc=$SIM_RC"
[ -n "$REC_PID" ] && { kill "$REC_PID" 2>/dev/null; REC_PID=""; }
kill "$LOAD_PID" 2>/dev/null; LOAD_PID=""
cp -f "$CONSOLE" "$RUN/console.txt" 2>/dev/null || true

# ---- 7. analysis (needs the run to be over: the launch log is complete)
log "analysis"
python3 -I "$SD/outage_analyze.py" "$RUN" 2>&1 | tee "$RUN/outage_report.txt"
log "done; run directory $RUN"
