#!/usr/bin/env bash
# record_rviz_video.sh - record one take of a demo video: a SECOND RViz renders offscreen (Xvfb inside the container, software GL) and ffmpeg
# records it while video_scenario.py drives a route (start -> checkpoint -> goal) and spawns bus / pedestrian / car interventions.
#
# Needs the interactive session of run_rviz_sim.sh (container ttaw-aw-viz with the planning simulator, rviz_assist.py, scripts mounted at
# /ttaw_scripts from THIS checkout; a different copy there is warned about) and, unless --no-server-check, a healthy Tenstorrent planner
# server (GET /health -> "status": "ok"). The owner's RViz on the X display of the session is never used: every X client here gets
# DISPLAY=:<free number> of our own Xvfb. Nothing is written into the repo; one take = one directory
# $TTAW_HOME/logs/video_<UTC>_<scenario>_take<N>/ (videos are data, not git):
#   video.mp4        H.264, yuv420p, constant frame rate, +faststart          report.json   verdict and measurements (video_scenario.py)
#   events.jsonl     one line per event (captions come from these)          ffprobe.json  duration / frames / size of the mp4
#   take_console.log take.log  rviz_offscreen.log  ffmpeg.log  xvfb.log  video.rviz (offscreen RViz config)  scenario.json  scenario_check.txt  command.txt
#
# USAGE  scripts/autoware/record_rviz_video.sh [--scenario NAME_OR_FILE] [--take N] [--out DIR] [--fps 15] [--size 1920x1080]
#            [--view topdown|follow] [--span 120] [--keep-traffic | --traffic N --buses N --pedestrians N]
#            [--restore-traffic N] [--restore-buses N] [--restore-pedestrians N] [--allow-hard] [--caption-offset "dx dy dz"]
#            [--crop auto|none|L,R,T,B] [--name ttaw-aw-viz] [--no-server-check] [--warmup 8] [--dry-run]
#   --scenario NAME_OR_FILE  scripts/autoware/video_scenarios/NAME.json (default showcase_1) or a JSON file
#   --take N           take number in the directory name (default: one more than the takes of this scenario under --out)
#   --out DIR          parent directory of the take directory (default $TTAW_HOME/logs; refused inside the repo)
#   --fps / --size     frame rate and frame size of the video (also the RViz window and the Xvfb screen; even numbers)
#   --view             topdown (default: TopDownOrtho tracking base_link, north-up, --span metres across the width, 120 = +-60 m around
#                      the ego; the session's own view targets 'viewer', a static frame at the map centre) or follow (camera behind the ego)
#   --keep-traffic     leave the roaming cars, buses and pedestrians of rviz_assist.py as they are (no DELETE_ALL, no count changed)
#   --traffic / --buses / --pedestrians N   the roaming objects during the take (default 0 / 0 / 0: a clean scene with only the
#                      scripted interventions). Any of them starts with DELETE_ALL, so exactly N new ones come (the current
#                      rviz_assist.py alone would not remove cars above a lower count); the bus / pedestrian topics only matter with the
#                      scene-seeding rviz_assist.py, the current one does not subscribe them (harmless)
#   --restore-traffic / --restore-buses / --restore-pedestrians N   the counts after the take (default: the last ones rviz_assist.log
#                      reports; a kind the log never mentions: 10 / 2 / 6 for the scene-seeding node, 10 / 0 / 0 for the current one)
#   --allow-hard       allow interventions of category 'hard' (blocked_in_lane: the Diffusion Planner drives into it)
#   --caption-offset "dx dy dz"  where the caption text floats, metres from the ego in the map frame (default topdown "0 -22 3": 22 m
#                      south of the ego = below it in the north-up view; follow "0 0 9": above it)
#   --crop             what of the RViz window becomes the video: auto (default) = the 3D render panel without the menu bar, the tool bar
#                      (with its interactive 2D Dummy tools), the dock handles and the status bar ("Reset", "15 fps"): chrome measured
#                      on the first real take, left 25, right 25, top 71, bottom 38 px; the panel is centred and padded back to --size
#                      with the render background colour (no scaling); none = the whole window; L,R,T,B = other margins in pixels
#   --no-server-check  record without a healthy TT planner server (the caption then names the backend the planner node reports)
#   --warmup S         seconds of offscreen rendering before ffmpeg starts (default 8: map, software GL start)
#   --dry-run          print every command instead of running it (needs no docker, no container; creates nothing)
# Environment: TTAW_VIDEO_APT=0 never runs apt; TTAW_VIDEO_GL_THREADS (default 4) llvmpipe threads; TTAW_VIDEO_TAKE_MAX (default 1800)
#   seconds before a take is stopped from here; TTAW_VIDEO_LOCK the lock file; TTAW_VIDEO_TEST_INTERRUPT=take (tests only: interrupt
#   right after the take started, to exercise the cleanup).
# Steps: lock (one take at a time) -> preflight -> tools in the container (ffmpeg xvfb x11-utils [+ libgl1-mesa-dri] by apt when missing,
#   timeout 600 s; REFUSED (exit 3) when apt would upgrade a package that is already installed: the running stack and the owner's RViz
#   use those libraries; the better route is to add them to scripts/autoware/Dockerfile.derived) -> Xvfb on a free display (:99 and
#   up) -> offscreen RViz config (a copy of the session's autoware.rviz, video_lib.video_rviz_config) -> rviz2 on that display
#   (LIBGL_ALWAYS_SOFTWARE=1, nice 10) -> its window exists + warmup -> video_scenario.py, detached in the container (pid, log and
#   exit-code files), polled from here -> when the take has set the scene (ego at the start, route, objects placed: report.ready)
#   ffmpeg x11grab (nice 10, cropped to the 3D panel) starts and report.recording tells the take, which shows its pre-roll and engages
#   (a take that fails before report.ready gives no video) -> ffmpeg stopped with SIGINT (the mp4 is finalised) -> ffprobe check ->
#   rviz2 and Xvfb stopped (pid files) -> files moved (or copied and compared) out of /ttaw_logs/video_work/<id>, which is removed only
#   when every file arrived.
# Every exit path stops what this script started (trap, which ignores further Ctrl-C while it cleans up). If the take left no report.json
#   (killed, crashed), the trap deletes every dummy object (DELETE_ALL: otherwise the take's vehicles keep moving on their last speed),
#   restores the three counts and writes a stub report.json with verdict ERROR. It never stops the container, the owner's RViz,
#   rviz_assist.py or the planner server.
# Exit codes: 0 take PASS and the video verified (report.json: showcase_ok says whether it is a clean showcase), 1 take FAIL (video
#   verified; report.json says why), 2 bad arguments, an invalid scenario, the take's setup failed or an internal error (verdict
#   SETUP_FAILED / ERROR), also a take that ended without a report.json (stub report, verdict ERROR), 3 preflight refused (container not
#   running, scripts not mounted, planner server not healthy, another take running, apt would upgrade or remove installed packages),
#   4 recording failed (tools, Xvfb, rviz2 or ffmpeg did not start, or the mp4 failed the ffprobe check) or a file could not be moved
#   out of the work directory (which is then kept), 130 interrupted (Ctrl-C), 137 the take was killed (SIGKILL; stub report, verdict
#   ERROR). A take that failed before it set the scene records no video and exits with its own code (normally 2, SETUP_FAILED).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
log() { echo "[video] $*" >&2; }
die() { local code=$1; shift; echo "record_rviz_video.sh: $*" >&2; exit "$code"; }

SCEN=showcase_1; TAKE=""; OUT_ROOT="$TTAW_HOME/logs"; FPS=15; SIZE=1920x1080; VIEW=topdown; SPAN=120; ALLOW_HARD=0
TRAFFIC=0; BUSES=0; PEDS=0; KEEP=0; R_CAR=""; R_BUS=""; R_PED=""
NAME=ttaw-aw-viz; SERVER_CHECK=1; WARMUP=8; DRY=0; CAP_OFFSET=""; CROP=auto; READY_WAIT=30
HEALTH_URL="${TTAW_VIDEO_HEALTH_URL:-http://127.0.0.1:20000/health}"
GL_THREADS="${TTAW_VIDEO_GL_THREADS:-4}"; TAKE_MAX="${TTAW_VIDEO_TAKE_MAX:-1800}"
ARGV=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --scenario) SCEN="${2:?}"; shift 2 ;;
    --take) TAKE="${2:?}"; shift 2 ;;
    --out) OUT_ROOT="${2:?}"; shift 2 ;;
    --fps) FPS="${2:?}"; shift 2 ;;
    --size) SIZE="${2:?}"; shift 2 ;;
    --view) VIEW="${2:?}"; shift 2 ;;
    --span) SPAN="${2:?}"; shift 2 ;;
    --keep-traffic) KEEP=1; shift ;;
    --traffic) TRAFFIC="${2:?}"; shift 2 ;;
    --buses) BUSES="${2:?}"; shift 2 ;;
    --pedestrians) PEDS="${2:?}"; shift 2 ;;
    --restore-traffic) R_CAR="${2:?}"; shift 2 ;;
    --restore-buses) R_BUS="${2:?}"; shift 2 ;;
    --restore-pedestrians) R_PED="${2:?}"; shift 2 ;;
    --allow-hard) ALLOW_HARD=1; shift ;;
    --caption-offset) CAP_OFFSET="${2:?}"; shift 2 ;;
    --crop) CROP="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --no-server-check) SERVER_CHECK=0; shift ;;
    --warmup) WARMUP="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die 2 "unknown option: $1" ;;
  esac
done
[[ "$FPS" =~ ^[0-9]+$ ]] && [ "$FPS" -ge 1 ] && [ "$FPS" -le 60 ] || die 2 "--fps must be 1..60"
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || die 2 "--size must be WIDTHxHEIGHT"
W="${BASH_REMATCH[1]}"; H="${BASH_REMATCH[2]}"
[ $((W % 2)) = 0 ] && [ $((H % 2)) = 0 ] && [ "$W" -ge 320 ] && [ "$H" -ge 240 ] || die 2 "--size needs even numbers, at least 320x240"
case "$VIEW" in topdown|follow) ;; *) die 2 "--view must be topdown or follow" ;; esac
[[ "$SPAN" =~ ^[0-9]+([.][0-9]+)?$ ]] || die 2 "--span must be a number of metres"
[[ "$WARMUP" =~ ^[0-9]+$ ]] || die 2 "--warmup must be whole seconds"
[ -z "$TAKE" ] || [[ "$TAKE" =~ ^[0-9]+$ ]] || die 2 "--take must be a number"
for v in "$TRAFFIC" "$BUSES" "$PEDS"; do [[ "$v" =~ ^[0-9]+$ ]] || die 2 "--traffic / --buses / --pedestrians must be numbers"; done
for v in "$R_CAR" "$R_BUS" "$R_PED"; do [ -z "$v" ] || [[ "$v" =~ ^[0-9]+$ ]] || die 2 "--restore-* must be numbers"; done
[[ "$GL_THREADS" =~ ^[0-9]+$ ]] && [[ "$TAKE_MAX" =~ ^[0-9]+$ ]] || die 2 "TTAW_VIDEO_GL_THREADS / TTAW_VIDEO_TAKE_MAX must be numbers"
[[ "$NAME" =~ ^ttaw- ]] || die 2 "container name must start with ttaw-"
[ -z "$CAP_OFFSET" ] || [[ "$CAP_OFFSET" =~ ^-?[0-9.]+\ -?[0-9.]+\ -?[0-9.]+$ ]] || die 2 "--caption-offset must be three numbers \"dx dy dz\""
# the 3D render panel inside the RViz window: the chrome (menu bar + tool bar with the interactive 2D Dummy tools, dock handles, status
# bar) measured on frame40.png of the first real take (1920x1080): left 25, right 25, top 71, bottom 38 px (= video_lib.CHROME). The video
# is that panel, centred and padded back to the --size with the render background colour (no scaling, no distortion).
case "$CROP" in
  none) VF="" ;;
  auto) CL=25; CR=25; CT=71; CB=38 ;;
  *) [[ "$CROP" =~ ^([0-9]+),([0-9]+),([0-9]+),([0-9]+)$ ]] || die 2 "--crop must be auto, none or LEFT,RIGHT,TOP,BOTTOM pixels"
     CL="${BASH_REMATCH[1]}"; CR="${BASH_REMATCH[2]}"; CT="${BASH_REMATCH[3]}"; CB="${BASH_REMATCH[4]}" ;;
esac
if [ "$CROP" != none ]; then
  CW=$(((W - CL - CR) / 2 * 2)); CH=$(((H - CT - CB) / 2 * 2))
  [ "$CW" -ge 160 ] && [ "$CH" -ge 120 ] || die 2 "--crop leaves no picture (${CW}x${CH})"
  VF="crop=$CW:$CH:$CL:$CT,pad=$W:$H:$(((W - CW) / 2)):$(((H - CH) / 2)):color=0x0f1417"
fi

# ---- helpers: everything that touches docker goes through these, so --dry-run prints it instead ----------------------------------------
exec 3>&2                                                               # --dry-run prints on fd 3, which no redirection below touches
q() { printf '%q ' "$@"; }
run() { if [ "$DRY" = 1 ]; then echo "+ $(q "$@")" >&3; return 0; fi; "$@"; }
cx() { run docker exec "$NAME" bash -c "$1"; }                          # command in the container
cxd() { run docker exec -d "$NAME" bash -c "$1"; }                      # detached (it writes its own pid file)
cxo() {                                                                 # output of a container command; dry-run: prints it, returns $2
  if [ "$DRY" = 1 ]; then echo "+ $(q docker exec "$NAME" bash -c "$1")" >&3; printf '%s' "${2-}"; return 0; fi
  docker exec "$NAME" bash -c "$1"
}
hco() {                                                                 # output of a host command; dry-run: prints it, returns $1
  local placeholder=$1; shift
  if [ "$DRY" = 1 ]; then echo "+ $(q "$@")" >&3; printf '%s' "$placeholder"; return 0; fi
  "$@"
}
wait_until() {                                                          # what timeout_s condition (container shell)
  local what=$1 to=$2 cond=$3 i
  for ((i = 0; i < to * 2; i++)); do
    cx "$cond" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  log "timeout ($to s) waiting for $what"
  return 1
}
ROSENV='source /opt/ros/humble/setup.bash; source /opt/autoware/setup.bash 2>/dev/null; source /ws/install/setup.bash 2>/dev/null'

# ---- one take at a time ---------------------------------------------------------------------------------------------------------------
LOCK="${TTAW_VIDEO_LOCK:-$TTAW_HOME/tmp/record_rviz_video.lock}"
if [ "$DRY" = 1 ]; then
  echo "+ flock -n $(q "$LOCK")" >&3
else
  mkdir -p "$(dirname "$LOCK")" && exec 9>"$LOCK" || die 3 "cannot open the lock file $LOCK"
  flock -n 9 || die 3 "another take is running (lock $LOCK)"
fi

# ---- names --------------------------------------------------------------------------------------------------------------------------
UTC="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -f "$SCEN" ]; then SCEN_FILE="$(cd "$(dirname "$SCEN")" && pwd)/$(basename "$SCEN")"; else SCEN_FILE="$SCRIPT_DIR/video_scenarios/${SCEN%.json}.json"; fi
[ -f "$SCEN_FILE" ] || die 2 "no scenario $SCEN (looked for $SCEN_FILE)"
SCEN_NAME="$(basename "$SCEN_FILE" .json | tr -c 'A-Za-z0-9_\n-' '_')"
if [ -z "$TAKE" ]; then
  TAKE=1
  for d in "$OUT_ROOT"/video_*_"${SCEN_NAME}"_take*; do
    [ -d "$d" ] || continue
    n="${d##*_take}"
    [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -ge "$TAKE" ] && TAKE=$((n + 1))
  done
fi
OUT="$OUT_ROOT/video_${UTC}_${SCEN_NAME}_take${TAKE}"
REPO_REAL="$(cd "$TTAW_REPO" && pwd -P)"
OUT_REAL="$(realpath -m "$OUT")"
case "$OUT_REAL/" in "$REPO_REAL/"*) die 2 "--out must not be inside the repo ($REPO_REAL): videos are data" ;; esac
ID="${UTC}_${SCEN_NAME}_take${TAKE}"
W_C="/ttaw_logs/video_work/$ID"                                         # work directory inside the container

# ---- preflight ----------------------------------------------------------------------------------------------------------------------
[ "$DRY" = 1 ] || command -v docker >/dev/null 2>&1 || die 3 "docker not found (scripts/env.sh / env.local.sh)"
running="$(hco true docker inspect -f '{{.State.Running}}' "$NAME")" || running=false
[ "$running" = true ] || die 3 "container $NAME is not running (start the session: scripts/autoware/run_rviz_sim.sh --backend tt)"
mounts="$(hco "/ttaw_logs ${SIM_LOG_ROOT:-$TTAW_HOME/logs/aw_sim}
/ttaw_scripts $SCRIPT_DIR" docker inspect -f '{{range .Mounts}}{{println .Destination .Source}}{{end}}' "$NAME")"
LOGS_HOST="$(awk '$1 == "/ttaw_logs" {print $2}' <<<"$mounts")"
SCRIPTS_HOST="$(awk '$1 == "/ttaw_scripts" {print $2}' <<<"$mounts")"
[ -n "$LOGS_HOST" ] && [ -d "$LOGS_HOST" ] || [ "$DRY" = 1 ] || die 3 "$NAME has no /ttaw_logs mount on this host (not a run_rviz_sim.sh session?)"
[ -n "$SCRIPTS_HOST" ] || die 3 "$NAME has no /ttaw_scripts mount"
cx 'test -f /ttaw_scripts/video_scenario.py && test -f /ttaw_scripts/video_lib.py' \
  || die 3 "/ttaw_scripts in $NAME ($SCRIPTS_HOST) has no video_scenario.py / video_lib.py: start the session from this checkout"
# the take runs the container's copy: warn (do not refuse) when it is not this checkout's
H_HOST="$(cd "$SCRIPT_DIR" && sha256sum video_scenario.py video_lib.py | awk '{print $1}' | tr '\n' ' ')"
H_CONT="$(cxo 'cd /ttaw_scripts && sha256sum video_scenario.py video_lib.py | awk "{print \$1}" | tr "\n" " "' "$H_HOST")"
[ "$H_HOST" = "$H_CONT" ] || log "WARNING: video_scenario.py / video_lib.py in $NAME:/ttaw_scripts ($SCRIPTS_HOST) differ from $SCRIPT_DIR: the take runs the container's copy"
W_H="$LOGS_HOST/video_work/$ID"
HEALTH="not checked (--no-server-check)"
if [ "$SERVER_CHECK" = 1 ]; then
  # no `curl | grep -q`: under pipefail grep -q closing the pipe early makes curl fail and the test wrongly negative
  HEALTH="$(hco '{"status": "ok", "dry_run": true}' curl -fsS -m 3 "$HEALTH_URL" 2>/dev/null || true)"
  grep -q '"status" *: *"ok"' <<<"$HEALTH" \
    || die 3 "the planner server is not healthy ($HEALTH_URL: ${HEALTH:-no answer}); start it (scripts/tt/ttserve.sh) or pass --no-server-check"
fi
# the scenario file inside the container: ours under /ttaw_scripts, any other file is copied into the work directory
case "$SCEN_FILE" in
  "$SCRIPTS_HOST"/*) SC_C="/ttaw_scripts/${SCEN_FILE#"$SCRIPTS_HOST"/}" ;;
  *) SC_C="$W_C/scenario.json" ;;
esac
# the roaming objects: what the take sets, and what is restored afterwards (the last counts rviz_assist.log reports; both node versions)
# (read in both modes: with --keep-traffic the take changes nothing, but the emergency cleanup's DELETE_ALL would, and restores these)
parsed="$(python3 -I -B "$SCRIPT_DIR/video_scenario.py" --traffic-from-log "$LOGS_HOST/rviz_assist.log")" \
  || die 2 "could not read the counts from $LOGS_HOST/rviz_assist.log"
read -r P_CAR P_BUS P_PED P_NODE < <(python3 -I -B -c 'import json, sys; d = json.loads(sys.argv[1]); print(d["car"], d["bus"], d["ped"], d["node"])' "$parsed")
[ -n "$R_CAR" ] || R_CAR="$P_CAR"
[ -n "$R_BUS" ] || R_BUS="$P_BUS"
[ -n "$R_PED" ] || R_PED="$P_PED"
COUNTS_SRC="restore $R_CAR cars / $R_BUS buses / $R_PED pedestrians; rviz_assist.log ($P_NODE node): $parsed; --restore-* on the command line win"
if [ "$KEEP" = 1 ]; then
  COUNT_ARGS=(--traffic keep)
  COUNTS_SRC="not touched (--keep-traffic); for an emergency cleanup: $COUNTS_SRC"
else
  COUNT_ARGS=(--traffic "$TRAFFIC" --buses "$BUSES" --pedestrians "$PEDS" --restore-traffic "$R_CAR" --restore-buses "$R_BUS" --restore-pedestrians "$R_PED")
fi
RESTORE_ARGS=(--restore-traffic "$R_CAR" --restore-buses "$R_BUS" --restore-pedestrians "$R_PED")
HARD_ARGS=(); [ "$ALLOW_HARD" = 1 ] && HARD_ARGS=(--allow-hard)
if [ -z "$CAP_OFFSET" ]; then CAP_OFFSET="0 -22 3"; [ "$VIEW" = follow ] && CAP_OFFSET="0 0 9"; fi

# ---- cleanup on every exit path -------------------------------------------------------------------------------------------------------
STARTED_X=0; STARTED_RVIZ=0; STARTED_FF=0; STARTED_TAKE=0; TAKE_DONE=0; CLEANED=0; DISP=""; take_rc=""; STUB=0; MOVE_FAILED=0
stop_pid() {                                                            # what pidfile signal timeout_s -> 0 stopped, 3 had to SIGKILL
  cx "p=\$(cat $2 2>/dev/null) || exit 0; kill -0 \$p 2>/dev/null || exit 0; kill -$3 \$p; for i in \$(seq $(($4 * 2))); do kill -0 \$p 2>/dev/null || exit 0; sleep 0.5; done; kill -KILL \$p 2>/dev/null; exit 3"
}
move_out() {                                                            # src dst: 0 when dst is the file (moved, or copied and compared)
  [ -f "$1" ] || return 0                                               # not made (e.g. no report.json from the take: the stub in $OUT stays)
  mv -f "$1" "$2" 2>/dev/null && return 0
  cp --preserve=timestamps "$1" "$2" 2>/dev/null && cmp -s "$1" "$2"
}
cleanup() {
  trap '' INT TERM                                                      # a second Ctrl-C must not stop the cleanup half way
  [ "$CLEANED" = 1 ] && return
  CLEANED=1
  if [ "$STARTED_TAKE" = 1 ] && [ "$TAKE_DONE" = 0 ]; then
    log "stopping the take (SIGTERM: it deletes its objects, restores the counts and writes its report; up to 40 s)"
    stop_pid take "$W_C/take.pid" TERM 40 >/dev/null 2>&1
  fi
  [ "$STARTED_FF" = 1 ] && { stop_pid ffmpeg "$W_C/ffmpeg.pid" INT 20 >/dev/null 2>&1 || log "ffmpeg had to be killed: the mp4 may be unusable"; STARTED_FF=0; }
  [ "$STARTED_RVIZ" = 1 ] && stop_pid rviz2 "$W_C/rviz.pid" TERM 10 >/dev/null 2>&1
  if [ "$STARTED_X" = 1 ]; then
    stop_pid Xvfb "$W_C/xvfb.pid" TERM 5 >/dev/null 2>&1
    # the socket directory is the host's /tmp/.X11-unix (bind mount): remove our socket only when our Xvfb is gone
    cx "p=\$(cat $W_C/xvfb.pid 2>/dev/null); if [ -n \"\$p\" ] && ! kill -0 \$p 2>/dev/null; then rm -f /tmp/.X11-unix/X$DISP /tmp/.X$DISP-lock; fi" >/dev/null 2>&1
  fi
  need_emergency=0                                                      # dry-run: shown when the take was interrupted
  if [ "$STARTED_TAKE" = 1 ]; then
    if [ "$DRY" = 1 ]; then [ "$TAKE_DONE" = 0 ] && need_emergency=1; else [ -f "$W_H/report.json" ] || need_emergency=1; fi
  fi
  if [ "$need_emergency" = 1 ]; then
    # no report: the take was killed or crashed early; its vehicles would keep moving on their last speed in the owner's RViz
    [ "$DRY" = 1 ] || log "the take wrote no report.json: DELETE_ALL, counts restored, stub report with verdict ERROR"
    em_ok=1
    cx "$ROSENV; timeout 60 python3 -B /ttaw_scripts/video_scenario.py --emergency-cleanup $(q "${RESTORE_ARGS[@]}")>>$W_C/emergency.log 2>&1" >/dev/null 2>&1 \
      || { em_ok=0; log "WARNING: the emergency cleanup failed (emergency.log): delete the objects (RViz 'Delete All Objects') and publish the counts by hand"; }
    if [ "$DRY" = 0 ] && [ -d "$OUT" ]; then
      rc_s="${take_rc:-137}"
      python3 -I -B -c 'import json, sys; sys.path.insert(0, sys.argv[1]); import video_lib as vl
json.dump(vl.stub_report(int(sys.argv[2]), sys.argv[3], sys.argv[4], cleanup_ok=sys.argv[6] == "1"), open(sys.argv[5], "w"), indent=1)' \
        "$SCRIPT_DIR" "$rc_s" "video_scenario.py ended without a report (exit $rc_s); see take_console.log" "$SCEN_NAME" "$OUT/report.json" "$em_ok" \
        && STUB=1 || log "WARNING: could not write the stub report"
      take_rc="$rc_s"
    fi
  fi
  if [ "$DRY" = 0 ] && [ -d "$OUT" ] && [ -d "$W_H" ]; then
    failed=""
    for f in video.mp4 report.json rviz_offscreen.log ffmpeg.log xvfb.log video.rviz apt.log emergency.log take.log; do
      move_out "$W_H/$f" "$OUT/$f" || failed="$failed $f"
    done
    move_out "$W_H/report.events.jsonl" "$OUT/events.jsonl" || failed="$failed events.jsonl"
    if [ -n "$failed" ]; then
      MOVE_FAILED=1
      log "WARNING: could not move or verify:$failed: the work directory $W_H is KEPT (nothing deleted)"
    else
      cx "rm -rf $W_C" >/dev/null 2>&1
    fi
  else
    [ "$DRY" = 1 ] && cx "rm -rf $W_C"
  fi
}
trap cleanup EXIT
trap 'log "interrupted"; exit 130' INT TERM

log "take $ID: scenario $SCEN_FILE -> $OUT"
run mkdir -p "$OUT"
cx "mkdir -p $W_C" || die 4 "cannot create $W_C in $NAME"
[ "$SC_C" = "$W_C/scenario.json" ] && { run cp "$SCEN_FILE" "$W_H/scenario.json" || die 4 "cannot copy the scenario to $W_H"; }
run cp "$SCEN_FILE" "$OUT/scenario.json"
if [ "$DRY" = 0 ]; then
  {
    echo "date_utc: $UTC"
    echo "command: $(q "$0" "${ARGV[@]}")"
    echo "repo: $REPO_REAL $(git -C "$REPO_REAL" rev-parse --short HEAD 2>/dev/null || echo '(no git)')"
    echo "container: $NAME image $(docker inspect -f '{{.Image}}' "$NAME" 2>/dev/null)"
    echo "mounts: /ttaw_scripts=$SCRIPTS_HOST /ttaw_logs=$LOGS_HOST; script hashes host=[$H_HOST] container=[$H_CONT]"
    echo "planner server: $HEALTH_URL -> $HEALTH"
    echo "scenario: $SCEN_FILE (in the container: $SC_C) sha256 $(sha256sum "$SCEN_FILE" | cut -d' ' -f1)"
    echo "video: ${W}x${H} @ $FPS fps, view $VIEW, span $SPAN m, warmup $WARMUP s, llvmpipe threads $GL_THREADS, rviz2 and ffmpeg at nice 10"
    echo "roaming objects: $(q "${COUNT_ARGS[@]}"); $COUNTS_SRC"
    echo "host load at start: $(cat /proc/loadavg)"
  } >"$OUT/command.txt"
fi

# ---- scenario check (no ROS) --------------------------------------------------------------------------------------------------------
check_out="$(cxo "python3 -B /ttaw_scripts/video_scenario.py --scenario $SC_C --check ${HARD_ARGS[*]} 2>&1" '{"dry_run": true}')"
rc=$?
[ "$DRY" = 0 ] && printf '%s\n' "$check_out" >"$OUT/scenario_check.txt"
[ "$rc" = 0 ] || die 2 "the scenario does not pass video_scenario.py --check (exit $rc):
$check_out"

# ---- tools ------------------------------------------------------------------------------------------------------------------------
missing="$(cxo 'm=""; for c in Xvfb ffmpeg ffprobe xwininfo xdpyinfo; do command -v $c >/dev/null 2>&1 || m="$m $c"; done; ls /usr/lib/x86_64-linux-gnu/dri/swrast_dri.so >/dev/null 2>&1 || m="$m swrast_dri"; echo $m' '')"
if [ -n "$missing" ]; then
  [ "${TTAW_VIDEO_APT:-1}" = 1 ] || die 4 "missing in $NAME:$missing (and TTAW_VIDEO_APT=0 forbids apt)"
  pkgs="ffmpeg xvfb x11-utils"
  case " $missing " in *" swrast_dri "*) pkgs="$pkgs libgl1-mesa-dri" ;; esac
  log "missing in $NAME:$missing -> apt (as root in the container, no sudo; lost with the container): $pkgs"
  cx "timeout 300 apt-get update -qq >$W_C/apt.log 2>&1" || die 4 "apt-get update failed or timed out, see $W_H/apt.log"
  # a dry run first: the running stack and the owner's RViz have libraries such as libavcodec and mesa loaded; an upgrade of an
  # installed package under them is refused
  sim="$(cxo "apt-get install -s --no-install-recommends $pkgs 2>&1" '')"
  # apt -s: a new install is "Inst PKG (NEWVER SUITE [arch])", an upgrade "Inst PKG [OLDVER] (NEWVER SUITE [arch])": the bracket right
  # after the package name is the installed version (the [arch] bracket at the end is in both)
  # (a "Remv PKG [VER]" line: apt would REMOVE an installed package to install these: refused too)
  upgrades="$(printf '%s\n' "$sim" | awk '/^Inst [^ ]+ \[/ || /^Remv / {print $2}' | tr '\n' ' ')"
  if [ -n "$upgrades" ]; then
    die 3 "installing $pkgs would UPGRADE or REMOVE packages that are installed and in use: $upgrades- refused (the running stack and the owner's RViz load them).
  Better: add '$pkgs' to the apt-get install line of scripts/autoware/Dockerfile.derived, rebuild with scripts/autoware/build_derived_image.sh, start
  the session with TTAW_AW_IMAGE=ttaw-autoware:humble-2.0.0-dp. Or, when nothing else runs in $NAME: docker exec $NAME apt-get install -y --no-install-recommends $pkgs"
  fi
  cx "timeout 600 bash -c 'DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends $pkgs' >>$W_C/apt.log 2>&1" \
    || die 4 "apt install failed or timed out (600 s), see $W_H/apt.log"
fi

# ---- Xvfb, offscreen RViz, ffmpeg -----------------------------------------------------------------------------------------------------
# a display number nobody uses: /tmp/.X11-unix is the host's directory (bind mount), so host displays are seen too
DISP="$(cxo 'for n in $(seq 99 140); do [ -e /tmp/.X11-unix/X$n ] || [ -e /tmp/.X$n-lock ] || { echo $n; exit 0; }; done; exit 1' 99)" \
  || die 4 "no free X display number in 99..140"
[[ "$DISP" =~ ^[0-9]+$ ]] && [ "$DISP" -ge 99 ] || die 4 "bad display number '$DISP'"
cx "python3 -B /ttaw_scripts/video_scenario.py --make-rviz-config /ws/install/autoware_launch/share/autoware_launch/rviz/autoware.rviz $W_C/video.rviz --size $SIZE --fps $FPS --view $VIEW --span $SPAN" \
  || die 4 "could not make the offscreen RViz config"
log "Xvfb :$DISP (${W}x${H}x24) in $NAME"
STARTED_X=1
cxd "echo \$\$ >$W_C/xvfb.pid; exec Xvfb :$DISP -screen 0 ${W}x${H}x24 -nolisten tcp -noreset +extension GLX >$W_C/xvfb.log 2>&1" || die 4 "docker exec Xvfb failed"
wait_until "Xvfb :$DISP" 20 "kill -0 \$(cat $W_C/xvfb.pid) && DISPLAY=:$DISP xdpyinfo >/dev/null 2>&1" || die 4 "our Xvfb :$DISP did not come up (xvfb.log)"
log "rviz2 on :$DISP (software GL, $GL_THREADS threads, nice 10)"
STARTED_RVIZ=1
cxd "echo \$\$ >$W_C/rviz.pid; $ROSENV; export DISPLAY=:$DISP LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=$GL_THREADS __GLX_VENDOR_LIBRARY_NAME=mesa QT_X11_NO_MITSHM=1; exec nice -n 10 rviz2 -d $W_C/video.rviz --ros-args -r __node:=ttaw_video_rviz >$W_C/rviz_offscreen.log 2>&1" \
  || die 4 "docker exec rviz2 failed"
wait_until "the offscreen RViz window" 120 "kill -0 \$(cat $W_C/rviz.pid) && o=\$(xwininfo -display :$DISP -root -tree 2>/dev/null) && case \"\$o\" in *[Rr][Vv][Ii][Zz]*) exit 0 ;; esac; exit 1" \
  || die 4 "no RViz window on :$DISP (rviz_offscreen.log)"
log "warming up ${WARMUP} s"
for ((i = 0; i < WARMUP; i++)); do [ "$DRY" = 1 ] || sleep 1; done
cx "kill -0 \$(cat $W_C/rviz.pid)" || die 4 "rviz2 died while warming up (rviz_offscreen.log)"

# ---- the take: detached in the container (pid, log, exit-code files), polled from here ---------------------------------------------
# ffmpeg starts only when the take has set the scene (ego at the start, route, objects placed before AUTO: it writes report.ready) and
# answers with report.recording; the take then shows its pre-roll and engages. So the video starts at the start pose, not with an empty map.
log "take: video_scenario.py (console: $OUT/take_console.log)"
STARTED_TAKE=1
TAKE_CMD="$ROSENV; python3 -B /ttaw_scripts/video_scenario.py --scenario $SC_C --out $W_C/report $(q "${COUNT_ARGS[@]}")${HARD_ARGS[*]:+${HARD_ARGS[*]} }--caption-offset='$CAP_OFFSET' --wait-recording $READY_WAIT >$W_C/take.log 2>&1 & echo \$! >$W_C/take.pid; wait \$!; echo \$? >$W_C/take.exit"
cxd "$TAKE_CMD" || die 4 "docker exec of the take failed"
[ "${TTAW_VIDEO_TEST_INTERRUPT:-}" = take ] && kill -INT $$
start_ffmpeg() {
  log "ffmpeg x11grab :$DISP -> video.mp4 (${VF:-the whole window})"
  STARTED_FF=1
  cxd "echo \$\$ >$W_C/ffmpeg.pid; exec nice -n 10 ffmpeg -nostdin -hide_banner -f x11grab -draw_mouse 0 -framerate $FPS -video_size ${W}x${H} -i :$DISP.0 ${VF:+-vf $VF }-c:v libx264 -preset veryfast -crf 23 -threads 2 -pix_fmt yuv420p -r $FPS -vsync cfr -movflags +faststart -y $W_C/video.mp4 >$W_C/ffmpeg.log 2>&1" \
    || die 4 "docker exec ffmpeg failed"
  [ "$DRY" = 1 ] || sleep 2
  cx "kill -0 \$(cat $W_C/ffmpeg.pid)" || die 4 "ffmpeg is not running (ffmpeg.log)"
  cx "touch $W_C/report.recording" || log "WARNING: could not touch report.recording: the take waits $READY_WAIT s, then goes on"
}
if [ "$DRY" = 1 ]; then
  echo "+ (wait until $W_C/report.ready exists: the take has set the scene)" >&3
  start_ffmpeg
  take_rc=0
else
  off=0; t_start=$(date +%s); t_check=$t_start
  stream() {                                                            # the take's console, from where we stopped last time
    [ -f "$W_H/take.log" ] || return 0
    local chunk
    chunk="$(LC_ALL=C tail -c +$((off + 1)) "$W_H/take.log"; echo x)"; chunk="${chunk%x}"
    [ -n "$chunk" ] || return 0
    printf '%s' "$chunk" | tee -a "$OUT/take_console.log" >&2
    off=$((off + $(printf '%s' "$chunk" | LC_ALL=C wc -c)))
  }
  while :; do
    stream
    [ "$STARTED_FF" = 0 ] && [ -f "$W_H/report.ready" ] && start_ffmpeg
    if [ -f "$W_H/take.exit" ]; then take_rc="$(cat "$W_H/take.exit")"; stream; break; fi
    now=$(date +%s)
    if [ $((now - t_check)) -ge 10 ] && [ -f "$W_H/take.pid" ]; then     # the wrapper writes the exit file; a dead take without one: killed
      t_check=$now
      if ! cx "kill -0 \$(cat $W_C/take.pid)" >/dev/null 2>&1; then
        sleep 2; [ -f "$W_H/take.exit" ] && continue
        log "the take is gone without an exit code"; take_rc=137; break
      fi
    fi
    if [ $((now - t_start)) -ge "$TAKE_MAX" ]; then
      log "the take ran longer than $TAKE_MAX s: SIGTERM"; stop_pid take "$W_C/take.pid" TERM 40 >/dev/null 2>&1
      sleep 1; take_rc="$(cat "$W_H/take.exit" 2>/dev/null || echo 137)"; break
    fi
    if [ "$STARTED_FF" = 0 ]; then sleep 0.5; else sleep 1; fi
  done
  [[ "$take_rc" =~ ^[0-9]+$ ]] || take_rc=137
fi
TAKE_DONE=1
log "take finished, exit $take_rc"

# ---- stop the recording, check the mp4 ---------------------------------------------------------------------------------------------
VIDEO_OK=0; NO_VIDEO=0; ff_rc=""
if [ "$STARTED_FF" = 0 ]; then
  NO_VIDEO=1
  log "no video: the take ended before it had set the scene (report.ready never appeared); see take_console.log"
else
  stop_pid ffmpeg "$W_C/ffmpeg.pid" INT 20; ff_rc=$?
  STARTED_FF=0
  probe="$(cxo "ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=codec_name,width,height,pix_fmt,nb_read_frames,r_frame_rate:format=duration,size -of json $W_C/video.mp4" '{}')"
  if [ "$DRY" = 1 ]; then
    VIDEO_OK=1
  else
    printf '%s\n' "$probe" >"$OUT/ffprobe.json"
    verdict_v="$(python3 -I -B - "$OUT/ffprobe.json" "$FPS" "$W" "$H" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
fps, w, h = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
st = (p.get("streams") or [{}])[0]
dur = float(p.get("format", {}).get("duration", 0) or 0)
size = int(p.get("format", {}).get("size", 0) or 0)
n = int(st.get("nb_read_frames", 0) or 0)
bad = []
if st.get("codec_name") != "h264": bad.append(f"codec {st.get('codec_name')}")
if st.get("pix_fmt") != "yuv420p": bad.append(f"pix_fmt {st.get('pix_fmt')}")
if (st.get("width"), st.get("height")) != (w, h): bad.append(f"size {st.get('width')}x{st.get('height')}")
if dur < 3.0: bad.append(f"duration {dur:.1f} s")
if n < 0.8 * fps * dur: bad.append(f"{n} frames for {dur:.1f} s at {fps:g} fps")
if size < 50000: bad.append(f"{size} bytes")
print(("OK" if not bad else "BAD " + "; ".join(bad)) + f" | {dur:.1f} s, {n} frames, {size / 1e6:.1f} MB")
EOF
)"
    log "video check: $verdict_v"
    case "$verdict_v" in OK*) VIDEO_OK=1 ;; esac
    [ "$ff_rc" = 0 ] || log "ffmpeg did not stop on SIGINT (killed): see ffmpeg.log"
  fi
fi

cleanup
[ "$STUB" = 1 ] && [ "$take_rc" != 137 ] && take_rc=2                   # no report from the take: verdict ERROR (exit 2), or killed (137)
if [ "$DRY" = 0 ]; then
  echo "result: take exit $take_rc; video ${verdict_v:-not recorded}; ffmpeg stop rc ${ff_rc:-none}; host load at the end: $(cat /proc/loadavg)" >>"$OUT/command.txt" 2>/dev/null
  [ -f "$OUT/report.json" ] && python3 -I -B -c 'import json, sys; r = json.load(open(sys.argv[1]))
print("[video] verdict", r.get("verdict_text", r.get("verdict")), "| showcase_ok", r.get("showcase_ok"), "|",
      "; ".join((r.get("verdict_reasons") or []) + (r.get("verdict_notes") or [])) or "arrived, no overlap")' "$OUT/report.json" >&2
fi
log "files: $OUT"
[ "$MOVE_FAILED" = 0 ] || { log "NOT all there: what could not be moved is in $W_H"; exit 4; }
[ "$NO_VIDEO" = 1 ] || [ "$VIDEO_OK" = 1 ] || exit 4
exit "$take_rc"
