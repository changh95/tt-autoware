#!/usr/bin/env bash
# phase2_matrix.sh - orchestrator of the Phase 2 chip window: closed-loop matrix (TensorRT vs TT), dummy scenes, report.
#
# WHAT IT RUNS (one simulator stack at a time, always a fresh container, names ttaw-p2-*):
#   closed   for route short, medium, long and repeat r (short x3, medium x2, long x1 per backend) the two backends interleaved, TensorRT first:
#              run_planning_sim.sh --planner diffusion_planner --backend tensorrt --route R --label p2_tensorrt_R_rN         (GPU, workspace aw_ws)
#              run_planning_sim.sh --planner diffusion_planner --backend tt --no-gpu --ws $TTAW_HOME/aw_ws_tt --route R --label p2_tt_R_rN
#            = 12 runs, about 2 to 3 minutes each. The TT server must already run (scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw).
#   scenes   for every scene (none peds cars mixed blocked ped_block lead_slow traffic) and both backends: run_obstacle_scenes.sh, a fresh headless
#            stack per scene, obstacle_scenario.py inside it. The scene "traffic" runs rviz_assist.py (10 cars, fixed seed) next to the drive.
#   report   phase2_report.py SESSION_DIR  ->  report.md and report.json (closed-loop table, TT vs TensorRT trajectory similarity with the
#            run-to-run noise floor, planning cycle vs the 10 Hz criterion, TT health, scenes, GPU-hidden evidence).
#   preflight  checks only (never skipped; closed and scenes run it first unless --no-preflight): no other ttaw-aw-* container (the owner's
#            ttaw-aw-viz must be stopped), no leftover container of this session, the TT server healthy (scripts/tt/ttserve.sh status and /health),
#            the GPU free of compute processes (tensorrt stages), host load average below --load-limit (printed; refused above unless
#            --force / --ignore-load, optionally waiting --load-wait s for it to drop), free disk space, workspaces present.
#
# FROZEN COPY  The first thing it does is to copy scripts/ to $TTAW_HOME/tmp/frozen_p2_<session>/scripts and to re-run ITSELF from that copy; every
#   tool of the session (run_planning_sim.sh, drive_planning_sim.py, obstacle_scenario.py, rviz_assist.py, run_obstacle_scenes.sh, the report) is the
#   frozen one, so editing the repo while a long run is going cannot change it (bash reads scripts lazily, and /ttaw_scripts is a bind mount).
#   A resumed session reuses its frozen copy (--refreeze takes a new one, the old one is renamed).
#
# SESSION  $TTAW_HOME/logs/phase2/<session>/ :  manifest.json (every run: stage, backend, route/scene, repeat, label, run directory, start/end time,
#   exit code, status ok|bad_result|infra_failed|interrupted, attempt, reason, server log line counts), preflight.json/.txt, commands.txt (the
#   command lines), loadavg.txt (epoch and the 1/5/15 min load every 5 s), orchestrator.log, console/ (the console of every run), runs/ (the run
#   directories of run_planning_sim.sh), scenes/<backend>/ (reports and stack run directories of run_obstacle_scenes.sh), report.md, report.json.
#
# RESUMABLE  A run whose result exists (status ok, or bad_result = it drove and did not arrive; both are results) is skipped when the stage is run
#   again with --resume --session NAME, unless --force. A run that failed for infrastructure reasons (the stack did not start, a setup step failed,
#   a timeout: no drive.json with driving data) is retried ONCE automatically and again by the next invocation; a bad RESULT (not ARRIVED, an overlap,
#   a stop) is recorded and never retried. Two runs in a row that fail for infrastructure reasons stop the stage (--max-infra-failures) so a dead
#   server does not eat the chip window.
#
# USAGE  scripts/autoware/phase2_matrix.sh [options] STAGE...        STAGE: preflight closed scenes report all (= all four, in this order)
#   --session NAME         default p2_<UTC>; with --resume: continue that session
#   --resume               the session directory exists already (without it an existing directory is refused)
#   --force                run completed items again AND accept a host load above the limit      --ignore-load  only the second
#   --refreeze             take a new frozen copy of scripts/
#   --dry-run              print the plan and the command lines, start nothing, write nothing
#   --no-preflight         do not run the preflight before closed / scenes (not recommended)
#   --backends "tensorrt tt"       --routes "short medium long"       --repeats short=3,medium=2,long=1
#   --scenes "none peds cars mixed blocked ped_block lead_slow traffic"      (scene runs use the same --backends)
#   --drive-timeout S (240)   --wait S (150)   run_planning_sim.sh limits;  --run-timeout S (900) hard limit of one run;  --settle S (5) pause between runs
#   --scene-timeout S (120)  --scene-stuck S (15)  --seed N (20261121)  --traffic N (10)  --traffic-wait S (60)   scene parameters;  --scene-run-timeout S (900)
#   --load-limit L (3.0)   --load-wait S (0)   --min-disk-gb G (5)
#   --infra-retries N (1)  --max-infra-failures N (2)
#   --tt-url URL           server URL as seen from the container (default: run_planning_sim.sh's, http://tt-model-diffusion-planner-p150-default:20000)
#   --tt-container NAME    the server container whose `docker logs` line counts are taken around every tt run (default tt-model-diffusion-planner-p150-default)
#   --tt-health-url URL    host-side health URL (default http://127.0.0.1:20000/health)
#   --ws-tt DIR            tt workspace (default $TTAW_HOME/aw_ws_tt; the TensorRT runs use the default workspace aw_ws)
#   --name-prefix P        container name prefix (default ttaw-p2): <P>-sim (closed loops), <P>-scene (scenes), <P>-fake
#   --fake-server          REHEARSAL: start the fake TT server of overlay/src/autoware_tt_client/test as container <P>-fake and use it as the server
#                          (chip-free and GPU-free; the preflight skips ttserve.sh and the GPU checks). With --backends tt only.
#   --allow-other-stacks   TTAW_SIM_ALLOW_OTHER_STACKS=1: start next to the owner's idle ttaw-aw-viz (a recorded deviation, plumbing tests only)
#
# EXAMPLES (the chip window)
#   scripts/autoware/phase2_matrix.sh --session p2_w2 preflight
#   scripts/autoware/phase2_matrix.sh --session p2_w2 all
#   scripts/autoware/phase2_matrix.sh --session p2_w2 --resume closed       (continue: runs that have a result are skipped)
# EXIT  0 every planned item has a result; 1 usage; 2 some item without a result (infrastructure); 4 a gate refused (load, GPU, server, other stack);
#   5 preflight failed; 6 stage stopped after repeated infrastructure failures; 130/143 interrupted (containers of this session are removed).
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SELF/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "phase2_matrix.sh: $*" >&2; exit 1; }

STAGES=""; SESSION=""; RESUME=0; FORCE=0; IGNORE_LOAD=0; REFREEZE=0; DRYRUN=0; NO_PREFLIGHT=0
BACKENDS="tensorrt tt"; ROUTES="short medium long"; REPEATS="short=3,medium=2,long=1"
SCENES="none peds cars mixed blocked ped_block lead_slow traffic"
DRIVE_TIMEOUT=240; WAIT=150; RUN_TIMEOUT=900; SETTLE=5; SCENE_TIMEOUT=120; SCENE_STUCK=15; SEED=20261121; NTRAFFIC=10; TRAFFIC_WAIT=60; SCENE_RUN_TIMEOUT=900
LOAD_LIMIT=3.0; LOAD_WAIT=0; MIN_DISK_GB=5; INFRA_RETRIES=1; MAX_INFRA_FAIL=2
TT_URL=""; TT_CONTAINER=tt-model-diffusion-planner-p150-default; TT_HEALTH_URL=http://127.0.0.1:20000/health; WS_TT=""
PFX=ttaw-p2; FAKE=0; ALLOW_OTHER=0
ORIG_ARGS=("$@"); SESSION_GIVEN=0
while [ $# -gt 0 ]; do
  case "$1" in
    preflight|closed|scenes|report|all) STAGES="$STAGES $1"; shift ;;
    --session) SESSION="${2:?}"; SESSION_GIVEN=1; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --force) FORCE=1; shift ;;
    --ignore-load) IGNORE_LOAD=1; shift ;;
    --refreeze) REFREEZE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --no-preflight) NO_PREFLIGHT=1; shift ;;
    --backends) BACKENDS="${2:?}"; shift 2 ;;
    --routes) ROUTES="${2:?}"; shift 2 ;;
    --repeats) REPEATS="${2:?}"; shift 2 ;;
    --scenes) SCENES="${2:?}"; shift 2 ;;
    --drive-timeout) DRIVE_TIMEOUT="${2:?}"; shift 2 ;;
    --wait) WAIT="${2:?}"; shift 2 ;;
    --run-timeout) RUN_TIMEOUT="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --scene-timeout) SCENE_TIMEOUT="${2:?}"; shift 2 ;;
    --scene-stuck) SCENE_STUCK="${2:?}"; shift 2 ;;
    --scene-run-timeout) SCENE_RUN_TIMEOUT="${2:?}"; shift 2 ;;
    --seed) SEED="${2:?}"; shift 2 ;;
    --traffic) NTRAFFIC="${2:?}"; shift 2 ;;
    --traffic-wait) TRAFFIC_WAIT="${2:?}"; shift 2 ;;
    --load-limit) LOAD_LIMIT="${2:?}"; shift 2 ;;
    --load-wait) LOAD_WAIT="${2:?}"; shift 2 ;;
    --min-disk-gb) MIN_DISK_GB="${2:?}"; shift 2 ;;
    --infra-retries) INFRA_RETRIES="${2:?}"; shift 2 ;;
    --max-infra-failures) MAX_INFRA_FAIL="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --tt-container) TT_CONTAINER="${2:?}"; shift 2 ;;
    --tt-health-url) TT_HEALTH_URL="${2:?}"; shift 2 ;;
    --ws-tt) WS_TT="${2:?}"; shift 2 ;;
    --name-prefix) PFX="${2:?}"; shift 2 ;;
    --fake-server) FAKE=1; shift ;;
    --allow-other-stacks) ALLOW_OTHER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option or stage '$1'" ;;
  esac
done
[ -n "$STAGES" ] || { usage >&2; die "name at least one stage: preflight closed scenes report all"; }
case " $STAGES " in *" all "*) STAGES="preflight closed scenes report" ;; esac
ORDERED=""; for s in preflight closed scenes report; do case " $STAGES " in *" $s "*) ORDERED="$ORDERED $s" ;; esac; done
STAGES="${ORDERED# }"
for b in $BACKENDS; do case "$b" in tensorrt|tt) ;; *) die "--backends: '$b' is not tensorrt or tt" ;; esac; done
for r in $ROUTES; do case "$r" in short|medium|long) ;; *) die "--routes: '$r' is not short, medium or long" ;; esac; done
for s in $SCENES; do case "$s" in none|peds|cars|mixed|blocked|ped_block|lead_slow|traffic) ;; *) die "--scenes: unknown scene '$s'" ;; esac; done
declare -A REP
IFS=',' read -ra _kv <<<"$REPEATS"
for kv in "${_kv[@]}"; do
  [[ "$kv" =~ ^(short|medium|long)=[0-9]+$ ]] || die "--repeats: '$kv' is not route=N"
  REP[${kv%%=*}]=${kv#*=}
done
[[ "$PFX" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--name-prefix must match ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*\$"
[[ "$PFX" =~ ^ttaw-aw ]] && die "--name-prefix ttaw-aw* is reserved for the simulators of the owner / run_planning_sim.sh defaults"
[ "$FAKE" = 0 ] || [ "$BACKENDS" = tt ] || die "--fake-server is for --backends tt only (no TensorRT, no GPU)"
SIMNAME="$PFX-sim"; SCENENAME="$PFX-scene"; FAKENAME="$PFX-fake"
[ -n "$WS_TT" ] || WS_TT="$TTAW_HOME/aw_ws_tt"
if [ "$FAKE" = 1 ]; then [ -n "$TT_URL" ] || TT_URL="http://$FAKENAME:20000"; TT_CONTAINER="$FAKENAME"; fi    # --tt-url may still point somewhere else (failure rehearsals)
HAS_RUNS=0; case " $STAGES " in *" closed "*|*" scenes "*|*" preflight "*) HAS_RUNS=1 ;; esac
case " $BACKENDS " in *" tt "*) PLAN_TT=1 ;; *) PLAN_TT=0 ;; esac
case " $BACKENDS " in *" tensorrt "*) PLAN_TRT=1 ;; *) PLAN_TRT=0 ;; esac
[ -n "$SESSION" ] || { [ "$RESUME" = 0 ] || die "--resume needs --session NAME"; SESSION="p2_$(date -u +%Y%m%dT%H%M%SZ)"; }
[[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--session must be a plain name"
SDIR="$TTAW_HOME/logs/phase2/$SESSION"
FROZEN="$TTAW_HOME/tmp/frozen_p2_$SESSION"

# ---- the plan (used by --dry-run and by the stages)
plan_closed() { local route r b n; for route in $ROUTES; do n="${REP[$route]:-1}"; for r in $(seq 1 "$n"); do for b in $BACKENDS; do echo "$b $route $r"; done; done; done; }
plan_scenes() { local s b; for s in $SCENES; do for b in $BACKENDS; do echo "$b $s"; done; done; }
SD="$SELF"
build_closed_cmd() {   # backend route rep  -> CMD (array)
  local b="$1" route="$2" rep="$3"
  CMD=("$SD/run_planning_sim.sh" --planner diffusion_planner --backend "$b" --route "$route" --label "p2_${b}_${route}_r${rep}" --name "$SIMNAME"
       --drive-timeout "$DRIVE_TIMEOUT" --wait "$WAIT")
  if [ "$b" = tt ]; then CMD+=(--no-gpu --ws "$WS_TT"); [ -z "$TT_URL" ] || CMD+=(--tt-url "$TT_URL"); fi
}
build_scene_cmd() {    # backend scene -> CMD
  local b="$1" s="$2"
  CMD=("$SD/run_obstacle_scenes.sh" --backend "$b" --scenes "$s" --out-dir "$SDIR/scenes/$b" --name "$SCENENAME" --label-prefix p2 --timeout "$SCENE_TIMEOUT"
       --stuck "$SCENE_STUCK" --wait "$WAIT" --seed "$SEED" --traffic "$NTRAFFIC" --traffic-wait "$TRAFFIC_WAIT")
  if [ "$b" = tt ]; then CMD+=(--ws "$WS_TT" --server-container "$TT_CONTAINER"); [ -z "$TT_URL" ] || CMD+=(--tt-url "$TT_URL"); fi
  [ "$ALLOW_OTHER" = 0 ] || CMD+=(--allow-other-stacks)
  [ "$FORCE" = 0 ] || CMD+=(--force)
}

if [ "$DRYRUN" = 1 ]; then
  echo "session $SESSION  ->  $SDIR   (frozen copy of scripts/: $FROZEN)"
  echo "stages: $STAGES; backends: $BACKENDS; routes: $ROUTES; repeats: $REPEATS; scenes: $SCENES"
  case " $STAGES " in *" closed "*)
    echo "== closed-loop runs, in this order (SIM_LOG_ROOT=$SDIR/runs):"
    while read -r b route rep; do build_closed_cmd "$b" "$route" "$rep"; printf '  closed:%s:%s:r%s  %s\n' "$b" "$route" "$rep" "${CMD[*]}"; done < <(plan_closed) ;;
  esac
  case " $STAGES " in *" scenes "*)
    echo "== scene runs, in this order:"
    while read -r b s; do build_scene_cmd "$b" "$s"; printf '  scenes:%s:%s  %s\n' "$b" "$s" "${CMD[*]}"; done < <(plan_scenes) ;;
  esac
  case " $STAGES " in *" report "*) echo "== report: python3 $SD/phase2_report.py $SDIR" ;; esac
  exit 0
fi

# ---- freeze scripts/ and run from the copy
REPO="${P2_SRC_REPO:-$(cd "$SELF/../.." && pwd)}"
if [ "${P2_FROZEN_RUN:-0}" != 1 ] && [ "$HAS_RUNS" = 1 ]; then
  if [ -d "$SDIR" ] && [ "$RESUME" = 0 ]; then die "session directory $SDIR exists; use --resume (or another --session)"; fi
  if [ "$RESUME" = 1 ] && [ ! -d "$SDIR" ]; then die "--resume: $SDIR does not exist"; fi
  if [ -d "$FROZEN" ] && [ "$REFREEZE" = 1 ]; then mv "$FROZEN" "$FROZEN.old.$(date +%s)" || die "cannot move the old frozen copy"; fi
  if [ ! -d "$FROZEN/scripts" ]; then
    mkdir -p "$FROZEN/scripts" || die "cannot create $FROZEN"
    tar -C "$REPO/scripts" --exclude=__pycache__ -cf - . | tar -C "$FROZEN/scripts" -xf - || die "freezing scripts/ failed"
    { echo "frozen_utc: $(date -u +%FT%TZ)"; echo "source: $REPO/scripts"; echo "git_head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
      echo "git_status_porcelain:"; git -C "$REPO" status --porcelain 2>/dev/null | sed 's/^/  /'; } >"$FROZEN/FROZEN_FROM.txt"
    (cd "$FROZEN/scripts" && find . -type f | sort | xargs sha256sum) >"$FROZEN/SHA256SUMS"
    echo "[p2] froze $REPO/scripts -> $FROZEN/scripts ($(wc -l <"$FROZEN/SHA256SUMS") files)" >&2
  else
    echo "[p2] reusing the frozen copy $FROZEN/scripts" >&2
    if ! diff -rq --exclude=__pycache__ "$REPO/scripts" "$FROZEN/scripts" >/dev/null 2>&1; then
      echo "[p2] NOTE: the frozen copy differs from the repo scripts/ (kept on purpose; --refreeze takes a new one)" >&2
    fi
  fi
  exec env P2_FROZEN_RUN=1 P2_SRC_REPO="$REPO" "$FROZEN/scripts/autoware/phase2_matrix.sh" $([ "$SESSION_GIVEN" = 1 ] || echo "--session $SESSION") "${ORIG_ARGS[@]}"
fi

# ---- from here on: the frozen copy (or report only)
if [ "$HAS_RUNS" = 1 ]; then
  [ "$RESUME" = 1 ] || { [ ! -d "$SDIR" ] || die "session directory $SDIR exists; use --resume"; }
  mkdir -p "$SDIR/console" "$SDIR/runs" "$SDIR/scenes" "$SDIR/server_logs" || die "cannot create $SDIR"
else
  [ -d "$SDIR" ] || die "report: session directory $SDIR does not exist"
fi
MANIFEST="$SDIR/manifest.json"
log() { echo "[p2 $(date +%H:%M:%S)] $*" | tee -a "$SDIR/orchestrator.log" >&2; }

# manifest helper: init | upsert ID ATTEMPT k=v... | done ID | next ID | deviation TEXT
mf() {
  python3 -I - "$MANIFEST" "$@" <<'PY'
import json, os, sys
path, cmd, *args = sys.argv[1:]
INT = {"exit_code", "attempt", "repeat", "scene_rc", "server_lines_before", "server_lines_after"}
FLOAT = {"start_epoch", "end_epoch", "load1_before", "load1_after"}
JSON = {"result", "settings", "host", "fake_server"}
def load():
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None
def save(d):
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
def conv(k, v):
    if k in INT:
        return int(v) if v != "" else None
    if k in FLOAT:
        return float(v) if v != "" else None
    if k in JSON:
        return json.loads(v)
    return v
if cmd == "init":
    d = load() or {"schema": 1, "runs": [], "deviations": []}
    for kv in args:
        k, v = kv.split("=", 1)
        if k in ("session", "created_utc") and k in d:
            continue                       # a resumed session keeps its identity
        d[k] = conv(k, v)
    save(d)
elif cmd == "upsert":
    rid, attempt, *kvs = args
    d = load()
    r = next((x for x in d["runs"] if x["id"] == rid and x["attempt"] == int(attempt)), None)
    if r is None:
        r = {"id": rid, "attempt": int(attempt)}
        d["runs"].append(r)
    for kv in kvs:
        k, v = kv.split("=", 1)
        r[k] = conv(k, v)
    save(d)
elif cmd == "done":     # exit 0 when some attempt of ID holds a result (ok / bad_result) whose result file still exists
    d = load() or {"runs": []}
    for x in d["runs"]:
        if x["id"] == args[0] and x.get("status") in ("ok", "bad_result") and x.get("result_file") and os.path.exists(x["result_file"]):
            sys.exit(0)
    sys.exit(1)
elif cmd == "next":     # the next free attempt number of ID (a resumed session keeps the records of its earlier attempts)
    d = load() or {"runs": []}
    print(max([x["attempt"] for x in d["runs"] if x["id"] == args[0]] + [0]) + 1)
elif cmd == "deviation":
    d = load()
    if args[0] not in d["deviations"]:
        d["deviations"].append(args[0])
    save(d)
PY
}

# ---- state and cleanup
CHILD=""; SAMPLER=""; STOPPING=0; CUR_ID=""; CUR_ATT=""; FAKE_OWNED=0; ABORT_REASON=""; LASTRC=0
cleanup() {
  STOPPING=1
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
  [ -z "$SAMPLER" ] || kill "$SAMPLER" 2>/dev/null
  if [ "$HAS_RUNS" = 1 ]; then
    local c
    for c in "$SIMNAME" "$SCENENAME"; do
      if docker inspect "$c" >/dev/null 2>&1; then docker stop -t 30 "$c" >/dev/null 2>&1; docker rm "$c" >/dev/null 2>&1; fi
    done
    if [ "$FAKE_OWNED" = 1 ] && docker inspect "$FAKENAME" >/dev/null 2>&1; then docker stop -t 10 "$FAKENAME" >/dev/null 2>&1; docker rm "$FAKENAME" >/dev/null 2>&1; fi
    [ -z "$CUR_ID" ] || mf upsert "$CUR_ID" "$CUR_ATT" status=interrupted "end_epoch=$(date +%s.%N)" reason="orchestrator stopped while the run was in flight" 2>/dev/null
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_child() {   # LOGFILE CMD...   background + wait so a trapped signal acts at once; sets RC
  local f="$1"; shift
  "$@" >"$f" 2>&1 </dev/null &
  CHILD=$!
  wait "$CHILD"; RC=$?
  CHILD=""
}
now() { date +%s.%N; }
load1() { cut -d' ' -f1 /proc/loadavg; }
gt() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 > b+0)}'; }
server_lines() { docker logs "$TT_CONTAINER" 2>&1 | wc -l; }
host_gpu_apps() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1; }

tt_health() {   # 0 when the server answers /health with status ok
  local body
  if [ "$FAKE" = 1 ]; then
    body="$(docker exec "$FAKENAME" python3 -I -c 'import sys, urllib.request as u; sys.stdout.write(u.build_opener(u.ProxyHandler({})).open("http://127.0.0.1:20000/health", timeout=5).read().decode())' 2>&1)" || return 1
  else
    body="$(curl -fsS -m 5 "$TT_HEALTH_URL" 2>&1)" || return 1
  fi
  [[ "$body" =~ \"status\"[[:space:]]*:[[:space:]]*\"ok\" ]]
}

start_fake() {
  local d="$REPO/overlay/src/autoware_tt_client/test"
  [ -f "$d/fake_ttaw_server.py" ] || { log "FAIL: $d/fake_ttaw_server.py missing"; return 1; }
  if docker inspect "$FAKENAME" >/dev/null 2>&1; then docker stop -t 10 "$FAKENAME" >/dev/null 2>&1; docker rm "$FAKENAME" >/dev/null 2>&1; fi
  log "starting the fake TT server container $FAKENAME (no GPU, access log on)"
  TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --detach --name "$FAKENAME" --ws "$WS_TT" -v "$d:/ttaw_fake:ro" -- \
    python3 -I -B /ttaw_fake/fake_ttaw_server.py -v --host 0.0.0.0 --port 20000 --ctl-port 20001 --response /ttaw_fake/data/response_empty_scene.json >/dev/null || return 1
  FAKE_OWNED=1
  local i; for i in $(seq 1 40); do tt_health && return 0; sleep 0.5; done
  return 1
}

# ---- preflight
PF_ROWS=(); PF_FAIL=0
pf() {   # NAME STATUS(ok|warn|fail|skip|info) DETAIL
  PF_ROWS+=("$1|$2|$3")
  printf '  %-5s %-22s %s\n' "$2" "$1" "$3" | tee -a "$SDIR/preflight.txt" "$SDIR/orchestrator.log" >&2
  [ "$2" != fail ] || PF_FAIL=$((PF_FAIL + 1))
}
other_stacks() { docker ps --filter 'name=^ttaw-aw-' --format '{{.Names}}' 2>/dev/null | paste -sd' ' -; }
do_preflight() {
  PF_ROWS=(); PF_FAIL=0
  : >"$SDIR/preflight.txt"
  log "preflight (session $SESSION, stages: $STAGES, backends: $BACKENDS)"
  local dv; dv="$(docker --version 2>&1)"
  case "$dv" in *[Pp]odman*) pf docker fail "'docker' is the podman shim ($dv): run 'source scripts/env.sh' first" ;; *) pf docker ok "$dv" ;; esac
  local o; o="$(other_stacks)"
  if [ -z "$o" ]; then pf other_stacks ok "no other ttaw-aw-* container running"
  elif [ "$ALLOW_OTHER" = 1 ]; then pf other_stacks warn "running next to: $o (--allow-other-stacks: recorded deviation)"; mf deviation "ran next to the running container(s): $o (TTAW_SIM_ALLOW_OTHER_STACKS=1)"
  else pf other_stacks fail "other ttaw-aw-* containers are running: $o (the owner's ttaw-aw-viz must be stopped: docker stop ...)"; fi
  local c left=""; for c in "$SIMNAME" "$SCENENAME"; do docker inspect "$c" >/dev/null 2>&1 && left="$left $c"; done
  if [ -z "$left" ]; then pf leftovers ok "no container $SIMNAME / $SCENENAME"; else pf leftovers fail "leftover container(s):$left (remove them: docker stop/rm)"; fi
  local l1 l5 l15; read -r l1 l5 l15 _ </proc/loadavg
  if [ "$LOAD_WAIT" -gt 0 ] && gt "$l1" "$LOAD_LIMIT"; then
    log "load average $l1 above $LOAD_LIMIT; waiting up to $LOAD_WAIT s"
    local t=0; while gt "$(load1)" "$LOAD_LIMIT" && [ "$t" -lt "$LOAD_WAIT" ]; do sleep 10; t=$((t + 10)); done
    read -r l1 l5 l15 _ </proc/loadavg
  fi
  if ! gt "$l1" "$LOAD_LIMIT"; then pf load ok "load average $l1 $l5 $l15 (1/5/15 min, $(nproc) cpus), limit $LOAD_LIMIT"
  elif [ "$FORCE" = 1 ] || [ "$IGNORE_LOAD" = 1 ]; then pf load warn "load average $l1 $l5 $l15 above the limit $LOAD_LIMIT (--force / --ignore-load)"; mf deviation "started with 1-min load average $l1 above the limit $LOAD_LIMIT"
  else pf load fail "load average $l1 $l5 $l15 above the limit $LOAD_LIMIT (wait, --load-wait S, or --ignore-load)"; fi
  local kb; kb="$(df -Pk "$TTAW_HOME/logs" | awk 'NR==2{print $4}')"
  if [ "$((kb / 1048576))" -ge "$MIN_DISK_GB" ]; then pf disk ok "$((kb / 1048576)) GB free under $TTAW_HOME/logs (need $MIN_DISK_GB)"; else pf disk fail "only $((kb / 1048576)) GB free under $TTAW_HOME/logs (need $MIN_DISK_GB)"; fi
  pf rmem_max info "net.core.rmem_max=$(cat /proc/sys/net/core/rmem_max 2>/dev/null) (>= 5242880: the stock CycloneDDS buffer request is satisfiable; the sim scripts use --dds unicast)"
  pf cpu_governor info "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'unknown') (cpu0)"
  if python3 -c 'import numpy' 2>/dev/null; then pf numpy ok "available for phase2_report.py"; else pf numpy fail "python3 has no numpy: phase2_report.py cannot run"; fi
  local f; for f in run_planning_sim.sh run_obstacle_scenes.sh drive_planning_sim.py obstacle_scenario.py rviz_assist.py phase2_report.py; do
    [ -e "$SD/$f" ] || pf "script_$f" fail "$SD/$f missing"
  done
  if [ "$PLAN_TT" = 1 ]; then
    [ -d "$WS_TT/install" ] && pf ws_tt ok "$WS_TT/install" || pf ws_tt fail "$WS_TT/install missing (overlay_sync.sh init, apply, build)"
    if [ "$FAKE" = 1 ]; then
      if tt_health || start_fake; then pf tt_server ok "FAKE server $FAKENAME healthy (rehearsal; not the chip)"; else pf tt_server fail "the fake server $FAKENAME did not come up"; fi
    else
      local st rc=0
      st="$("$SD/../tt/ttserve.sh" status diffusion-planner 2>&1)" || rc=$?
      printf '%s\n' "$st" >"$SDIR/tt_status_preflight.txt"
      if [ "$rc" = 0 ] && grep -qE '^/health: +ok' <<<"$st"; then pf tt_status ok "ttserve.sh status: healthy, $(grep -E '^lock:' <<<"$st" | tr -s ' ' | cut -c1-80)"
      else pf tt_status fail "ttserve.sh status rc=$rc: $(grep -E '^(/health|container|lock):' <<<"$st" | tr -s ' ' | paste -sd';' - | cut -c1-200) (start it: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw)"; fi
      if tt_health; then pf tt_health ok "GET $TT_HEALTH_URL: status ok"; else pf tt_health fail "GET $TT_HEALTH_URL did not answer status ok"; fi
      if grep -qE 'docker network ttaw: connected' <<<"$st"; then pf tt_network ok "server attached to the docker network ttaw"; else pf tt_network fail "server not attached to the network ttaw (ttserve.sh start ... --attach-net ttaw)"; fi
    fi
  else pf tt_server skip "no tt stage planned"; fi
  if [ "$PLAN_TRT" = 1 ]; then
    [ -d "$TTAW_HOME/aw_ws/install" ] && pf ws_trt ok "$TTAW_HOME/aw_ws/install (pinned baseline)" || pf ws_trt fail "$TTAW_HOME/aw_ws/install missing: the TensorRT run would not be the baseline"
    if ! command -v nvidia-smi >/dev/null 2>&1; then pf gpu fail "nvidia-smi not found"
    else
      local apps; apps="$(host_gpu_apps)"
      if [ -z "$apps" ]; then pf gpu ok "no compute process on the GPU ($(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1))"
      else pf gpu fail "compute processes on the GPU: $(tr '\n' ';' <<<"$apps")"; fi
    fi
  else pf gpu skip "no tensorrt stage planned"; fi
  python3 -I - "$SDIR/preflight.json" "$PF_FAIL" "${PF_ROWS[@]}" <<'PY'
import json, sys, time
path, nfail, *rows = sys.argv[1:]
checks = []
for r in rows:
    name, status, detail = r.split("|", 2)
    checks.append({"name": name, "status": status, "detail": detail})
json.dump({"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ok": int(nfail) == 0, "failures": int(nfail), "checks": checks}, open(path, "w"), indent=1)
PY
  [ "$PF_FAIL" = 0 ] || { log "preflight FAILED ($PF_FAIL check(s)); see $SDIR/preflight.txt"; return 1; }
  log "preflight ok"
}

# ---- gates before every run (cheap)
gate() {   # BACKEND -> 0 or sets ABORT_REASON
  local b="$1" o
  o="$(other_stacks)"
  if [ -n "$o" ] && [ "$ALLOW_OTHER" = 0 ]; then ABORT_REASON="another ttaw-aw-* container appeared: $o"; return 1; fi
  if gt "$(load1)" "$LOAD_LIMIT" && [ "$FORCE" = 0 ] && [ "$IGNORE_LOAD" = 0 ]; then
    local t=0; while gt "$(load1)" "$LOAD_LIMIT" && [ "$t" -lt "$LOAD_WAIT" ]; do sleep 10; t=$((t + 10)); done
    gt "$(load1)" "$LOAD_LIMIT" && { ABORT_REASON="load average $(load1) above $LOAD_LIMIT before the run"; return 1; }
  fi
  if [ "$b" = tt ]; then tt_health || { ABORT_REASON="the TT server does not answer /health"; return 1; }; fi
  if [ "$b" = tensorrt ]; then
    local apps; apps="$(host_gpu_apps)"
    [ -z "$apps" ] || { ABORT_REASON="compute processes on the GPU: $(tr '\n' ';' <<<"$apps")"; return 1; }
  fi
  return 0
}
wait_gone() {   # the previous stack is gone: our containers do not exist
  local t=0
  while docker inspect "$SIMNAME" >/dev/null 2>&1 || docker inspect "$SCENENAME" >/dev/null 2>&1; do
    if [ "$t" -ge 90 ]; then
      log "WARNING: $SIMNAME / $SCENENAME still present after 90 s: stopping and removing them (the names are ours)"
      docker stop -t 30 "$SIMNAME" "$SCENENAME" >/dev/null 2>&1; docker rm "$SIMNAME" "$SCENENAME" >/dev/null 2>&1; break
    fi
    sleep 3; t=$((t + 3))
  done
  [ "$SETTLE" = 0 ] || sleep "$SETTLE"
}
save_server_delta() {   # RUN_DIR_OR_EMPTY ID ATTEMPT BEFORE
  local rd="$1" id="$2" att="$3" l0="$4" l1 all dst
  l1="$(server_lines)"
  if [ -n "$rd" ] && [ -d "$rd" ]; then dst="$rd"; else dst="$SDIR/server_logs"; fi
  local tag=""; [ "$dst" = "$SDIR/server_logs" ] && tag="${id//:/_}.a$att."
  echo "container=$TT_CONTAINER before=$l0 after=$l1" >"$dst/${tag}server_log_counts.txt"
  all="$(docker logs --timestamps "$TT_CONTAINER" 2>&1)"
  if [ "$l1" -ge "$l0" ]; then printf '%s\n' "$all" | sed -n "$((l0 + 1)),${l1}p" >"$dst/${tag}server_log_delta.txt"
  else echo "server log shrank (rotated?) during the run; delta not available" >"$dst/${tag}server_log_delta.txt"; fi
  SRV_L1="$l1"
}

# ---- closed-loop runs
classify() {   # RC RUN_DIR CONSOLE -> C_STATUS C_REASON
  C_STATUS=infra_failed; C_REASON=""
  if [ "$STOPPING" = 1 ]; then C_STATUS=interrupted; C_REASON="orchestrator interrupted"; return; fi
  case "$1" in 124|137) C_REASON="run timeout ${RUN_TIMEOUT} s (rc $1)"; return ;; esac
  if [ -n "$2" ] && [ -s "$2/drive.json" ]; then
    local v; v="$(python3 -I -c 'import json, sys
r = json.load(open(sys.argv[1]))
print(("drove criterion=%s reason=%s" % (r.get("criterion"), str(r.get("reason"))[:120])) if "travelled_m" in r else "setup " + str(r.get("reason"))[:150])' "$2/drive.json" 2>&1)"
    case "$v" in
      drove*) if [ "$1" = 0 ]; then C_STATUS=ok; else C_STATUS=bad_result; fi; C_REASON="${v#drove }" ;;
      *) C_REASON="drive setup failed: ${v#setup }" ;;
    esac
  else
    C_REASON="no drive.json (rc $1): $(tail -n 2 "$3" 2>/dev/null | tr '\n' ' ' | cut -c1-220)"
  fi
}
run_closed_attempt() {   # BACKEND ROUTE REP ATTEMPT   -> C_STATUS; returns 2 when a gate refused (ABORT_REASON)
  local b="$1" route="$2" rep="$3" att="$4" id="closed:$1:$2:r$3" con rd l0=0 t0 t1 lb la
  wait_gone      # the previous stack is gone (and has released the GPU) before the gates look at the host
  gate "$b" || return 2
  build_closed_cmd "$b" "$route" "$rep"
  con="$SDIR/console/${id//:/_}.a$att.txt"
  { echo "# $(date -u +%FT%TZ)  $id attempt $att"; echo "SIM_LOG_ROOT=$SDIR/runs TTAW_SIM_ALLOW_OTHER_STACKS=$ALLOW_OTHER ${CMD[*]}"; } >>"$SDIR/commands.txt"
  t0="$(now)"; lb="$(load1)"; CUR_ID="$id"; CUR_ATT="$att"
  mf upsert "$id" "$att" stage=closed "backend=$b" "route=$route" "repeat=$rep" "label=p2_${b}_${route}_r${rep}" status=running "start_epoch=$t0" \
     "start_utc=$(date -u +%FT%TZ)" "load1_before=$lb" "container=$SIMNAME" "gpu=$([ "$b" = tt ] && echo hidden || echo used)" "command=${CMD[*]}"
  if [ "$b" = tt ]; then l0="$(server_lines)"; [ "$FAKE" = 1 ] || { echo "--- before $(date -u +%T)"; host_gpu_apps; } >"$SDIR/server_logs/gpu_apps_host_${id//:/_}.a$att.txt" 2>&1; fi
  log "RUN $id (attempt $att): ${CMD[*]}"
  run_child "$con" timeout -k 60 "$RUN_TIMEOUT" env "SIM_LOG_ROOT=$SDIR/runs" "TTAW_SIM_ALLOW_OTHER_STACKS=$ALLOW_OTHER" "${CMD[@]}"
  t1="$(now)"; la="$(load1)"; LASTRC=$RC
  rd="$(sed -n 's/.*run directory: //p' "$con" | head -1)"
  classify "$LASTRC" "$rd" "$con"
  local sl=""
  if [ "$b" = tt ]; then
    save_server_delta "$rd" "$id" "$att" "$l0"; sl="server_lines_before=$l0 server_lines_after=$SRV_L1"
    [ "$FAKE" = 1 ] || { echo "--- after $(date -u +%T)"; host_gpu_apps; } >>"$SDIR/server_logs/gpu_apps_host_${id//:/_}.a$att.txt" 2>&1
  fi
  [ -z "$rd" ] || cp -f "$con" "$rd/console.txt" 2>/dev/null
  local summ="{}"
  [ -n "$rd" ] && [ -s "$rd/drive.json" ] && summ="$(python3 -I -c 'import json, sys
r = json.load(open(sys.argv[1]))
keys = ("criterion", "success", "reason", "travelled_m", "drive_s", "v_max_mps", "distance_to_goal_m", "route_state_final")
print(json.dumps({k: r.get(k) for k in keys}))' "$rd/drive.json" 2>/dev/null || echo '{}')"
  # shellcheck disable=SC2086
  mf upsert "$id" "$att" "status=$C_STATUS" "exit_code=$LASTRC" "end_epoch=$t1" "end_utc=$(date -u +%FT%TZ)" "load1_after=$la" "run_dir=$rd" \
     "result_file=${rd:+$rd/drive.json}" "reason=$C_REASON" "result=$summ" $sl
  CUR_ID=""
  log "RESULT $id attempt $att: $C_STATUS (rc $LASTRC) $C_REASON"
  echo "RUN $id attempt=$att status=$C_STATUS exit=$LASTRC dir=${rd:--}"
  return 0
}
run_item() {   # KIND ID ATTEMPT_FUNCTION ARGS... ; shared retry logic. returns 0 result, 1 infra failure persisted, 2 abort
  local fn="$1" id="$2"; shift 2
  local att max rc
  att="$(mf next "$id")"; max=$((att + INFRA_RETRIES))
  while [ "$att" -le "$max" ]; do
    "$fn" "$@" "$att"; rc=$?
    [ "$rc" != 2 ] || return 2
    case "$C_STATUS" in
      ok|bad_result) return 0 ;;
      interrupted) return 2 ;;
    esac
    log "$id attempt $att failed for infrastructure reasons ($C_REASON)"
    att=$((att + 1))
    [ "$att" -gt "$max" ] || log "retrying $id once (infrastructure failure only)"
  done
  return 1
}
stage_closed() {
  local b route rep n=0 done_n=0 fail=0 infra_row=0 rc
  while read -r b route rep <&3; do
    n=$((n + 1))
    if [ "$FORCE" = 0 ] && mf done "closed:$b:$route:r$rep"; then log "skip closed:$b:$route:r$rep (result exists)"; done_n=$((done_n + 1)); continue; fi
    run_item run_closed_attempt "closed:$b:$route:r$rep" "$b" "$route" "$rep"; rc=$?
    if [ "$rc" = 2 ]; then [ "$STOPPING" = 1 ] && return 143; log "STAGE closed STOPPED: ${ABORT_REASON:-interrupted}"; return 4; fi
    if [ "$rc" = 1 ]; then fail=$((fail + 1)); infra_row=$((infra_row + 1)); else done_n=$((done_n + 1)); infra_row=0; fi
    if [ "$infra_row" -ge "$MAX_INFRA_FAIL" ]; then log "STAGE closed STOPPED: $infra_row runs in a row failed for infrastructure reasons"; return 6; fi
  done 3< <(plan_closed)
  log "stage closed: $done_n of $n runs have a result, $fail without"
  [ "$fail" = 0 ] || return 2
  return 0
}

# ---- scene runs
run_scene_attempt() {   # BACKEND SCENE ATTEMPT
  local b="$1" s="$2" att="$3" id="scenes:$1:$2:r1" con t0 t1 lb la line st src rd rep
  wait_gone      # the previous stack is gone (and has released the GPU) before the gates look at the host
  gate "$b" || return 2
  build_scene_cmd "$b" "$s"
  mkdir -p "$SDIR/scenes/$b"
  con="$SDIR/console/${id//:/_}.a$att.txt"
  { echo "# $(date -u +%FT%TZ)  $id attempt $att"; echo "TTAW_SIM_ALLOW_OTHER_STACKS=$ALLOW_OTHER ${CMD[*]}"; } >>"$SDIR/commands.txt"
  t0="$(now)"; lb="$(load1)"; CUR_ID="$id"; CUR_ATT="$att"
  mf upsert "$id" "$att" stage=scenes "backend=$b" "scene=$s" repeat=1 "label=p2_${b}_scene_${s}" status=running "start_epoch=$t0" "start_utc=$(date -u +%FT%TZ)" \
     "load1_before=$lb" "container=$SCENENAME" "gpu=$([ "$b" = tt ] && echo hidden || echo used)" "command=${CMD[*]}"
  log "RUN $id (attempt $att): ${CMD[*]}"
  run_child "$con" timeout -k 60 "$SCENE_RUN_TIMEOUT" "${CMD[@]}"
  t1="$(now)"; la="$(load1)"; LASTRC=$RC
  line="$(grep -E "^SCENE_RESULT scene=$s " "$con" | tail -1)"
  st="$(sed -n 's/.* status=\([a-z_]*\).*/\1/p' <<<"$line")"; src="$(sed -n 's/.* rc=\([-0-9]*\).*/\1/p' <<<"$line")"
  rd="$(sed -n 's/.* run_dir=\([^ ]*\).*/\1/p' <<<"$line")"; rep="$(sed -n 's/.* report=\([^ ]*\).*/\1/p' <<<"$line")"
  [ "$rd" != - ] || rd=""; [ "$rep" != - ] || rep=""
  if [ "$STOPPING" = 1 ]; then C_STATUS=interrupted; C_REASON="orchestrator interrupted"
  elif [ "$st" = ok ] || [ "$st" = skipped ]; then C_STATUS=ok; C_REASON="scene report written (obstacle_scenario.py rc $src)"
  else C_STATUS=infra_failed; C_REASON="${st:-no SCENE_RESULT line} (run_obstacle_scenes.sh rc $LASTRC): $(tail -n 2 "$con" | tr '\n' ' ' | cut -c1-200)"; fi
  mf upsert "$id" "$att" "status=$C_STATUS" "exit_code=$LASTRC" "scene_rc=${src//-/}" "end_epoch=$t1" "end_utc=$(date -u +%FT%TZ)" "load1_after=$la" "run_dir=$rd" \
     "result_file=$rep" "reason=$C_REASON"
  CUR_ID=""
  log "RESULT $id attempt $att: $C_STATUS $C_REASON"
  echo "RUN $id attempt=$att status=$C_STATUS exit=$LASTRC dir=${rd:--}"
  return 0
}
stage_scenes() {
  local b s n=0 done_n=0 fail=0 infra_row=0 rc
  while read -r b s <&3; do
    n=$((n + 1))
    if [ "$FORCE" = 0 ] && mf done "scenes:$b:$s:r1"; then log "skip scenes:$b:$s (result exists)"; done_n=$((done_n + 1)); continue; fi
    run_item run_scene_attempt "scenes:$b:$s:r1" "$b" "$s"; rc=$?
    if [ "$rc" = 2 ]; then [ "$STOPPING" = 1 ] && return 143; log "STAGE scenes STOPPED: ${ABORT_REASON:-interrupted}"; return 4; fi
    if [ "$rc" = 1 ]; then fail=$((fail + 1)); infra_row=$((infra_row + 1)); else done_n=$((done_n + 1)); infra_row=0; fi
    if [ "$infra_row" -ge "$MAX_INFRA_FAIL" ]; then log "STAGE scenes STOPPED: $infra_row runs in a row failed for infrastructure reasons"; return 6; fi
  done 3< <(plan_scenes)
  log "stage scenes: $done_n of $n scene runs have a result, $fail without"
  [ "$fail" = 0 ] || return 2
  return 0
}

stage_report() {
  if [ "$FORCE" = 0 ] && [ -s "$SDIR/report.json" ] && [ "$SDIR/report.json" -nt "$MANIFEST" ]; then log "report: $SDIR/report.json is newer than the manifest, skipped (--force)"; return 0; fi
  log "report: phase2_report.py $SDIR"
  python3 "$SD/phase2_report.py" "$SDIR" >"$SDIR/report.console.txt" 2>&1 || { tail -5 "$SDIR/report.console.txt" >&2; log "report FAILED, see $SDIR/report.console.txt"; return 1; }
  log "report written: $SDIR/report.md and report.json"
}

# ---- main
RC_ALL=0; PF_DONE=0
if [ "$HAS_RUNS" = 1 ]; then
  { echo "# $(date -u +%FT%TZ) phase2_matrix.sh ${ORIG_ARGS[*]}"; echo "# frozen scripts: $SD (from $REPO/scripts)"; } >>"$SDIR/commands.txt"
  mf init "session=$SESSION" "created_utc=$(date -u +%FT%TZ)" "frozen_scripts=$SD" "source_repo=$REPO" "tt_url=${TT_URL:-default (run_planning_sim.sh)}" "tt_container=$TT_CONTAINER" \
          "fake_server=$([ "$FAKE" = 1 ] && echo true || echo false)" "name_prefix=$PFX" \
          "settings={\"backends\":\"$BACKENDS\",\"routes\":\"$ROUTES\",\"repeats\":\"$REPEATS\",\"scenes\":\"$SCENES\",\"drive_timeout_s\":$DRIVE_TIMEOUT,\"load_limit\":$LOAD_LIMIT,\"seed\":$SEED,\"traffic\":$NTRAFFIC,\"traffic_wait_s\":$TRAFFIC_WAIT,\"scene_timeout_s\":$SCENE_TIMEOUT}" \
          "host={\"hostname\":\"$(hostname)\",\"kernel\":\"$(uname -r)\",\"cpus\":$(nproc),\"git_head\":\"$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)\"}"
  [ "$FAKE" = 0 ] || mf deviation "the TT server was the FAKE server container $FAKENAME (rehearsal), not the chip"
  ( while :; do echo "$(now) $(cut -d' ' -f1-4 /proc/loadavg)"; sleep 5; done ) >>"$SDIR/loadavg.txt" 2>/dev/null &
  SAMPLER=$!
  log "session $SESSION: stages $STAGES; session dir $SDIR; scripts from $SD"
fi
for st in $STAGES; do
  case "$st" in
    preflight) do_preflight || { RC_ALL=5; break; }; PF_DONE=1 ;;
    closed|scenes)
      if [ "$NO_PREFLIGHT" = 0 ] && [ "$PF_DONE" = 0 ]; then do_preflight || { RC_ALL=5; break; }; PF_DONE=1; fi
      if [ "$PLAN_TT" = 1 ] && [ "$FAKE" = 1 ] && ! tt_health; then start_fake || { log "fake server did not start"; RC_ALL=5; break; }; fi
      "stage_$st"; rc=$?
      [ "$rc" = 0 ] || { RC_ALL=$rc; [ "$rc" = 2 ] || break; } ;;
    report) if ! stage_report; then [ "$RC_ALL" != 0 ] || RC_ALL=1; fi ;;
  esac
done
if [ "$HAS_RUNS" = 1 ]; then
  python3 -I - "$MANIFEST" <<'PY' >&2
import json, sys
d = json.load(open(sys.argv[1]))
print("== manifest: %d run record(s)" % len(d["runs"]))
for r in d["runs"]:
    print("  %-34s a%d %-12s exit=%s %s" % (r["id"], r["attempt"], r.get("status"), r.get("exit_code"), (r.get("reason") or "")[:90]))
if d.get("deviations"):
    print("== deviations recorded:")
    for x in d["deviations"]:
        print("  -", x)
PY
fi
exit "$RC_ALL"
