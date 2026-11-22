#!/usr/bin/env bash
# phase3_matrix.sh - orchestrator of the Phase 3 CenterPoint chip window: TensorRT versus the TT backend, standalone replays and integrated logging-simulator runs.
#
# WHAT IT RUNS (one Autoware stack at a time, always a fresh container, names ttaw-p3-*), in this ORDER (subcommand `all`):
#   1. ALL TensorRT WORK FIRST (GPU, no chip): standalone replays of every input with the TensorRT node, TWICE each (r1, r2: the second run is the NOISE FLOOR, TensorRT
#      is not deterministic), profile base on the inputs aw_sample_cloud, pandaset_019, pandaset_090 and profile tiny on aw_sample_cloud, pandaset_019 (a smaller subset:
#      the base-vs-tiny question needs the sample bag and one PandaSet sequence, not everything); then the integrated logging simulator with TensorRT, twice (base).
#          replay_cp.sh <bag> --backend tensorrt --profile P --out <session>/replay/<id>          run_logging_p3.sh --backend tensorrt --profile base
#   2. THEN THE TT WORK, in a clearly separated CHIP WINDOW per profile so that the chip is held as shortly as possible (the chip is shared with the owner's other
#      experiments): [stop the owner's Diffusion Planner server, only with --stop-dp-server] -> `ttserve.sh start centerpoint <profile> --wait 1500 --attach-net ttaw`
#      -> cp_server_probe.py on every input (the FIRST request after READY, the per-stage server timing of the real clouds, idle round trip) -> TT replays on the same
#      inputs -> (base only) the integrated logging simulator with TT, GPU hidden -> `ttserve.sh stop centerpoint <profile>` (SIGTERM; also on an interrupt: the chip is
#      released). The profiles are served one after the other (one variant per server process): base, then tiny.
#          replay_cp.sh <bag> --backend tt --profile P --param-ref <the TensorRT replay's out dir>        run_logging_p3.sh --backend tt --profile base
#   3. report: compare_detections.py on every group of runs (replay_cp.sh --compare, a --no-gpu container), then phase3_report.py -> report.md and report.json with the
#      criteria of REVISION 1 (pre-registered, written before any data existed) and of REVISION 2 (rate criteria relaxed by the owner after the results, 2026-11-22); both verdicts are printed.
#   Every TT run is GPU-hidden evidence: --no-gpu container, no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty, provenance and host compute-app samples (replay_cp.sh).
#
# SUBCOMMANDS   preflight | replay | logging | chip-free pieces of both | report | all
#   preflight  checks only (never skipped; replay/logging/all run it first unless --no-preflight)
#   replay     the standalone replays: TensorRT first, then one chip window per profile with ONLY replay (and probe) items
#   logging    the integrated logging-simulator runs: TensorRT first, then one chip window with ONLY the logging items
#   all        preflight, ALL TensorRT items (replay and logging), then per profile ONE chip window with probe + replay + logging items, then report
#              (= the order above; the subcommands replay + logging one after the other are NOT equivalent: they open the chip window twice)
#   report     compare + report only (no containers except the compare container; no chip, no GPU)
#
# FROZEN COPY  The first thing it does is to copy scripts/ to $TTAW_HOME/tmp/frozen_p3_<session>/scripts and to re-run ITSELF from that copy; every tool of the session
#   (replay_cp.sh, run_logging_p3.sh, compare_detections.py, the report, ttserve.sh) is the frozen one, so editing the repo while a long run is going cannot change it
#   (bash reads scripts lazily, and /ttaw_scripts is a bind mount). A resumed session reuses its frozen copy (--refreeze takes a new one, the old one is renamed).
# SESSION  $TTAW_HOME/logs/phase3/<session>/ : manifest.json (every run: id, kind, input, backend, profile, repeat, label, run dir, start/end, exit code, status
#   ok|bad_result|infra_failed|interrupted, attempt, reason, server log line counts; the server sessions with start/ready/stop times and how long the chip was held;
#   deviations), preflight.json/.txt, commands.txt, loadavg.txt (every 5 s), orchestrator.log, console/, replay/<id>/, logging/<id>/, probe/<id>/, compare/<group>/,
#   server/ (ttserve logs, container logs, host compute apps before/after each TT run), report.md, report.json.
# RESUMABLE  A run whose result exists (ok, or bad_result = it ran and the result is bad) is skipped when the stage is run again with --resume --session NAME, unless
#   --force. Only a run that failed for INFRASTRUCTURE reasons (the container did not start, a refused preflight, missing input, the recorder or the stack did not come up, a
#   TensorRT node that did not come up) is retried ONCE automatically (a recorded second attempt) and again by the next invocation. A bad RESULT is recorded and never retried:
#   a run timeout, a TT node that died / never came up / runs the wrong backend, nothing published, an unhealthy integrated run (hard rule 9; see classify() below). Two runs in
#   a row that fail for infrastructure reasons stop the stage (--max-infra-failures).
#
# USAGE  scripts/autoware/phase3_matrix.sh [options] SUBCOMMAND...
#   --session NAME         default p3_<UTC>; with --resume: continue that session            --resume   the session directory exists already
#   --force                run completed items again AND accept a host load above the limit  --ignore-load   only the second          --refreeze  new frozen copy
#   --dry-run              print the plan and the command lines, start nothing, write nothing            --no-preflight   do not run the preflight first (not recommended)
#   --backends "tensorrt tt"   --profiles "base tiny"   --inputs "aw_sample_cloud pandaset_019 pandaset_090"   --tiny-inputs "aw_sample_cloud pandaset_019"
#   --bags-dir DIR         where the input bags live (default $TTAW_HOME/data/bags)
#   --trt-repeats N (2)    --tt-repeats N (1)       --logging-profiles "base" (empty = no integrated runs)       --probe-n N (80 frames per probe)
#   --run-timeout S (900) hard limit of one replay    --logging-timeout S (1500) of one integrated run     --settle S (5) pause between runs
#   --load-limit L (3.0)   --load-wait S (0)   --min-disk-gb G (20)      --infra-retries N (1)   --max-infra-failures N (2)
#   --server-wait S (1500) ttserve.sh start --wait         --use-running-server   do not start/stop the TT server: one is running already (checked, never stopped)
#   --stop-viz             docker stop -t 30 ttaw-aw-viz (the owner's RViz stack) before the first run: a recorded action, never done without this flag
#   --stop-dp-server       ttserve.sh stop diffusion-planner right before the first chip window (the planner server holds the chip): recorded, never done without the flag
#   --restart-dp-server    after the last chip window: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw
#   --contract-check       right after a REAL server became ready and BEFORE any other client (probe, replay) talks to it: cp_contract_check.sh --profile P (the wire contract of the
#                          node's request writer against the real server, then the real node on the PandaSet 019 bag against it); results in <session>/contract/P/; a failed check
#                          stops the chip window (the server is stopped, exit 7) so that the failure can be diagnosed with the chip released; --resume repeats it. (Added in the
#                          chip window p3_w1 so that the contract check and the matrix are ONE session; no other behaviour changed.)
#   --allow-other-stacks   TTAW_SIM_ALLOW_OTHER_STACKS=1: start next to other ttaw-aw-* containers (a recorded deviation; plumbing rehearsals only)
#   --name-prefix P        container prefix (default ttaw-p3): <P>-replay, <P>-sim, <P>-probe, <P>-compare, <P>-fake
#   --fake-server          REHEARSAL: the TT server is the FAKE server container <P>-fake (test_p3_fake_cp_server.py), no chip, no GPU, with --backends tt --profiles base
#   --standin              REHEARSAL: the replays use the stand-in node (test_p3_standin.launch.xml) instead of the real CenterPoint node (needs --fake-server)
#
# EXAMPLES (the chip window; the owner's stacks must be stopped, or pass --stop-viz --stop-dp-server --restart-dp-server)
#   scripts/autoware/phase3_matrix.sh --session p3_w1 preflight
#   scripts/autoware/phase3_matrix.sh --session p3_w1 --load-wait 180 --stop-viz --stop-dp-server --restart-dp-server all
#       (the second call may follow the preflight-only call WITHOUT --resume: a session directory that holds no run record, no server session and no action yet is
#        accepted; once a run was started, a call needs --resume. The frozen copy of scripts/ taken by the FIRST call is kept; --refreeze takes a new one.
#        --load-wait 180: the host is shared, the 1-minute load average sits near the limit of 3.0 between runs; without a wait the stage stops with exit 4)
#   scripts/autoware/phase3_matrix.sh --session p3_w1 --load-wait 180 --resume all        (continue: items that have a result are skipped)
#   scripts/autoware/phase3_matrix.sh --session p3_w1 report
# EXIT  0 every planned item has a result; 1 usage; 2 some item without a result (infrastructure); 4 a gate refused (load, GPU, server, other stack);
#   5 preflight failed; 6 stage stopped after repeated infrastructure failures; 7 the --contract-check failed (chip window stopped); 130/143 interrupted (our containers are removed, a TT server we started is stopped).
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SELF/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "phase3_matrix.sh: $*" >&2; exit 1; }

CMDS=""; SESSION=""; RESUME=0; FORCE=0; IGNORE_LOAD=0; REFREEZE=0; DRYRUN=0; NO_PREFLIGHT=0
BACKENDS="tensorrt tt"; PROFILES="base tiny"; INPUTS="aw_sample_cloud pandaset_019 pandaset_090"; TINY_INPUTS="aw_sample_cloud pandaset_019"; BAGS_DIR="$TTAW_HOME/data/bags"
TRT_REPEATS=2; TT_REPEATS=1; LOGGING_PROFILES="base"; PROBE_N=80
RUN_TIMEOUT=900; LOGGING_TIMEOUT=1500; SETTLE=5; LOAD_LIMIT=3.0; LOAD_WAIT=0; MIN_DISK_GB=20; INFRA_RETRIES=1; MAX_INFRA_FAIL=2
SERVER_WAIT=1500; USE_RUNNING=0; STOP_VIZ=0; STOP_DP=0; RESTART_DP=0; ALLOW_OTHER=0; PFX=ttaw-p3; FAKE=0; STANDIN=0; CONTRACT=0
ORIG_ARGS=("$@"); SESSION_GIVEN=0
while [ $# -gt 0 ]; do
  case "$1" in
    preflight|replay|logging|report|all) CMDS="$CMDS $1"; shift ;;
    --session) SESSION="${2:?}"; SESSION_GIVEN=1; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --force) FORCE=1; shift ;;
    --ignore-load) IGNORE_LOAD=1; shift ;;
    --refreeze) REFREEZE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --no-preflight) NO_PREFLIGHT=1; shift ;;
    --backends) BACKENDS="${2?}"; shift 2 ;;
    --profiles) PROFILES="${2?}"; shift 2 ;;
    --inputs) INPUTS="${2?}"; shift 2 ;;
    --tiny-inputs) TINY_INPUTS="${2?}"; shift 2 ;;
    --bags-dir) BAGS_DIR="${2:?}"; shift 2 ;;
    --trt-repeats) TRT_REPEATS="${2:?}"; shift 2 ;;
    --tt-repeats) TT_REPEATS="${2:?}"; shift 2 ;;
    --logging-profiles) LOGGING_PROFILES="${2?}"; shift 2 ;;
    --probe-n) PROBE_N="${2:?}"; shift 2 ;;
    --run-timeout) RUN_TIMEOUT="${2:?}"; shift 2 ;;
    --logging-timeout) LOGGING_TIMEOUT="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --load-limit) LOAD_LIMIT="${2:?}"; shift 2 ;;
    --load-wait) LOAD_WAIT="${2:?}"; shift 2 ;;
    --min-disk-gb) MIN_DISK_GB="${2:?}"; shift 2 ;;
    --infra-retries) INFRA_RETRIES="${2:?}"; shift 2 ;;
    --max-infra-failures) MAX_INFRA_FAIL="${2:?}"; shift 2 ;;
    --server-wait) SERVER_WAIT="${2:?}"; shift 2 ;;
    --use-running-server) USE_RUNNING=1; shift ;;
    --stop-viz) STOP_VIZ=1; shift ;;
    --stop-dp-server) STOP_DP=1; shift ;;
    --restart-dp-server) RESTART_DP=1; shift ;;
    --contract-check) CONTRACT=1; shift ;;
    --allow-other-stacks) ALLOW_OTHER=1; shift ;;
    --name-prefix) PFX="${2:?}"; shift 2 ;;
    --fake-server) FAKE=1; shift ;;
    --standin) STANDIN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option or subcommand '$1'" ;;
  esac
done
[ -n "$CMDS" ] || { usage >&2; die "name at least one subcommand: preflight replay logging report all"; }
for b in $BACKENDS; do case "$b" in tensorrt|tt) ;; *) die "--backends: '$b' is not tensorrt or tt" ;; esac; done
for p in $PROFILES $LOGGING_PROFILES; do case "$p" in base|tiny) ;; *) die "profile '$p' is not base or tiny" ;; esac; done
for n in "$TRT_REPEATS" "$TT_REPEATS" "$PROBE_N"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "repeats and --probe-n must be positive integers"; done
for i in $INPUTS $TINY_INPUTS; do [[ "$i" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "input name '$i' must be a plain directory name below --bags-dir"; done
[[ "$PFX" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$PFX" =~ ^ttaw-aw ]] || die "--name-prefix must match ^ttaw-... and must not start with ttaw-aw"
[ "$STANDIN" = 0 ] || [ "$FAKE" = 1 ] || die "--standin needs --fake-server"
[ "$FAKE" = 0 ] || { [ "$BACKENDS" = tt ] || die "--fake-server is for --backends tt only (no TensorRT, no GPU)"; }
[ "$FAKE" = 0 ] || [ -z "$LOGGING_PROFILES" ] || die "--fake-server: the integrated logging runs need the real node; pass --logging-profiles \"\""
[ "$FAKE" = 0 ] || [ "$PROFILES" = base ] || die "--fake-server serves the variant base only: --profiles base"
ORDERED=""; for s in preflight replay logging report all; do case " $CMDS " in *" $s "*) ORDERED="$ORDERED $s" ;; esac; done
CMDS="${ORDERED# }"
case " $CMDS " in *" all "*) CMDS="all" ;; esac
case " $BACKENDS " in *" tt "*) PLAN_TT=1 ;; *) PLAN_TT=0 ;; esac
case " $BACKENDS " in *" tensorrt "*) PLAN_TRT=1 ;; *) PLAN_TRT=0 ;; esac
HAS_RUNS=0; case " $CMDS " in *" replay "*|*" logging "*|*" all "*|*" preflight "*) HAS_RUNS=1 ;; esac
[ -n "$SESSION" ] || { [ "$RESUME" = 0 ] || die "--resume needs --session NAME"; SESSION="p3_$(date -u +%Y%m%dT%H%M%SZ)"; }
[[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--session must be a plain name"
SDIR="$TTAW_HOME/logs/phase3/$SESSION"
FROZEN="$TTAW_HOME/tmp/frozen_p3_$SESSION"
REPLAYNAME="$PFX-replay"; SIMNAME="$PFX-sim"; PROBENAME="$PFX-probe"; CMPNAME="$PFX-compare"; FAKENAME="$PFX-fake"
SD="$SELF"
WS_TT="$TTAW_HOME/aw_ws_tt"; WS_TRT="$TTAW_HOME/aw_ws"
session_unused() {   # 0 when $SDIR was only created by a preflight: its manifest holds no run record, no server session and no action (anything else needs --resume)
  python3 -I - "$SDIR/manifest.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if not d.get("runs") and not d.get("server_sessions") and not d.get("actions") else 1)
PY
}

# ---- the plan: one line per item "KIND BACKEND PROFILE INPUT REPEAT" (KIND rp replay, lg logging, pr probe)
profile_inputs() { if [ "$1" = base ]; then echo "$INPUTS"; else echo "$TINY_INPUTS"; fi; }
in_list() { case " $2 " in *" $1 "*) return 0 ;; esac; return 1; }
plan_trt_replay() { local p i r; [ "$PLAN_TRT" = 1 ] || return 0; for p in $PROFILES; do for i in $(profile_inputs "$p"); do for r in $(seq 1 "$TRT_REPEATS"); do echo "rp tensorrt $p $i $r"; done; done; done; }
plan_trt_logging() { local p r; [ "$PLAN_TRT" = 1 ] || return 0; for p in $LOGGING_PROFILES; do for r in $(seq 1 "$TRT_REPEATS"); do echo "lg tensorrt $p - $r"; done; done; }
plan_tt_probe() { local i; [ "$PLAN_TT" = 1 ] || return 0; for i in $(profile_inputs "$1"); do echo "pr tt $1 $i 1"; done; }
plan_tt_replay() { local i r; [ "$PLAN_TT" = 1 ] || return 0; for i in $(profile_inputs "$1"); do for r in $(seq 1 "$TT_REPEATS"); do echo "rp tt $1 $i $r"; done; done; }
plan_tt_logging() { local r; [ "$PLAN_TT" = 1 ] || return 0; in_list "$1" "$LOGGING_PROFILES" || return 0; for r in $(seq 1 "$TT_REPEATS"); do echo "lg tt $1 - $r"; done; }
item_id() { case "$1" in rp) echo "rp:$4:$2:$3:r$5" ;; lg) echo "lg:$2:$3:r$5" ;; pr) echo "pr:$4:$3" ;; esac; }
item_label() { if [ "$2" = tt ]; then echo "tt$5"; else echo "trt$5"; fi; }
safe() { echo "${1//:/_}"; }
tt_url_arg() { [ "$FAKE" = 0 ] || echo "http://$FAKENAME:20000"; }

build_cmd() {   # KIND BACKEND PROFILE INPUT REP  -> CMD (array); sets OUTD (the output directory of the item) and NEEDS_REF
  local kind="$1" b="$2" p="$3" inp="$4" rep="$5" id; id="$(item_id "$@")"
  CMD=(); OUTD=""
  case "$kind" in
    rp)
      OUTD="$SDIR/replay/$(safe "$id")"
      CMD=("$SD/replay_cp.sh" "$BAGS_DIR/$inp" --backend "$b" --profile "$p" --name "$REPLAYNAME" --out "$OUTD" --rate 1.0)
      if [ "$b" = tt ]; then
        [ -z "$(tt_url_arg)" ] || CMD+=(--tt-url "$(tt_url_arg)")
        [ "$STANDIN" = 0 ] || CMD+=(--launch /ttaw_scripts/test_p3_standin.launch.xml)
        local ref="$SDIR/replay/$(safe "$(item_id rp tensorrt "$p" "$inp" 1)")"
        [ ! -f "$ref/centerpoint_params_effective.yaml" ] || CMD+=(--param-ref "$ref")
      fi ;;
    lg)
      OUTD="$SDIR/logging"
      CMD=("$SD/run_logging_p3.sh" --backend "$b" --profile "$p" --label "r$rep" --name "$SIMNAME" --wait 180)
      if [ "$b" = tt ]; then
        local ref; ref="$(ls -d "$SDIR"/logging/*_logging_p3_tensorrt_"$p"_r1 2>/dev/null | tail -1)"
        [ -z "$ref" ] || [ ! -f "$ref/centerpoint_params_effective.yaml" ] || CMD+=(--param-ref "$ref")
      fi ;;
    pr)
      OUTD="$SDIR/probe/$(safe "$id")"
      local url="$(tt_url_arg)"; [ -n "$url" ] || url="http://tt-model-centerpoint-p150-$p:20000"
      CMD=("$SD/run.sh" --no-gpu --rm --name "$PROBENAME" --ws "$WS_TT" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log -v "$SD:/ttaw_scripts:ro" -v "$BAGS_DIR/$inp:/ttaw_in:ro" -v "$OUTD:/ttaw_out" --
           python3 /ttaw_scripts/cp_server_probe.py --bag /ttaw_in --url "$url" --profile "$p" --n "$PROBE_N" --out /ttaw_out/probe.json) ;;
  esac
}

if [ "$DRYRUN" = 1 ]; then
  echo "session $SESSION  ->  $SDIR   (frozen copy of scripts/: $FROZEN)"
  echo "subcommands: $CMDS; backends: $BACKENDS; profiles: $PROFILES; inputs: $INPUTS; tiny inputs: $TINY_INPUTS; logging profiles: ${LOGGING_PROFILES:-none}; TRT repeats $TRT_REPEATS, TT repeats $TT_REPEATS"
  show() { while read -r k b p i r; do [ -n "$k" ] || continue; build_cmd "$k" "$b" "$p" "$i" "$r"; printf '  %-34s %s\n' "$(item_id "$k" "$b" "$p" "$i" "$r")" "${CMD[*]}"; done; }
  case " $CMDS " in *" replay "*|*" logging "*|*" all "*)
    echo "== 1. TensorRT items (GPU, no chip), in this order:"
    case " $CMDS " in *" replay "*|*" all "*) plan_trt_replay | show ;; esac
    case " $CMDS " in *" logging "*|*" all "*) plan_trt_logging | show ;; esac
    for p in $PROFILES; do
      echo "== 2. CHIP WINDOW profile $p: ttserve.sh start centerpoint $p --wait $SERVER_WAIT --attach-net ttaw ... items ... ttserve.sh stop centerpoint $p"
      plan_tt_probe "$p" | show
      case " $CMDS " in *" replay "*|*" all "*) plan_tt_replay "$p" | show ;; esac
      case " $CMDS " in *" logging "*|*" all "*) plan_tt_logging "$p" | show ;; esac
    done ;;
  esac
  case " $CMDS " in *" report "*|*" all "*) echo "== report: python3 $SD/phase3_report.py $SDIR --compare   (replay_cp.sh --compare per group, then report.md and report.json)" ;; esac
  exit 0
fi

# ---- freeze scripts/ and run from the copy
REPO="${P3_SRC_REPO:-$(cd "$SELF/../.." && pwd)}"
if [ "${P3_FROZEN_RUN:-0}" != 1 ] && [ "$HAS_RUNS" = 1 ]; then
  if [ -d "$SDIR" ] && [ "$RESUME" = 0 ] && ! session_unused; then die "session directory $SDIR exists and is not a preflight-only session (it holds runs, or has no manifest); use --resume (or another --session)"; fi
  if [ "$RESUME" = 1 ] && [ ! -d "$SDIR" ]; then die "--resume: $SDIR does not exist"; fi
  if [ -d "$FROZEN" ] && [ "$REFREEZE" = 1 ]; then mv "$FROZEN" "$FROZEN.old.$(date +%s)" || die "cannot move the old frozen copy"; fi
  if [ ! -d "$FROZEN/scripts" ]; then
    mkdir -p "$FROZEN/scripts" || die "cannot create $FROZEN"
    tar -C "$REPO/scripts" --exclude=__pycache__ -cf - . | tar -C "$FROZEN/scripts" -xf - || die "freezing scripts/ failed"
    { echo "frozen_utc: $(date -u +%FT%TZ)"; echo "source: $REPO/scripts"; echo "git_head: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
      echo "git_status_porcelain:"; git -C "$REPO" status --porcelain 2>/dev/null | sed 's/^/  /'; } >"$FROZEN/FROZEN_FROM.txt"
    (cd "$FROZEN/scripts" && find . -type f | sort | xargs sha256sum) >"$FROZEN/SHA256SUMS"
    echo "[p3] froze $REPO/scripts -> $FROZEN/scripts ($(wc -l <"$FROZEN/SHA256SUMS") files)" >&2
  else
    echo "[p3] reusing the frozen copy $FROZEN/scripts" >&2
    if ! diff -rq --exclude=__pycache__ "$REPO/scripts" "$FROZEN/scripts" >/dev/null 2>&1; then
      echo "[p3] NOTE: the frozen copy differs from the repo scripts/ (kept on purpose; --refreeze takes a new one)" >&2
    fi
  fi
  exec env P3_FROZEN_RUN=1 P3_SRC_REPO="$REPO" "$FROZEN/scripts/autoware/phase3_matrix.sh" $([ "$SESSION_GIVEN" = 1 ] || echo "--session $SESSION") "${ORIG_ARGS[@]}"
fi

# ---- from here on: the frozen copy (or report only)
if [ "$HAS_RUNS" = 1 ]; then
  [ "$RESUME" = 1 ] || { [ ! -d "$SDIR" ] || session_unused || die "session directory $SDIR exists and is not a preflight-only session (it holds runs, or has no manifest); use --resume"; }
  mkdir -p "$SDIR/console" "$SDIR/replay" "$SDIR/logging" "$SDIR/probe" "$SDIR/server" "$SDIR/compare" || die "cannot create $SDIR"
else
  [ -d "$SDIR" ] || die "report: session directory $SDIR does not exist"
fi
MANIFEST="$SDIR/manifest.json"
log() { echo "[p3 $(date +%H:%M:%S)] $*" | tee -a "$SDIR/orchestrator.log" >&2; }

# manifest helper: init | upsert ID ATTEMPT k=v... | done ID | next ID | deviation TEXT | session PROFILE k=v... | action TEXT
mf() {
  python3 -I - "$MANIFEST" "$@" <<'PY'
import json, os, sys
path, cmd, *args = sys.argv[1:]
INT = {"exit_code", "attempt", "repeat", "server_lines_before", "server_lines_after", "ready_rc", "stop_rc"}
FLOAT = {"start_epoch", "end_epoch", "load1_before", "load1_after", "held_s", "boot_s", "ready_epoch", "stop_epoch", "start_epoch_server"}
JSON = {"result", "settings", "host"}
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
    d = load() or {"schema": 1, "runs": [], "deviations": [], "actions": [], "server_sessions": []}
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
elif cmd == "next":     # the next free attempt number of ID
    d = load() or {"runs": []}
    print(max([x["attempt"] for x in d["runs"] if x["id"] == args[0]] + [0]) + 1)
elif cmd == "deviation":
    d = load()
    if args[0] not in d["deviations"]:
        d["deviations"].append(args[0])
    save(d)
elif cmd == "action":
    d = load()
    d["actions"].append(args[0])
    save(d)
elif cmd == "session":  # upsert the LATEST server session of the profile (a new one when `new=1` is given)
    prof, *kvs = args
    d = load()
    new = any(kv == "new=1" for kv in kvs)
    s = None if new else next((x for x in reversed(d["server_sessions"]) if x["profile"] == prof), None)
    if s is None:
        s = {"profile": prof}
        d["server_sessions"].append(s)
    for kv in kvs:
        if kv == "new=1":
            continue
        k, v = kv.split("=", 1)
        s[k] = conv(k, v)
    save(d)
PY
}

# ---- state and cleanup
CHILD=""; SAMPLER=""; STOPPING=0; CUR_ID=""; CUR_ATT=""; FAKE_OWNED=0; ABORT_REASON=""; LASTRC=0; SERVER_PROFILE=""; SERVER_T0=""; DP_STOPPED=0
OUR_CONTAINERS=("$REPLAYNAME" "$SIMNAME" "$PROBENAME" "$CMPNAME")
cleanup() {
  STOPPING=1
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
  [ -z "$SAMPLER" ] || kill "$SAMPLER" 2>/dev/null
  if [ "$HAS_RUNS" = 1 ]; then
    local c
    for c in "${OUR_CONTAINERS[@]}"; do
      if docker inspect "$c" >/dev/null 2>&1; then docker stop -t 30 "$c" >/dev/null 2>&1; docker rm "$c" >/dev/null 2>&1; fi
    done
    [ -z "$CUR_ID" ] || mf upsert "$CUR_ID" "$CUR_ATT" status=interrupted "end_epoch=$(date +%s.%N)" reason="orchestrator stopped while the run was in flight" 2>/dev/null
    if [ -n "$SERVER_PROFILE" ]; then
      echo "[p3] cleanup: releasing the chip: stopping the TT server we started ($SERVER_PROFILE)" >&2
      server_stop "$SERVER_PROFILE" interrupted
    fi
    if [ "$FAKE_OWNED" = 1 ] && docker inspect "$FAKENAME" >/dev/null 2>&1; then docker stop -t 10 "$FAKENAME" >/dev/null 2>&1; docker rm "$FAKENAME" >/dev/null 2>&1; fi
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
host_gpu_apps() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1; }
other_stacks() { docker ps --filter 'name=^ttaw-aw-' --format '{{.Names}}' 2>/dev/null | paste -sd' ' -; }
tt_container() { if [ "$FAKE" = 1 ]; then echo "$FAKENAME"; else echo "tt-model-centerpoint-p150-$1"; fi; }
server_lines() { docker logs "$(tt_container "$1")" 2>&1 | wc -l; }

tt_health() {   # PROFILE -> 0 when the server answers /health with status ok, model centerpoint-p150 and /info with the variant
  local body info
  if [ "$FAKE" = 1 ]; then
    body="$(docker exec "$FAKENAME" python3 -I -c 'import sys, urllib.request as u; o = u.build_opener(u.ProxyHandler({})); sys.stdout.write(o.open("http://127.0.0.1:20000/health", timeout=5).read().decode() + "\n" + o.open("http://127.0.0.1:20000/info", timeout=5).read().decode())' 2>&1)" || return 1
  else
    body="$(curl -fsS -m 5 http://127.0.0.1:20000/health 2>&1; echo; curl -fsS -m 5 http://127.0.0.1:20000/info 2>&1)" || return 1
  fi
  [[ "$body" =~ \"status\"[[:space:]]*:[[:space:]]*\"ok\" ]] && [[ "$body" =~ centerpoint-p150 ]] && [[ "$body" =~ \"variant\"[[:space:]]*:[[:space:]]*\"$1\" ]]
}

start_fake() {
  local d="$SD"
  docker inspect "$FAKENAME" >/dev/null 2>&1 && { docker stop -t 10 "$FAKENAME" >/dev/null 2>&1; docker rm "$FAKENAME" >/dev/null 2>&1; }
  log "starting the FAKE CenterPoint server container $FAKENAME (rehearsal: no chip, no GPU)"
  TTAW_AW_QUIET=1 "$SD/run.sh" --no-gpu --detach --name "$FAKENAME" --ws "$WS_TT" -e ROS_LOG_DIR=/tmp/ros_log -v "$d:/ttaw_scripts:ro" -- \
    python3 -B /ttaw_scripts/test_p3_fake_cp_server.py --host 0.0.0.0 --port 20000 --variant base --delay-ms 20 --first-delay-ms 60 >/dev/null || return 1
  FAKE_OWNED=1
  local i; for i in $(seq 1 40); do tt_health base && return 0; sleep 0.5; done
  return 1
}

# ---- the TT server: started and stopped ONLY here, with ttserve.sh (which takes the chip flock itself: never wrapped in flock; stop = SIGTERM, never kill -9)
TTSERVE="$SD/../tt/ttserve.sh"
server_start() {   # PROFILE -> 0 healthy
  local p="$1" t0 t1 rc
  if [ "$FAKE" = 1 ]; then tt_health "$p" || start_fake || return 1; mf session "$p" new=1 "start_utc=$(date -u +%FT%TZ)" mode=fake >/dev/null; return 0; fi
  if [ "$USE_RUNNING" = 1 ]; then
    tt_health "$p" || { log "FAIL: --use-running-server but no healthy centerpoint $p server answers on 127.0.0.1:20000"; return 1; }
    mf session "$p" new=1 "start_utc=$(date -u +%FT%TZ)" mode=external >/dev/null; return 0
  fi
  log "== CHIP WINDOW OPENS (profile $p): ttserve.sh start centerpoint $p --wait $SERVER_WAIT --attach-net ttaw"
  mf session "$p" new=1 "start_utc=$(date -u +%FT%TZ)" mode=started >/dev/null
  t0="$(now)"; SERVER_T0="$t0"
  SERVER_PROFILE="$p"      # from here on the cleanup stops it, also when this script is interrupted DURING the boot or the start failed half-way (ttserve.sh stop waits for a boot to settle)
  "$TTSERVE" start centerpoint "$p" --wait "$SERVER_WAIT" --attach-net ttaw >"$SDIR/server/ttserve_start_$p.log" 2>&1; rc=$?
  t1="$(now)"
  mf session "$p" "ready_rc=$rc" "boot_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')" "ready_epoch=$t1" >/dev/null
  "$TTSERVE" status centerpoint "$p" >"$SDIR/server/ttserve_status_after_start_$p.txt" 2>&1
  if [ "$rc" != 0 ]; then log "FAIL: ttserve.sh start exited $rc (see $SDIR/server/ttserve_start_$p.log)"; return 1; fi
  if ! tt_health "$p"; then log "FAIL: the server does not answer /health + /info as centerpoint-p150 variant $p"; return 1; fi
  log "server $p ready after $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s"
  return 0
}
server_stop() {   # PROFILE [reason]
  local p="$1" why="${2:-done}" rc=0 t1
  [ -n "$SERVER_PROFILE" ] || return 0
  if [ "$FAKE" = 1 ] || [ "$USE_RUNNING" = 1 ]; then SERVER_PROFILE=""; return 0; fi
  docker logs --timestamps "$(tt_container "$p")" >"$SDIR/server/container_$p.log" 2>&1
  "$TTSERVE" stop centerpoint "$p" >"$SDIR/server/ttserve_stop_$p.log" 2>&1; rc=$?
  t1="$(now)"
  SERVER_PROFILE=""
  mf session "$p" "stop_rc=$rc" "stop_epoch=$t1" "stop_reason=$why" "held_s=$(python3 -I -c 'import json, sys
d = json.load(open(sys.argv[1])); s = [x for x in d["server_sessions"] if x["profile"] == sys.argv[2]][-1]
print(round(float(sys.argv[3]) - float(s.get("ready_epoch") or sys.argv[3]), 1))' "$MANIFEST" "$p" "$t1" 2>/dev/null || echo 0)" >/dev/null 2>&1
  log "== CHIP RELEASED (profile $p): ttserve.sh stop exited $rc ($SDIR/server/ttserve_stop_$p.log)"
  return "$rc"
}
release_dp() {    # --stop-dp-server: the owner's planner server holds the chip; only on request
  [ "$STOP_DP" = 1 ] && [ "$DP_STOPPED" = 0 ] && [ "$FAKE" = 0 ] && [ "$USE_RUNNING" = 0 ] || return 0
  if docker inspect tt-model-diffusion-planner-p150-default >/dev/null 2>&1; then
    log "--stop-dp-server: ttserve.sh stop diffusion-planner (the planner server holds the chip)"
    mf action "stopped the Diffusion Planner server (ttserve.sh stop diffusion-planner) at $(date -u +%FT%TZ) on request (--stop-dp-server)"
    "$TTSERVE" stop diffusion-planner >"$SDIR/server/ttserve_stop_diffusion_planner.log" 2>&1 || { log "FAIL: could not stop the planner server (see $SDIR/server/ttserve_stop_diffusion_planner.log)"; return 1; }
  fi
  DP_STOPPED=1
}

# ---- preflight
PF_ROWS=(); PF_FAIL=0
pf() {   # NAME STATUS(ok|warn|fail|skip|info) DETAIL
  PF_ROWS+=("$1|$2|$3")
  printf '  %-5s %-22s %s\n' "$2" "$1" "$3" | tee -a "$SDIR/preflight.txt" "$SDIR/orchestrator.log" >&2
  [ "$2" != fail ] || PF_FAIL=$((PF_FAIL + 1))
}
bag_clouds() {   # DIR -> number of clouds in the bag metadata (or empty)
  sed -n '/name: \/sensing\/lidar\/concatenated\/pointcloud$/,/message_count/p' "$1/metadata.yaml" 2>/dev/null | sed -n 's/.*message_count: *\([0-9]*\).*/\1/p' | head -1
}
do_preflight() {
  PF_ROWS=(); PF_FAIL=0
  : >"$SDIR/preflight.txt"
  log "preflight (session $SESSION, subcommands: $CMDS, backends: $BACKENDS, profiles: $PROFILES)"
  local dv; dv="$(docker --version 2>&1)"
  case "$dv" in *[Pp]odman*) pf docker fail "'docker' is the podman shim ($dv): run 'source scripts/env.sh' first" ;; *) pf docker ok "$dv" ;; esac
  local o; o="$(other_stacks)"
  if [ -z "$o" ]; then pf other_stacks ok "no other ttaw-aw-* container running"
  elif [ "$ALLOW_OTHER" = 1 ]; then pf other_stacks warn "running next to: $o (--allow-other-stacks: recorded deviation)"; mf deviation "ran next to the running container(s): $o (TTAW_SIM_ALLOW_OTHER_STACKS=1)"
  elif [ "$STOP_VIZ" = 1 ] && grep -qx 'ttaw-aw-viz' <<<"$(tr ' ' '\n' <<<"$o")" && [ "$(wc -w <<<"$o")" = 1 ]; then pf other_stacks warn "ttaw-aw-viz runs and will be stopped (--stop-viz)"
  else pf other_stacks fail "other ttaw-aw-* containers are running: $o (the owner's ttaw-aw-viz must be stopped: docker stop -t 30 ttaw-aw-viz, or pass --stop-viz)"; fi
  local c left=""; for c in "${OUR_CONTAINERS[@]}"; do docker inspect "$c" >/dev/null 2>&1 && left="$left $c"; done
  if [ -z "$left" ]; then pf leftovers ok "none of ${OUR_CONTAINERS[*]} exists"; else pf leftovers fail "leftover container(s):$left (remove them: docker stop/rm)"; fi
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
  pf rmem_max "$([ "$(cat /proc/sys/net/core/rmem_max 2>/dev/null || echo 0)" -ge 5242880 ] && echo ok || echo fail)" "net.core.rmem_max=$(cat /proc/sys/net/core/rmem_max 2>/dev/null) (>= 5242880 needed: the 760 KB top-lidar messages of the logging simulator and the recording)"
  pf cpu_governor info "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo 'unknown') (cpu0)"
  if python3 -c 'import numpy' 2>/dev/null; then pf numpy ok "available for phase3_report.py"; else pf numpy fail "python3 has no numpy: phase3_report.py cannot run"; fi
  local f; for f in replay_cp.sh replay_cp_inside.sh replay_cp.launch.xml compare_detections.py phase3_report.py run_logging_p3.sh p3_common.sh p3_param_check.py p3_logging_verdict.py cp_server_probe.py \
                    make_tt_cp_param.py monitor_sim_topics.py sim_common.sh run.sh; do
    [ -e "$SD/$f" ] || pf "script_$f" fail "$SD/$f missing"
  done
  [ "$PLAN_TT" = 0 ] || [ "$FAKE" = 0 ] || [ -e "$SD/test_p3_fake_cp_server.py" ] || pf script_fake fail "test_p3_fake_cp_server.py missing"
  # inputs
  local i inp n need=""
  for i in $INPUTS $TINY_INPUTS; do in_list "$i" "$need" || need="$need $i"; done
  for i in $need; do
    inp="$BAGS_DIR/$i"
    if [ -f "$inp/metadata.yaml" ]; then n="$(bag_clouds "$inp")"; pf "input_$i" ok "$inp: ${n:-?} clouds, $(du -sh "$inp" 2>/dev/null | cut -f1)"
    else pf "input_$i" fail "$inp/metadata.yaml missing (aw_sample_cloud: scripts/autoware/record_sample_cloud.sh; pandaset_*: scripts/autoware/pandaset_to_bag.py --seq 019|090 --out $BAGS_DIR/pandaset_019)"; fi
  done
  local lg=0; { [ -n "$LOGGING_PROFILES" ] && case " $CMDS " in *" logging "*|*" all "*) true ;; *) false ;; esac; } && lg=1
  if [ "$lg" = 1 ]; then
    [ -f "$AUTOWARE_DATA/recordings/bags/sample-rosbag/metadata.yaml" ] && pf sample_rosbag ok "$AUTOWARE_DATA/recordings/bags/sample-rosbag" || pf sample_rosbag fail "sample rosbag missing (scripts/data/fetch_autoware_samples.sh)"
    [ -f "$AUTOWARE_DATA/maps/sample-map-rosbag/lanelet2_map.osm" ] && pf sample_map ok "sample-map-rosbag" || pf sample_map fail "sample-map-rosbag missing"
  fi
  # model directories
  local p
  for p in $PROFILES; do
    local md="$AUTOWARE_DATA/ml_models/lidar_centerpoint/$p"
    if [ -f "$md/ml_package.param.yaml" ] && [ -f "$md/detection_class_remapper.param.yaml" ]; then pf "model_$p" ok "$md (parameter files present)"; else pf "model_$p" fail "$md lacks ml_package.param.yaml / detection_class_remapper.param.yaml"; fi
    if [ "$PLAN_TRT" = 1 ]; then
      if [ -f "$md/pts_voxel_encoder.onnx" ] && [ -f "$md/pts_backbone_neck_head.onnx" ]; then
        pf "onnx_$p" ok "ONNX present; engines: $(ls "$md"/*.engine 2>/dev/null | wc -l) cached (a missing engine is built at the first TensorRT start, about 30 s)"
      else pf "onnx_$p" fail "$md lacks the ONNX files (the TensorRT node needs them)"; fi
    fi
  done
  # workspaces: the TT build of the CenterPoint node, and the pristine baseline
  if [ "$PLAN_TT" = 1 ]; then
    if [ -d "$WS_TT/install/autoware_lidar_centerpoint" ]; then
      if command grep -rlaq 'request_timeout_ms' "$WS_TT/install/autoware_lidar_centerpoint/lib" 2>/dev/null; then pf ws_tt ok "$WS_TT: the installed CenterPoint binaries contain the tt parameter names"
      elif [ "$STANDIN" = 1 ]; then pf ws_tt warn "$WS_TT: the installed CenterPoint has no tt backend (the stand-in node is used)"
      else pf ws_tt fail "$WS_TT/install/autoware_lidar_centerpoint does not contain 'request_timeout_ms': the tt backend is not built (colcon build --packages-select autoware_lidar_centerpoint)"; fi
    else pf ws_tt fail "$WS_TT/install/autoware_lidar_centerpoint missing"; fi
  fi
  if [ "$PLAN_TRT" = 1 ]; then
    if [ -d "$WS_TRT/install/autoware_lidar_centerpoint" ]; then
      if command grep -rlaq 'request_timeout_ms' "$WS_TRT/install/autoware_lidar_centerpoint/lib" 2>/dev/null; then pf ws_trt fail "$WS_TRT is NOT the pristine baseline: its CenterPoint contains the tt backend"; else pf ws_trt ok "$WS_TRT: pristine CenterPoint (no tt parameter names)"; fi
    else pf ws_trt fail "$WS_TRT/install/autoware_lidar_centerpoint missing"; fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then pf gpu fail "nvidia-smi not found"
    else
      local apps; apps="$(host_gpu_apps)"
      if [ -z "$apps" ]; then pf gpu ok "no compute process on the GPU ($(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1))"
      else pf gpu fail "compute processes on the GPU: $(tr '\n' ';' <<<"$apps")"; fi
    fi
  else pf gpu skip "no tensorrt item planned"; fi
  # the chip
  if [ "$PLAN_TT" = 1 ]; then
    if [ "$FAKE" = 1 ]; then pf chip skip "FAKE server rehearsal: the chip is not touched"
    elif [ "$USE_RUNNING" = 1 ]; then tt_health "$(echo "$PROFILES" | cut -d' ' -f1)" && pf chip ok "--use-running-server: a healthy server answers on 127.0.0.1:20000" || pf chip fail "--use-running-server but nothing healthy answers on 127.0.0.1:20000"
    else
      local holders; holders="$(docker ps --format '{{.Names}}' 2>/dev/null | grep '^tt-model-' | paste -sd' ' -)"
      if [ -n "$holders" ] && [ "$STOP_DP" = 1 ] && [ "$holders" = tt-model-diffusion-planner-p150-default ]; then pf chip warn "the Diffusion Planner server runs and will be stopped before the first chip window (--stop-dp-server)"
      elif [ -n "$holders" ]; then pf chip fail "a tt-model container holds the chip: $holders (stop it with scripts/tt/ttserve.sh stop <model>, or pass --stop-dp-server for the planner server)"
      else
        local st rc=0
        st="$("$TTSERVE" preflight centerpoint "$(echo "$PROFILES" | cut -d' ' -f1)" 2>&1)" || rc=$?
        printf '%s\n' "$st" >"$SDIR/server/ttserve_preflight.txt"
        if [ "$rc" = 0 ]; then pf chip ok "ttserve.sh preflight centerpoint: ok (read-only; see server/ttserve_preflight.txt)"; else pf chip fail "ttserve.sh preflight centerpoint rc=$rc: $(tail -n 3 <<<"$st" | tr '\n' ' ' | cut -c1-240)"; fi
      fi
      docker network inspect ttaw >/dev/null 2>&1 && pf network_ttaw ok "docker network ttaw exists (ttserve.sh --attach-net ttaw)" || pf network_ttaw warn "docker network ttaw does not exist yet (run.sh creates it at the first container; ttserve.sh start refuses without it)"
    fi
  else pf chip skip "no tt item planned"; fi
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
gate() {   # BACKEND PROFILE -> 0 or sets ABORT_REASON
  local b="$1" p="$2" o
  o="$(other_stacks)"
  if [ -n "$o" ] && [ "$ALLOW_OTHER" = 0 ]; then ABORT_REASON="another ttaw-aw-* container appeared: $o"; return 1; fi
  if gt "$(load1)" "$LOAD_LIMIT" && [ "$FORCE" = 0 ] && [ "$IGNORE_LOAD" = 0 ]; then
    local t=0; while gt "$(load1)" "$LOAD_LIMIT" && [ "$t" -lt "$LOAD_WAIT" ]; do sleep 10; t=$((t + 10)); done
    gt "$(load1)" "$LOAD_LIMIT" && { ABORT_REASON="load average $(load1) above $LOAD_LIMIT before the run"; return 1; }
  fi
  if [ "$b" = tt ]; then tt_health "$p" || { ABORT_REASON="the TT server does not answer /health + /info as centerpoint-p150 variant $p"; return 1; }; fi
  if [ "$b" = tensorrt ]; then
    local apps; apps="$(host_gpu_apps)"
    [ -z "$apps" ] || { ABORT_REASON="compute processes on the GPU: $(tr '\n' ';' <<<"$apps")"; return 1; }
  fi
  return 0
}
wait_gone() {
  local t=0 c any
  while :; do
    any=0; for c in "${OUR_CONTAINERS[@]}"; do docker inspect "$c" >/dev/null 2>&1 && any=1; done
    [ "$any" = 1 ] || break
    if [ "$t" -ge 90 ]; then
      log "WARNING: one of ${OUR_CONTAINERS[*]} still present after 90 s: stopping and removing them (the names are ours)"
      docker stop -t 30 "${OUR_CONTAINERS[@]}" >/dev/null 2>&1; docker rm "${OUR_CONTAINERS[@]}" >/dev/null 2>&1; break
    fi
    sleep 3; t=$((t + 3))
  done
  [ "$SETTLE" = 0 ] || sleep "$SETTLE"
}
save_server_delta() {   # OUTDIR ID ATTEMPT BEFORE PROFILE
  local d="$1" id="$2" att="$3" l0="$4" p="$5" l1 all
  l1="$(server_lines "$p")"
  mkdir -p "$d"
  echo "container=$(tt_container "$p") before=$l0 after=$l1" >"$d/server_log_counts.txt"
  all="$(docker logs --timestamps "$(tt_container "$p")" 2>&1)"
  if [ "$l1" -ge "$l0" ]; then printf '%s\n' "$all" | sed -n "$((l0 + 1)),${l1}p" >"$d/server_log_delta.txt"
  else echo "server log shrank (rotated?) during the run; delta not available" >"$d/server_log_delta.txt"; fi
  SRV_L1="$l1"
}

# ---- one item (replay, logging, probe)
# What is a RESULT and what is INFRASTRUCTURE (hard rule 9: a failed or timed-out run is a result, a retry is for infrastructure failures only and is recorded):
#   result (bad_result, never retried): the run ran and its outcome is bad: replay rc 6 (nothing published) and rc 7 (the player failed or timed out after detections were
#   recorded), integrated run rc 1 (unhealthy), probe rc 4, a run TIMEOUT (124/137: it hung), and, for the TT backend, a node that died, never came up or runs the wrong backend
#   (replay_cp_inside.sh rc 4 / run_logging_p3.sh rc 2 WITH failed.sut=true in the meta file the script wrote before it exited: the system under test failed, which is exactly
#   what exit criterion (d) and the report have to see; phase3_report.py turns such a TT run into a FAIL cell).
#   infrastructure (infra_failed, retried once): the container did not start (replay_cp.sh rc 4 without that meta evidence), a refused preflight (rc 3), bad input or missing
#   files (rc 2), the recorder did not start (rc 5), the stack never became ready, any docker error; and a TensorRT node that did not come up (the baseline is not the system
#   under test: a GPU or engine-build problem is environmental; the retry is recorded in the manifest).
meta_failed() {   # META_JSON -> prints "sut|rc|reason" when the file records a failure of the container-side script, else nothing
  python3 -I - "$1" <<'PY' 2>/dev/null
import json, sys
try:
    f = json.load(open(sys.argv[1])).get("failed")
except (OSError, ValueError):
    f = None
if f:
    print("%s|%s|%s" % (1 if f.get("sut") is True else 0, f.get("rc"), str(f.get("reason") or "").replace("\n", " ")[:200]))
PY
}
classify() {   # KIND RC OUTD CONSOLE BACKEND -> C_STATUS C_REASON C_RESULT
  C_STATUS=infra_failed; C_REASON=""; C_RESULT=""
  local mf_line="" f_sut="" f_rc="" f_reason=""
  if [ "$STOPPING" = 1 ]; then C_STATUS=interrupted; C_REASON="orchestrator interrupted"; return; fi
  case "$2" in 124|137) C_STATUS=bad_result; C_REASON="run timeout (rc $2): the run did not finish within the limit; a result, not retried"; C_RESULT="$4"; return ;; esac
  case "$1" in
    rp) C_RESULT="$3/replay_meta.json"; mf_line="$(meta_failed "$C_RESULT")" ;;
    lg) C_RESULT="$3/run_meta.json"; mf_line="$(meta_failed "$C_RESULT")" ;;
    pr) C_RESULT="$3/probe.json" ;;
  esac
  if [ -n "$mf_line" ]; then IFS='|' read -r f_sut f_rc f_reason <<<"$mf_line"; fi
  case "$1" in
    rp)
        case "$2" in
          0) C_STATUS=ok; C_REASON="replay done" ;;
          6) C_STATUS=bad_result; C_REASON="the node recorded no detection list at all (a result: nothing was published)" ;;
          7) C_STATUS=bad_result; C_REASON="the input player failed or timed out after detections were recorded (a result, partial data; see play.log)" ;;
          *) if [ "$5" = tt ] && [ "$f_sut" = 1 ]; then C_STATUS=bad_result; C_REASON="the TT node failed (replay_cp_inside.sh rc ${f_rc:-$2}): $f_reason"
             else C_REASON="replay_cp.sh rc $2: $(tail -n 2 "$4" 2>/dev/null | tr '\n' ' ' | cut -c1-220)"; fi ;;
        esac ;;
    lg)
        # the run directory is below logging/ and named in the console: "run directory: <path>"
        case "$2" in
          0) C_STATUS=ok; C_REASON="healthy" ;;
          1) C_STATUS=bad_result; C_REASON="unhealthy or detections missing (see verdict.txt)" ;;
          *) if [ "$5" = tt ] && [ "$f_sut" = 1 ]; then C_STATUS=bad_result; C_REASON="the TT node failed in the stack (run_logging_p3.sh rc ${f_rc:-$2}): $f_reason"
             else C_REASON="run_logging_p3.sh rc $2: $(tail -n 2 "$4" 2>/dev/null | tr '\n' ' ' | cut -c1-220)"; fi ;;
        esac ;;
    pr)
        case "$2" in
          0) C_STATUS=ok; C_REASON="probe done" ;;
          4) C_STATUS=bad_result; C_REASON="no frame could be sent" ;;
          *) C_REASON="cp_server_probe.py rc $2: $(tail -n 2 "$4" 2>/dev/null | tr '\n' ' ' | cut -c1-220)" ;;
        esac ;;
  esac
}
run_attempt() {   # KIND BACKEND PROFILE INPUT REP ATTEMPT  -> C_STATUS; returns 2 when a gate refused
  local kind="$1" b="$2" p="$3" inp="$4" rep="$5" att="$6" id con t0 t1 lb la l0=0 rd="" label
  id="$(item_id "$kind" "$b" "$p" "$inp" "$rep")"
  wait_gone
  gate "$b" "$p" || return 2
  build_cmd "$kind" "$b" "$p" "$inp" "$rep"
  # an output directory left by an earlier attempt (or by a --force rerun) is kept under another name, never reused or overwritten
  if [ "$kind" != lg ] && [ -d "$OUTD" ] && [ -n "$(ls -A "$OUTD" 2>/dev/null)" ]; then mv "$OUTD" "$OUTD.prev.$(date +%s)" || return 2; fi
  mkdir -p "$OUTD"
  con="$SDIR/console/$(safe "$id").a$att.txt"
  label="$(item_label "$kind" "$b" "$p" "$inp" "$rep")"
  { echo "# $(date -u +%FT%TZ)  $id attempt $att"; echo "SIM_LOG_ROOT=$SDIR/logging TTAW_SIM_ALLOW_OTHER_STACKS=$ALLOW_OTHER ${CMD[*]}"; } >>"$SDIR/commands.txt"
  t0="$(now)"; lb="$(load1)"; CUR_ID="$id"; CUR_ATT="$att"
  mf upsert "$id" "$att" "kind=$kind" "backend=$b" "profile=$p" "input=$inp" "repeat=$rep" "label=$label" status=running "start_epoch=$t0" "start_utc=$(date -u +%FT%TZ)" "load1_before=$lb" \
     "gpu=$([ "$b" = tt ] && echo hidden || echo used)" "command=${CMD[*]}"
  if [ "$b" = tt ] && [ "$FAKE" = 0 ]; then { echo "--- before $(date -u +%T)"; host_gpu_apps; } >"$SDIR/server/gpu_apps_host_$(safe "$id").a$att.txt" 2>&1; fi
  [ "$b" != tt ] || l0="$(server_lines "$p")"
  log "RUN $id (attempt $att): ${CMD[*]}"
  run_child "$con" timeout -k 60 "$([ "$kind" = lg ] && echo "$LOGGING_TIMEOUT" || echo "$RUN_TIMEOUT")" env "SIM_LOG_ROOT=$SDIR/logging" "TTAW_SIM_ALLOW_OTHER_STACKS=$ALLOW_OTHER" TTAW_AW_QUIET=1 "${CMD[@]}"
  t1="$(now)"; la="$(load1)"; LASTRC=$RC
  if [ "$kind" = lg ]; then rd="$(sed -n 's/.*run directory: //p' "$con" | head -1)"; else rd="$OUTD"; fi
  classify "$kind" "$LASTRC" "${rd:-$OUTD}" "$con" "$b"
  local sl=""
  if [ "$b" = tt ]; then
    save_server_delta "${rd:-$OUTD}" "$id" "$att" "$l0" "$p"; sl="server_lines_before=$l0 server_lines_after=$SRV_L1"
    [ "$FAKE" = 1 ] || { echo "--- after $(date -u +%T)"; host_gpu_apps; } >>"$SDIR/server/gpu_apps_host_$(safe "$id").a$att.txt" 2>&1
  fi
  [ -z "$rd" ] || cp -f "$con" "$rd/console.txt" 2>/dev/null
  # shellcheck disable=SC2086
  mf upsert "$id" "$att" "status=$C_STATUS" "exit_code=$LASTRC" "end_epoch=$t1" "end_utc=$(date -u +%FT%TZ)" "load1_after=$la" "run_dir=${rd:-$OUTD}" "result_file=$C_RESULT" "reason=$C_REASON" $sl
  CUR_ID=""
  log "RESULT $id attempt $att: $C_STATUS (rc $LASTRC) $C_REASON"
  echo "RUN $id attempt=$att status=$C_STATUS exit=$LASTRC dir=${rd:-$OUTD}"
  return 0
}
run_item() {   # KIND BACKEND PROFILE INPUT REP ; shared retry logic. returns 0 result, 1 infra failure persisted, 2 abort (gate / interrupt)
  local id att max rc
  id="$(item_id "$@")"
  att="$(mf next "$id")"; max=$((att + INFRA_RETRIES))
  while [ "$att" -le "$max" ]; do
    run_attempt "$@" "$att"; rc=$?
    [ "$rc" != 2 ] || return 2
    case "$C_STATUS" in
      ok|bad_result) return 0 ;;
      interrupted) return 2 ;;
    esac
    log "$id attempt $att failed for infrastructure reasons ($C_REASON)"
    att=$((att + 1))
    [ "$att" -gt "$max" ] || log "retrying $id once (infrastructure failure only; the first attempt stays in the manifest)"
  done
  return 1
}
run_items() {   # reads plan lines from stdin; sets ITEMS_FAIL ITEMS_DONE; returns 0, 2 (some without result), 4 (gate), 6 (repeated infra failures), 143
  local k b p i r id infra_row=0 rc n=0
  ITEMS_FAIL=0; ITEMS_DONE=0
  while read -r k b p i r <&3; do
    [ -n "$k" ] || continue
    n=$((n + 1)); id="$(item_id "$k" "$b" "$p" "$i" "$r")"
    if [ "$FORCE" = 0 ] && mf done "$id"; then log "skip $id (result exists)"; ITEMS_DONE=$((ITEMS_DONE + 1)); continue; fi
    run_item "$k" "$b" "$p" "$i" "$r"; rc=$?
    if [ "$rc" = 2 ]; then [ "$STOPPING" = 1 ] && return 143; log "STAGE STOPPED: ${ABORT_REASON:-interrupted}"; return 4; fi
    if [ "$rc" = 1 ]; then ITEMS_FAIL=$((ITEMS_FAIL + 1)); infra_row=$((infra_row + 1)); else ITEMS_DONE=$((ITEMS_DONE + 1)); infra_row=0; fi
    if [ "$infra_row" -ge "$MAX_INFRA_FAIL" ]; then log "STAGE STOPPED: $infra_row runs in a row failed for infrastructure reasons"; return 6; fi
  done 3<&0
  log "items: $ITEMS_DONE of $n have a result, $ITEMS_FAIL without"
  [ "$ITEMS_FAIL" = 0 ] || return 2
  return 0
}

# ---- stages
want() { case " $CMDS " in *" $1 "*|*" all "*) return 0 ;; esac; return 1; }
stage_trt() {     # the TensorRT items first (GPU, no chip)
  local rc=0 pl=""
  [ "$PLAN_TRT" = 1 ] || return 0
  log "== STAGE TensorRT (GPU, no chip): replays $(want replay && echo yes || echo no), logging $(want logging && echo yes || echo no)"
  if want replay; then pl="$(plan_trt_replay)"; if [ -n "$pl" ]; then run_items <<<"$pl"; rc=$?; [ "$rc" = 0 ] || return "$rc"; fi; fi
  if want logging; then pl="$(plan_trt_logging)"; if [ -n "$pl" ]; then run_items <<<"$pl"; rc=$?; [ "$rc" = 0 ] || return "$rc"; fi; fi
  return 0
}
contract_check() {   # PROFILE -> 0 passed (warnings allowed) or done earlier with rc 0, 1 failed: cp_contract_check.sh right after the REAL server became ready, before any other client talks to it
  local p="$1" out="$SDIR/contract/$1" rc
  [ "$CONTRACT" = 1 ] && [ "$FAKE" = 0 ] && [ "$USE_RUNNING" = 0 ] || return 0
  if [ "$FORCE" = 0 ] && [ -f "$out/exit_code" ] && [ "$(cat "$out/exit_code")" = 0 ]; then log "contract check $p: passed in an earlier window of this session, not repeated"; return 0; fi
  mkdir -p "$out" "$SDIR/console"
  log "contract check (profile $p): cp_contract_check.sh --profile $p --bag $BAGS_DIR/pandaset_019 (before any other client talks to the server)"
  mf action "contract check (profile $p) started at $(date -u +%FT%TZ): cp_contract_check.sh --profile $p, results in $out"
  { echo "# $(date -u +%FT%TZ)  contract check $p"; echo "$SD/cp_contract_check.sh --profile $p --bag $BAGS_DIR/pandaset_019 --out $out/run_$(date +%H%M%S)"; } >>"$SDIR/commands.txt"
  run_child "$SDIR/console/contract_$p.txt" timeout -k 60 1200 env TTAW_AW_QUIET=1 "$SD/cp_contract_check.sh" --profile "$p" --bag "$BAGS_DIR/pandaset_019" --out "$out/run_$(date +%H%M%S)"
  rc=$RC
  echo "$rc" >"$out/exit_code"; cp -f "$SDIR/console/contract_$p.txt" "$out/console.txt" 2>/dev/null
  mf action "contract check (profile $p) finished at $(date -u +%FT%TZ) with exit code $rc"
  if [ "$rc" = 0 ]; then log "contract check $p: PASSED (exit 0)"; return 0; fi
  log "contract check $p: FAILED (exit $rc), see $out and $SDIR/console/contract_$p.txt"
  return 1
}
chip_session() {  # PROFILE  : one chip window: server start, probes, replays, logging, server stop
  local p="$1" rc=0 pl="" any=0 rc_all=0
  [ "$PLAN_TT" = 1 ] || return 0
  want replay && pl="$(plan_tt_replay "$p")" && [ -n "$pl" ] && any=1
  want logging && [ -n "$(plan_tt_logging "$p")" ] && any=1
  [ "$any" = 1 ] || return 0
  # everything of this window may already have a result (resume): do not open the chip window for nothing
  local k b pp i r id todo=0
  while read -r k b pp i r; do [ -n "$k" ] || continue; id="$(item_id "$k" "$b" "$pp" "$i" "$r")"; { [ "$FORCE" = 0 ] && mf done "$id"; } || todo=1; done < <({ want replay && plan_tt_probe "$p"; want replay && plan_tt_replay "$p"; want logging && plan_tt_logging "$p"; } 2>/dev/null)
  if [ "$todo" = 0 ]; then log "chip window $p: every item has a result, the server is not started"; return 0; fi
  release_dp || return 4
  server_start "$p" || { server_stop "$p" start_failed; return 5; }
  contract_check "$p" || { server_stop "$p" contract_check_failed; return 7; }
  if want replay; then pl="$(plan_tt_probe "$p")"; [ -z "$pl" ] || { run_items <<<"$pl"; rc=$?; [ "$rc" = 0 ] || rc_all=$rc; }; fi
  if [ "$rc_all" = 0 ] || [ "$rc_all" = 2 ]; then
    if want replay; then pl="$(plan_tt_replay "$p")"; [ -z "$pl" ] || { run_items <<<"$pl"; rc=$?; [ "$rc" = 0 ] || rc_all=$rc; }; fi
  fi
  if [ "$rc_all" = 0 ] || [ "$rc_all" = 2 ]; then
    if want logging; then pl="$(plan_tt_logging "$p")"; [ -z "$pl" ] || { run_items <<<"$pl"; rc=$?; [ "$rc" = 0 ] || rc_all=$rc; }; fi
  fi
  server_stop "$p" done
  return "$rc_all"
}
stage_compare_report() {
  log "report: python3 $SD/phase3_report.py $SDIR --compare"
  python3 "$SD/phase3_report.py" "$SDIR" --compare --compare-name "$CMPNAME" >"$SDIR/report.console.txt" 2>&1 || { tail -8 "$SDIR/report.console.txt" >&2; log "report FAILED, see $SDIR/report.console.txt"; return 1; }
  log "report written: $SDIR/report.md and report.json"
}

# ---- main
RC_ALL=0; PF_DONE=0
if [ "$HAS_RUNS" = 1 ]; then
  { echo "# $(date -u +%FT%TZ) phase3_matrix.sh ${ORIG_ARGS[*]}"; echo "# frozen scripts: $SD (from $REPO/scripts)"; } >>"$SDIR/commands.txt"
  mf init "session=$SESSION" "created_utc=$(date -u +%FT%TZ)" "frozen_scripts=$SD" "source_repo=$REPO" "bags_dir=$BAGS_DIR" "name_prefix=$PFX" "fake_server=$([ "$FAKE" = 1 ] && echo true || echo false)" \
          "settings={\"backends\":\"$BACKENDS\",\"profiles\":\"$PROFILES\",\"inputs\":\"$INPUTS\",\"tiny_inputs\":\"$TINY_INPUTS\",\"logging_profiles\":\"$LOGGING_PROFILES\",\"trt_repeats\":$TRT_REPEATS,\"tt_repeats\":$TT_REPEATS,\"probe_n\":$PROBE_N,\"load_limit\":$LOAD_LIMIT,\"run_timeout_s\":$RUN_TIMEOUT,\"logging_timeout_s\":$LOGGING_TIMEOUT}" \
          "host={\"hostname\":\"$(hostname)\",\"kernel\":\"$(uname -r)\",\"cpus\":$(nproc),\"git_head\":\"$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)\"}"
  [ "$FAKE" = 0 ] || mf deviation "the TT server was the FAKE server container $FAKENAME (rehearsal), not the chip; the node was $([ "$STANDIN" = 1 ] && echo 'the STAND-IN node' || echo 'the real node')"
  ( while :; do echo "$(now) $(cut -d' ' -f1-4 /proc/loadavg)"; sleep 5; done ) >>"$SDIR/loadavg.txt" 2>/dev/null &
  SAMPLER=$!
  log "session $SESSION: subcommands $CMDS; session dir $SDIR; scripts from $SD"
fi
for st in $CMDS; do
  case "$st" in
    preflight) do_preflight || { RC_ALL=5; break; }; PF_DONE=1 ;;
    replay|logging|all)
      if [ "$NO_PREFLIGHT" = 0 ] && [ "$PF_DONE" = 0 ]; then do_preflight || { RC_ALL=5; break; }; PF_DONE=1; fi
      if [ "$STOP_VIZ" = 1 ] && docker inspect ttaw-aw-viz >/dev/null 2>&1; then
        log "--stop-viz: docker stop -t 30 ttaw-aw-viz (the owner's RViz stack; it competes for the host CPU)"
        mf action "stopped the owner's container ttaw-aw-viz at $(date -u +%FT%TZ) on request (--stop-viz)"
        docker stop -t 30 ttaw-aw-viz >/dev/null 2>&1 || { log "FAIL: could not stop ttaw-aw-viz"; RC_ALL=4; break; }
      fi
      [ "$FAKE" = 0 ] || tt_health base || start_fake || { log "fake server did not start"; RC_ALL=5; break; }
      stage_trt; rc=$?
      stop_all=0
      if [ "$rc" != 0 ]; then RC_ALL=$rc; [ "$rc" = 2 ] || stop_all=1; fi
      if [ "$stop_all" = 0 ]; then
        for p in $PROFILES; do
          chip_session "$p"; rc=$?
          if [ "$rc" != 0 ]; then RC_ALL=$rc; [ "$rc" = 2 ] || { stop_all=1; break; }; fi
        done
      fi
      if [ "$RESTART_DP" = 1 ] && [ "$DP_STOPPED" = 1 ] && [ "$STOPPING" = 0 ]; then
        log "--restart-dp-server: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"
        mf action "restarted the Diffusion Planner server at $(date -u +%FT%TZ) on request (--restart-dp-server)"
        "$TTSERVE" start diffusion-planner --wait 1500 --attach-net ttaw >"$SDIR/server/ttserve_start_diffusion_planner.log" 2>&1 || log "WARNING: the planner server did not come back (see $SDIR/server/ttserve_start_diffusion_planner.log); start it by hand"
      elif [ "$DP_STOPPED" = 1 ]; then log "NOTE: the Diffusion Planner server was stopped by this session and is NOT restarted: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"; fi
      # the report of `all` is written whatever happened (a partial session is reported as INCOMPLETE / FAIL), but not after an interrupt
      if [ "$st" = all ] && [ "$STOPPING" = 0 ]; then stage_compare_report || { [ "$RC_ALL" != 0 ] || RC_ALL=1; }; fi
      [ "$stop_all" = 0 ] || break ;;
    report) stage_compare_report || { [ "$RC_ALL" != 0 ] || RC_ALL=1; } ;;
  esac
done
if [ "$HAS_RUNS" = 1 ]; then
  python3 -I - "$MANIFEST" <<'PY' >&2
import json, sys
d = json.load(open(sys.argv[1]))
print("== manifest: %d run record(s)" % len(d["runs"]))
for r in d["runs"]:
    print("  %-44s a%d %-12s exit=%s %s" % (r["id"], r["attempt"], r.get("status"), r.get("exit_code"), (r.get("reason") or "")[:80]))
for s in d.get("server_sessions", []):
    print("  server session %-5s mode %-8s boot %ss held %ss stop rc %s" % (s["profile"], s.get("mode"), s.get("boot_s"), s.get("held_s"), s.get("stop_rc")))
for k in ("actions", "deviations"):
    if d.get(k):
        print("== %s recorded:" % k)
        for x in d[k]:
            print("  -", x)
PY
fi
exit "$RC_ALL"
