#!/usr/bin/env bash
# phase3b_matrix.sh - orchestrator of the Phase 3b YOLOX chip window: TensorRT versus the TT backend, per camera cell (mirror of phase3_matrix.sh, leaner: one module, standalone replays only).
#
# WHAT IT RUNS (one Autoware container at a time, names <prefix>-*), in this ORDER (subcommand `all`):
#   1. ALL TensorRT WORK FIRST (GPU, no chip): the stock node on the camera bag of every cell, r1 and, on the GATED cells, r2 (TensorRT int8 is deterministic: r2 only proves it, the noise
#      floor of the comparison is the fp32 reference, see phase3b_report.py)
#          replay_yolox.sh <bag> --backend tensorrt --out <session>/replay/<cell>__trt_r1
#   2. THE fp32 CPU REFERENCE (no chip, no GPU, no device): ref_yolox_cpu.py in the TT image on the frames of every cell (clip6 numerics: the FLOOR and the c5 sanity baseline) and once
#      (relu numerics, the first gated cell) as the negative control
#   3. THEN THE TT WORK in ONE clearly separated CHIP WINDOW: [stop the owner's RViz and Diffusion Planner server, only with --stop-viz / --stop-dp-server] -> `ttserve.sh start yolox --wait 1500
#      --attach-net ttaw` (a cold boot, card: 222 s) -> yolox_contract_check.sh (the FIRST client of the server: health, /info, the shipped sample against the stored reference, the node's
#      request, JPEG versus .npy, the error contract, first request, idle round trips; then the real node on the first cell against the real server) -> `ttserve.sh smoke yolox -n 1` (warm-up)
#      -> per cell, gated cells first: the LOSSLESS pass (tt.image_format npy, --rate 0.2, deadline 500 ms; a second run on the gated cells = TT repeatability) and the JPEG pass (q95, 10 Hz,
#      deadline 100 ms) -> `ttserve.sh stop yolox` (SIGTERM; also on an interrupt: the chip is released)
#          replay_yolox.sh <bag> --backend tt --tt-image-format npy|jpeg --param-ref <the cell's TensorRT replay> --out <session>/replay/<cell>__tt_<pass>_<k>
#   4. report: replay_yolox.sh --compare per cell (compare_yolox.py), then phase3b_report.py -> report.md / report.json with the PRE-REGISTERED criteria (written in phase3b_report.py before
#      any TT data existed; they are OURS).
#   Every TT run is GPU-hidden evidence: --no-gpu container, no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty, provenance and host compute-app samples (replay_yolox.sh).
#   THE CHIP IS TOUCHED ONLY IN STEP 3 and only by ttserve.sh; --fake-server never touches it (a fake server container instead), --dry-run starts nothing.
#
# SUBCOMMANDS   preflight | replay | report | all (= preflight, replay, report)
#   preflight  checks only (replay / all run it first unless --no-preflight). Never starts anything, never touches the chip except `ttserve.sh preflight yolox` (read-only) for a real window
#   replay     steps 1 to 3 (and the per-cell comparisons that need only finished runs are NOT made here: `report` does them)
#   report     the comparisons and the report only (no containers except the compare containers; no chip, no GPU)
#
# FROZEN COPY  The first thing it does is to copy scripts/ to $TTAW_HOME/tmp/frozen_p3b_<session>/scripts and to re-run ITSELF from that copy (replay_yolox.sh, compare_yolox.py,
#   the report, ttserve.sh are the frozen ones; bash reads scripts lazily and /ttaw_scripts is a bind mount). A resumed session reuses its frozen copy (--refreeze: a new one).
# SESSION  $TTAW_HOME/logs/phase3b/<session>/ : runs.jsonl (every run: id, cell, role, kind, status ok|bad_result|infra_failed|interrupted, attempt, rc, reason, start/end, dir), manifest.json
#   (made from it), deviations.txt, preflight.txt, commands.txt, loadavg.txt, orchestrator.log, replay/<cell>__<role>/, ref/<cell>/<numerics>/, compare/<cell>/, contract/, server/, report.md, report.json.
# RESUMABLE  A run whose result exists (ok, or bad_result = it ran and the result is bad) is skipped when the stage is run again with --resume --session NAME, unless --force. Only a run that
#   failed for INFRASTRUCTURE reasons is retried once (a recorded second attempt) and again by the next invocation. Two infrastructure failures in a row stop the stage (exit 6).
#
# USAGE  scripts/autoware/phase3b_matrix.sh [options] SUBCOMMAND...
#   --session NAME         default p3b_<UTC>               --resume   continue that session            --force   run completed items again AND accept a host load above the limit
#   --dry-run              print the plan and the commands, start nothing, write nothing            --no-preflight     --refreeze
#   --cells "p019_front p090_front ..."   default: p019_front p090_front p019_front_left p019_front_right p090_front_left p090_front_right (the first two are GATED, the rest reported)
#   --bags-dir DIR         default $TTAW_HOME/data/bags (bags named pandaset_<seq>_yolox_<camera>)
#   --no-trt   --no-ref    skip step 1 / step 2 (their runs must exist already in the session, e.g. a resumed one)
#   --lossless-rate R (0.2)  --lossless-timeout-ms N (500)  --warmup N (2: warm-up requests before every TT node starts)
#   --jpeg-timeout-ms N    deadline of the gated JPEG pass. Default 100, BUT without this option the orchestrator applies the first condition of the frozen deadline rule (docs/phase3/yolox-design.md 6.6,
#                          phase3b_report.py) itself, right after the contract check and before any replay: an idle round trip p99 above 80 ms makes it 150 (a recorded deviation line and a log line).
#                          The pass at that deadline is THE gated JPEG pass; a pass that then still shows timeout lines FAILS a2 as it is (the report's rule line may say 150: a second session with
#                          --jpeg-timeout-ms 150 is reported next to the first, it does not replace it; docs/phase3/yolox-backend.md section 9). Passing the option fixes the deadline: no rule applied.
#   --run-timeout S (900)  --settle S (5)  --load-limit L (3.0)  --load-wait S (0)  --min-disk-gb G (20)  --infra-retries N (1)  --max-infra-failures N (2)  --ref-threads N (8)
#   --server-wait S (1500) ttserve.sh start --wait        --use-running-server  do not start/stop the TT server: one is running (checked, never stopped)
#   --stop-viz             docker stop -t 30 ttaw-aw-viz (the owner's RViz stack) before the chip window: recorded, never done without the flag
#   --stop-dp-server       ttserve.sh stop diffusion-planner before the chip window (the planner server holds the chip): recorded, never done without the flag
#   --restart-dp-server    after the chip window: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw
#   --allow-other-stacks   start next to other ttaw-aw-* containers (the owner's RViz): a recorded deviation; the host CPU is shared and the rate figures are then not a benchmark
#   --name-prefix P        container prefix (default ttaw-p3b): <P>-replay, <P>-compare, <P>-ref, <P>-fake
#   --fake-server stub|stdlib   REHEARSAL: the TT server is a fake container (the real server app with the StubModel, or the stdlib fake): no chip, no ttserve.sh. The TT side of the report is then
#                          not a TT result: the manifest says so
#
# TEST HOOKS (environment, for testing the control flow of the chip window WITHOUT the chip; never needed in a real window)
#   TTAW_P3B_TTSERVE=<a fake ttserve.sh>   used instead of scripts/tt/ttserve.sh (it must refuse every model but yolox, so that a bug cannot stop the owner's planner server)
#   TTAW_P3B_HOST_URL=http://127.0.0.1:<port>   where the HOST sees the server (default http://127.0.0.1:20000)      TTAW_P3B_CONTRACT_FAKE=1   the contract check treats the server as a fake
#   The path of the ttserve.sh in use is the second line of orchestrator.log.
# EXAMPLES  (the chip window: the owner's stacks stopped by the lead, or pass --stop-viz --stop-dp-server --restart-dp-server)
#   scripts/autoware/phase3b_matrix.sh --session p3b_w1 preflight
#   scripts/autoware/phase3b_matrix.sh --session p3b_w1 --stop-viz --stop-dp-server --restart-dp-server all
#   scripts/autoware/phase3b_matrix.sh --session p3b_w1 --resume all          (continue: items with a result are skipped)
#   scripts/autoware/phase3b_matrix.sh --session p3b_rehearsal --fake-server stub --allow-other-stacks --cells "p019_front" all     (the chip-free rehearsal)
# EXIT  0 every planned item has a result; 1 usage; 2 some item without a result (infrastructure); 4 a gate refused (load, GPU, server, other stack); 5 preflight failed; 6 stage stopped after
#   repeated infrastructure failures; 7 the contract check failed (chip window stopped, server stopped); 130/143 interrupted (our containers removed, a TT server we started is stopped, then
#   the Diffusion Planner server is restarted if --stop-dp-server and --restart-dp-server were given, and the NOTE lines for what is not restarted are printed: the same as on a normal end).
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SELF/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "phase3b_matrix.sh: $*" >&2; exit 1; }

CMDS=""; SESSION=""; RESUME=0; FORCE=0; REFREEZE=0; DRYRUN=0; NO_PREFLIGHT=0
CELLS="p019_front p090_front p019_front_left p019_front_right p090_front_left p090_front_right"; BAGS_DIR="$TTAW_HOME/data/bags"; DO_TRT=1; DO_REF=1
LOSSLESS_RATE=0.2; LOSSLESS_TIMEOUT=500; JPEG_TIMEOUT=100; JPEG_TIMEOUT_SET=0; WARMUP=2
RUN_TIMEOUT=900; SETTLE=5; LOAD_LIMIT=3.0; LOAD_WAIT=0; MIN_DISK_GB=20; INFRA_RETRIES=1; MAX_INFRA_FAIL=2; REF_THREADS=8
SERVER_WAIT=1500; USE_RUNNING=0; STOP_VIZ=0; STOP_DP=0; RESTART_DP=0; ALLOW_OTHER=0; PFX=ttaw-p3b; FAKE=""
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    preflight|replay|report|all) CMDS="$CMDS $1"; shift ;;
    --session) SESSION="${2:?}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --force) FORCE=1; shift ;;
    --refreeze) REFREEZE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --no-preflight) NO_PREFLIGHT=1; shift ;;
    --cells) CELLS="${2?}"; shift 2 ;;
    --bags-dir) BAGS_DIR="${2:?}"; shift 2 ;;
    --no-trt) DO_TRT=0; shift ;;
    --no-ref) DO_REF=0; shift ;;
    --lossless-rate) LOSSLESS_RATE="${2:?}"; shift 2 ;;
    --lossless-timeout-ms) LOSSLESS_TIMEOUT="${2:?}"; shift 2 ;;
    --jpeg-timeout-ms) JPEG_TIMEOUT="${2:?}"; JPEG_TIMEOUT_SET=1; shift 2 ;;
    --warmup) WARMUP="${2:?}"; shift 2 ;;
    --run-timeout) RUN_TIMEOUT="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --load-limit) LOAD_LIMIT="${2:?}"; shift 2 ;;
    --load-wait) LOAD_WAIT="${2:?}"; shift 2 ;;
    --min-disk-gb) MIN_DISK_GB="${2:?}"; shift 2 ;;
    --infra-retries) INFRA_RETRIES="${2:?}"; shift 2 ;;
    --max-infra-failures) MAX_INFRA_FAIL="${2:?}"; shift 2 ;;
    --ref-threads) REF_THREADS="${2:?}"; shift 2 ;;
    --server-wait) SERVER_WAIT="${2:?}"; shift 2 ;;
    --use-running-server) USE_RUNNING=1; shift ;;
    --stop-viz) STOP_VIZ=1; shift ;;
    --stop-dp-server) STOP_DP=1; shift ;;
    --restart-dp-server) RESTART_DP=1; shift ;;
    --allow-other-stacks) ALLOW_OTHER=1; shift ;;
    --name-prefix) PFX="${2:?}"; shift 2 ;;
    --fake-server) FAKE="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option or subcommand '$1'" ;;
  esac
done
[ -n "$CMDS" ] || { usage >&2; die "name at least one subcommand: preflight replay report all"; }
for c in $CELLS; do [[ "$c" =~ ^p(019|090)_front(_left|_right)?$ ]] || die "cell '$c' must look like p019_front, p090_front_left, ... (a PandaSet sequence and a camera)"; done
[[ "$PFX" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$PFX" =~ ^ttaw-aw ]] || die "--name-prefix must match ^ttaw-... and must not start with ttaw-aw"
case "$FAKE" in ""|stub|stdlib) ;; *) die "--fake-server stub|stdlib" ;; esac
[ -z "$FAKE" ] || [ "$USE_RUNNING" = 0 ] || die "--fake-server and --use-running-server exclude each other"
for n in "$WARMUP" "$RUN_TIMEOUT" "$SETTLE" "$LOSSLESS_TIMEOUT" "$JPEG_TIMEOUT" "$REF_THREADS"; do [[ "$n" =~ ^[0-9]+$ ]] || die "numbers (timeouts, settle, warm-up, threads) must be non-negative integers"; done
ORDERED=""; for s in preflight replay report all; do case " $CMDS " in *" $s "*) ORDERED="$ORDERED $s" ;; esac; done
CMDS="${ORDERED# }"; case " $CMDS " in *" all "*) CMDS="all" ;; esac
has_cmd() { case " $CMDS " in *" $1 "*|*" all "*) return 0 ;; esac; return 1; }
GATED_CELLS="p019_front p090_front"
is_gated() { case " $GATED_CELLS " in *" $1 "*) return 0 ;; esac; return 1; }
FIRST_GATED=""; for c in $CELLS; do is_gated "$c" && { FIRST_GATED="$c"; break; }; done
bag_of() { local seq="${1:1:3}" cam="${1#p???_}"; echo "$BAGS_DIR/pandaset_${seq}_yolox_${cam}"; }
now() { date +%s.%N; }
log() { echo "[p3b $(date -u +%H:%M:%S)] $*" | tee -a "${SDIR:-/dev/null}/orchestrator.log" >&2; }

# ---------------------------------------------------------------------------------------------------------------------------------------- the plan (also for --dry-run)
TTURL="http://tt-model-yolox-p150-clip6:20000"; [ -z "$FAKE" ] || TTURL="http://$PFX-fake:20000"
plan() {
  echo "# plan (nothing is started by --dry-run)"
  echo "session: ${SESSION:-p3b_<UTC>}   cells: $CELLS   gated: $GATED_CELLS   fake server: ${FAKE:-no (the real chip window)}   TT url: $TTURL"
  if [ "$DO_TRT" = 1 ]; then for c in $CELLS; do echo "1. TensorRT   $c: replay_yolox.sh $(bag_of "$c") --backend tensorrt --out <session>/replay/${c}__trt_r1$(is_gated "$c" && echo "   and ${c}__trt_r2")"; done; fi
  if [ "$DO_REF" = 1 ]; then for c in $CELLS; do echo "2. fp32 ref   $c: docker run tt-model/yolox-p150:a4a43cce1dfa ref_yolox_cpu.py --numerics clip6$([ "$c" = "$FIRST_GATED" ] && echo " and relu (negative control)")  (no --device)"; done; fi
  if [ -z "$FAKE" ]; then
    echo "3. CHIP WINDOW: $([ "$STOP_VIZ" = 1 ] && echo "docker stop ttaw-aw-viz; ")$([ "$STOP_DP" = 1 ] && echo "ttserve.sh stop diffusion-planner; ")$([ "$USE_RUNNING" = 1 ] && echo "(use the running server)" || echo "ttserve.sh start yolox --wait $SERVER_WAIT --attach-net ttaw")"
  else echo "3. REHEARSAL server: a fake container $PFX-fake ($FAKE), no chip"; fi
  echo "   yolox_contract_check.sh --server $TTURL$([ -z "$FAKE" ] || echo " --fake")  ->  $([ -z "$FAKE" ] && echo "ttserve.sh smoke yolox -n 1")"
  for c in $CELLS; do
    echo "   $c: replay_yolox.sh --backend tt --tt-image-format npy --rate $LOSSLESS_RATE --tt-timeout-ms $LOSSLESS_TIMEOUT --warmup $WARMUP   (lossless_1$(is_gated "$c" && echo ", lossless_2"))"
    echo "   $c: replay_yolox.sh --backend tt --tt-image-format jpeg --tt-timeout-ms $JPEG_TIMEOUT$([ "$JPEG_TIMEOUT_SET" = 1 ] || echo " (150 when the contract check's idle p99 is above 80 ms)") --warmup $WARMUP   (jpeg_1, 10 Hz)"
  done
  [ -z "$FAKE" ] && echo "   $([ "$USE_RUNNING" = 1 ] || echo "ttserve.sh stop yolox")"
  echo "4. report: replay_yolox.sh --compare per cell (pairs: trt_r2:trt_r1 noise, ref_clip6:trt_r1 floor, tt_lossless_1:trt_r1 cross, tt_lossless_1:ref_clip6, tt_lossless_2:tt_lossless_1, ref_relu:trt_r1, tt_jpeg_1:trt_r1, tt_jpeg_1:tt_lossless_1) then phase3b_report.py"
}
if [ "$DRYRUN" = 1 ]; then plan; exit 0; fi

# ---------------------------------------------------------------------------------------------------------------------------------------- session, frozen copy
[ -n "$SESSION" ] || SESSION="p3b_$(date -u +%Y%m%dT%H%M%SZ)"
[[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--session must be a plain name"
SDIR="$TTAW_HOME/logs/phase3b/$SESSION"
if [ -d "$SDIR" ] && [ "$RESUME" = 0 ] && [ -e "$SDIR/runs.jsonl" ]; then die "$SDIR holds runs already: continue it with --resume (or pick another --session)"; fi
if [ "$RESUME" = 1 ] && [ ! -d "$SDIR" ]; then die "--resume but $SDIR does not exist"; fi
FROZEN="$TTAW_HOME/tmp/frozen_p3b_$SESSION"
if [ "${TTAW_P3B_FROZEN:-0}" != 1 ]; then
  mkdir -p "$TTAW_HOME/tmp" "$SDIR"
  if [ "$REFREEZE" = 1 ] && [ -d "$FROZEN" ]; then mv "$FROZEN" "$FROZEN.old.$(date -u +%s)"; fi
  if [ ! -d "$FROZEN/scripts" ]; then
    mkdir -p "$FROZEN" && cp -a "$SELF/.." "$FROZEN/scripts" && find "$FROZEN/scripts" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
    (cd "$FROZEN/scripts" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1) >"$FROZEN/scripts.tree.sha256"
    echo "frozen copy $FROZEN/scripts taken $(date -u +%FT%TZ) from $SELF (tree sha256 $(cat "$FROZEN/scripts.tree.sha256"))" >>"$SDIR/orchestrator.log"
  fi
  exec env TTAW_P3B_FROZEN=1 bash "$FROZEN/scripts/autoware/phase3b_matrix.sh" "${ORIG_ARGS[@]}"
fi
SD="$SELF"
mkdir -p "$SDIR"/{replay,ref,compare,contract,server,console}
echo "$(date -u +%FT%TZ) ${ORIG_ARGS[*]}" >>"$SDIR/commands.txt"
echo "$(date -u +%FT%TZ) ttserve.sh in use: ${TTAW_P3B_TTSERVE:-$SD/../tt/ttserve.sh}" >>"$SDIR/orchestrator.log"
RUNS="$SDIR/runs.jsonl"; DEVS="$SDIR/deviations.txt"; touch "$RUNS" "$DEVS"
export TTAW_AW_QUIET=1
[ "$ALLOW_OTHER" = 0 ] || export TTAW_SIM_ALLOW_OTHER_STACKS=1
devi() { grep -qxF -- "$1" "$DEVS" 2>/dev/null || echo "$1" >>"$DEVS"; }
[ -z "$FAKE" ] || devi "REHEARSAL: the TT server is a fake ($FAKE), no chip was used; the TT side of this session is NOT a TT result"
[ "$ALLOW_OTHER" = 0 ] || devi "started next to other ttaw-aw-* containers ($(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)): the host CPU is shared, the rate and latency figures are not a benchmark"

# ---------------------------------------------------------------------------------------------------------------------------------------- bookkeeping
record() {   # ID CELL ROLE KIND STATUS ATTEMPT RC DIR REASON
  python3 -I -c 'import json, sys, time
i, cell, role, kind, status, att, rc, d, why = sys.argv[1:10]
print(json.dumps({"id": i, "cell": cell, "role": role, "kind": kind, "status": status, "attempt": int(att), "rc": int(rc), "dir": d, "reason": why, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))' "$@" >>"$RUNS"
}
have_result() {   # ID -> 0 when the last record of the run is ok or bad_result
  python3 -I -c 'import json, sys
last = None
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["id"] == sys.argv[2]:
        last = r
sys.exit(0 if last and last["status"] in ("ok", "bad_result") else 1)' "$RUNS" "$1"
}
attempts() { python3 -I -c 'import json, sys
print(sum(1 for line in open(sys.argv[1]) if json.loads(line)["id"] == sys.argv[2]))' "$RUNS" "$1"; }
finalize_manifest() {
  python3 -I - "$RUNS" "$DEVS" "$SDIR" "$SESSION" "${FAKE:-}" <<'PY'
import json, sys
runs_p, devs_p, sdir, session, fake = sys.argv[1:6]
last = {}
for line in open(runs_p):
    r = json.loads(line)
    last[r["id"]] = r
man = {"session": session, "fake_server": fake or None, "runs": list(last.values()), "deviations": [l.strip() for l in open(devs_p) if l.strip()]}
json.dump(man, open(sdir + "/manifest.json", "w"), indent=1)
print("manifest.json: %d runs" % len(last))
PY
}
classify() {   # RC META_JSON_PATH -> prints ok | bad_result | infra_failed
  python3 -I -c 'import json, sys
rc = int(sys.argv[1])
try:
    m = json.load(open(sys.argv[2]))
except (OSError, ValueError):
    m = None
if m and m.get("failed", {}).get("sut"):
    print("bad_result")          # the NODE failed (died, never came up, wrong backend): a result, see replay_yolox_inside.sh
elif rc == 0:
    print("ok")
elif rc in (6, 7):
    print("bad_result")          # nothing recorded / the player timed out: the run happened and the result is bad
else:
    print("infra_failed")' "$1" "$2"
}
CUR_ID=""; CUR_CELL=""; CUR_ROLE=""; CUR_KIND=""; CUR_ATT=0; CUR_OUT=""
CUR_CONTAINERS=(); SERVER_UP=0; DP_STOPPED=0; VIZ_STOPPED=0; FAKE_OWNED=0; STOPPING=0; CHILD=""; INFRA_STREAK=0; HAS_RUNS=0; OWNER_RESTORED=0
# What this session stopped for the chip window goes back, ON EVERY EXIT PATH (the normal end, a failed stage, an interrupt): after the yolox server has released the chip, the
# Diffusion Planner server is restarted when --restart-dp-server was given, and the NOTE lines say what the owner has to do for whatever is not restarted (RViz never is).
# Idempotent: the main flow calls it and so does cleanup(). (A first version only restarted on the normal path: a ctrl-c or SIGTERM left the planner server down without a word.)
restore_owner() {
  [ "$OWNER_RESTORED" = 0 ] || return 0
  OWNER_RESTORED=1
  if [ "$DP_STOPPED" = 1 ]; then
    if [ "$RESTART_DP" = 1 ] && [ "$SERVER_UP" = 1 ]; then
      log "WARNING: the yolox server is still marked up (the chip may be held): the Diffusion Planner server is NOT restarted; scripts/tt/ttserve.sh stop yolox, then start diffusion-planner --wait 1500 --attach-net ttaw"
    elif [ "$RESTART_DP" = 1 ]; then
      log "--restart-dp-server: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"
      mkdir -p "$SDIR/server" 2>/dev/null
      "$TTSERVE" start diffusion-planner --wait 1500 --attach-net ttaw >"$SDIR/server/ttserve_start_diffusion_planner.log" 2>&1 || log "WARNING: the planner server did not come back; start it by hand: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"
    else
      log "NOTE: the Diffusion Planner server was stopped by this session and is NOT restarted: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"
    fi
  fi
  if [ "$VIZ_STOPPED" = 1 ]; then log "NOTE: the owner's RViz container ttaw-aw-viz was stopped by --stop-viz and is NOT restarted by this script"; fi
}
cleanup() {
  STOPPING=1
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; fi
  local c
  for c in "$PFX-replay" "$PFX-compare" "$PFX-ref"; do docker inspect "$c" >/dev/null 2>&1 && { docker stop -t 30 "$c" >/dev/null 2>&1; docker rm "$c" >/dev/null 2>&1; }; done
  [ -z "$CUR_ID" ] || { record "$CUR_ID" "$CUR_CELL" "$CUR_ROLE" "$CUR_KIND" interrupted "$CUR_ATT" 143 "${CUR_OUT#"$SDIR"/}" "orchestrator stopped while the run was in flight"; CUR_ID=""; }
  if [ "$SERVER_UP" = 1 ]; then echo "[p3b] cleanup: releasing the chip: stopping the TT server we started" >&2; server_stop interrupted; fi
  if [ "$FAKE_OWNED" = 1 ]; then docker rm -f "$PFX-fake" >/dev/null 2>&1 || true; fi
  restore_owner      # after the chip is released: restart the planner server (--restart-dp-server) and print the NOTE lines, also when we were interrupted
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
run_child() {   # LOGFILE CMD...   background + wait so a trapped signal acts at once; sets RC
  local lf="$1"; shift
  "$@" >"$lf" 2>&1 </dev/null &
  CHILD=$!
  wait "$CHILD"; RC=$?
  CHILD=""
}
load_gate() {
  local l; l="$(cut -d' ' -f1 /proc/loadavg)"
  python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$l" "$LOAD_LIMIT" && return 0
  [ "$FORCE" = 1 ] && { devi "host load $l above the limit $LOAD_LIMIT accepted with --force"; return 0; }
  local t=0
  while [ "$t" -lt "$LOAD_WAIT" ]; do sleep 10; t=$((t + 10)); l="$(cut -d' ' -f1 /proc/loadavg)"; python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$l" "$LOAD_LIMIT" && return 0; done
  log "GATE: 1-minute load average $l is above $LOAD_LIMIT (wait --load-wait S or --force)"; return 1
}

# ---------------------------------------------------------------------------------------------------------------------------------------- one run (with retry on infrastructure failures)
exec_run() {   # ID CELL ROLE KIND OUTDIR CMD...   (the command must write replay_meta.json into OUTDIR for the classification)
  local id="$1" cell="$2" role="$3" kind="$4" out="$5"; shift 5
  if [ "$FORCE" = 0 ] && have_result "$id"; then log "skip $id (has a result)"; return 0; fi
  load_gate || return 4
  HAS_RUNS=1
  local att st; att="$(attempts "$id")"
  while :; do
    att=$((att + 1))
    [ ! -e "$out" ] || mv "$out" "$out.attempt$((att - 1))"
    log "RUN $id (attempt $att): ${*:1:6} ..."
    CUR_ID="$id"; CUR_CELL="$cell"; CUR_ROLE="$role"; CUR_KIND="$kind"; CUR_ATT="$att"; CUR_OUT="$out"
    run_child "$SDIR/console/$id.attempt$att.txt" timeout -s INT "$((RUN_TIMEOUT + 120))" "$@"
    st="$(classify "$RC" "$out/replay_meta.json")"
    CUR_ID=""
    record "$id" "$cell" "$role" "$kind" "$st" "$att" "$RC" "${out#"$SDIR"/}" "exit code $RC"
    log "    $id -> $st (exit $RC)"
    [ "$STOPPING" = 0 ] || return 130
    if [ "$st" != infra_failed ]; then INFRA_STREAK=0; sleep "$SETTLE"; return 0; fi
    INFRA_STREAK=$((INFRA_STREAK + 1))
    [ "$INFRA_STREAK" -lt "$MAX_INFRA_FAIL" ] || { log "STOP: $INFRA_STREAK infrastructure failures in a row"; return 6; }
    [ "$att" -le "$INFRA_RETRIES" ] || return 0
    log "    infrastructure failure: one retry"
  done
}

# ---------------------------------------------------------------------------------------------------------------------------------------- the TT server
TTSERVE="${TTAW_P3B_TTSERVE:-$SD/../tt/ttserve.sh}"      # TTAW_P3B_TTSERVE: a FAKE ttserve.sh for testing the control flow without the chip (see docs/phase3/yolox-backend.md section 8)
HOST_URL="${TTAW_P3B_HOST_URL:-http://127.0.0.1:20000}"    # where the HOST sees the server (the port ttserve.sh publishes)
server_start() {
  if [ -n "$FAKE" ]; then
    docker rm -f "$PFX-fake" >/dev/null 2>&1 || true
    docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
    if [ "$FAKE" = stub ]; then
      docker run -d --name "$PFX-fake" --network ttaw -p 127.0.0.1:20999:20000 --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$SD:/ttaw_scripts:ro" tt-model/yolox-p150:a4a43cce1dfa /ttaw_scripts/yolox_stub_server.py --port 20000 --delay-ms 35 >/dev/null || return 1
      FAKE_EXEC=(docker exec "$PFX-fake" python3)
    else
      local td="$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_yolox/test"
      "$SD/run.sh" --detach --name "$PFX-fake" --no-gpu --ws "$TTAW_HOME/aw_ws_tt" -v "$td:/ttaw_yolox_test:ro" -- python3 -I -B /ttaw_yolox_test/fake_yolox_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --service-ms 35 >/dev/null || return 1
      FAKE_EXEC=("$SD/run.sh" --name "$PFX-fake" --exec -- python3)
    fi
    FAKE_OWNED=1
    local i; for i in $(seq 1 120); do "${FAKE_EXEC[@]}" -c "import json, urllib.request, sys; sys.exit(0 if json.loads(urllib.request.urlopen('http://127.0.0.1:20000/health', timeout=2).read()).get('status') == 'ok' else 1)" 2>/dev/null && return 0; sleep 0.5; done
    return 1
  fi
  if [ "$USE_RUNNING" = 1 ]; then
    local health; health="$(curl -s -m 5 http://127.0.0.1:20000/health)"      # captured first: no `curl | grep -q` under pipefail (grep -q closing the pipe early gives curl exit 141)
    [[ "$health" == *'"yolox-p150"'* ]] || { log "FAIL: --use-running-server but no healthy yolox-p150 server answers on 127.0.0.1:20000"; return 1; }
    return 0
  fi
  log "== CHIP WINDOW OPENS: ttserve.sh start yolox --wait $SERVER_WAIT --attach-net ttaw"
  SERVER_UP=1     # from here on the cleanup stops it, also when this script is interrupted DURING the boot (ttserve.sh stop waits for a boot to settle)
  local t0 t1 rc; t0="$(now)"
  "$TTSERVE" start yolox --wait "$SERVER_WAIT" --attach-net ttaw >"$SDIR/server/ttserve_start.log" 2>&1; rc=$?
  t1="$(now)"
  echo "start rc=$rc boot_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') started_utc=$(date -u +%FT%TZ)" >"$SDIR/server/boot.txt"
  "$TTSERVE" status yolox >"$SDIR/server/ttserve_status_after_start.txt" 2>&1
  [ "$rc" = 0 ] || { log "FAIL: ttserve.sh start exited $rc (see $SDIR/server/ttserve_start.log)"; return 1; }
  log "server ready after $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s"
}
server_stop() {   # [reason]
  if [ -n "$FAKE" ] || [ "$USE_RUNNING" = 1 ] || [ "$SERVER_UP" != 1 ]; then return 0; fi
  docker logs --timestamps tt-model-yolox-p150-clip6 >"$SDIR/server/container_yolox.log" 2>&1
  "$TTSERVE" stop yolox >"$SDIR/server/ttserve_stop.log" 2>&1; local rc=$?
  SERVER_UP=0
  echo "stop rc=$rc reason=${1:-done} utc=$(date -u +%FT%TZ)" >>"$SDIR/server/boot.txt"
  log "== CHIP RELEASED: ttserve.sh stop exited $rc ($SDIR/server/ttserve_stop.log)"
  return "$rc"
}
release_owner() {
  [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] || return 0
  if [ "$STOP_VIZ" = 1 ] && docker inspect ttaw-aw-viz >/dev/null 2>&1; then
    log "--stop-viz: docker stop -t 30 ttaw-aw-viz"; devi "stopped the owner's RViz container ttaw-aw-viz at $(date -u +%FT%TZ) on request (--stop-viz)"
    VIZ_STOPPED=1      # set BEFORE the stop: an interrupt in the middle of it still gets its NOTE
    docker stop -t 30 ttaw-aw-viz >/dev/null 2>&1
  fi
  if [ "$STOP_DP" = 1 ] && docker inspect tt-model-diffusion-planner-p150-default >/dev/null 2>&1; then
    log "--stop-dp-server: ttserve.sh stop diffusion-planner"; devi "stopped the Diffusion Planner server at $(date -u +%FT%TZ) on request (--stop-dp-server)"
    DP_STOPPED=1       # set BEFORE the stop: an interrupt in the middle of it still gets its restart / NOTE
    if ! "$TTSERVE" stop diffusion-planner >"$SDIR/server/ttserve_stop_diffusion_planner.log" 2>&1; then
      log "FAIL: could not stop the planner server"
      # it is still running (nothing to restore) unless the container is gone
      [ "$(docker inspect -f '{{.State.Running}}' tt-model-diffusion-planner-p150-default 2>/dev/null)" != true ] || DP_STOPPED=0
      return 1
    fi
  fi
}

# ---------------------------------------------------------------------------------------------------------------------------------------- preflight
PF_FAIL=0
pf() { echo "$2 $1: $3" | tee -a "$SDIR/preflight.txt" >&2; [ "$2" != FAIL ] || PF_FAIL=1; }
preflight() {
  : >"$SDIR/preflight.txt"
  local dv; dv="$(docker --version 2>&1)"; case "$dv" in *[Pp]odman*) pf docker FAIL "the podman shim: source scripts/env.sh" ;; *) pf docker PASS "$dv" ;; esac
  docker image inspect ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0 >/dev/null 2>&1 && pf image_autoware PASS present || pf image_autoware FAIL "the Autoware image is not loaded"
  docker image inspect tt-model/yolox-p150:a4a43cce1dfa >/dev/null 2>&1 && pf image_tt PASS "tt-model/yolox-p150:a4a43cce1dfa loaded" || pf image_tt FAIL "the TT image is not loaded (scripts/tt/install_tt_tooling.sh)"
  local c; for c in $CELLS; do [ -f "$(bag_of "$c")/metadata.yaml" ] && pf "bag_$c" PASS "$(bag_of "$c")" || pf "bag_$c" FAIL "missing $(bag_of "$c") (pandaset_to_bag.py --track yolox)"; done
  ls "$AUTOWARE_DATA"/ml_models/tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.engine >/dev/null 2>&1 && pf trt_engine PASS "int8 engine present (loaded, never rebuilt)" || pf trt_engine "$([ "$DO_TRT" = 1 ] && echo FAIL || echo WARN)" "no int8 engine (scripts/autoware/build_trt_engines.sh --models yolox)"
  [ -f "$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_yolox/lib/libautoware_tensorrt_yolox.so" ] && [ -f "$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_yolox/include/autoware/tensorrt_yolox/tt_backend.hpp" ] \
    && pf patched_package PASS "patch 0003 applied and built in aw_ws_tt (sha256 of the installed library: $(sha256sum "$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_yolox/lib/libautoware_tensorrt_yolox.so" | cut -c1-12))" || pf patched_package FAIL "the patched package is not built in aw_ws_tt (scripts/autoware/build_yolox_node.sh)"
  local l; l="$(cut -d' ' -f1 /proc/loadavg)"; python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$l" "$LOAD_LIMIT" && pf load PASS "1-minute load average $l <= $LOAD_LIMIT" || pf load "$([ "$FORCE" = 1 ] && echo WARN || echo FAIL)" "1-minute load average $l above $LOAD_LIMIT"
  local free; free="$(df -BG --output=avail "$TTAW_HOME" | tail -1 | tr -dc 0-9)"; [ "${free:-0}" -ge "$MIN_DISK_GB" ] && pf disk PASS "${free} GB free" || pf disk FAIL "${free:-?} GB free, need $MIN_DISK_GB"
  local stacks; stacks="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"
  if [ -z "$stacks" ]; then pf other_stacks PASS none; elif [ "$ALLOW_OTHER" = 1 ] || [ "$STOP_VIZ" = 1 ]; then pf other_stacks WARN "running: $stacks (allowed: recorded as a deviation)"; else pf other_stacks FAIL "running: $stacks (the host CPU is shared; --allow-other-stacks or --stop-viz)"; fi
  if [ "$DO_TRT" = 1 ]; then local busy; busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1)"; [ -z "$busy" ] && pf gpu_free PASS "no compute process on the GPU" || pf gpu_free FAIL "the GPU has compute processes: $busy"; fi
  docker network inspect ttaw >/dev/null 2>&1 && pf network_ttaw PASS "docker network ttaw exists" || pf network_ttaw WARN "docker network ttaw does not exist yet (run.sh creates it; ttserve.sh start refuses without it)"
  (cd /tmp && python3 "$SD/compare_yolox.py" --selftest >"$SDIR/console/selftest_compare.txt" 2>&1 && python3 -I "$SD/phase3b_report.py" --selftest >"$SDIR/console/selftest_report.txt" 2>&1) && pf selftests PASS "compare_yolox.py $(tail -1 "$SDIR/console/selftest_compare.txt"); phase3b_report.py $(tail -1 "$SDIR/console/selftest_report.txt")" || pf selftests FAIL "a self-test of the comparison or the report failed (see console/selftest_*.txt)"
  if [ -z "$FAKE" ] && has_cmd replay; then
    if [ "$USE_RUNNING" = 1 ]; then pf chip SKIP "--use-running-server: the running server is used and never stopped"
    else
      local holders; holders="$(docker ps --format '{{.Names}}' | { grep -E '^tt-model-' || true; } | paste -sd' ' -)"
      if [ -n "$holders" ] && [ "$STOP_DP" = 0 ]; then pf chip FAIL "a tt-model container holds the chip: $holders (stop it with scripts/tt/ttserve.sh stop <model>, or pass --stop-dp-server for the planner server)"
      else
        "$TTSERVE" preflight yolox >"$SDIR/server/ttserve_preflight.txt" 2>&1; local rc=$?
        if [ "$rc" = 0 ] || [ -n "$holders" ]; then pf chip PASS "ttserve.sh preflight yolox rc=$rc (read-only; $([ -n "$holders" ] && echo "the planner server is stopped by --stop-dp-server first, so its refusal is expected"))"; else pf chip FAIL "ttserve.sh preflight yolox rc=$rc: $(tail -n 3 "$SDIR/server/ttserve_preflight.txt" | tr '\n' ' ' | cut -c1-240)"; fi
      fi
    fi
  elif [ -n "$FAKE" ]; then pf chip SKIP "--fake-server: the chip is not touched"; fi
  return "$PF_FAIL"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- stages
stage_trt() {
  local c r rc=0 first_ref
  for c in $CELLS; do
    for r in r1 r2; do
      [ "$r" = r1 ] || is_gated "$c" || continue
      local out="$SDIR/replay/${c}__trt_$r" ref=()
      [ "$r" = r1 ] || [ ! -f "$SDIR/replay/${c}__trt_r1/yolox_params_effective.yaml" ] || ref=(--param-ref "$SDIR/replay/${c}__trt_r1")
      exec_run "${c}.trt_$r" "$c" "trt_$r" trt "$out" "$SD/replay_yolox.sh" "$(bag_of "$c")" --backend tensorrt --name "$PFX-replay" --out "$out" --label "$c" "${ref[@]}"
      rc=$?; [ "$rc" = 0 ] || return "$rc"
    done
  done
  return 0
}
stage_ref() {
  local c n rc=0
  for c in $CELLS; do
    for n in clip6 relu; do
      [ "$n" = clip6 ] || [ "$c" = "$FIRST_GATED" ] || continue
      local id="${c}.ref_$n" out="$SDIR/ref/$c/$n"
      if [ "$FORCE" = 0 ] && have_result "$id"; then log "skip $id (has a result)"; continue; fi
      HAS_RUNS=1
      [ ! -e "$out" ] || mv "$out" "$out.old.$(date -u +%s)"
      mkdir -p "$out"
      log "RUN $id: the package's fp32 CPU reference in the TT image, numerics $n (no device)"
      run_child "$SDIR/console/$id.txt" docker run --rm --name "$PFX-ref" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$SD:/ttaw_scripts:ro" -v "$(bag_of "$c"):/ttaw_in:ro" \
        -v "$AUTOWARE_DATA/ml_models/tensorrt_yolox:/ttaw_models:ro" -v "$out:/ttaw_out" tt-model/yolox-p150:a4a43cce1dfa /ttaw_scripts/ref_yolox_cpu.py --bag /ttaw_in --numerics "$n" --out /ttaw_out --threads "$REF_THREADS"
      if [ "$RC" = 0 ] && [ -f "$out/yolox_run.json" ]; then record "$id" "$c" "ref_$n" ref ok 1 0 "${out#"$SDIR"/}" "ok"; else record "$id" "$c" "ref_$n" ref infra_failed 1 "$RC" "${out#"$SDIR"/}" "exit code $RC"; fi
      [ "$STOPPING" = 0 ] || return 130
    done
  done
  return 0
}
trt_r1_of() { echo "$SDIR/replay/${1}__trt_r1"; }
stage_tt() {
  local c k pass rc=0
  release_owner || return 4
  server_start || { log "FAIL: the TT server did not come up"; server_stop start_failed; return 4; }
  # --- the contract check: the FIRST client of the real server ---
  local first="${FIRST_GATED:-${CELLS%% *}}"
  [ ! -e "$SDIR/contract/check" ] || mv "$SDIR/contract/check" "$SDIR/contract/check.old.$(date -u +%s)"      # a resumed session: the contract check is repeated on the fresh server
  local cc_args=(--server "$TTURL" --bag "$(bag_of "$first")" --out "$SDIR/contract/check")
  [ ! -d "$(trt_r1_of "$first")/replay_bag" ] || cc_args+=(--trt-run "$(trt_r1_of "$first")")
  if [ "$FAKE" = stub ]; then cc_args+=(--fake --url http://127.0.0.1:20999)      # the stub container publishes its port on 127.0.0.1:20999 (20000 is the owner's planner server)
  elif [ -n "$FAKE" ]; then cc_args+=(--fake --skip-check)                          # the stdlib fake has no published port: only the node step
  else
    cc_args+=(--url "$HOST_URL")
    [ "${TTAW_P3B_CONTRACT_FAKE:-0}" != 1 ] || cc_args+=(--fake)      # testing the control flow with a fake ttserve.sh and the stub app: accuracy checks against the stored reference are WARN
  fi
  log "contract check: yolox_contract_check.sh ${cc_args[*]}"
  run_child "$SDIR/console/contract.txt" "$SD/yolox_contract_check.sh" "${cc_args[@]}"
  if [ "$RC" != 0 ]; then log "FAIL: the contract check failed (exit $RC, $SDIR/contract/): the chip window is stopped"; devi "the contract check failed (exit $RC): the window was stopped before any TT replay"; server_stop contract_failed; return 7; fi
  [ ! -f "$SDIR/contract/check/contract.json" ] || cp "$SDIR/contract/check/contract.json" "$SDIR/contract/contract.json"
  # the JPEG deadline is decided HERE, from the contract check alone (a number that exists before any replay), not after seeing the pass: the first condition of the frozen rule (design 6.6)
  if [ "$JPEG_TIMEOUT_SET" = 0 ] && [ -f "$SDIR/contract/contract.json" ]; then
    local idle_p99; idle_p99="$(python3 -I -c 'import json, sys
try:
    p = json.load(open(sys.argv[1])).get("idle_roundtrip", {}).get("p99_ms")
except (OSError, ValueError):
    p = None
print("" if p is None else p)' "$SDIR/contract/contract.json")"
    if [ -n "$idle_p99" ] && python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 80.0 else 1)' "$idle_p99"; then
      JPEG_TIMEOUT=150
      log "deadline rule: idle round trip p99 $idle_p99 ms is above 80 ms: the JPEG pass runs with tt.request_timeout_ms 150 (decided from the contract check, before any replay)"
      devi "JPEG pass deadline 150 ms instead of 100: the contract check's idle round trip p99 was $idle_p99 ms (> 80 ms), the first condition of the frozen deadline rule (decided before any replay)"
    elif [ -n "$idle_p99" ]; then log "deadline rule: idle round trip p99 $idle_p99 ms <= 80 ms: the JPEG pass keeps tt.request_timeout_ms 100"; fi
  fi
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then "$TTSERVE" smoke yolox -n 1 >"$SDIR/server/ttserve_smoke.log" 2>&1 || log "WARNING: ttserve.sh smoke yolox -n 1 exited $? (warm-up only; see server/ttserve_smoke.log)"; fi
  # --- the cells: gated first ---
  local order="" ; for c in $CELLS; do is_gated "$c" && order="$order $c"; done; for c in $CELLS; do is_gated "$c" || order="$order $c"; done
  for c in $order; do
    for pass in lossless jpeg; do
      for k in 1 2; do
        [ "$k" = 1 ] || { is_gated "$c" && [ "$pass" = lossless ]; } || continue
        local out="$SDIR/replay/${c}__tt_${pass}_$k" args=()
        if [ "$pass" = lossless ]; then args=(--tt-image-format npy --rate "$LOSSLESS_RATE" --tt-timeout-ms "$LOSSLESS_TIMEOUT"); else args=(--tt-image-format jpeg --tt-timeout-ms "$JPEG_TIMEOUT"); fi
        [ ! -f "$(trt_r1_of "$c")/yolox_params_effective.yaml" ] || args+=(--param-ref "$(trt_r1_of "$c")")
        exec_run "${c}.tt_${pass}_$k" "$c" "tt_${pass}_$k" tt "$out" "$SD/replay_yolox.sh" "$(bag_of "$c")" --backend tt --tt-url "$TTURL" --name "$PFX-replay" --out "$out" --label "$c" --warmup "$WARMUP" "${args[@]}"
        rc=$?; [ "$rc" = 0 ] || { server_stop "stage stopped ($rc)"; return "$rc"; }
      done
    done
  done
  server_stop done
  return 0
}
compare_cell() {
  local c="$1" out="$SDIR/compare/$1" args=() labels=() have=()
  local -A dirs=()
  dirs[trt_r1]="$SDIR/replay/${c}__trt_r1"; dirs[trt_r2]="$SDIR/replay/${c}__trt_r2"; dirs[ref_clip6]="$SDIR/ref/$c/clip6"; dirs[ref_relu]="$SDIR/ref/$c/relu"
  dirs[tt_lossless_1]="$SDIR/replay/${c}__tt_lossless_1"; dirs[tt_lossless_2]="$SDIR/replay/${c}__tt_lossless_2"; dirs[tt_jpeg_1]="$SDIR/replay/${c}__tt_jpeg_1"
  local r
  for r in trt_r1 trt_r2 ref_clip6 ref_relu tt_lossless_1 tt_lossless_2 tt_jpeg_1; do
    if [ -f "${dirs[$r]}/replay_bag/metadata.yaml" ] || [ -f "${dirs[$r]}/yolox_run.json" ]; then have+=("$r"); args+=(--run "$r=${dirs[$r]}"); fi
  done
  hv() { case " ${have[*]} " in *" $1 "*) return 0 ;; esac; return 1; }
  hv trt_r1 || { log "compare $c: no TensorRT run, nothing to compare"; return 0; }
  local pair
  for pair in trt_r2:trt_r1:noise ref_clip6:trt_r1:floor tt_lossless_1:trt_r1:cross tt_lossless_1:ref_clip6:other tt_lossless_2:tt_lossless_1:noise ref_relu:trt_r1:other tt_jpeg_1:trt_r1:cross tt_jpeg_1:tt_lossless_1:other; do
    local b="${pair%%:*}" rest="${pair#*:}"; local a="${rest%%:*}"
    hv "$b" && hv "$a" && args+=(--pair "$pair")
  done
  [ "${#have[@]}" -ge 2 ] || { log "compare $c: only one run, nothing to compare"; return 0; }
  [ ! -e "$out" ] || mv "$out" "$out.old.$(date -u +%s)"
  log "compare $c: ${have[*]}"
  run_child "$SDIR/console/compare_$c.txt" "$SD/replay_yolox.sh" --compare --name "$PFX-compare" --out "$out" --input-bag "$(bag_of "$c")" "${args[@]}"
  [ "$RC" = 0 ] || log "WARNING: compare $c exited $RC (see console/compare_$c.txt)"
}
stage_report() {
  local c; for c in $CELLS; do compare_cell "$c"; done
  finalize_manifest
  python3 -I "$SD/phase3b_report.py" --session "$SDIR" >"$SDIR/console/report.txt" 2>&1; local rc=$?
  log "report: phase3b_report.py exit $rc -> $SDIR/report.md"
  grep -m2 -E "^## Exit condition|^Verdict by the PLAN" "$SDIR/report.md" 2>/dev/null | sed 's/^/    /' >&2
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- main
EXITC=0
if has_cmd preflight && [ "$NO_PREFLIGHT" = 0 ]; then preflight || { log "preflight FAILED (see $SDIR/preflight.txt)"; exit 5; }; fi
if has_cmd replay; then
  if [ "$DO_TRT" = 1 ]; then stage_trt || { EXITC=$?; }; fi
  if [ "$EXITC" = 0 ] && [ "$DO_REF" = 1 ]; then stage_ref || { EXITC=$?; }; fi
  if [ "$EXITC" = 0 ]; then stage_tt || { EXITC=$?; }; fi
  restore_owner      # the planner server back (--restart-dp-server) and the NOTE lines; cleanup() calls it too, so an interrupt gets the same
fi
if has_cmd report; then stage_report || true; fi
[ "$EXITC" = 0 ] && finalize_manifest >/dev/null
log "done (exit $EXITC); session $SDIR"
exit "$EXITC"
