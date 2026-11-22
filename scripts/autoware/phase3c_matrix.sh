#!/usr/bin/env bash
# phase3c_matrix.sh - orchestrator of the Phase 3c BEVDet chip window: TensorRT versus the TT backend on the two six-camera bags (mirror of phase3b_matrix.sh, one module, standalone replays only).
#
# WHAT IT RUNS (one Autoware container at a time, names <prefix>-*), in this ORDER (subcommand `all`):
#   1. ADOPT THE TENSORRT BASELINES (no GPU, no chip, nothing is started): the pre-chip runs of the stock prebuilt node are linked into the session under baselines/<cell>/<role> and their bboxes.jsonl
#      sha256 is checked against the pinned values: b32 (the fp32 engine r1: the GATING baseline, lead decision D1'), b32_r2..r4 (its repeats, the instrument floor), b16 and b16_r2 (the as-deployed
#      fp16 engine: reported with its own floor). They are NOT re-run in the window: the TensorRT work needs the GPU, the TT work does not (D6), and the criteria read the baselines TT-blind.
#   2. THE CPU REFERENCES (no chip, no GPU, no device): ref_bevdet_cpu.py (fp32: `ref`, `ref_j95` = JPEG q95 pixels) and ref_bevdet_bf16.py (network in bfloat16, the FLOOR PROXY: `bf16`, `bf16_j95`) in
#      the TT image on both bags (about 20 s each), and the request material of the contract check is exported to its cache when missing
#   3. THEN THE TT WORK in ONE clearly separated CHIP WINDOW: [stop the owner's RViz and Diffusion Planner server, only with --stop-viz / --stop-dp-server] -> `ttserve.sh start bevdet --wait 1500
#      --attach-net ttaw` (cold JIT: the card says 158 s, unmeasured here) -> bevdet_contract_check.sh --first --kind chip (the FIRST client of the server: health, /info, the shipped sample against the stored
#      reference, the node's own request, streams, the 400 / 422 contract, transports, scale_intrinsics, idle round trips) -> the JPEG deadline is decided from its idle round trips BEFORE any replay ->
#      `ttserve.sh smoke bevdet -n 1` (warm-up) -> per cell (p019, then p090): tt_lossless_1, tt_lossless_2 (npy, --rate 0.2, deadline 3000 ms), tt_jpeg_1, tt_jpeg_2 (JPEG q95, 2 Hz, deadline 300 or 450 ms)
#      -> `ttserve.sh stop bevdet` (SIGTERM; also on an interrupt: the chip is released). Both nodes of every comparison run at post_process_params.score_threshold 0.1 (the 0.2 band is applied by the report).
#          replay_bevdet.sh <bag> --backend tt --param-file <make_tt_bevdet_param.py output> --tt-url URL --rate R --out <session>/replay/<cell>__<role>
#   4. report: bevdet_compare.sh per cell (the pairs of `phase3c_report.py --pairs`), bevdet_trt_guard.py compare for the TT repeats (exact identity), then phase3c_report.py -> report.md / report.json
#      with the PRE-REGISTERED criteria (docs/phase3/bevdet-criteria.md; hashes checked by the report itself).
#   Every TT run is GPU-hidden evidence: --no-gpu container, no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty, provenance and host compute-app samples (replay_bevdet.sh).
#   THE CHIP IS TOUCHED ONLY IN STEP 3 and only by ttserve.sh; --fake-server never touches it (a fake server container instead), --dry-run starts nothing and writes nothing.
#
# SUBCOMMANDS   preflight | replay | report | all (= preflight, replay, report)
#   preflight  checks only (replay / all run it first unless --no-preflight; revision 3: `replay` alone runs it too): the PINS (image ids, patch sha256, ONNX and engine hashes, bag db3 hashes, the baselines' bboxes.jsonl hashes), that the criteria
#              files are COMMITTED (a real window is refused while phase3c_report.py, phase3c_matrix.sh, ref_bevdet_bf16.py, test_phase3c_report.py or the two docs are dirty or untracked;
#              --allow-uncommitted turns that into a recorded deviation, for rehearsals), the selftests, the load, the disk, the other stacks. Never starts a container, never touches the chip except
#              `ttserve.sh preflight bevdet` (read-only) for a real window
#   replay     steps 1 to 3
#   report     step 4 only (no chip, no GPU)
#
# FROZEN COPY  The first thing it does is to copy scripts/ to $TTAW_HOME/tmp/frozen_p3c_<session>/scripts and to re-run ITSELF from that copy (replay_bevdet.sh, the report, ttserve.sh, the tools are the
#   frozen ones; bash reads scripts lazily and /ttaw_scripts is a bind mount). A resumed session reuses its frozen copy (--refreeze: a new one).
# SESSION  $TTAW_HOME/logs/phase3c/<session>/ : runs.jsonl (every run: id, cell, role, kind, status ok|bad_result|infra_failed|interrupted, attempt, rc, reason, start/end, dir), manifest.json (made from it),
#   deviations.txt, preflight.txt, pins.txt, commands.txt, settings.json, orchestrator.log, baselines/, replay/, ref/, compare/, params/, contract/, server/, console/, report.md, report.json.
# RESUMABLE  A run whose result exists (ok, or bad_result = it ran and the result is bad) is skipped when the stage is run again with --resume --session NAME. Only a run that failed for
#   INFRASTRUCTURE reasons is retried once (a recorded second attempt) and again by the next invocation. Two infrastructure failures in a row stop the stage (exit 6).
#   WHICH RUN IS "THE" RUN (M6, pre-registered): the FIRST completed attempt (ok or bad_result) of a run id is the run. A later attempt (`--rerun ID`) is written to <dir>.rerunN, is reported in the
#   "discarded attempts" table and NEVER replaces the first; a re-run is a numeric deviation. There is no option that re-runs a completed item silently (the old --force is gone).
# DEVIATION LOG  deviations.txt receives one line for every departure from this plan (a flag that changes a number, a rule applied, a stack stopped, a gate bypassed, a rehearsal). The report prints them
#   in its "unexplained" section: a window without that file being read is not a result.
#
# USAGE  scripts/autoware/phase3c_matrix.sh [options] SUBCOMMAND...
#   --session NAME         default p3c_<UTC>               --resume   continue that session
#   --accept-load          run although the 1-minute load average is above --load-limit after --load-wait (a numeric deviation, logged with the load)
#   --rerun ID             (repeatable) run item ID again although it has a result: an EXTRA attempt in <dir>.rerunN, never the run (see RESUMABLE); a numeric deviation
#   --dry-run              print the plan and the commands, start nothing, write nothing            --no-preflight     --refreeze
#   --cells "p019 p090"    default p019 p090 (both GATED); the bag of a cell is $BAGS_DIR/pandaset_<seq>_bevdet
#   --bags-dir DIR         default $TTAW_HOME/data/bags
#   --trt-prep-root DIR    the fp16 runs and b32 r1 (default $TTAW_HOME/logs/phase3c/trt_prep)     --trt-b32-root DIR   b32 r2..r4 (default $TTAW_HOME/logs/phase3c/trt_prep_b32)
#   --no-ref               skip step 2 (its runs must exist already in the session, e.g. a resumed one)
#   --lossless-rate R (0.2)  --lossless-timeout-ms N (3000)  --lossless-settle S (15)
#   --jpeg-timeout-ms N    deadline of the JPEG pass. Without this option the orchestrator applies the deadline rule (docs/phase3/bevdet-design.md 5.3 a, phase3c_report.py) itself, right after the contract
#                          check and before any replay: an idle round trip p99 above 200 ms makes it 450 (the cap: 500 ms period - 45 ms non-inference share), else 300; a recorded deviation line
#                          and a log line say which. Passing the option fixes the deadline: no rule applied. A pass that then shows timeout lines FAILS a2 as it is.
#   --jpeg-rate R (1.0)    --jpeg-settle S (10)     (a rate other than 1.0 for the JPEG pass is a REHEARSAL option: a recorded deviation)
#   --run-timeout S (900)  --settle S (5: between runs)  --load-limit L (3.0)  --load-wait S (180: waits for the 1-minute load to fall below the limit, before the chip is taken AND before every run)
#   --min-disk-gb G (20)  --infra-retries N (1)  --max-infra-failures N (2)  --ref-threads N (8: the floors were measured at 8; another value is a numeric deviation)
#   Every option that differs from its default is written to deviations.txt; the ones that change a number, a deadline, a rate, an instrument or the way a result is chosen carry the prefix "[numeric] "
#   and make the report's headline "<verdict> (NOT UNDER PRE-REGISTERED CONDITIONS: ...)". The defaults of the numbers (deadlines, rates, threads) are read from `phase3c_report.py --print-crit`.
#   --server-wait S (1500) ttserve.sh start --wait        --use-running-server  do not start/stop the TT server: one is running (checked, never stopped)
#   --stop-viz             docker stop -t 30 ttaw-aw-viz (the owner's RViz stack) before the chip window: recorded, never done without the flag
#   --stop-dp-server       ttserve.sh stop diffusion-planner before the chip window (the planner server holds the chip): recorded, never done without the flag
#   --restart-dp-server    after the chip window: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw (needs --stop-dp-server: only a planner THIS session stopped is restarted; a planner that was already
#                          down at the start is reported loudly and NOT started. Do not stop the planner by hand before a window.)
#   --allow-other-stacks   start next to other ttaw-aw-* containers (the owner's RViz): a recorded deviation; the host CPU is shared and the rate figures are then not a benchmark
#   --allow-uncommitted    do not refuse uncommitted criteria files: a recorded deviation (rehearsals only)
#   --name-prefix P        container prefix (default ttaw-p3cm): <P>-replay, <P>-compare, <P>-ref, <P>-fake
#   --fake-server stub|reference   REHEARSAL: the TT server is a fake container (the real server application with the package's StubModel, or with the fp32 CPU reference behind it: about 1 s per
#                          request): no chip, no ttserve.sh. The TT side of the report is then not a TT result: the manifest says so. `reference` also moves the JPEG pass to --jpeg-rate 0.2 and
#                          --jpeg-timeout-ms 3000 unless given (a deviation line)
#
# TEST HOOKS (environment, for testing the control flow of the chip window WITHOUT the chip; never needed in a real window)
#   TTAW_P3C_TTSERVE=<a fake ttserve.sh>   used instead of scripts/tt/ttserve.sh (it must refuse every model but bevdet, so that a bug cannot stop the owner's planner server)
#   TTAW_P3C_HOST_URL=http://127.0.0.1:<port>   where the HOST sees the server (default http://127.0.0.1:20000)      TTAW_P3C_CONTRACT_KIND=reference|stub   what the contract check treats the server as
#   TTAW_P3C_PLANNER_CTR / TTAW_P3C_SERVER_CTR / TTAW_P3C_VIZ_CTR=<name>   (honoured ONLY together with TTAW_P3C_TTSERVE) dummy containers that stand in for the owner's planner server container, for the bevdet server container and for the owner's RViz container
#   TTAW_P3C_HOLDER_RE=<regex>   (same rule) a further name pattern that counts as a TT holder (the tt-model-* containers of the owner are never judged in a rehearsal)
#   The path of the ttserve.sh in use is the second line of orchestrator.log.
# EXAMPLES  (the chip window: the owner's stacks stopped by the lead, or pass --stop-viz --stop-dp-server --restart-dp-server)
#   scripts/autoware/phase3c_matrix.sh --dry-run all
#   scripts/autoware/phase3c_matrix.sh --session p3c_pf1 --stop-viz --stop-dp-server --restart-dp-server preflight      (a throwaway session: a reused one keeps its old frozen copy)
#   scripts/autoware/phase3c_matrix.sh --session p3c_w1 --stop-viz --stop-dp-server --restart-dp-server all
#   scripts/autoware/phase3c_matrix.sh --session p3c_w1 --resume all          (continue: items with a result are skipped)
#   scripts/autoware/phase3c_matrix.sh --session p3c_w1 report                (comparisons and report only)
#   scripts/autoware/phase3c_matrix.sh --session p3c_rehearsal --fake-server reference --allow-other-stacks --allow-uncommitted --cells "p019" all     (the chip-free rehearsal)
# EXIT  0 every planned item has a result; 1 usage; 2 some planned item has no completed result at the end (infrastructure; listed in the log); 4 a gate refused (load, server, other stack, a replay container in the way,
#   the owner's RViz still running after --stop-viz); 5 preflight failed; 6 stage stopped after repeated infrastructure failures (or a CPU reference that could not be produced: the window is not opened without its floors);
#   7 the contract check failed (chip window stopped, server stopped); 8 `ttserve.sh stop bevdet` failed (also at the second try) and the server container still exists: THE CHIP MAY STILL BE HELD, the planner server was NOT restarted (the log says what to do);
#   9 everything else went well but the restart of the Diffusion Planner server FAILED or was cut: THE OWNER'S PLANNER IS DOWN (the last lines of the log and owner_stopped.txt give the command; any other failure keeps its own exit code and the same last lines);
#   129/130/143 interrupted (our containers removed, a TT server we started is stopped, then
#   the Diffusion Planner server is restarted if --stop-dp-server and --restart-dp-server were given, and the NOTE lines for what is not restarted are printed: the same as on a normal end).
#   The console may be a pipe (`| tee`): a reader that goes away no longer kills the script (SIGPIPE is ignored, the cleanup runs; orchestrator.log has every line). A SIGKILL of this script still cannot be cleaned up: owner_stopped.txt has the commands.
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SELF/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "phase3c_matrix.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------------------------------------- PINS (what the pre-registration was frozen against)
# The pins live in scripts/autoware/phase3c_pins.sh (committed with the criteria). They are NOT part of the criteria (the CRIT / FROZEN LOGIC hashes of the report): they name the exact patch,
# library, images, engines, bags and baseline runs under test, and they must be REGENERATED after the last change to the patch or a rebuild and BEFORE the commit that freezes the window:
#     scripts/autoware/phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh
# Preflight refuses a real window when anything observed differs from the pins file.
declare -A PIN_FILE_SHA=()      # (an older pins file has none: preflight then FAILs file_pins; declared BEFORE the pins file is sourced)
declare -A PIN_BASELINE_DB3=()  # (revision 3, S2-F10: an older pins file has none: preflight then FAILs baseline_db3)
PIN_TT_IMAGE="tt-model/bevdet-p150:ab6668853281"          # the image TAG is a constant of the harness (its id is a pin)
if [ -f "$SELF/phase3c_pins.sh" ]; then
  # shellcheck source=phase3c_pins.sh
  source "$SELF/phase3c_pins.sh"
else
  case " $* " in *" --print-pins "*) ;; *) echo "phase3c_matrix.sh: $SELF/phase3c_pins.sh is missing (phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh)" >&2; exit 1 ;; esac
fi
BASELINE_ROLES="b32 b32_r2 b32_r3 b32_r4 b16 b16_r2"
# B1: the measurement chain and the criteria. ONE list, kept in phase3c_report.py (CRITERIA_FILES): the commit check, the per-file pins and the report's git check all read it.
CRITERIA_FILES="$(python3 -I "$SELF/phase3c_report.py" --print-files | tr '\n' ' ')"
CRIT_KV="$(python3 -I "$SELF/phase3c_report.py" --print-crit)"
crit() { awk -F= -v k="$1" '$1 == k { print $2 }' <<<"$CRIT_KV"; }      # one number of the pre-registered CRIT block (deadlines, rates, threads): the literals live in one place only
same_num() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 == b + 0) }'; }
D_LOSSLESS_RATE="$(crit lossless_rate)"; D_LOSSLESS_TIMEOUT="$(crit lossless_timeout_ms)"; D_JPEG_TIMEOUT="$(crit deadline_default_ms)"; D_JPEG_RATE="$(crit jpeg_rate)"; D_REF_THREADS="$(crit ref_threads)"
D_DEADLINE_IDLE="$(crit deadline_idle_p99_ms)"; D_DEADLINE_CAP="$(crit deadline_cap_ms)"
[ -n "$D_LOSSLESS_RATE" ] && [ -n "$D_LOSSLESS_TIMEOUT" ] && [ -n "$D_JPEG_TIMEOUT" ] && [ -n "$D_JPEG_RATE" ] && [ -n "$D_REF_THREADS" ] && [ -n "$D_DEADLINE_IDLE" ] && [ -n "$D_DEADLINE_CAP" ] || die "phase3c_report.py --print-crit did not give the deadlines, rates and threads"
AW_IMAGE="ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0"

PRINT_PINS=0; CMDS=""; SESSION=""; RESUME=0; ACCEPT_LOAD=0; RERUN_IDS=" "; REFREEZE=0; DRYRUN=0; NO_PREFLIGHT=0
D_BAGS_DIR="$TTAW_HOME/data/bags"; D_TRT_PREP="$TTAW_HOME/logs/phase3c/trt_prep"; D_TRT_B32="$TTAW_HOME/logs/phase3c/trt_prep_b32"
CELLS="p019 p090"; BAGS_DIR="$D_BAGS_DIR"; DO_REF=1
TRT_PREP="$D_TRT_PREP"; TRT_B32="$D_TRT_B32"
LOSSLESS_RATE="$D_LOSSLESS_RATE"; LOSSLESS_TIMEOUT="$D_LOSSLESS_TIMEOUT"; LOSSLESS_SETTLE=15; JPEG_TIMEOUT="$D_JPEG_TIMEOUT"; JPEG_TIMEOUT_SET=0; JPEG_RATE="$D_JPEG_RATE"; JPEG_RATE_SET=0; JPEG_SETTLE=10
RUN_TIMEOUT=900; SETTLE=5; LOAD_LIMIT=3.0; LOAD_WAIT=180; MIN_DISK_GB=20; INFRA_RETRIES=1; MAX_INFRA_FAIL=2; REF_THREADS="$D_REF_THREADS"
SERVER_WAIT=1500; USE_RUNNING=0; STOP_VIZ=0; STOP_DP=0; RESTART_DP=0; ALLOW_OTHER=0; ALLOW_UNCOMMITTED=0; PFX=ttaw-p3cm; FAKE=""
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    preflight|replay|report|all) CMDS="$CMDS $1"; shift ;;
    --session) SESSION="${2:?}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --accept-load) ACCEPT_LOAD=1; shift ;;
    --rerun) RERUN_IDS="$RERUN_IDS${2:?} "; shift 2 ;;
    --force) die "--force is gone: --accept-load accepts a host load above the limit, --rerun ID adds an extra attempt of a completed item (it never replaces the first)" ;;
    --refreeze) REFREEZE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --print-pins) PRINT_PINS=1; shift ;;
    --no-preflight) NO_PREFLIGHT=1; shift ;;
    --cells) CELLS="${2?}"; shift 2 ;;
    --bags-dir) BAGS_DIR="${2:?}"; shift 2 ;;
    --trt-prep-root) TRT_PREP="${2:?}"; shift 2 ;;
    --trt-b32-root) TRT_B32="${2:?}"; shift 2 ;;
    --no-ref) DO_REF=0; shift ;;
    --lossless-rate) LOSSLESS_RATE="${2:?}"; shift 2 ;;
    --lossless-timeout-ms) LOSSLESS_TIMEOUT="${2:?}"; shift 2 ;;
    --lossless-settle) LOSSLESS_SETTLE="${2:?}"; shift 2 ;;
    --jpeg-timeout-ms) JPEG_TIMEOUT="${2:?}"; JPEG_TIMEOUT_SET=1; shift 2 ;;
    --jpeg-rate) JPEG_RATE="${2:?}"; JPEG_RATE_SET=1; shift 2 ;;
    --jpeg-settle) JPEG_SETTLE="${2:?}"; shift 2 ;;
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
    --allow-uncommitted) ALLOW_UNCOMMITTED=1; shift ;;
    --name-prefix) PFX="${2:?}"; shift 2 ;;
    --fake-server) FAKE="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option or subcommand '$1'" ;;
  esac
done
[ -n "$CMDS" ] || [ "$PRINT_PINS" = 1 ] || { usage >&2; die "name at least one subcommand: preflight replay report all"; }
for c in $CELLS; do [[ "$c" =~ ^p(019|090)$ ]] || die "cell '$c' must be p019 or p090 (a PandaSet sequence with a bevdet bag)"; done
[[ "$PFX" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$PFX" =~ ^ttaw-aw ]] || die "--name-prefix must match ^ttaw-... and must not start with ttaw-aw"
case "$FAKE" in ""|stub|reference) ;; *) die "--fake-server stub|reference" ;; esac
# S1-B2 (the Phase 3b defect): the planner server is restarted ONLY when THIS session stopped it, so --restart-dp-server alone would restart nothing and say nothing
[ "$RESTART_DP" = 0 ] || [ "$STOP_DP" = 1 ] || die "--restart-dp-server restarts only a planner server that THIS session stops: it needs --stop-dp-server (alone it would restart nothing)"
# R3-14: with a fake ttserve.sh (a rehearsal) --stop-viz would still `docker stop` the REAL RViz container: it needs a dummy one named by TTAW_P3C_VIZ_CTR
if [ -n "${TTAW_P3C_TTSERVE:-}" ] && [ "$STOP_VIZ" = 1 ]; then case "${TTAW_P3C_VIZ_CTR:-ttaw-aw-viz}" in ttaw-aw-*) die "TTAW_P3C_TTSERVE (a rehearsal) with --stop-viz needs TTAW_P3C_VIZ_CTR=<a dummy container name outside ttaw-aw-*>: --stop-viz would stop the owner's real RViz container" ;; esac; fi
env --default-signal=PIPE true >/dev/null 2>&1 || die "GNU env with --default-signal (coreutils 8.31 or newer) is needed: the children of this script must get SIGPIPE back at its default"
command -v setsid >/dev/null 2>&1 || die "setsid (util-linux) is needed: the chip release and the planner restart run in their own session so that a terminal Ctrl-C cannot cut them in half"
[ -z "$FAKE" ] || [ "$USE_RUNNING" = 0 ] || die "--fake-server and --use-running-server exclude each other"
for n in "$RUN_TIMEOUT" "$SETTLE" "$LOSSLESS_TIMEOUT" "$LOSSLESS_SETTLE" "$JPEG_TIMEOUT" "$JPEG_SETTLE" "$REF_THREADS"; do [[ "$n" =~ ^[0-9]+$ ]] || die "numbers (timeouts, settle, threads) must be non-negative integers"; done
for n in "$LOSSLESS_RATE" "$JPEG_RATE"; do [[ "$n" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "rates must be positive numbers"; done
if [ "$FAKE" = reference ]; then
  [ "$JPEG_RATE_SET" = 1 ] || JPEG_RATE=0.2
  [ "$JPEG_TIMEOUT_SET" = 1 ] || { JPEG_TIMEOUT=3000; JPEG_TIMEOUT_SET=1; }
fi
ORDERED=""; for s in preflight replay report all; do case " $CMDS " in *" $s "*) ORDERED="$ORDERED $s" ;; esac; done
CMDS="${ORDERED# }"; case " $CMDS " in *" all "*) CMDS="all" ;; esac
has_cmd() { case " $CMDS " in *" $1 "*|*" all "*) return 0 ;; esac; return 1; }
seq_of() { echo "${1:1:3}"; }
bag_of() { echo "$BAGS_DIR/pandaset_$(seq_of "$1")_bevdet"; }
baseline_dir() {   # CELL ROLE -> the pre-chip run directory
  local seq; seq="$(seq_of "$1")"
  case "$2" in
    b32) echo "$TRT_PREP/p${seq}_fp32_t0.1_r1" ;;
    b32_r2|b32_r3|b32_r4) echo "$TRT_B32/p${seq}_fp32_t0.1_r${2#b32_r}" ;;
    b16) echo "$TRT_PREP/p${seq}_fp16_t0.1_r1" ;;
    b16_r2) echo "$TRT_PREP/p${seq}_fp16_t0.1_r2" ;;
  esac
}
now() { date +%s.%N; }
exec 3>&2      # the console: log() writes to it even when it runs in a trap handler that fires while a command's `>file 2>&1` is still in force (a signal that arrives during `ttserve.sh stop` left the cleanup's lines in the stop log, not on the console)
log() { echo "[p3c $(date -u +%H:%M:%S)] $*" | tee -a "${SDIR:-/dev/null}/orchestrator.log" >&3; }
REPO_ROOT="${TTAW_P3C_REPO:-$(cd "$SELF/../.." && pwd)}"
TT_IMAGE="$PIN_TT_IMAGE"
PARAM_SRC="$TTAW_HOME/aw_ws_tt/src/universe/autoware_universe/perception/autoware_tensorrt_bevdet/config/bevdet.param.yaml"
TTURL="http://tt-model-bevdet-p150-default:20000"      # the container name of the package's one serve profile (VERIFIED with the tt-model resolver, no chip touched)
[ -z "$FAKE" ] || TTURL="http://$PFX-fake:20000"
FAKE_HOST_URL="http://127.0.0.1:20011"                 # the fake server's published port on the host (20000 belongs to the chip's tenant, never used by a fake)

# ---------------------------------------------------------------------------------------------------------------------------------------- the plan (also for --dry-run)
plan() {
  local c role seq
  echo "# plan (nothing is started and nothing is written by --dry-run)"
  echo "session: ${SESSION:-p3c_<UTC>}   cells: $CELLS (both GATED)   fake server: ${FAKE:-no (the real chip window)}   TT url: $TTURL   frozen copy: \$TTAW_HOME/tmp/frozen_p3c_<session>"
  echo "criteria: docs/phase3/bevdet-criteria.md; report: phase3c_report.py (hashes: phase3c_report.py --crit-hash); pair list: phase3c_report.py --pairs; numbers (deadlines, rates, threads): phase3c_report.py --print-crit"
  echo "0. PREFLIGHT (read-only; also in 'all'): pins of the images, patch, library, ONNX, engines, bags, 12 baselines AND of $(echo "$CRITERIA_FILES" | wc -w) criteria / measurement-chain files (frozen copy against the pins), the commit check, the hash prefixes in the docs, the tag p3c-freeze diff, the selftests, the load, the disk, the other stacks, no replay container in the way, the bevdet weights in the Hugging Face cache, the planner server state"
  echo "   load gate: 1-minute load average <= $LOAD_LIMIT, waits up to $LOAD_WAIT s, before the chip is taken and before every run (the load is logged at every gate); $([ "$ACCEPT_LOAD" = 1 ] && echo "--accept-load given: a load above the limit is accepted and recorded as a numeric deviation" || echo "a load above the limit after the wait refuses (exit 4)")"
  for c in $CELLS; do seq="$(seq_of "$c")"
    echo "1. ADOPT $c: b32=$TRT_PREP/p${seq}_fp32_t0.1_r1  b32_r2..r4=$TRT_B32/p${seq}_fp32_t0.1_r{2,3,4}  b16=$TRT_PREP/p${seq}_fp16_t0.1_r1  b16_r2=...r2   (symlinks under <session>/baselines/$c/, bboxes.jsonl sha256 checked against the pins)"
  done
  if [ "$DO_REF" = 1 ]; then for c in $CELLS; do
    echo "2. REFS  $c: docker run $TT_IMAGE ref_bevdet_cpu.py --transport lossless | jpeg:95   and   ref_bevdet_bf16.py --transport lossless | jpeg:95   (no --device; roles ref, ref_j95, bf16, bf16_j95)"; done
    echo "   contract-check request material: exported to \$TTAW_HOME/tmp/p3c/contract_frames when missing (npy and jpeg95 of $(bag_of "${CELLS%% *}"), npy_first of the second bag)"; fi
  if [ -z "$FAKE" ]; then
    echo "3. CHIP WINDOW: $([ "$STOP_VIZ" = 1 ] && echo "docker stop -t 30 ttaw-aw-viz (only if it is running); ")$([ "$STOP_DP" = 1 ] && echo "ttserve.sh stop diffusion-planner (only if its container is RUNNING; the stop and the restart command are written to <session>/owner_stopped.txt first); ")$([ "$USE_RUNNING" = 1 ] && echo "(use the running server)" || echo "ttserve.sh start bevdet --wait $SERVER_WAIT --attach-net ttaw")"
    echo "   server-side GPU evidence during the window: docker inspect of the server container (Devices, DeviceRequests) and a host sample every 3 s of its pids against nvidia-smi (criterion d)"
  else echo "3. REHEARSAL server: a fake container $PFX-fake (bevdet_contract_server.py --model $FAKE) on 127.0.0.1:20011, no chip"; fi
  echo "   bevdet_contract_check.sh --first --kind ${FAKE:-chip} --url $([ -n "$FAKE" ] && echo "$FAKE_HOST_URL" || echo "http://127.0.0.1:20000") --bag $(bag_of "${CELLS%% *}") --out <session>/contract/check   (the FIRST client; exit 7 on a FAIL: window stopped)"
  echo "   deadline rule (before any replay, once per session): idle round trip p99 > $D_DEADLINE_IDLE ms -> tt.request_timeout_ms $D_DEADLINE_CAP, else $JPEG_TIMEOUT$([ "$JPEG_TIMEOUT_SET" = 1 ] && echo " (fixed by option: no rule)")"
  [ -n "$FAKE" ] || [ "$USE_RUNNING" = 1 ] || echo "   ttserve.sh smoke bevdet -n 1   (warm-up)"
  for c in $CELLS; do
    echo "   $c lossless_1, lossless_2: make_tt_bevdet_param.py --backend tt --server-url $TTURL --timeout-ms $LOSSLESS_TIMEOUT --image-format npy --score-threshold 0.1 ; replay_bevdet.sh $(bag_of "$c") --backend tt --param-file <that> --tt-url $TTURL --rate $LOSSLESS_RATE --settle $LOSSLESS_SETTLE --out <session>/replay/${c}__tt_lossless_{1,2}"
    echo "   $c jpeg_1, jpeg_2:         make_tt_bevdet_param.py --backend tt --server-url $TTURL --timeout-ms <rule: $JPEG_TIMEOUT or $D_DEADLINE_CAP> --image-format jpeg --jpeg-quality 95 --score-threshold 0.1 ; replay_bevdet.sh $(bag_of "$c") --backend tt --param-file <that> --tt-url $TTURL --rate $JPEG_RATE --settle $JPEG_SETTLE --out <session>/replay/${c}__tt_jpeg_{1,2}"
  done
  [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] && echo "   ttserve.sh stop bevdet"
  [ -z "$FAKE" ] && [ "$STOP_DP" = 1 ] && echo "   after the window, on every exit path: $([ "$RESTART_DP" = 1 ] && echo "ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw (only if THIS session stopped a running planner; the manual command is logged BEFORE the attempt; the stop and the restart run in their own session so a second Ctrl-C cannot cut them)" || echo "NOTE lines: the planner stopped by this session is NOT restarted (no --restart-dp-server)")"
  [ -z "$FAKE" ] && [ "$STOP_VIZ" = 1 ] && echo "   RViz (ttaw-aw-viz) is never restarted by this script"
  echo "4. report: bevdet_compare.sh per cell with $(python3 -I "$SELF/phase3c_report.py" --pairs | wc -l) pairs, bevdet_trt_guard.py compare (tt_lossless_2:tt_lossless_1, tt_jpeg_2:tt_jpeg_1), phase3c_report.py"
  echo "   exit 2 when a planned item (6 baselines, 4 references, 4 TT runs per cell) has no completed result at the end"
  echo "   expected chip hold: cold boot (card 158 s, unmeasured here) + contract check about 4 min + per cell (2 lossless runs of about 2.5 min at 0.2x, 2 JPEG runs of about 1 min) about 7.5 min = 25 to 35 min for the two cells"
}
if [ "$DRYRUN" = 1 ]; then plan; exit 0; fi
if [ "$PRINT_PINS" = 1 ]; then      # read-only: docker inspect and file hashes; the output is the content of phase3c_pins.sh
  md="$AUTOWARE_DATA/ml_models/tensorrt_bevdet"
  echo "#!/usr/bin/env bash"
  echo "# phase3c_pins.sh - what the Phase 3c criteria were frozen against (sourced by phase3c_matrix.sh). Generated by: phase3c_matrix.sh --print-pins, $(date -u +%FT%TZ), git HEAD $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null)."
  echo "# REGENERATE after the last change to patch 0004 or the last rebuild of aw_ws_tt, BEFORE the commit that freezes the window; preflight refuses a real window when anything observed differs."
  echo "PIN_AW_IMAGE_ID=\"$(docker image inspect "$AW_IMAGE" -f '{{.Id}}' 2>/dev/null)\"        # $AW_IMAGE"
  echo "PIN_TT_IMAGE=\"$PIN_TT_IMAGE\""
  echo "PIN_TT_IMAGE_ID=\"$(docker image inspect "$PIN_TT_IMAGE" -f '{{.Id}}' 2>/dev/null)\""
  echo "PIN_PATCH_SHA=\"$(sha256sum "$REPO_ROOT/overlay/patches/0004-bevdet-tt-backend.patch" 2>/dev/null | cut -d' ' -f1)\"                 # overlay/patches/0004-bevdet-tt-backend.patch"
  echo "PIN_LIB_SHA=\"$(sha256sum "$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_bevdet/lib/libautoware_tensorrt_bevdet_component.so" 2>/dev/null | cut -d' ' -f1)\"                   # installed libautoware_tensorrt_bevdet_component.so of aw_ws_tt (a rebuild with the same patch is a WARN)"
  echo "PIN_ONNX_SHA=\"$(sha256sum "$md/bevdet_one_lt_d.onnx" 2>/dev/null | cut -d' ' -f1)\""
  echo "PIN_ENGINE_FP16_MD5=\"$(md5sum "$md/bevdet_one_lt_d.engine_fp16.engine" 2>/dev/null | cut -d' ' -f1)\""
  echo "PIN_ENGINE_FP32_MD5=\"$(md5sum "$md/bevdet_one_lt_d.engine_fp32.engine" 2>/dev/null | cut -d' ' -f1)\""
  printf 'declare -A PIN_BAG_DB3=('; for q in 019 090; do printf ' [%s]="%s"' "$q" "$(sha256sum "$BAGS_DIR/pandaset_${q}_bevdet/pandaset_${q}_bevdet.db3" 2>/dev/null | cut -d' ' -f1)"; done; echo ' )'
  echo "declare -A PIN_BASELINE=(      # <seq>:<role> -> sha256 of bboxes.jsonl of the accepted TensorRT run (b32 = the gating baseline)"
  for q in 019 090; do for r in $BASELINE_ROLES; do echo "  [$q:$r]=\"$(sha256sum "$(baseline_dir "p$q" "$r")/bboxes.jsonl" 2>/dev/null | cut -d' ' -f1)\""; done; done
  echo ")"
  echo "declare -A PIN_BASELINE_DB3=(  # <seq>:<role> -> sha256 of replay_bag/replay_bag_0.db3 of the same run (the gated numbers are read from the db3 by compare_detections.py, not from bboxes.jsonl: revision 3, S2-F10)"
  for q in 019 090; do for r in $BASELINE_ROLES; do echo "  [$q:$r]=\"$(sha256sum "$(baseline_dir "p$q" "$r")/replay_bag/replay_bag_0.db3" 2>/dev/null | cut -d' ' -f1)\""; done; done
  echo ")"
  echo "declare -A PIN_FILE_SHA=(      # B1: sha256 of every file of the measurement chain and the criteria (phase3c_report.py --print-files; this pins file itself and the docs excluded): preflight compares the FROZEN copy against these"
  for f in $CRITERIA_FILES; do
    case "$f" in scripts/autoware/phase3c_pins.sh|docs/*) continue ;; scripts/*) fp="$SELF/../${f#scripts/}" ;; *) fp="$REPO_ROOT/$f" ;; esac
    echo "  [\"$f\"]=\"$(sha256sum "$fp" 2>/dev/null | cut -d' ' -f1)\""
  done
  echo ")"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------------------------------------- session, frozen copy
[ -n "$SESSION" ] || SESSION="p3c_$(date -u +%Y%m%dT%H%M%SZ)"
[[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--session must be a plain name"
SDIR="$TTAW_HOME/logs/phase3c/$SESSION"
if [ -d "$SDIR" ] && [ "$RESUME" = 0 ] && [ -e "$SDIR/runs.jsonl" ]; then die "$SDIR holds runs already: continue it with --resume (or pick another --session)"; fi
if [ "$RESUME" = 1 ] && [ ! -d "$SDIR" ]; then die "--resume but $SDIR does not exist"; fi
FROZEN="$TTAW_HOME/tmp/frozen_p3c_$SESSION"
if [ "${TTAW_P3C_FROZEN:-0}" != 1 ]; then
  mkdir -p "$TTAW_HOME/tmp" "$SDIR"
  if [ "$REFREEZE" = 1 ] && [ -d "$FROZEN" ]; then mv "$FROZEN" "$FROZEN.old.$(date -u +%s)"; fi
  if [ ! -d "$FROZEN/scripts" ]; then
    mkdir -p "$FROZEN" && cp -a "$SELF/.." "$FROZEN/scripts" && find "$FROZEN/scripts" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
    (cd "$FROZEN/scripts" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1) >"$FROZEN/scripts.tree.sha256"
    echo "frozen copy $FROZEN/scripts taken $(date -u +%FT%TZ) from $SELF (tree sha256 $(cat "$FROZEN/scripts.tree.sha256"))" >>"$SDIR/orchestrator.log"
  fi
  exec env TTAW_P3C_FROZEN=1 TTAW_P3C_REPO="$REPO_ROOT" bash "$FROZEN/scripts/autoware/phase3c_matrix.sh" "${ORIG_ARGS[@]}"
fi
SD="$SELF"
mkdir -p "$SDIR"/{replay,ref,compare,contract,server,console,params,baselines}
echo "$(date -u +%FT%TZ) ${ORIG_ARGS[*]}" >>"$SDIR/commands.txt"
echo "$(date -u +%FT%TZ) ttserve.sh in use: ${TTAW_P3C_TTSERVE:-$SD/../tt/ttserve.sh}" >>"$SDIR/orchestrator.log"
RUNS="$SDIR/runs.jsonl"; DEVS="$SDIR/deviations.txt"; touch "$RUNS" "$DEVS"
DECISION="$SDIR/contract/deadline_decision.txt"      # M7: the deadline rule is decided ONCE per session, from the first contract check, and kept by every later invocation and window
if [ "$JPEG_TIMEOUT_SET" = 0 ] && [ -s "$DECISION" ]; then JPEG_TIMEOUT="$(cat "$DECISION")"; fi
export TTAW_AW_QUIET=1
[ "$ALLOW_OTHER" = 0 ] || export TTAW_SIM_ALLOW_OTHER_STACKS=1
devi() { grep -qxF -- "$1" "$DEVS" 2>/dev/null || echo "$1" >>"$DEVS"; }
devn() { devi "[numeric] $1"; }      # a departure that changes a number, a deadline, a rate, an instrument or the way a result is chosen: the report's headline says NOT UNDER PRE-REGISTERED CONDITIONS (M5)
FAKE_LABEL="$FAKE"; [ -n "$FAKE_LABEL" ] || [ -z "${TTAW_P3C_TTSERVE:-}" ] || FAKE_LABEL="ttserve-test-hook"      # the manifest (and so the report) says it when a fake ttserve.sh stood in for the chip
[ -z "$FAKE" ] || devn "REHEARSAL: the TT server is a fake ($FAKE), no chip was used; the TT side of this session is NOT a TT result"
[ -z "${TTAW_P3C_TTSERVE:-}" ] || devn "TEST HOOK: TTAW_P3C_TTSERVE=$TTAW_P3C_TTSERVE stood in for scripts/tt/ttserve.sh: the chip was not used; the TT side of this session is NOT a TT result"
[ -z "${TTAW_P3C_CONTRACT_KIND:-}" ] || devn "TEST HOOK: TTAW_P3C_CONTRACT_KIND=$TTAW_P3C_CONTRACT_KIND labels the contract check's server kind: criterion k is not the chip's"
[ "$ALLOW_OTHER" = 0 ] || devi "started next to other ttaw-aw-* containers ($(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)): the host CPU is shared, the rate and latency figures are not a benchmark"
[ "$FAKE" != reference ] || [ "$JPEG_RATE" = 1.0 ] || devi "REHEARSAL option: the JPEG pass runs at --rate $JPEG_RATE with a $JPEG_TIMEOUT ms deadline because the fake server (the fp32 CPU reference behind the real app) needs about 1 s per request"
[ -n "$FAKE" ] || same_num "$JPEG_RATE" "$D_JPEG_RATE" || devn "JPEG pass at --rate $JPEG_RATE instead of $D_JPEG_RATE (option)"
same_num "$LOSSLESS_RATE" "$D_LOSSLESS_RATE" || devn "lossless pass at --rate $LOSSLESS_RATE instead of $D_LOSSLESS_RATE (option)"
same_num "$LOSSLESS_TIMEOUT" "$D_LOSSLESS_TIMEOUT" || devn "lossless deadline $LOSSLESS_TIMEOUT ms instead of $D_LOSSLESS_TIMEOUT (option)"
[ "$JPEG_TIMEOUT_SET" = 0 ] || [ -n "$FAKE" ] || devn "JPEG deadline fixed to $JPEG_TIMEOUT ms by option (the deadline rule was not applied)"
# every other option that differs from its default is recorded too (M5): the numeric ones change the instrument, the way a result is chosen or the conditions of the run
[ "$NO_PREFLIGHT" = 0 ] || devn "--no-preflight: this invocation ran NO preflight (no pin, no commit check, no selftest, no hash check): every pin is unchecked"
[ "$DO_REF" = 1 ] || devn "--no-ref: this invocation did not re-run the CPU references (the floors' drift check uses whatever references the session holds)"
same_num "$REF_THREADS" "$D_REF_THREADS" || devn "--ref-threads $REF_THREADS instead of $D_REF_THREADS: the floors were measured at $D_REF_THREADS threads and the proxy's recall moves by 0.011 between 1 and 16"
[ "$USE_RUNNING" = 0 ] || devn "--use-running-server: the server was not started by this session (not the first client of a fresh boot, boot time and the cold first request unmeasured, the server build is identified by its model name only)"
[ "$REFREEZE" = 0 ] || devn "--refreeze: a new frozen copy of scripts/ was taken in the middle of the session"
same_num "$LOAD_LIMIT" 3.0 || devn "--load-limit $LOAD_LIMIT instead of 3.0"
same_num "$RUN_TIMEOUT" 900 || devn "--run-timeout $RUN_TIMEOUT instead of 900"
same_num "$SETTLE" 5 || devn "--settle $SETTLE instead of 5"
same_num "$LOSSLESS_SETTLE" 15 || devn "--lossless-settle $LOSSLESS_SETTLE instead of 15"
same_num "$JPEG_SETTLE" 10 || devn "--jpeg-settle $JPEG_SETTLE instead of 10"
same_num "$INFRA_RETRIES" 1 || devn "--infra-retries $INFRA_RETRIES instead of 1"
same_num "$MAX_INFRA_FAIL" 2 || devn "--max-infra-failures $MAX_INFRA_FAIL instead of 2"
[ "$BAGS_DIR" = "$D_BAGS_DIR" ] || devn "--bags-dir $BAGS_DIR instead of $D_BAGS_DIR"
[ "$TRT_PREP" = "$D_TRT_PREP" ] || devn "--trt-prep-root $TRT_PREP instead of $D_TRT_PREP"
[ "$TRT_B32" = "$D_TRT_B32" ] || devn "--trt-b32-root $TRT_B32 instead of $D_TRT_B32"
[ "$CELLS" = "p019 p090" ] || devi "--cells \"$CELLS\": a gated cell is not run, the exit condition cannot be PASS"
same_num "$MIN_DISK_GB" 20 || devi "--min-disk-gb $MIN_DISK_GB instead of 20"
same_num "$SERVER_WAIT" 1500 || devi "--server-wait $SERVER_WAIT instead of 1500"
same_num "$LOAD_WAIT" 180 || devi "--load-wait $LOAD_WAIT instead of 180"
for _r in $RERUN_IDS; do devn "--rerun $_r: an EXTRA attempt of a completed item (the first completed attempt is the run; this one is reported as discarded)"; done
[ "$STOP_VIZ" = 0 ] || devi "--stop-viz given: the owner's RViz stack is stopped (if it is running) before the chip window and not restarted"
[ "$STOP_DP" = 0 ] || devi "--stop-dp-server given: the planner server is stopped (if its container is running) before the chip window$([ "$RESTART_DP" = 1 ] && echo " and restarted after it (--restart-dp-server)")"
[ "$RESUME" = 0 ] || devi "--resume given at $(date -u +%FT%TZ): items with a result are skipped"
# the sessions's host: the CPU model is part of the instrument (the floors move with the thread count and the CPU)
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/^Model name/ { gsub(/^ +/, "", $2); print $2; exit }')"

# ---------------------------------------------------------------------------------------------------------------------------------------- bookkeeping
record() {   # ID CELL ROLE KIND STATUS ATTEMPT RC DIR REASON
  python3 -I -c 'import json, sys, time
i, cell, role, kind, status, att, rc, d, why = sys.argv[1:10]
print(json.dumps({"id": i, "cell": cell, "role": role, "kind": kind, "status": status, "attempt": int(att), "rc": int(rc), "dir": d, "reason": why, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))' "$@" >>"$RUNS"
}
have_result() {   # ID -> 0 when ANY attempt of the run is completed (ok or bad_result): the first completed attempt is the run (M6); a later record never undoes it
  python3 -I -c 'import json, sys
sys.exit(0 if any(json.loads(line)["id"] == sys.argv[2] and json.loads(line)["status"] in ("ok", "bad_result") for line in open(sys.argv[1])) else 1)' "$RUNS" "$1"
}
is_rerun() { case "$RERUN_IDS" in *" $1 "*) return 0 ;; esac; return 1; }
skip_item() { have_result "$1" && ! is_rerun "$1"; }      # 0 = the item has its result and no --rerun asks for another attempt
out_for() {   # ID BASE_DIR -> where this attempt writes: the base directory, or <base>.rerunN when the item has a result already (the first attempt's directory is never touched)
  if have_result "$1" && is_rerun "$1"; then echo "$2.rerun$(( $(attempts "$1") + 1 ))"; else echo "$2"; fi
}
attempts() { python3 -I -c 'import json, sys
print(sum(1 for line in open(sys.argv[1]) if json.loads(line)["id"] == sys.argv[2]))' "$RUNS" "$1"; }
settings_json() {   # the numbers this session ran with (read by the report)
  python3 -I -c 'import json, sys
j, lo, rate, fake, thr, cpu = sys.argv[1:7]
json.dump({"jpeg_timeout_ms": int(j), "lossless_timeout_ms": int(lo), "jpeg_rate": float(rate), "fake_server": fake or None, "ref_threads": int(thr), "cpu_model": cpu or None}, open(sys.argv[7], "w"))' "$JPEG_TIMEOUT" "$LOSSLESS_TIMEOUT" "$JPEG_RATE" "${FAKE_LABEL:-}" "$REF_THREADS" "${CPU_MODEL:-}" "$SDIR/settings.json"
}
finalize_manifest() {
  python3 -I - "$RUNS" "$DEVS" "$SDIR" "$SESSION" "${FAKE_LABEL:-}" <<'PY'
import json, os, sys
runs_p, devs_p, sdir, session, fake = sys.argv[1:6]
by_id, order, first_t = {}, [], None
for line in open(runs_p):
    r = json.loads(line)
    if r["id"] not in by_id:
        order.append(r["id"])
    by_id.setdefault(r["id"], []).append(r)
    first_t = first_t or r.get("t_utc")
# M6 (pre-registered): the FIRST completed attempt (ok or bad_result) of an id is the run; every other record is a discarded attempt, listed beside it and never a replacement.
# An id without a completed attempt is represented by its last record (infra_failed / interrupted).
runs, discarded = [], []
for i in order:
    recs = by_id[i]
    done = [r for r in recs if r["status"] in ("ok", "bad_result")]
    chosen = done[0] if done else recs[-1]
    runs.append(chosen)
    discarded += [{k: r.get(k) for k in ("id", "attempt", "status", "reason", "dir", "t_utc")} for r in recs if r is not chosen]
man = {"session": session, "fake_server": fake or None, "runs": runs, "runs_discarded": discarded, "deviations": [l.strip() for l in open(devs_p) if l.strip()], "started_utc": first_t}
for name in ("settings.json", "criteria_commit.txt", "criteria_diff_vs_freeze_tag.txt"):
    p = os.path.join(sdir, name)
    if os.path.isfile(p):
        if name.endswith(".json"):
            man.update({k: v for k, v in json.load(open(p)).items() if k != "fake_server"})
        elif name == "criteria_commit.txt":
            man["criteria_commit"] = open(p).read().strip()
        else:
            man["criteria_diff_vs_freeze_tag"] = open(p).read().strip()[:600]
json.dump(man, open(sdir + "/manifest.json", "w"), indent=1)
print("manifest.json: %d runs, %d discarded attempts" % (len(runs), len(discarded)))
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
    print("bad_result")          # the NODE failed (died, never came up, wrong backend): a result, see replay_bevdet_inside.sh
elif rc == 0:
    print("ok")
elif rc in (6, 7):
    print("bad_result")          # nothing recorded / the player timed out: the run happened and the result is bad
else:
    print("infra_failed")' "$1" "$2"
}
CUR_ID=""; CUR_CELL=""; CUR_ROLE=""; CUR_KIND=""; CUR_ATT=0; CUR_OUT=""
SERVER_UP=0; DP_STOPPED=0; VIZ_STOPPED=0; FAKE_OWNED=0; STOPPING=0; CHILD=""; INFRA_STREAK=0; HAS_RUNS=0; OWNER_RESTORED=0; PLANNER_FAILED=0; PLANNER_DOWN_AT_START=0; NOTES_DONE=0
run_detached() {   # CMD... : run in its OWN SESSION (setsid -w), stdin closed. A terminal Ctrl-C goes to the foreground process group; a ttserve.sh stop / start that must run to the end (the chip release, the planner restart) is
  env --default-signal=PIPE setsid -w "$@" </dev/null 3>&-      # not in it, so it cannot be cut in half (S1-B1). Not `trap ''` for INT: an ignored signal would be inherited and ttserve's holder could no longer trap INT.
}      # R3-1: this script ignores SIGPIPE (below); the children get the default back (`env --default-signal=PIPE`, which leaves every other signal as it was: an ASYNCHRONOUS child still ignores INT and QUIT as before, a subshell + exec would not), so `yes | head` style pipelines of the tools behave as they always did
PLANNER_CTR="tt-model-diffusion-planner-p150-default"
[ -z "${TTAW_P3C_TTSERVE:-}" ] || PLANNER_CTR="${TTAW_P3C_PLANNER_CTR:-$PLANNER_CTR}"      # TEST HOOK, honoured only together with TTAW_P3C_TTSERVE (a fake ttserve.sh): a dummy container stands in for the owner's planner, so that a test can never touch the real one
VIZ_CTR="ttaw-aw-viz"
[ -z "${TTAW_P3C_TTSERVE:-}" ] || VIZ_CTR="${TTAW_P3C_VIZ_CTR:-$VIZ_CTR}"      # TEST HOOK (R3-14), same rule: a dummy container stands in for the owner's RViz container, so that a rehearsal with --stop-viz can never stop the real one
TTSERVE_ABS="$REPO_ROOT/scripts/tt/ttserve.sh"      # for the commands printed for a human (R3-13a: absolute, so that they can be pasted from any directory)
PLANNER_START="$TTSERVE_ABS start diffusion-planner --wait 1500 --attach-net ttaw"
note_owner() { echo "$(date -u +%FT%TZ) $*" >>"$SDIR/owner_stopped.txt" 2>/dev/null; return 0; }
planner_restart() {   # the planner server back, on every exit path; the manual command is logged BEFORE the attempt, so an aborted attempt still leaves the instruction (S1-B1)
  local rc=0 h
  log "NOTE (in case this restart is interrupted or fails): to bring the planner server back by hand: $PLANNER_START"
  note_owner "restart of the planner server STARTED (session $SESSION); if it did not finish: $PLANNER_START"
  mkdir -p "$SDIR/server" 2>/dev/null
  run_detached "$TTSERVE" start diffusion-planner --wait 1500 --attach-net ttaw >"$SDIR/server/ttserve_start_diffusion_planner.log" 2>&1 || rc=$?
  if [ "$rc" = 0 ] || [ "$rc" = 4 ]; then      # 4 = READY but the network attach failed (run_rviz_sim.sh does the same): attach again by hand, harmless when attached already (S1-m12)
    [ "$rc" = 0 ] || log "the planner server is READY but ttserve.sh could not attach it to the docker network ttaw (exit 4): attaching it by hand"
    [ -n "${TTAW_P3C_TTSERVE:-}" ] || docker network connect ttaw "$PLANNER_CTR" >/dev/null 2>&1 || true
    h="$(curl -fsS -m 5 "$HOST_URL/health" 2>/dev/null)"      # captured first: no `curl | grep -q` under pipefail
    log "the Diffusion Planner server was restarted (ttserve.sh exit $rc); /health on $HOST_URL: ${h:-no answer}"
    note_owner "restart of the planner server FINISHED: ttserve.sh exit $rc, /health: ${h:-no answer}"
  else
    PLANNER_FAILED=1      # R3-3: the exit code says so (9 when nothing else failed) and the last lines of the log repeat the command
    log "WARNING: the planner server did not come back (ttserve.sh exit $rc, $SDIR/server/ttserve_start_diffusion_planner.log); start it by hand: $PLANNER_START"
    note_owner "restart of the planner server FAILED (exit $rc): $PLANNER_START"
  fi
}
# What this session stopped for the chip window goes back, ON EVERY EXIT PATH (the normal end, a failed stage, an interrupt): after the bevdet server has released the chip, the Diffusion Planner server is
# restarted when --restart-dp-server was given, and the NOTE lines say what the owner has to do for whatever is not restarted (RViz never is). Idempotent, EXCEPT that a refusal because the bevdet server may still hold the chip
# is not final: the cleanup tries to stop the server once more and calls this again (S1-B3).
restore_owner() {
  [ "$OWNER_RESTORED" = 0 ] || return 0
  OWNER_RESTORED=1
  if [ "$DP_STOPPED" = 1 ]; then
    if [ "$RESTART_DP" = 1 ] && [ "$SERVER_UP" = 1 ]; then
      OWNER_RESTORED=0
      log "WARNING: the bevdet server is still marked up (THE CHIP MAY BE HELD): the Diffusion Planner server is NOT restarted; by hand: $TTSERVE_ABS stop bevdet, then $PLANNER_START"
      note_owner "the planner server was NOT restarted because the bevdet server may still hold the chip: $TTSERVE_ABS stop bevdet, then $PLANNER_START"
    elif [ "$RESTART_DP" = 1 ]; then
      log "--restart-dp-server: $PLANNER_START"
      planner_restart
    else
      log "NOTE: the Diffusion Planner server was stopped by this session and is NOT restarted: $PLANNER_START"
    fi
  fi
  if [ "$VIZ_STOPPED" = 1 ]; then log "NOTE: the owner's RViz container $VIZ_CTR was stopped by --stop-viz and is NOT restarted by this script (what it was running: $SDIR/owner_stopped.txt; usually scripts/autoware/run_rviz_sim.sh --backend tt, with the flags the owner used)"; fi
}
final_notes() {   # R3-3, R3-13b: the LAST lines of every run that stopped something of the owner's: what is still to be done by hand (once; the normal end calls it, an interrupted run gets it from cleanup)
  [ "$NOTES_DONE" = 0 ] || return 0
  NOTES_DONE=1
  if [ "$PLANNER_FAILED" = 1 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server was NOT restored (the restart failed or was cut: $SDIR/server/ttserve_start_diffusion_planner.log). After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ] && [ "$SERVER_UP" = 1 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server is DOWN and the bevdet server may still hold the chip. After 'source $REPO_ROOT/scripts/env.sh': $TTSERVE_ABS stop bevdet ; then $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ] && [ "$RESTART_DP" = 0 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server was stopped by this session and is not restarted (no --restart-dp-server). After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ]; then log "the Diffusion Planner server was stopped by this session and restarted (details above)"
  elif [ "$PLANNER_DOWN_AT_START" = 1 ]; then log "NOTE: the Diffusion Planner server was already DOWN when the window opened and this session did not start it. After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"; fi
  if [ "$VIZ_STOPPED" = 1 ]; then log "OWNER ACTION NEEDED: the RViz container $VIZ_CTR was stopped by --stop-viz and is not restarted by this script: what it was running is in $SDIR/owner_stopped.txt (usually scripts/autoware/run_rviz_sim.sh --backend tt)"; fi
  return 0
}
cleanup() {
  trap '' PIPE      # R3-1 (again, for the case that the trap above was reset): nothing below may die of SIGPIPE
  # a second Ctrl-C / TERM / HUP must not abort the release and the restart half-way (S1-B1): log it and carry on. The two children that matter run in their own session (run_detached).
  trap 'log "signal ignored: the cleanup (chip release, planner restart) is in progress and runs to the end"' INT TERM HUP
  STOPPING=1
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -TERM "$CHILD" 2>/dev/null
    local w; for w in $(seq 1 100); do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.1; done      # R3-8: POLL (bash reaps its own children as they end); `wait` would block for as long as a stubborn child lives
    # a child that ignores TERM (a client of the server or a replay script, never a TT lock-holder: ttserve.sh detaches that one itself) must not hold the chip release back for ever
    if kill -0 "$CHILD" 2>/dev/null; then log "the running child (pid $CHILD) ignored TERM for 10 s: KILL (it is a client, not a server holder)"; kill -KILL "$CHILD" 2>/dev/null; fi
  fi
  local c
  for c in "$PFX-replay" "$PFX-compare" "$PFX-ref"; do docker inspect "$c" >/dev/null 2>&1 && { run_detached docker stop -t 30 "$c" >/dev/null 2>&1; run_detached docker rm "$c" >/dev/null 2>&1; }; done
  [ -z "$CUR_ID" ] || { record "$CUR_ID" "$CUR_CELL" "$CUR_ROLE" "$CUR_KIND" interrupted "$CUR_ATT" 143 "${CUR_OUT#"$SDIR"/}" "orchestrator stopped while the run was in flight"; CUR_ID=""; }
  server_sampler_stop
  if [ "$SERVER_UP" = 2 ]; then      # R3-7: a signal arrived while the detached `ttserve.sh stop bevdet` ran: it has ended now; stop a second time only when the container is still there
    if [ "$(ctr_state "$SERVER_CTR")" = gone ]; then SERVER_UP=0; log "== CHIP RELEASED: the bevdet server is gone (the stop that was in progress when the signal arrived did it)"; else SERVER_UP=1; fi
  fi
  if [ "$SERVER_UP" = 1 ] || [ "$OWNER_RESTORED" = 0 ]; then NOTES_DONE=0; fi      # the cleanup is about to log something again (a stop that is tried once more): the notes must be the LAST lines
  if [ "$SERVER_UP" = 1 ]; then log "cleanup: releasing the chip: stopping the TT server we started"; server_stop interrupted; fi
  if [ "$FAKE_OWNED" = 1 ]; then run_detached docker rm -f "$PFX-fake" >/dev/null 2>&1 || true; fi
  restore_owner      # after the chip is released: restart the planner server (--restart-dp-server) and print the NOTE lines, also when we were interrupted
  final_notes
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
# R3-1 (BLOCKER of the third reading): when the console reader is gone (`matrix ... 2>&1 | tee con.log` and the tee dies, `| head`, a closed terminal pipe) the FIRST write to stderr killed this script with SIGPIPE; an EXIT trap
# does not run on death by a signal, so the bevdet server was never stopped and the planner never restarted. SIGPIPE is ignored from here on (a failed write is only an error return; log() still reaches orchestrator.log).
trap '' PIPE
run_child() {   # LOGFILE CMD...   background + wait so a trapped signal acts at once; sets RC
  local lf="$1"; shift
  env --default-signal=PIPE "$@" >"$lf" 2>&1 </dev/null 3>&- &
  CHILD=$!
  wait "$CHILD"; RC=$?
  CHILD=""
}
load_gate() {   # WHERE: logs the 1-minute load at every gate; waits up to --load-wait s for it to fall below the limit; --accept-load accepts what is left (a numeric deviation)
  local l t=0; l="$(cut -d' ' -f1 /proc/loadavg)"
  under() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$1" "$LOAD_LIMIT"; }
  log "load gate ${1:-}: 1-minute load average $l (limit $LOAD_LIMIT, wait up to $LOAD_WAIT s)"
  under "$l" && return 0
  while [ "$t" -lt "$LOAD_WAIT" ]; do sleep 10; t=$((t + 10)); l="$(cut -d' ' -f1 /proc/loadavg)"; under "$l" && { log "load gate ${1:-}: load fell to $l after $t s"; return 0; }; done
  if [ "$ACCEPT_LOAD" = 1 ]; then devn "host load $l above the limit $LOAD_LIMIT accepted with --accept-load at ${1:-a gate} ($(date -u +%FT%TZ))"; return 0; fi
  log "GATE: 1-minute load average $l is above $LOAD_LIMIT after $LOAD_WAIT s (--load-wait S to wait longer, or --accept-load)"; return 1
}

# ---------------------------------------------------------------------------------------------------------------------------------------- one run (with retry on infrastructure failures)
exec_run() {   # ID CELL ROLE KIND OUTDIR CMD...   (the command must write replay_meta.json into OUTDIR for the classification)
  local id="$1" cell="$2" role="$3" kind="$4" out="$5"; shift 5
  if skip_item "$id"; then log "skip $id (has a result)"; return 0; fi
  load_gate "before $id" || return 4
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
TTSERVE="${TTAW_P3C_TTSERVE:-$SD/../tt/ttserve.sh}"      # TTAW_P3C_TTSERVE: a FAKE ttserve.sh for testing the control flow without the chip
HOST_URL="${TTAW_P3C_HOST_URL:-http://127.0.0.1:20000}"    # where the HOST sees the server (the port ttserve.sh publishes)
CONTRACT_KIND="${TTAW_P3C_CONTRACT_KIND:-chip}"
server_start() {
  if [ -n "$FAKE" ]; then
    docker rm -f "$PFX-fake" >/dev/null 2>&1 || true
    docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
    local mnt=(); [ "$FAKE" != reference ] || mnt=(-v "$AUTOWARE_DATA/ml_models/tensorrt_bevdet:/ttaw_models:ro")
    docker run -d --name "$PFX-fake" --network ttaw -p "127.0.0.1:20011:20000" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS="$REF_THREADS" \
      -v "$SD:/ttaw_scripts:ro" "${mnt[@]}" "$TT_IMAGE" /ttaw_scripts/bevdet_contract_server.py --model "$FAKE" --port 20000 >/dev/null || return 1
    FAKE_OWNED=1
    local i health; for i in $(seq 1 240); do
      health="$(curl -s -m 2 "$FAKE_HOST_URL/health" 2>/dev/null)"      # captured first: no `curl | grep -q` under pipefail
      [[ "$health" == *'"ok"'* ]] && return 0; sleep 0.5; done
    return 1
  fi
  if [ "$USE_RUNNING" = 1 ]; then
    local health; health="$(curl -s -m 5 "$HOST_URL/health")"      # captured first: no `curl | grep -q` under pipefail (grep -q closing the pipe early gives curl exit 141)
    [[ "$health" == *'"bevdet-p150"'* ]] || { log "FAIL: --use-running-server but no healthy bevdet-p150 server answers on $HOST_URL"; return 1; }
    return 0
  fi
  log "== CHIP WINDOW OPENS: ttserve.sh start bevdet --wait $SERVER_WAIT --attach-net ttaw"
  SERVER_UP=1     # from here on the cleanup stops it, also when this script is interrupted DURING the boot (ttserve.sh stop waits for a boot to settle)
  local t0 t1 rc w="$(date -u +%Y%m%dT%H%M%SZ)"; t0="$(now)"
  # M7: one log per window, a resumed window does not overwrite the first boot. run_child (a background child + wait): a TERM / INT acts AT ONCE (S1: as a foreground command the trap waited for the end of the boot, up to
  # 1500 s); the cleanup then kills only this waiting `ttserve.sh start` (the lock-holder it spawned is detached and goes on) and `ttserve.sh stop bevdet` waits for the boot to settle and stops the server.
  run_child "$SDIR/server/ttserve_start.$w.log" "$TTSERVE" start bevdet --wait "$SERVER_WAIT" --attach-net ttaw; rc=$RC
  t1="$(now)"
  echo "start rc=$rc boot_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') started_utc=$(date -u +%FT%TZ) log=ttserve_start.$w.log" >>"$SDIR/server/boot.txt"
  env --default-signal=PIPE "$TTSERVE" status bevdet </dev/null 3>&- >"$SDIR/server/ttserve_status_after_start.$w.txt" 2>&1
  [ "$rc" = 0 ] || { log "FAIL: ttserve.sh start exited $rc (see $SDIR/server/ttserve_start.$w.log)"; return 1; }
  log "server ready after $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s"
}
SERVER_CTR="tt-model-bevdet-p150-default"; SERVER_SAMPLER_PID=""
[ -z "${TTAW_P3C_TTSERVE:-}" ] || SERVER_CTR="${TTAW_P3C_SERVER_CTR:-$SERVER_CTR}"      # TEST HOOK, same rule: a dummy container stands in for the bevdet server container (the gone-check of server_stop)
server_sampler_start() {   # m1: the TT SERVER container is part of criterion d: its docker inspect (devices) and a host sample every 3 s of its pids against the compute apps nvidia-smi sees
  [ -z "$FAKE" ] || return 0
  docker inspect "$SERVER_CTR" -f '{"Devices": {{json .HostConfig.Devices}}, "DeviceRequests": {{json .HostConfig.DeviceRequests}}}' >"$SDIR/server/container_devices.json" 2>"$SDIR/server/container_devices.err" || rm -f "$SDIR/server/container_devices.json"
  ( while kill -0 "$$" 2>/dev/null; do      # S1-n18: ends with the matrix (a SIGKILL of it must not leave a sampler writing every 3 s for ever)
      apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
      pids="$(docker top "$SERVER_CTR" -eo pid 2>/dev/null | tail -n +2 | tr -d ' ' | tr '\n' ' ')"
      echo "$(date +%s) apps: ${apps:-none} | container_pids: ${pids:-none}"
      sleep 3
    done ) >>"$SDIR/server/gpu_apps_server.txt" 2>&1 &
  SERVER_SAMPLER_PID=$!
}
server_sampler_stop() { if [ -n "$SERVER_SAMPLER_PID" ]; then kill "$SERVER_SAMPLER_PID" 2>/dev/null; wait "$SERVER_SAMPLER_PID" 2>/dev/null; SERVER_SAMPLER_PID=""; fi; return 0; }
ctr_state() {   # NAME -> running | exited | created | ... | gone (docker says there is no such container) | unknown (docker does not answer: treated as "may exist" by every caller)
  local o; o="$(docker inspect -f '{{.State.Status}}' "$1" 2>&1)"
  case "$o" in
    *"No such object"*|*"No such container"*) echo gone ;;
    ""|*[[:space:]]*|*Error*|*Cannot*) echo unknown ;;
    *) echo "$o" ;;
  esac
}
stop_log_clean() {   # LOG -> 0 when a failed `ttserve.sh stop` log shows NO check that says the chip may still be in use (R3-5, R3-10: a cosmetic failure is verified, not assumed): flock held, fuser, a holder still alive
  ! grep -qE '^ +\[FAIL\] +(fuser|flock)|still alive after' "$1" 2>/dev/null
}
stop_log_fails() { { grep -E '\[FAIL\]|still alive after' "$1" 2>/dev/null || true; } | cut -c1-160 | paste -sd';' - ; }
server_stop() {   # [reason]   rc 0 = the chip is released; rc != 0 and SERVER_UP stays 1 = the bevdet server container STILL EXISTS (the chip may be held): nothing may restart the planner (S1-B3)
  server_sampler_stop
  if [ -n "$FAKE" ] || [ "$USE_RUNNING" = 1 ] || [ "$SERVER_UP" != 1 ]; then return 0; fi
  docker logs --timestamps "$SERVER_CTR" >"$SDIR/server/container_bevdet.$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
  SERVER_UP=2      # R3-7: "being stopped": a signal that arrives while the detached stop runs is handled after it returns, and the cleanup then must not stop the (already gone) server a second time
  run_detached "$TTSERVE" stop bevdet >"$SDIR/server/ttserve_stop.log" 2>&1; local rc=$? st ok=0
  echo "stop rc=$rc reason=${1:-done} utc=$(date -u +%FT%TZ)" >>"$SDIR/server/boot.txt"
  if [ "$rc" != 0 ]; then
    # ttserve.sh stop also fails on a cosmetic post-stop check with the chip free: judge by the container AND by the checks that mean "the chip is in use" (R3-10). The chip is released when the container is CONFIRMED gone, or exists
    # but is not running (created / exited / dead) and the stop log shows no fuser / flock FAIL and no holder that stayed alive; any other answer (running, or docker does not answer) keeps it marked up.
    st="$(ctr_state "$SERVER_CTR")"
    case "$st" in
      gone) ok=1 ;;
      created|exited|dead) stop_log_clean "$SDIR/server/ttserve_stop.log" && ok=1 ;;
    esac
    if [ "$ok" = 1 ]; then log "WARNING: ttserve.sh stop bevdet exited $rc but the container $SERVER_CTR is $st and no check says the chip is in use: the chip is released ($SDIR/server/ttserve_stop.log; failed lines: $(stop_log_fails "$SDIR/server/ttserve_stop.log"))"
    else
      SERVER_UP=1
      log "FAIL: ttserve.sh stop bevdet exited $rc and the container $SERVER_CTR is '${st:0:80}' (failed lines: $(stop_log_fails "$SDIR/server/ttserve_stop.log")): THE CHIP MAY STILL BE HELD by the bevdet server ($SDIR/server/ttserve_stop.log); the planner server is NOT restarted; stop it with $TTSERVE_ABS stop bevdet"
      echo "stop FAILED rc=$rc container='${st:0:80}' utc=$(date -u +%FT%TZ): chip may be held" >>"$SDIR/server/boot.txt"
      return "$rc"
    fi
  fi
  SERVER_UP=0
  log "== CHIP RELEASED: ttserve.sh stop exited $rc ($SDIR/server/ttserve_stop.log)"
  return 0
}
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }      # m5: only a RUNNING container is stopped, and only what this session stopped is restarted
release_owner() {
  [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] || return 0
  if [ "$STOP_VIZ" = 1 ]; then
    if running $VIZ_CTR; then
      log "--stop-viz: docker stop -t 30 $VIZ_CTR"; devi "stopped the owner's RViz container $VIZ_CTR at $(date -u +%FT%TZ) on request (--stop-viz)"
      # S1-F8: the container is `sleep infinity`; the planning simulator, the helpers and a host-side rviz_mouse watcher were started by docker exec / run_rviz_sim.sh and `docker start` would bring back only the sleep.
      # What it was running is recorded BEFORE the stop (read-only docker and ps commands), so that the owner's stack can be started again as it was.
      {
        echo "$(date -u +%FT%TZ) RViz container $VIZ_CTR is being stopped by this session; it is NOT restarted by the script. Restart: scripts/autoware/run_rviz_sim.sh --backend tt (with the flags the owner used; they are not stored anywhere), NOT docker start (the container is 'sleep infinity')."
        echo "== docker inspect (Config.Cmd, Env, Mounts, Networks, Devices)"
        docker inspect $VIZ_CTR -f 'Cmd={{json .Config.Cmd}} Entrypoint={{json .Config.Entrypoint}}{{"\n"}}Env={{json .Config.Env}}{{"\n"}}Mounts={{range .Mounts}}{{.Source}}:{{.Destination}} {{end}}{{"\n"}}Networks={{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}{{"\n"}}Devices={{json .HostConfig.Devices}} DeviceRequests={{json .HostConfig.DeviceRequests}}' 2>&1 | cut -c1-1500
        echo "== docker top $VIZ_CTR"; docker top $VIZ_CTR -eo pid,args 2>&1 | cut -c1-400
        echo "== host processes of the RViz helpers"; ps -eo pid,args | awk '/rviz_mouse|run_rviz_sim/ && !/awk/' | cut -c1-300
      } >>"$SDIR/owner_stopped.txt" 2>&1
      VIZ_STOPPED=1      # set BEFORE the stop: an interrupt in the middle of it still gets its NOTE
      run_detached docker stop -t 30 $VIZ_CTR >/dev/null 2>&1
      if running $VIZ_CTR; then log "FAIL: $VIZ_CTR is still running after docker stop: nothing else is touched (the planner server is not stopped)"; VIZ_STOPPED=0; return 1; fi
    else log "--stop-viz: $VIZ_CTR is not running: nothing to stop"; fi
  fi
  if [ "$STOP_DP" = 1 ]; then
    if running "$PLANNER_CTR"; then
      log "--stop-dp-server: ttserve.sh stop diffusion-planner"; devi "stopped the Diffusion Planner server at $(date -u +%FT%TZ) on request (--stop-dp-server)"
      # written BEFORE the stop, so that a SIGKILL or an OOM kill of this script still leaves the exact command that gives the owner's server back
      note_owner "the Diffusion Planner server is being stopped by this session (session $SESSION); to restart it: $PLANNER_START"
      DP_STOPPED=1       # set BEFORE the stop: an interrupt in the middle of it still gets its restart / NOTE
      if ! run_detached "$TTSERVE" stop diffusion-planner >"$SDIR/server/ttserve_stop_diffusion_planner.log" 2>&1; then
        # R3-5: judged like the bevdet stop (server_stop): ttserve.sh stop also fails on a cosmetic post-stop check with the chip free. The window goes on only when the container is gone / not running AND the stop log shows no
        # check that says the chip is in use (fuser, flock, a holder that stayed alive); a planner that is still running was not stopped (nothing to restart), anything else is restarted by the exit path.
        local pst; pst="$(ctr_state "$PLANNER_CTR")"
        case "$pst" in
          gone|created|exited|dead)
            if stop_log_clean "$SDIR/server/ttserve_stop_diffusion_planner.log"; then
              log "WARNING: ttserve.sh stop diffusion-planner exited non-zero but the planner container is $pst and no check says the chip is in use (failed lines: $(stop_log_fails "$SDIR/server/ttserve_stop_diffusion_planner.log")): the window goes on"
              devi "ttserve.sh stop diffusion-planner exited non-zero (post-stop check) with the container $pst and no fuser / flock failure: the window went on at $(date -u +%FT%TZ)"
            else
              log "FAIL: could not stop the planner server cleanly: the container is $pst but the stop log says the chip may be in use ($(stop_log_fails "$SDIR/server/ttserve_stop_diffusion_planner.log")): the window is NOT opened; the planner is restarted"
              return 1
            fi ;;
          *)
            log "FAIL: could not stop the planner server (its container is '$pst')"
            [ "$pst" != running ] || DP_STOPPED=0
            return 1 ;;
        esac
      fi
    else
      # S1-B2: a planner that is not running was stopped by someone else; this session cannot know why and does NOT start it: say so loudly, in the log, the deviations and owner_stopped.txt
      log "WARNING: --stop-dp-server: the planner server container is NOT running at the start of the window (stopped by hand?): nothing is stopped and this session will NOT start it afterwards (--restart-dp-server only restarts what it stopped)"
      PLANNER_DOWN_AT_START=1
      devi "WARNING --stop-dp-server: the planner server container was not running at the start of the window: it is not restarted by this session"
      note_owner "WARNING: the planner server was already down when the window opened; it is NOT restarted by this session: $PLANNER_START"
    fi
  fi
}

# ---------------------------------------------------------------------------------------------------------------------------------------- preflight
HOLDER_RE='^tt-model-'
[ -z "${TTAW_P3C_TTSERVE:-}" ] || HOLDER_RE="^(${PLANNER_CTR}|${SERVER_CTR})\$|${TTAW_P3C_HOLDER_RE:-^\$}"      # TEST HOOK: with a fake ttserve.sh only the dummy planner / server containers (and an optional dummy pattern) count as TT holders, never the owner's real ones
other_chip_holders() {   # R3-2 / R3-4: the running containers that hold or may hold the chip and that this session may NOT stop: every tt-model-* container (the planner server is excluded only when --stop-dp-server says it is this session's to stop),
  local n d out="" dev     # and any other container that maps a /dev/tenstorrent* device. A second holder is not "the planner": the window would stop the owner's planner for nothing and the bevdet start would be refused.
  while read -r n; do
    [ -n "$n" ] || continue
    { [ "$STOP_DP" = 1 ] && [ "$n" = "$PLANNER_CTR" ]; } && continue
    [[ "$n" =~ $HOLDER_RE ]] && out="$out $n"
  done < <(docker ps --format '{{.Names}}' 2>/dev/null)
  local ids; ids="$(docker ps -q 2>/dev/null | paste -sd' ' -)"
  if [ -n "$ids" ]; then
    while read -r n d; do
      n="${n#/}"; [ -n "$n" ] || continue
      case "$d" in *tenstorrent*) ;; *) continue ;; esac
      { [ "$STOP_DP" = 1 ] && [ "$n" = "$PLANNER_CTR" ]; } && continue
      { [ -n "${TTAW_P3C_TTSERVE:-}" ] && [[ "$n" == tt-model-* ]]; } && continue      # (test hook: the owner's real containers are never judged by a rehearsal)
      case " $out " in *" $n "*) ;; *) out="$out $n" ;; esac
    done < <(docker inspect -f '{{.Name}} {{range .HostConfig.Devices}}{{.PathOnHost}}={{.PathInContainer}} {{end}}' $ids 2>/dev/null)
  fi
  echo "${out# }"
}
chip_gate() {   # 0 = the chip is free to take, 1 = refused (logged): BEFORE anything of the owner's is touched
  local sst other; sst="$(ctr_state "$SERVER_CTR")"
  if [ "$sst" != gone ]; then
    log "GATE: a bevdet server container $SERVER_CTR exists (state $sst): it is not this session's and it is not touched; the window is NOT opened and the owner's stacks are untouched. Stop it yourself ($TTSERVE_ABS stop bevdet) or use --use-running-server"
    return 1
  fi
  other="$(other_chip_holders)"
  if [ -n "$other" ]; then
    log "GATE: another container holds or may hold the chip: $other: the window is NOT opened and the owner's stacks are untouched (the planner server is the only holder --stop-dp-server stops)"
    return 1
  fi
  return 0
}
replay_blockers() {   # S1-F4: what makes replay_bevdet.sh REFUSE (exit 3, which the matrix would record as an infrastructure failure after the planner is stopped and the server booted): any RUNNING container with 'replay' in its name,
  local st nm out=""      # any other running ttaw-aw-* container (R3-9), and any container (running or not) of this session's prefix (a stale $PFX-replay of a killed run)
  while read -r st nm; do
    [ -n "$nm" ] || continue
    case "$nm" in
      "$PFX"-*) out="$out $nm($st)" ;;
      *replay*) [ "$st" != running ] || out="$out $nm($st)" ;;
      ttaw-aw-*)      # R3-9: replay_bevdet.sh also refuses while ANY other ttaw-aw-* stack runs (unless TTAW_SIM_ALLOW_OTHER_STACKS=1, which --allow-other-stacks sets); the RViz container is no obstacle when --stop-viz stops it first
        [ "$st" = running ] && [ "$ALLOW_OTHER" = 0 ] && ! { [ "$STOP_VIZ" = 1 ] && [ "$nm" = "$VIZ_CTR" ]; } && out="$out $nm($st)" ;;
    esac
  done < <(docker ps -a --format '{{.State}} {{.Names}}' 2>/dev/null)
  echo "${out# }"
}
HF_WEIGHTS="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--AutowareFoundation--tensorrt_bevdet/snapshots/391466349a1b39c93b9865364a8088110ca8d97b/bevdet_one_lt_d.onnx"      # the weights `tt-model serve` loads (manifest: repo AutowareFoundation/tensorrt_bevdet, that revision, allow_patterns bevdet_one_lt_d.onnx)
PF_FAIL=0
pf() { echo "$2 $1: $3" | tee -a "$SDIR/preflight.txt" >&2; [ "$2" != FAIL ] || PF_FAIL=1; }
pins_line() { echo "$1" >>"$SDIR/pins.txt"; }
preflight() {
  : >"$SDIR/preflight.txt"; : >"$SDIR/pins.txt"
  local c seq role d got want dv gdb
  dv="$(docker --version 2>&1)"; case "$dv" in *[Pp]odman*) pf docker FAIL "the podman shim: source scripts/env.sh" ;; *) pf docker PASS "$dv" ;; esac
  got="$(docker image inspect "$AW_IMAGE" -f '{{.Id}}' 2>/dev/null)"; pins_line "autoware image id: ${got:-missing}"
  [ "$got" = "$PIN_AW_IMAGE_ID" ] && pf image_autoware PASS "$got" || pf image_autoware FAIL "image id ${got:-missing}, pinned $PIN_AW_IMAGE_ID"
  got="$(docker image inspect "$PIN_TT_IMAGE" -f '{{.Id}}' 2>/dev/null)"; pins_line "tt image id: ${got:-missing}"
  [ "$got" = "$PIN_TT_IMAGE_ID" ] && pf image_tt PASS "$PIN_TT_IMAGE $got" || pf image_tt FAIL "$PIN_TT_IMAGE id ${got:-missing}, pinned $PIN_TT_IMAGE_ID (scripts/tt/install_tt_tooling.sh)"
  got="$(sha256sum "$REPO_ROOT/overlay/patches/0004-bevdet-tt-backend.patch" 2>/dev/null | cut -d' ' -f1)"; pins_line "patch 0004 sha256: ${got:-missing}"
  [ "$got" = "$PIN_PATCH_SHA" ] && pf patch_sha PASS "$got" || pf patch_sha FAIL "patch 0004 sha256 ${got:-missing}, pinned $PIN_PATCH_SHA"
  grep -q "^$PIN_PATCH_SHA  0004-bevdet-tt-backend.patch" "$TTAW_HOME/aw_ws_tt/overlay_patch.sha256" 2>/dev/null && pf patched_worktree PASS "aw_ws_tt/overlay_patch.sha256 records the pinned patch as the worktree's" || pf patched_worktree FAIL "aw_ws_tt/overlay_patch.sha256 does not list the pinned 0004 sha256 (overlay_sync.sh export / build_bevdet_node.sh)"
  local lib="$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_bevdet/lib/libautoware_tensorrt_bevdet_component.so"
  if [ -f "$lib" ]; then got="$(sha256sum "$lib" | cut -d' ' -f1)"; pins_line "installed component library sha256: $got"
    [ "$got" = "$PIN_LIB_SHA" ] && pf patched_lib PASS "$got" || pf patched_lib WARN "installed library sha256 $got differs from the pinned $PIN_LIB_SHA (a rebuild; the patch is the pinned one): recorded"
  else pf patched_lib FAIL "$lib is missing (scripts/autoware/build_bevdet_node.sh)"; fi
  local md="$AUTOWARE_DATA/ml_models/tensorrt_bevdet"
  got="$(sha256sum "$md/bevdet_one_lt_d.onnx" 2>/dev/null | cut -d' ' -f1)"; pins_line "onnx sha256: ${got:-missing}"; [ "$got" = "$PIN_ONNX_SHA" ] && pf onnx PASS "$got" || pf onnx FAIL "onnx sha256 ${got:-missing}, pinned $PIN_ONNX_SHA"
  got="$(md5sum "$md/bevdet_one_lt_d.engine_fp16.engine" 2>/dev/null | cut -d' ' -f1)"; pins_line "engine fp16 md5: ${got:-missing}"; [ "$got" = "$PIN_ENGINE_FP16_MD5" ] && pf engine_fp16 PASS "$got" || pf engine_fp16 FAIL "fp16 engine md5 ${got:-missing}, pinned $PIN_ENGINE_FP16_MD5 (the engines are never rebuilt)"
  got="$(md5sum "$md/bevdet_one_lt_d.engine_fp32.engine" 2>/dev/null | cut -d' ' -f1)"; pins_line "engine fp32 md5: ${got:-missing}"; [ "$got" = "$PIN_ENGINE_FP32_MD5" ] && pf engine_fp32 PASS "$got" || pf engine_fp32 FAIL "fp32 engine md5 ${got:-missing}, pinned $PIN_ENGINE_FP32_MD5"
  [ -f "$PARAM_SRC" ] && pf param_src PASS "$PARAM_SRC" || pf param_src FAIL "the stock parameter file is missing: $PARAM_SRC"
  for c in $CELLS; do seq="$(seq_of "$c")"
    if [ -f "$(bag_of "$c")/metadata.yaml" ]; then
      got="$(sha256sum "$(bag_of "$c")/pandaset_${seq}_bevdet.db3" 2>/dev/null | cut -d' ' -f1)"; pins_line "bag $c db3 sha256: ${got:-missing}"
      [ "$got" = "${PIN_BAG_DB3[$seq]}" ] && pf "bag_$c" PASS "$(bag_of "$c") db3 sha256 ${got:0:16}..." || pf "bag_$c" FAIL "db3 sha256 ${got:-missing}, pinned ${PIN_BAG_DB3[$seq]}"
    else pf "bag_$c" FAIL "missing $(bag_of "$c") (pandaset_to_bag.py --track bevdet)"; fi
    for role in $BASELINE_ROLES; do
      d="$(baseline_dir "$c" "$role")"; want="${PIN_BASELINE[$seq:$role]}"
      got="$(sha256sum "$d/bboxes.jsonl" 2>/dev/null | cut -d' ' -f1)"; pins_line "baseline $c $role bboxes.jsonl sha256: ${got:-missing}  ($d)"
      gdb="$(sha256sum "$d/replay_bag/replay_bag_0.db3" 2>/dev/null | cut -d' ' -f1)"; pins_line "baseline $c $role replay_bag_0.db3 sha256: ${gdb:-missing}"      # S2-F10: the gated numbers are read from the db3, not from bboxes.jsonl
      if [ -z "$got" ]; then pf "baseline_${c}_$role" FAIL "no bboxes.jsonl in $d"
      elif [ "${#PIN_BASELINE_DB3[@]}" = 0 ]; then pf "baseline_${c}_$role" FAIL "phase3c_pins.sh has no PIN_BASELINE_DB3 (regenerate: phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh)"
      elif [ "$got" = "$want" ] && [ -n "$gdb" ] && [ "$gdb" = "${PIN_BASELINE_DB3[$seq:$role]:-}" ] && [ -f "$d/replay_bag/metadata.yaml" ] && [ -f "$d/replay_meta.json" ]; then pf "baseline_${c}_$role" PASS "$d (bboxes.jsonl sha256 ${got:0:16}..., replay_bag_0.db3 ${gdb:0:16}...)"
      else pf "baseline_${c}_$role" FAIL "$d: bboxes.jsonl sha256 $got, pinned $want; replay_bag_0.db3 sha256 ${gdb:-missing}, pinned ${PIN_BASELINE_DB3[$seq:$role]:-none} (or replay_bag / replay_meta.json missing)"; fi
    done
  done
  # the criteria files are COMMITTED: a real window is refused while they are not
  local dirty head
  if git -C "$REPO_ROOT" rev-parse --show-toplevel >/dev/null 2>&1; then
    dirty="$(git -C "$REPO_ROOT" status --porcelain -- $CRITERIA_FILES 2>/dev/null)"
    head="$(git -C "$REPO_ROOT" rev-parse HEAD)"
    echo "HEAD $head; criteria files last changed in $(git -C "$REPO_ROOT" log -1 --format='%H %cI' -- scripts/autoware/phase3c_report.py docs/phase3/bevdet-criteria.md)" >"$SDIR/criteria_commit.txt"
    if [ -z "$dirty" ]; then pf criteria_committed PASS "the criteria files are committed and clean: $(cat "$SDIR/criteria_commit.txt")"
    elif [ "$ALLOW_UNCOMMITTED" = 1 ]; then pf criteria_committed WARN "UNCOMMITTED criteria files accepted with --allow-uncommitted (a rehearsal, not a window): $(echo "$dirty" | tr '\n' ';')"; devn "criteria and measurement-chain files uncommitted at the start (--allow-uncommitted): $(echo "$dirty" | tr '\n' ';')"
    else pf criteria_committed FAIL "the criteria files are not committed (git status): $(echo "$dirty" | tr '\n' ';') -- commit them BEFORE the window (the pre-registration), or --allow-uncommitted for a rehearsal"; fi
  else pf criteria_committed FAIL "$REPO_ROOT is not a git checkout: the commit of the criteria cannot be recorded"; fi
  # B1: the FROZEN COPY (what actually runs; it takes the working tree, dirty files included) against the per-file pins of the whole measurement chain. Docs are not pinned (the commit check and the tag cover them).
  local f fp bad="" npin=0
  if [ "${#PIN_FILE_SHA[@]}" = 0 ]; then pf file_pins FAIL "phase3c_pins.sh has no PIN_FILE_SHA (regenerate: phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh)"
  else
    for f in $CRITERIA_FILES; do
      case "$f" in scripts/autoware/phase3c_pins.sh|docs/*) continue ;; scripts/*) fp="$SD/../${f#scripts/}" ;; *) fp="$REPO_ROOT/$f" ;; esac
      got="$(sha256sum "$fp" 2>/dev/null | cut -d' ' -f1)"; pins_line "file $f sha256: ${got:-missing}"; npin=$((npin + 1))
      [ -n "$got" ] && [ "$got" = "${PIN_FILE_SHA[$f]:-}" ] || bad="$bad $f"
    done
    if [ -z "$bad" ]; then pf file_pins PASS "$npin measurement-chain files of the frozen copy ($SD) equal their pins"
    else pf file_pins FAIL "files that differ from the pins (or are missing):$bad -- regenerate the pins (phase3c_matrix.sh --print-pins > scripts/autoware/phase3c_pins.sh) only after a REVISION, and commit"; fi
  fi
  # the freeze tag: what changed in the criteria files since the commit that froze them (a REVISION must re-tag); recorded, printed by the report
  if git -C "$REPO_ROOT" rev-parse -q --verify refs/tags/p3c-freeze >/dev/null 2>&1; then
    git -C "$REPO_ROOT" diff --stat p3c-freeze -- $CRITERIA_FILES >"$SDIR/criteria_diff_vs_freeze_tag.txt" 2>&1
    if [ -s "$SDIR/criteria_diff_vs_freeze_tag.txt" ]; then pf freeze_tag WARN "the criteria files differ from the tag p3c-freeze ($(tail -n 1 "$SDIR/criteria_diff_vs_freeze_tag.txt")): a post-freeze change must be a REVISION and re-tag"
    else pf freeze_tag PASS "no difference from the tag p3c-freeze"; fi
  else echo "no tag p3c-freeze in $REPO_ROOT (the lead tags the freeze commit)" >"$SDIR/criteria_diff_vs_freeze_tag.txt"; pf freeze_tag WARN "no tag p3c-freeze: the freeze commit is not tagged, nothing to diff against"; fi
  local l; l="$(cut -d' ' -f1 /proc/loadavg)"; python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$l" "$LOAD_LIMIT" && pf load PASS "1-minute load average $l <= $LOAD_LIMIT" || pf load "$([ "$ACCEPT_LOAD" = 1 ] && echo WARN || echo FAIL)" "1-minute load average $l above $LOAD_LIMIT"
  local free; free="$(df -BG --output=avail "$TTAW_HOME" | tail -1 | tr -dc 0-9)"; [ "${free:-0}" -ge "$MIN_DISK_GB" ] && pf disk PASS "${free} GB free" || pf disk FAIL "${free:-?} GB free, need $MIN_DISK_GB"
  local stacks; stacks="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"
  local other_st=""; for c in $stacks; do [ "$STOP_VIZ" = 1 ] && [ "$c" = "$VIZ_CTR" ] || other_st="$other_st $c"; done
  if [ -z "$stacks" ]; then pf other_stacks PASS none
  elif [ "$ALLOW_OTHER" = 1 ]; then pf other_stacks WARN "running: $stacks (allowed: recorded as a deviation)"
  elif [ "$STOP_VIZ" = 1 ] && [ -z "$other_st" ]; then pf other_stacks WARN "running: $stacks (--stop-viz stops it first)"
  elif [ "$STOP_VIZ" = 1 ]; then pf other_stacks FAIL "running:$other_st besides the RViz container that --stop-viz stops: replay_bevdet.sh refuses every run while another ttaw-aw-* stack runs (stop it, or --allow-other-stacks: the host CPU is shared and the rate figures are then not a benchmark)"
  else pf other_stacks FAIL "running: $stacks (the host CPU is shared; --allow-other-stacks or --stop-viz)"; fi
  if docker network inspect ttaw >/dev/null 2>&1; then pf network_ttaw PASS "docker network ttaw exists"
  elif [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then pf network_ttaw FAIL "docker network ttaw does not exist: ttserve.sh start --attach-net ttaw refuses without it (after the planner is stopped); scripts/autoware/run.sh creates it"
  else pf network_ttaw WARN "docker network ttaw does not exist yet (run.sh creates it; the rehearsal creates it)"; fi
  if true; then      # S1-F4 (also for a bare `preflight` and for a rehearsal: replay_bevdet.sh refuses in both)
    local blk; blk="$(replay_blockers)"
    [ -z "$blk" ] && pf replay_clear PASS "no replay container is running and no container of the prefix $PFX- exists" || pf replay_clear FAIL "replay_bevdet.sh would REFUSE every run (exit 3): $blk -- let the other lane finish / remove the stale container, or use --name-prefix"
  fi
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then
    # S1-F5: `tt-model serve` downloads the weights (about 305 MB) on first use, INSIDE the window with the chip lock held and the planner stopped
    if [ -f "$HF_WEIGHTS" ] && [ "$(basename "$(readlink -f "$HF_WEIGHTS")")" = "$PIN_ONNX_SHA" ]; then pf weights_cached PASS "$HF_WEIGHTS (the cache blob is named by its sha256: the pinned ONNX of the TensorRT baselines)"
    elif [ -f "$HF_WEIGHTS" ]; then pf weights_cached FAIL "$HF_WEIGHTS is cached but its blob is $(basename "$(readlink -f "$HF_WEIGHTS")"), not the pinned ONNX $PIN_ONNX_SHA: the TT and the TensorRT runs would not share their weights"
    else pf weights_cached FAIL "the bevdet weights are not in the Hugging Face cache ($HF_WEIGHTS): the server start would download them inside the window. Prefetch (chip-free): $TTAW_HOME/venv/tt-model/bin/python -I -c \"from huggingface_hub import snapshot_download as s; print(s('AutowareFoundation/tensorrt_bevdet', revision='391466349a1b39c93b9865364a8088110ca8d97b', allow_patterns=['bevdet_one_lt_d.onnx']))\""; fi
    if [ "$STOP_DP" = 1 ]; then
      if running "$PLANNER_CTR"; then pf planner_server PASS "the planner server $PLANNER_CTR is running: --stop-dp-server stops it$([ "$RESTART_DP" = 1 ] && echo " and --restart-dp-server restarts it")"
      else pf planner_server WARN "the planner server $PLANNER_CTR is NOT running (stopped by hand?): nothing will be stopped and it will NOT be restarted by this session"; fi
    fi
  fi
  local cf="$TTAW_HOME/tmp/p3c/contract_frames" first="${CELLS%% *}"
  [ -f "$cf/$(basename "$(bag_of "$first")")/npy/frames.json" ] && [ -f "$cf/$(basename "$(bag_of "$first")")/jpeg95/frames.json" ] && pf contract_frames PASS "request material of $first is cached" || pf contract_frames WARN "request material of $first is not cached: step 2 exports it (before the chip window), else the contract check exports it with the chip held"
  (cd /tmp && python3 "$SD/compare_detections.py" --selftest --no-ros >"$SDIR/console/selftest_compare.txt" 2>&1 && python3 -I "$SD/phase3c_report.py" --selftest >"$SDIR/console/selftest_report.txt" 2>&1 \
     && python3 "$SD/test_phase3c_report.py" >"$SDIR/console/test_report.txt" 2>&1 && python3 "$SD/bevdet_contract_check.py" --selftest >"$SDIR/console/selftest_contract.txt" 2>&1) \
    && pf selftests PASS "compare_detections.py; phase3c_report.py $(tail -1 "$SDIR/console/selftest_report.txt"); test_phase3c_report.py $(tail -1 "$SDIR/console/test_report.txt"); bevdet_contract_check.py" || pf selftests FAIL "a self-test of the comparison, the report or the contract check failed (see console/selftest_*.txt, test_report.txt)"
  python3 -I "$SD/phase3c_report.py" --crit-hash >"$SDIR/console/crit_hash.txt" 2>&1 && pf crit_hash PASS "$(tr '\n' ' ' <"$SDIR/console/crit_hash.txt" | cut -c1-230)" || pf crit_hash FAIL "the CRIT or the FROZEN LOGIC block of phase3c_report.py differs from the pre-registered hash: $(tr '\n' ' ' <"$SDIR/console/crit_hash.txt" | cut -c1-230)"
  # m6: the pre-registered hash prefixes of the report are written in both documents (the hash lives in the file it protects: the documents are the second witness)
  local ch lh dmiss=""
  ch="$(awk '/^pre-registered:/ { print $2 }' "$SDIR/console/crit_hash.txt" | sed -n 1p)"; lh="$(awk '/^pre-registered:/ { print $2 }' "$SDIR/console/crit_hash.txt" | sed -n 2p)"
  for f in docs/phase3/bevdet-criteria.md docs/phase3/bevdet-backend.md; do
    for h in "$ch" "$lh"; do [ -n "$h" ] && grep -qF -- "$h" "$REPO_ROOT/$f" 2>/dev/null || dmiss="$dmiss $f:${h:-none}"; done
  done
  [ -z "$dmiss" ] && pf doc_hashes PASS "CRIT $ch and FROZEN LOGIC $lh are recorded in bevdet-criteria.md and bevdet-backend.md" || pf doc_hashes FAIL "the pre-registered hash prefixes of the report are not written in:$dmiss"
  if [ -z "$FAKE" ] && { has_cmd replay || has_cmd preflight; }; then      # R3-11: a bare `preflight` runs it too (it is read-only)
    if [ "$USE_RUNNING" = 1 ]; then pf chip SKIP "--use-running-server: the running server is used and never stopped"
    else
      # R3-4: a holder that is not the planner this session stops (a leftover bevdet server, another lane's server, any other tt-model-* or a container with the device mapped) is NOT explained away as "the planner"
      local holders="" other; other="$(other_chip_holders)"
      [ "$STOP_DP" = 1 ] && running "$PLANNER_CTR" && holders="$PLANNER_CTR"
      if [ -n "$other" ]; then pf chip FAIL "a container other than the planner server holds or may hold the chip: $other (stop it with $TTSERVE_ABS stop <model>$([ "$STOP_DP" = 0 ] && echo ", or pass --stop-dp-server for the planner server")); the window would be refused before anything is stopped"
      else
        env --default-signal=PIPE "$TTSERVE" preflight bevdet </dev/null 3>&- >"$SDIR/server/ttserve_preflight.txt" 2>&1; local rc=$?
        # S1-m11: while the planner runs, ttserve's refusal is EXPECTED but only for the checks the planner causes (a container holds the chip, the device is in use, the port is taken); any other [FAIL] (kernel module, hugepages, docker, device node, network) is a real problem
        local unexpected; unexpected="$(awk '/^  \[FAIL\]/ { print $2 }' "$SDIR/server/ttserve_preflight.txt" | { grep -vxE 'containers|fuser|port' || true; } | paste -sd' ' -)"
        if [ "$rc" = 0 ] || { [ -n "$holders" ] && [ -z "$unexpected" ] && grep -q '^  \[FAIL\]' "$SDIR/server/ttserve_preflight.txt"; }; then pf chip PASS "ttserve.sh preflight bevdet rc=$rc (read-only; $([ -n "$holders" ] && echo "the planner server is stopped by --stop-dp-server first, so its refusal (containers, fuser, port) is expected" || echo "no other holder"))"
        else pf chip FAIL "ttserve.sh preflight bevdet rc=$rc, failing checks that the planner does not explain: ${unexpected:-none (no [FAIL] line)}: $(tail -n 3 "$SDIR/server/ttserve_preflight.txt" | tr '\n' ' ' | cut -c1-240)"; fi
      fi
    fi
  elif [ -n "$FAKE" ]; then pf chip SKIP "--fake-server: the chip is not touched"; fi
  return "$PF_FAIL"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- stages
stage_adopt() {
  local c role d id
  for c in $CELLS; do
    mkdir -p "$SDIR/baselines/$c"
    for role in $BASELINE_ROLES; do
      id="${c}.$role"; d="$(baseline_dir "$c" "$role")"
      if have_result "$id"; then continue; fi      # adoption is a link: nothing to repeat (a --rerun of an adopted baseline is not a thing)
      [ -e "$SDIR/baselines/$c/$role" ] || ln -s "$(readlink -f "$d")" "$SDIR/baselines/$c/$role"
      if [ -f "$SDIR/baselines/$c/$role/replay_bag/metadata.yaml" ]; then record "$id" "$c" "$role" trt ok 1 0 "baselines/$c/$role" "adopted from $d (pre-chip run, bboxes.jsonl sha256 pinned and checked by preflight)"
      else record "$id" "$c" "$role" trt infra_failed 1 1 "baselines/$c/$role" "no replay_bag in $d"; fi
    done
  done
  return 0
}
export_frames_prep() {   # the contract check's request material, exported BEFORE the window (the same commands as bevdet_contract_check.sh, same cache)
  local bag="$1" name="$2" transport="$3" max="${4:-}" dir="$TTAW_HOME/tmp/p3c/contract_frames/$(basename "$1")/$2"
  [ ! -f "$dir/frames.json" ] || return 0
  mkdir -p "$dir"
  log "prepare the contract check's request material: $(basename "$bag") $name ($transport)"
  docker run --rm --name "$PFX-ref" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$bag:/ttaw_in:ro" -v "$SD:/ttaw_scripts:ro" -v "$dir:/ttaw_out" "$TT_IMAGE" \
    /ttaw_scripts/ref_bevdet_cpu.py --bag /ttaw_in --out /ttaw_out --transport "$transport" --export-frames ${max:+--max-frames "$max"} >"$SDIR/console/export_${name}_$(basename "$bag").txt" 2>&1
}
stage_ref() {
  local c spec name script transport rc=0 id out att
  for c in $CELLS; do
    for spec in "ref:ref_bevdet_cpu.py:lossless" "ref_j95:ref_bevdet_cpu.py:jpeg:95" "bf16:ref_bevdet_bf16.py:lossless" "bf16_j95:ref_bevdet_bf16.py:jpeg:95"; do
      name="${spec%%:*}"; script="${spec#*:}"; transport="${script#*:}"; script="${script%%:*}"
      id="${c}.$name"
      if skip_item "$id"; then log "skip $id (has a result)"; continue; fi
      HAS_RUNS=1
      for att in 1 2; do      # S1-F7: a failed reference is retried once (the window must not open without its floors)
        out="$(out_for "$id" "$SDIR/ref/$c/$name")"
        [ ! -e "$out" ] || mv "$out" "$out.old.$(date -u +%s)"
        mkdir -p "$out"
        log "RUN $id (attempt $att): $script --transport $transport in the TT image (no device)"
        run_child "$SDIR/console/$id.attempt$att.txt" docker run --rm --name "$PFX-ref" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS="$REF_THREADS" -e TTAW_IMAGE_TAG="$TT_IMAGE" \
          -v "$SD:/ttaw_scripts:ro" -v "$(bag_of "$c"):/ttaw_in:ro" -v "$AUTOWARE_DATA/ml_models/tensorrt_bevdet:/ttaw_models:ro" -v "$out:/ttaw_out" "$TT_IMAGE" \
          "/ttaw_scripts/$script" --bag /ttaw_in --out /ttaw_out --transport "$transport" --threads "$REF_THREADS" --label "$name"
        if [ "$RC" = 0 ] && [ -f "$out/detections_run.json" ]; then record "$id" "$c" "$name" ref ok "$att" 0 "${out#"$SDIR"/}" "ok"; break; fi
        record "$id" "$c" "$name" ref infra_failed "$att" "$RC" "${out#"$SDIR"/}" "exit code $RC"
        [ "$STOPPING" = 0 ] || return 130
      done
      [ "$STOPPING" = 0 ] || return 130
      have_result "$id" || { log "STOP: the CPU reference $id could not be produced (two attempts, console/$id.attempt*.txt): the chip window is NOT opened without its floors"; return 6; }
    done
  done
  local first="${CELLS%% *}" second=""; for c in $CELLS; do [ "$c" = "$first" ] || { second="$c"; break; }; done
  export_frames_prep "$(bag_of "$first")" npy lossless || { log "STOP: the contract check's request material (npy of $first) could not be exported (console/export_*.txt)"; return 6; }
  export_frames_prep "$(bag_of "$first")" jpeg95 jpeg:95 || { log "STOP: the contract check's request material (jpeg95 of $first) could not be exported"; return 6; }
  [ -z "$second" ] || export_frames_prep "$(bag_of "$second")" npy_first lossless 1 || { log "STOP: the contract check's request material (npy_first of $second) could not be exported"; return 6; }
  return 0
}
make_param() {   # OUT FORMAT TIMEOUT_MS   (jpeg q95 or npy; node threshold 0.1; the server URL; the node's own unique stream id)
  local out="$1" fmt="$2" to="$3" extra=()
  [ "$fmt" != jpeg ] || extra=(--jpeg-quality 95)
  python3 -I "$SD/make_tt_bevdet_param.py" --src "$PARAM_SRC" --dst "$out" --backend tt --server-url "$TTURL" --timeout-ms "$to" --image-format "$fmt" "${extra[@]}" --score-threshold 0.1 >"$out.log" 2>&1 \
    && sha256sum "$out" >>"$SDIR/pins.txt"
}
trt_dir() { echo "$SDIR/baselines/$1/b32"; }
stage_tt() {
  local c k pass rc=0 todo=0 blk
  # S1-F7: nothing left to run (a resumed session whose four TT runs of every cell have a result): NO window, the owner's stacks are not touched, the planner is not stopped for nothing
  for c in $CELLS; do for pass in lossless jpeg; do for k in 1 2; do skip_item "${c}.tt_${pass}_$k" || todo=1; done; done; done
  if [ "$todo" = 0 ]; then log "every TT run of every cell already has a result: no chip window is opened (--rerun ID asks for an extra attempt)"; return 0; fi
  # S1-F4: replay_bevdet.sh refuses while any replay container runs: find out BEFORE the owner's stacks are stopped and the server booted
  blk="$(replay_blockers)"
  if [ -n "$blk" ]; then log "GATE: replay_bevdet.sh would refuse every run (exit 3) because of: $blk: the window is NOT opened and the owner's stacks are untouched"; return 4; fi
  # R3-2 / R3-4: a bevdet server container that already exists, or any other container that holds the chip, refuses the window BEFORE the owner's planner is stopped (and the existing server is never stopped by this session)
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then chip_gate || return 4; fi
  load_gate "before the window opens" || { log "the host is too loaded to open the window (the chip is not taken while the host cannot serve it): --load-wait S, or --accept-load"; return 4; }      # BEFORE the chip is taken
  local windows=0; [ ! -f "$SDIR/server/boot.txt" ] || windows="$(grep -c '^start rc=' "$SDIR/server/boot.txt")"
  [ "$windows" = 0 ] || devn "a chip window number $((windows + 1)) in this session (resumed): the contract check is repeated on a fresh server, the cold boot and the first requests are measured again, the JPEG deadline of the first decision is kept"
  release_owner || return 4
  server_start || { log "FAIL: the TT server did not come up"; server_stop start_failed; return 4; }
  server_sampler_start
  # --- the contract check: the FIRST client of the real server ---
  local first="${CELLS%% *}" second=""; for c in $CELLS; do [ "$c" = "$first" ] || { second="$c"; break; }; done
  [ ! -e "$SDIR/contract/check" ] || mv "$SDIR/contract/check" "$SDIR/contract/check.old.$(date -u +%s)"      # a resumed session: the contract check is repeated on the fresh server
  local cc_args=(--first --bag "$(bag_of "$first")" --bag2 "${second:+$(bag_of "$second")}" --out "$SDIR/contract/check")
  if [ -n "$FAKE" ]; then cc_args+=(--url "$FAKE_HOST_URL" --kind "$FAKE")
  else cc_args+=(--url "$HOST_URL" --kind "$CONTRACT_KIND"); fi
  log "contract check: bevdet_contract_check.sh ${cc_args[*]}"
  rm -f "$SDIR/contract/contract.json"      # M7: a failed check must not leave the PASS of an earlier window for the report to read (criterion k)
  # S1-F6: under `timeout`, which signals the whole process group: an interrupt (or the bound) also reaches the python grandchild, it does not survive as a stray client of port 20000 after the server is stopped
  run_child "$SDIR/console/contract.txt" timeout -s TERM 1200 "$SD/bevdet_contract_check.sh" "${cc_args[@]}"
  if [ "$RC" != 0 ]; then log "FAIL: the contract check failed (exit $RC, $SDIR/contract/): the chip window is stopped"; devi "the contract check failed (exit $RC): the window was stopped before any TT replay"; server_stop contract_failed; return 7; fi
  [ ! -f "$SDIR/contract/check/contract.json" ] || cp "$SDIR/contract/check/contract.json" "$SDIR/contract/contract.json"
  # the JPEG deadline is decided HERE, from the contract check alone (a number that exists before any replay): the rule of docs/phase3/bevdet-design.md 5.3 (a). ONE decision per session (M7): the first one is kept
  if [ "$JPEG_TIMEOUT_SET" = 0 ] && [ -f "$SDIR/contract/contract.json" ]; then
    local idle_p99 rule; idle_p99="$(python3 -I -c 'import json, sys
try:
    p = json.load(open(sys.argv[1])).get("idle_roundtrip", {}).get("p99_ms")
except (OSError, ValueError):
    p = None
print("" if p is None else p)' "$SDIR/contract/contract.json")"
    rule=""
    if [ -n "$idle_p99" ] && python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$idle_p99" "$D_DEADLINE_IDLE"; then rule="$D_DEADLINE_CAP"
    elif [ -n "$idle_p99" ]; then rule="$D_JPEG_TIMEOUT"; fi
    if [ -s "$DECISION" ]; then
      log "deadline rule: the decision of the first contract check is kept: $JPEG_TIMEOUT ms (this window's idle round trip p99 ${idle_p99:-none} ms would give ${rule:-none})"
      [ -z "$rule" ] || [ "$rule" = "$JPEG_TIMEOUT" ] || devn "the deadline rule on the contract check of window $((windows + 1)) would give $rule ms (idle round trip p99 $idle_p99 ms); the first decision, $JPEG_TIMEOUT ms, is kept for the whole session"
    elif [ "$rule" = "$D_DEADLINE_CAP" ]; then
      JPEG_TIMEOUT="$D_DEADLINE_CAP"; echo "$JPEG_TIMEOUT" >"$DECISION"
      log "deadline rule: idle round trip p99 $idle_p99 ms is above $D_DEADLINE_IDLE ms: the JPEG pass runs with tt.request_timeout_ms $D_DEADLINE_CAP (the cap; decided from the contract check, before any replay)"
      devi "JPEG pass deadline $D_DEADLINE_CAP ms instead of $D_JPEG_TIMEOUT: the contract check's idle round trip p99 was $idle_p99 ms (> $D_DEADLINE_IDLE ms), the rule of design 5.3 (a) (decided before any replay)"
    elif [ -n "$rule" ]; then JPEG_TIMEOUT="$D_JPEG_TIMEOUT"; echo "$JPEG_TIMEOUT" >"$DECISION"; log "deadline rule: idle round trip p99 $idle_p99 ms <= $D_DEADLINE_IDLE ms: the JPEG pass keeps tt.request_timeout_ms $D_JPEG_TIMEOUT"
    else log "deadline rule: the contract check recorded no idle round trip p99: $JPEG_TIMEOUT ms stays"; devi "the contract check recorded no idle round trip p99: the deadline rule could not be applied, $JPEG_TIMEOUT ms kept"; fi
  fi
  settings_json
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then
    run_child "$SDIR/server/ttserve_smoke.log" timeout -s TERM 300 "$TTSERVE" smoke bevdet -n 1
    [ "$RC" = 0 ] || log "WARNING: ttserve.sh smoke bevdet -n 1 exited $RC (warm-up only; see server/ttserve_smoke.log)"
  fi
  # --- the cells: gated, p019 then p090; per cell lossless 1, 2, then JPEG 1, 2 ---
  for c in $CELLS; do
    for pass in lossless jpeg; do
      for k in 1 2; do
        local out pf rate settle
        out="$(out_for "${c}.tt_${pass}_$k" "$SDIR/replay/${c}__tt_${pass}_$k")"
        # M7: the parameter file is KEYED BY ITS DEADLINE (a cached file of another deadline can never be reused), and settings.json / the report read the deadline from the same variable
        if [ "$pass" = lossless ]; then pf="$SDIR/params/lossless_${LOSSLESS_TIMEOUT}.yaml"; rate="$LOSSLESS_RATE"; settle="$LOSSLESS_SETTLE"; [ -f "$pf" ] || make_param "$pf" npy "$LOSSLESS_TIMEOUT" || { log "FAIL: make_tt_bevdet_param.py (lossless), see $pf.log"; server_stop param_failed; return 4; }
        else pf="$SDIR/params/jpeg_${JPEG_TIMEOUT}.yaml"; rate="$JPEG_RATE"; settle="$JPEG_SETTLE"; [ -f "$pf" ] || make_param "$pf" jpeg "$JPEG_TIMEOUT" || { log "FAIL: make_tt_bevdet_param.py (jpeg), see $pf.log"; server_stop param_failed; return 4; }; fi
        exec_run "${c}.tt_${pass}_$k" "$c" "tt_${pass}_$k" tt "$out" "$SD/replay_bevdet.sh" "$(bag_of "$c")" --backend tt --param-file "$pf" --tt-url "$TTURL" --rate "$rate" --settle "$settle" --name "$PFX-replay" --out "$out" --label "$c"
        rc=$?; [ "$rc" = 0 ] || { server_stop "stage stopped ($rc)"; return "$rc"; }
      done
    done
  done
  server_stop done || { log "FAIL: the bevdet server could not be stopped (the chip may still be held): exit 8"; return 8; }
  return 0
}
compare_cell() {
  local c="$1" out="$SDIR/compare/$1" args=() have=() pairs=() role p
  local -A dirs=()
  for role in $BASELINE_ROLES; do dirs[$role]="$SDIR/baselines/$c/$role"; done
  for role in ref ref_j95 bf16 bf16_j95; do dirs[$role]="$SDIR/ref/$c/$role"; done
  for role in tt_lossless_1 tt_lossless_2 tt_jpeg_1 tt_jpeg_2; do dirs[$role]="$SDIR/replay/${c}__$role"; done
  for role in "${!dirs[@]}"; do
    if [ -f "${dirs[$role]}/replay_bag/metadata.yaml" ] || [ -f "${dirs[$role]}/detections_run.json" ]; then have+=("$role"); args+=(--run "$role=${dirs[$role]}"); fi
  done
  hv() { case " ${have[*]} " in *" $1 "*) return 0 ;; esac; return 1; }
  hv b32 || { log "compare $c: no B32 run, nothing to compare"; return 0; }
  while IFS= read -r p; do local b="${p%%:*}" rest="${p#*:}"; local a="${rest%%:*}"; hv "$b" && hv "$a" && pairs+=(--pair "$p"); done < <(python3 -I "$SD/phase3c_report.py" --pairs)
  [ "${#have[@]}" -ge 2 ] || { log "compare $c: only one run, nothing to compare"; return 0; }
  [ ! -e "$out" ] || mv "$out" "$out.old.$(date -u +%s)"
  mkdir -p "$(dirname "$out")"
  log "compare $c: ${have[*]}"
  run_child "$SDIR/console/compare_$c.txt" "$SD/bevdet_compare.sh" --out "$out" --name "$PFX-compare" "${args[@]}" "${pairs[@]}"
  [ "$RC" = 0 ] || log "WARNING: compare $c exited $RC (see console/compare_$c.txt)"
  # exact identity of the TT repeats (bevdet_trt_guard.py compare: published order, every field bit for bit)
  local pr b a
  for pr in tt_lossless_2:tt_lossless_1 tt_jpeg_2:tt_jpeg_1; do
    b="${pr%%:*}"; a="${pr#*:}"
    if hv "$b" && hv "$a"; then python3 -I "$SD/bevdet_trt_guard.py" compare --a "${dirs[$a]}" --b "${dirs[$b]}" --json "$out/guard_${b}__${a}.json" --md "$out/guard_${b}__${a}.md" >"$SDIR/console/guard_${c}_${b}.txt" 2>&1 || log "WARNING: guard compare $b against $a exited $?"; fi
  done
}
stage_report() {
  local c; for c in $CELLS; do compare_cell "$c"; done
  [ -f "$SDIR/criteria_commit.txt" ] || echo "HEAD $(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null) (preflight did not run in this session)" >"$SDIR/criteria_commit.txt"
  settings_json
  finalize_manifest
  python3 -I "$SD/phase3c_report.py" --session "$SDIR" >"$SDIR/console/report.txt" 2>&1; local rc=$?
  log "report: phase3c_report.py exit $rc -> $SDIR/report.md"
  grep -m2 -E "^## Exit condition|^Verdict by the PLAN" "$SDIR/report.md" 2>/dev/null | sed 's/^/    /' >&2
  return "$rc"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- main
EXITC=0
if { has_cmd preflight || has_cmd replay; } && [ "$NO_PREFLIGHT" = 0 ]; then preflight || { log "preflight FAILED (see $SDIR/preflight.txt)"; exit 5; }; fi
settings_json
missing_items() {   # m7: the planned items (6 baselines, 4 references unless --no-ref, 4 TT runs per cell) that have no completed attempt
  local ids=() c role
  for c in $CELLS; do
    for role in $BASELINE_ROLES; do ids+=("$c.$role"); done
    if [ "$DO_REF" = 1 ]; then for role in ref ref_j95 bf16 bf16_j95; do ids+=("$c.$role"); done; fi
    for role in tt_lossless_1 tt_lossless_2 tt_jpeg_1 tt_jpeg_2; do ids+=("$c.$role"); done
  done
  python3 -I -c 'import json, sys
done = {r["id"] for r in map(json.loads, open(sys.argv[1])) if r["status"] in ("ok", "bad_result")}
print(" ".join(i for i in sys.argv[2:] if i not in done))' "$RUNS" "${ids[@]}"
}
if has_cmd replay; then
  stage_adopt || { EXITC=$?; }
  if [ "$EXITC" = 0 ] && [ "$DO_REF" = 1 ]; then stage_ref || { EXITC=$?; }; fi
  if [ "$EXITC" = 0 ]; then stage_tt || { EXITC=$?; }; fi
  if [ "$SERVER_UP" = 1 ]; then      # S1-B3: a failed stop is tried once more; only a server that is really gone lets the planner restart
    if server_stop "second try at the end of the stage"; then
      if [ "$EXITC" = 8 ]; then EXITC=0; log "the second try of ttserve.sh stop bevdet released the chip: exit 8 (the first stop failed) is withdrawn; the planner server is restarted below"; devi "ttserve.sh stop bevdet failed once and succeeded at the second try (the chip was released, nothing else was lost)"; fi      # R3-6
    else EXITC=8; fi
  fi
  restore_owner      # the planner server back (--restart-dp-server) and the NOTE lines; cleanup() calls it too, so an interrupt gets the same
  if [ "$EXITC" = 0 ]; then
    miss="$(missing_items)"
    if [ -n "$miss" ]; then log "EXIT 2: planned items without a completed result: $miss"; EXITC=2; fi
  fi
fi
if has_cmd report; then stage_report || true; fi
[ "$EXITC" = 0 ] && finalize_manifest >/dev/null
[ "$PLANNER_FAILED" = 1 ] && [ "$EXITC" = 0 ] && EXITC=9      # R3-3: a wrapper reading the exit code must not see success while the owner's planner is down
final_notes
log "done (exit $EXITC); session $SDIR"
exit "$EXITC"
