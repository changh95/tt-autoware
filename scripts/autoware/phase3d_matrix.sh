#!/usr/bin/env bash
# phase3d_matrix.sh - orchestrator of the Phase 3d MEASUREMENT SESSION (exclusive chip use) for the camera 3D module BEVFORMER on the Tenstorrent chip: the TT backend (patch 0005) against the TT server of
# changh95/bevformer-p150, on the two six-camera bags, standalone replays only. Derived from phase3c_matrix.sh (BEVDet, revision 3 with the R3 fixes, frozen by the tag p3c-freeze); that file is not edited.
#
# WHAT IT RUNS (one Autoware container at a time, names <prefix>-*), in this ORDER (subcommand `all`):
#   1. PREPARE (no chip, no GPU): the request material of the contract check is exported with ref_time_source=front_stamp into $TTAW_HOME/tmp/p3d/contract_frames/<bag>/<name>-latfront_stamp (the wave-1 cache
#      is made with the node's STOCK timing model, and its 090 material is refused by the real server's capacity check, VERIFIED 2026-11-22: contract check C6 gives [200, 400, 400]; the cache key
#      `--ref-latency-s front_stamp` of bevformer_contract_check.sh is used as a label only, the export never runs because the directory exists)
#   2. THE TT WORK in ONE clearly separated MEASUREMENT SESSION (exclusive chip use): [stop the owner's RViz and Diffusion Planner server, only with --stop-viz / --stop-dp-server] and then, per serve profile
#      (ACCURATE first = the gating profile, then FAST = reported; one profile per server start, decision L7):
#        ttserve.sh preflight bevformer <first profile>   (ONCE, right after the owner's holders are stopped: the only place where the chip is checked with ttserve.sh; a bare `preflight` never reads the chip)
#        ttserve.sh start bevformer <profile> --wait 1800 --attach-net ttaw     (ttserve takes the chip flock itself: NEVER wrapped in flock; cold JIT, unmeasured on this host)
#        the serve profile is read back from the container's environment (docker inspect: BEVFORMER_PRECISION against the pulled manifest): the HTTP /info does not show it; a mismatch stops the server run
#        bevformer_contract_check.sh --first --kind chip   (the FIRST client of the server: health, /info, the shipped sample, the node's own request, streams, the 400 / 422 contract, transports,
#                                                           scale_intrinsics, idle round trips) -> the DEADLINES are decided from it BEFORE any replay (rule below)
#        ttserve.sh smoke bevformer <profile> -n 1     (warm-up)
#        cells (per bag, p019 then p090; every replay a FRESH node, a fresh stream id, a fresh container):
#          accurate  tt_lossless_1, tt_lossless_2   PNG level 1, rate 0.2, score_thre 0.1, parity dump on (tt.parity_dump_dir), ref_time_source=front_stamp (decision L3), deadline 3000 ms or the rule's
#                    tt_jpeg_1, tt_jpeg_2           JPEG q95, rate 1.0 (2 Hz), score_thre 0.1, front_stamp, deadline from the rule (start 450 ms)
#                    then the REPORTED stock-timing cells: tt_now_jpeg_1 per bag (ref_time_source=now, JPEG, accurate; bag 090 is EXPECTED to be refused for 14 of 15 sets by the server's SCA capacity
#                    check (HTTP 400), bag 019 passes with a 2.3 % margin: a reported FINDING, decision L3)
#          fast      ttf_lossless_1.. and ttf_jpeg_1.. per bag (--fast-repeats, default 1: the reduced set), front_stamp, parity dump off
#        ttserve.sh stop bevformer <profile>   (SIGTERM; also on an interrupt: the chip is released)
#      EVERY replay is GPU-hidden evidence (container without GPU, no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty, host compute-app samples); the cell `gpu_hidden` is the scan of all of it
#      (gpu_hidden/summary.json, written after every server run); --gpu-neg-control adds the negative control (the stock TensorRT path in a no-GPU container must fail on CUDA), before the session.
#   Every replay records, next to the output topic, the node's per-request debug topics (encode_ms, roundtrip_ms, server_total_ms, request_bytes: debug.jsonl, decision L12) and, captured at the end of the
#   cell, the server container's log with timestamps (server_access.log) so that a late output can be located.
#   THE CHIP IS TOUCHED ONLY IN STEP 2 and only by ttserve.sh; --fake-server never touches it (a fake server container instead), --dry-run starts nothing and writes nothing.
#   A bare `preflight` (and --dry-run) NEVER calls ttserve.sh or tt-smi or anything that reads the chip (decision O6 / O14 of docs/phase3/bevformer-matrix.md): it reads files, hashes and docker state only. The chip
#   checks (ttserve.sh preflight, then start, whose own post-stop checks read the chip) happen inside the session, after the owner's holders are stopped.
#   HOLD TIME: --max-hold-min N (default 150): N minutes after the exclusive chip use began (the owner's holders are stopped) no NEW cell and no NEW profile is started; what is left is recorded as NOT RUN
#   (runs.jsonl status not_run), the running server is stopped and the owner's stacks are restored as usual. While a real session runs, $TTAW_HOME/tmp/HOLD_HEAVY exists (removed again when the chip is released)
#   so that the other lanes' heavy scripts do not start on the shared host.
#
# SUBCOMMANDS   preflight | replay | all (= preflight, replay)        (--preflight is the same as the subcommand `preflight`). The report is written by phase3d_report.py (docs/phase3/bevformer-criteria.md);
#                                                                       this script only produces the session directory it reads (docs/phase3/bevformer-matrix.md).
#   preflight  read-only checks (replay / all run it first unless --no-preflight): the PINS (images, patch, installed libraries, ONNX, engines, weights blob and revision, the pulled manifest, the stock parameter file, bag db3 hashes,
#              the TensorRT baseline runs, the per-file hashes of the measurement chain), the report tool's pre-registered fingerprints (phase3d_report.py --crit-hash) and numbers (--print-crit against the D_* constants), that the chain files are COMMITTED (a real session is refused while one is dirty or untracked; --allow-uncommitted turns that into a recorded
#              deviation, for rehearsals), the selftests, the load, the disk, the ports, the other stacks, no pre-existing server, no other chip holder (docker only), the weights in the Hugging Face cache. Never starts a
#              container; NEVER touches the chip: it does not call ttserve.sh (whose preflight reads the chip with tt-smi): that check runs inside the session (row chip_session of preflight.txt)
#   replay     steps 1 and 2
#
# FROZEN COPY  The first thing it does is to copy scripts/ to $TTAW_HOME/tmp/frozen_p3d_<session>/scripts and to re-run ITSELF from that copy (replay_bevformer.sh, ttserve.sh, the tools are the frozen ones;
#   bash reads scripts lazily and /ttaw_scripts is a bind mount). A resumed session reuses its frozen copy (--refreeze: a new one).
# SESSION  $TTAW_HOME/logs/phase3d/<session>/ : the layout is documented in docs/phase3/bevformer-matrix.md (runs.jsonl, manifest.json, settings.json, deviations.txt, preflight.txt, pins.txt, commands.txt,
#   orchestrator.log, owner_stopped.txt, env/, params/, contract/<profile>/check/, server/<profile>/, replay/<seq>__<role>/, gpu_hidden/, console/).
# RESUMABLE  A run whose result exists (ok, or bad_result = it ran and the result is bad) is skipped when the stage is run again with --resume --session NAME. Only a run that failed for INFRASTRUCTURE
#   reasons is retried once (a recorded second attempt) and again by the next invocation. Two infrastructure failures in a row stop the stage (exit 6). WHICH RUN IS "THE" RUN: the FIRST completed
#   attempt (ok or bad_result) of a run id; a later attempt (`--rerun ID`) is written to <dir>.rerunN, is a numeric deviation and NEVER replaces the first. There is no option that re-runs a completed item
#   silently. A node that dies AFTER its ready line is a SUT failure and a result (bad_result), not an infrastructure failure (a change against 3c, where it was retried once).
# DEVIATION LOG  deviations.txt receives one line for every departure from this plan (a flag that changes a number, a rule applied, a stack stopped, a gate bypassed, a rehearsal). A line with the prefix
#   "[numeric] " changes a number, a deadline, a rate, an instrument or the way a result is chosen: the report tool of the next wave prints it in its headline.
#
# THE DEADLINE RULE (decided once per profile, from that profile's contract check, BEFORE any replay; the numbers are the D_* constants below and are meant to move into the criteria of the next wave)
#   JPEG pass   tt.request_timeout_ms = 450 (the start value: the period 500.1 ms minus about 50 ms of host work, bevformer-backend.md section 3) while 1.5 x the idle round trip p99 of the contract check is within
#               it; above that it is raised in steps of 50 ms to 1.5 x p99, but never above the cap D_JPEG_CAP (default 700, decision O1 of the lead: decision L10 accepts an output period p99 of 750 ms, which a
#               450 ms deadline cannot deliver: a request of 500 to 700 ms would be refused although the output would still be inside the budget; 700 ms + about 50 ms of host work = 750 ms). A p99 whose
#               1.5 x exceeds the cap is logged and recorded as a deviation (cap_binds). --jpeg-cap-ms 450 gives the older rule.
#   lossless    tt.request_timeout_ms = 3000 (start value) or, when larger, 4 x the PNG level 1 round trip of the contract check rounded up to 500 ms
#   --jpeg-timeout-ms / --lossless-timeout-ms fix the deadline: no rule applied, a numeric deviation.
#
# USAGE  scripts/autoware/phase3d_matrix.sh [options] SUBCOMMAND...
#   --session NAME         default p3d_<UTC>               --resume   continue that session
#   --accept-load          run although the 1-minute load average is above --load-limit after --load-wait (a numeric deviation, logged with the load)
#   --rerun ID             (repeatable) run item ID again although it has a result: an EXTRA attempt in <dir>.rerunN, never the run; a numeric deviation
#   --dry-run              print the plan, the schedule and the commands, start nothing, write nothing           --no-preflight     --refreeze
#   --print-pins           print the content of scripts/autoware/phase3d_pins.sh (docker inspect and hashes, read-only)      --print-files   the measurement-chain file list (pinned and commit-checked)
#   --decide-deadlines F   read-only: print the deadline decision (JSON) the rule gives for the contract.json F (no session is made)
#   --cells "p019 p090"    default p019 p090 (both GATED); the bag of a cell is $BAGS_DIR/pandaset_<seq>_bevformer
#   --profiles "accurate fast"   default both, in this order (one server start per profile); a profile that is left out is a recorded deviation
#   --fast-repeats N (1)   runs per pass and bag of the fast profile (1 = the reduced set)       --no-stock-cells   leave out the reported stock-timing cells (a recorded deviation)
#   --bags-dir DIR         default $TTAW_HOME/data/bags          --ws DIR   the PATCHED workspace the node runs from (default $TTAW_HOME/aw_ws_tt, bound READ-ONLY: --ws-install-ro; the owner's simulator reads it)
#   --lossless-rate R (0.2)  --lossless-timeout-ms N  --lossless-settle S (15)  --png-level N (1)  --parity-tensor-frames N (2: frames that also get the 68 MB float tensor)
#   --jpeg-rate R (1.0)    --jpeg-timeout-ms N   --jpeg-cap-ms N (700; at least the start value 450)   --jpeg-settle S (10)    (another rate for the JPEG pass is a REHEARSAL option: a recorded deviation)
#   --run-timeout S (900)  --settle S (5: between runs)  --load-limit L (3.0)  --load-wait S (180: waits for the 1-minute load to fall below the limit, before every server run AND before every run)
#   --min-disk-gb G (20)  --infra-retries N (1)  --max-infra-failures N (2)
#   --max-hold-min N (150)  minutes of exclusive chip use after which no NEW cell or profile is started (0 = no limit): the rest is recorded as NOT RUN (runs.jsonl status not_run; exit 2), cleanup runs as usual;
#                          the clock starts when the owner's holders are stopped, and each invocation (a --resume too) has its own
#   Every option that differs from its default is written to deviations.txt; the ones that change a number, a deadline, a rate, an instrument or the way a result is chosen carry the prefix "[numeric] ".
#   --server-wait S (1800) ttserve.sh start --wait       --use-running-server  do not start/stop the TT server: one is running (checked, never stopped; needs exactly one --profiles value; the profile is then UNVERIFIED)
#   --stop-viz             docker stop -t 30 ttaw-aw-viz (the owner's RViz stack) before the session: recorded, never done without the flag
#   --stop-dp-server       ttserve.sh stop diffusion-planner before the session (the planner server holds the chip): recorded, never done without the flag
#   --restart-dp-server    after the session: ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw (needs --stop-dp-server: only a planner THIS session stopped is restarted; a planner that was
#                          already down at the start is reported loudly and NOT started. Do not stop the planner by hand before a session.)
#   --allow-other-stacks   start next to other ttaw-aw-* containers (the owner's RViz): a recorded deviation; the host CPU is shared and the rate figures are then not a benchmark
#   --allow-uncommitted    do not refuse uncommitted chain files: a recorded deviation (rehearsals only)
#   --gpu-neg-control      before the session: the stock TensorRT path of the patched node in a container WITHOUT GPU must fail on CUDA (replay/p019__gpu_neg; no chip, no server)
#   --name-prefix P        container prefix (default ttaw-p3dm): <P>-replay, <P>-ref, <P>-fake
#   --fake-server stub     REHEARSAL: the TT server is a fake container (the real server application with the package's stand-in model, bevformer_stub_server.py): no chip, no ttserve.sh; --fake-port P (20011)
#
# TEST HOOKS (environment, for testing the control flow of the session WITHOUT the chip; never needed in a real session; all honoured ONLY together with TTAW_P3D_TTSERVE)
#   TTAW_P3D_TTSERVE=<a fake ttserve.sh>   used instead of scripts/tt/ttserve.sh (it must refuse every model but bevformer and diffusion-planner, so that a bug cannot stop the owner's planner server)
#   TTAW_P3D_HOST_URL=http://127.0.0.1:<port>   REQUIRED with the fake ttserve.sh, and never port 20000 (the owner's planner server listens there): where the HOST sees the server
#   TTAW_P3D_CONTRACT_KIND=stub|reference|chip   what the contract check treats the server as (default chip: criterion k is then not the chip's: recorded as a numeric deviation otherwise)
#   TTAW_P3D_PLANNER_CTR / TTAW_P3D_SERVER_CTR / TTAW_P3D_VIZ_CTR=<name>   dummy containers that stand in for the owner's planner server container, for the bevformer server container (both profiles) and for the
#                          owner's RViz container; the node's URL is http://<TTAW_P3D_SERVER_CTR>:20000
#   TTAW_P3D_HOLDER_RE=<regex>   a further name pattern that counts as a TT holder (the owner's tt-model-* containers are never judged in a rehearsal)
#   TTAW_P3D_REPLAY_SH / TTAW_P3D_CONTRACT_SH=<script>   stand-ins for replay_bevformer.sh and bevformer_contract_check.sh (control-flow tests only)
#   TTAW_P3D_HOLD_FILE=<file>   the file this session creates instead of $TTAW_HOME/tmp/HOLD_HEAVY (a session with a fake ttserve.sh or a fake server sets no HOLD_HEAVY at all unless this names a file)
#   TTAW_P3D_HOLD_EXTRA_S_FILE=<file>   a FAKE CLOCK: the number of seconds in this file is added to the elapsed hold time (tests of --max-hold-min without waiting)
#   TTAW_P3D_SKIP_REPORT_TEST=1   the preflight does not run test_phase3d_report.py (about 2.5 minutes; the tests of this script call preflight several times); honoured only with a fake ttserve.sh, so a real session always runs it
#   The path of the ttserve.sh in use is the second line of orchestrator.log.
# EXAMPLES  (the session: the owner's stacks stopped by the lead, or pass --stop-viz --stop-dp-server --restart-dp-server)
#   scripts/autoware/phase3d_matrix.sh --dry-run all
#   scripts/autoware/phase3d_matrix.sh --session p3d_pf1 --stop-viz --stop-dp-server --restart-dp-server preflight       (a throwaway session: a reused one keeps its old frozen copy)
#   scripts/autoware/phase3d_matrix.sh --session p3d_w1 --stop-viz --stop-dp-server --restart-dp-server --load-wait 300 all
#   scripts/autoware/phase3d_matrix.sh --session p3d_w1 --resume --stop-viz --stop-dp-server --restart-dp-server all          (continue: items with a result are skipped)
#   scripts/autoware/phase3d_matrix.sh --session p3d_rehearsal --fake-server stub --allow-other-stacks --allow-uncommitted all      (the chip-free rehearsal)
# EXIT  0 every planned item has a result; 1 usage; 2 some planned item has no completed result at the end (infrastructure, or --max-hold-min reached: NOT RUN; listed in the log); 4 a gate refused (load, server, other stack, a replay container in
#   the way, the owner's RViz still running after --stop-viz); 5 preflight failed (the chip preflight inside the session included: the owner's stacks are restored); 6 stage stopped after repeated infrastructure failures (or a request-material export that could not be made);
#   7 the contract check or the serve-profile check failed (the server run is stopped, the server stopped); 8 `ttserve.sh stop bevformer <profile>` failed (also at the second try) and the server container still exists:
#   THE CHIP MAY STILL BE HELD, the planner server was NOT restarted (the log says what to do); 9 everything else went well but the restart of the Diffusion Planner server FAILED or was cut: THE OWNER'S
#   PLANNER IS DOWN (the last lines of the log and owner_stopped.txt give the command; any other failure keeps its own exit code and the same last lines);
#   129/130/143 interrupted (our containers removed, a TT server we started is stopped, then the Diffusion Planner server is restarted if --stop-dp-server and --restart-dp-server were given, and the NOTE
#   lines for what is not restarted are printed: the same as on a normal end).
#   The console may be a pipe (`| tee`): a reader that goes away no longer kills the script (SIGPIPE is ignored, the cleanup runs; orchestrator.log has every line). A SIGKILL of this script still cannot be
#   cleaned up: owner_stopped.txt has the commands.
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SELF/../env.sh"
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "phase3d_matrix.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------------------------------------- DEFAULTS (the numbers of the session, in ONE place)
# The next wave (criteria and report tool) moves these into the criteria file (`phase3d_report.py --print-crit`), as 3c did, and this block then reads them from there.
D_LOSSLESS_RATE=0.2            # replay rate of the accuracy pass (decision L9)
D_LOSSLESS_TIMEOUT=3000        # tt.request_timeout_ms of the accuracy pass: start value (bevformer-backend.md section 3)
D_LOSSLESS_MARGIN=4            # ... raised to this many times the PNG level 1 round trip of the contract check (rounded up to 500 ms) when that is larger
D_JPEG_RATE=1.0                # replay rate of the rate pass: the 2 Hz of the bag
D_JPEG_TIMEOUT=450             # tt.request_timeout_ms of the rate pass: start value
D_JPEG_CAP=700                 # the deadline rule never goes above this: decision O1 of the lead (L10 accepts an output period p99 of 750 ms = this + about 50 ms of host work); --jpeg-cap-ms 450 = the older rule
D_MAX_HOLD_MIN=150             # --max-hold-min: no NEW cell or profile after this many minutes of exclusive chip use (decision O2 of the lead; the estimate is 41 to 77 minutes, 47 to 91 with slow boots)
D_JPEG_MARGIN=1.5              # deadline >= this x the idle round trip p99 of the contract check (the 3c margin: 300 ms for an idle p99 of 200 ms)
D_DEADLINE_STEP=50             # rounding of the rule, ms
D_PNG_LEVEL=1                  # decision L8
D_JPEG_QUALITY=95              # decision L8
D_SCORE_THRE=0.1               # both backends of the accuracy comparison run at 0.1, the 0.2 band is applied offline
D_PARITY_FRAMES=2              # tt.parity_dump_tensor_frames
D_SERVER_WAIT=1800             # ttserve.sh start --wait (bevformer-design.md section 12)
# THE READY LINE OF THE REPLAY. replay_bevformer.sh / replay_bevformer_inside.sh wait for a node log line before they start the bag player; their default for --backend tt is `bevformer tt: ready`. That line is
# printed only AFTER the warm-up request, which the patched node sends only after it has the six camera_info and the static TF, i.e. after the player has started the lead-in: with the default the replay
# waits 300 s for a line that needs the player, and fails (VERIFIED in the first rehearsal of this script, 2026-11-22). The stock line below is printed right after the node's start; the warm-up then happens
# inside the bag's 10 s lead-in (the images start after it) and `bevformer tt: ready` is looked for in the node log afterwards (matrix_cell.json: tt_ready_line_seen). The scripts are NOT changed for this.
TT_READY_RE='BEVFormer Node Initialization Complete'
# schedule estimate, minutes (INFERENCE: no BEVFormer server has ever been booted on this host; the BEVDet / CenterPoint / YOLOX cold boots took 52 / 30 / 54.5 s, the BEVFormer card says "several minutes")
E_BOOT_LOW=2; E_BOOT_HIGH=8; E_CONTRACT_LOW=3; E_CONTRACT_HIGH=6; E_SMOKE_LOW=1; E_SMOKE_HIGH=2; E_STOP_LOW=1; E_STOP_HIGH=3
E_RUN_BASE_LOW=40; E_RUN_BASE_HIGH=90     # seconds per replay besides the bag itself: container start, node start and warm-up, recorders, shutdown, comparison of the exit
E_OWNER_STOP=1; E_OWNER_RESTART=3

# ---------------------------------------------------------------------------------------------------------------------------------------- PINS and the MEASUREMENT CHAIN
# The pins live in scripts/autoware/phase3d_pins.sh (committed with the criteria). They name the exact patch, libraries, images, weights, engines, bags, baseline runs and chain files under test and must be
# REGENERATED after the last change to the patch, a rebuild or a chain file and BEFORE the commit that freezes the session:
#     scripts/autoware/phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh
# Preflight refuses a real session when anything observed differs from the pins file.
declare -A PIN_FILE_SHA=()      # (an older pins file has none: preflight then FAILs file_pins; declared BEFORE the pins file is sourced)
declare -A PIN_BAG_DB3=()
declare -A PIN_BASELINE_DB3=()  # <seq>:<role> -> sha256 of replay_bag/replay_bag_0.db3 of the pinned TensorRT baseline runs (BASELINE_DB3_RUNS below; the same files as appendix A of docs/phase3/bevformer-criteria.md); checked by prereg_checks
PIN_TT_IMAGE="tt-model/bevformer-p150:1d6a797b9128"          # the image TAG is a constant of the harness (its id is a pin)
if [ -f "$SELF/phase3d_pins.sh" ]; then
  # shellcheck source=phase3d_pins.sh
  source "$SELF/phase3d_pins.sh"
else
  case " $* " in *" --print-pins "*|*" --print-files "*|*" --decide-deadlines "*|*" --dry-run "*|*" --help "*|*" -h "*) ;; *) echo "phase3d_matrix.sh: $SELF/phase3d_pins.sh is missing (phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh)" >&2; exit 1 ;; esac
fi
# THE MEASUREMENT CHAIN: every file the session's result depends on. ONE list: the commit check, the per-file pins (PIN_FILE_SHA) and --print-files read it. Paths are relative to the repository root.
# EXTEND IT HERE (and regenerate the pins). The second block is the REPORT SIDE: the files of `phase3d_report.py --print-files` (the report tool with the criteria's CRIT / FROZEN LOGIC blocks, its tests, the comparison
# tools and the floors' provenance) and the tests that preflight runs (their results are part of a go / no-go). Documents are commit-checked, never hash-pinned. NOT in the chain on purpose: bevformer_stub_server.py and
# bevformer_contract_server.py (rehearsals and `bevformer_contract_check.sh --rehearse` only; a chip session never runs them), bevformer_synth_pub.py, the TensorRT scripts (bevformer_trt_*.sh, bevformer_export_onnx.sh: the
# baselines are pinned by their run files, PIN_BASELINE_DB3 and appendix A of the criteria) and the node plumbing and ABI checks (build time).
CHAIN_FILES=(
  scripts/autoware/phase3d_matrix.sh
  scripts/autoware/test_phase3d_matrix.sh
  scripts/autoware/make_tt_bevformer_param.py
  scripts/autoware/test_make_tt_bevformer_param.py
  scripts/autoware/replay_bevformer.sh
  scripts/autoware/replay_bevformer_inside.sh
  scripts/autoware/replay_bevformer_test.sh
  scripts/autoware/replay_bevformer.launch.xml
  scripts/autoware/bevdet_recorder.py
  scripts/autoware/bevformer_debug_recorder.py
  scripts/autoware/bevformer_trt_guard.py
  scripts/autoware/bevformer_contract_check.sh
  scripts/autoware/bevformer_contract_check.py
  scripts/autoware/ref_bevformer_cpu.py
  scripts/autoware/ref_bevdet_cpu.py
  scripts/autoware/p3d_common.sh
  scripts/autoware/p3_common.sh
  scripts/autoware/sim_common.sh
  scripts/tt/ttserve.sh
  overlay/patches/0005-bevformer-tt-backend.patch
  scripts/autoware/run.sh
  scripts/env.sh
  scripts/autoware/cyclonedds_ttaw_unicast.xml
  scripts/autoware/phase3d_report.py
  scripts/autoware/test_phase3d_report.py
  scripts/autoware/compare_bevformer.py
  scripts/autoware/test_compare_bevformer.py
  scripts/autoware/compare_detections.py
  scripts/autoware/bevformer_compare.sh
  scripts/autoware/bevformer_floors.py
  scripts/autoware/test_bevformer_floors.py
  scripts/autoware/bevformer_jpeg_sensitivity.py
)
DOC_FILES=(docs/phase3/bevformer-matrix.md docs/phase3/bevformer-decisions.md docs/phase3/bevformer-criteria.md docs/phase3/bevformer-floors.md docs/phase3/bevformer-baseline.md scripts/autoware/phase3d_pins.sh)      # commit-checked with the chain, not hash-pinned (the pins file cannot pin itself)
# The pinned TensorRT baseline runs whose replay_bag_0.db3 hashes are PIN_BASELINE_DB3 (role:directory under $TTAW_HOME/logs/phase3d/trt_front/p<seq>_): B32 and B16 (decision L2) and the stock-timing cell; appendix A of the criteria
BASELINE_DB3_RUNS=(b32:fs_fp32_r1 b16:fs_fp16_r1 trt_now:now_fp32_r3)
AW_IMAGE="ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0"
PROFILE_ORDER="accurate fast"
HF_REPO_DIR="models--changh95--bevformer-small-weights"
MANIFEST_PULLED="$HOME/.cache/tt-model/pulled/changh95__bevformer-p150/tt_kernel_manifest.json"

PRINT_PINS=0; PRINT_FILES=0; DECIDE_F=""; CMDS=""; SESSION=""; RESUME=0; ACCEPT_LOAD=0; RERUN_IDS=" "; REFREEZE=0; DRYRUN=0; NO_PREFLIGHT=0
D_BAGS_DIR="$TTAW_HOME/data/bags"; D_WS="$TTAW_HOME/aw_ws_tt"
CELLS="p019 p090"; BAGS_DIR="$D_BAGS_DIR"; WS_TT="$D_WS"; PROFILES="$PROFILE_ORDER"; FAST_REPEATS=1; STOCK_CELLS=1; GPU_NEG=0
LOSSLESS_RATE="$D_LOSSLESS_RATE"; LOSSLESS_TIMEOUT="$D_LOSSLESS_TIMEOUT"; LOSSLESS_TIMEOUT_SET=0; LOSSLESS_SETTLE=15; PNG_LEVEL="$D_PNG_LEVEL"; PARITY_FRAMES="$D_PARITY_FRAMES"
JPEG_TIMEOUT="$D_JPEG_TIMEOUT"; JPEG_TIMEOUT_SET=0; JPEG_CAP="$D_JPEG_CAP"; JPEG_RATE="$D_JPEG_RATE"; JPEG_RATE_SET=0; JPEG_SETTLE=10
RUN_TIMEOUT=900; SETTLE=5; LOAD_LIMIT=3.0; LOAD_WAIT=180; MIN_DISK_GB=20; INFRA_RETRIES=1; MAX_INFRA_FAIL=2; MAX_HOLD_MIN="$D_MAX_HOLD_MIN"
SERVER_WAIT="$D_SERVER_WAIT"; USE_RUNNING=0; STOP_VIZ=0; STOP_DP=0; RESTART_DP=0; ALLOW_OTHER=0; ALLOW_UNCOMMITTED=0; PFX=ttaw-p3dm; FAKE=""; FAKE_PORT=20011
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    preflight|replay|all) CMDS="$CMDS $1"; shift ;;
    --preflight) CMDS="$CMDS preflight"; shift ;;
    --session) SESSION="${2:?}"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --accept-load) ACCEPT_LOAD=1; shift ;;
    --rerun) RERUN_IDS="$RERUN_IDS${2:?} "; shift 2 ;;
    --force) die "--force is gone: --accept-load accepts a host load above the limit, --rerun ID adds an extra attempt of a completed item (it never replaces the first)" ;;
    --refreeze) REFREEZE=1; shift ;;
    --dry-run) DRYRUN=1; shift ;;
    --print-pins) PRINT_PINS=1; shift ;;
    --print-files) PRINT_FILES=1; shift ;;
    --decide-deadlines) DECIDE_F="${2:?}"; shift 2 ;;
    --no-preflight) NO_PREFLIGHT=1; shift ;;
    --cells) CELLS="${2?}"; shift 2 ;;
    --profiles) PROFILES="${2?}"; shift 2 ;;
    --fast-repeats) FAST_REPEATS="${2:?}"; shift 2 ;;
    --no-stock-cells) STOCK_CELLS=0; shift ;;
    --bags-dir) BAGS_DIR="${2:?}"; shift 2 ;;
    --ws) WS_TT="${2:?}"; shift 2 ;;
    --lossless-rate) LOSSLESS_RATE="${2:?}"; shift 2 ;;
    --lossless-timeout-ms) LOSSLESS_TIMEOUT="${2:?}"; LOSSLESS_TIMEOUT_SET=1; shift 2 ;;
    --lossless-settle) LOSSLESS_SETTLE="${2:?}"; shift 2 ;;
    --png-level) PNG_LEVEL="${2:?}"; shift 2 ;;
    --parity-tensor-frames) PARITY_FRAMES="${2:?}"; shift 2 ;;
    --jpeg-timeout-ms) JPEG_TIMEOUT="${2:?}"; JPEG_TIMEOUT_SET=1; shift 2 ;;
    --jpeg-cap-ms) JPEG_CAP="${2:?}"; shift 2 ;;
    --jpeg-rate) JPEG_RATE="${2:?}"; JPEG_RATE_SET=1; shift 2 ;;
    --jpeg-settle) JPEG_SETTLE="${2:?}"; shift 2 ;;
    --run-timeout) RUN_TIMEOUT="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --load-limit) LOAD_LIMIT="${2:?}"; shift 2 ;;
    --load-wait) LOAD_WAIT="${2:?}"; shift 2 ;;
    --min-disk-gb) MIN_DISK_GB="${2:?}"; shift 2 ;;
    --infra-retries) INFRA_RETRIES="${2:?}"; shift 2 ;;
    --max-infra-failures) MAX_INFRA_FAIL="${2:?}"; shift 2 ;;
    --max-hold-min) MAX_HOLD_MIN="${2:?}"; shift 2 ;;
    --server-wait) SERVER_WAIT="${2:?}"; shift 2 ;;
    --use-running-server) USE_RUNNING=1; shift ;;
    --stop-viz) STOP_VIZ=1; shift ;;
    --stop-dp-server) STOP_DP=1; shift ;;
    --restart-dp-server) RESTART_DP=1; shift ;;
    --allow-other-stacks) ALLOW_OTHER=1; shift ;;
    --allow-uncommitted) ALLOW_UNCOMMITTED=1; shift ;;
    --gpu-neg-control) GPU_NEG=1; shift ;;
    --name-prefix) PFX="${2:?}"; shift 2 ;;
    --fake-server) FAKE="${2:?}"; shift 2 ;;
    --fake-port) FAKE_PORT="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option or subcommand '$1'" ;;
  esac
done
[ -n "$CMDS" ] || [ "$PRINT_PINS" = 1 ] || [ "$PRINT_FILES" = 1 ] || [ -n "$DECIDE_F" ] || { usage >&2; die "name at least one subcommand: preflight replay all"; }
[ -n "${CELLS// /}" ] || die "--cells is empty"
for c in $CELLS; do [[ "$c" =~ ^p(019|090)$ ]] || die "cell '$c' must be p019 or p090 (a PandaSet sequence with a bevformer bag)"; done
_pl=""; for p in $PROFILE_ORDER; do case " $PROFILES " in *" $p "*) _pl="$_pl $p" ;; esac; done      # normalised: accurate first, then fast, each once
for p in $PROFILES; do case "$p" in accurate|fast) ;; *) die "--profiles takes accurate and / or fast (got '$p')" ;; esac; done
PROFILES="${_pl# }"; [ -n "$PROFILES" ] || die "--profiles is empty"
[[ "$FAST_REPEATS" =~ ^[1-3]$ ]] || die "--fast-repeats must be 1, 2 or 3"
[[ "$PFX" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$PFX" =~ ^ttaw-aw ]] && [[ ! "$PFX" =~ ^ttaw-r3 ]] && [[ ! "$PFX" =~ ^ttaw-p3cs ]] || die "--name-prefix must match ^ttaw-..., must not start with ttaw-aw, ttaw-r3 or ttaw-p3cs (replay_bevformer.sh refuses those names)"
[ "$PFX" != ttaw-p3d ] || die "--name-prefix ttaw-p3d would name the replay container ttaw-p3d-replay, the default of the other lanes' replays"
case "$FAKE" in ""|stub) ;; *) die "--fake-server stub" ;; esac
# the planner server is restarted ONLY when THIS session stopped it (the Phase 3b defect): --restart-dp-server alone would restart nothing and say nothing
[ "$RESTART_DP" = 0 ] || [ "$STOP_DP" = 1 ] || die "--restart-dp-server restarts only a planner server that THIS session stops: it needs --stop-dp-server (alone it would restart nothing)"
HOOK=0; [ -z "${TTAW_P3D_TTSERVE:-}" ] || HOOK=1
if [ "$HOOK" = 0 ]; then
  for _v in TTAW_P3D_HOST_URL TTAW_P3D_CONTRACT_KIND TTAW_P3D_PLANNER_CTR TTAW_P3D_SERVER_CTR TTAW_P3D_VIZ_CTR TTAW_P3D_HOLDER_RE TTAW_P3D_REPLAY_SH TTAW_P3D_CONTRACT_SH TTAW_P3D_HOLD_FILE TTAW_P3D_HOLD_EXTRA_S_FILE TTAW_P3D_SKIP_REPORT_TEST; do
    [ -z "${!_v:-}" ] || die "$_v is set but TTAW_P3D_TTSERVE is not: these test hooks are honoured only together with a fake ttserve.sh (unset it)"; done
else
  # a rehearsal with a fake ttserve.sh must never talk to port 20000: the owner's Diffusion Planner server listens there (the 3c session's contract check sent read-only GETs to it once)
  [ -n "${TTAW_P3D_HOST_URL:-}" ] || die "TTAW_P3D_TTSERVE (a rehearsal) needs TTAW_P3D_HOST_URL=http://127.0.0.1:<port> of the fake server, not port 20000"
  case "$TTAW_P3D_HOST_URL" in *:20000|*:20000/*) die "TTAW_P3D_HOST_URL names port 20000, where the owner's Diffusion Planner server listens: a rehearsal never uses it" ;; esac
  [ -z "$FAKE" ] || die "--fake-server and TTAW_P3D_TTSERVE exclude each other"
  # with a fake ttserve.sh --stop-viz would still `docker stop` the REAL RViz container: it needs a dummy one named by TTAW_P3D_VIZ_CTR
  if [ "$STOP_VIZ" = 1 ]; then case "${TTAW_P3D_VIZ_CTR:-ttaw-aw-viz}" in ttaw-aw-*) die "TTAW_P3D_TTSERVE (a rehearsal) with --stop-viz needs TTAW_P3D_VIZ_CTR=<a dummy container name outside ttaw-aw-*>: --stop-viz would stop the owner's real RViz container" ;; esac; fi
fi
# the file that tells the other lanes' heavy scripts to wait while the exclusive chip use lasts (their HOLD_HEAVY convention): a REAL session creates $TTAW_HOME/tmp/HOLD_HEAVY; a rehearsal (a fake server or a fake ttserve.sh)
# creates nothing, unless the test hook TTAW_P3D_HOLD_FILE names a file
HOLD_FILE=""
if [ "$HOOK" = 1 ]; then HOLD_FILE="${TTAW_P3D_HOLD_FILE:-}"; elif [ -z "$FAKE" ]; then HOLD_FILE="$TTAW_HOME/tmp/HOLD_HEAVY"; fi
env --default-signal=PIPE true >/dev/null 2>&1 || die "GNU env with --default-signal (coreutils 8.31 or newer) is needed: the children of this script must get SIGPIPE back at its default"
command -v setsid >/dev/null 2>&1 || die "setsid (util-linux) is needed: the chip release and the planner restart run in their own session so that a terminal Ctrl-C cannot cut them in half"
[ -z "$FAKE" ] || [ "$USE_RUNNING" = 0 ] || die "--fake-server and --use-running-server exclude each other"
[ "$USE_RUNNING" = 0 ] || [ "$(wc -w <<<"$PROFILES")" = 1 ] || die "--use-running-server needs exactly one --profiles value (one running server is one profile, and which one it is cannot be verified)"
for n in "$RUN_TIMEOUT" "$SETTLE" "$LOSSLESS_TIMEOUT" "$LOSSLESS_SETTLE" "$JPEG_TIMEOUT" "$JPEG_CAP" "$JPEG_SETTLE" "$PNG_LEVEL" "$PARITY_FRAMES" "$SERVER_WAIT" "$FAKE_PORT" "$LOAD_WAIT" "$MIN_DISK_GB" "$INFRA_RETRIES" "$MAX_INFRA_FAIL" "$MAX_HOLD_MIN"; do
  [[ "$n" =~ ^[0-9]+$ ]] || die "numbers (timeouts, settle, levels, ports, counts) must be non-negative integers"; done
for n in "$LOSSLESS_RATE" "$JPEG_RATE" "$LOAD_LIMIT"; do [[ "$n" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "rates and the load limit must be positive numbers"; done
[ "$PNG_LEVEL" -le 9 ] || die "--png-level is 0..9"
[ "$FAKE_PORT" != 20000 ] || die "--fake-port 20000: the owner's planner server listens there"
[ "$JPEG_CAP" -ge "$D_JPEG_TIMEOUT" ] || die "--jpeg-cap-ms must be at least the start value $D_JPEG_TIMEOUT"
ORDERED=""; for s in preflight replay all; do case " $CMDS " in *" $s "*) ORDERED="$ORDERED $s" ;; esac; done
CMDS="${ORDERED# }"; case " $CMDS " in *" all "*) CMDS="all" ;; esac
has_cmd() { case " $CMDS " in *" $1 "*|*" all "*) return 0 ;; esac; return 1; }
seq_of() { echo "${1:1:3}"; }
bag_of() { echo "$BAGS_DIR/pandaset_$(seq_of "$1")_bevformer"; }
same_num() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 == b + 0) }'; }
profile_on() { case " $PROFILES " in *" $1 "*) return 0 ;; esac; return 1; }
now() { date +%s.%N; }
exec 3>&2      # the console: log() writes to it even when it runs in a trap handler that fires while a command's `>file 2>&1` is still in force (a signal that arrives during `ttserve.sh stop` left the cleanup's lines in the stop log, not on the console)
log() { echo "[p3d $(date -u +%H:%M:%S)] $*" | tee -a "${SDIR:-/dev/null}/orchestrator.log" >&3; }
REPO_ROOT="${TTAW_P3D_REPO:-$(cd "$SELF/../.." && pwd)}"
TT_IMAGE="$PIN_TT_IMAGE"
PARAM_SRC="$WS_TT/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer/config/bevformer.param.yaml"
FAKE_HOST_URL="http://127.0.0.1:$FAKE_PORT"      # the fake server's published port on the host (20000 belongs to the chip's tenant, never used by a fake)
HOST_URL="${TTAW_P3D_HOST_URL:-http://127.0.0.1:20000}"      # where the HOST sees the server (the port ttserve.sh publishes)
[ -z "$FAKE" ] || HOST_URL="$FAKE_HOST_URL"
CONTRACT_KIND="${TTAW_P3D_CONTRACT_KIND:-chip}"; [ -z "$FAKE" ] || CONTRACT_KIND=stub
REQ_LABEL=front_stamp      # the cache label of the request material (see step 1): ref_time_source=front_stamp
server_ctr() {   # PROFILE -> the name of the TT server container of that serve profile (VERIFIED with the tt-model resolver, no chip touched: tt-model-bevformer-p150-<profile>; the node's own default URL names -default, which does not exist)
  if [ -n "$FAKE" ]; then echo "$PFX-fake"; return; fi
  if [ "$HOOK" = 1 ] && [ -n "${TTAW_P3D_SERVER_CTR:-}" ]; then echo "$TTAW_P3D_SERVER_CTR"; return; fi      # TEST HOOK: a dummy container (both profiles) stands in for the server container
  echo "tt-model-bevformer-p150-$1"
}
tt_url() { echo "http://$(server_ctr "$1"):20000"; }
bag_duration() {   # CELL -> seconds of the bag (metadata.yaml), 20.75 when it cannot be read
  python3 -I -c 'import re, sys
try:
    t = open(sys.argv[1] + "/metadata.yaml").read()
    m = re.search(r"duration:\s*\n\s*nanoseconds:\s*(\d+)", t)
    print("%.2f" % (int(m.group(1)) / 1e9) if m else "20.75")
except OSError:
    print("20.75")' "$(bag_of "$1")"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- the cells
# ROLE -> R_PROFILE R_PASS (lossless|jpeg) R_REF (ref_time_source) R_GATED (1 = a gated cell, 0 = reported) R_PARITY (parity dump on)
role_info() {
  case "$1" in
    tt_lossless_[1-9])  R_PROFILE=accurate R_PASS=lossless R_REF=front_stamp R_GATED=1 R_PARITY=1 ;;
    tt_jpeg_[1-9])      R_PROFILE=accurate R_PASS=jpeg     R_REF=front_stamp R_GATED=1 R_PARITY=0 ;;
    tt_now_jpeg_[1-9])  R_PROFILE=accurate R_PASS=jpeg     R_REF=now         R_GATED=0 R_PARITY=0 ;;
    ttf_lossless_[1-9]) R_PROFILE=fast     R_PASS=lossless R_REF=front_stamp R_GATED=0 R_PARITY=0 ;;
    ttf_jpeg_[1-9])     R_PROFILE=fast     R_PASS=jpeg     R_REF=front_stamp R_GATED=0 R_PARITY=0 ;;
    *) return 1 ;;
  esac
}
profile_ids() {   # PROFILE -> the item ids "<cell>.<role>" of that profile, in run order
  local p="$1" c k r
  if [ "$p" = accurate ]; then
    for c in $CELLS; do for r in tt_lossless_1 tt_lossless_2 tt_jpeg_1 tt_jpeg_2; do echo "$c.$r"; done; done
    if [ "$STOCK_CELLS" = 1 ]; then for c in $CELLS; do echo "$c.tt_now_jpeg_1"; done; fi
  else
    for c in $CELLS; do
      for k in $(seq 1 "$FAST_REPEATS"); do echo "$c.ttf_lossless_$k"; done
      for k in $(seq 1 "$FAST_REPEATS"); do echo "$c.ttf_jpeg_$k"; done
    done
  fi
}
all_ids() { local p; for p in $PROFILES; do profile_ids "$p"; done; }

# ---------------------------------------------------------------------------------------------------------------------------------------- the deadline rule (also --decide-deadlines F, read-only)
decide_deadlines() {   # CONTRACT_JSON -> one JSON object: the deadlines of the JPEG and the lossless pass, with the rule's inputs and the reason
  python3 -I - "$1" "$D_JPEG_TIMEOUT" "$JPEG_CAP" "$D_JPEG_MARGIN" "$D_DEADLINE_STEP" "$D_LOSSLESS_TIMEOUT" "$D_LOSSLESS_MARGIN" <<'PY'
import json, math, sys
f, start_j, cap_j, margin_j, step, start_l, margin_l = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
try:
    c = json.load(open(f))
except (OSError, ValueError):
    c = {}
p99 = (c.get("idle_roundtrip") or {}).get("p99_ms")
png = ((c.get("transports") or {}).get("png1") or {}).get("client_ms")
notes = []
if p99 is None:
    j, rj = start_j, "the contract check recorded no idle round trip p99: the start value stays"
    notes.append("no_idle_p99")
else:
    need = int(math.ceil(margin_j * p99 / step - 1e-9)) * step
    if need <= start_j:
        j, rj = start_j, "%.1f x p99 %.1f ms = %.0f ms is within the start value" % (margin_j, p99, margin_j * p99)
    elif need <= cap_j:
        j, rj = need, "raised to %.1f x p99 %.1f ms rounded up to %d ms (the cap is %d ms)" % (margin_j, p99, step, cap_j)
        notes.append("raised")
    else:
        j, rj = cap_j, "%.1f x p99 %.1f ms = %.0f ms is above the cap: the cap %d ms binds, the margin %.1f x is not reachable at 2 Hz" % (margin_j, p99, margin_j * p99, cap_j, margin_j)
        notes.append("cap_binds")
if png is None:
    l, rl = start_l, "the contract check recorded no PNG level 1 round trip: the start value stays"
    notes.append("no_png")
else:
    need = int(math.ceil(margin_l * png / 500.0 - 1e-9)) * 500
    if need <= start_l:
        l, rl = start_l, "%.0f x PNG round trip %.0f ms = %.0f ms is within the start value" % (margin_l, png, margin_l * png)
    else:
        l, rl = need, "raised to %.0f x PNG round trip %.0f ms rounded up to 500 ms" % (margin_l, png)
        notes.append("lossless_raised")
print(json.dumps({"jpeg_timeout_ms": j, "lossless_timeout_ms": l, "idle_p99_ms": p99, "png1_client_ms": png, "jpeg_rule": rj, "lossless_rule": rl, "notes": notes,
                  "constants": {"jpeg_start_ms": start_j, "jpeg_cap_ms": cap_j, "jpeg_margin": margin_j, "step_ms": step, "lossless_start_ms": start_l, "lossless_margin": margin_l}}))
PY
}
if [ -n "$DECIDE_F" ]; then [ -f "$DECIDE_F" ] || die "--decide-deadlines: $DECIDE_F not found"; decide_deadlines "$DECIDE_F"; exit 0; fi
if [ "$PRINT_FILES" = 1 ]; then printf '%s\n' "${CHAIN_FILES[@]}"; exit 0; fi

# ---------------------------------------------------------------------------------------------------------------------------------------- the plan and the schedule (also for --dry-run)
schedule() {   # prints the schedule table: per step minutes low .. high, from the E_* constants, the bag duration, the rates and the cell counts
  local dur; dur="$(bag_duration "${CELLS%% *}")"
  python3 -I - "$dur" "$LOSSLESS_RATE" "$JPEG_RATE" "$LOSSLESS_SETTLE" "$JPEG_SETTLE" "$SETTLE" "$(wc -w <<<"$CELLS")" "$FAST_REPEATS" "$STOCK_CELLS" "$PROFILES" "$STOP_VIZ" "$STOP_DP" "$RESTART_DP" \
    "$E_BOOT_LOW" "$E_BOOT_HIGH" "$E_CONTRACT_LOW" "$E_CONTRACT_HIGH" "$E_SMOKE_LOW" "$E_SMOKE_HIGH" "$E_STOP_LOW" "$E_STOP_HIGH" "$E_RUN_BASE_LOW" "$E_RUN_BASE_HIGH" "$E_OWNER_STOP" "$E_OWNER_RESTART" <<'PY'
import sys
a = sys.argv[1:]
dur, lrate, jrate, lset, jset, gap = float(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5])
ncell, frep, stock, profiles, viz, stopdp, restart = int(a[6]), int(a[7]), a[8] == "1", a[9].split(), a[10] == "1", a[11] == "1", a[12] == "1"
bl, bh, cl, ch, sl, sh, tl, th, rbl, rbh, ost, orst = [float(x) for x in a[13:25]]
delay = 3.0


def run_s(rate, settle, base):
    return base + delay + dur / rate + settle + gap


rows, tot_l, tot_h = [], 0.0, 0.0


def add(label, n, lo, hi):
    global tot_l, tot_h
    rows.append((label, n, lo, hi))
    tot_l += n * lo
    tot_h += n * hi


for p in profiles:
    add("%-8s server start (cold boot, INFERENCE)" % p, 1, bl, bh)
    add("%-8s contract check (the first client)" % p, 1, cl, ch)
    add("%-8s ttserve.sh smoke" % p, 1, sl, sh)
    if p == "accurate":
        add("accurate lossless runs (rate %g, parity on)" % lrate, 2 * ncell, run_s(lrate, lset, rbl) / 60, run_s(lrate, lset, rbh) / 60)
        add("accurate JPEG runs (rate %g)" % jrate, 2 * ncell, run_s(jrate, jset, rbl) / 60, run_s(jrate, jset, rbh) / 60)
        if stock:
            add("accurate stock-timing JPEG runs (reported)", ncell, run_s(jrate, jset, rbl) / 60, run_s(jrate, jset, rbh) / 60)
    else:
        add("fast lossless runs (rate %g)" % lrate, frep * ncell, run_s(lrate, lset, rbl) / 60, run_s(lrate, lset, rbh) / 60)
        add("fast JPEG runs (rate %g)" % jrate, frep * ncell, run_s(jrate, jset, rbl) / 60, run_s(jrate, jset, rbh) / 60)
    add("%-8s ttserve.sh stop" % p, 1, tl, th)
print("   %-52s %5s %9s %9s" % ("step (the replay time = bag %.2f s / rate + 3 s delay + settle + %g s between runs + %g to %g s of container, node and warm-up)" % (dur, gap, rbl, rbh), "n", "min each", "min total"))
for label, n, lo, hi in rows:
    print("   %-52s %5d %4.1f-%4.1f %5.1f-%5.1f" % (label, n, lo, hi, n * lo, n * hi))
print("   ESTIMATED CHIP HOLD (from `ttserve.sh start` of the first profile to the end of the last stop): %.0f to %.0f minutes (INFERENCE: no BEVFormer server has ever been booted on this host; lead's estimate 60 to 90)" % (tot_l, tot_h))
if stopdp:
    own_l = tot_l + ost + (orst if restart else 0) + (0.5 if viz else 0)
    own_h = tot_h + ost + (orst if restart else 0) + (0.5 if viz else 0)
    print("   the owner's Diffusion Planner server is down for about %.0f to %.0f minutes (the hold plus its own stop%s)" % (own_l, own_h, " and restart" if restart else "; it is NOT restarted without --restart-dp-server"))
PY
}
plan() {
  local c p id role seq pfx_note
  echo "# plan (nothing is started and nothing is written by --dry-run)"
  echo "session: ${SESSION:-p3d_<UTC>}   cells: $CELLS (both GATED)   profiles: $PROFILES   fake server: ${FAKE:-no (the real chip session)}   host URL: $HOST_URL   frozen copy: \$TTAW_HOME/tmp/frozen_p3d_<session>"
  for p in $PROFILES; do echo "   node URL of $p: $(tt_url "$p")   (the node's own default tt.server_url names -default, which does not exist: the parameter file always carries this URL)"; done
  echo "criteria: docs/phase3/bevformer-criteria.md; report: phase3d_report.py (fingerprints: phase3d_report.py --crit-hash; the report stage is run by hand after the session: see docs/phase3/bevformer-matrix.md, Go / no-go checklist); numbers of this script: the D_* constants at its top (preflight compares them with phase3d_report.py --print-crit); chain: ${#CHAIN_FILES[@]} files (--print-files), pins: scripts/autoware/phase3d_pins.sh"
  echo "0. PREFLIGHT (read-only; also in 'all'): pins of the images, patch, installed library, ONNX, engines, weights blob and revision, the pulled manifest, bags, the pinned TensorRT baseline runs (PIN_BASELINE_DB3 and the report's own verification of its 100 files), the ${#CHAIN_FILES[@]} chain files (frozen copy against the pins), the commit check, the report tool's pre-registered fingerprints (CRIT, FROZEN LOGIC, runtime digest against the tool's constants and the criteria document) and its numbers against the D_* constants of this script, the selftests (the report tool, the comparison tools and their tests included), the load, the disk, the ports, the other stacks, no pre-existing server, no other chip holder (docker only), no replay container in the way, the weights in the Hugging Face cache, the tt-model resolver (container names), the planner server state. It never calls ttserve.sh and never reads the chip (decision O6 / O14): the chip is checked inside the session, step 2"
  echo "   load gate: 1-minute load average <= $LOAD_LIMIT, waits up to $LOAD_WAIT s, before every server run and before every run (the load is logged at every gate); $([ "$ACCEPT_LOAD" = 1 ] && echo "--accept-load given: a load above the limit is accepted and recorded as a numeric deviation" || echo "a load above the limit after the wait refuses (exit 4)")"
  echo "1. PREPARE (no chip): contract-check request material with ref_time_source=front_stamp -> \$TTAW_HOME/tmp/p3d/contract_frames/<bag>/{npy,jpeg95,jpeg95_first3}-lat$REQ_LABEL (docker run $TT_IMAGE ref_bevformer_cpu.py --export-frames --ref-time-source front_stamp; skipped when present)"
  [ "$GPU_NEG" = 0 ] || echo "   NEGATIVE CONTROL (--gpu-neg-control, no chip): replay_bevformer.sh $(bag_of "${CELLS%% *}") --backend tensorrt --stack patched --no-gpu: the stock path in a container without GPU must fail on CUDA -> replay/${CELLS%% *}__gpu_neg"
  if [ -z "$FAKE" ]; then
    echo "2. CHIP SESSION (exclusive chip use): $([ "$STOP_VIZ" = 1 ] && echo "docker stop -t 30 ttaw-aw-viz (only if it is running); ")$([ "$STOP_DP" = 1 ] && echo "ttserve.sh stop diffusion-planner (only if its container is RUNNING; the stop and the restart command are written to <session>/owner_stopped.txt first); ")$([ "$USE_RUNNING" = 1 ] && echo "(use the running server)")"
  else echo "2. REHEARSAL server: a fake container $PFX-fake (bevformer_stub_server.py, the real server application with a stand-in model) on 127.0.0.1:$FAKE_PORT, no chip, started and removed once per profile"; fi
  echo "   hold time: --max-hold-min $MAX_HOLD_MIN$([ "$MAX_HOLD_MIN" != 0 ] || echo " (0 = no limit)"): that many minutes after the exclusive chip use began (the owner's holders are stopped) no NEW cell and no NEW profile is started; the rest is recorded as NOT RUN (runs.jsonl status not_run, exit 2), the server is stopped and the owner's stacks are restored as usual"
  if [ -n "$HOLD_FILE" ]; then echo "   $HOLD_FILE is created when the exclusive chip use begins and removed when the chip is released (the other lanes' heavy scripts refuse to start while it exists; one that exists already is left alone)"; fi
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then echo "   [chip check, once, after the owner's holders are stopped] ttserve.sh preflight bevformer ${PROFILES%% *}   (refused: exit 5, the owner's stacks are restored, no server is started)"; fi
  for p in $PROFILES; do
    if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then echo "   [$p] ttserve.sh start bevformer $p --wait $SERVER_WAIT --attach-net ttaw      (never wrapped in flock; stopped only by ttserve.sh stop bevformer $p, SIGTERM)"; fi
    [ -n "$FAKE" ] || [ "$USE_RUNNING" = 1 ] || echo "   [$p] profile check: docker inspect $(server_ctr "$p") -> BEVFORMER_PRECISION against the pulled manifest's serve profile $p (a mismatch stops the server run, exit 7)"
    echo "   [$p] bevformer_contract_check.sh --first --kind $CONTRACT_KIND --url $HOST_URL --bag $(bag_of "${CELLS%% *}") --bag2 <the second cell's bag or none> --ref-latency-s $REQ_LABEL --out <session>/contract/$p/check   (the FIRST client; exit 7 on a FAIL: server run stopped)"
    echo "   [$p] deadline rule (before any replay, once per profile): JPEG = $D_JPEG_TIMEOUT ms, raised in steps of $D_DEADLINE_STEP ms to $D_JPEG_MARGIN x the idle round trip p99 of the contract check but never above $JPEG_CAP ms$([ "$JPEG_TIMEOUT_SET" = 1 ] && echo " (FIXED to $JPEG_TIMEOUT by option: no rule)"); lossless = $D_LOSSLESS_TIMEOUT ms or $D_LOSSLESS_MARGIN x the PNG round trip, whichever is larger$([ "$LOSSLESS_TIMEOUT_SET" = 1 ] && echo " (FIXED to $LOSSLESS_TIMEOUT by option: no rule)")"
    [ -n "$FAKE" ] || [ "$USE_RUNNING" = 1 ] || echo "   [$p] ttserve.sh smoke bevformer $p -n 1   (warm-up)"
    for id in $(profile_ids "$p"); do
      c="${id%%.*}"; role="${id#*.}"; role_info "$role"
      echo "   [$p] $id: $([ "$R_GATED" = 1 ] && echo GATED || echo reported)  make_tt_bevformer_param.py --backend tt --server-url $(tt_url "$p") --timeout-ms <rule> --image-format $([ "$R_PASS" = lossless ] && echo "png --png-compression $PNG_LEVEL" || echo "jpeg --jpeg-quality $D_JPEG_QUALITY") --score-thre $D_SCORE_THRE --ref-time-source $R_REF$([ "$R_PARITY" = 1 ] && echo " --parity-dump-dir /ttaw_out/parity --parity-dump-tensor-frames $PARITY_FRAMES") ; replay_bevformer.sh $(bag_of "$c") --backend tt --stack patched --ws $WS_TT --ws-install-ro --param-file <that> --tt-url $(tt_url "$p") --rate $([ "$R_PASS" = lossless ] && echo "$LOSSLESS_RATE" || echo "$JPEG_RATE") --ready-regex '$TT_READY_RE' --record-debug --out <session>/replay/${c}__$role ; then docker logs --timestamps --since <start> $(server_ctr "$p") -> server_access.log"
    done
    echo "   [$p] GPU-hidden scan of every TT run (env_check, node log, host compute apps, the server container's devices) -> <session>/gpu_hidden/summary.json"
    if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then echo "   [$p] ttserve.sh stop bevformer $p"; fi
  done
  [ -z "$FAKE" ] && [ "$STOP_DP" = 1 ] && echo "   after the session, on every exit path: $([ "$RESTART_DP" = 1 ] && echo "ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw (only if THIS session stopped a running planner; the manual command is logged BEFORE the attempt; the stop and the restart run in their own session so a second Ctrl-C cannot cut them)" || echo "NOTE lines: the planner stopped by this session is NOT restarted (no --restart-dp-server)")"
  [ -z "$FAKE" ] && [ "$STOP_VIZ" = 1 ] && echo "   RViz (ttaw-aw-viz) is never restarted by this script"
  echo "   exit 2 when a planned item ($(all_ids | wc -l) runs: $(all_ids | tr '\n' ' ')) has no completed result at the end"
  echo "3. SCHEDULE AND ESTIMATE (the constants E_* at the top of this script):"
  schedule
}
if [ "$DRYRUN" = 1 ]; then plan; exit 0; fi

if [ "$PRINT_PINS" = 1 ]; then      # read-only: docker inspect and file hashes; the output is the content of phase3d_pins.sh
  md="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"
  hfs="$HOME/.cache/huggingface/hub/$HF_REPO_DIR"
  rev="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["weights"]["revision"])' "$MANIFEST_PULLED" 2>/dev/null)"
  echo "#!/usr/bin/env bash"
  echo "# phase3d_pins.sh - what the Phase 3d measurement session is run against (sourced by phase3d_matrix.sh). Generated by: phase3d_matrix.sh --print-pins, $(date -u +%FT%TZ), git HEAD $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null)."
  echo "# REGENERATE after the last change to patch 0005, the last rebuild of aw_ws_tt or any chain file (CHAIN_FILES of phase3d_matrix.sh: the measurement chain and the report side), BEFORE the commit that freezes the session;"
  echo "# preflight refuses a real session when anything observed differs. The criteria's own fingerprints (CRIT, FROZEN LOGIC, runtime digest) are constants of phase3d_report.py and lines of docs/phase3/bevformer-criteria.md, not pins of this file."
  echo "PIN_AW_IMAGE_ID=\"$(docker image inspect "$AW_IMAGE" -f '{{.Id}}' 2>/dev/null)\"        # $AW_IMAGE"
  echo "PIN_TT_IMAGE=\"$PIN_TT_IMAGE\""
  echo "PIN_TT_IMAGE_ID=\"$(docker image inspect "$PIN_TT_IMAGE" -f '{{.Id}}' 2>/dev/null)\""
  echo "PIN_PATCH_SHA=\"$(sha256sum "$REPO_ROOT/overlay/patches/0005-bevformer-tt-backend.patch" 2>/dev/null | cut -d' ' -f1)\"                 # overlay/patches/0005-bevformer-tt-backend.patch"
  echo "PIN_LIB_SHA=\"$(sha256sum "$D_WS/install/autoware_tensorrt_bevformer/lib/libautoware_tensorrt_bevformer.so" 2>/dev/null | cut -d' ' -f1)\"                   # installed libautoware_tensorrt_bevformer.so of aw_ws_tt (a rebuild with the same patch is a WARN)"
  echo "PIN_CLIENT_LIB_SHA=\"$(sha256sum "$D_WS/install/autoware_tt_client/lib/libautoware_tt_client.so" 2>/dev/null | cut -d' ' -f1)\"                   # installed libautoware_tt_client.so of aw_ws_tt (the node's HTTP client; a rebuild of the same tree is a WARN)"
  echo "PIN_CLIENT_TREE_SHA=\"$(awk '/autoware_tt_client \(tree\)/ { print $1 }' "$D_WS/overlay_patch.sha256" 2>/dev/null)\"      # the tree hash of autoware_tt_client that overlay_sync.sh recorded in aw_ws_tt/overlay_patch.sha256"
  echo "PIN_PARAM_SRC_SHA=\"$(sha256sum "$D_WS/src/universe/autoware_universe/perception/autoware_tensorrt_bevformer/config/bevformer.param.yaml" 2>/dev/null | cut -d' ' -f1)\"      # the stock bevformer.param.yaml of aw_ws_tt that every parameter file of the session is derived from"
  echo "PIN_ONNX_SHA=\"$(sha256sum "$md/bevformer_small.onnx" 2>/dev/null | cut -d' ' -f1)\"      # the RECONSTRUCTED onnx (decision L1), the baseline's identity"
  echo "PIN_ENGINE_FP16_MD5=\"$(md5sum "$md/bevformer_small.engine" 2>/dev/null | cut -d' ' -f1)\"      # B16 (decision L2): the engine files are never rebuilt"
  echo "PIN_ENGINE_FP32_MD5=\"$(md5sum "$md/bevformer_small_fp32.engine" 2>/dev/null | cut -d' ' -f1)\"      # B32"
  echo "PIN_WEIGHTS_REVISION=\"$rev\"        # changh95/bevformer-small-weights, from the pulled manifest (TT_WEIGHTS_REVISION of the serve profiles)"
  echo "PIN_WEIGHTS_SHA=\"$(sha256sum "$hfs/snapshots/$rev/bevformer_small_epoch_24.safetensors" 2>/dev/null | cut -d' ' -f1)\"      # bevformer_small_epoch_24.safetensors of that revision in the Hugging Face cache"
  echo "PIN_MANIFEST_SHA=\"$(sha256sum "$MANIFEST_PULLED" 2>/dev/null | cut -d' ' -f1)\"      # tt_kernel_manifest.json of the pulled package: the two serve profiles' environments"
  printf 'declare -A PIN_BAG_DB3=('; for q in 019 090; do printf ' [%s]="%s"' "$q" "$(sha256sum "$BAGS_DIR/pandaset_${q}_bevformer/pandaset_${q}_bevformer.db3" 2>/dev/null | cut -d' ' -f1)"; done; echo ' )'
  echo "declare -A PIN_BASELINE_DB3=(  # <seq>:<role> -> sha256 of replay_bag/replay_bag_0.db3 of the pinned TensorRT baseline runs under \$TTAW_HOME/logs/phase3d/trt_front (appendix A of docs/phase3/bevformer-criteria.md; the report verifies all 100 pinned files itself)"
  bq=""; br=""
  for q in 019 090; do for br in "${BASELINE_DB3_RUNS[@]}"; do
    bq="$TTAW_HOME/logs/phase3d/trt_front/p${q}_${br#*:}/replay_bag/replay_bag_0.db3"
    echo "  [$q:${br%%:*}]=\"$(sha256sum "$bq" 2>/dev/null | cut -d' ' -f1)\""
  done; done
  echo ")"
  echo "declare -A PIN_FILE_SHA=(      # sha256 of every file of the measurement chain (phase3d_matrix.sh --print-files; this pins file itself and the docs excluded): preflight compares the FROZEN copy against these"
  for f in "${CHAIN_FILES[@]}"; do
    case "$f" in scripts/autoware/phase3d_pins.sh|docs/*) continue ;; scripts/*) fp="$SELF/../${f#scripts/}" ;; *) fp="$REPO_ROOT/$f" ;; esac
    echo "  [\"$f\"]=\"$(sha256sum "$fp" 2>/dev/null | cut -d' ' -f1)\""
  done
  echo ")"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------------------------------------- session, frozen copy
[ -n "$SESSION" ] || SESSION="p3d_$(date -u +%Y%m%dT%H%M%SZ)"
[[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "--session must be a plain name"
SDIR="$TTAW_HOME/logs/phase3d/$SESSION"
if [ -d "$SDIR" ] && [ "$RESUME" = 0 ] && [ -e "$SDIR/runs.jsonl" ]; then die "$SDIR holds runs already: continue it with --resume (or pick another --session)"; fi
if [ "$RESUME" = 1 ] && [ ! -d "$SDIR" ]; then die "--resume but $SDIR does not exist"; fi
FROZEN="$TTAW_HOME/tmp/frozen_p3d_$SESSION"
if [ "${TTAW_P3D_FROZEN:-0}" != 1 ]; then
  mkdir -p "$TTAW_HOME/tmp" "$SDIR"
  if [ "$REFREEZE" = 1 ] && [ -d "$FROZEN" ]; then mv "$FROZEN" "$FROZEN.old.$(date -u +%s)"; fi
  if [ ! -d "$FROZEN/scripts" ]; then
    mkdir -p "$FROZEN" && cp -a "$SELF/.." "$FROZEN/scripts" && find "$FROZEN/scripts" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
    (cd "$FROZEN/scripts" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1) >"$FROZEN/scripts.tree.sha256"
    echo "frozen copy $FROZEN/scripts taken $(date -u +%FT%TZ) from $SELF (tree sha256 $(cat "$FROZEN/scripts.tree.sha256"))" >>"$SDIR/orchestrator.log"
  fi
  exec env TTAW_P3D_FROZEN=1 TTAW_P3D_REPO="$REPO_ROOT" bash "$FROZEN/scripts/autoware/phase3d_matrix.sh" "${ORIG_ARGS[@]}"
fi
SD="$SELF"
mkdir -p "$SDIR"/{replay,contract,server,console,params,env,gpu_hidden}
echo "$(date -u +%FT%TZ) ${ORIG_ARGS[*]}" >>"$SDIR/commands.txt"
echo "$(date -u +%FT%TZ) ttserve.sh in use: ${TTAW_P3D_TTSERVE:-$SD/../tt/ttserve.sh}" >>"$SDIR/orchestrator.log"
RUNS="$SDIR/runs.jsonl"; DEVS="$SDIR/deviations.txt"; touch "$RUNS" "$DEVS"
DECISION="$SDIR/contract/deadline_decision.json"      # the deadline rule is decided ONCE per profile, from that profile's first contract check, and kept by every later invocation and server run
export TTAW_AW_QUIET=1
[ "$ALLOW_OTHER" = 0 ] || export TTAW_SIM_ALLOW_OTHER_STACKS=1
devi() { grep -qxF -- "$1" "$DEVS" 2>/dev/null || echo "$1" >>"$DEVS"; }
devn() { devi "[numeric] $1"; }      # a departure that changes a number, a deadline, a rate, an instrument or the way a result is chosen
FAKE_LABEL="$FAKE"; [ -n "$FAKE_LABEL" ] || [ "$HOOK" = 0 ] || FAKE_LABEL="ttserve-test-hook"      # the manifest says it when a fake ttserve.sh stood in for the chip
[ -z "$FAKE" ] || devn "REHEARSAL: the TT server is a fake ($FAKE), no chip was used; the TT side of this session is NOT a TT result"
[ "$HOOK" = 0 ] || devn "TEST HOOK: TTAW_P3D_TTSERVE=$TTAW_P3D_TTSERVE stood in for scripts/tt/ttserve.sh: the chip was not used; the TT side of this session is NOT a TT result"
[ "$HOOK" = 0 ] || [ "$CONTRACT_KIND" = chip ] || devn "TEST HOOK: TTAW_P3D_CONTRACT_KIND=$CONTRACT_KIND labels the contract check's server kind: criterion k is not the chip's"
[ "$ALLOW_OTHER" = 0 ] || devi "started next to other ttaw-aw-* containers ($(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)): the host CPU is shared, the rate and latency figures are not a benchmark"
same_num "$JPEG_RATE" "$D_JPEG_RATE" || devn "JPEG pass at --rate $JPEG_RATE instead of $D_JPEG_RATE (option)"
same_num "$LOSSLESS_RATE" "$D_LOSSLESS_RATE" || devn "lossless pass at --rate $LOSSLESS_RATE instead of $D_LOSSLESS_RATE (option)"
[ "$LOSSLESS_TIMEOUT_SET" = 0 ] || devn "lossless deadline fixed to $LOSSLESS_TIMEOUT ms by option (the deadline rule was not applied)"
[ "$JPEG_TIMEOUT_SET" = 0 ] || devn "JPEG deadline fixed to $JPEG_TIMEOUT ms by option (the deadline rule was not applied)"
same_num "$JPEG_CAP" "$D_JPEG_CAP" || devn "--jpeg-cap-ms $JPEG_CAP instead of $D_JPEG_CAP: the cap of the JPEG deadline rule is not the lead's (decision O1: 700 ms, so that the 750 ms output period budget of L10 is reachable)"
same_num "$MAX_HOLD_MIN" "$D_MAX_HOLD_MIN" || devi "--max-hold-min $MAX_HOLD_MIN instead of $D_MAX_HOLD_MIN$([ "$MAX_HOLD_MIN" != 0 ] || echo " (no limit on the hold time)")"
same_num "$PNG_LEVEL" "$D_PNG_LEVEL" || devn "--png-level $PNG_LEVEL instead of $D_PNG_LEVEL"
same_num "$PARITY_FRAMES" "$D_PARITY_FRAMES" || devi "--parity-tensor-frames $PARITY_FRAMES instead of $D_PARITY_FRAMES"
[ "$NO_PREFLIGHT" = 0 ] || devn "--no-preflight: this invocation ran NO preflight (no pin, no commit check, no selftest, no hash check): every pin is unchecked"
[ "$USE_RUNNING" = 0 ] || devn "--use-running-server: the server was not started by this session (not the first client of a fresh boot, boot time and the cold first request unmeasured, the serve profile is UNVERIFIED)"
[ "$REFREEZE" = 0 ] || devn "--refreeze: a new frozen copy of scripts/ was taken in the middle of the session"
same_num "$LOAD_LIMIT" 3.0 || devn "--load-limit $LOAD_LIMIT instead of 3.0"
same_num "$RUN_TIMEOUT" 900 || devn "--run-timeout $RUN_TIMEOUT instead of 900"
same_num "$SETTLE" 5 || devn "--settle $SETTLE instead of 5"
same_num "$LOSSLESS_SETTLE" 15 || devn "--lossless-settle $LOSSLESS_SETTLE instead of 15"
same_num "$JPEG_SETTLE" 10 || devn "--jpeg-settle $JPEG_SETTLE instead of 10"
same_num "$INFRA_RETRIES" 1 || devn "--infra-retries $INFRA_RETRIES instead of 1"
same_num "$MAX_INFRA_FAIL" 2 || devn "--max-infra-failures $MAX_INFRA_FAIL instead of 2"
[ "$BAGS_DIR" = "$D_BAGS_DIR" ] || devn "--bags-dir $BAGS_DIR instead of $D_BAGS_DIR"
[ "$WS_TT" = "$D_WS" ] || devn "--ws $WS_TT instead of $D_WS"
[ "$CELLS" = "p019 p090" ] || devi "--cells \"$CELLS\": a gated cell is not run, the exit condition cannot be PASS"
[ "$PROFILES" = "accurate fast" ] || devi "--profiles \"$PROFILES\": a planned profile is not run"
[ "$FAST_REPEATS" = 1 ] || devi "--fast-repeats $FAST_REPEATS instead of 1: the fast profile's set is larger than the reduced set"
[ "$STOCK_CELLS" = 1 ] || devi "--no-stock-cells: the reported stock-timing cells (ref_time_source=now) are not run"
same_num "$MIN_DISK_GB" 20 || devi "--min-disk-gb $MIN_DISK_GB instead of 20"
same_num "$SERVER_WAIT" "$D_SERVER_WAIT" || devi "--server-wait $SERVER_WAIT instead of $D_SERVER_WAIT"
same_num "$LOAD_WAIT" 180 || devi "--load-wait $LOAD_WAIT instead of 180"
for _r in $RERUN_IDS; do devn "--rerun $_r: an EXTRA attempt of a completed item (the first completed attempt is the run; this one is reported as discarded)"; done
[ "$STOP_VIZ" = 0 ] || devi "--stop-viz given: the owner's RViz stack is stopped (if it is running) before the session and not restarted"
[ "$STOP_DP" = 0 ] || devi "--stop-dp-server given: the planner server is stopped (if its container is running) before the session$([ "$RESTART_DP" = 1 ] && echo " and restarted after it (--restart-dp-server)")"
[ "$RESUME" = 0 ] || devi "--resume given at $(date -u +%FT%TZ): items with a result are skipped"
CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/^Model name/ { gsub(/^ +/, "", $2); print $2; exit }')"

# ---------------------------------------------------------------------------------------------------------------------------------------- bookkeeping
CUR_PROFILE_REC=""
record() {   # ID CELL ROLE KIND STATUS ATTEMPT RC DIR REASON   (the profile is $CUR_PROFILE_REC)
  python3 -I -c 'import json, sys, time
i, cell, role, kind, status, att, rc, d, why, prof = sys.argv[1:11]
print(json.dumps({"id": i, "cell": cell, "role": role, "kind": kind, "profile": prof or None, "status": status, "attempt": int(att), "rc": int(rc), "dir": d, "reason": why, "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))' "$@" "$CUR_PROFILE_REC" >>"$RUNS"
}
have_result() {   # ID -> 0 when ANY attempt of the run is completed (ok or bad_result): the first completed attempt is the run; a later record never undoes it
  python3 -I -c 'import json, sys
sys.exit(0 if any(json.loads(line)["id"] == sys.argv[2] and json.loads(line)["status"] in ("ok", "bad_result") for line in open(sys.argv[1])) else 1)' "$RUNS" "$1"
}
is_rerun() { case "$RERUN_IDS" in *" $1 "*) return 0 ;; esac; return 1; }
skip_item() { have_result "$1" && ! is_rerun "$1"; }      # 0 = the item has its result and no --rerun asks for another attempt
out_for() {   # ID BASE_DIR -> where this attempt writes: the base directory, or <base>.rerunN when the item has a result already (the first attempt's directory is never touched)
  if have_result "$1" && is_rerun "$1"; then echo "$2.rerun$(( $(attempts "$1") + 1 ))"; else echo "$2"; fi
}
attempts() { python3 -I -c 'import json, sys
print(sum(1 for line in open(sys.argv[1]) if json.loads(line)["id"] == sys.argv[2] and json.loads(line)["status"] != "not_run"))' "$RUNS" "$1"; }      # (a record "not_run" = the hold limit stopped the run before it started: it is not an attempt)
decision_get() {   # PROFILE KEY -> the stored value (empty when none)
  python3 -I -c 'import json, sys
try:
    d = json.load(open(sys.argv[1])).get(sys.argv[2]) or {}
except (OSError, ValueError):
    d = {}
v = d.get(sys.argv[3])
print("" if v is None else v)' "$DECISION" "$1" "$2"
}
decision_put() {   # PROFILE JSON (the output of decide_deadlines)
  python3 -I -c 'import json, sys, time
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    d = {}
x = json.loads(sys.argv[3]); x["decided_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
d[sys.argv[2]] = x
json.dump(d, open(sys.argv[1], "w"), indent=1)' "$DECISION" "$1" "$2"
}
settings_json() {   # the numbers this session ran with (read by the report tool)
  python3 -I -c 'import json, sys
a = sys.argv[1:]
cfg = {"session": a[0], "profiles": a[1].split(), "cells": a[2].split(), "lossless_rate": float(a[3]), "jpeg_rate": float(a[4]), "png_level": int(a[5]), "jpeg_quality": int(a[6]), "score_thre": float(a[7]),
       "parity_tensor_frames": int(a[8]), "fast_repeats": int(a[9]), "stock_cells": a[10] == "1", "fake_server": a[11] or None, "cpu_model": a[12] or None, "workspace": a[13],
       "lossless_timeout_fixed_ms": int(a[14]) if a[15] == "1" else None, "jpeg_timeout_fixed_ms": int(a[16]) if a[17] == "1" else None, "max_hold_min": int(a[19])}
try:
    cfg["deadlines"] = json.load(open(a[18]))
except (OSError, ValueError):
    cfg["deadlines"] = {}
json.dump(cfg, open(a[20], "w"), indent=1)' "$SESSION" "$PROFILES" "$CELLS" "$LOSSLESS_RATE" "$JPEG_RATE" "$PNG_LEVEL" "$D_JPEG_QUALITY" "$D_SCORE_THRE" "$PARITY_FRAMES" "$FAST_REPEATS" "$STOCK_CELLS" "${FAKE_LABEL:-}" "${CPU_MODEL:-}" "$WS_TT" \
    "$LOSSLESS_TIMEOUT" "$LOSSLESS_TIMEOUT_SET" "$JPEG_TIMEOUT" "$JPEG_TIMEOUT_SET" "$DECISION" "$MAX_HOLD_MIN" "$SDIR/settings.json"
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
# the FIRST completed attempt (ok or bad_result) of an id is the run; every other record is a discarded attempt, listed beside it and never a replacement.
# An id without a completed attempt is represented by its last record (infra_failed / interrupted).
runs, discarded = [], []
for i in order:
    recs = by_id[i]
    done = [r for r in recs if r["status"] in ("ok", "bad_result")]
    chosen = done[0] if done else recs[-1]
    runs.append(chosen)
    discarded += [{k: r.get(k) for k in ("id", "attempt", "status", "reason", "dir", "t_utc")} for r in recs if r is not chosen]
man = {"session": session, "fake_server": fake or None, "runs": runs, "runs_discarded": discarded, "deviations": [l.strip() for l in open(devs_p) if l.strip()], "started_utc": first_t}
for name in ("settings.json", "chain_commit.txt", "chain_diff_vs_freeze_tag.txt"):
    p = os.path.join(sdir, name)
    if os.path.isfile(p):
        if name.endswith(".json"):
            man.update({k: v for k, v in json.load(open(p)).items() if k != "fake_server"})
        elif name == "chain_commit.txt":
            man["chain_commit"] = open(p).read().strip()
        else:
            man["chain_diff_vs_freeze_tag"] = open(p).read().strip()[:600]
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
    print("bad_result")          # the NODE failed (died, never came up, wrong backend): a result, see replay_bevformer_inside.sh
elif rc == 0:
    print("ok")
elif rc in (6, 7):
    print("bad_result")          # nothing recorded / the player timed out: the run happened and the result is bad
elif rc == 4 and m and m.get("ready_line_seen"):
    print("bad_result")          # the node was ready and died during the play: the SUT failed, a result (3c retried it once as an infrastructure failure)
else:
    print("infra_failed")' "$1" "$2"
}
CUR_ID=""; CUR_CELL=""; CUR_ROLE=""; CUR_KIND=""; CUR_ATT=0; CUR_OUT=""
SERVER_UP=0; SRV_PROFILE=""; SERVER_CTR=""; DP_STOPPED=0; VIZ_STOPPED=0; FAKE_OWNED=0; STOPPING=0; CHILD=""; INFRA_STREAK=0; HAS_RUNS=0; OWNER_RESTORED=0; PLANNER_FAILED=0; PLANNER_DOWN_AT_START=0; NOTES_DONE=0
HOLD_T0=""; HOLD_SET=0; HOLD_EXPIRED=0      # the hold time of the exclusive chip use (--max-hold-min) and the HOLD_HEAVY file
run_detached() {   # CMD... : run in its OWN SESSION (setsid -w), stdin closed. A terminal Ctrl-C goes to the foreground process group; a ttserve.sh stop / start that must run to the end (the chip release, the planner restart) is
  env --default-signal=PIPE setsid -w "$@" </dev/null 3>&-      # not in it, so it cannot be cut in half. Not `trap ''` for INT: an ignored signal would be inherited and ttserve's holder could no longer trap INT.
}      # this script ignores SIGPIPE (below); the children get the default back (`env --default-signal=PIPE`, which leaves every other signal as it was)
PLANNER_CTR="tt-model-diffusion-planner-p150-default"
[ "$HOOK" = 0 ] || PLANNER_CTR="${TTAW_P3D_PLANNER_CTR:-$PLANNER_CTR}"      # TEST HOOK, honoured only together with a fake ttserve.sh: a dummy container stands in for the owner's planner, so that a test can never touch the real one
VIZ_CTR="ttaw-aw-viz"
[ "$HOOK" = 0 ] || VIZ_CTR="${TTAW_P3D_VIZ_CTR:-$VIZ_CTR}"      # TEST HOOK, same rule: a dummy container stands in for the owner's RViz container
TTSERVE_ABS="$REPO_ROOT/scripts/tt/ttserve.sh"      # for the commands printed for a human (absolute, so that they can be pasted from any directory)
PLANNER_START="$TTSERVE_ABS start diffusion-planner --wait 1500 --attach-net ttaw"
TTSERVE="${TTAW_P3D_TTSERVE:-$SD/../tt/ttserve.sh}"      # TTAW_P3D_TTSERVE: a FAKE ttserve.sh for testing the control flow without the chip
REPLAY_SH="$SD/replay_bevformer.sh"; CONTRACT_SH="$SD/bevformer_contract_check.sh"
[ "$HOOK" = 0 ] || { REPLAY_SH="${TTAW_P3D_REPLAY_SH:-$REPLAY_SH}"; CONTRACT_SH="${TTAW_P3D_CONTRACT_SH:-$CONTRACT_SH}"; }
note_owner() { echo "$(date -u +%FT%TZ) $*" >>"$SDIR/owner_stopped.txt" 2>/dev/null; return 0; }
planner_restart() {   # the planner server back, on every exit path; the manual command is logged BEFORE the attempt, so an aborted attempt still leaves the instruction
  local rc=0 h
  log "NOTE (in case this restart is interrupted or fails): to bring the planner server back by hand: $PLANNER_START"
  note_owner "restart of the planner server STARTED (session $SESSION); if it did not finish: $PLANNER_START"
  mkdir -p "$SDIR/server" 2>/dev/null
  run_detached "$TTSERVE" start diffusion-planner --wait 1500 --attach-net ttaw >"$SDIR/server/ttserve_start_diffusion_planner.log" 2>&1 || rc=$?
  if [ "$rc" = 0 ] || [ "$rc" = 4 ]; then      # 4 = READY but the network attach failed (run_rviz_sim.sh does the same): attach again by hand, harmless when attached already
    [ "$rc" = 0 ] || log "the planner server is READY but ttserve.sh could not attach it to the docker network ttaw (exit 4): attaching it by hand"
    [ "$HOOK" = 1 ] || docker network connect ttaw "$PLANNER_CTR" >/dev/null 2>&1 || true
    h="$(curl -fsS -m 5 "$PLANNER_HEALTH_URL/health" 2>/dev/null)"      # captured first: no `curl | grep -q` under pipefail
    log "the Diffusion Planner server was restarted (ttserve.sh exit $rc); /health on $PLANNER_HEALTH_URL: ${h:-no answer}"
    note_owner "restart of the planner server FINISHED: ttserve.sh exit $rc, /health: ${h:-no answer}"
  else
    PLANNER_FAILED=1      # the exit code says so (9 when nothing else failed) and the last lines of the log repeat the command
    log "WARNING: the planner server did not come back (ttserve.sh exit $rc, $SDIR/server/ttserve_start_diffusion_planner.log); start it by hand: $PLANNER_START"
    note_owner "restart of the planner server FAILED (exit $rc): $PLANNER_START"
  fi
}
PLANNER_HEALTH_URL="http://127.0.0.1:20000"; [ "$HOOK" = 0 ] || PLANNER_HEALTH_URL="${HOST_URL}"      # (the planner's own port; a rehearsal never reads it)
STOP_CMD_HINT() { echo "$TTSERVE_ABS stop bevformer ${SRV_PROFILE:-<profile>}"; }
# What this session stopped goes back, ON EVERY EXIT PATH (the normal end, a failed stage, an interrupt): after the bevformer server has released the chip, the Diffusion Planner server is restarted when
# --restart-dp-server was given, and the NOTE lines say what the owner has to do for whatever is not restarted (RViz never is). Idempotent, EXCEPT that a refusal because the bevformer server may still hold
# the chip is not final: the cleanup tries to stop the server once more and calls this again.
restore_owner() {
  [ "$OWNER_RESTORED" = 0 ] || return 0
  OWNER_RESTORED=1
  if [ "$DP_STOPPED" = 1 ]; then
    if [ "$RESTART_DP" = 1 ] && [ "$SERVER_UP" = 1 ]; then
      OWNER_RESTORED=0
      log "WARNING: the bevformer server is still marked up (THE CHIP MAY BE HELD): the Diffusion Planner server is NOT restarted; by hand: $(STOP_CMD_HINT), then $PLANNER_START"
      note_owner "the planner server was NOT restarted because the bevformer server may still hold the chip: $(STOP_CMD_HINT), then $PLANNER_START"
    elif [ "$RESTART_DP" = 1 ]; then
      log "--restart-dp-server: $PLANNER_START"
      planner_restart
    else
      log "NOTE: the Diffusion Planner server was stopped by this session and is NOT restarted: $PLANNER_START"
    fi
  fi
  if [ "$VIZ_STOPPED" = 1 ]; then log "NOTE: the owner's RViz container $VIZ_CTR was stopped by --stop-viz and is NOT restarted by this script (what it was running: $SDIR/owner_stopped.txt; usually scripts/autoware/run_rviz_sim.sh --backend tt, with the flags the owner used)"; fi
}
final_notes() {   # the LAST lines of every run that stopped something of the owner's: what is still to be done by hand (once; the normal end calls it, an interrupted run gets it from cleanup)
  [ "$NOTES_DONE" = 0 ] || return 0
  NOTES_DONE=1
  if [ "$PLANNER_FAILED" = 1 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server was NOT restored (the restart failed or was cut: $SDIR/server/ttserve_start_diffusion_planner.log). After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ] && [ "$SERVER_UP" = 1 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server is DOWN and the bevformer server may still hold the chip. After 'source $REPO_ROOT/scripts/env.sh': $(STOP_CMD_HINT) ; then $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ] && [ "$RESTART_DP" = 0 ]; then log "OWNER ACTION NEEDED: the Diffusion Planner server was stopped by this session and is not restarted (no --restart-dp-server). After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"
  elif [ "$DP_STOPPED" = 1 ]; then log "the Diffusion Planner server was stopped by this session and restarted (details above)"
  elif [ "$PLANNER_DOWN_AT_START" = 1 ]; then log "NOTE: the Diffusion Planner server was already DOWN when the session opened and this session did not start it. After 'source $REPO_ROOT/scripts/env.sh': $PLANNER_START"; fi
  if [ "$VIZ_STOPPED" = 1 ]; then log "OWNER ACTION NEEDED: the RViz container $VIZ_CTR was stopped by --stop-viz and is not restarted by this script: what it was running is in $SDIR/owner_stopped.txt (usually scripts/autoware/run_rviz_sim.sh --backend tt)"; fi
  return 0
}
cleanup() {
  trap '' PIPE      # (again, for the case that the trap above was reset): nothing below may die of SIGPIPE
  # a second Ctrl-C / TERM / HUP must not abort the release and the restart half-way: log it and carry on. The two children that matter run in their own session (run_detached).
  trap 'log "signal ignored: the cleanup (chip release, planner restart) is in progress and runs to the end"' INT TERM HUP
  STOPPING=1
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -TERM "$CHILD" 2>/dev/null
    local w; for w in $(seq 1 100); do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.1; done      # POLL (bash reaps its own children as they end); `wait` would block for as long as a stubborn child lives
    # a child that ignores TERM (a client of the server or a replay script, never a TT lock-holder: ttserve.sh detaches that one itself) must not hold the chip release back for ever
    if kill -0 "$CHILD" 2>/dev/null; then log "the running child (pid $CHILD) ignored TERM for 10 s: KILL (it is a client, not a server holder)"; kill -KILL "$CHILD" 2>/dev/null; fi
  fi
  local c
  for c in "$PFX-replay" "$PFX-ref"; do docker inspect "$c" >/dev/null 2>&1 && { run_detached docker stop -t 30 "$c" >/dev/null 2>&1; run_detached docker rm "$c" >/dev/null 2>&1; }; done
  [ -z "$CUR_ID" ] || { record "$CUR_ID" "$CUR_CELL" "$CUR_ROLE" "$CUR_KIND" interrupted "$CUR_ATT" 143 "${CUR_OUT#"$SDIR"/}" "orchestrator stopped while the run was in flight"; CUR_ID=""; }
  server_sampler_stop
  if [ "$SERVER_UP" = 2 ]; then      # a signal arrived while the detached `ttserve.sh stop` ran: it has ended now; stop a second time only when the container is still there
    if [ "$(ctr_state "$SERVER_CTR")" = gone ]; then SERVER_UP=0; log "== CHIP RELEASED: the bevformer server is gone (the stop that was in progress when the signal arrived did it)"; else SERVER_UP=1; fi
  fi
  if [ "$SERVER_UP" = 1 ] || [ "$OWNER_RESTORED" = 0 ]; then NOTES_DONE=0; fi      # the cleanup is about to log something again (a stop that is tried once more): the notes must be the LAST lines
  if [ "$SERVER_UP" = 1 ]; then log "cleanup: releasing the chip: stopping the TT server we started"; server_stop interrupted; fi
  if [ "$FAKE_OWNED" = 1 ]; then server_stop interrupted; run_detached docker rm -f "$PFX-fake" >/dev/null 2>&1 || true; fi
  release_hold       # HOLD_HEAVY goes with the chip
  restore_owner      # after the chip is released: restart the planner server (--restart-dp-server) and print the NOTE lines, also when we were interrupted
  final_notes
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP
# When the console reader is gone (`matrix ... 2>&1 | tee con.log` and the tee dies, `| head`, a closed terminal pipe) the FIRST write to stderr would kill this script with SIGPIPE; an EXIT trap does not run on
# death by a signal, so the server would never be stopped and the planner never restarted. SIGPIPE is ignored from here on (a failed write is only an error return; log() still reaches orchestrator.log).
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

# ---------------------------------------------------------------------------------------------------------------------------------------- hold time (decision O2) and HOLD_HEAVY (safety review C4)
# The exclusive chip use begins when the owner's holders are about to be stopped (hold_begin, in stage_tt) and ends when the chip is released (release_hold). --max-hold-min N: N minutes after it began no NEW cell and no
# NEW profile is started (hold_gate); the planned runs that did not start are recorded as NOT RUN (runs.jsonl status not_run: no attempt, `--resume` runs them later), the server that is up is stopped and the owner's stacks
# are restored on the usual paths. A run that is under way is never cut by the limit, and neither is the retry of an infrastructure failure of such a run.
hold_elapsed_s() {   # seconds since hold_begin (plus the test hook's fake clock: TTAW_P3D_HOLD_EXTRA_S_FILE, honoured only with a fake ttserve.sh)
  local extra=0
  if [ "$HOOK" = 1 ] && [ -n "${TTAW_P3D_HOLD_EXTRA_S_FILE:-}" ] && [ -f "$TTAW_P3D_HOLD_EXTRA_S_FILE" ]; then extra="$(tr -dc 0-9 <"$TTAW_P3D_HOLD_EXTRA_S_FILE")"; fi
  awk -v t0="${HOLD_T0:-0}" -v t1="$(now)" -v x="${extra:-0}" 'BEGIN { printf "%.0f", t1 - t0 + x }'
}
hold_begin() {
  HOLD_T0="$(now)"
  log "== EXCLUSIVE CHIP USE begins (the owner's holders are stopped next): hold limit $([ "$MAX_HOLD_MIN" = 0 ] && echo "none (--max-hold-min 0)" || echo "$MAX_HOLD_MIN minutes (--max-hold-min)")"
  [ -n "$HOLD_FILE" ] || return 0
  if [ -e "$HOLD_FILE" ]; then log "NOTE: $HOLD_FILE exists already (not this session's): it is left alone and not removed at the end"; return 0; fi
  mkdir -p "$(dirname "$HOLD_FILE")" 2>/dev/null
  if echo "phase3d_matrix.sh session $SESSION pid $$ since $(date -u +%FT%TZ): exclusive chip use; remove this file only when that process is gone" >"$HOLD_FILE" 2>/dev/null; then
    HOLD_SET=1; log "$HOLD_FILE created: heavy scripts of the other lanes refuse to start while it exists; removed again when the chip is released (if this script is killed: rm $HOLD_FILE)"
  else log "WARNING: could not create $HOLD_FILE: the other lanes' heavy scripts are not held off"; fi
}
hold_gate() {   # WHAT: 0 = a NEW cell or profile may start, 1 = the hold limit is reached (logged and recorded once)
  [ "$MAX_HOLD_MIN" != 0 ] && [ -n "$HOLD_T0" ] || return 0
  [ "$(hold_elapsed_s)" -ge $((MAX_HOLD_MIN * 60)) ] || return 0
  if [ "$HOLD_EXPIRED" = 0 ]; then
    HOLD_EXPIRED=1
    log "HOLD LIMIT: $(awk -v s="$(hold_elapsed_s)" 'BEGIN { printf "%.1f", s / 60 }') minutes of exclusive chip use (--max-hold-min $MAX_HOLD_MIN) at ${1:-a gate}: no new cell or profile is started, the rest is recorded as NOT RUN"
    devi "HOLD LIMIT (--max-hold-min $MAX_HOLD_MIN) reached at $(date -u +%FT%TZ) before ${1:-a gate}: the planned runs that had not started are recorded as NOT RUN (runs.jsonl status not_run)"
  fi
  return 1
}
mark_not_run() {   # PROFILE ID... : the planned runs of that profile that the hold limit kept from starting (a run that has a result already is not touched)
  local p="$1" id n=0; shift
  CUR_PROFILE_REC="$p"
  for id in "$@"; do
    have_result "$id" && continue
    record "$id" "${id%%.*}" "${id#*.}" tt not_run 0 0 "" "NOT RUN: the hold limit (--max-hold-min $MAX_HOLD_MIN) was reached before it started"
    n=$((n + 1))
  done
  [ "$n" = 0 ] || log "NOT RUN ($p): $n planned run(s): $*"
}
release_hold() {   # idempotent (the normal end and cleanup() both call it); logs before the NOTE lines that must stay the last ones
  [ -n "$HOLD_T0" ] || return 0
  local el; el="$(awk -v s="$(hold_elapsed_s)" 'BEGIN { printf "%.1f", s / 60 }')"
  if [ "$HOLD_SET" = 1 ]; then rm -f "$HOLD_FILE" 2>/dev/null; HOLD_SET=0; log "$HOLD_FILE removed (the chip is released)"; fi
  log "exclusive chip use lasted $el minutes (hold limit $([ "$MAX_HOLD_MIN" = 0 ] && echo none || echo "$MAX_HOLD_MIN minutes"))"
  HOLD_T0=""
}

# ---------------------------------------------------------------------------------------------------------------------------------------- one run (with retry on infrastructure failures)
exec_run() {   # ID CELL ROLE KIND OUTDIR CMD...   (the command must write replay_meta.json into OUTDIR for the classification)
  local id="$1" cell="$2" role="$3" kind="$4" out="$5"; shift 5
  if skip_item "$id"; then log "skip $id (has a result)"; return 0; fi
  load_gate "before $id" || return 4
  HAS_RUNS=1; EXEC_RAN=1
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

# ---------------------------------------------------------------------------------------------------------------------------------------- the TT server (one profile per start)
ctr_state() {   # NAME -> running | exited | created | ... | gone (docker says there is no such container) | unknown (docker does not answer: treated as "may exist" by every caller)
  local o; o="$(docker inspect -f '{{.State.Status}}' "$1" 2>&1)"
  case "$o" in
    *"No such object"*|*"No such container"*) echo gone ;;
    ""|*[[:space:]]*|*Error*|*Cannot*) echo unknown ;;
    *) echo "$o" ;;
  esac
}
SERVER_SAMPLER_PID=""
server_sampler_start() {   # the TT SERVER container is part of criterion d: its docker inspect (devices) and a host sample every 3 s of its pids against the compute apps nvidia-smi sees
  [ -z "$FAKE" ] || return 0
  local sd="$SDIR/server/$SRV_PROFILE"
  docker inspect "$SERVER_CTR" -f '{"Devices": {{json .HostConfig.Devices}}, "DeviceRequests": {{json .HostConfig.DeviceRequests}}}' >"$sd/container_devices.json" 2>"$sd/container_devices.err" || rm -f "$sd/container_devices.json"
  ( while kill -0 "$$" 2>/dev/null; do      # ends with the matrix (a SIGKILL of it must not leave a sampler writing every 3 s for ever)
      apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | tr '\n' ';')"
      pids="$(docker top "$SERVER_CTR" -eo pid 2>/dev/null | tail -n +2 | tr -d ' ' | tr '\n' ' ')"
      echo "$(date +%s) apps: ${apps:-none} | container_pids: ${pids:-none}"
      sleep 3
    done ) >>"$sd/gpu_apps_server.txt" 2>&1 &
  SERVER_SAMPLER_PID=$!
}
server_sampler_stop() { if [ -n "$SERVER_SAMPLER_PID" ]; then kill "$SERVER_SAMPLER_PID" 2>/dev/null; wait "$SERVER_SAMPLER_PID" 2>/dev/null; SERVER_SAMPLER_PID=""; fi; return 0; }
server_start() {   # PROFILE   0 = up
  local p="$1" i health t0 t1 rc w; w="$(date -u +%Y%m%dT%H%M%SZ)"
  SRV_PROFILE="$p"; SERVER_CTR="$(server_ctr "$p")"; mkdir -p "$SDIR/server/$p"
  if [ -n "$FAKE" ]; then
    docker rm -f "$PFX-fake" >/dev/null 2>&1 || true
    docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw >/dev/null
    mkdir -p "$SDIR/server/$p/stub_record"
    # the real server application with the package's stand-in model; --record keeps, per request, what its real host code computed (the stream ids and the `fresh` flags are the only server-side stream evidence)
    docker run -d --name "$PFX-fake" --network ttaw -p "127.0.0.1:$FAKE_PORT:20000" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal \
      -v "$SD:/ttaw_scripts:ro" -v "$SDIR/server/$p/stub_record:/ttaw_record" "$TT_IMAGE" /ttaw_scripts/bevformer_stub_server.py --port 20000 --delay-ms 35 --first-delay-ms 300 --record /ttaw_record >/dev/null || return 1
    FAKE_OWNED=1; t0="$(now)"
    for i in $(seq 1 240); do
      health="$(curl -s -m 2 "$FAKE_HOST_URL/health" 2>/dev/null)"      # captured first: no `curl | grep -q` under pipefail
      if [[ "$health" == *'"ok"'* ]]; then echo "start profile=$p rc=0 boot_s=$(awk -v a="$t0" -v b="$(now)" 'BEGIN{printf "%.1f", b-a}') started_utc=$(date -u +%FT%TZ) fake=stub" >>"$SDIR/server/boot.txt"; return 0; fi
      sleep 0.5; done
    return 1
  fi
  if [ "$USE_RUNNING" = 1 ]; then
    health="$(curl -s -m 5 "$HOST_URL/health")"      # captured first: no `curl | grep -q` under pipefail (grep -q closing the pipe early gives curl exit 141)
    [[ "$health" == *'"bevformer-p150"'* ]] || { log "FAIL: --use-running-server but no healthy bevformer-p150 server answers on $HOST_URL"; return 1; }
    return 0
  fi
  log "== CHIP SESSION: ttserve.sh start bevformer $p --wait $SERVER_WAIT --attach-net ttaw"
  SERVER_UP=1     # from here on the cleanup stops it, also when this script is interrupted DURING the boot (ttserve.sh stop waits for a boot to settle)
  t0="$(now)"
  # one log per boot, a resumed server run does not overwrite the first boot. run_child (a background child + wait): a TERM / INT acts AT ONCE; the cleanup then kills only this waiting `ttserve.sh start`
  # (the lock-holder it spawned is detached and goes on) and `ttserve.sh stop bevformer <profile>` waits for the boot to settle and stops the server.
  run_child "$SDIR/server/$p/ttserve_start.$w.log" env TTSERVE_BOOT_TIMEOUT="$SERVER_WAIT" "$TTSERVE" start bevformer "$p" --wait "$SERVER_WAIT" --attach-net ttaw; rc=$RC      # (ttserve's own bound on the boot is 1500 s by default: it follows --server-wait, else a boot of 1500 to 1800 s would fail inside ttserve although we still wait)
  t1="$(now)"
  echo "start profile=$p rc=$rc boot_s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') started_utc=$(date -u +%FT%TZ) log=$p/ttserve_start.$w.log" >>"$SDIR/server/boot.txt"
  env --default-signal=PIPE "$TTSERVE" status bevformer "$p" </dev/null 3>&- >"$SDIR/server/$p/ttserve_status_after_start.$w.txt" 2>&1
  if [ "$rc" = 4 ]; then      # exit 4 of ttserve.sh start = READY but `--attach-net` failed (run_rviz_sim.sh and the planner restart handle it the same way): the replay containers reach the server by its name on the network ttaw only
    log "ttserve.sh start bevformer $p: the server is READY but the network attach failed (exit 4): connecting $SERVER_CTR to the docker network ttaw by hand"
    [ "$HOOK" = 1 ] || docker network connect ttaw "$SERVER_CTR" >/dev/null 2>&1 || true
    if [ "$HOOK" = 0 ]; then case " $(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}' "$SERVER_CTR" 2>/dev/null) " in *" ttaw "*) ;; *) log "FAIL: $SERVER_CTR is not on the docker network ttaw"; return 1 ;; esac; fi
    devi "ttserve.sh start bevformer $p exited 4 (READY, the network attach failed): $SERVER_CTR was connected to the network ttaw by hand"
    rc=0
  fi
  [ "$rc" = 0 ] || { log "FAIL: ttserve.sh start bevformer $p exited $rc (see $SDIR/server/$p/ttserve_start.$w.log)"; return 1; }
  log "server ($p) ready after $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s"
}
profile_check() {   # PROFILE -> 0 = the profile the container runs is the one asked for (or it cannot be read: recorded), 1 = a MISMATCH. The HTTP /info does not show the profile (docs/phase3/bevformer-reference.md 8.3).
  local p="$1" want got sd="$SDIR/server/$1"
  docker inspect "$SERVER_CTR" >"$sd/container_inspect.json" 2>"$sd/container_inspect.err" || true
  [ -z "$FAKE" ] && [ "$HOOK" = 0 ] && [ "$USE_RUNNING" = 0 ] || { echo "profile $p: not checked (rehearsal or a running server)" >"$sd/profile_check.txt"; return 0; }
  want="$(python3 -I -c 'import json, sys
m = json.load(open(sys.argv[1]))
for p in m["container"]["serve_profiles"]:
    if p["name"] == sys.argv[2]:
        print(p["env"].get("BEVFORMER_PRECISION", ""))' "$MANIFEST_PULLED" "$p" 2>/dev/null)"
  got="$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$SERVER_CTR" 2>/dev/null | sed -n 's/^BEVFORMER_PRECISION=//p' | head -1)"
  echo "profile $p: pulled manifest BEVFORMER_PRECISION=${want:-?}; container $SERVER_CTR environment BEVFORMER_PRECISION=${got:-<not in the environment>}" >"$sd/profile_check.txt"
  if [ -z "$want" ]; then log "WARNING: the pulled manifest has no BEVFORMER_PRECISION for the profile $p: the profile of the running server is not verified ($sd/profile_check.txt)"; devi "the serve profile $p could not be verified against the pulled manifest"; return 0; fi
  if [ -z "$got" ]; then log "WARNING: the server container does not show BEVFORMER_PRECISION in its environment: the profile $p is not verified from it ($sd/profile_check.txt)"; devi "the serve profile $p was not verified: the container environment has no BEVFORMER_PRECISION"; return 0; fi
  [ "$want" = "$got" ] || { log "FAIL: the server container runs BEVFORMER_PRECISION=$got, the profile $p is $want"; return 1; }
  log "serve profile $p verified: BEVFORMER_PRECISION=$got"
  return 0
}
stop_log_clean() {   # LOG -> 0 when a failed `ttserve.sh stop` log shows NO check that says the chip may still be in use (a cosmetic failure is verified, not assumed): flock held, fuser, a holder still alive
  ! grep -qE '^ +\[FAIL\] +(fuser|flock)|still alive after' "$1" 2>/dev/null
}
stop_log_fails() { { grep -E '\[FAIL\]|still alive after' "$1" 2>/dev/null || true; } | cut -c1-160 | paste -sd';' - ; }
server_stop() {   # [reason]   rc 0 = the chip is released; rc != 0 and SERVER_UP stays 1 = the server container STILL EXISTS (the chip may be held): nothing may restart the planner
  server_sampler_stop
  if [ -n "$FAKE" ]; then
    if [ "$FAKE_OWNED" = 1 ]; then
      docker logs --timestamps "$PFX-fake" >"$SDIR/server/$SRV_PROFILE/container_stub.$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1; docker rm -f "$PFX-fake" >/dev/null 2>&1; FAKE_OWNED=0
      echo "stop profile=$SRV_PROFILE rc=0 reason=${1:-done} utc=$(date -u +%FT%TZ) fake=stub" >>"$SDIR/server/boot.txt"
    fi
    return 0
  fi
  if [ "$USE_RUNNING" = 1 ] || [ "$SERVER_UP" != 1 ]; then return 0; fi
  local p="$SRV_PROFILE" sd="$SDIR/server/$SRV_PROFILE"
  mkdir -p "$sd"
  docker logs --timestamps "$SERVER_CTR" >"$sd/container_$p.$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
  SERVER_UP=2      # "being stopped": a signal that arrives while the detached stop runs is handled after it returns, and the cleanup then must not stop the (already gone) server a second time
  run_detached "$TTSERVE" stop bevformer "$p" >"$sd/ttserve_stop.log" 2>&1; local rc=$? st ok=0
  echo "stop profile=$p rc=$rc reason=${1:-done} utc=$(date -u +%FT%TZ)" >>"$SDIR/server/boot.txt"
  if [ "$rc" != 0 ]; then
    # ttserve.sh stop also fails on a cosmetic post-stop check with the chip free: judge by the container AND by the checks that mean "the chip is in use". The chip is released when the container is CONFIRMED gone,
    # or exists but is not running (created / exited / dead) and the stop log shows no fuser / flock FAIL and no holder that stayed alive; any other answer (running, or docker does not answer) keeps it marked up.
    st="$(ctr_state "$SERVER_CTR")"
    case "$st" in
      gone) ok=1 ;;
      created|exited|dead) stop_log_clean "$sd/ttserve_stop.log" && ok=1 ;;
    esac
    if [ "$ok" = 1 ]; then log "WARNING: ttserve.sh stop bevformer $p exited $rc but the container $SERVER_CTR is $st and no check says the chip is in use: the chip is released ($sd/ttserve_stop.log; failed lines: $(stop_log_fails "$sd/ttserve_stop.log"))"
    else
      SERVER_UP=1
      log "FAIL: ttserve.sh stop bevformer $p exited $rc and the container $SERVER_CTR is '${st:0:80}' (failed lines: $(stop_log_fails "$sd/ttserve_stop.log")): THE CHIP MAY STILL BE HELD by the bevformer server ($sd/ttserve_stop.log); the planner server is NOT restarted; stop it with $(STOP_CMD_HINT)"
      echo "stop FAILED profile=$p rc=$rc container='${st:0:80}' utc=$(date -u +%FT%TZ): chip may be held" >>"$SDIR/server/boot.txt"
      return "$rc"
    fi
  fi
  SERVER_UP=0
  log "== CHIP RELEASED: ttserve.sh stop bevformer $p exited $rc ($sd/ttserve_stop.log)"
  return 0
}
running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }      # only a RUNNING container is stopped, and only what this session stopped is restarted
release_owner() {
  [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] || return 0
  if [ "$STOP_VIZ" = 1 ]; then
    if running "$VIZ_CTR"; then
      log "--stop-viz: docker stop -t 30 $VIZ_CTR"; devi "stopped the owner's RViz container $VIZ_CTR at $(date -u +%FT%TZ) on request (--stop-viz)"
      # the container is `sleep infinity`; the planning simulator, the helpers and a host-side rviz_mouse watcher were started by docker exec / run_rviz_sim.sh and `docker start` would bring back only the sleep.
      # What it was running is recorded BEFORE the stop (read-only docker and ps commands), so that the owner's stack can be started again as it was.
      {
        echo "$(date -u +%FT%TZ) RViz container $VIZ_CTR is being stopped by this session; it is NOT restarted by the script. Restart: scripts/autoware/run_rviz_sim.sh --backend tt (with the flags the owner used; they are not stored anywhere), NOT docker start (the container is 'sleep infinity')."
        echo "== docker inspect (Config.Cmd, Env, Mounts, Networks, Devices)"
        docker inspect "$VIZ_CTR" -f 'Cmd={{json .Config.Cmd}} Entrypoint={{json .Config.Entrypoint}}{{"\n"}}Env={{json .Config.Env}}{{"\n"}}Mounts={{range .Mounts}}{{.Source}}:{{.Destination}} {{end}}{{"\n"}}Networks={{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}{{"\n"}}Devices={{json .HostConfig.Devices}} DeviceRequests={{json .HostConfig.DeviceRequests}}' 2>&1 | cut -c1-1500
        echo "== docker top $VIZ_CTR"; docker top "$VIZ_CTR" -eo pid,args 2>&1 | cut -c1-400
        echo "== host processes of the RViz helpers"; ps -eo pid,args | awk '/rviz_mouse|run_rviz_sim/ && !/awk/' | cut -c1-300
      } >>"$SDIR/owner_stopped.txt" 2>&1
      VIZ_STOPPED=1      # set BEFORE the stop: an interrupt in the middle of it still gets its NOTE
      run_detached docker stop -t 30 "$VIZ_CTR" >/dev/null 2>&1
      if running "$VIZ_CTR"; then log "FAIL: $VIZ_CTR is still running after docker stop: nothing else is touched (the planner server is not stopped)"; VIZ_STOPPED=0; return 1; fi
    else log "--stop-viz: $VIZ_CTR is not running: nothing to stop"; fi
  fi
  if [ "$STOP_DP" = 1 ]; then
    if running "$PLANNER_CTR"; then
      log "--stop-dp-server: ttserve.sh stop diffusion-planner"; devi "stopped the Diffusion Planner server at $(date -u +%FT%TZ) on request (--stop-dp-server)"
      # written BEFORE the stop, so that a SIGKILL or an OOM kill of this script still leaves the exact command that gives the owner's server back
      note_owner "the Diffusion Planner server is being stopped by this session (session $SESSION); to restart it: $PLANNER_START"
      DP_STOPPED=1       # set BEFORE the stop: an interrupt in the middle of it still gets its restart / NOTE
      if ! run_detached "$TTSERVE" stop diffusion-planner >"$SDIR/server/ttserve_stop_diffusion_planner.log" 2>&1; then
        # judged like the bevformer stop (server_stop): ttserve.sh stop also fails on a cosmetic post-stop check with the chip free. The session goes on only when the container is gone / not running AND the stop log shows
        # no check that says the chip is in use (fuser, flock, a holder that stayed alive); a planner that is still running was not stopped (nothing to restart), anything else is restarted by the exit path.
        local pst; pst="$(ctr_state "$PLANNER_CTR")"
        case "$pst" in
          gone|created|exited|dead)
            if stop_log_clean "$SDIR/server/ttserve_stop_diffusion_planner.log"; then
              log "WARNING: ttserve.sh stop diffusion-planner exited non-zero but the planner container is $pst and no check says the chip is in use (failed lines: $(stop_log_fails "$SDIR/server/ttserve_stop_diffusion_planner.log")): the session goes on"
              devi "ttserve.sh stop diffusion-planner exited non-zero (post-stop check) with the container $pst and no fuser / flock failure: the session went on at $(date -u +%FT%TZ)"
            else
              log "FAIL: could not stop the planner server cleanly: the container is $pst but the stop log says the chip may be in use ($(stop_log_fails "$SDIR/server/ttserve_stop_diffusion_planner.log")): the session is NOT started; the planner is restarted"
              return 1
            fi ;;
          *)
            log "FAIL: could not stop the planner server (its container is '$pst')"
            [ "$pst" != running ] || DP_STOPPED=0
            return 1 ;;
        esac
      fi
    else
      # a planner that is not running was stopped by someone else; this session cannot know why and does NOT start it: say so loudly, in the log, the deviations and owner_stopped.txt
      log "WARNING: --stop-dp-server: the planner server container is NOT running at the start of the session (stopped by hand?): nothing is stopped and this session will NOT start it afterwards (--restart-dp-server only restarts what it stopped)"
      PLANNER_DOWN_AT_START=1
      devi "WARNING --stop-dp-server: the planner server container was not running at the start of the session: it is not restarted by this session"
      note_owner "WARNING: the planner server was already down when the session started; it is NOT restarted by this session: $PLANNER_START"
    fi
  fi
}

# ---------------------------------------------------------------------------------------------------------------------------------------- gates and preflight
# chip_preflight PROFILE: `ttserve.sh preflight bevformer PROFILE`, the only chip check by ttserve.sh before the first start. It runs INSIDE the session, after release_owner: the owner's holders are stopped, so the
# checks `containers`, `fuser` and `port` are no longer expected to refuse. It can read the chip (tt-smi under a momentary lock): that is why a bare preflight never calls it (decision O6 / O14). Returns 0 = passed,
# 5 = refused (nothing is started; the caller returns 5 and the exit path restores the owner's stacks). Skipped for a fake server and for --use-running-server.
chip_preflight() {
  [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] || return 0
  local p="$1" f="$SDIR/server/ttserve_preflight.txt"
  mkdir -p "$SDIR/server"
  log "== chip preflight (inside the session, the owner's holders are stopped): ttserve.sh preflight bevformer $p"
  run_child "$f" timeout -s TERM 120 "$TTSERVE" preflight bevformer "$p"
  if [ "$RC" = 0 ]; then pf chip_session PASS "ttserve.sh preflight bevformer $p rc=0 inside the session, after the owner's holders were stopped ($f)"; return 0; fi
  pf chip_session FAIL "ttserve.sh preflight bevformer $p rc=$RC inside the session: $(tail -n 3 "$f" | tr '\n' ' ' | cut -c1-240)"
  log "FAIL: the chip preflight refused (rc $RC, $f): no server is started; the owner's stacks are restored as far as the flags say"
  return 5
}
HOLDER_RE='^tt-model-'
[ "$HOOK" = 0 ] || HOLDER_RE="^(${PLANNER_CTR}|$(server_ctr accurate)|$(server_ctr fast))\$|${TTAW_P3D_HOLDER_RE:-^\$}"      # TEST HOOK: with a fake ttserve.sh only the dummy planner / server containers (and an optional dummy pattern) count as TT holders, never the owner's real ones
other_chip_holders() {   # the running containers that hold or may hold the chip and that this session may NOT stop: every tt-model-* container (the planner server is excluded only when --stop-dp-server says it is this session's to stop),
  local n d out="" dev     # and any other container that maps a /dev/tenstorrent* device. A second holder is not "the planner": the session would stop the owner's planner for nothing and the server start would be refused.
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
      { [ "$HOOK" = 1 ] && [[ "$n" == tt-model-* ]]; } && continue      # (test hook: the owner's real containers are never judged by a rehearsal)
      case " $out " in *" $n "*) ;; *) out="$out $n" ;; esac
    done < <(docker inspect -f '{{.Name}} {{range .HostConfig.Devices}}{{.PathOnHost}}={{.PathInContainer}} {{end}}' $ids 2>/dev/null)
  fi
  echo "${out# }"
}
existing_servers() {   # the TT server containers of any serve profile that exist already (in any state): not this session's, never stopped by it
  local p out="" st seen=" "
  for p in $PROFILE_ORDER; do
    local n; n="$(server_ctr "$p")"; case "$seen" in *" $n "*) continue ;; esac; seen="$seen$n "
    st="$(ctr_state "$n")"; [ "$st" = gone ] || out="$out $n($st)"
  done
  echo "${out# }"
}
chip_gate() {   # 0 = the chip is free to take, 1 = refused (logged): BEFORE anything of the owner's is touched
  local ex other; ex="$(existing_servers)"
  if [ -n "$ex" ]; then
    log "GATE: a bevformer server container exists already: $ex: it is not this session's and it is not touched; the session is NOT started and the owner's stacks are untouched. Stop it yourself ($TTSERVE_ABS stop bevformer <profile>) or use --use-running-server"
    return 1
  fi
  other="$(other_chip_holders)"
  if [ -n "$other" ]; then
    log "GATE: another container holds or may hold the chip: $other: the session is NOT started and the owner's stacks are untouched (the planner server is the only holder --stop-dp-server stops)"
    return 1
  fi
  return 0
}
replay_blockers() {   # what makes replay_bevformer.sh REFUSE (exit 3, which the matrix would record as an infrastructure failure after the planner is stopped and the server booted): any RUNNING container with 'replay' in its name,
  local st nm out=""      # any other running ttaw-aw-* container, and any container (running or not) of this session's prefix (a stale $PFX-replay of a killed run)
  while read -r st nm; do
    [ -n "$nm" ] || continue
    case "$nm" in
      "$PFX"-*) out="$out $nm($st)" ;;
      *replay*|ttaw-r3*|ttaw-p3cs*) [ "$st" != running ] || out="$out $nm($st)" ;;
      ttaw-aw-*)      # replay_bevformer.sh also refuses while ANY other ttaw-aw-* stack runs (unless TTAW_SIM_ALLOW_OTHER_STACKS=1, which --allow-other-stacks sets); the RViz container is no obstacle when --stop-viz stops it first
        [ "$st" = running ] && [ "$ALLOW_OTHER" = 0 ] && ! { [ "$STOP_VIZ" = 1 ] && [ "$nm" = "$VIZ_CTR" ]; } && out="$out $nm($st)" ;;
    esac
  done < <(docker ps -a --format '{{.State}} {{.Names}}' 2>/dev/null)
  echo "${out# }"
}
port_busy() { local o; o="$(ss -ltnH "sport = :$1" 2>/dev/null)"; [ -n "$o" ]; }
frames_missing() {   # -> the request-material directories of the contract check (ref_time_source=front_stamp, step 1) that are not cached, space separated; empty when all exist
  local cf="$TTAW_HOME/tmp/p3d/contract_frames" first="${CELLS%% *}" second="" d c miss=""
  for c in $CELLS; do [ "$c" = "$first" ] || { second="$c"; break; }; done
  for d in "$(basename "$(bag_of "$first")")/npy-lat$REQ_LABEL" "$(basename "$(bag_of "$first")")/jpeg95-lat$REQ_LABEL" ${second:+"$(basename "$(bag_of "$second")")/jpeg95_first3-lat$REQ_LABEL"}; do [ -f "$cf/$d/frames.json" ] || miss="$miss $d"; done
  echo "${miss# }"
}
PF_FAIL=0
pf() { echo "$2 $1: $3" | tee -a "$SDIR/preflight.txt" >&2; [ "$2" != FAIL ] || PF_FAIL=1; }
pins_line() { echo "$1" >>"$SDIR/pins.txt"; }
prereg_checks() {   # rows crit_hash, crit_consts and baselines: the PRE-REGISTRATION of the report tool (docs/phase3/bevformer-criteria.md section 7) and what this script shares with it. Read-only (python and hashes).
  local out rc k want have crit_kv bad="" pair br q key got c lroot="$TTAW_HOME/logs/phase3d"      # $SD = the scripts the session runs (the frozen copy), $REPO_ROOT = where the criteria document is read
  # 1. the three fingerprints (CRIT block, FROZEN LOGIC block, runtime digest) of the report tool against the constants written in it and the three lines of the criteria document (exit 3 when any differs)
  out="$(TTAW_P3D_REPO="$REPO_ROOT" python3 -I "$SD/phase3d_report.py" --crit-hash 2>&1)"; rc=$?
  printf '%s\n' "$out" >"$SDIR/console/crit_hash.txt"
  if [ "$rc" = 0 ]; then pf crit_hash PASS "CRIT $(awk '/^CRIT block sha256 prefix:/ { print $NF }' <<<"$out"), FROZEN LOGIC $(awk '/^FROZEN LOGIC block sha256 prefix:/ { print $NF }' <<<"$out"), runtime digest $(awk '/^runtime digest in force:/ { print $NF }' <<<"$out"): equal to the constants of phase3d_report.py and to the three lines of docs/phase3/bevformer-criteria.md"
  else pf crit_hash FAIL "phase3d_report.py --crit-hash exit $rc: $(tail -n 1 <<<"$out" | cut -c1-400) (console/crit_hash.txt has the three fingerprints now, pre-registered and in the document)"; fi
  # 2. the numbers this script runs with (the D_* constants) are the numbers of the pre-registration (phase3d_report.py --print-crit): a drift would make the session a departure from its own criteria
  crit_kv="$(TTAW_P3D_REPO="$REPO_ROOT" python3 -I "$SD/phase3d_report.py" --print-crit 2>/dev/null)"
  for pair in "jpeg_timeout_start_ms:$D_JPEG_TIMEOUT" "jpeg_timeout_cap_ms:$D_JPEG_CAP" "jpeg_timeout_margin:$D_JPEG_MARGIN" "deadline_step_ms:$D_DEADLINE_STEP" "lossless_timeout_start_ms:$D_LOSSLESS_TIMEOUT" \
              "lossless_timeout_margin:$D_LOSSLESS_MARGIN" "lossless_rate:$D_LOSSLESS_RATE" "jpeg_rate:$D_JPEG_RATE" "png_level:$D_PNG_LEVEL" "jpeg_quality:$D_JPEG_QUALITY" "score_thre:$D_SCORE_THRE" "p_tensor_frames:$D_PARITY_FRAMES"; do
    k="${pair%%:*}"; want="${pair#*:}"; have="$(sed -n "s/^$k=//p" <<<"$crit_kv")"
    { [ -n "$have" ] && same_num "$have" "$want"; } || bad="$bad $k(report ${have:-none}, this script $want)"
  done
  [ -z "$bad" ] && pf crit_consts PASS "the D_* constants of this script (deadline rule, rates, PNG level, JPEG quality, score threshold, parity frames) equal phase3d_report.py --print-crit" || pf crit_consts FAIL "the constants of this script differ from the pre-registered numbers:$bad"
  # 3. the TensorRT baselines the criteria were written against: the report verifies all of its pinned run files (appendix A), and the replay_bag_0.db3 of B32, B16 and the stock-timing cell are PIN_BASELINE_DB3
  out="$(TTAW_P3D_REPO="$REPO_ROOT" python3 -I "$SD/phase3d_report.py" --verify-baselines --logs-root "$lroot" 2>&1)"; rc=$?
  printf '%s\n' "$out" >"$SDIR/console/verify_baselines.txt"
  bad=""; c=0
  for q in $CELLS; do q="$(seq_of "$q")"
    for br in "${BASELINE_DB3_RUNS[@]}"; do
      key="$q:${br%%:*}"; got="$(sha256sum "$lroot/trt_front/p${q}_${br#*:}/replay_bag/replay_bag_0.db3" 2>/dev/null | cut -d' ' -f1)"; c=$((c + 1))
      pins_line "baseline $key replay_bag_0.db3 sha256: ${got:-missing}"
      [ -n "$got" ] && [ "$got" = "${PIN_BASELINE_DB3[$key]:-}" ] || bad="$bad $key"
    done
  done
  if [ "$rc" = 0 ] && [ -z "$bad" ]; then pf baselines PASS "$(head -n 1 <<<"$out"); the $c replay_bag_0.db3 of B32, B16 and the stock-timing cell equal PIN_BASELINE_DB3"
  else pf baselines FAIL "phase3d_report.py --verify-baselines exit $rc: $(tr '\n' ' ' <<<"$out" | cut -c1-420); replay_bag_0.db3 that differ from PIN_BASELINE_DB3 (or are missing):${bad:- none}"; fi
  return 0
}
preflight() {
  : >"$SDIR/preflight.txt"; : >"$SDIR/pins.txt"
  local c seq dv got want d f fp bad npin rev hfs wblob tree
  dv="$(docker --version 2>&1)"; case "$dv" in *[Pp]odman*) pf docker FAIL "the podman shim: source scripts/env.sh" ;; *) pf docker PASS "$dv" ;; esac
  got="$(docker image inspect "$AW_IMAGE" -f '{{.Id}}' 2>/dev/null)"; pins_line "autoware image id: ${got:-missing}"
  [ "$got" = "${PIN_AW_IMAGE_ID:-}" ] && pf image_autoware PASS "$got" || pf image_autoware FAIL "image id ${got:-missing}, pinned ${PIN_AW_IMAGE_ID:-none}"
  got="$(docker image inspect "$PIN_TT_IMAGE" -f '{{.Id}}' 2>/dev/null)"; pins_line "tt image id: ${got:-missing}"
  [ "$got" = "${PIN_TT_IMAGE_ID:-}" ] && pf image_tt PASS "$PIN_TT_IMAGE $got" || pf image_tt FAIL "$PIN_TT_IMAGE id ${got:-missing}, pinned ${PIN_TT_IMAGE_ID:-none} (scripts/tt/install_tt_tooling.sh --models changh95/bevformer-p150)"
  got="$(sha256sum "$REPO_ROOT/overlay/patches/0005-bevformer-tt-backend.patch" 2>/dev/null | cut -d' ' -f1)"; pins_line "patch 0005 sha256: ${got:-missing}"
  [ "$got" = "${PIN_PATCH_SHA:-}" ] && pf patch_sha PASS "$got" || pf patch_sha FAIL "patch 0005 sha256 ${got:-missing}, pinned ${PIN_PATCH_SHA:-none}"
  tree="$(awk '/autoware_tt_client \(tree\)/ { print $1 }' "$WS_TT/overlay_patch.sha256" 2>/dev/null)"; pins_line "autoware_tt_client tree sha256 (overlay_patch.sha256): ${tree:-missing}"
  if ! grep -q "^${PIN_PATCH_SHA:-x}  0005-bevformer-tt-backend.patch" "$WS_TT/overlay_patch.sha256" 2>/dev/null; then pf patched_worktree FAIL "$WS_TT/overlay_patch.sha256 does not list the pinned 0005 sha256 (overlay_sync.sh apply / build_bevformer_node.sh)"
  elif [ -z "$tree" ] || [ "$tree" != "${PIN_CLIENT_TREE_SHA:-x}" ]; then pf patched_worktree FAIL "$WS_TT/overlay_patch.sha256 records the autoware_tt_client tree ${tree:-none}, pinned ${PIN_CLIENT_TREE_SHA:-none}: the TT client of the node is not the pinned one"
  else pf patched_worktree PASS "$WS_TT/overlay_patch.sha256 records the pinned patch as the worktree's and the pinned autoware_tt_client tree ${tree:0:16}..."; fi
  local lib="$WS_TT/install/autoware_tensorrt_bevformer/lib/libautoware_tensorrt_bevformer.so"
  if [ -f "$lib" ]; then got="$(sha256sum "$lib" | cut -d' ' -f1)"; pins_line "installed component library sha256: $got"
    [ "$got" = "${PIN_LIB_SHA:-}" ] && pf patched_lib PASS "$got" || pf patched_lib WARN "installed library sha256 $got differs from the pinned ${PIN_LIB_SHA:-none} (a rebuild; the patch is the pinned one): recorded"
  else pf patched_lib FAIL "$lib is missing (scripts/autoware/build_bevformer_node.sh --ws $WS_TT)"; fi
  lib="$WS_TT/install/autoware_tt_client/lib/libautoware_tt_client.so"      # the node's HTTP client
  if [ -f "$lib" ]; then got="$(sha256sum "$lib" | cut -d' ' -f1)"; pins_line "installed autoware_tt_client library sha256: $got"
    [ "$got" = "${PIN_CLIENT_LIB_SHA:-}" ] && pf patched_client_lib PASS "$got" || pf patched_client_lib WARN "installed libautoware_tt_client.so sha256 $got differs from the pinned ${PIN_CLIENT_LIB_SHA:-none} (a rebuild; the tree is the pinned one when patched_worktree passes): recorded"
  else pf patched_client_lib FAIL "$lib is missing (the node cannot reach the TT server without it)"; fi
  local md="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"
  got="$(sha256sum "$md/bevformer_small.onnx" 2>/dev/null | cut -d' ' -f1)"; pins_line "onnx sha256: ${got:-missing}"; [ "$got" = "${PIN_ONNX_SHA:-}" ] && pf onnx PASS "$got (the reconstructed ONNX, decision L1)" || pf onnx FAIL "onnx sha256 ${got:-missing}, pinned ${PIN_ONNX_SHA:-none}"
  got="$(md5sum "$md/bevformer_small.engine" 2>/dev/null | cut -d' ' -f1)"; pins_line "engine fp16 md5: ${got:-missing}"; [ "$got" = "${PIN_ENGINE_FP16_MD5:-}" ] && pf engine_fp16 PASS "$got" || pf engine_fp16 FAIL "fp16 engine md5 ${got:-missing}, pinned ${PIN_ENGINE_FP16_MD5:-none} (the engines are never rebuilt)"
  got="$(md5sum "$md/bevformer_small_fp32.engine" 2>/dev/null | cut -d' ' -f1)"; pins_line "engine fp32 md5: ${got:-missing}"; [ "$got" = "${PIN_ENGINE_FP32_MD5:-}" ] && pf engine_fp32 PASS "$got" || pf engine_fp32 FAIL "fp32 engine md5 ${got:-missing}, pinned ${PIN_ENGINE_FP32_MD5:-none}"
  got="$(sha256sum "$PARAM_SRC" 2>/dev/null | cut -d' ' -f1)"; pins_line "stock parameter file sha256: ${got:-missing}"
  if [ -z "$got" ]; then pf param_src FAIL "the stock parameter file is missing: $PARAM_SRC"
  elif [ "$got" = "${PIN_PARAM_SRC_SHA:-}" ]; then pf param_src PASS "$PARAM_SRC (sha256 ${got:0:16}... equals the pin)"
  else pf param_src FAIL "the stock parameter file $PARAM_SRC has sha256 $got, pinned ${PIN_PARAM_SRC_SHA:-none}: every parameter file of the session is derived from it"; fi
  # the manifest of the pulled package: both serve profiles, the weights revision; the weights the server loads must already be in the Hugging Face cache (a download inside the session would run with the chip lock held and the planner stopped)
  got="$(sha256sum "$MANIFEST_PULLED" 2>/dev/null | cut -d' ' -f1)"; pins_line "pulled manifest sha256: ${got:-missing}"
  [ "$got" = "${PIN_MANIFEST_SHA:-}" ] && pf manifest PASS "$got" || pf manifest FAIL "tt_kernel_manifest.json sha256 ${got:-missing}, pinned ${PIN_MANIFEST_SHA:-none} (the package was pulled again?)"
  rev="$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["weights"]["revision"])' "$MANIFEST_PULLED" 2>/dev/null)"
  local profs; profs="$(python3 -I -c 'import json, sys; print(" ".join(p["name"] for p in json.load(open(sys.argv[1]))["container"]["serve_profiles"]))' "$MANIFEST_PULLED" 2>/dev/null)"
  case " $profs " in *" accurate "*) case " $profs " in *" fast "*) pf profiles PASS "the pulled manifest has the serve profiles: $profs" ;; *) pf profiles FAIL "the pulled manifest's serve profiles are '${profs:-none}', accurate and fast are needed" ;; esac ;; *) pf profiles FAIL "the pulled manifest's serve profiles are '${profs:-none}', accurate and fast are needed" ;; esac
  hfs="$HOME/.cache/huggingface/hub/$HF_REPO_DIR"; wblob="$hfs/snapshots/${rev:-none}/bevformer_small_epoch_24.safetensors"
  # the CONTENT is hashed (the cache's link may resolve to a file of the shared blob store that is not named by the sha256: the BEVDet session's first preflight failed on exactly that, bevdet-results.md section 4 item 6)
  got=""; [ ! -f "$wblob" ] || got="$(sha256sum "$wblob" | cut -d' ' -f1)"; pins_line "weights sha256: ${got:-missing}  ($wblob)"
  if [ -n "$got" ] && [ "$got" = "${PIN_WEIGHTS_SHA:-x}" ] && [ "$rev" = "${PIN_WEIGHTS_REVISION:-x}" ]; then pf weights_cached PASS "$wblob has the pinned sha256 (the checkpoint of revision ${rev:0:12})"
  else pf weights_cached FAIL "the weights of revision ${rev:-?} are not in the Hugging Face cache as the pinned file ($wblob; sha256 ${got:-missing}, pinned ${PIN_WEIGHTS_SHA:-none}, revision pinned ${PIN_WEIGHTS_REVISION:-none}): the server start would download them inside the session"; fi
  [ -f "$hfs/snapshots/${rev:-none}/provenance.json" ] && pf weights_provenance PASS "provenance.json is cached" || pf weights_provenance WARN "provenance.json of the weights repository is not cached"
  for c in $CELLS; do seq="$(seq_of "$c")"
    if [ -f "$(bag_of "$c")/metadata.yaml" ]; then
      got="$(sha256sum "$(bag_of "$c")/pandaset_${seq}_bevformer.db3" 2>/dev/null | cut -d' ' -f1)"; pins_line "bag $c db3 sha256: ${got:-missing}"
      [ -n "$got" ] && [ "$got" = "${PIN_BAG_DB3[$seq]:-}" ] && pf "bag_$c" PASS "$(bag_of "$c") db3 sha256 ${got:0:16}..." || pf "bag_$c" FAIL "db3 sha256 ${got:-missing}, pinned ${PIN_BAG_DB3[$seq]:-none}"
    else pf "bag_$c" FAIL "missing $(bag_of "$c") (pandaset_to_bag.py --track bevformer)"; fi
  done
  # the measurement chain is COMMITTED: a real session is refused while it is not
  local dirty head
  if git -C "$REPO_ROOT" rev-parse --show-toplevel >/dev/null 2>&1; then
    dirty="$(git -C "$REPO_ROOT" status --porcelain -- "${CHAIN_FILES[@]}" "${DOC_FILES[@]}" 2>/dev/null)"
    head="$(git -C "$REPO_ROOT" rev-parse HEAD)"
    echo "HEAD $head; chain files last changed in $(git -C "$REPO_ROOT" log -1 --format='%H %cI' -- "${CHAIN_FILES[@]}")" >"$SDIR/chain_commit.txt"
    if [ -z "$dirty" ]; then pf chain_committed PASS "the chain files are committed and clean: $(cat "$SDIR/chain_commit.txt")"
    elif [ "$ALLOW_UNCOMMITTED" = 1 ]; then pf chain_committed WARN "UNCOMMITTED chain files accepted with --allow-uncommitted (a rehearsal, not a session): $(echo "$dirty" | tr '\n' ';')"; devn "measurement-chain files uncommitted at the start (--allow-uncommitted): $(echo "$dirty" | tr '\n' ';')"
    else pf chain_committed FAIL "the chain files are not committed (git status): $(echo "$dirty" | tr '\n' ';') -- commit them BEFORE the session, or --allow-uncommitted for a rehearsal"; fi
  else pf chain_committed FAIL "$REPO_ROOT is not a git checkout: the commit of the chain cannot be recorded"; fi
  # the FROZEN COPY (what actually runs; it takes the working tree, dirty files included) against the per-file pins of the whole chain. Docs are not pinned (the commit check covers them).
  npin=0; bad=""
  if [ "${#PIN_FILE_SHA[@]}" = 0 ]; then pf file_pins FAIL "phase3d_pins.sh has no PIN_FILE_SHA (regenerate: phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh)"
  else
    for f in "${CHAIN_FILES[@]}"; do
      case "$f" in scripts/autoware/phase3d_pins.sh|docs/*) continue ;; scripts/*) fp="$SD/../${f#scripts/}" ;; *) fp="$REPO_ROOT/$f" ;; esac
      got="$(sha256sum "$fp" 2>/dev/null | cut -d' ' -f1)"; pins_line "file $f sha256: ${got:-missing}"; npin=$((npin + 1))
      [ -n "$got" ] && [ "$got" = "${PIN_FILE_SHA[$f]:-}" ] || bad="$bad $f"
    done
    if [ -z "$bad" ]; then pf file_pins PASS "$npin measurement-chain files of the frozen copy ($SD) equal their pins"
    else pf file_pins FAIL "files that differ from the pins (or are missing):$bad -- regenerate the pins (phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh) only after a REVISION, and commit"; fi
  fi
  prereg_checks
  # the freeze tag: what changed in the chain since the commit that froze it (the lead tags the freeze commit p3d-freeze)
  if git -C "$REPO_ROOT" rev-parse -q --verify refs/tags/p3d-freeze >/dev/null 2>&1; then
    git -C "$REPO_ROOT" diff --stat p3d-freeze -- "${CHAIN_FILES[@]}" scripts/autoware/phase3d_pins.sh >"$SDIR/chain_diff_vs_freeze_tag.txt" 2>&1
    if [ -s "$SDIR/chain_diff_vs_freeze_tag.txt" ]; then pf freeze_tag WARN "the chain files differ from the tag p3d-freeze ($(tail -n 1 "$SDIR/chain_diff_vs_freeze_tag.txt")): a post-freeze change must be a REVISION and re-tag"
    else pf freeze_tag PASS "no difference from the tag p3d-freeze"; fi
  else echo "no tag p3d-freeze in $REPO_ROOT (the lead tags the freeze commit)" >"$SDIR/chain_diff_vs_freeze_tag.txt"; pf freeze_tag WARN "no tag p3d-freeze: the freeze commit is not tagged, nothing to diff against"; fi
  local l; l="$(cut -d' ' -f1 /proc/loadavg)"; python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$l" "$LOAD_LIMIT" && pf load PASS "1-minute load average $l <= $LOAD_LIMIT" || pf load "$([ "$ACCEPT_LOAD" = 1 ] && echo WARN || echo FAIL)" "1-minute load average $l above $LOAD_LIMIT"
  local free; free="$(df -BG --output=avail "$TTAW_HOME" | tail -1 | tr -dc 0-9)"; [ "${free:-0}" -ge "$MIN_DISK_GB" ] && pf disk PASS "${free} GB free" || pf disk FAIL "${free:-?} GB free, need $MIN_DISK_GB"
  local stacks; stacks="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"
  local other_st=""; for c in $stacks; do [ "$STOP_VIZ" = 1 ] && [ "$c" = "$VIZ_CTR" ] || other_st="$other_st $c"; done
  if [ -z "$stacks" ]; then pf other_stacks PASS none
  elif [ "$ALLOW_OTHER" = 1 ]; then pf other_stacks WARN "running: $stacks (allowed: recorded as a deviation)"
  elif [ "$STOP_VIZ" = 1 ] && [ -z "$other_st" ]; then pf other_stacks WARN "running: $stacks (--stop-viz stops it first)"
  elif [ "$STOP_VIZ" = 1 ]; then pf other_stacks FAIL "running:$other_st besides the RViz container that --stop-viz stops: replay_bevformer.sh refuses every run while another ttaw-aw-* stack runs (stop it, or --allow-other-stacks: the host CPU is shared and the rate figures are then not a benchmark)"
  else pf other_stacks FAIL "running: $stacks (the host CPU is shared; --allow-other-stacks or --stop-viz)"; fi
  if docker network inspect ttaw >/dev/null 2>&1; then pf network_ttaw PASS "docker network ttaw exists"
  elif [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then pf network_ttaw FAIL "docker network ttaw does not exist: ttserve.sh start --attach-net ttaw refuses without it (after the planner is stopped); scripts/autoware/run.sh creates it"
  else pf network_ttaw WARN "docker network ttaw does not exist yet (run.sh creates it; the rehearsal creates it)"; fi
  local blk; blk="$(replay_blockers)"
  [ -z "$blk" ] && pf replay_clear PASS "no replay container is running and no container of the prefix $PFX- exists" || pf replay_clear FAIL "replay_bevformer.sh would REFUSE every run (exit 3): $blk -- let the other lane finish / remove the stale container, or use --name-prefix"
  # ports: what ttserve.sh start needs free (20000 in a real session), what the rehearsal's fake server needs free
  if [ -n "$FAKE" ]; then port_busy "$FAKE_PORT" && pf ports FAIL "port $FAKE_PORT (the fake server) is in use" || pf ports PASS "port $FAKE_PORT (the fake server) is free; port 20000 is not used"
  elif [ "$HOOK" = 1 ]; then local hp="${HOST_URL##*:}"; hp="${hp%%/*}"; port_busy "$hp" && pf ports FAIL "port $hp (the fake server of the rehearsal) is in use" || pf ports PASS "port $hp (the fake server of the rehearsal) is free; port 20000 is not used"
  elif [ "$USE_RUNNING" = 1 ]; then pf ports SKIP "--use-running-server: the running server owns the port"
  elif ! port_busy 20000; then pf ports PASS "port 20000 is free"
  elif [ "$STOP_DP" = 1 ] && running "$PLANNER_CTR"; then pf ports PASS "port 20000 is held by the planner server $PLANNER_CTR, which --stop-dp-server stops first"
  else pf ports FAIL "port 20000 is in use and --stop-dp-server does not account for it: ttserve.sh start bevformer would refuse (who listens: ss -ltnp 'sport = :20000')"; fi
  # no pre-existing server of either serve profile, no other chip holder (before the owner's planner is touched)
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then
    local ex; ex="$(existing_servers)"
    [ -z "$ex" ] && pf server_absent PASS "no bevformer server container exists ($(server_ctr accurate), $(server_ctr fast))" || pf server_absent FAIL "a bevformer server container exists already: $ex (not this session's: stop it with $TTSERVE_ABS stop bevformer <profile>, or --use-running-server)"
    if [ "$HOOK" = 0 ]; then      # the tt-model resolver (pure python on the pulled package, no docker, no chip): the container names the node's URLs are built from
      local pyr="$TTAW_HOME/venv/tt-model/bin/python" p rn bad_r=""
      for p in accurate fast; do
        rn="$("$pyr" -I -c 'import sys
from tt_kernel import container_cli as c, container
m = c.load_pulled(sys.argv[1]); p = m.container.resolve_profile(sys.argv[2])
print(container.container_name(m, p))' changh95/bevformer-p150 "$p" 2>/dev/null)"
        [ "$rn" = "$(server_ctr "$p")" ] || bad_r="$bad_r $p:${rn:-?}"
      done
      [ -z "$bad_r" ] && pf resolver PASS "tt-model resolves the serve profiles to $(server_ctr accurate) and $(server_ctr fast)" || pf resolver FAIL "the tt-model resolver's container names differ from the node URLs of this script:$bad_r"
    fi
  fi
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] && [ "$STOP_DP" = 1 ]; then
    if running "$PLANNER_CTR"; then pf planner_server PASS "the planner server $PLANNER_CTR is running: --stop-dp-server stops it$([ "$RESTART_DP" = 1 ] && echo " and --restart-dp-server restarts it")"
    else pf planner_server WARN "the planner server $PLANNER_CTR is NOT running (stopped by hand?): nothing will be stopped and it will NOT be restarted by this session"; fi
  fi
  local miss; miss="$(frames_missing)"
  [ -z "$miss" ] && pf contract_frames PASS "request material (ref_time_source=front_stamp) is cached" || pf contract_frames WARN "request material not cached: $miss: step 1 exports it (before the measurement session starts; no chip needed)"
  # the selftests and the offline tests of the chain (no ROS, no docker, no chip)
  local st_ok=1 st_msg=""
  python3 "$SD/bevformer_contract_check.py" --selftest >"$SDIR/console/selftest_contract.txt" 2>&1 || { st_ok=0; st_msg="$st_msg bevformer_contract_check.py"; }
  python3 -I "$SD/bevformer_debug_recorder.py" --selftest >"$SDIR/console/selftest_recorder.txt" 2>&1 || { st_ok=0; st_msg="$st_msg bevformer_debug_recorder.py"; }
  # the report side (the criteria's own tests and the tools whose numbers the criteria read): no ROS, no docker, no chip. Two of the comparison tools skip the tests that need numpy on this host (the TT image has it): the skips are in the console file
  TTAW_P3D_REPO="$REPO_ROOT" python3 -I "$SD/phase3d_report.py" --selftest >"$SDIR/console/selftest_report.txt" 2>&1 || { st_ok=0; st_msg="$st_msg phase3d_report.py"; }
  if [ "$HOOK" = 1 ] && [ "${TTAW_P3D_SKIP_REPORT_TEST:-0}" = 1 ]; then echo "skipped (test hook TTAW_P3D_SKIP_REPORT_TEST, only with a fake ttserve.sh)" >"$SDIR/console/test_report.txt"
  else (cd /tmp && TTAW_P3D_REPO="$REPO_ROOT" python3 "$SD/test_phase3d_report.py") >"$SDIR/console/test_report.txt" 2>&1 || { st_ok=0; st_msg="$st_msg test_phase3d_report.py"; }; fi
  python3 -I "$SD/compare_bevformer.py" --selftest >"$SDIR/console/selftest_compare_bevformer.txt" 2>&1 || { st_ok=0; st_msg="$st_msg compare_bevformer.py"; }
  (cd /tmp && python3 "$SD/compare_detections.py" --selftest --no-ros) >"$SDIR/console/selftest_compare_detections.txt" 2>&1 || { st_ok=0; st_msg="$st_msg compare_detections.py"; }
  python3 -I "$SD/bevformer_floors.py" --selftest >"$SDIR/console/selftest_floors.txt" 2>&1 || { st_ok=0; st_msg="$st_msg bevformer_floors.py"; }
  python3 -I "$SD/bevformer_jpeg_sensitivity.py" --selftest >"$SDIR/console/selftest_jpeg_sensitivity.txt" 2>&1 || { st_ok=0; st_msg="$st_msg bevformer_jpeg_sensitivity.py"; }
  python3 -I "$SD/bevformer_trt_guard.py" selftest >"$SDIR/console/selftest_trt_guard.txt" 2>&1 || { st_ok=0; st_msg="$st_msg bevformer_trt_guard.py"; }
  (cd /tmp && python3 "$SD/test_make_tt_bevformer_param.py") >"$SDIR/console/test_param.txt" 2>&1 || { st_ok=0; st_msg="$st_msg test_make_tt_bevformer_param.py"; }
  bash "$SD/replay_bevformer_test.sh" >"$SDIR/console/test_replay.txt" 2>&1 || { st_ok=0; st_msg="$st_msg replay_bevformer_test.sh"; }
  for f in phase3d_matrix.sh replay_bevformer.sh replay_bevformer_inside.sh bevformer_contract_check.sh bevformer_compare.sh p3d_common.sh; do bash -n "$SD/$f" 2>>"$SDIR/console/bash_n.txt" || { st_ok=0; st_msg="$st_msg bash-n:$f"; }; done
  [ "$st_ok" = 1 ] && pf selftests PASS "bevformer_contract_check.py; bevformer_debug_recorder.py; test_make_tt_bevformer_param.py ($(tail -1 "$SDIR/console/test_param.txt")); replay_bevformer_test.sh ($(tail -1 "$SDIR/console/test_replay.txt")); phase3d_report.py ($(tail -1 "$SDIR/console/selftest_report.txt")); test_phase3d_report.py ($(tail -1 "$SDIR/console/test_report.txt")); compare_bevformer.py ($(tail -1 "$SDIR/console/selftest_compare_bevformer.txt")); compare_detections.py; bevformer_floors.py ($(tail -1 "$SDIR/console/selftest_floors.txt")); bevformer_jpeg_sensitivity.py; bevformer_trt_guard.py; bash -n" || pf selftests FAIL "a self-test or offline test failed:$st_msg (console/selftest_*.txt, test_*.txt)"
  # the row `chip` is DOCKER ONLY (decision O6 / O14 of the lead, safety review C1): a preflight, a bare one above all, never calls ttserve.sh and never reads the chip. `ttserve.sh preflight` runs tt-smi under a momentary
  # lock; it is called ONCE, inside the session, after the owner's holders are stopped (chip_preflight, row chip_session)
  if [ -n "$FAKE" ]; then pf chip SKIP "--fake-server: the chip is not touched"
  elif [ "$USE_RUNNING" = 1 ]; then pf chip SKIP "--use-running-server: the running server is used and never stopped"
  else
    # a holder that is not the planner this session stops (another lane's server, any other tt-model-* or a container with the device mapped) is NOT explained away as "the planner"
    local other; other="$(other_chip_holders)"
    if [ -n "$other" ]; then pf chip FAIL "a container other than the planner server holds or may hold the chip: $other (stop it with $TTSERVE_ABS stop <model>$([ "$STOP_DP" = 0 ] && echo ", or pass --stop-dp-server for the planner server")); the session would be refused before anything is stopped"
    else pf chip PASS "no container other than the planner server holds or may hold the chip (docker only: this preflight does not read the chip and does not call ttserve.sh; its preflight runs inside the session, after the owner's holders are stopped)"; fi
  fi
  return "$PF_FAIL"
}

# ---------------------------------------------------------------------------------------------------------------------------------------- stages
capture_env() {   # the host and the stack the session ran on (env/): appended to on a resumed session
  local e="$SDIR/env"
  {
    echo "== $(date -u +%FT%TZ) session $SESSION"
    echo "host: $(hostname) $(uname -srm)   cpu: ${CPU_MODEL:-?}   nproc $(nproc)"
    echo "loadavg: $(cat /proc/loadavg)"; free -m; grep -i huge /proc/meminfo; df -h "$TTAW_HOME" | tail -1
    echo "docker: $(docker --version 2>&1)   python3: $(python3 --version 2>&1)"
    echo "git HEAD: $(git -C "$REPO_ROOT" rev-parse HEAD 2>&1)"
  } >>"$e/host.txt" 2>&1
  docker image inspect "$AW_IMAGE" "$PIN_TT_IMAGE" -f '{{.RepoTags}} {{.Id}} created {{.Created}}' >>"$e/images.txt" 2>&1
  cp "$MANIFEST_PULLED" "$e/tt_kernel_manifest.json" 2>/dev/null
  env | grep -E '^(TTSERVE_|TTAW_)' | sort >"$e/env_vars.txt" 2>&1
  return 0
}
export_frames_prep() {   # BAG NAME TRANSPORT [MAX]: the contract check's request material with ref_time_source=front_stamp (the cache key of bevformer_contract_check.sh is name-lat<label>; the label is a label only)
  local bag="$1" name="$2" transport="$3" max="${4:-}" dir="$TTAW_HOME/tmp/p3d/contract_frames/$(basename "$1")/$2-lat$REQ_LABEL"
  [ ! -f "$dir/frames.json" ] || return 0
  mkdir -p "$dir"
  log "prepare the contract check's request material (ref_time_source=front_stamp): $(basename "$bag") $name ($transport)"
  run_child "$SDIR/console/export_${name}_$(basename "$bag").txt" docker run --rm --name "$PFX-ref" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=2 \
    -v "$bag:/ttaw_in:ro" -v "$SD:/ttaw_scripts:ro" -v "$dir:/ttaw_out" "$TT_IMAGE" \
    /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out --transport "$transport" --export-frames --ref-time-source front_stamp ${max:+--max-frames "$max"}
  [ "$RC" = 0 ] && [ -f "$dir/frames.json" ]
}
stage_prep() {
  local first="${CELLS%% *}" second="" c
  for c in $CELLS; do [ "$c" = "$first" ] || { second="$c"; break; }; done
  export_frames_prep "$(bag_of "$first")" npy lossless || { log "STOP: the contract check's request material (npy of $first) could not be exported (console/export_*.txt)"; return 6; }
  export_frames_prep "$(bag_of "$first")" jpeg95 jpeg:95 || { log "STOP: the contract check's request material (jpeg95 of $first) could not be exported"; return 6; }
  [ -z "$second" ] || export_frames_prep "$(bag_of "$second")" jpeg95_first3 jpeg:95 3 || { log "STOP: the contract check's request material (jpeg95_first3 of $second) could not be exported"; return 6; }
  return 0
}
make_param() {   # OUT FORMAT(jpeg|png) TIMEOUT_MS REF(now|front_stamp) PARITY(0|1) URL   (node threshold 0.1; the server URL; the node's own unique stream id)
  local out="$1" fmt="$2" to="$3" ref="$4" parity="$5" url="$6" extra=()
  case "$fmt" in jpeg) extra=(--jpeg-quality "$D_JPEG_QUALITY") ;; png) extra=(--png-compression "$PNG_LEVEL") ;; esac
  [ "$parity" = 0 ] || extra+=(--parity-dump-dir /ttaw_out/parity --parity-dump-tensor-frames "$PARITY_FRAMES")
  python3 -I "$SD/make_tt_bevformer_param.py" --src "$PARAM_SRC" --dst "$out" --backend tt --server-url "$url" --timeout-ms "$to" --image-format "$fmt" "${extra[@]}" --score-thre "$D_SCORE_THRE" --ref-time-source "$ref" >"$out.log" 2>&1 \
    && sha256sum "$out" >>"$SDIR/pins.txt"
}
cell_epilogue() {   # ID OUT T0_EPOCH PROFILE ROLE FORMAT TIMEOUT RATE SETTLE PARAMFILE : at the END of the cell: the server container's log with timestamps from the cell's start (a late output can be located against it), and what the matrix knew
  local id="$1" out="$2" t0="$3" prof="$4" role="$5" fmt="$6" to="$7" rate="$8" settle="$9" pfile="${10}" t1; t1="$(date +%s)"
  mkdir -p "$out"
  local tt_ready=0 warmfail=0 pressure=0
  [ ! -f "$out/pressure.jsonl" ] || pressure="$(grep -c . "$out/pressure.jsonl" || true)"
  if [ -f "$out/node.log" ]; then tt_ready="$(grep -c 'bevformer tt: ready' "$out/node.log" || true)"; warmfail="$(grep -c 'bevformer tt: warm-up failed' "$out/node.log" || true)"; fi
  docker logs --timestamps --since "$(date -u -d "@$((t0 - 3))" +%Y-%m-%dT%H:%M:%SZ)" "$SERVER_CTR" >"$out/server_access.log" 2>&1 || true
  python3 -I -c 'import hashlib, json, subprocess, sys
a = sys.argv[1:]
(i, prof, role, fmt, to, rate, settle, ref, gated, parity, pfile, ctr, url, t0, t1, out, sdir, png, jq, tt_ready, warmfail, pressure, rec_debug) = a
try:
    started = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}}", ctr], capture_output=True, text=True, timeout=30).stdout.strip() or None
except (OSError, subprocess.SubprocessError):
    started = None
try:
    psha = hashlib.sha256(open(pfile, "rb").read()).hexdigest()
except OSError:
    psha = None
import os
json.dump({"id": i, "cell": i.split(".")[0], "role": role, "profile": prof, "pass": "lossless" if fmt == "png" else "jpeg", "image_format": fmt, "png_compression": int(png) if fmt == "png" else None,
           "jpeg_quality": int(jq) if fmt == "jpeg" else None, "ref_time_source": ref, "gated": gated == "1", "parity_dump": parity == "1", "timeout_ms": int(to), "rate": float(rate), "settle_s": float(settle),
           "param_file": os.path.relpath(pfile, sdir), "param_sha256": psha, "server_container": ctr, "server_container_started_at": started, "tt_url": url,
           "start_wall": float(t0), "end_wall": float(t1), "tt_ready_line_seen": int(tt_ready) > 0, "warmup_failed_lines": int(warmfail), "pressure_lines": int(pressure),
           "files_expected": ["bboxes.jsonl", "images.jsonl"] + (["debug.jsonl", "pressure.jsonl"] if rec_debug == "1" else []) + ["replay_bag/replay_bag_0.db3", "replay_meta.json", "node.log", "env_check.txt", "gpu_apps_host.txt", "server_access.log"],
           "files_present": sorted(f for f in os.listdir(out) if os.path.isfile(os.path.join(out, f)))[:60]}, open(os.path.join(out, "matrix_cell.json"), "w"), indent=1)' \
    "$id" "$prof" "$role" "$fmt" "$to" "$rate" "$settle" "$R_REF" "$R_GATED" "$R_PARITY" "$pfile" "$SERVER_CTR" "$(tt_url "$prof")" "$t0" "$t1" "$out" "$SDIR" "$PNG_LEVEL" "$D_JPEG_QUALITY" "$tt_ready" "$warmfail" "$pressure" "$REC_DEBUG" 2>>"$SDIR/console/cell_epilogue.err" || true
}
EXEC_RAN=0
REC_DEBUG=1      # every cell of the session records the node's debug topics and the host pressure samples (replay_bevformer.sh --record-debug)
run_cell() {   # ID (<cell>.<role>), the server of its profile is up. Returns exec_run's code.
  local id="$1" c role out pf rate settle to fmt t0 rc
  c="${id%%.*}"; role="${id#*.}"
  if skip_item "$id"; then log "skip $id (has a result)"; return 0; fi
  role_info "$role" || { log "internal error: no cell definition for the role $role"; return 4; }
  out="$(out_for "$id" "$SDIR/replay/${c}__$role")"
  if [ "$R_PASS" = lossless ]; then fmt=png; to="$P_LL_TO"; rate="$LOSSLESS_RATE"; settle="$LOSSLESS_SETTLE"
  else fmt=jpeg; to="$P_JPEG_TO"; rate="$JPEG_RATE"; settle="$JPEG_SETTLE"; fi
  # the parameter file is KEYED BY ITS DEADLINE, FORMAT, TIMING SOURCE AND PARITY (a cached file of another setting can never be reused); settings.json and the report read the deadline from the same variable
  pf="$SDIR/params/${R_PROFILE}__${R_PASS}_${R_REF}_p${R_PARITY}_${to}.yaml"
  [ -f "$pf" ] || make_param "$pf" "$fmt" "$to" "$R_REF" "$R_PARITY" "$(tt_url "$R_PROFILE")" || { log "FAIL: make_tt_bevformer_param.py ($id), see $pf.log"; return 4; }
  t0="$(date +%s)"; CUR_PROFILE_REC="$R_PROFILE"; EXEC_RAN=0
  exec_run "$id" "$c" "$role" tt "$out" "$REPLAY_SH" "$(bag_of "$c")" --backend tt --stack patched --ws "$WS_TT" --ws-install-ro --param-file "$pf" --tt-url "$(tt_url "$R_PROFILE")" \
    --rate "$rate" --settle "$settle" --name "$PFX-replay" --out "$out" --label "$c" --ready-regex "$TT_READY_RE" $([ "$REC_DEBUG" = 0 ] || echo --record-debug)
  rc=$?
  [ "$EXEC_RAN" = 1 ] || return "$rc"      # (the run did not start: the load gate refused; nothing to capture)
  cell_epilogue "$id" "$out" "$t0" "$R_PROFILE" "$role" "$fmt" "$to" "$rate" "$settle" "$pf"
  return "$rc"
}
gpu_hidden_scan() {   # criterion d, collected from the evidence of every TT run so far: container without GPU device nodes, CUDA_VISIBLE_DEVICES empty, no CUDA / TensorRT error line in the node log, no compute process of the
  python3 -I - "$SDIR" <<'PY'      # container ever seen on the host GPU; and the server container maps no NVIDIA device. Writes gpu_hidden/summary.{json,txt}. It judges nothing for the criteria: the report tool of the next wave does.
import json, os, re, sys
sdir = sys.argv[1]
ERR = re.compile(r"createInferRuntime|Failed to initialize TensorRT|\[TensorRT\].*(Error|ERROR)|CUDA initialization failure|cudaError|CUDA error|GPUassert|cudaErrorInsufficientDriver")
runs = {}
for line in open(os.path.join(sdir, "runs.jsonl")):
    r = json.loads(line)
    if r.get("kind") == "tt" and r["status"] in ("ok", "bad_result") and r["id"] not in runs:
        runs[r["id"]] = r
out = {"runs": {}, "server_containers": {}}
worst = "PASS"


def rank(v):
    return {"PASS": 0, "INCOMPLETE": 1, "FAIL": 2}[v]


for i, r in runs.items():
    d = os.path.join(sdir, r["dir"])
    res = {"profile": r.get("profile"), "dir": r["dir"], "checks": {}}
    v = "PASS"
    try:
        env = open(os.path.join(d, "env_check.txt"), errors="replace").read()
        m1 = re.search(r"nvidia device nodes in the container: \[(.*?)\]", env)
        m2 = re.search(r"CUDA_VISIBLE_DEVICES: \[(.*?)\]", env)
        res["checks"]["no_nvidia_device_nodes"] = ("PASS" if m1 and not m1.group(1).strip() else "FAIL" if m1 else "INCOMPLETE")
        res["checks"]["cuda_visible_devices_empty"] = ("PASS" if m2 and not m2.group(1).strip() else "FAIL" if m2 else "INCOMPLETE")
    except OSError:
        res["checks"]["no_nvidia_device_nodes"] = res["checks"]["cuda_visible_devices_empty"] = "INCOMPLETE"
    try:
        n = sum(1 for l in open(os.path.join(d, "node.log"), errors="replace") if ERR.search(l))
        res["checks"]["no_cuda_or_tensorrt_error_line"] = "PASS" if n == 0 else "FAIL"
        res["cuda_tensorrt_error_lines"] = n
    except OSError:
        res["checks"]["no_cuda_or_tensorrt_error_line"] = "INCOMPLETE"
    samples, seen = 0, 0
    try:
        for l in open(os.path.join(d, "gpu_apps_host.txt"), errors="replace"):
            m = re.match(r"^\d+ apps: (.*?) \| container_pids: (.*)$", l.strip())
            if not m:
                continue
            samples += 1
            pids = set(m.group(2).split())
            for ent in m.group(1).split(";"):
                pm = re.match(r"^\s*(\d+),", ent)
                if pm and pm.group(1) in pids:
                    seen += 1
        res["checks"]["no_container_pid_among_host_compute_apps"] = "PASS" if samples and not seen else "FAIL" if seen else "INCOMPLETE"
        res["host_samples"], res["container_pid_seen_samples"] = samples, seen
    except OSError:
        res["checks"]["no_container_pid_among_host_compute_apps"] = "INCOMPLETE"
    for c in res["checks"].values():
        if rank(c) > rank(v):
            v = c
    res["verdict"] = v
    if rank(v) > rank(worst):
        worst = v
    out["runs"][i] = res
for p in ("accurate", "fast"):
    f = os.path.join(sdir, "server", p, "container_devices.json")
    if os.path.isfile(f):
        try:
            j = json.load(open(f))
            nv = "nvidia" in json.dumps(j).lower() or bool(j.get("DeviceRequests"))
            out["server_containers"][p] = {"devices": j.get("Devices"), "device_requests": j.get("DeviceRequests"), "verdict": "FAIL" if nv else "PASS"}
            if nv and rank("FAIL") > rank(worst):
                worst = "FAIL"
        except ValueError:
            out["server_containers"][p] = {"verdict": "INCOMPLETE"}
out["verdict"] = worst if out["runs"] else "INCOMPLETE"
out["n_runs"] = len(out["runs"])
os.makedirs(os.path.join(sdir, "gpu_hidden"), exist_ok=True)
json.dump(out, open(os.path.join(sdir, "gpu_hidden", "summary.json"), "w"), indent=1)
with open(os.path.join(sdir, "gpu_hidden", "summary.txt"), "w") as fh:
    fh.write("GPU-hidden evidence over %d TT runs: %s\n" % (out["n_runs"], out["verdict"]))
    for i, r in out["runs"].items():
        fh.write("  %-26s %-10s %s\n" % (i, r["verdict"], " ".join("%s=%s" % (k, v) for k, v in r["checks"].items() if v != "PASS")))
    for p, s in out["server_containers"].items():
        fh.write("  server container %-9s %s devices %s\n" % (p, s["verdict"], s.get("devices")))
PY
}
stage_negctl() {   # --gpu-neg-control: the stock TensorRT path of the patched node in a container WITHOUT GPU must fail on CUDA (no chip, no server); the evidence that the GPU-hidden check can fail
  local c="${CELLS%% *}" id out rc
  id="$c.gpu_neg"
  skip_item "$id" && { log "skip $id (has a result)"; return 0; }
  out="$(out_for "$id" "$SDIR/replay/${c}__gpu_neg")"
  CUR_PROFILE_REC=""
  exec_run "$id" "$c" gpu_neg negctl "$out" "$REPLAY_SH" "$(bag_of "$c")" --backend tensorrt --stack patched --ws "$WS_TT" --ws-install-ro --no-gpu --score-threshold "$D_SCORE_THRE" --max-attempts 1 --name "$PFX-replay" --out "$out" --label "$c"
  rc=$?
  if [ -f "$out/node.log" ]; then
    if grep -qE 'createInferRuntime|CUDA initialization failure|Failed to initialize TensorRT' "$out/node.log"; then echo "PASS: the stock TensorRT path failed on CUDA in the container without GPU (the check can fail)" >"$SDIR/gpu_hidden/negative_control.txt"
    else echo "FAIL: the stock TensorRT path in the container without GPU showed no CUDA / TensorRT error: the GPU-hidden check cannot tell" >"$SDIR/gpu_hidden/negative_control.txt"; devn "the GPU negative control showed no CUDA error: the GPU-hidden evidence cannot discriminate"; fi
    log "gpu negative control: $(cat "$SDIR/gpu_hidden/negative_control.txt")"
  fi
  return "$rc"
}
contract_fails_only_numeric() {   # CONTRACT_JSON -> 0 when it has FAIL rows and every one of them is a C3 numeric-gate row (see run_profile)
  python3 -I -c 'import json, sys
try:
    rows = json.load(open(sys.argv[1])).get("checks") or []
except (OSError, ValueError):
    sys.exit(1)
ok = ("C3 against the stored fp32 reference", "C3 at least the sample\x27s expected objects")
fails = [r for r in rows if r.get("status") == "FAIL"]
sys.exit(0 if fails and all(r.get("check", "").startswith(ok) for r in fails) else 1)' "$1"
}
run_profile() {   # PROFILE: server start, profile check, contract check (the FIRST client), the deadlines, smoke, the cells, the GPU-hidden scan, server stop
  local p="$1" ids id todo=0 cc_args=() rc c first second dj prior boots=0 sd="$SDIR/server/$1"
  ids="$(profile_ids "$p")"
  for id in $ids; do skip_item "$id" || todo=1; done
  [ "$todo" = 1 ] || { log "every run of the $p profile already has a result: no server run is started for it"; return 0; }
  if ! hold_gate "the start of the $p profile"; then mark_not_run "$p" $ids; return 0; fi      # (decision O2: no NEW profile after the hold limit; the server is not started)
  # the contract check's request material must exist BEFORE the chip is taken: stage_prep made it, and bevformer_contract_check.sh would otherwise export it itself with the label `front_stamp` where it expects a
  # number (correctness review C1: a confusing failure after the server is up)
  local miss; miss="$(frames_missing)"
  [ -z "$miss" ] || { log "STOP: the contract check's request material is not cached: $miss (stage 1 exports it, console/export_*.txt): the $p server run is not started"; return 6; }
  if [ "$p" != "${PROFILES%% *}" ]; then load_gate "before the $p server run starts" || { log "the host is too loaded to start the $p server run (the chip is not taken while the host cannot serve it): --load-wait S, or --accept-load"; return 4; }; fi
  [ ! -f "$SDIR/server/boot.txt" ] || boots="$(grep -c "^start profile=$p " "$SDIR/server/boot.txt" || true)"
  [ "$boots" = 0 ] || devn "server run number $((boots + 1)) for the $p profile in this session (resumed): the contract check is repeated on a fresh server, the cold boot and the first requests are measured again, the deadlines of the first decision are kept"
  CUR_PROFILE_REC="$p"
  server_start "$p" || { log "FAIL: the TT server ($p) did not come up"; server_stop start_failed; return 4; }
  mkdir -p "$sd"; [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ] && [ "$HOOK" = 0 ] && cp "$TTAW_HOME/run/ttserve/$SERVER_CTR.state" "$sd/ttserve_state.txt" 2>/dev/null
  server_sampler_start
  profile_check "$p" || { devi "the server container's serve profile is not $p: the server run was stopped before the contract check"; server_stop profile_mismatch; return 7; }
  # --- the contract check: the FIRST client of the real server ---
  first="${CELLS%% *}"; second=""; for c in $CELLS; do [ "$c" = "$first" ] || { second="$c"; break; }; done
  mkdir -p "$SDIR/contract/$p"
  [ ! -e "$SDIR/contract/$p/check" ] || mv "$SDIR/contract/$p/check" "$SDIR/contract/$p/check.old.$(date -u +%s)"      # a resumed session: the contract check is repeated on the fresh server
  cc_args=(--first --bag "$(bag_of "$first")" --bag2 "${second:+$(bag_of "$second")}" --ref-latency-s "$REQ_LABEL" --url "$HOST_URL" --kind "$CONTRACT_KIND" --out "$SDIR/contract/$p/check")
  log "contract check ($p): bevformer_contract_check.sh ${cc_args[*]}"
  rm -f "$SDIR/contract/$p/contract.json"      # a failed check must not leave the PASS of an earlier server run for the report to read (criterion k)
  # under `timeout`, which signals the whole process group: an interrupt (or the bound) also reaches the python grandchild, it does not survive as a stray client of the server after it is stopped
  run_child "$SDIR/console/contract_$p.txt" timeout -s TERM 1200 "$CONTRACT_SH" "${cc_args[@]}"
  if [ "$RC" != 0 ]; then
    # the FAST profile is a reported profile with reduced precision: the card says it moves scores by up to 0.156, so the contract check's C3 numeric gate (the accurate profile's: max score error 0.05 against the stored fp32
    # reference; a FAIL on a chip) can fail on it by design. That alone must not cost the whole fast server run; any other FAIL (the wire contract, the streams, the 400 / 422 contract) still stops it. The accurate profile never gets this.
    if [ "$p" = fast ] && [ -f "$SDIR/contract/$p/check/contract.json" ] && contract_fails_only_numeric "$SDIR/contract/$p/check/contract.json"; then
      log "WARNING: the contract check of the fast profile failed ONLY on its C3 numeric gate against the stored fp32 reference (the reduced-precision profile is not judged by the accurate profile's gate): the server run goes on ($SDIR/contract/$p/)"
      devi "the contract check of the fast profile failed only on the C3 numeric gate against the stored fp32 reference (exit $RC); the fast profile is reported, not gated (decision L7): the server run went on"
    else
      log "FAIL: the contract check ($p) failed (exit $RC, $SDIR/contract/$p/): the server run is stopped"; devi "the contract check of the $p profile failed (exit $RC): the server run was stopped before any TT replay of that profile"; server_stop contract_failed; return 7
    fi
  fi
  [ ! -f "$SDIR/contract/$p/check/contract.json" ] || cp "$SDIR/contract/$p/check/contract.json" "$SDIR/contract/$p/contract.json"
  # --- the deadlines are decided HERE, from the contract check alone (numbers that exist before any replay); ONE decision per profile: the first one is kept by every later server run ---
  prior="$(decision_get "$p" jpeg_timeout_ms)"
  dj="$(decide_deadlines "$SDIR/contract/$p/contract.json")"
  if [ -n "$prior" ]; then
    log "deadline rule ($p): the decision of the first contract check is kept (JPEG $prior ms, lossless $(decision_get "$p" lossless_timeout_ms) ms); this server run's rule would give: $(python3 -I -c 'import json, sys; d = json.loads(sys.argv[1]); print("JPEG %s ms, lossless %s ms" % (d["jpeg_timeout_ms"], d["lossless_timeout_ms"]))' "$dj")"
  else
    decision_put "$p" "$dj"
    log "deadline rule ($p): $(python3 -I -c 'import json, sys; d = json.loads(sys.argv[1]); print("JPEG %s ms (%s); lossless %s ms (%s)" % (d["jpeg_timeout_ms"], d["jpeg_rule"], d["lossless_timeout_ms"], d["lossless_rule"]))' "$dj")"
    case "$dj" in *'"cap_binds"'*) devi "deadline rule ($p): 1.5 x the idle round trip p99 of the contract check is above the cap: the JPEG deadline is the cap, the 1.5 x margin is not reachable at 2 Hz (see the decision file contract/deadline_decision.json)" ;; esac
    case "$dj" in *'"raised"'*) devi "deadline rule ($p): the JPEG deadline was raised above the start value by the rule (contract/deadline_decision.json)" ;; esac
    case "$dj" in *'"lossless_raised"'*) devi "deadline rule ($p): the lossless deadline was raised above the start value by the rule (contract/deadline_decision.json)" ;; esac
    case "$dj" in *'"no_idle_p99"'*) devi "deadline rule ($p): the contract check recorded no idle round trip p99: the start value of the JPEG deadline was kept" ;; esac
  fi
  P_JPEG_TO="$(decision_get "$p" jpeg_timeout_ms)"; P_LL_TO="$(decision_get "$p" lossless_timeout_ms)"
  [ "$JPEG_TIMEOUT_SET" = 0 ] || P_JPEG_TO="$JPEG_TIMEOUT"
  [ "$LOSSLESS_TIMEOUT_SET" = 0 ] || P_LL_TO="$LOSSLESS_TIMEOUT"
  settings_json
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then
    run_child "$sd/ttserve_smoke.log" timeout -s TERM 300 "$TTSERVE" smoke bevformer "$p" -n 1
    [ "$RC" = 0 ] || log "WARNING: ttserve.sh smoke bevformer $p -n 1 exited $RC (warm-up only; see $sd/ttserve_smoke.log)"
  fi
  # --- the cells of this profile ---
  local held=0
  for id in $ids; do
    if [ "$held" = 0 ] && ! skip_item "$id" && ! hold_gate "the start of $id"; then held=1; fi      # decision O2: no NEW cell after the hold limit (a run under way is never cut)
    if [ "$held" = 1 ]; then mark_not_run "$p" "$id"; continue; fi
    run_cell "$id"; rc=$?
    [ "$rc" = 0 ] || { server_stop "stage stopped ($rc)"; return "$rc"; }
  done
  gpu_hidden_scan
  if ! server_stop "done ($p)"; then      # a failed stop is tried once more (a failed first stop is often a cosmetic post-stop check or a holder that needs a moment): with the chip free the next profile can still run
    log "the stop of the $p server failed: trying once more in 10 s"; sleep 10
    if server_stop "second try after a failed stop ($p)"; then devi "ttserve.sh stop bevformer $p failed once and succeeded at the second try (the chip was released, nothing else was lost)"
    else log "FAIL: the bevformer server ($p) could not be stopped (the chip may still be held): exit 8"; return 8; fi
  fi
  return 0
}
stage_tt() {
  local id todo=0 blk rc p
  # nothing left to run (a resumed session whose runs all have a result): NO server run, the owner's stacks are not touched, the planner is not stopped for nothing
  for id in $(all_ids); do skip_item "$id" || todo=1; done
  if [ "$todo" = 0 ] && { [ "$GPU_NEG" = 0 ] || skip_item "${CELLS%% *}.gpu_neg"; }; then log "every TT run already has a result: no server run is started (--rerun ID asks for an extra attempt)"; return 0; fi
  # replay_bevformer.sh refuses while any replay container runs: find out BEFORE the owner's stacks are stopped and the server booted
  blk="$(replay_blockers)"
  if [ -n "$blk" ]; then log "GATE: replay_bevformer.sh would refuse every run (exit 3) because of: $blk: the session is NOT started and the owner's stacks are untouched"; return 4; fi
  # a bevformer server container that already exists, or any other container that holds the chip, refuses the session BEFORE the owner's planner is stopped (and the existing server is never stopped by this session)
  if [ -z "$FAKE" ] && [ "$USE_RUNNING" = 0 ]; then chip_gate || return 4; fi
  capture_env
  stage_prep || return $?
  if [ "$GPU_NEG" = 1 ]; then stage_negctl || return $?; fi
  [ "$todo" = 1 ] || return 0
  load_gate "before the session starts" || { log "the host is too loaded to start the session (the chip is not taken while the host cannot serve it): --load-wait S, or --accept-load"; return 4; }      # BEFORE the chip is taken
  hold_begin
  release_owner || return 4
  # the chip check by ttserve.sh: here, with the owner's holders stopped, and nowhere else (a bare preflight never reads the chip). The profile is the first one that still has a run to do
  local fp=""; for p in $PROFILES; do for id in $(profile_ids "$p"); do skip_item "$id" || { fp="$p"; break; }; done; [ -z "$fp" ] || break; done
  chip_preflight "${fp:-${PROFILES%% *}}" || return $?
  for p in $PROFILES; do
    run_profile "$p"; rc=$?
    [ "$rc" = 0 ] || return "$rc"
  done
  return 0
}

# ---------------------------------------------------------------------------------------------------------------------------------------- main
EXITC=0
if { has_cmd preflight || has_cmd replay; } && [ "$NO_PREFLIGHT" = 0 ]; then preflight || { log "preflight FAILED (see $SDIR/preflight.txt)"; exit 5; }; fi
settings_json
missing_items() {   # the planned runs that have no completed attempt
  local ids=() id
  for id in $(all_ids); do ids+=("$id"); done
  [ "$GPU_NEG" = 0 ] || ids+=("${CELLS%% *}.gpu_neg")
  python3 -I -c 'import json, sys
done = {r["id"] for r in map(json.loads, open(sys.argv[1])) if r["status"] in ("ok", "bad_result")}
print(" ".join(i for i in sys.argv[2:] if i not in done))' "$RUNS" "${ids[@]}"
}
if has_cmd replay; then
  stage_tt || { EXITC=$?; }
  if [ "$SERVER_UP" = 1 ]; then      # a failed stop is tried once more; only a server that is really gone lets the planner restart
    if server_stop "second try at the end of the stage"; then
      if [ "$EXITC" = 8 ]; then EXITC=0; log "the second try of ttserve.sh stop bevformer $SRV_PROFILE released the chip: exit 8 (the first stop failed) is withdrawn; the planner server is restarted below"; devi "ttserve.sh stop bevformer $SRV_PROFILE failed once and succeeded at the second try (the chip was released, nothing else was lost)"; fi
    else EXITC=8; fi
  fi
  release_hold       # HOLD_HEAVY goes with the chip (cleanup() calls it too)
  restore_owner      # the planner server back (--restart-dp-server) and the NOTE lines; cleanup() calls it too, so an interrupt gets the same
  if [ "$EXITC" = 0 ]; then
    miss="$(missing_items)"
    if [ -n "$miss" ]; then log "EXIT 2: planned items without a completed result: $miss$([ "$HOLD_EXPIRED" = 0 ] || echo " (NOT RUN: the hold limit --max-hold-min $MAX_HOLD_MIN was reached; --resume continues)")"; EXITC=2; fi
  fi
  gpu_hidden_scan
  finalize_manifest >/dev/null
fi
[ "$PLANNER_FAILED" = 1 ] && [ "$EXITC" = 0 ] && EXITC=9      # a wrapper reading the exit code must not see success while the owner's planner is down
final_notes
log "done (exit $EXITC); session $SDIR"
exit "$EXITC"
