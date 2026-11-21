#!/usr/bin/env bash
# test_p3_classify.sh - chip-free, GPU-free, container-free test of the "what is a result and what is infrastructure" logic added after the independent review of the Phase 3
# tooling. It EXTRACTS the real functions from the scripts (never a copy) and runs them on crafted logs and meta files:
#   1. replay_cp_inside.sh summarise()      the node-log counts: '-> Down' (Up -> Down AND Unknown -> Down), 'probation request failed', timeouts, CUDA lines
#   2. run_logging_p3.sh write_run_meta()   the same counts on a launch log, scoped to the CenterPoint client's logger; the failed block
#   3. phase3_matrix.sh meta_failed() + classify()   the exit codes -> ok / bad_result / infra_failed, for tt and tensorrt, with and without the failure meta file
# USAGE  scripts/autoware/test_p3_classify.sh        exit 0 = every check passed
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d "${TMPDIR:-/tmp}/p3classify.XXXXXX")"
trap 'rm -rf "$T"' EXIT
FAILS=0
ok() { echo "PASS  $*"; }
bad() { echo "FAIL  $*"; FAILS=$((FAILS + 1)); }
eq() { if [ "$2" = "$3" ]; then ok "$1 ($2)"; else bad "$1: expected '$3', got '$2'"; fi; }
extract() { awk -v start="$2" '$0 ~ start {on = 1} on {print} on && /^}$/ {exit}' "$1"; }

# ---- 1. summarise() of replay_cp_inside.sh
LOG="$T/node.log"
cat >"$LOG" <<'EOF'
[component_container_mt-1] [INFO] [1795269631.5] [lidar_centerpoint.tt_client]: Unknown -> Up: first request succeeded
[component_container_mt-1] [WARN] [1795269632.5] [lidar_centerpoint.tt_client]: Unknown -> Down: unreachable: Connection refused (1 failure(s) in a row)
[component_container_mt-1] [WARN] [1795269633.5] [lidar_centerpoint.tt_client]: probation request failed, staying Down: unreachable: Connection refused
[component_container_mt-1] [WARN] [1795269634.5] [lidar_centerpoint.tt_client]: Up -> Down: timeout (3 failure(s) in a row)
[component_container_mt-1] [INFO] [1795269635.5] [lidar_centerpoint.tt_client]: Down -> Up: server answers again after an outage of 2.1 s
[component_container_mt-1] [ERROR] [1795269636.5] [lidar_centerpoint]: Inference failed: tt: no reply within 150 ms
EOF
OUT="$T/out"; mkdir -p "$OUT"; BACKEND=tt; PROFILE=base
eval "$(extract "$SELF/replay_cp_inside.sh" '^summarise\(\) \{')"
summarise "$LOG"
get() { sed -n "s/^  $1 *//p" "$OUT/node_log_summary.txt"; }
eq "summarise: to_down counts 'Unknown -> Down' and 'Up -> Down'" "$(get to_down)" 2
eq "summarise: up_to_down counts only the literal 'Up -> Down'" "$(get up_to_down)" 1
eq "summarise: probation_failed" "$(get probation_failed)" 1
eq "summarise: down_to_up is not counted as a transition to Down" "$(get down_to_up)" 1
eq "summarise: no_reply" "$(get no_reply)" 1
eq "summarise: inference_failed" "$(get inference_failed)" 1

# ---- 2. write_run_meta() of run_logging_p3.sh on a launch log
RD="$T/run"; mkdir -p "$RD"
{ cat "$LOG"
  echo '[autoware_diffusion_planner_node-27] [WARN] [1795211744.7] [diffusion_planner.tt_client]: Up -> Down: unreachable (another node of the stack: must not be counted in to_down)'
  echo '[component_container_mt-1] [ERROR] [1795269637.5] [lidar_centerpoint]: Failed to load node: cudaErrorInsufficientDriver'; } >"$RD/launch.log"
cp "$RD/launch.log" "$RD/launch_at_end_of_run.log"
SIM_RUN_DIR="$RD"; BACKEND=tt; PROFILE=base; TT_URL=http://x:20000; TT_TIMEOUT=""; RATE=1.0
eval "$(extract "$SELF/run_logging_p3.sh" '^write_run_meta\(\) \{')"
write_run_meta 1 0 222 1
cnt() { python3 -I -c "import json,sys; print(json.load(open('$RD/run_meta.json'))['launch_log_counts']['$1'])"; }
eq "write_run_meta: to_down is scoped to the CenterPoint client (2, not 3)" "$(cnt to_down)" 2
eq "write_run_meta: probation_failed" "$(cnt probation_failed)" 1
eq "write_run_meta: failed_to_load_node" "$(cnt failed_to_load_node)" 1
eq "write_run_meta: cuda_error" "$(cnt cuda_error)" 1
printf 'attempt 1: the top lidar chain was not steady (infrastructure)\n' >"$RD/retry_reasons.txt"
write_run_meta 2 1 0 0 2 "the node never appeared" 1
eq "write_run_meta: failed block carries sut true" "$(python3 -I -c "import json; d=json.load(open('$RD/run_meta.json')); print(d['failed']['sut'], d['failed']['rc'], d['attempts'], len(d['retry_reasons']))")" "True 2 2 1"

# ---- 3. classify() of phase3_matrix.sh
eval "$(sed -n '/^meta_failed() {/,/^run_attempt() {/p' "$SELF/phase3_matrix.sh" | sed '$d')"
STOPPING=0
CON="$T/console.txt"; echo "some console" >"$CON"
mk_meta() {   # FILE FAILED_JSON_OR_EMPTY
  if [ -n "$2" ]; then echo "{\"backend\": \"x\", \"failed\": $2}" >"$1"; else echo '{"backend": "x"}' >"$1"; fi
}
case_() {   # NAME KIND RC BACKEND META(sut|nosut|none) EXPECT_STATUS
  local name="$1" kind="$2" rc="$3" b="$4" m="$5" want="$6" d="$T/c_$RANDOM" f
  mkdir -p "$d"
  [ "$kind" = rp ] && f="$d/replay_meta.json" || f="$d/run_meta.json"
  case "$m" in
    sut) mk_meta "$f" '{"rc": 4, "reason": "the node process died", "sut": true}' ;;
    nosut) mk_meta "$f" '{"rc": 2, "reason": "no topic", "sut": false}' ;;
  esac
  classify "$kind" "$rc" "$d" "$CON" "$b"
  eq "classify $name" "$C_STATUS" "$want"
}
case_ "replay ok"                                        rp 0   tt         none  ok
case_ "replay: nothing published (rc 6)"                 rp 6   tt         none  bad_result
case_ "replay: player failed after detections (rc 7)"    rp 7   tt         none  bad_result
case_ "replay: TT node died in the constructor (rc 4)"   rp 4   tt         sut   bad_result
case_ "replay: TT parameter check failed (rc 4)"         rp 4   tt         sut   bad_result
case_ "replay: container did not start (rc 4, no meta)"  rp 4   tt         none  infra_failed
case_ "replay: rc 4 with a non-node failure meta"        rp 4   tt         nosut infra_failed
case_ "replay: bad input (rc 2)"                         rp 2   tt         nosut infra_failed
case_ "replay: GPU rule / refused (rc 3)"                rp 3   tt         none  infra_failed
case_ "replay: recorder did not start (rc 5)"            rp 5   tt         nosut infra_failed
case_ "replay: TensorRT node did not come up (rc 4)"     rp 4   tensorrt   sut   infra_failed
case_ "replay: run timeout (rc 124) is a result (tt)"    rp 124 tt         none  bad_result
case_ "replay: run timeout (rc 137) is a result (trt)"   rp 137 tensorrt   none  bad_result
case_ "logging healthy"                                  lg 0   tt         none  ok
case_ "logging unhealthy (rc 1) is a result"             lg 1   tt         none  bad_result
case_ "logging: TT node never appeared (rc 2)"           lg 2   tt         sut   bad_result
case_ "logging: stack never ready (rc 2, no meta)"       lg 2   tt         none  infra_failed
case_ "logging: TensorRT node never appeared (rc 2)"     lg 2   tensorrt   sut   infra_failed
case_ "logging: refused (rc 3)"                          lg 3   tt         none  infra_failed
case_ "logging timeout is a result"                      lg 124 tt         none  bad_result
case_ "probe ok"                                         pr 0   tt         none  ok
case_ "probe: no frame could be sent (rc 4)"             pr 4   tt         none  bad_result
STOPPING=1; classify rp 143 "$T" "$CON" tt; eq "classify: an interrupted orchestrator" "$C_STATUS" interrupted; STOPPING=0

# the TIMEOUT result file exists (the console), so a --resume does not run the timed-out item again
classify rp 124 "$T/none" "$CON" tt
eq "classify: the result file of a timeout is the console (exists)" "$([ -f "$C_RESULT" ] && echo yes || echo no)" yes
echo "test_p3_classify: $([ "$FAILS" = 0 ] && echo PASSED || echo "FAILED ($FAILS)")"
exit "$FAILS"
