#!/usr/bin/env bash
# replay_bevformer_test.sh - offline tests of the additive options of the Phase 3d replay harness (wave 2, task trt-front): --ref-time-source / --node-param (ref_time_source and an explicit
# backend of the PATCHED node, patch 0005) and --ws-install-ro, in replay_bevformer.sh (host) and replay_bevformer_inside.sh (container side). No container, no ROS, no GPU, no chip, no
# docker call: the host script runs only with --dry-run; the two pieces of the inside script that matter (the parameter-file block and check_node_params) are cut out of the REAL file
# by their marker lines and run against stubs, so the test breaks when the real code changes shape.
#
# Wave 3 (decision O5 of docs/phase3/bevformer-matrix.md): the default ready line for --backend tt. It used to be 'bevformer tt: ready', which the patched node prints only after its warm-up request, which it
# sends only after the player has started the lead-in: waiting for it before the player starts is a deadlock. The default is now the stock line for both backends; an explicit --ready-regex still wins.
#
# USAGE   scripts/autoware/replay_bevformer_test.sh          prints one line per check and 'ALL n CHECKS PASSED' (exit 0), or the failing checks (exit 1)
# What is checked
#   host    default dry-run unchanged (no node-param, no read-only install mount); the options reach the inside command and the container mounts; refused: prebuilt stack, unknown key or value,
#           a key twice, --param-file, --backend tt, --ws-install-ro with the prebuilt stack
#   inside  the stock parameter file without --node-param is exactly the stock file apart from score_thre; with --node-param the keys are inserted at the top level of ros__parameters (YAML
#           parsed back when PyYAML exists), nothing else changes; a key the file already has and a file without a single ros__parameters line are refused (exit 2); bad arguments exit 2
#           before anything is created; check_node_params accepts a node that has the values and fails for a wrong value and for a missing parameter (what the prebuilt node answers)
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
T="$(mktemp -d "$TTAW_HOME/tmp/p3d/replay_bevformer_test.XXXXXX" 2>/dev/null || mktemp -d)"
trap 'rm -rf "$T"' EXIT
N=0; FAILED=0
ok()  { N=$((N + 1)); echo "PASS $*"; }
bad() { N=$((N + 1)); FAILED=$((FAILED + 1)); echo "FAIL $*"; }
check() { local name="$1"; shift; if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi; }
has()  { grep -qF -- "$2" <<<"$1"; }
hasnt() { ! grep -qF -- "$2" <<<"$1"; }

# ------------------------------------------------------------------------------------------------------------------ host side (dry-run)
mkdir -p "$T/bag" "$T/ws/install/autoware_tensorrt_bevformer"; : >"$T/bag/metadata.yaml"
HOST="$SD/replay_bevformer.sh"
MODEL_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"
if [ -f "$MODEL_DIR/bevformer_small.onnx" ] && [ -f "$MODEL_DIR/bevformer_small_fp32.engine" ]; then
  dry() { local o="$T/o_$RANDOM$RANDOM"; "$HOST" "$T/bag" --backend tensorrt --precision fp32 "$@" --out "$o" --dry-run 2>&1; }
  out="$(dry --score-threshold 0.1 --rate 0.5)"
  has "$out" "node params: none   workspace install read-only: no" && ok "default dry-run says: no node params, install not read-only" || bad "default dry-run info line"
  hasnt "$out" "--node-param" && ok "default dry-run: no --node-param reaches the inside command" || bad "default dry-run leaks --node-param"
  hasnt "$out" "/ws/install" && ok "default dry-run: no mount over /ws/install" || bad "default dry-run mounts /ws/install"
  has "$out" "--stack" && bad "default dry-run printed --stack (inside gets no stack option)" || ok "default dry-run inside command carries no stack option"
  out="$(dry --stack patched --ws "$T/ws" --ref-time-source front_stamp --score-threshold 0.1 --rate 0.5)"
  has "$out" "--node-param ref_time_source=front_stamp" && ok "--ref-time-source front_stamp reaches the inside command as --node-param" || bad "--ref-time-source not forwarded"
  has "$out" "node params: ref_time_source=front_stamp   workspace install read-only: no" && ok "dry-run info line shows the node param" || bad "dry-run info line with node param"
  hasnt "$out" "/ws/install" && ok "no read-only mount unless asked for" || bad "install mounted without --ws-install-ro"
  out="$(dry --stack patched --ws "$T/ws" --ref-time-source now --node-param backend=tensorrt --ws-install-ro)"
  has "$out" "--node-param ref_time_source=now --node-param backend=tensorrt" && ok "two node params forwarded in order" || bad "two node params not forwarded"
  has "$out" "-v $T/ws/install:/ws/install:ro" && ok "--ws-install-ro binds <ws>/install read-only over /ws/install" || bad "--ws-install-ro mount missing"
  refuse() { local name="$1" want="$2"; shift 2; local o rc; o="$("$HOST" "$T/bag" --backend tensorrt --precision fp32 "$@" --out "$T/o_ref" --dry-run 2>&1)"; rc=$?; if [ "$rc" = 2 ] && has "$o" "$want"; then ok "refused: $name"; else bad "refused: $name (rc $rc: $o)"; fi; }
  refuse "--ref-time-source with the prebuilt stack (it would be ignored silently)" "need --stack patched" --ref-time-source front_stamp
  refuse "--node-param with the prebuilt stack" "need --stack patched" --node-param backend=tensorrt
  refuse "unknown value of ref_time_source" "only ref_time_source=now|front_stamp" --stack patched --ws "$T/ws" --ref-time-source banana
  refuse "unknown key" "only ref_time_source=now|front_stamp" --stack patched --ws "$T/ws" --node-param score_thre=0.5
  refuse "backend tt through --node-param" "only ref_time_source=now|front_stamp" --stack patched --ws "$T/ws" --node-param backend=tt
  refuse "the same key twice" "is given twice" --stack patched --ws "$T/ws" --ref-time-source now --node-param ref_time_source=front_stamp
  refuse "--ws-install-ro with the prebuilt stack" "--ws-install-ro needs --stack patched" --ws-install-ro
  echo "backend: tt" >"$T/tt.yaml"
  o="$("$HOST" "$T/bag" --backend tt --param-file "$T/tt.yaml" --ref-time-source front_stamp --out "$T/o_ref2" --dry-run 2>&1)"; rc=$?
  if [ "$rc" = 2 ] && has "$o" "are for --backend tensorrt"; then ok "refused: --ref-time-source with --backend tt (the parameter file of a tt run is passed through unchanged)"; else bad "refused: --ref-time-source with --backend tt (rc $rc: $o)"; fi
  o="$("$HOST" "$T/bag" --backend tensorrt --stack patched --ws "$T/ws" --param-file "$T/tt.yaml" --ref-time-source front_stamp --out "$T/o_ref3" --dry-run 2>&1)"; rc=$?
  if [ "$rc" = 2 ] && has "$o" "cannot be combined with --param-file"; then ok "refused: a node param together with --param-file (the file is passed through unchanged)"; else bad "node param together with --param-file (rc $rc: $o)"; fi
  # the ready line (decision O5): the default of a tt run does not reach the inside command (the default is applied inside), an explicit --ready-regex does, quoted
  o="$("$HOST" "$T/bag" --backend tt --stack patched --ws "$T/ws" --param-file "$T/tt.yaml" --out "$T/o_rd1" --dry-run 2>&1)"; rc=$?
  { [ "$rc" = 0 ] && hasnt "$o" "--ready-regex"; } && ok "tt dry-run without --ready-regex: the inside command carries none (the inside default applies)" || bad "tt dry-run default ready line (rc $rc): $o"
  o="$("$HOST" "$T/bag" --backend tt --stack patched --ws "$T/ws" --param-file "$T/tt.yaml" --ready-regex 'bevformer tt: ready' --out "$T/o_rd2" --dry-run 2>&1)"; rc=$?
  { [ "$rc" = 0 ] && has "$o" "--ready-regex bevformer\\ tt:\\ ready"; } && ok "an explicit --ready-regex still reaches the inside command of a tt run (quoted)" || bad "explicit ready regex (rc $rc): $o"
else
  echo "SKIP the host dry-run checks: no ONNX / fp32 engine under $MODEL_DIR on this machine (the host script needs them before --dry-run)"
fi

# ------------------------------------------------------------------------------------------------------------------ inside script: the parameter-file block
INSIDE="$SD/replay_bevformer_inside.sh"
block="$(sed -n '/^# ---- 1\. parameters/,/^# ---- 2\. the standalone node/p' "$INSIDE" | sed '$d')"
[ -n "$block" ] && ok "found the parameter-file block of the inside script" || bad "parameter-file block not found (markers changed?)"
cat >"$T/stock.yaml" <<'EOF'
/**:
  # cspell:ignore thre

  ros__parameters:
    data_params:
      CAM_NUM: 6
      scale_factor: 0.8

    model_params:
      precision: "fp16"

    post_process_params:
      score_thre: 0.2
      has_twist: true
      class_names:
        - "car"
      post_center_range: [-61.2, -61.2, -10.0, 61.2, 61.2, 10.0]
EOF
run_block() {   # run_block STOCKFILE THR PARAMFILE NODEPARAM... -> the attempt directory is $T/att; prints the messages of the block; exit code of the block
  local stock="$1" thr="$2" pf="$3"; shift 3
  rm -rf "$T/att" "$T/shr"; mkdir -p "$T/att" "$T/shr/config"; cp "$stock" "$T/shr/config/bevformer.param.yaml"
  ( set -u
    OUT="$T/att"; THR="$thr"; PARAM_FILE="$pf"; P3D_NODE_PKG=autoware_tensorrt_bevformer; NODE_PARAMS=("$@")
    log() { echo "log: $*"; }
    fail() { echo "FAIL($1): ${*:2}"; exit "$1"; }
    ros2() { echo "$T/shr"; }       # `ros2 pkg prefix --share PKG | tail -1`: the share dir, whose config/ holds the stock file
    eval "$block"
    exit 0 ) 2>&1
}
run_block "$T/stock.yaml" 0.1 "" >"$T/blk0.txt"; rc=$?
[ "$rc" = 0 ] && ok "no --node-param: the parameter block runs (rc 0)" || bad "no --node-param: block rc $rc: $(cat "$T/blk0.txt")"
d0="$(diff "$T/stock.yaml" "$T/att/bevformer_param.yaml" | grep '^[<>]' | sort)"
exp0="$(printf '%s\n' '<       score_thre: 0.2' '>       score_thre: 0.1' | sort)"
[ "$d0" = "$exp0" ] && ok "no --node-param: the file differs from the stock one only in the score_thre line" || bad "no --node-param: unexpected difference: $d0"
run_block "$T/stock.yaml" "" "" >"$T/blk0b.txt"; rc=$?
cmp -s "$T/stock.yaml" "$T/att/bevformer_param.yaml" && ok "neither threshold nor node param: the file is a byte copy of the stock one" || bad "default copy differs from the stock file"
run_block "$T/stock.yaml" 0.1 "" ref_time_source=front_stamp >"$T/blk1.txt"; rc=$?
[ "$rc" = 0 ] && ok "--node-param ref_time_source=front_stamp: block runs" || bad "node param block rc $rc: $(cat "$T/blk1.txt")"
d1="$(diff "$T/stock.yaml" "$T/att/bevformer_param.yaml" | grep '^[<>]' | sort)"
exp1="$(printf '%s\n' '<       score_thre: 0.2' '>       score_thre: 0.1' '>     ref_time_source: front_stamp' | sort)"
[ "$d1" = "$exp1" ] && ok "the only differences: score_thre and the one inserted line '    ref_time_source: front_stamp' (4 spaces)" || bad "unexpected differences: $d1"
run_block "$T/stock.yaml" "" "" ref_time_source=now backend=tensorrt >"$T/blk2.txt"; rc=$?
d2="$(diff "$T/stock.yaml" "$T/att/bevformer_param.yaml" | grep '^[<>]' | sort)"
exp2="$(printf '%s\n' '>     ref_time_source: now' '>     backend: tensorrt' | sort)"
[ "$rc" = 0 ] && [ "$d2" = "$exp2" ] && ok "two node params: exactly two inserted lines" || bad "two node params: rc $rc, differences: $d2"
if python3 -c 'import yaml' 2>/dev/null; then
  yml="$(python3 - "$T/att/bevformer_param.yaml" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["/**"]["ros__parameters"]
print(d["ref_time_source"], d["backend"], d["data_params"]["CAM_NUM"], d["post_process_params"]["score_thre"], d["model_params"]["precision"], d["post_process_params"]["has_twist"])
PY
)"
  [ "$yml" = "now tensorrt 6 0.2 fp16 True" ] && ok "YAML parsed back: the keys sit at the top level of ros__parameters, the other keys are where they were ($yml)" || bad "YAML parse: $yml"
else echo "SKIP the YAML parse-back check: PyYAML is not importable here"; fi
cp "$T/stock.yaml" "$T/stock_with_key.yaml"; sed -i 's/^    data_params:$/    ref_time_source: now\n    data_params:/' "$T/stock_with_key.yaml"
run_block "$T/stock_with_key.yaml" "" "" ref_time_source=front_stamp >"$T/blk3.txt"; rc=$?
[ "$rc" = 2 ] && has "$(cat "$T/blk3.txt")" "already has the key ref_time_source" && ok "a key the stock file already has is refused (exit 2)" || bad "existing key: rc $rc: $(cat "$T/blk3.txt")"
grep -v '^  ros__parameters:$' "$T/stock.yaml" >"$T/no_params.yaml"
run_block "$T/no_params.yaml" "" "" ref_time_source=now >"$T/blk4.txt"; rc=$?
[ "$rc" = 2 ] && has "$(cat "$T/blk4.txt")" "no single '  ros__parameters:' line" && ok "a stock file without a single ros__parameters line is refused (exit 2)" || bad "no ros__parameters: rc $rc: $(cat "$T/blk4.txt")"

# ------------------------------------------------------------------------------------------------------------------ inside script: check_node_params
fn="$(sed -n '/^check_node_params() {/,/^}/p' "$INSIDE")"
[ -n "$fn" ] && ok "found check_node_params in the inside script" || bad "check_node_params not found"
run_check() {   # run_check ANSWER_FOR_ref_time_source ANSWER_FOR_backend  NODE_PARAM...  -> exit code of check_node_params
  local a_ref="$1" a_back="$2"; shift 2
  rm -rf "$T/att2"; mkdir -p "$T/att2"
  ( set -u
    OUT="$T/att2"; NODE=/tensorrt_bevformer; NODE_PARAMS=("$@")
    log() { echo "log: $*"; }
    timeout() { shift; "$@"; }
    ros2() { case "$4" in ref_time_source) echo "$a_ref" ;; backend) echo "$a_back" ;; *) echo "Parameter not set." ;; esac; }
    eval "$fn"
    check_node_params ) >"$T/chk.txt" 2>&1
}
run_check "String value is: front_stamp" "String value is: tensorrt" ref_time_source=front_stamp backend=tensorrt && ok "check_node_params: a node that has both values passes" || bad "check_node_params: matching values rejected: $(cat "$T/chk.txt")"
run_check "String value is: now" "String value is: tensorrt" ref_time_source=front_stamp && bad "check_node_params: a wrong value passed" || ok "check_node_params: a wrong value fails"
run_check "Parameter not set." "Parameter not set." ref_time_source=front_stamp && bad "check_node_params: an undeclared parameter (the prebuilt node) passed" || ok "check_node_params: an undeclared parameter (what the prebuilt node answers) fails"
run_check "x" "x" && ok "check_node_params: nothing requested, nothing checked (default behaviour)" || bad "check_node_params fails with no node params"
grep -q 'ref_time_source' "$T/att2/env_check.txt" 2>/dev/null && bad "an empty request wrote to env_check.txt" || ok "an empty request leaves env_check.txt alone"

# ------------------------------------------------------------------------------------------------------------------ inside script: argument validation (before anything is created)
for a in "--node-param score_thre=0.5" "--node-param ref_time_source=banana" "--node-param backend=tt"; do
  rm -rf "$T/att3"
  # shellcheck disable=SC2086
  bash "$INSIDE" --attempt-dir "$T/att3" --backend tensorrt $a >"$T/in.txt" 2>&1; rc=$?
  [ "$rc" = 2 ] && [ ! -e "$T/att3" ] && ok "inside script refuses '$a' with exit 2 before creating its output directory" || bad "inside script '$a': rc $rc, dir exists: $([ -e "$T/att3" ] && echo yes || echo no): $(head -2 "$T/in.txt")"
done
echo "x: 1" >"$T/pf.yaml"; rm -rf "$T/att4"
bash "$INSIDE" --attempt-dir "$T/att4" --backend tensorrt --param-file "$T/pf.yaml" --node-param ref_time_source=now >"$T/in.txt" 2>&1; rc=$?
[ "$rc" = 2 ] && has "$(cat "$T/in.txt")" "cannot be combined with --param-file" && ok "inside script: --node-param together with --param-file is refused (exit 2)" || bad "inside script --param-file + --node-param: rc $rc: $(head -2 "$T/in.txt")"

# ------------------------------------------------------------------------------------------------------------------ the ready line (decision O5): the real default lines, cut out of the real files
STOCK_LINE='BEVFormer Node Initialization Complete'
rl="$(grep -E '^\[ -n "\$READY_RE" \] \|\|' "$INSIDE")"
[ "$(grep -cE '^\[ -n "\$READY_RE" \] \|\|' "$INSIDE")" = 1 ] && ok "found the READY_RE default line of the inside script" || bad "READY_RE default line of the inside script not found (once)"
for be in tt tensorrt; do
  d="$(BACKEND=$be READY_RE="" bash -c "$rl"$'\n''printf %s "$READY_RE"' 2>&1)"
  [ "$d" = "$STOCK_LINE" ] && ok "inside script: the default ready line of the $be backend is the stock line '$STOCK_LINE'" || bad "inside default ready line ($be): '$d'"
done
d="$(BACKEND=tt READY_RE='my own line' bash -c "$rl"$'\n''printf %s "$READY_RE"' 2>&1)"
[ "$d" = "my own line" ] && ok "inside script: an explicit --ready-regex still wins for a tt run" || bad "explicit ready regex lost: '$d'"
# no deadlock: the log a patched node has BEFORE the player runs (it waits for camera info and the TF, the warm-up has not happened) matches the default and not the former one
printf '[INFO] BEVFormer Node Initialization Complete\n[INFO] Waiting for camera info...\n' >"$T/node_before_player.log"
d="$(BACKEND=tt READY_RE="" bash -c "$rl"$'\n''printf %s "$READY_RE"')"
[ -n "$d" ] && grep -qE "$d" "$T/node_before_player.log" && ok "a tt node log before the player has started matches the default ready line (the replay goes on to start the player)" || bad "the default ready line does not match the log before the player"
grep -qE 'bevformer tt: ready' "$T/node_before_player.log" && bad "the former default would have matched (the test log is wrong)" || ok "the former default 'bevformer tt: ready' does NOT match that log: it was the deadlock"
rd="$(grep -E '^READY_DEF=' "$HOST")"
d="$(BACKEND=tt P3D_TT_READY_RE='bevformer tt: ready' bash -c "$rd"$'\n''printf %s "$READY_DEF"' 2>&1)"
[ "$d" = "$STOCK_LINE" ] && ok "host script: the ready regex of the summary follows the wait (the stock line for tt, too)" || bad "host READY_DEF for tt: '$d'"
grep -q 'bevformer tt: ready' "$INSIDE" && grep -q "warm-up request did not finish" "$INSIDE" && ok "the inside script still says at the end of the play whether the warm-up line came" || bad "inside script: no end-of-play note for the warm-up line"
check "bash -n replay_bevformer.sh" bash -n "$HOST"
check "bash -n replay_bevformer_inside.sh" bash -n "$INSIDE"

echo
if [ "$FAILED" = 0 ]; then echo "ALL $N CHECKS PASSED"; exit 0; fi
echo "$FAILED of $N CHECKS FAILED"; exit 1
