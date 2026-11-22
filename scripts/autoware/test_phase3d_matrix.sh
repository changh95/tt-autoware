#!/usr/bin/env bash
# test_phase3d_matrix.sh - tests of the Phase 3d measurement-session orchestration (phase3d_matrix.sh, phase3d_pins.sh) and of the additive recorder options of the replay scripts (--record-debug).
# NO CHIP, no TT server, no tt-smi, no /dev/tenstorrent, never port 20000, never the owner's containers (tt-model-diffusion-planner-p150-default, ttaw-aw-viz, any ttaw-aw-* container):
# the control flow of the session runs against a FAKE ttserve.sh (TTAW_P3D_TTSERVE; it logs every call and touches nothing), DUMMY containers (ubuntu:22.04 `sleep`, names p3dtest-*) that stand in for
# the planner server, the bevformer server and the RViz container, and stand-ins for the replay script and the contract check (TTAW_P3D_REPLAY_SH / TTAW_P3D_CONTRACT_SH). The test hooks are honoured by the
# matrix only together with the fake ttserve.sh. Real replays against a real server application with a stand-in model are the `rehearsal` mode (30 to 45 minutes).
#
# USAGE   scripts/autoware/test_phase3d_matrix.sh [quick|flow|all|rehearsal] [--keep]
#   quick       no docker: parsing and refusals, --dry-run (the plan, the schedule), --print-files, the deadline rule, the recorder, the additive options of the replay scripts      (about 20 s)
#   flow        the control flow with real Docker and dummy containers: success path, refusals, exit codes 4 6 7 8 9, SIGINT / SIGTERM / HUP / a closed console, resume, retry, rerun, gpu-hidden scan, preflight   (about 6 minutes)
#   all         quick and flow (default)
#   rehearsal   ONE end-to-end rehearsal in a throwaway session $TTAW_HOME/logs/phase3d/p3d_rehearsal1: the fake ttserve.sh starts the REAL server application of the TT image with its stand-in model
#               (bevformer_stub_server.py) in a container without any device on port 20011, the real replay scripts and the real contract check run against it, both bags, both profiles, every cell, with
#               a dummy planner and a dummy RViz container. Prints 'REHEARSAL' lines with the evidence. Refuses to start while a session directory of that name exists.
#   --keep      keep the temporary directory and the sessions (default: removed)
# Prints one line per check and 'ALL n CHECKS PASSED' (exit 0), or the failing checks (exit 1).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"
MODE="${1:-all}"; KEEP=0; for a in "$@"; do [ "$a" != --keep ] || KEEP=1; done
case "$MODE" in quick|flow|all|rehearsal) ;; --keep) MODE=all ;; -h|--help) sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;; *) echo "test_phase3d_matrix.sh: quick|flow|all|rehearsal" >&2; exit 2 ;; esac
MATRIX="$SD/phase3d_matrix.sh"; REPO="$(cd "$SD/../.." && pwd)"
mkdir -p "$TTAW_HOME/tmp/p3d"
T="$(mktemp -d "$TTAW_HOME/tmp/p3d/test_phase3d.XXXXXX")"
N=0; FAILED=0
ok()  { N=$((N + 1)); echo "PASS $*"; }
bad() { N=$((N + 1)); FAILED=$((FAILED + 1)); echo "FAIL $*"; }
check() { local name="$1"; shift; if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi; }
has()  { grep -qF -- "$2" <<<"$1"; }
hasnt() { ! grep -qF -- "$2" <<<"$1"; }
PFX=ttaw-p3dtest
PLANNER=p3dtest-planner; SERVER=p3dtest-server; VIZ=p3dtest-viz; OTHER=p3dtest-other
SESSIONS=()
dk() { docker "$@"; }
rm_dummies() { local n; for n in "$PLANNER" "$SERVER" "$VIZ" "$OTHER" p3dtest-prof "$PFX-replay" "$PFX-ref" "$PFX-fake" p3drh-planner p3drh-viz p3drh-server; do dk rm -f "$n" >/dev/null 2>&1; done; return 0; }
cleanup() {
  rm_dummies
  if [ "$KEEP" = 0 ]; then
    local s; for s in "${SESSIONS[@]:-}"; do [ -z "$s" ] || { rm -rf "$TTAW_HOME/logs/phase3d/$s" "$TTAW_HOME/tmp/frozen_p3d_$s"; }; done
    rm -rf "$T"
  else echo "kept: $T and the sessions ${SESSIONS[*]:-}"; fi
}
trap cleanup EXIT

# ------------------------------------------------------------------------------------------------------------------ quick (no docker)
run_quick() {
  check "bash -n phase3d_matrix.sh" bash -n "$MATRIX"
  check "bash -n phase3d_pins.sh" bash -n "$SD/phase3d_pins.sh"
  check "bash -n test_phase3d_matrix.sh" bash -n "${BASH_SOURCE[0]}"
  check "bevformer_debug_recorder.py --selftest" python3 -I "$SD/bevformer_debug_recorder.py" --selftest
  local o rc
  o="$(bash "$MATRIX" --help 2>&1)"; rc=$?
  { [ "$rc" = 0 ] && has "$o" "USAGE" && has "$o" "THE DEADLINE RULE" && has "$o" "EXIT  0"; } && ok "--help prints the usage and exits 0" || bad "--help (rc $rc)"
  o="$(bash "$MATRIX" 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "name at least one subcommand"; } && ok "no subcommand: usage, exit 1" || bad "no subcommand (rc $rc)"
  o="$(bash "$MATRIX" --bogus all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "unknown option"; } && ok "an unknown option: exit 1" || bad "unknown option (rc $rc)"
  o="$(bash "$MATRIX" --force all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--force is gone"; } && ok "--force is gone: exit 1" || bad "--force (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --restart-dp-server all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--stop-dp-server"; } && ok "--restart-dp-server without --stop-dp-server is refused (the Phase 3b defect)" || bad "--restart-dp-server alone (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --cells p123 all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "must be p019 or p090"; } && ok "a bad cell is refused" || bad "bad cell (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --profiles medium all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "accurate and / or fast"; } && ok "a bad profile is refused" || bad "bad profile (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --fast-repeats 0 all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--fast-repeats must be"; } && ok "--fast-repeats 0 is refused" || bad "--fast-repeats 0 (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --name-prefix ttaw-aw-x all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--name-prefix must match"; } && ok "a container prefix of the simulator stacks is refused" || bad "name prefix ttaw-aw (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --name-prefix ttaw-p3d all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "default of the other lanes"; } && ok "the prefix that would name the replay container ttaw-p3d-replay is refused" || bad "name prefix ttaw-p3d (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --fake-server reference all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--fake-server stub"; } && ok "--fake-server takes stub only" || bad "fake-server reference (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --fake-server stub --use-running-server all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "exclude each other"; } && ok "--fake-server and --use-running-server exclude each other" || bad "fake + running (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --use-running-server all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "exactly one --profiles value"; } && ok "--use-running-server needs exactly one profile (which one it is cannot be verified)" || bad "running server, two profiles (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --lossless-rate abc all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "must be positive numbers"; } && ok "a non-numeric rate is refused" || bad "bad rate (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --png-level 12 all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "--png-level is 0..9"; } && ok "a PNG level above 9 is refused" || bad "png level (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --fake-port 20000 --fake-server stub all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "planner server listens there"; } && ok "--fake-port 20000 is refused (the owner's planner server listens there)" || bad "fake port 20000 (rc $rc)"
  o="$(bash "$MATRIX" --dry-run --jpeg-cap-ms 300 all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "at least the start value"; } && ok "a JPEG cap below the start value is refused" || bad "cap below start (rc $rc)"
  o="$(TTAW_P3D_HOST_URL=http://127.0.0.1:20011 bash "$MATRIX" --dry-run all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "honoured only together with a fake ttserve.sh"; } && ok "a test hook without the fake ttserve.sh is refused loudly (not silently ignored)" || bad "stray hook (rc $rc)"
  o="$(TTAW_P3D_TTSERVE=/bin/true bash "$MATRIX" --dry-run all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "needs TTAW_P3D_HOST_URL"; } && ok "a fake ttserve.sh without TTAW_P3D_HOST_URL is refused (a rehearsal must never fall back to port 20000)" || bad "hook without host url (rc $rc)"
  o="$(TTAW_P3D_TTSERVE=/bin/true TTAW_P3D_HOST_URL=http://127.0.0.1:20000 bash "$MATRIX" --dry-run all 2>&1)"; rc=$?; { [ "$rc" = 1 ] && has "$o" "port 20000"; } && ok "a fake ttserve.sh whose host URL is port 20000 is refused" || bad "hook with port 20000 (rc $rc)"
  o="$(TTAW_P3D_TTSERVE=/bin/true TTAW_P3D_HOST_URL=http://127.0.0.1:29999 bash "$MATRIX" --dry-run --stop-viz --stop-dp-server --restart-dp-server all 2>&1)"; rc=$?
  { [ "$rc" = 1 ] && has "$o" "TTAW_P3D_VIZ_CTR"; } && ok "--stop-viz in a rehearsal needs a dummy RViz container (it would stop the owner's real one)" || bad "stop-viz in a rehearsal (rc $rc)"
  # --dry-run: the plan, the schedule, nothing written
  local before after; before="$(ls "$TTAW_HOME/logs/phase3d" 2>/dev/null | wc -l)"
  o="$(bash "$MATRIX" --dry-run --session p3dt_dry all 2>&1)"; rc=$?
  after="$(ls "$TTAW_HOME/logs/phase3d" 2>/dev/null | wc -l)"
  [ "$rc" = 0 ] && ok "--dry-run all exits 0" || bad "--dry-run (rc $rc)"
  [ "$before" = "$after" ] && [ ! -e "$TTAW_HOME/logs/phase3d/p3dt_dry" ] && [ ! -e "$TTAW_HOME/tmp/frozen_p3d_p3dt_dry" ] && ok "--dry-run writes nothing (no session directory, no frozen copy)" || bad "--dry-run wrote something"
  has "$o" "ttserve.sh start bevformer accurate --wait 1800 --attach-net ttaw" && has "$o" "ttserve.sh start bevformer fast --wait 1800 --attach-net ttaw" && ok "the plan starts the accurate profile first and the fast one second, one start each" || bad "plan: start commands"
  has "$o" "ttserve.sh stop bevformer accurate" && has "$o" "ttserve.sh stop bevformer fast" && ok "the plan stops each server with ttserve.sh stop bevformer <profile>" || bad "plan: stop commands"
  ! grep -qE '(^|[ ;|(])flock ' <<<"$o" && ok "the plan never wraps ttserve.sh in flock (no flock command in it)" || bad "plan has a flock command"
  has "$o" "tt-model-bevformer-p150-accurate:20000" && has "$o" "tt-model-bevformer-p150-fast:20000" && ok "the node URLs name the serve profiles (the node's default -default does not exist)" || bad "plan: node urls"
  [ "$(grep -c ': GATED  make_tt' <<<"$o")" = 8 ] && ok "eight GATED cells (lossless and JPEG, two repeats, two bags)" || bad "GATED cell count: $(grep -c ': GATED  make_tt' <<<"$o")"
  [ "$(grep -c 'reported  make_tt' <<<"$o")" = 6 ] && ok "six reported cells (two stock-timing, four fast)" || bad "reported cell count: $(grep -c 'reported  make_tt' <<<"$o")"
  has "$o" "p090.tt_now_jpeg_1: reported  make_tt_bevformer_param.py --backend tt --server-url http://tt-model-bevformer-p150-accurate:20000 --timeout-ms <rule> --image-format jpeg --jpeg-quality 95 --score-thre 0.1 --ref-time-source now" && ok "the stock-timing cells use ref_time_source now, JPEG, accurate, both bags" || bad "plan: stock-timing cell"
  has "$o" "p019.tt_lossless_1: GATED  make_tt_bevformer_param.py --backend tt --server-url http://tt-model-bevformer-p150-accurate:20000 --timeout-ms <rule> --image-format png --png-compression 1 --score-thre 0.1 --ref-time-source front_stamp --parity-dump-dir /ttaw_out/parity" && ok "the gated lossless cell: PNG level 1, front_stamp, parity dump on" || bad "plan: lossless cell"
  has "$o" "--rate 0.2 --ready-regex" && has "$o" "--rate 1.0 --ready-regex" && has "$o" "--record-debug --out" && ok "every replay records the debug topics; lossless at 0.2, JPEG at 1.0" || bad "plan: rates / record-debug"
  has "$o" "--ready-regex 'BEVFormer Node Initialization Complete'" && ok "every replay passes the stock ready line (the default tt ready line needs the player: a deadlock)" || bad "plan: --ready-regex"
  has "$o" "--ws-install-ro" && ok "every replay binds the workspace install read-only (the owner's simulator reads aw_ws_tt)" || bad "plan: --ws-install-ro"
  has "$o" "docker logs --timestamps --since <start>" && ok "the plan captures the server container's log with timestamps at the end of each cell" || bad "plan: access log"
  has "$o" "ESTIMATED CHIP HOLD" && has "$o" "min each" && ok "the plan prints the schedule table and the chip-hold estimate" || bad "plan: schedule"
  has "$o" "exit 2 when a planned item (14 runs" && ok "14 planned runs (8 gated, 2 stock-timing, 4 fast)" || bad "plan: run count"
  o="$(bash "$MATRIX" --dry-run --profiles accurate --cells p019 --no-stock-cells all 2>&1)"
  { hasnt "$o" "bevformer fast" && has "$o" "exit 2 when a planned item (4 runs"; } && ok "--profiles accurate --cells p019 --no-stock-cells plans 4 runs and no fast server run" || bad "plan with fewer profiles"
  o="$(bash "$MATRIX" --dry-run --stop-viz --stop-dp-server --restart-dp-server all 2>&1)"
  { has "$o" "the owner's Diffusion Planner server is down for about" && has "$o" "ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw"; } && ok "the plan states the planner downtime and its restart" || bad "plan: owner stacks"
  o="$(bash "$MATRIX" --dry-run --gpu-neg-control --cells p019 all 2>&1)"
  { has "$o" "NEGATIVE CONTROL (--gpu-neg-control, no chip)" && has "$o" "--backend tensorrt --stack patched --no-gpu"; } && ok "--gpu-neg-control adds the negative control to the plan (before the server, no chip)" || bad "plan: negative control"
  o="$(bash "$MATRIX" --dry-run --fast-repeats 2 all 2>&1)"
  has "$o" "exit 2 when a planned item (18 runs" && ok "--fast-repeats 2 plans 18 runs (the fast set doubled)" || bad "plan: fast repeats"
  o="$(bash "$MATRIX" --dry-run --fake-server stub --fake-port 20011 all 2>&1)"
  { hasnt "$o" "ttserve.sh start bevformer" && hasnt "$o" "ttserve.sh stop bevformer" && has "$o" "REHEARSAL server"; } && ok "a --fake-server plan contains no ttserve.sh command" || bad "fake-server plan"
  # the chain list and the pins
  local files; files="$(bash "$MATRIX" --print-files)"; local missing="" f
  for f in $files; do [ -e "$SD/../../$f" ] || missing="$missing $f"; done
  [ -z "$missing" ] && ok "--print-files lists $(wc -l <<<"$files") files and every one exists" || bad "--print-files: missing$missing"
  has "$files" "scripts/autoware/bevformer_debug_recorder.py" && has "$files" "overlay/patches/0005-bevformer-tt-backend.patch" && has "$files" "scripts/tt/ttserve.sh" && ok "the chain holds the recorder, patch 0005 and ttserve.sh" || bad "chain content"
  grep -q 'NEXT WAVE ADDS' "$MATRIX" && ok "the pin list says which files the next wave adds (report tool, criteria, comparison)" || bad "no NEXT WAVE note"
  # the deadline rule (read-only helper)
  local cj="$T/contract_p99.json"
  deadline() { python3 - "$cj" "$1" "$2" <<'PY'
import json, sys
json.dump({"idle_roundtrip": {"p99_ms": float(sys.argv[2])}, "transports": {"png1": {"client_ms": float(sys.argv[3])}}}, open(sys.argv[1], "w"))
PY
    shift 2; bash "$MATRIX" "$@" --decide-deadlines "$cj" | python3 -c 'import json, sys; d = json.load(sys.stdin); print(d["jpeg_timeout_ms"], d["lossless_timeout_ms"], ",".join(d["notes"]))'; }
  [ "$(deadline 100 500)" = "450 3000 " ] && ok "deadline rule: idle p99 100 ms, PNG 500 ms -> JPEG 450, lossless 3000 (starting points)" || bad "deadline 100/500: $(deadline 100 500)"
  [ "$(deadline 300 900)" = "450 4000 lossless_raised" ] && ok "deadline rule: p99 300 ms stays inside 450 (1.5 x = 450), slow PNG raises the lossless deadline to 4000" || bad "deadline 300/900: $(deadline 300 900)"
  [ "$(deadline 310 500)" = "450 3000 cap_binds" ] && ok "deadline rule: p99 310 ms -> the cap binds (1.5 x = 465 > 450), recorded" || bad "deadline 310/500: $(deadline 310 500)"
  [ "$(deadline 400 500 --jpeg-cap-ms 700)" = "600 3000 raised" ] && ok "deadline rule: with --jpeg-cap-ms 700 and p99 400 ms the JPEG deadline is raised to 600" || bad "deadline cap 700: $(deadline 400 500 --jpeg-cap-ms 700)"
  echo '{}' >"$cj"; o="$(bash "$MATRIX" --decide-deadlines "$cj")"
  { has "$o" '"jpeg_timeout_ms": 450' && has "$o" '"no_idle_p99"'; } && ok "deadline rule: a contract check without round trips keeps the start values and says so" || bad "deadline empty contract"
}

# the additive options of the replay scripts
run_replay_options() {
  local o rc bag="$T/bag"; mkdir -p "$bag" "$T/ws/install/autoware_tensorrt_bevformer"; : >"$bag/metadata.yaml"; echo "backend: tt" >"$T/tt.yaml"
  local MODEL_DIR="$AUTOWARE_DATA/ml_models/tensorrt_bevformer"
  if [ -f "$MODEL_DIR/bevformer_small.onnx" ]; then
    o="$("$SD/replay_bevformer.sh" "$bag" --backend tt --stack patched --ws "$T/ws" --param-file "$T/tt.yaml" --out "$T/o1" --dry-run 2>&1)"
    { hasnt "$o" "--record-debug" && hasnt "$o" "debug topics"; } && ok "replay_bevformer.sh dry-run WITHOUT --record-debug is unchanged (no option reaches the inside command)" || bad "default dry-run changed"
    o="$("$SD/replay_bevformer.sh" "$bag" --backend tt --stack patched --ws "$T/ws" --param-file "$T/tt.yaml" --out "$T/o2" --record-debug --dry-run 2>&1)"
    { has "$o" "--record-debug" && has "$o" "debug topics: recorded to debug.jsonl"; } && ok "replay_bevformer.sh --record-debug reaches the inside command" || bad "--record-debug not forwarded"
    o="$("$SD/replay_bevformer.sh" "$bag" --backend tensorrt --stack patched --ws "$T/ws" --precision fp32 --out "$T/o3" --record-debug --dry-run 2>&1)"; rc=$?
    { [ "$rc" = 2 ] && has "$o" "--record-debug needs --backend tt"; } && ok "replay_bevformer.sh refuses --record-debug with the tensorrt backend (exit 2)" || bad "record-debug with tensorrt (rc $rc)"
  else echo "SKIP the host dry-run checks of replay_bevformer.sh: no ONNX under $MODEL_DIR on this machine"; fi
  o="$(bash "$SD/replay_bevformer_inside.sh" --attempt-dir "$T/inside_out" --backend tensorrt --precision fp32 --record-debug 2>&1)"; rc=$?
  { [ "$rc" = 2 ] && has "$o" "--record-debug needs --backend tt" && [ ! -e "$T/inside_out" ]; } && ok "replay_bevformer_inside.sh refuses --record-debug without the tt backend (exit 2) before creating its output directory" || bad "inside record-debug refusal (rc $rc)"
  grep -q -- '--record-debug' "$SD/replay_bevformer_inside.sh" && grep -q 'stopbg dbg' "$SD/replay_bevformer_inside.sh" && ok "the inside script starts and stops the debug recorder" || bad "inside script: recorder start/stop missing"
  # write_meta, cut out of the REAL inside script and run on its own: the key `debug_topic_lines` exists only when the option was given
  awk '/^write_meta\(\) \{/ { p = 1 } p { print } p && /^}$/ { exit }' "$SD/replay_bevformer_inside.sh" >"$T/write_meta.fn"
  if [ -s "$T/write_meta.fn" ]; then
    local jo
    jo="$(bash -c 'OUT="$1"; mkdir -p "$OUT"; BACKEND=tt; PREC=fp16; THR=""; RATE=1.0; DELAY=3; EXPECT=15; NEG=0; READY_SEEN=1; READY_WALL=""; DBG_LINES="$2"; source "$3"; write_meta 16 15 0; cat "$OUT/replay_meta.json"' x "$T/meta_a" "" "$T/write_meta.fn" 2>&1)"
    { has "$jo" '"outputs_recorded": 15' && hasnt "$jo" "debug_topic_lines"; } && ok "replay_meta.json is unchanged without the option (no debug_topic_lines key)" || bad "meta without option: $jo"
    jo="$(bash -c 'OUT="$1"; mkdir -p "$OUT"; BACKEND=tt; PREC=fp16; THR=""; RATE=1.0; DELAY=3; EXPECT=15; NEG=0; READY_SEEN=1; READY_WALL=""; DBG_LINES="$2"; source "$3"; write_meta 16 15 0; cat "$OUT/replay_meta.json"' x "$T/meta_b" "60" "$T/write_meta.fn" 2>&1)"
    has "$jo" '"debug_topic_lines": 60' && ok "replay_meta.json carries debug_topic_lines when the debug recorder ran" || bad "meta with option: $jo"
  else bad "write_meta could not be cut out of the inside script"; fi
  bash "$SD/replay_bevformer_test.sh" >"$T/replay_test.out" 2>&1 && ok "the trt-front tests of the replay scripts still pass after the additive change ($(tail -n 1 "$T/replay_test.out"))" || bad "replay_bevformer_test.sh fails after the change: $(tail -n 3 "$T/replay_test.out" | tr '\n' ' ')"
  check "test_make_tt_bevformer_param.py still passes" bash -c "cd /tmp && python3 '$SD/test_make_tt_bevformer_param.py'"
}

# ------------------------------------------------------------------------------------------------------------------ flow (docker, dummies, fake ttserve)
mk_fakes() {   # the fake ttserve.sh, the stand-ins for the replay script and the contract check, and the signal helper: written as files (quoted heredocs: nothing is expanded here)
  cat >"$T/fake_ttserve.sh" <<'EOF_TTSERVE'
#!/usr/bin/env bash
# a FAKE ttserve.sh for testing the control flow of the measurement session (TTAW_P3D_TTSERVE): it logs every call to $FAKE_LOG and touches NOTHING of the chip. It refuses every model but bevformer and
# diffusion-planner. Behaviour by environment: FAKE_START_SLEEP / _RC, FAKE_STOP_RC, FAKE_STOP_OUT (a line into the stop log), FAKE_STOP_REMOVE (remove the dummy server even when the stop fails),
# FAKE_START_CREATE=<name> (start a DUMMY server container at `start bevformer`, removed at `stop bevformer`), FAKE_STUB_SERVER=<name> + FAKE_STUB_PORT (start the REAL server application with its stand-in
# model in a container without a device, for the rehearsal), FAKE_PLANNER_STOP_DOCKER / FAKE_PLANNER_START_DOCKER (stop / start the DUMMY planner), FAKE_PLANNER_STOP_RC / _OUT, FAKE_PLANNER_START_SLEEP / _RC,
# FAKE_IGNORE_TERM=1, FAKE_PREFLIGHT_RC, FAKE_SMOKE_RC, FAKE_STOP_FAIL_ONCE=<flag file> (the first stop fails and leaves the dummy server, the next ones work).
echo "$(date +%s.%N) CALL $*" >>"$FAKE_LOG"
sub="${1:-}"; model="${2:-}"; prof="${3:-}"
case "$model" in bevformer|diffusion-planner) ;; *) echo "fake ttserve: refuses model $model" >&2; exit 9 ;; esac
case "$sub:$model" in
  start:bevformer)
    echo "$(date +%s.%N) ENV TTSERVE_BOOT_TIMEOUT=${TTSERVE_BOOT_TIMEOUT:-unset}" >>"$FAKE_LOG"
    [ "${FAKE_IGNORE_TERM:-0}" != 1 ] || trap "" TERM
    if [ -n "${FAKE_START_CREATE:-}" ]; then source "$FAKE_ENV_SH" >/dev/null 2>&1; docker run -d --name "$FAKE_START_CREATE" ubuntu:22.04 sleep 600 >/dev/null 2>&1; fi
    if [ -n "${FAKE_STUB_SERVER:-}" ]; then
      source "$FAKE_ENV_SH" >/dev/null 2>&1
      rec="$FAKE_STUB_RECORD/$prof/stub_record"; mkdir -p "$rec"
      docker rm -f "$FAKE_STUB_SERVER" >/dev/null 2>&1
      docker run -d --name "$FAKE_STUB_SERVER" --network ttaw -p "127.0.0.1:$FAKE_STUB_PORT:20000" --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v "$FAKE_SCRIPTS:/ttaw_scripts:ro" -v "$rec:/ttaw_record" \
        "$FAKE_TT_IMAGE" /ttaw_scripts/bevformer_stub_server.py --port 20000 --delay-ms 35 --first-delay-ms 300 --record /ttaw_record >/dev/null || exit 1
      for i in $(seq 1 240); do h="$(curl -s -m 2 "http://127.0.0.1:$FAKE_STUB_PORT/health" 2>/dev/null)"; case "$h" in *'"ok"'*) break ;; esac; sleep 0.5; done
    fi
    sleep "${FAKE_START_SLEEP:-0}"; exit "${FAKE_START_RC:-0}" ;;
  stop:bevformer)
    [ -z "${FAKE_STOP_OUT:-}" ] || echo "$FAKE_STOP_OUT"
    if [ -n "${FAKE_STOP_FAIL_ONCE:-}" ] && [ ! -e "$FAKE_STOP_FAIL_ONCE" ]; then : >"$FAKE_STOP_FAIL_ONCE"; exit 1; fi
    rc="${FAKE_STOP_RC:-0}"
    if [ "$rc" = 0 ] || [ "${FAKE_STOP_REMOVE:-0}" = 1 ]; then
      source "$FAKE_ENV_SH" >/dev/null 2>&1
      [ -z "${FAKE_START_CREATE:-}" ] || docker rm -f "$FAKE_START_CREATE" >/dev/null 2>&1
      [ -z "${FAKE_STUB_SERVER:-}" ] || docker rm -f "$FAKE_STUB_SERVER" >/dev/null 2>&1
    fi
    exit "$rc" ;;
  status:bevformer) echo "fake status of $prof"; exit 0 ;;
  smoke:bevformer) exit "${FAKE_SMOKE_RC:-0}" ;;
  preflight:bevformer) echo "fake preflight"; exit "${FAKE_PREFLIGHT_RC:-0}" ;;
  stop:diffusion-planner)
    [ -z "${FAKE_PLANNER_STOP_DOCKER:-}" ] || { source "$FAKE_ENV_SH" >/dev/null 2>&1; docker stop -t 1 "$FAKE_PLANNER_STOP_DOCKER" >/dev/null 2>&1; }
    [ -z "${FAKE_PLANNER_STOP_OUT:-}" ] || echo "$FAKE_PLANNER_STOP_OUT"; exit "${FAKE_PLANNER_STOP_RC:-0}" ;;
  start:diffusion-planner)
    echo "$(date +%s.%N) BEGIN start diffusion-planner" >>"$FAKE_LOG"; sleep "${FAKE_PLANNER_START_SLEEP:-0}"
    [ -z "${FAKE_PLANNER_START_DOCKER:-}" ] || { source "$FAKE_ENV_SH" >/dev/null 2>&1; docker start "$FAKE_PLANNER_START_DOCKER" >/dev/null 2>&1; }
    echo "$(date +%s.%N) END start diffusion-planner" >>"$FAKE_LOG"; exit "${FAKE_PLANNER_START_RC:-0}" ;;
  *) exit 0 ;;
esac
EOF_TTSERVE
  cat >"$T/fake_replay.sh" <<'EOF_REPLAY'
#!/usr/bin/env bash
# a stand-in for replay_bevformer.sh (TTAW_P3D_REPLAY_SH): writes what the matrix and the GPU-hidden scan read, without any container. Environment: FAKE_REPLAY_RC, FAKE_REPLAY_SLEEP, FAKE_REPLAY_FAIL_ONCE=<flag
# file> (first call: exit 3, no meta), FAKE_REPLAY_READY (0 | 1, default 1), FAKE_REPLAY_NVIDIA=1, FAKE_REPLAY_GPUPID=1.
out=""; args="$*"; while [ $# -gt 0 ]; do case "$1" in --out) out="$2"; shift 2 ;; *) shift ;; esac; done
echo "$(date +%s.%N) REPLAY $(basename "$out") $args" >>"$FAKE_REPLAY_LOG"
[ -z "${FAKE_REPLAY_SLEEP:-}" ] || sleep "$FAKE_REPLAY_SLEEP"
if [ -n "${FAKE_REPLAY_FAIL_ONCE:-}" ] && [ ! -e "$FAKE_REPLAY_FAIL_ONCE" ]; then : >"$FAKE_REPLAY_FAIL_ONCE"; exit 3; fi
mkdir -p "$out/replay_bag"
ready=true; [ "${FAKE_REPLAY_READY:-1}" = 1 ] || ready=false
echo "{\"backend\": \"tt\", \"outputs_recorded\": 15, \"ready_line_seen\": $ready}" >"$out/replay_meta.json"
nv=""; [ "${FAKE_REPLAY_NVIDIA:-0}" != 1 ] || nv="/dev/nvidia0"
printf 'backend: tt\nnvidia device nodes in the container: [%s]\nCUDA_VISIBLE_DEVICES: []\n' "$nv" >"$out/env_check.txt"
echo "[INFO] bevformer tt: ready" >"$out/node.log"
if [ "${FAKE_REPLAY_GPUPID:-0}" = 1 ]; then echo "1 apps: 4242, python, 300 MiB; | container_pids: 10 4242 11" >"$out/gpu_apps_host.txt"; else echo "1 apps: none | container_pids: 10 11" >"$out/gpu_apps_host.txt"; fi
echo "{}" >"$out/bboxes.jsonl"; echo "{}" >"$out/debug.jsonl"
exit "${FAKE_REPLAY_RC:-0}"
EOF_REPLAY
  cat >"$T/fake_contract.sh" <<'EOF_CONTRACT'
#!/usr/bin/env bash
# a stand-in for bevformer_contract_check.sh (TTAW_P3D_CONTRACT_SH): writes contract.json with the idle round trip p99 FAKE_P99 (default 120 ms) and the PNG round trip FAKE_PNG (default 400 ms).
# Exit code FAKE_CONTRACT_RC (accurate) or FAKE_CONTRACT_RC_FAST (the --out path contains /fast/).
out=""; args="$*"; while [ $# -gt 0 ]; do case "$1" in --out) out="$2"; shift 2 ;; *) shift ;; esac; done
echo "$(date +%s.%N) CONTRACT $args" >>"$FAKE_REPLAY_LOG"
mkdir -p "$out"
python3 -c 'import json, sys; rows = {"numeric": [{"status": "FAIL", "check": "C3 against the stored fp32 reference (the package gates)", "detail": ""}], "other": [{"status": "FAIL", "check": "C6 the 400 contract", "detail": ""}], "both": [{"status": "FAIL", "check": "C3 against the stored fp32 reference (x)", "detail": ""}, {"status": "FAIL", "check": "C5 streams", "detail": ""}]}.get(sys.argv[4], []); json.dump({"idle_roundtrip": {"p99_ms": float(sys.argv[1])}, "transports": {"png1": {"client_ms": float(sys.argv[2])}}, "checks": rows}, open(sys.argv[3] + "/contract.json", "w"))' "${FAKE_P99:-120}" "${FAKE_PNG:-400}" "$out" "${FAKE_CONTRACT_FAILS:-none}"
case "$out" in */fast/*) exit "${FAKE_CONTRACT_RC_FAST:-0}" ;; *) exit "${FAKE_CONTRACT_RC:-0}" ;; esac
EOF_CONTRACT
  cat >"$T/sigtest.py" <<'EOF_SIG'
import os, signal, subprocess, sys, time
# sigtest.py --log FILE [--wait TEXT --sig NAME]... [--close-stdout] -- CMD...   starts CMD in its own session, sends each signal to the process group once TEXT is in FILE, prints the exit code
a = sys.argv[1:]; log = a[a.index("--log") + 1]; steps = []
i = 0
while i < len(a) and a[i] != "--":
    if a[i] == "--wait":
        steps.append([a[i + 1], None]); i += 2
    elif a[i] == "--sig":
        steps[-1][1] = a[i + 1]; i += 2
    else:
        i += 1
close = "--close-stdout" in a
cmd = a[a.index("--") + 1:]
def _defaults():   # a test script started with nohup or in the background passes SIGHUP / SIGINT as ignored, and a script cannot trap a signal that was ignored on entry: restore the defaults in the child
    for n in ("SIGHUP", "SIGINT", "SIGTERM", "SIGQUIT"):
        signal.signal(getattr(signal, n), signal.SIG_DFL)
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, preexec_fn=_defaults)
try:
    for text, sig in steps:
        t0 = time.time()
        while time.time() - t0 < 180:
            try:
                if text in open(log).read():
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            print("TIMEOUT waiting for", text); os.killpg(p.pid, signal.SIGKILL); p.wait(); sys.exit(99)
        if close:
            p.stdout.close(); close = False; time.sleep(1)
        os.killpg(p.pid, getattr(signal, "SIG" + sig))
    rc = p.wait(timeout=240)
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
print(rc)
EOF_SIG
  chmod +x "$T/fake_ttserve.sh" "$T/fake_replay.sh" "$T/fake_contract.sh"
  FAKE_LOG="$T/calls.log"; FAKE_REPLAY_LOG="$T/replays.log"
}
fresh() { : >"$FAKE_LOG"; : >"$FAKE_REPLAY_LOG"; rm_dummies; rm -f "$T/fail_once" "$T/stop_once"; }
dummy() { dk run -d --name "$1" ubuntu:22.04 sleep 600 >/dev/null 2>&1 || bad "could not start the dummy container $1"; }
# one matrix invocation: flow SESSION [env assignments as NAME=VALUE before --] -- [matrix options]
flowenv() {   # prints the environment of a flow run
  echo "TTAW_P3D_TTSERVE=$T/fake_ttserve.sh TTAW_P3D_HOST_URL=http://127.0.0.1:29999 TTAW_P3D_CONTRACT_KIND=stub TTAW_P3D_PLANNER_CTR=$PLANNER TTAW_P3D_SERVER_CTR=$SERVER TTAW_P3D_REPLAY_SH=$T/fake_replay.sh TTAW_P3D_CONTRACT_SH=$T/fake_contract.sh FAKE_LOG=$FAKE_LOG FAKE_REPLAY_LOG=$FAKE_REPLAY_LOG FAKE_ENV_SH=$SD/../env.sh FAKE_START_CREATE=$SERVER FAKE_PLANNER_STOP_DOCKER=$PLANNER FAKE_PLANNER_START_DOCKER=$PLANNER"
}
flow() {   # flow SESSION ENV... -- OPTIONS...   (runs the matrix to its end; stdout and stderr to $T/<session>.console; sets FRC)
  local sess="$1"; shift; local envs=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  SESSIONS+=("$sess")
  # shellcheck disable=SC2046
  env -u TTAW_P3D_VIZ_CTR -u TTAW_P3D_HOLDER_RE $(flowenv) "${envs[@]}" bash "$MATRIX" --session "$sess" --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server --settle 0 --lossless-settle 0 --jpeg-settle 0 "$@" replay >"$T/$sess.console" 2>&1
  FRC=$?
}
slog() { cat "$TTAW_HOME/logs/phase3d/$1/orchestrator.log" 2>/dev/null; }
calls() { cat "$FAKE_LOG"; }
nlines() { grep -c "$2" <<<"$1" || true; }
order_ok() {   # order_ok TEXT-A TEXT-B ... : the texts appear in the call log in this order
  python3 - "$FAKE_LOG" "$@" <<'PY'
import sys
t = open(sys.argv[1]).read(); pos = 0
for x in sys.argv[2:]:
    i = t.find(x, pos)
    if i < 0:
        sys.exit(1)
    pos = i + len(x)
PY
}
runs_of() { python3 -c 'import json, sys; print(" ".join("%s:%s:%s" % (r["id"], r["status"], r["attempt"]) for r in map(json.loads, open(sys.argv[1]))))' "$TTAW_HOME/logs/phase3d/$1/runs.jsonl"; }
running_ctr() { [ "$(dk inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }
run_flow() {
  mk_fakes
  local o rc s
  # ---- 1. the success path: two server runs, every run, the owner's stacks back
  fresh; dummy "$PLANNER"; dummy "$VIZ"
  flow p3dt_ok TTAW_P3D_VIZ_CTR=$VIZ -- --stop-viz
  s=p3dt_ok; o="$(calls)"
  [ "$FRC" = 0 ] && ok "success path: exit 0 ($(runs_of $s | wc -w) runs)" || bad "success path: exit $FRC: $(tail -n 5 "$T/$s.console")"
  order_ok "CALL stop diffusion-planner" "CALL start bevformer accurate --wait 1800 --attach-net ttaw" "CALL status bevformer accurate" "CALL smoke bevformer accurate -n 1" "CALL stop bevformer accurate" "CALL start bevformer fast --wait 1800 --attach-net ttaw" "CALL smoke bevformer fast -n 1" "CALL stop bevformer fast" "CALL start diffusion-planner --wait 1500 --attach-net ttaw" && ok "ttserve.sh calls in order: planner stopped, accurate start / status / smoke / stop, fast start / smoke / stop, planner restarted" || bad "call order: $o"
  [ "$(nlines "$o" 'CALL start bevformer')" = 2 ] && [ "$(nlines "$o" 'CALL stop bevformer')" = 2 ] && ok "exactly one server start and one stop per profile (never a second start without a stop)" || bad "start/stop counts: $o"
  [ "$(nlines "$o" 'ENV TTSERVE_BOOT_TIMEOUT=1800')" = 2 ] && ok "ttserve.sh start gets TTSERVE_BOOT_TIMEOUT=1800 (its own boot bound follows --server-wait: the default 1500 s would end a slow cold boot early)" || bad "TTSERVE_BOOT_TIMEOUT: $o"
  hasnt "$o" "flock" && ok "ttserve.sh is never wrapped in flock" || bad "flock in calls"
  [ "$(runs_of $s | wc -w)" = 7 ] && ! runs_of $s | grep -qE ':(infra_failed|bad_result|interrupted):' && ok "seven runs, all ok on attempt 1 (accurate 4 gated + 1 stock-timing, fast 2)" || bad "runs: $(runs_of $s)"
  running_ctr "$PLANNER" && ok "the (dummy) planner server is running again at the end" || bad "the dummy planner is not running"
  running_ctr "$VIZ" && bad "the dummy RViz container is still running after --stop-viz" || ok "--stop-viz stopped the (dummy) RViz container and the script does not restart it"
  has "$(slog $s | tail -n 4)" "OWNER ACTION NEEDED: the RViz container $VIZ was stopped" && ok "the last log lines tell the owner what is left to do for RViz" || bad "no RViz note at the end: $(slog $s | tail -n 4)"
  [ -s "$TTAW_HOME/logs/phase3d/$s/owner_stopped.txt" ] && ok "owner_stopped.txt records what was stopped" || bad "owner_stopped.txt missing"
  local sd="$TTAW_HOME/logs/phase3d/$s"
  [ -f "$sd/contract/accurate/contract.json" ] && [ -f "$sd/contract/fast/contract.json" ] && ok "one contract check per profile, kept under contract/<profile>/" || bad "contract files"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert set(d) == {"accurate", "fast"} and d["accurate"]["jpeg_timeout_ms"] == 450 and d["accurate"]["lossless_timeout_ms"] == 3000' "$sd/contract/deadline_decision.json" && ok "contract/deadline_decision.json holds one decision per profile (450 / 3000 for the fake p99 of 120 ms)" || bad "deadline_decision.json"
  [ -f "$sd/params/accurate__lossless_front_stamp_p1_3000.yaml" ] && [ -f "$sd/params/accurate__jpeg_front_stamp_p0_450.yaml" ] && [ -f "$sd/params/accurate__jpeg_now_p0_450.yaml" ] && [ -f "$sd/params/fast__lossless_front_stamp_p0_3000.yaml" ] && ok "parameter files keyed by profile, pass, timing source, parity and deadline" || bad "param file names: $(ls "$sd/params")"
  grep -q 'ref_time_source: front_stamp' "$sd/params/accurate__jpeg_front_stamp_p0_450.yaml" && grep -q 'ref_time_source: now' "$sd/params/accurate__jpeg_now_p0_450.yaml" && ok "gated cells run with ref_time_source front_stamp, the stock-timing cell with now" || bad "ref_time_source in the parameter files"
  grep -q 'image_format: png' "$sd/params/accurate__lossless_front_stamp_p1_3000.yaml" && grep -q 'png_compression: 1' "$sd/params/accurate__lossless_front_stamp_p1_3000.yaml" && grep -q 'parity_dump_dir: /ttaw_out/parity' "$sd/params/accurate__lossless_front_stamp_p1_3000.yaml" && ok "the lossless cell: PNG level 1 and the parity dump on" || bad "lossless param file"
  grep -q 'parity_dump_dir' "$sd/params/accurate__jpeg_front_stamp_p0_450.yaml" && bad "the JPEG pass has the parity dump on" || ok "the JPEG pass has no parity dump (a parity pass is not a rate pass)"
  grep -q 'server_url: http://p3dtest-server:20000' "$sd/params/accurate__jpeg_front_stamp_p0_450.yaml" && ok "the parameter file carries the server URL of the profile (here the dummy)" || bad "server_url in the parameter file"
  local rl; rl="$(cat "$FAKE_REPLAY_LOG")"
  [ "$(nlines "$rl" 'REPLAY')" -ge 7 ] && has "$rl" "--record-debug" && has "$rl" "--ws-install-ro" && has "$rl" "--backend tt --stack patched" && ok "every replay is started with --record-debug and --ws-install-ro on the patched stack" || bad "replay args"
  has "$rl" "--rate 0.2" && has "$rl" "--rate 1.0" && ok "lossless runs at rate 0.2, JPEG runs at 1.0" || bad "replay rates"
  [ -f "$sd/replay/p019__tt_jpeg_1/matrix_cell.json" ] && [ -f "$sd/replay/p019__tt_lossless_2/server_access.log" ] && ok "every cell has matrix_cell.json and server_access.log" || bad "cell files"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["profile"] == "accurate" and d["pass"] == "lossless" and d["gated"] and d["parity_dump"] and d["ref_time_source"] == "front_stamp" and d["timeout_ms"] == 3000 and d["server_container"] == sys.argv[2]' "$sd/replay/p019__tt_lossless_1/matrix_cell.json" "$SERVER" && ok "matrix_cell.json states profile, pass, gating, timing source, deadline and the server container" || bad "matrix_cell.json content"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["verdict"] == "PASS" and d["n_runs"] == 7' "$sd/gpu_hidden/summary.json" && ok "gpu_hidden/summary.json: PASS over 7 TT runs" || bad "gpu_hidden summary: $(cat "$sd/gpu_hidden/summary.json" 2>&1 | head -c 300)"
  [ "$(grep -c '^start profile=' "$sd/server/boot.txt")" = 2 ] && [ "$(grep -c '^stop profile=' "$sd/server/boot.txt")" = 2 ] && ok "server/boot.txt has the start and the stop of both profiles" || bad "boot.txt: $(cat "$sd/server/boot.txt")"
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); assert len(m["runs"]) == 7 and m["profiles"] == ["accurate", "fast"] and m["runs"][0]["profile"] == "accurate"' "$sd/manifest.json" && ok "manifest.json lists the runs with their profile and the settings" || bad "manifest.json"
  has "$(cat "$sd/deviations.txt")" "--stop-viz given" && has "$(cat "$sd/deviations.txt")" "[numeric] TEST HOOK" && ok "deviations.txt records the stops and the test hook (a numeric deviation: not a TT result)" || bad "deviations: $(cat "$sd/deviations.txt")"
  [ -f "$sd/env/host.txt" ] && [ -f "$sd/commands.txt" ] && [ -f "$sd/settings.json" ] && ok "env/host.txt, commands.txt and settings.json exist" || bad "session files"

  # ---- 2. refusals before anything of the owner's is touched
  fresh; dummy "$PLANNER"; dummy "$SERVER"
  flow p3dt_srvexists -- ; o="$(calls)"
  { [ "$FRC" = 4 ] && [ -z "${o//[[:space:]]/}" ] && has "$(slog p3dt_srvexists)" "GATE: a bevformer server container exists already"; } && ok "a server container that exists already: exit 4, nothing called, it is never stopped" || bad "pre-existing server (rc $FRC): $o"
  running_ctr "$PLANNER" && ok "the planner was not touched" || bad "the planner was stopped"
  fresh; dummy "$PLANNER"; dummy "$OTHER"
  flow p3dt_holder TTAW_P3D_HOLDER_RE="^$OTHER\$" -- ; o="$(calls)"
  { [ "$FRC" = 4 ] && [ -z "${o//[[:space:]]/}" ] && has "$(slog p3dt_holder)" "another container holds or may hold the chip: $OTHER"; } && ok "another chip holder: exit 4, nothing called (not explained away as the planner)" || bad "other holder (rc $FRC): $o"
  fresh; dummy "$PLANNER"; dk run -d --name "$PFX-replay" ubuntu:22.04 sleep 600 >/dev/null 2>&1
  flow p3dt_replayblock -- ; o="$(calls)"
  { [ "$FRC" = 4 ] && [ -z "${o//[[:space:]]/}" ] && has "$(slog p3dt_replayblock)" "would refuse every run"; } && ok "a stale replay container of the prefix: exit 4 before the planner is stopped" || bad "replay blocker (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  SESSIONS+=(p3dt_otherstack2)
  env $(flowenv) bash "$MATRIX" --session p3dt_otherstack2 --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --cells p019 --stop-dp-server --restart-dp-server replay >"$T/p3dt_otherstack2.console" 2>&1; rc=$?
  if [ -n "$(dk ps --format '{{.Names}}' | grep -E '^ttaw-aw-' || true)" ]; then
    { [ "$rc" = 4 ] && [ -z "$(tr -d '[:space:]' <"$FAKE_LOG")" ] && has "$(slog p3dt_otherstack2)" "would refuse every run"; } && ok "another ttaw-aw-* stack (the owner's RViz) without --allow-other-stacks: exit 4, nothing called" || bad "other stack (rc $rc)"
  else echo "SKIP the other-stack refusal: no ttaw-aw-* container is running"; fi

  # ---- 3. the contract check fails: server run stopped, server stopped, planner back, exit 7 (a second profile's failure keeps the first one's results)
  fresh; dummy "$PLANNER"
  flow p3dt_cc1 FAKE_CONTRACT_RC=1 -- ; o="$(calls)"; rl="$(cat "$FAKE_REPLAY_LOG")"
  { [ "$FRC" = 7 ] && hasnt "$rl" "REPLAY" && order_ok "CALL start bevformer accurate" "CALL stop bevformer accurate" "CALL start diffusion-planner" && hasnt "$o" "start bevformer fast"; } && ok "contract check FAIL (accurate): exit 7, no replay, server stopped, no fast server run, planner restarted" || bad "contract failure (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_cc2 FAKE_CONTRACT_RC_FAST=1 -- ; o="$(calls)"
  { [ "$FRC" = 7 ] && [ "$(runs_of p3dt_cc2 | wc -w)" = 5 ] && order_ok "CALL stop bevformer accurate" "CALL start bevformer fast" "CALL stop bevformer fast" "CALL start diffusion-planner"; } && ok "contract check FAIL (fast): exit 7, the five accurate runs keep their results, the fast server is stopped, planner restarted" || bad "fast contract failure (rc $FRC): $(runs_of p3dt_cc2) $o"

  fresh; dummy "$PLANNER"
  flow p3dt_ccnum2 FAKE_CONTRACT_RC=0 FAKE_CONTRACT_RC_FAST=1 FAKE_CONTRACT_FAILS=numeric -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && has "$(slog p3dt_ccnum2)" "failed ONLY on its C3 numeric gate" && [ "$(runs_of p3dt_ccnum2 | wc -w)" = 7 ]; } && ok "the FAST profile's contract check failing only on the C3 numeric gate does not cost the fast server run (all 7 runs, recorded as a deviation)" || bad "fast numeric-only contract failure (rc $FRC): $(runs_of p3dt_ccnum2)"
  fresh; dummy "$PLANNER"
  flow p3dt_ccoth FAKE_CONTRACT_RC=0 FAKE_CONTRACT_RC_FAST=1 FAKE_CONTRACT_FAILS=both -- ; o="$(calls)"
  { [ "$FRC" = 7 ] && [ "$(runs_of p3dt_ccoth | wc -w)" = 5 ]; } && ok "the fast profile's contract check failing on anything besides C3 still stops the fast server run (exit 7)" || bad "fast contract failure besides C3 (rc $FRC): $(runs_of p3dt_ccoth)"
  fresh; dummy "$PLANNER"
  flow p3dt_ccaccnum FAKE_CONTRACT_RC=1 FAKE_CONTRACT_FAILS=numeric -- ; o="$(calls)"
  { [ "$FRC" = 7 ] && hasnt "$(cat "$FAKE_REPLAY_LOG")" "REPLAY"; } && ok "the accurate profile (the gating one) never gets that exception: a C3 numeric FAIL stops its server run (exit 7)" || bad "accurate numeric contract failure (rc $FRC)"

  fresh; dummy "$PLANNER"
  flow p3dt_attach FAKE_START_RC=4 -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && has "$(slog p3dt_attach)" "READY but the network attach failed (exit 4)" && [ "$(runs_of p3dt_attach | wc -w)" = 7 ]; } && ok "ttserve.sh start exit 4 (READY, network attach failed): attached by hand, the session goes on" || bad "start exit 4 (rc $FRC): $(slog p3dt_attach | tail -n 3)"
  fresh; dummy "$PLANNER"
  flow p3dt_startfail FAKE_START_RC=1 -- ; o="$(calls)"
  { [ "$FRC" = 4 ] && order_ok "CALL start bevformer accurate" "CALL stop bevformer accurate" "END start diffusion-planner"; } && ok "ttserve.sh start fails: exit 4, the server (if any) is stopped, planner restarted" || bad "start failure (rc $FRC): $o"

  # ---- 4. exit 8 and 9, the stop judged by the container, the planner stop
  fresh; dummy "$PLANNER"
  flow p3dt_stopfail FAKE_STOP_RC=1 -- ; o="$(calls)"
  { [ "$FRC" = 8 ] && [ "$(nlines "$o" 'CALL stop bevformer')" -ge 2 ] && hasnt "$o" "CALL start diffusion-planner" && has "$(slog p3dt_stopfail)" "THE CHIP MAY STILL BE HELD"; } && ok "ttserve.sh stop fails and the container stays: exit 8, tried twice, the planner is NOT restarted, the log says so" || bad "failed stop (rc $FRC): $o"
  has "$(slog p3dt_stopfail | tail -n 3)" "OWNER ACTION NEEDED: the Diffusion Planner server is DOWN and the bevformer server may still hold the chip" && ok "the LAST log lines carry the manual commands (stop the server, then the planner)" || bad "final notes: $(slog p3dt_stopfail | tail -n 3)"
  dk rm -f "$SERVER" >/dev/null 2>&1
  fresh; dummy "$PLANNER"
  flow p3dt_stopcosm FAKE_STOP_RC=1 FAKE_STOP_REMOVE=1 -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && order_ok "CALL stop bevformer accurate" "CALL start bevformer fast" "CALL start diffusion-planner" && has "$(slog p3dt_stopcosm)" "the chip is released"; } && ok "a cosmetic stop failure with the container gone: judged released, both profiles run, planner restarted (exit 0)" || bad "cosmetic stop failure (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_stop2 FAKE_STOP_FAIL_ONCE="$T/stop_once" -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && [ "$(nlines "$o" 'CALL stop bevformer accurate')" = 2 ] && order_ok "CALL stop bevformer accurate" "CALL stop bevformer accurate" "CALL start bevformer fast" "CALL start diffusion-planner" && has "$(cat "$TTAW_HOME/logs/phase3d/p3dt_stop2/deviations.txt")" "failed once and succeeded at the second try"; } && ok "a failed first stop and a successful second try: the second profile still runs, exit 0, the deviation is recorded" || bad "second try of the stop (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_pfail FAKE_PLANNER_START_RC=1 -- ; o="$(calls)"
  { [ "$FRC" = 9 ] && has "$(slog p3dt_pfail | tail -n 1 | head -n 1)" "" && has "$(slog p3dt_pfail | tail -n 2)" "OWNER ACTION NEEDED: the Diffusion Planner server was NOT restored" && has "$(slog p3dt_pfail | tail -n 2)" "$REPO/scripts/tt/ttserve.sh start diffusion-planner"; } && ok "everything else went well but the planner restart failed: exit 9 and the manual command is printed last" || bad "planner restart failure (rc $FRC): $(slog p3dt_pfail | tail -n 3)"
  fresh; dummy "$PLANNER"
  flow p3dt_pstopcosm FAKE_PLANNER_STOP_RC=1 -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && has "$(slog p3dt_pstopcosm)" "the session goes on"; } && ok "a cosmetic failure of the planner stop (container stopped, no fuser / flock failure) does not abort the session" || bad "cosmetic planner stop (rc $FRC)"
  fresh; dummy "$PLANNER"
  flow p3dt_pstopfuser FAKE_PLANNER_STOP_RC=1 "FAKE_PLANNER_STOP_OUT=  [FAIL] fuser        in use: x" -- ; o="$(calls)"
  { [ "$FRC" = 4 ] && hasnt "$o" "CALL start bevformer" && has "$o" "CALL start diffusion-planner"; } && ok "a planner stop whose log says the chip is in use: exit 4, no bevformer start, planner restarted" || bad "planner stop with fuser failure (rc $FRC): $o"
  fresh
  flow p3dt_pdown -- ; o="$(calls)"
  { [ "$FRC" = 0 ] && hasnt "$o" "diffusion-planner" && has "$(slog p3dt_pdown)" "this session will NOT start it afterwards"; } && ok "a planner that is down at the start is reported and never started or stopped" || bad "planner down at start (rc $FRC): $o"

  # ---- 5. interrupts: the chip is released and the planner restarted on every path
  fresh; dummy "$PLANNER"; SESSIONS+=(p3dt_int)
  rc="$(env $(flowenv) FAKE_START_SLEEP=120 FAKE_PLANNER_START_SLEEP=6 python3 "$T/sigtest.py" --log "$FAKE_LOG" --wait "CALL start bevformer" --sig INT --wait "BEGIN start diffusion-planner" --sig INT -- bash "$MATRIX" --session p3dt_int --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server replay | tail -n 1)"
  o="$(calls)"
  { [ "$rc" = 130 ] && order_ok "CALL start bevformer accurate" "CALL stop bevformer accurate" "END start diffusion-planner" && has "$(slog p3dt_int)" "signal ignored"; } && ok "SIGINT during the boot: exit 130, the server stopped, a SECOND SIGINT does not cut the planner restart" || bad "interrupt during the boot (rc $rc): $o"
  fresh; dummy "$PLANNER"; SESSIONS+=(p3dt_term)
  rc="$(env $(flowenv) FAKE_REPLAY_SLEEP=120 python3 "$T/sigtest.py" --log "$FAKE_REPLAY_LOG" --wait "REPLAY p019__tt_lossless_1" --sig TERM -- bash "$MATRIX" --session p3dt_term --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server replay | tail -n 1)"
  o="$(calls)"
  { [ "$rc" = 143 ] && order_ok "CALL stop bevformer accurate" "END start diffusion-planner" && [ "$(runs_of p3dt_term)" = "p019.tt_lossless_1:interrupted:1" ]; } && ok "SIGTERM during a cell: exit 143, the run is recorded as interrupted, the server stopped and the planner restarted" || bad "SIGTERM in a cell (rc $rc): $(runs_of p3dt_term) $o"
  fresh; dummy "$PLANNER"; SESSIONS+=(p3dt_hup)
  rc="$(env $(flowenv) FAKE_START_SLEEP=120 python3 "$T/sigtest.py" --log "$FAKE_LOG" --wait "CALL start bevformer" --sig HUP -- bash "$MATRIX" --session p3dt_hup --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server replay | tail -n 1)"
  { [ "$rc" = 129 ] && order_ok "CALL stop bevformer accurate" "END start diffusion-planner"; } && ok "SIGHUP (a closed terminal): exit 129, server stopped, planner restarted" || bad "SIGHUP (rc $rc): $(calls)"
  fresh; dummy "$PLANNER"; SESSIONS+=(p3dt_pipe)
  rc="$(env $(flowenv) FAKE_START_SLEEP=120 python3 "$T/sigtest.py" --log "$FAKE_LOG" --close-stdout --wait "CALL start bevformer" --sig INT -- bash "$MATRIX" --session p3dt_pipe --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server replay | tail -n 1)"
  { [ "$rc" = 130 ] && order_ok "CALL stop bevformer accurate" "END start diffusion-planner"; } && ok "the console reader goes away (a closed pipe), then SIGINT: exit 130 by the script's own exit (not SIGPIPE), server stopped, planner restarted" || bad "closed console (rc $rc): $(calls)"
  fresh; dummy "$PLANNER"; SESSIONS+=(p3dt_stubborn)
  local t0 t1; t0="$(date +%s)"
  rc="$(env $(flowenv) FAKE_START_SLEEP=90 FAKE_IGNORE_TERM=1 python3 "$T/sigtest.py" --log "$FAKE_LOG" --wait "CALL start bevformer" --sig INT -- bash "$MATRIX" --session p3dt_stubborn --name-prefix "$PFX" --no-preflight --load-wait 0 --accept-load --allow-other-stacks --cells p019 --stop-dp-server --restart-dp-server replay | tail -n 1)"
  t1="$(date +%s)"
  { [ "$rc" = 130 ] && [ $((t1 - t0)) -lt 70 ] && has "$(slog p3dt_stubborn)" "ignored TERM for 10 s: KILL" && order_ok "END start diffusion-planner"; } && ok "a child that ignores TERM is killed after 10 s and does not hold the chip release back" || bad "stubborn child (rc $rc, $((t1 - t0)) s)"

  # ---- 6. resume, retry, rerun, bad results, deviations, the GPU-hidden scan
  fresh; dummy "$PLANNER"
  flow p3dt_resume -- ; [ "$FRC" = 0 ] || bad "resume: the first invocation failed ($FRC)"
  : >"$FAKE_LOG"
  flow p3dt_resume -- --resume; o="$(calls)"
  { [ "$FRC" = 0 ] && [ -z "$(tr -d '[:space:]' <"$FAKE_LOG")" ] && has "$(slog p3dt_resume)" "no server run is started"; } && ok "--resume with every run done starts no server run and does not touch the owner's stacks" || bad "resume (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_retry FAKE_REPLAY_FAIL_ONCE="$T/fail_once" -- ; o="$(runs_of p3dt_retry)"
  { [ "$FRC" = 0 ] && has "$o" "p019.tt_lossless_1:infra_failed:1" && has "$o" "p019.tt_lossless_1:ok:2"; } && ok "an infrastructure failure is retried once (a recorded second attempt) and the retry is the run" || bad "retry (rc $FRC): $o"
  python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); assert len(m["runs_discarded"]) == 1 and m["runs_discarded"][0]["status"] == "infra_failed"' "$TTAW_HOME/logs/phase3d/p3dt_retry/manifest.json" && ok "the failed attempt is listed as discarded in the manifest" || bad "manifest discarded"
  fresh; dummy "$PLANNER"
  flow p3dt_infra2 FAKE_REPLAY_RC=3 -- ; o="$(calls)"
  { [ "$FRC" = 6 ] && order_ok "CALL stop bevformer accurate" "END start diffusion-planner"; } && ok "two infrastructure failures in a row stop the stage: exit 6, server stopped, planner restarted" || bad "two infra failures (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  # a rerun needs an earlier completed session: run once, then again with --rerun
  fresh; dummy "$PLANNER"
  flow p3dt_rr -- ; [ "$FRC" = 0 ] || bad "rerun: the first invocation failed ($FRC)"
  flow p3dt_rr -- --resume --rerun p019.tt_jpeg_1; o="$(runs_of p3dt_rr)"
  { [ "$FRC" = 0 ] && has "$o" "p019.tt_jpeg_1:ok:2" && [ -d "$TTAW_HOME/logs/phase3d/p3dt_rr/replay/p019__tt_jpeg_1.rerun2" ] && has "$(cat "$TTAW_HOME/logs/phase3d/p3dt_rr/deviations.txt")" "[numeric] --rerun p019.tt_jpeg_1"; } && ok "--rerun adds an extra attempt in <dir>.rerun2 and a [numeric] deviation; the first attempt stays the run" || bad "rerun (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_badres FAKE_REPLAY_RC=6 -- ; o="$(runs_of p3dt_badres)"
  { [ "$FRC" = 0 ] && ! has "$o" "infra_failed" && has "$o" "p019.tt_lossless_1:bad_result:1"; } && ok "a recorded but bad result (exit 6 of the replay) is a result: bad_result, no retry" || bad "bad result (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_died FAKE_REPLAY_RC=4 FAKE_REPLAY_READY=1 -- ; o="$(runs_of p3dt_died)"
  { [ "$FRC" = 0 ] && has "$o" "p019.tt_lossless_1:bad_result:1"; } && ok "a node that died AFTER its ready line is a SUT failure (bad_result), not an infrastructure failure (a change against 3c)" || bad "node died after ready (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_numeric -- --lossless-rate 0.5 --jpeg-timeout-ms 600 --png-level 3 ; o="$(cat "$TTAW_HOME/logs/phase3d/p3dt_numeric/deviations.txt")"
  { has "$o" "[numeric] lossless pass at --rate 0.5 instead of 0.2" && has "$o" "[numeric] JPEG deadline fixed to 600 ms by option" && has "$o" "[numeric] --png-level 3 instead of 1"; } && ok "options that change a number are recorded with the prefix [numeric]" || bad "numeric deviations: $o"
  grep -q -- '--timeout-ms 600\|request_timeout_ms: 600' "$TTAW_HOME/logs/phase3d/p3dt_numeric/params/accurate__jpeg_front_stamp_p0_600.yaml" 2>/dev/null && ok "--jpeg-timeout-ms fixes the deadline (no rule): the parameter file carries 600" || bad "fixed deadline: $(ls "$TTAW_HOME/logs/phase3d/p3dt_numeric/params")"
  fresh; dummy "$PLANNER"
  flow p3dt_cap FAKE_P99=320 FAKE_PNG=900 -- ; o="$(cat "$TTAW_HOME/logs/phase3d/p3dt_cap/deviations.txt")"
  { [ "$FRC" = 0 ] && has "$o" "the cap" && python3 -c 'import json, sys; d = json.load(open(sys.argv[1]))["accurate"]; assert d["jpeg_timeout_ms"] == 450 and d["lossless_timeout_ms"] == 4000 and "cap_binds" in d["notes"]' "$TTAW_HOME/logs/phase3d/p3dt_cap/contract/deadline_decision.json"; } && ok "the deadline rule on a slow server (p99 320 ms, PNG 900 ms): JPEG capped at 450 and recorded, lossless raised to 4000" || bad "deadline rule in the flow (rc $FRC): $o"
  fresh; dummy "$PLANNER"
  flow p3dt_only -- --profiles fast --no-stock-cells --jpeg-settle 1 ; o="$(calls)"
  { [ "$FRC" = 0 ] && hasnt "$o" "bevformer accurate" && has "$o" "start bevformer fast" && [ "$(runs_of p3dt_only | wc -w)" = 2 ]; } && ok "--profiles fast starts the fast server run only and plans two runs for one cell" || bad "profiles fast (rc $FRC): $o $(runs_of p3dt_only)"
  fresh; dummy "$PLANNER"
  flow p3dt_gpu1 FAKE_REPLAY_NVIDIA=1 -- ; python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["verdict"] == "FAIL" and d["runs"]["p019.tt_jpeg_1"]["checks"]["no_nvidia_device_nodes"] == "FAIL"' "$TTAW_HOME/logs/phase3d/p3dt_gpu1/gpu_hidden/summary.json" && ok "GPU-hidden scan: an NVIDIA device node in a run's container is a FAIL" || bad "gpu scan nvidia: $(head -c 300 "$TTAW_HOME/logs/phase3d/p3dt_gpu1/gpu_hidden/summary.json" 2>&1)"
  fresh; dummy "$PLANNER"
  flow p3dt_gpu2 FAKE_REPLAY_GPUPID=1 -- ; python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["verdict"] == "FAIL" and d["runs"]["p019.tt_jpeg_1"]["checks"]["no_container_pid_among_host_compute_apps"] == "FAIL"' "$TTAW_HOME/logs/phase3d/p3dt_gpu2/gpu_hidden/summary.json" && ok "GPU-hidden scan: a container pid among the host's compute apps is a FAIL" || bad "gpu scan pid"
  fresh; dummy "$PLANNER"
  flow p3dt_gpu3 FAKE_REPLAY_RC=6 -- ; python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); assert d["verdict"] == "PASS"' "$TTAW_HOME/logs/phase3d/p3dt_gpu3/gpu_hidden/summary.json" && ok "GPU-hidden scan also covers bad_result runs (their evidence exists)" || bad "gpu scan on bad results"

  # ---- 6b. the serve-profile check of a real session (its logic only: the function is cut out of the REAL script and run against dummy containers that carry the profile's BEVFORMER_PRECISION)
  awk '/^profile_check\(\) \{/ { p = 1 } p { print } p && /^}$/ { exit }' "$MATRIX" >"$T/profile_check.fn"
  local manifest="$HOME/.cache/tt-model/pulled/changh95__bevformer-p150/tt_kernel_manifest.json" wacc wfast
  if [ -s "$T/profile_check.fn" ] && [ -f "$manifest" ]; then
    wacc="$(python3 -c 'import json, sys; print([p["env"]["BEVFORMER_PRECISION"] for p in json.load(open(sys.argv[1]))["container"]["serve_profiles"] if p["name"] == "accurate"][0])' "$manifest")"
    wfast="$(python3 -c 'import json, sys; print([p["env"]["BEVFORMER_PRECISION"] for p in json.load(open(sys.argv[1]))["container"]["serve_profiles"] if p["name"] == "fast"][0])' "$manifest")"
    pc() {   # pc CONTAINER PROFILE -> the function's output and exit code
      bash -c 'log() { echo "LOG $*"; }; devi() { echo "DEVI $*"; }; FAKE=""; HOOK=0; USE_RUNNING=0; SERVER_CTR="$1"; SDIR="$2"; MANIFEST_PULLED="$3"; source "$4"; mkdir -p "$SDIR/server/$5"; profile_check "$5"; echo "RC $?"' x "$1" "$T/pcdir" "$manifest" "$T/profile_check.fn" "$2" 2>&1
    }
    dk rm -f p3dtest-prof >/dev/null 2>&1; dk run -d --name p3dtest-prof -e "BEVFORMER_PRECISION=$wacc" ubuntu:22.04 sleep 300 >/dev/null 2>&1
    o="$(pc p3dtest-prof accurate)"; { has "$o" "RC 0" && has "$o" "serve profile accurate verified"; } && ok "profile check: a container that runs the accurate precision passes as accurate" || bad "profile check accurate/accurate: $o"
    o="$(pc p3dtest-prof fast)"; { has "$o" "RC 1" && has "$o" "the profile fast is $wfast"; } && ok "profile check: the accurate precision where fast was asked is a MISMATCH (the server run would stop, exit 7)" || bad "profile check mismatch: $o"
    dk rm -f p3dtest-prof >/dev/null 2>&1; dk run -d --name p3dtest-prof ubuntu:22.04 sleep 300 >/dev/null 2>&1
    o="$(pc p3dtest-prof accurate)"; { has "$o" "RC 0" && has "$o" "WARNING: the server container does not show BEVFORMER_PRECISION"; } && ok "profile check: a container that does not show the variable is a recorded WARNING, not a stop (how tt-model passes the profile is not verified chip-free)" || bad "profile check no env: $o"
    dk rm -f p3dtest-prof >/dev/null 2>&1
  else bad "profile check: the function could not be cut out of the matrix or the pulled manifest is missing"; fi

  # ---- 7. preflight (read-only checks; the fake ttserve.sh stands in for the real one, which is NOT called)
  fresh; dummy "$PLANNER"
  SESSIONS+=(p3dt_pf)
  env $(flowenv) bash "$MATRIX" --session p3dt_pf --name-prefix "$PFX" --allow-other-stacks --allow-uncommitted --cells "p019 p090" --stop-dp-server --restart-dp-server preflight >"$T/p3dt_pf.console" 2>&1; rc=$?
  o="$(cat "$T/p3dt_pf.console")"
  local chk missing_chk=""
  for chk in docker image_autoware image_tt patch_sha patched_worktree patched_lib onnx engine_fp16 engine_fp32 param_src manifest profiles weights_cached bag_p019 bag_p090 chain_committed file_pins freeze_tag load disk other_stacks network_ttaw replay_clear ports server_absent planner_server contract_frames selftests chip; do
    grep -qE "^(PASS|WARN|FAIL|SKIP) $chk:" <<<"$o" || missing_chk="$missing_chk $chk"; done
  [ -z "$missing_chk" ] && ok "preflight prints every read-only check (pins, images, weights, bags, chain, ports, load, disk, stacks, pre-existing server, planner, selftests, chip)" || bad "preflight lacks:$missing_chk"
  has "$(calls)" "CALL preflight bevformer accurate" && ok "preflight calls ttserve.sh preflight bevformer accurate (the fake here) and nothing else of ttserve.sh" || bad "preflight calls: $(calls)"
  [ "$(grep -c 'CALL' "$FAKE_LOG")" = 1 ] && ok "preflight is read-only: no stop, no start" || bad "preflight made other calls: $(calls)"
  grep -q '^PASS server_absent' <<<"$o" && ok "preflight: no pre-existing server (the dummy server is not there yet)" || bad "server_absent: $(grep server_absent <<<"$o")"
  grep -q '^PASS ports' <<<"$o" && has "$o" "port 20000 is not used" && ok "preflight checks the rehearsal's port and says port 20000 is not used" || bad "ports: $(grep ports <<<"$o")"
  dummy "$SERVER"
  SESSIONS+=(p3dt_pf2 p3dt_pf3 p3dt_pf4 p3dt_pf5)
  env $(flowenv) bash "$MATRIX" --session p3dt_pf2 --name-prefix "$PFX" --allow-other-stacks --allow-uncommitted --cells p019 --stop-dp-server --preflight >"$T/p3dt_pf2.console" 2>&1; rc=$?
  { [ "$rc" = 5 ] && grep -q '^FAIL server_absent' "$T/p3dt_pf2.console"; } && ok "preflight with a bevformer server container present: FAIL server_absent, exit 5 (--preflight is the subcommand preflight)" || bad "preflight with a pre-existing server (rc $rc): $(grep -E 'server_absent|chip' "$T/p3dt_pf2.console")"
  dk rm -f "$SERVER" >/dev/null 2>&1
  env $(flowenv) bash "$MATRIX" --session p3dt_pf3 --name-prefix "$PFX" --allow-other-stacks --allow-uncommitted --cells p019 --stop-dp-server --load-limit 0.01 --load-wait 0 preflight >"$T/p3dt_pf3.console" 2>&1; rc=$?
  { [ "$rc" = 5 ] && grep -q '^FAIL load' "$T/p3dt_pf3.console"; } && ok "preflight with the load above the limit: FAIL load, exit 5 (the gate of 3.0 before the start)" || bad "preflight load (rc $rc)"
  dummy "$OTHER"
  env $(flowenv) TTAW_P3D_HOLDER_RE="^$OTHER\$" bash "$MATRIX" --session p3dt_pf4 --name-prefix "$PFX" --allow-other-stacks --allow-uncommitted --cells p019 --stop-dp-server preflight >"$T/p3dt_pf4.console" 2>&1; rc=$?
  { [ "$rc" = 5 ] && grep -q "^FAIL chip: a container other than the planner server holds" "$T/p3dt_pf4.console"; } && ok "preflight with another chip holder: FAIL chip, exit 5" || bad "preflight holder (rc $rc)"
  dk rm -f "$OTHER" >/dev/null 2>&1
  python3 -c 'import socket, sys, time
s = socket.socket(); s.bind(("127.0.0.1", 29998)); s.listen(1); time.sleep(8)' &
  local lp=$!; sleep 1
  env $(flowenv) TTAW_P3D_HOST_URL=http://127.0.0.1:29998 bash "$MATRIX" --session p3dt_pf5 --name-prefix "$PFX" --allow-other-stacks --allow-uncommitted --cells p019 --stop-dp-server preflight >"$T/p3dt_pf5.console" 2>&1; rc=$?
  { [ "$rc" = 5 ] && grep -q '^FAIL ports' "$T/p3dt_pf5.console"; } && ok "preflight with the fake server's port in use: FAIL ports, exit 5" || bad "preflight ports (rc $rc)"
  kill "$lp" 2>/dev/null; wait "$lp" 2>/dev/null
  # pins
  o="$(bash "$MATRIX" --print-pins 2>&1)"; rc=$?
  { [ "$rc" = 0 ] && bash -c "$o; declare -p PIN_FILE_SHA >/dev/null" >/dev/null 2>&1; } && ok "--print-pins prints a valid bash pins file" || bad "--print-pins (rc $rc)"
  local nf; nf="$(bash "$MATRIX" --print-files | wc -l)"
  [ "$(grep -c '^  \["' <<<"$o")" = "$nf" ] && ok "the pins file has one hash for every chain file ($nf)" || bad "pins entries $(grep -c '^  \["' <<<"$o") against $nf chain files"
  ! grep -q '=""$' <<<"$(grep '^  \["' <<<"$o")" && ok "no chain file is missing from the working tree (no empty hash)" || bad "an empty hash in the pins"
}

# ------------------------------------------------------------------------------------------------------------------ the rehearsal (real replays against the real server application with a stand-in model)
run_rehearsal() {
  local sess=p3d_rehearsal1 sd="$TTAW_HOME/logs/phase3d/p3d_rehearsal1"
  [ ! -e "$sd" ] || { echo "REFUSED: $sd exists (the rehearsal needs a fresh session name; remove the directory and $TTAW_HOME/tmp/frozen_p3d_$sess by hand if it is yours)"; exit 2; }
  mk_fakes; rm_dummies; : >"$FAKE_LOG"; : >"$FAKE_REPLAY_LOG"      # (the rehearsal session is NOT in SESSIONS: it is evidence and is kept)
  dk run -d --name p3drh-planner ubuntu:22.04 sleep 3600 >/dev/null; dk run -d --name p3drh-viz ubuntu:22.04 sleep 3600 >/dev/null
  dk network inspect ttaw >/dev/null 2>&1 || dk network create ttaw >/dev/null
  local marker="$T/marker"; touch "$marker"
  local owner_before; owner_before="$(dk inspect -f '{{.Name}} {{.State.StartedAt}} {{.RestartCount}}' ttaw-aw-viz tt-model-diffusion-planner-p150-default 2>&1)"
  echo "REHEARSAL start $(date -u +%FT%TZ); owner containers before: $owner_before"
  env TTAW_P3D_TTSERVE="$T/fake_ttserve.sh" TTAW_P3D_HOST_URL=http://127.0.0.1:20011 TTAW_P3D_CONTRACT_KIND=stub TTAW_P3D_PLANNER_CTR=p3drh-planner TTAW_P3D_SERVER_CTR=p3drh-server TTAW_P3D_VIZ_CTR=p3drh-viz \
    FAKE_LOG="$FAKE_LOG" FAKE_ENV_SH="$SD/../env.sh" FAKE_STUB_SERVER=p3drh-server FAKE_STUB_PORT=20011 FAKE_STUB_RECORD="$sd/server" FAKE_SCRIPTS="$SD" FAKE_TT_IMAGE=tt-model/bevformer-p150:1d6a797b9128 \
    FAKE_PLANNER_STOP_DOCKER=p3drh-planner FAKE_PLANNER_START_DOCKER=p3drh-planner \
    bash "$MATRIX" --session "$sess" --name-prefix ttaw-p3drh --stop-viz --stop-dp-server --restart-dp-server --allow-other-stacks --allow-uncommitted --load-wait 300 all >"$T/rehearsal.console" 2>&1
  local rc=$?
  cp "$T/rehearsal.console" "$sd/console/rehearsal_console.txt" 2>/dev/null
  [ "$rc" = 0 ] && ok "REHEARSAL: the whole session ran: exit 0" || bad "REHEARSAL: exit $rc: $(tail -n 8 "$T/rehearsal.console")"
  python3 - "$sd" <<'PY'
import json, os, sys
sd = sys.argv[1]
runs = [json.loads(l) for l in open(sd + "/runs.jsonl")]
print("REHEARSAL runs: %d: %s" % (len(runs), ", ".join("%s:%s" % (r["id"], r["status"]) for r in runs)))
for r in runs:
    d = os.path.join(sd, r["dir"])
    n = lambda f: sum(1 for _ in open(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None
    meta = json.load(open(os.path.join(d, "replay_meta.json"))) if os.path.exists(os.path.join(d, "replay_meta.json")) else {}
    acc = open(os.path.join(d, "server_access.log"), errors="replace").read() if os.path.exists(os.path.join(d, "server_access.log")) else ""
    print("REHEARSAL %-22s outputs %s of %s, bboxes %s, debug %s, access POST %d (200: %d, 400: %d, 422: %d, 5xx: %d), debug_topic_lines %s, ready %s" % (
        r["id"], meta.get("outputs_recorded"), meta.get("expected_outputs"), n("bboxes.jsonl"), n("debug.jsonl"), acc.count("POST /predict"), acc.count('" 200'), acc.count('" 400'), acc.count('" 422'),
        sum(acc.count('" %d' % c) for c in (500, 502, 503)), meta.get("debug_topic_lines"), meta.get("ready_line_seen")))
PY
  echo "REHEARSAL deviations:"; sed 's/^/REHEARSAL   /' "$sd/deviations.txt"
  echo "REHEARSAL deadline decisions: $(python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print({p: (v["jpeg_timeout_ms"], v["lossless_timeout_ms"], v["idle_p99_ms"]) for p, v in d.items()})' "$sd/contract/deadline_decision.json")"
  echo "REHEARSAL gpu_hidden: $(head -n 1 "$sd/gpu_hidden/summary.txt")"
  echo "REHEARSAL ttserve calls: $(grep -c CALL "$FAKE_LOG") ($(grep -o 'CALL [a-z]* [a-z-]*' "$FAKE_LOG" | tr '\n' ';'))"
  running_ctr p3drh-planner && ok "REHEARSAL: the (dummy) planner server is running again" || bad "REHEARSAL: the dummy planner is not running"
  running_ctr p3drh-viz && bad "REHEARSAL: the dummy RViz container still runs" || ok "REHEARSAL: the (dummy) RViz container was stopped by --stop-viz and not restarted"
  [ -z "$(dk ps -a --format '{{.Names}}' | grep -E '^(p3drh-server|ttaw-p3drh-)' || true)" ] && ok "REHEARSAL: no server or replay container is left behind" || bad "REHEARSAL: left behind: $(dk ps -a --format '{{.Names}}' | grep -E '^(p3drh-server|ttaw-p3drh-)' | tr '\n' ' ')"
  local ob; ob="$(dk inspect -f '{{.Name}} {{.State.StartedAt}} {{.RestartCount}}' ttaw-aw-viz tt-model-diffusion-planner-p150-default 2>&1)"
  [ "$ob" = "$owner_before" ] && ok "REHEARSAL: the owner's ttaw-aw-viz and tt-model-diffusion-planner-p150-default containers have the same StartedAt and RestartCount as before" || bad "REHEARSAL: owner containers changed: before $owner_before / after $ob"
  # the owner's running simulator (ttaw-aw-viz) mounts aw_ws_tt at /ws with ROS_LOG_DIR=/ws/ros_log and writes its own node logs there (the first version of this check flagged exactly those files): they are not ours and are
  # left out; our replays log to /ttaw_out/ros_log and bind install/ read-only. What must not change: install/, src/, build/ and the top level of the workspace.
  local newer; newer="$(find "$TTAW_HOME/aw_ws_tt/install" "$TTAW_HOME/aw_ws_tt/src" "$TTAW_HOME/aw_ws_tt/build" -newer "$marker" 2>/dev/null | head -n 5; find "$TTAW_HOME/aw_ws_tt" -maxdepth 1 -newer "$marker" -not -name ros_log -not -name log -not -path "$TTAW_HOME/aw_ws_tt" 2>/dev/null | head -n 5)"
  [ -z "$newer" ] && ok "REHEARSAL: nothing under aw_ws_tt/install, src, build or at the top of the workspace is newer than the start of the rehearsal (the owner's simulator writes aw_ws_tt/ros_log itself)" || bad "REHEARSAL: aw_ws_tt changed: $newer"
  echo "REHEARSAL end $(date -u +%FT%TZ); session $sd"
}

case "$MODE" in
  quick) run_quick; run_replay_options ;;
  flow) run_flow ;;
  all) run_quick; run_replay_options; run_flow ;;
  rehearsal) run_rehearsal ;;
esac
echo
if [ "$FAILED" = 0 ]; then echo "ALL $N CHECKS PASSED"; exit 0; fi
echo "$FAILED of $N CHECKS FAILED"; exit 1
