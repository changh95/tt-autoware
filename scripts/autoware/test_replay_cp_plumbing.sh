#!/usr/bin/env bash
# test_replay_cp_plumbing.sh - chip-free, GPU-free PLUMBING test of the Phase 3 replay chain: a tiny synthetic bag -> replay_cp.sh --backend tt -> a STAND-IN node
# (test_p3_standin_node.py: same name, namespace, parameter file, topics and debug topics as the real CenterPoint node, backend tt) -> a FAKE CenterPoint server
# (test_p3_fake_cp_server.py) -> recorder -> compare_detections.py. It proves the scripts, mounts, parameter-file hand-over (make_tt_cp_param.py), readiness wait,
# recording, param_check, GPU-hidden evidence, provenance, the comparison and its output files; it proves NOTHING about the real node, the real server or the model.
#
# USAGE  scripts/autoware/test_replay_cp_plumbing.sh [--real-node] [--out DIR]       (needs the Autoware image, $TTAW_HOME/aw_ws_tt and the model directories)
#   It starts, one after the other, containers ttaw-p3-c-fake (fake server), ttaw-p3-c-mkbag, ttaw-p3-c-replay (twice) and ttaw-p3-c-compare and removes all of them
#   (trap). TTAW_SIM_ALLOW_OTHER_STACKS=1 is set (the owner's idle ttaw-aw-viz may run next to it: a recorded deviation of a chip-free, GPU-free plumbing test).
#   The scripts are copied first to $TTAW_HOME/tmp/frozen_p3_plumb_<UTC>/scripts and run from there; when scripts/autoware/make_tt_cp_param.py (author B's, contract:
#   --src --dst --server-url [--timeout-ms]) does not exist yet, a stand-in with the same interface is written into that COPY only (never into the repo).
#   --real-node  use the REAL TT CenterPoint node (autoware_lidar_centerpoint from $TTAW_HOME/aw_ws_tt, backend tt) instead of the stand-in, against the FAKE server: it then also
#                checks that the real node's request is accepted by the contract-checking fake server (unknown keys are answered with 422 like the real server does).
# Exit 0 = every check passed.
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF/../env.sh"
OUTD=""; REAL=0
while [ $# -gt 0 ]; do case "$1" in --real-node) REAL=1; shift ;; --out) OUTD="${2:?}"; shift 2 ;; *) echo "unknown option $1" >&2; exit 2 ;; esac; done
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ROOT="${OUTD:-$TTAW_HOME/logs/p3_plumbing/$STAMP}"
FZ="$TTAW_HOME/tmp/frozen_p3_plumb_$STAMP"
REPO="$(cd "$SELF/../.." && pwd)"
FAKE=ttaw-p3-c-fake; MKBAG=ttaw-p3-c-mkbag; REPL=ttaw-p3-c-replay; CMP=ttaw-p3-c-compare; PROBE=ttaw-p3-c-probe
[ ! -e "$ROOT" ] || { echo "$ROOT exists" >&2; exit 2; }
mkdir -p "$ROOT/bag" "$FZ/scripts" || exit 2
log() { echo "[plumb $(date -u +%H:%M:%S)] $*" | tee -a "$ROOT/test.log" >&2; }
cleanup() { for c in "$FAKE" "$MKBAG" "$REPL" "$CMP" "$PROBE"; do docker inspect "$c" >/dev/null 2>&1 && { docker stop -t 10 "$c" >/dev/null 2>&1; docker rm "$c" >/dev/null 2>&1; }; done; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
tar -C "$REPO/scripts" --exclude=__pycache__ -cf - . | tar -C "$FZ/scripts" -xf - || exit 2
F="$FZ/scripts/autoware"
STANDIN_PARAM=0
if [ ! -f "$F/make_tt_cp_param.py" ]; then
  STANDIN_PARAM=1
  cat >"$F/make_tt_cp_param.py" <<'PY'
#!/usr/bin/env python3
"""STAND-IN of make_tt_cp_param.py (plumbing test only; the real one is author B's): stock centerpoint_common.param.yaml + backend: tt + tt.server_url [+ tt.request_timeout_ms]."""
import argparse, yaml
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); ap.add_argument("--server-url", required=True); ap.add_argument("--timeout-ms", type=int)
a = ap.parse_args()
doc = yaml.safe_load(open(a.src)); p = doc["/**"]["ros__parameters"]; p["backend"] = "tt"; p["tt"] = {"server_url": a.server_url}
if a.timeout_ms: p["tt"]["request_timeout_ms"] = a.timeout_ms
yaml.safe_dump(doc, open(a.dst, "w"), default_flow_style=False, sort_keys=False)
print("make_tt_cp_param (STAND-IN): wrote %s" % a.dst)
PY
fi
log "scripts frozen to $FZ/scripts (stand-in make_tt_cp_param.py: $STANDIN_PARAM); output $ROOT"
export TTAW_SIM_ALLOW_OTHER_STACKS=1
FAILS=0
ok() { log "PASS  $*"; }
bad() { log "FAIL  $*"; FAILS=$((FAILS + 1)); }
chk() { if eval "$2"; then ok "$1"; else bad "$1  [$2]"; fi; }

# ---- fake server
for c in "$FAKE" "$MKBAG" "$REPL" "$CMP" "$PROBE"; do docker inspect "$c" >/dev/null 2>&1 && { log "leftover container $c: not mine to remove here, refusing"; exit 3; }; done
log "starting the fake server container $FAKE"
TTAW_AW_QUIET=1 "$F/run.sh" --no-gpu --detach --name "$FAKE" --ws "$TTAW_HOME/aw_ws_tt" -e ROS_LOG_DIR=/tmp/ros_log -v "$F:/ttaw_scripts:ro" -- \
  python3 -B /ttaw_scripts/test_p3_fake_cp_server.py --host 0.0.0.0 --port 20000 --variant base --delay-ms 20 --first-delay-ms 60 >/dev/null || { log "fake server did not start"; exit 3; }
up=0; for _ in $(seq 1 40); do
  if docker exec "$FAKE" python3 -c 'import sys, urllib.request as u; sys.exit(0 if b"centerpoint-p150" in u.build_opener(u.ProxyHandler({})).open("http://127.0.0.1:20000/health", timeout=3).read() else 1)' 2>/dev/null; then up=1; break; fi; sleep 0.5; done
[ "$up" = 1 ] || { log "fake server did not answer /health"; docker logs "$FAKE" 2>&1 | tail -5 >&2; exit 3; }
ok "fake server answers /health"

# ---- synthetic bag
TTAW_AW_QUIET=1 "$F/run.sh" --no-gpu --rm --name "$MKBAG" --ws "$TTAW_HOME/aw_ws_tt" -e ROS_LOG_DIR=/tmp/ros_log -v "$F:/ttaw_scripts:ro" -v "$ROOT/bag:/ttaw_out" -- \
  python3 /ttaw_scripts/test_p3_make_bag.py --out /ttaw_out/synth --frames 24 --skip-tf-frames 2 </dev/null >"$ROOT/mkbag.log" 2>&1
chk "synthetic bag written" "[ -f '$ROOT/bag/synth/metadata.yaml' ]"
URL="http://$FAKE:20000"

# ---- the server probe (cp_server_probe.py) against the fake server, with the clouds and TF of the synthetic bag
mkdir -p "$ROOT/probe"
TTAW_AW_QUIET=1 "$F/run.sh" --no-gpu --rm --name "$PROBE" --ws "$TTAW_HOME/aw_ws_tt" -e ROS_LOG_DIR=/tmp/ros_log -v "$F:/ttaw_scripts:ro" -v "$ROOT/bag/synth:/ttaw_in:ro" -v "$ROOT/probe:/ttaw_out" -- \
  python3 /ttaw_scripts/cp_server_probe.py --bag /ttaw_in --url "http://$FAKE:20000" --profile base --n 24 --out /ttaw_out/probe.json </dev/null >"$ROOT/probe.console.txt" 2>&1
prc=$?
chk "cp_server_probe.py exits 0" "[ $prc = 0 ]"
python3 -I - "$ROOT/probe/probe.json" <<'PY' >"$ROOT/verify_probe.txt" 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d["ok"] == 22 and d["frames_skipped_no_tf"] == 2, (d["ok"], d["frames_skipped_no_tf"])
assert d["first_request"]["rtt_ms"] > d["after_first"]["rtt_ms"]["p50"], "the fake server's first request is slower (60 ms extra)"
assert d["after_first"]["server_timing_ms"]["total"]["n"] == 21 and "decode" in d["after_first"]["server_timing_ms"]
assert d["densify_modes"] == ["stream"], d["densify_modes"]
print("verify ok")
PY
vrc=$?
chk "probe.json: 22 requests ok, 2 skipped without TF, first request slower, stage breakdown, stream mode" "[ $vrc = 0 ]"
[ "$vrc" = 0 ] || cat "$ROOT/verify_probe.txt" >&2

# ---- dry run and refusals
"$F/replay_cp.sh" "$ROOT/bag/synth" --backend tt --tt-url "$URL" --name "$REPL" --out "$ROOT/dry" --dry-run >"$ROOT/dry_run.txt" 2>&1
chk "dry run prints the container commands and starts nothing" "grep -q 'replay_cp_inside.sh' '$ROOT/dry_run.txt' && ! docker inspect '$REPL' >/dev/null 2>&1 && [ ! -e '$ROOT/dry' ]"
"$F/replay_cp.sh" "$ROOT/bag/synth" --backend tt --tt-url "http://$FAKE:20999" --name "$REPL" --out "$ROOT/refused" >"$ROOT/refused.txt" 2>&1; rc=$?
chk "a TT url without a server is REFUSED (exit 3) and the container is removed" "[ $rc = 3 ] && ! docker inspect '$REPL' >/dev/null 2>&1"
"$F/replay_cp.sh" "$ROOT/bag/synth" --backend tt --profile tiny --tt-url "$URL" --name "$REPL" --out "$ROOT/refused2" >"$ROOT/refused2.txt" 2>&1; rc=$?
chk "a server that serves another variant than --profile is REFUSED (exit 3)" "[ $rc = 3 ] && grep -q 'variant' '$ROOT/refused2.txt'"
rm -rf "$ROOT/refused" "$ROOT/refused2"

# ---- two real replays (the second one is the repeat)
for n in 1 2; do
  log "replay $n"
  PREF=(); [ "$n" = 1 ] || PREF=(--param-ref "$ROOT/run1")
  LA=(--launch /ttaw_scripts/test_p3_standin.launch.xml); [ "$REAL" = 0 ] || LA=()
  "$F/replay_cp.sh" "$ROOT/bag/synth" --backend tt --tt-url "$URL" --tt-timeout-ms 120 --name "$REPL" --out "$ROOT/run$n" "${LA[@]}" "${PREF[@]}" \
    >"$ROOT/replay$n.console.txt" 2>&1
  rc=$?
  chk "replay $n exits 0" "[ $rc = 0 ]"
  chk "replay $n: container removed" "! docker inspect '$REPL' >/dev/null 2>&1"
done
# ---- a node that never comes up (a launch file that does not exist stands for a node that dies in its constructor): exit 4 and the failure is a RESULT with evidence in
# replay_meta.json (failed.sut true, node_log_counts present), the container is removed; phase3_matrix.sh classify() turns that into bad_result for the TT backend
"$F/replay_cp.sh" "$ROOT/bag/synth" --backend tt --tt-url "$URL" --name "$REPL" --out "$ROOT/run_dead" --launch /ttaw_scripts/does_not_exist.launch.xml >"$ROOT/replay_dead.console.txt" 2>&1
rc=$?
chk "a node that dies at start-up: replay_cp.sh exits 4 and the container is removed" "[ $rc = 4 ] && ! docker inspect '$REPL' >/dev/null 2>&1"
chk "... and replay_meta.json says failed.sut true (rc 4) with the node log counts" "python3 -I -c \"import json; m=json.load(open('$ROOT/run_dead/replay_meta.json')); f=m['failed']; assert f['rc']==4 and f['sut'] is True, m; assert m['node_log_counts'] is not None and 'cuda_error' in m['node_log_counts'], m; assert m['detection_lists_out']==0\""
chk "... and the summary names the node failure" "grep -q 'node failed: yes' '$ROOT/run_dead/summary.txt'"
R1="$ROOT/run1"
chk "recorded bag exists" "[ -f '$R1/replay_bag/metadata.yaml' ]"
chk "param_check: backend tt as requested" "grep -q 'as requested (tt)' '$R1/param_check.txt'"
chk "param_check of run 2 against run 1: 0 differences" "grep -q ' 0 differences' '$ROOT/run2/param_check.txt'"
if [ "$REAL" = 0 ]; then
  chk "replay_meta.json: 24 clouds in, 22 detection lists out (the first 2 had no TF)" "python3 -I -c \"import json; m=json.load(open('$R1/replay_meta.json')); assert m['clouds_in']==24, m; assert m['detection_lists_out']==22, m\""
else   # the real node waits up to 0.5 s for the TF of each of the first 2 clouds, its depth-5 queue overflows meanwhile: fewer lists, a timing-dependent start-up (the common-start logic of compare_detections.py exists for this)
  chk "replay_meta.json (real node): 24 clouds in, between 12 and 22 detection lists out" "python3 -I -c \"import json; m=json.load(open('$R1/replay_meta.json')); assert m['clouds_in']==24, m; assert 12 <= m['detection_lists_out'] <= 22, m\""
fi
chk "provenance: no GPU device, CUDA_VISIBLE_DEVICES empty, no /dev/nvidia*" "grep -q '^gpu: none' '$R1/provenance.txt' && grep -q 'CUDA_VISIBLE_DEVICES in container: \[\]' '$R1/provenance.txt' && grep -q 'nvidia device nodes in container: \[\]' '$R1/provenance.txt'"
chk "provenance: input bag sha256 and the CenterPoint package block recorded" "grep -q 'input bag sha256' '$R1/provenance.txt' && grep -q 'CenterPoint package in the workspace' '$R1/provenance.txt'"
chk "gpu_apps_host.txt sampled" "[ -s '$R1/gpu_apps_host.txt' ]"
chk "tt_health.txt says model centerpoint-p150" "grep -q 'centerpoint-p150' '$R1/tt_health.txt'"
chk "objects topic is reliable, volatile, depth 1" "grep -q 'Reliability: RELIABLE' '$R1/objects_topic_info.txt' && grep -q 'Durability: VOLATILE' '$R1/objects_topic_info.txt'"
chk "the cloud subscription of the node is best effort (SensorDataQoS)" "grep -q 'Reliability: BEST_EFFORT' '$R1/input_topic_info.txt'"

# ---- comparison
"$F/replay_cp.sh" --compare --name "$CMP" --out "$ROOT/cmp" --run tt1="$R1" --run tt2="$ROOT/run2" --pair tt2:tt1:noise >"$ROOT/compare.console.txt" 2>&1
rc=$?
chk "compare exits 0 and writes compare.json, compare.md, csv/" "[ $rc = 0 ] && [ -s '$ROOT/cmp/compare.json' ] && [ -s '$ROOT/cmp/compare.md' ] && [ -s '$ROOT/cmp/csv/frames_tt2_vs_tt1.csv' ]"
python3 -I - "$ROOT/cmp/compare.json" "$([ "$REAL" = 1 ] && echo real || echo stand-in)" <<'PY' >"$ROOT/verify_compare.txt" 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
c = d["comparisons"][0]
print("frames", c["frames"])
real = len(sys.argv) > 2 and sys.argv[2] == "real"
if real:
    assert c["frames"]["paired"] >= 10, c["frames"]
    assert c["frames"]["a_only_from_common_start"] <= 1 and c["frames"]["b_only_from_common_start"] <= 1, c["frames"]
else:
    assert c["frames"]["paired"] == 22 and c["frames"]["a_only"] == 0 and c["frames"]["b_only"] == 0, c["frames"]
b = c["match_by_distance_m"]["0.5"]["ge0.5"]
print("ge0.5 @0.5", b)
assert b["recall"] == 1.0 and b["precision"] == 1.0
assert c["format"]["strict_identical"] is True, c["format"]["differences"]
r = d["runs"]["tt1"]
print("receive period", r["receive_period"])
assert r["receive_period"]["period_ms_p50"] > 60 and r["receive_period"]["period_ms_p50"] < 140, r["receive_period"]
assert "tt/roundtrip_ms" in r["debug_series"] and r["debug_series"]["tt/roundtrip_ms"]["n"] >= (10 if real else 20), list(r["debug_series"])
assert r["offered_qos"] is not None
print("verify ok")
PY
vrc=$?
chk "compare.json: 22 frames paired, recall and precision 1.0, strict format identity, receive period about 100 ms, tt/* topics present" "[ $vrc = 0 ]"
[ "$vrc" = 0 ] || cat "$ROOT/verify_compare.txt" >&2
log "plumbing test: $([ "$FAILS" = 0 ] && echo PASSED || echo "FAILED ($FAILS)"); output $ROOT; frozen scripts $FZ"
exit "$FAILS"
