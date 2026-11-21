#!/usr/bin/env bash
# cp_node_plumbing.sh - chip-free end-to-end plumbing test of the CenterPoint node with backend tt (Phase 3, node author).
#
# What it shows: the node of the patched autoware_lidar_centerpoint (aw_ws_tt, patch 0002), started with the parameter file made by make_tt_cp_param.py,
# in a container WITHOUT a GPU (run.sh --no-gpu, CUDA_VISIBLE_DEVICES empty), fed by a converter bag (PandaSet by default) through ros2 bag play, talks to a
# server and publishes DetectedObjects with the input stamps at the input rate. The server is the Python fake of the package tests
# (test/fake_cp_server.py, canned replies, no chip) unless --server URL names a real one (cp_contract_check.sh does that in the chip window).
# A negative control starts the same node with the DEFAULT backend in the same container: it must fail on CUDA, so the TT run did not pass for lack of a
# CUDA call in the container.
#
# USAGE   source scripts/env.sh; scripts/autoware/cp_node_plumbing.sh [options]
#   --bag DIR          input bag (default $TTAW_HOME/data/bags/pandaset_019; /sensing/lidar/concatenated/pointcloud, /tf, /tf_static; mounted read-only)
#   --profile base|tiny  model directory of the node (default base); the fake reports this variant
#   --server fake|URL  fake (default): start ttaw-p3-cpfake; URL: a running server as seen from the container network (http://tt-model-centerpoint-p150-base:20000)
#   --timeout-ms N     tt.request_timeout_ms of the node (default: the node's 150 ms)
#   --out DIR          output directory (default $TTAW_HOME/logs/p3_cpnode/<UTC>_<label>)
#   --label L          part of the default output directory name
#   --no-negative-control   skip the TensorRT-backend control
#   --keep             leave the containers running (default: both are removed)
# Containers: ttaw-p3-cpfake (fake server) and ttaw-p3-cpnode (node, observer, bag player). One at a time: chip-free, but it runs next to whatever else is
# running; a running ttaw-aw-* stack is noted in verdict.txt (deviation). Exit codes: 0 all checks passed, 1 a check failed, 2 usage/environment.
# Result files in the output directory: verdict.txt, verdict.json, check.json (the observer's summary), fake_stats.json, node.log, cp_common_param.yaml,
# negative_control.log, container_facts.txt.
set -euo pipefail

SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SD/../env.sh"

BAG="$TTAW_HOME/data/bags/pandaset_019"; PROFILE=base; SERVER=fake; TIMEOUT_MS=""; OUT=""; LABEL=""; NEG=1; KEEP=0
WS="$TTAW_HOME/aw_ws_tt"
FAKE=ttaw-p3-cpfake; NODE=ttaw-p3-cpnode
die() { echo "cp_node_plumbing.sh: $*" >&2; exit 2; }
log() { echo "[cp_node_plumbing $(date -u +%T)] $*"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --bag) BAG="${2:?}"; shift 2 ;;
    --profile) PROFILE="${2:?}"; shift 2 ;;
    --server) SERVER="${2:?}"; shift 2 ;;
    --timeout-ms) TIMEOUT_MS="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --no-negative-control) NEG=0; shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done
case "$PROFILE" in base|tiny) ;; *) die "--profile base|tiny" ;; esac
[ -f "$BAG/metadata.yaml" ] || die "no bag at $BAG (scripts/autoware/pandaset_to_bag.py --seq 019 --out $BAG)"
[ -d "$WS/install/autoware_lidar_centerpoint" ] || die "$WS has no CenterPoint install: scripts/autoware/build_cp_node.sh"
CPTEST="$WS/src/universe/autoware_universe/perception/autoware_lidar_centerpoint/test"
[ -f "$CPTEST/fake_cp_server.py" ] || die "$CPTEST/fake_cp_server.py missing (overlay_sync.sh apply)"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/p3_cpnode/$(date -u +%Y%m%dT%H%M%SZ)_${LABEL:-cpnode}_$PROFILE"
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT" 2>/dev/null)" ] || die "$OUT exists and is not empty"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
if [ "$SERVER" = fake ]; then URL="http://$FAKE:20000"; else URL="$SERVER"; fi
MODEL="/root/autoware_data/ml_models/lidar_centerpoint/$PROFILE"
NS=/perception/object_recognition/detection/centerpoint

export TTAW_AW_QUIET=1
cleanup() {
  if [ "$KEEP" = 0 ]; then docker rm -f "$NODE" "$FAKE" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
docker rm -f "$NODE" "$FAKE" >/dev/null 2>&1 || true
others="$(docker ps --format '{{.Names}}' | { grep -E '^ttaw-aw-' || true; } | paste -sd' ' -)"

# ---- containers -------------------------------------------------------------------------------------------------------------------
if [ "$SERVER" = fake ]; then
  log "starting the fake server container $FAKE (variant $PROFILE)"
  "$SD/run.sh" --detach --name "$FAKE" --no-gpu --ws "$WS" -v "$CPTEST:/ttaw_cp_test:ro" -- \
    python3 -I -B /ttaw_cp_test/fake_cp_server.py --host 0.0.0.0 --port 20000 --ctl-port 20001 --variant "$PROFILE" >/dev/null
  for _ in $(seq 1 50); do
    if docker exec "$FAKE" python3 -c "import urllib.request,sys; sys.exit(0 if b'ok' in urllib.request.urlopen('http://127.0.0.1:20000/health', timeout=2).read() else 1)" 2>/dev/null; then break; fi
    sleep 0.2
  done
fi
log "starting the node container $NODE (--no-gpu, CUDA_VISIBLE_DEVICES empty), bag $BAG"
"$SD/run.sh" --detach --name "$NODE" --no-gpu --ws "$WS" -e CUDA_VISIBLE_DEVICES= \
  -v "$SD:/ttaw_scripts:ro" -v "$OUT:/ttaw_out" -v "$BAG:/ttaw_in:ro" -- sleep infinity >/dev/null
cx() { "$SD/run.sh" --name "$NODE" --exec -- bash -c "$*"; }

{
  echo "gpu device nodes in the node container: [$(cx 'ls /dev/nvidia* 2>/dev/null | paste -sd" " -' || true)]"
  echo "CUDA_VISIBLE_DEVICES in the node container: [$(cx 'echo ${CUDA_VISIBLE_DEVICES-unset}')]"
  echo "libcuda.so.1 in the node container: [$(cx 'ldconfig -p | grep -c libcuda.so.1 || true')] entries"
  echo "centerpoint package: $(cx 'ros2 pkg prefix autoware_lidar_centerpoint')"
  echo "other ttaw-aw-* containers running: [${others}]"
  echo "node binary sha256: $(cx 'sha256sum /ws/install/autoware_lidar_centerpoint/lib/autoware_lidar_centerpoint/autoware_lidar_centerpoint_node | cut -c1-16')"
  echo "component library sha256: $(cx 'sha256sum /ws/install/autoware_lidar_centerpoint/lib/libautoware_lidar_centerpoint_component.so | cut -c1-16')"
} >"$OUT/container_facts.txt"
cat "$OUT/container_facts.txt"

# ---- parameters, node ---------------------------------------------------------------------------------------------------------------
TTARGS="--server-url $URL"; [ -z "$TIMEOUT_MS" ] || TTARGS="$TTARGS --timeout-ms $TIMEOUT_MS"
cx "python3 /ttaw_scripts/make_tt_cp_param.py --src \"\$(ros2 pkg prefix --share autoware_perception_config)/config/object_recognition/detection/lidar_model/centerpoint_common.param.yaml\" --dst /ttaw_out/cp_common_param.yaml $TTARGS"
cat >"$OUT/start_node.sh" <<EOS
#!/usr/bin/env bash
echo \$\$ > /ttaw_out/node.pid
exec ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node --ros-args -r __node:=lidar_centerpoint -r __ns:=$NS \\
  -r '~/input/pointcloud:=/sensing/lidar/concatenated/pointcloud' -r '~/output/objects:=$NS/objects' \\
  -p use_sim_time:=true -p model_path:=$MODEL -p logger_name:=lidar_centerpoint -p build_only:=false \\
  --params-file $MODEL/ml_package.param.yaml --params-file /ttaw_out/cp_common_param.yaml
EOS
log "starting the node"
cx "nohup setsid bash /ttaw_out/start_node.sh > /ttaw_out/node.log 2>&1 < /dev/null &"
up=0
for _ in $(seq 1 60); do
  nodes="$(cx 'ros2 node list 2>/dev/null' || true)"
  if [[ "$nodes" == *"$NS/lidar_centerpoint"* ]]; then up=1; break; fi
  sleep 1
done
[ "$up" = 1 ] || { echo "the node did not come up; node.log:" >&2; tail -20 "$OUT/node.log" >&2; exit 1; }
cx "ros2 param get $NS/lidar_centerpoint backend; ros2 param get $NS/lidar_centerpoint tt.server_url; ros2 param get $NS/lidar_centerpoint tt.request_timeout_ms" >"$OUT/node_params.txt" 2>&1 || true
cat "$OUT/node_params.txt"

# ---- observer, player -------------------------------------------------------------------------------------------------------------
log "starting the observer and the bag player"
cx "nohup setsid python3 /ttaw_scripts/cp_plumbing_check.py --out /ttaw_out/check.json --idle 4 --timeout 150 > /ttaw_out/check.log 2>&1 < /dev/null &"
sleep 4
cx "ros2 bag play /ttaw_in --clock 100 --disable-keyboard-controls --topics /sensing/lidar/concatenated/pointcloud /tf /tf_static" >"$OUT/play.log" 2>&1 || true
for _ in $(seq 1 60); do [ ! -f "$OUT/check.json" ] || break; sleep 1; done
alive="$(cx "kill -0 \$(cat /ttaw_out/node.pid) 2>/dev/null && echo yes || echo no")"
echo "node process alive after the play: $alive" >>"$OUT/container_facts.txt"
if [ "$SERVER" = fake ]; then
  docker exec "$FAKE" python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:20001/stats', timeout=5).read().decode())" >"$OUT/fake_stats.json" || true
fi
cx "kill -INT -\$(cat /ttaw_out/node.pid) 2>/dev/null; sleep 2; kill -TERM -\$(cat /ttaw_out/node.pid) 2>/dev/null; true"

# ---- negative control: the default backend must not start without a GPU ---------------------------------------------------------------
if [ "$NEG" = 1 ]; then
  log "negative control: the default backend (stock parameter file) in the same container"
  cx "timeout 40 ros2 run autoware_lidar_centerpoint autoware_lidar_centerpoint_node --ros-args -r __node:=lidar_centerpoint_trt_control -r __ns:=/p3_control \
-p model_path:=$MODEL -p logger_name:=lidar_centerpoint -p build_only:=false --params-file $MODEL/ml_package.param.yaml \
--params-file \"\$(ros2 pkg prefix --share autoware_perception_config)/config/object_recognition/detection/lidar_model/centerpoint_common.param.yaml\"; echo \"exit code \$?\"" \
    >"$OUT/negative_control.log" 2>&1 || true
fi

# ---- verdict ------------------------------------------------------------------------------------------------------------------------
set +e
python3 - "$OUT" "$SERVER" "$PROFILE" "$NEG" "$URL" <<'PY'
import json, os, sys
out, server, profile, neg, url = sys.argv[1:6]
def rd(name, default=""):
    try:
        return open(os.path.join(out, name)).read()
    except OSError:
        return default
checks = []
def check(name, ok, detail):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
facts = rd("container_facts.txt"); log = rd("node.log"); params = rd("node_params.txt")
try:
    c = json.load(open(os.path.join(out, "check.json")))
except (OSError, ValueError):
    c = None
check("container has no GPU", "gpu device nodes in the node container: []" in facts and "CUDA_VISIBLE_DEVICES in the node container: []" in facts, facts.splitlines()[:2])
pl = params.splitlines()
check("node runs backend tt against the requested URL", len(pl) >= 2 and pl[0].strip().endswith(": tt") and pl[1].strip().endswith(": " + url), params.strip().replace("\n", " | "))
check("node log has no CUDA error and no load failure", "cudaError" not in log and "Failed to load" not in log and "terminate called" not in log, "see node.log")
check("node still alive after the play", "node process alive after the play: yes" in facts, "")
if c is None:
    check("observer wrote its summary", False, rd("check.log")[-300:])
else:
    n_in, n_out = c["clouds"], c["detection_lists"]
    check("clouds were played", n_in >= 10, "%d clouds at %s Hz" % (n_in, c["cloud_hz"]))
    check("one detection list per input cloud", n_out >= n_in - 1 and c["input_clouds_without_output"] <= 1, "%d lists for %d clouds, unanswered %s" % (n_out, n_in, c["first_clouds_without_output"]))
    check("every output stamp is an input stamp, no duplicates", not c["stamps_not_in_input"] and c["duplicate_output_stamps"] == 0, "%s" % c["stamps_not_in_input"])
    check("output frame is the cloud frame", c["frame_ids"] == ["base_link"], c["frame_ids"])
    ratio = (c["detection_hz"] or 0) / c["cloud_hz"] if c["cloud_hz"] else 0
    check("detection rate keeps the input rate (>= 95 %)", ratio >= 0.95, "%s Hz out, %s Hz in (%.1f %%), period p50 %s ms p95 %s ms" % (c["detection_hz"], c["cloud_hz"], 100 * ratio, c["detection_period_ms"].get("p50"), c["detection_period_ms"].get("p95")))
    d = c["debug"]
    check("tt debug topics published", all(d.get("tt/" + n, {}).get("n", 0) >= n_out - 2 for n in ("roundtrip_ms", "server_total_ms", "request_bytes", "num_points")) and d["processing_time_ms"].get("n", 0) >= n_out - 2, {k: d[k].get("p50") for k in d})
    check("no ERROR diagnostic on centerpoint_trt", c["diagnostics"]["errors"] == 0, c["diagnostics"])
    pts = c["cloud_points"]
    check("points sent are the cloud's points (tt/num_points p50 <= cloud p50)", d["tt/num_points"].get("p50", 0) > 0 and d["tt/num_points"]["p50"] <= pts.get("p50", 0), "sent p50 %s, cloud p50 %s" % (d["tt/num_points"].get("p50"), pts.get("p50")))
    if server == "fake":
        try:
            s = json.loads(rd("fake_stats.json"))
        except ValueError:
            s = None
        if s is None:
            check("fake server statistics", False, "fake_stats.json unreadable")
        else:
            reqs = s["requests"]
            check("one POST /predict per detection list", s["predict_count"] == n_out and len(reqs) == n_out, "%d requests, %d lists" % (s["predict_count"], n_out))
            check("all requests on one kept-alive connection", len({r["connection"] for r in reqs}) == 1, "%d connection(s) of the node (the fake counted %d: the script's readiness probe is one)" % (len({r["connection"] for r in reqs}), s["connections"]))
            check("reset only on the first request", bool(reqs) and reqs[0]["stream"]["reset"] and not any(r["stream"]["reset"] for r in reqs[1:]), "")
            check("stream id is the node's name", all(r["stream"]["id"] == "/perception/object_recognition/detection/centerpoint/lidar_centerpoint" for r in reqs), reqs[0]["stream"]["id"] if reqs else "")
            check("request point counts equal tt/num_points", bool(reqs) and abs(sum(r["num_points"] for r in reqs) / len(reqs) - d["tt/num_points"]["mean"]) < 1.0, "server mean %.1f, node mean %s" % (sum(r["num_points"] for r in reqs) / max(1, len(reqs)), d["tt/num_points"].get("mean")))
            check("one object list per reply (canned reply has 6)", c["objects_per_list"].get("p50") == 6, c["objects_per_list"])
if neg == "1":
    nc = rd("negative_control.log")
    check("negative control: the default backend fails on CUDA without a GPU", "cudaErrorInsufficientDriver" in nc or "CUDA" in nc and "exit code 0" not in nc, nc.strip().splitlines()[-3:])
ok = all(x["ok"] for x in checks)
json.dump({"server": server, "profile": profile, "url": url, "ok": ok, "checks": checks, "summary": c}, open(os.path.join(out, "verdict.json"), "w"), indent=1)
lines = ["%s  %s  (%s)" % ("PASS" if x["ok"] else "FAIL", x["name"], x["detail"]) for x in checks]
lines.append("VERDICT: %s" % ("ALL %d CHECKS PASSED" % len(checks) if ok else "%d OF %d CHECKS FAILED" % (sum(1 for x in checks if not x["ok"]), len(checks))))
open(os.path.join(out, "verdict.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if ok else 1)
PY
rc=$?
set -e
log "output directory $OUT (exit code $rc)"
exit "$rc"
