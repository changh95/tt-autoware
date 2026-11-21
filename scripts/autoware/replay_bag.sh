#!/usr/bin/env bash
# replay_bag.sh - Phase 2 open-loop replay of a TensorRT reference bag into a STANDALONE Diffusion Planner node (host side).
#
# The reference runs (TensorRT, planning simulator closed loop, 2026-11-20) are $TTAW_HOME/logs/ref_tensorrt/<UTC>_short|medium|long/ (bag/, planner_params_dump.yaml,
# qos_overrides.yaml). This script starts ONE container, plays the planner's input topics of the bag into a standalone node (replay_inside.sh,
# replay_planner.launch.xml) and records the node's outputs. The result is compared with the reference trajectories by compare_trajectories.py.
#   --backend tt         the node runs in a --no-gpu container (no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty), workspace $TTAW_HOME/aw_ws_tt (patched planner),
#                        parameter file made with make_tt_param.py from the run's planner_params_dump.yaml, inference on the TT server (--tt-url)
#   --backend tensorrt   the node runs in a GPU container, workspace $TTAW_HOME/aw_ws (pristine baseline). A same-session TensorRT replay is the NOISE FLOOR
#                        of the comparison (TensorRT against its own earlier run); its server-free timing is also the TensorRT timing reference
#
# USAGE
#   scripts/autoware/replay_bag.sh RUN_DIR --backend tensorrt|tt [--out DIR] [--label L] [--tt-url URL] [--name NAME] [--rate R] [--no-compare] [--dry-run]
#   scripts/autoware/replay_bag.sh --compare RUN_DIR --out DIR --replay LABEL=PATH [--replay LABEL=PATH ...] [--name NAME] [--dry-run]
#     RUN_DIR     a reference run directory (the one with bag/ in it)
#     --out DIR   output directory (must not exist or be empty). Default $TTAW_HOME/logs/replay/<UTC>_<route>_<backend>[_<label>]
#     --label L   suffix of the default output directory
#     --tt-url    server URL for --backend tt, as seen from the container (default http://tt-model-diffusion-planner-p150-default:20000, the real server
#                 on the docker network ttaw; a fake server container works the same). Checked with GET /health before anything is launched
#     --name      container name (default ttaw-p2-replay; must start with ttaw- and not with ttaw-aw-)
#     --rate R    bag play rate (default 1.0 = real time; the planner's 10 Hz timer follows the bag clock, so only 1.0 gives meaningful timing)
#     --no-compare   do not run compare_trajectories.py at the end of the replay
#     --dry-run   check the arguments and print the container commands, start nothing (no docker run, no GPU or server access)
#     --compare   no replay: start a --no-gpu container, run compare_trajectories.py on the reference bag and the given replays and write compare.json,
#                 compare.md and csv/ to --out. PATH is a replay output directory (with replay_bag/) or a bag directory. This is where the three comparisons
#                 are made:  --replay trt=<tensorrt out dir> --replay tt=<tt out dir>  gives "trt vs ref" (noise floor), "tt vs ref" and "tt vs trt"
# Preflight (exit 3 and nothing started when it fails): no container of that name; tensorrt: no compute process on the GPU; tt: the server answers /health;
#   no other ttaw-aw-* container running (TTAW_SIM_ALLOW_OTHER_STACKS=1 turns that into a warning, the same recorded deviation as run_planning_sim.sh: the
#   host CPU is shared, timing-sensitive runs should be alone) and no other replay container. The container is ALWAYS removed on exit (trap).
# Output directory: provenance.txt (image, workspace, backend, GPU devices present or not, scripts sha256, git state, reference sha256, load average), loadavg.txt,
#   replay_bag/ (the node outputs), planner.log, param_check.txt, planner_log_summary.txt, replay_inside.console.txt, compare_vs_ref.{json,md}, csv/, summary.txt.
# Long runs: start this script from a FROZEN COPY of the scripts directory (bash reads scripts lazily and the container mounts the directory):
#   F=$TTAW_HOME/tmp/frozen_p2_$(date -u +%Y%m%dT%H%M%S); mkdir -p $F && cp -a scripts $F/scripts && $F/scripts/autoware/replay_bag.sh ...
# The ROS logs of the container go to the output directory (ROS_LOG_DIR), not to the workspace. The reference run directory is mounted read-only.
# Exit codes: 0 done; 2 usage; 3 preflight refused; 4 container start failed; otherwise the exit code of replay_inside.sh (see its header).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SD/sim_common.sh"      # env.sh (real rootless docker), sim_exec, sim_provenance, sim_dds_env

TT_URL_DEFAULT=http://tt-model-diffusion-planner-p150-default:20000
RUN_DIR=""; BACKEND=""; OUT=""; LABEL=""; TT_URL=""; NAME=""; RATE=1.0; COMPARE=1; DRY=0; MODE=replay; REPLAYS=()
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "replay_bag.sh: $*" >&2; exit "${RC:-2}"; }
refuse() { echo "replay_bag.sh: REFUSED: $*" >&2; exit 3; }
log() { echo "[replay_bag $(date -u +%H:%M:%S)] $*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --no-compare) COMPARE=0; shift ;;
    --dry-run) DRY=1; shift ;;
    --compare) MODE=compare; shift ;;
    --replay) REPLAYS+=("${2:?}"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option '$1' (see --help)" ;;
    *) [ -z "$RUN_DIR" ] || die "more than one RUN_DIR ('$RUN_DIR', '$1')"; RUN_DIR="$1"; shift ;;
  esac
done
[ -n "$RUN_DIR" ] || die "RUN_DIR missing (see --help)"
[ -f "$RUN_DIR/bag/metadata.yaml" ] || die "$RUN_DIR/bag/metadata.yaml not found: RUN_DIR is a reference run directory (the one that has bag/)"
RUN_DIR="$(readlink -f "$RUN_DIR")"
RUNB="$(basename "$RUN_DIR")"; ROUTE="${RUNB##*_}"
[[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--rate must be a positive number"
name_ok() { [[ "$1" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$1" =~ ^ttaw-aw- ]] || die "container name '$1' must match ^ttaw-... and must not start with ttaw-aw- (those are the simulator stacks)"; }
exists() { docker inspect "$1" >/dev/null 2>&1; }
empty_dir() { [ ! -e "$1" ] || { [ -d "$1" ] && [ -z "$(ls -A "$1" 2>/dev/null)" ]; }; }

# =================================================================================================== compare mode
if [ "$MODE" = compare ]; then
  [ -n "$OUT" ] || die "--compare needs --out DIR"
  [ "${#REPLAYS[@]}" -gt 0 ] || die "--compare needs at least one --replay LABEL=PATH"
  [ -n "$NAME" ] || NAME=ttaw-p2-compare
  name_ok "$NAME"
  mounts=(); cargs=(); i=0
  for r in "${REPLAYS[@]}"; do
    [[ "$r" == *=* ]] || die "--replay wants LABEL=PATH, got '$r'"
    l="${r%%=*}"; p="${r#*=}"
    [[ "$l" =~ ^[A-Za-z0-9_.-]+$ ]] || die "label '$l' must match [A-Za-z0-9_.-]+"
    if [ -f "$p/replay_bag/metadata.yaml" ]; then p="$p/replay_bag"; elif [ ! -f "$p/metadata.yaml" ]; then die "$p is neither a replay output directory (replay_bag/metadata.yaml) nor a bag directory"; fi
    p="$(readlink -f "$p")"
    mounts+=(-v "$p:/ttaw_cmp/$l:ro"); cargs+=(--replay "$l=/ttaw_cmp/$l")
  done
  empty_dir "$OUT" || die "--out $OUT exists and is not empty"
  CMD=("$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$TTAW_HOME/aw_ws_tt" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" -v "$RUN_DIR:/ttaw_run:ro" "${mounts[@]}" -v "$OUT:/ttaw_out" --
       python3 /ttaw_scripts/compare_trajectories.py /ttaw_run/bag "${cargs[@]}" --json /ttaw_out/compare.json --md /ttaw_out/compare.md --csv /ttaw_out/csv --quiet)
  if [ "$DRY" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
  exists "$NAME" && refuse "container $NAME exists"
  mkdir -p "$OUT"; printf '%q ' "${CMD[@]}" >"$OUT/compare_command.txt"; echo >>"$OUT/compare_command.txt"
  TTAW_AW_QUIET=1 "${CMD[@]}" </dev/null 2>&1 | tee "$OUT/compare_console.txt"
  rc=${PIPESTATUS[0]}
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  [ "$rc" != 0 ] || log "wrote $OUT/compare.md and compare.json"
  exit "$rc"
fi

# =================================================================================================== replay mode
case "$BACKEND" in tensorrt|tt) ;; *) die "--backend tensorrt|tt is required" ;; esac
[ -f "$RUN_DIR/planner_params_dump.yaml" ] || die "$RUN_DIR/planner_params_dump.yaml not found"
if [ "$BACKEND" = tt ]; then
  [ -n "$TT_URL" ] || TT_URL="$TT_URL_DEFAULT"
  [[ "$TT_URL" =~ ^https?://[A-Za-z0-9._-]+(:[0-9]+)?(/[A-Za-z0-9._/-]*)?$ ]] || die "--tt-url '$TT_URL' is not http(s)://host[:port][/path]"
  WS="$TTAW_HOME/aw_ws_tt"; SIM_GPU=0; [ -n "$NAME" ] || NAME=ttaw-p2-replay
else
  [ -z "$TT_URL" ] || die "--tt-url needs --backend tt"
  WS="$TTAW_HOME/aw_ws"; SIM_GPU=1; [ -n "$NAME" ] || NAME=ttaw-p2-replay
fi
name_ok "$NAME"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/replay/$(date -u +%Y%m%dT%H%M%SZ)_${ROUTE}_${BACKEND}${LABEL:+_$LABEL}"
[ -d "$WS/install" ] || die "workspace $WS/install does not exist"
empty_dir "$OUT" || die "--out $OUT exists and is not empty"
SIM_NAME="$NAME"; SIM_WS="$WS"; SIM_RUN_DIR="$OUT"; SIM_RUN_CDIR=/ttaw_out; SIM_DDS=unicast
sim_dds_env      # SIM_ENV: CYCLONEDDS_URI (and CUDA_VISIBLE_DEVICES= for the --no-gpu container)

GPU_ARGS=(); [ "$SIM_GPU" = 1 ] || GPU_ARGS=(--no-gpu)
ENV_ARGS=(); for v in "${SIM_ENV[@]}"; do ENV_ARGS+=(-e "$v"); done
START=("$SD/run.sh" --detach --name "$NAME" --ws "$WS" "${GPU_ARGS[@]}" "${ENV_ARGS[@]}" -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" -v "$RUN_DIR:/ttaw_run:ro" -v "$OUT:/ttaw_out")
INSIDE=(bash /ttaw_scripts/replay_inside.sh --backend "$BACKEND" --rate "$RATE")
[ "$BACKEND" != tt ] || INSIDE+=(--tt-url "$TT_URL")
[ "$COMPARE" = 1 ] || INSIDE+=(--no-compare)
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "reference run: $RUN_DIR   backend: $BACKEND   workspace: $WS   out: $OUT   container: $NAME   gpu: $SIM_GPU   tt url: ${TT_URL:--}"
  printf '%q ' "${START[@]}"; echo
  printf '%q ' TTAW_AW_QUIET=1 "$SD/run.sh" --name "$NAME" --exec "${ENV_ARGS[@]}" -- "${INSIDE[@]}"; echo
  exit 0
fi

# ---- preflight: nothing is started before all of it passes
command -v docker >/dev/null 2>&1 || refuse "docker not found (source scripts/env.sh)"
docker_ver="$(docker --version 2>&1)"
case "$docker_ver" in *[Pp]odman*) refuse "'docker' is the podman shim" ;; esac
exists "$NAME" && refuse "a container named $NAME exists (remove it yourself if it is a leftover of yours)"
all="$(docker ps --format '{{.Names}}' 2>/dev/null)" || refuse "cannot list the running containers (docker ps failed)"
stacks=""; others=""
while IFS= read -r c; do
  case "$c" in ttaw-aw-*) stacks="$stacks $c" ;; *replay*) others="$others $c" ;; esac
done <<<"$all"
[ -z "$others" ] || refuse "another replay container is running:$others (one stack at a time for timing-sensitive runs)"
if [ -n "$stacks" ]; then
  [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" = 1 ] || refuse "other ttaw-aw-* containers are running:$stacks (the host CPU is shared; TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them anyway and records the deviation)"
  log "WARNING: TTAW_SIM_ALLOW_OTHER_STACKS=1: starting next to the running containers:$stacks (not touched; the host CPU is shared, see loadavg.txt)"
fi
if [ "$BACKEND" = tensorrt ]; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)" || refuse "nvidia-smi failed: $busy"
  [ -z "$busy" ] || refuse "the GPU has compute processes (a TensorRT replay needs it free):
$busy"
fi

# ---- start
mkdir -p "$OUT"
CREATED=0; LOAD_PID=""
cleanup() {
  [ -z "$LOAD_PID" ] || kill "$LOAD_PID" 2>/dev/null
  if [ "$CREATED" = 1 ]; then docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
{ printf '%q ' "$0" "$@"; echo; } >"$OUT/command.txt"
( while :; do echo "$(date -u +%FT%TZ) $(cat /proc/loadavg)"; sleep 2; done ) >"$OUT/loadavg.txt" 2>/dev/null &
LOAD_PID=$!
[ "$BACKEND" != tensorrt ] || nvidia-smi >"$OUT/nvidia_smi_start.txt" 2>&1
log "starting container $NAME (backend $BACKEND, ws $WS, gpu $SIM_GPU), output $OUT"
CREATED=1
TTAW_AW_QUIET=1 "${START[@]}" >/dev/null || { RC=4; die "could not start the container $NAME"; }

if [ "$BACKEND" = tt ]; then      # the server must answer before the planner is launched (inside the container: the name resolves on the ttaw network only there)
  log "checking $TT_URL/health from inside the container"
  sim_exec python3 -c 'import json, sys, urllib.request
url = sys.argv[1].rstrip("/") + "/health"
try:
    body = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=5).read().decode()
    ok = json.loads(body).get("status") == "ok"
except Exception as exc:
    body, ok = "%s: %s" % (type(exc).__name__, exc), False
print("GET %s -> %s" % (url, body.strip()[:300]))
sys.exit(0 if ok else 1)' "$TT_URL" </dev/null >"$OUT/tt_health.txt" 2>&1 || { cat "$OUT/tt_health.txt" >&2; refuse "the TT server at $TT_URL is not healthy (start it: scripts/tt/ttserve.sh start diffusion-planner --wait 1500 --attach-net ttaw)"; }
  log "$(cat "$OUT/tt_health.txt")"
fi

# ---- provenance (image, workspace, backend, GPU devices, scripts sha, reference sha, load)
sim_provenance
{
  echo "--- replay"
  echo "backend: $BACKEND   container: $NAME   tt_url: ${TT_URL:--}   rate: $RATE   compare: $COMPARE   workspace: $WS"
  echo "reference run: $RUN_DIR"
  echo "reference sha256 (bag db3 files, metadata, parameter dump):"
  (cd "$RUN_DIR" && sha256sum bag/*.db3 bag/metadata.yaml planner_params_dump.yaml 2>&1 | sed 's/^/  /')
  echo "scripts dir: $SD"
  echo "scripts sha256 of the files this run uses:"
  (cd "$SD" && sha256sum replay_bag.sh replay_inside.sh replay_planner.launch.xml compare_trajectories.py make_tt_param.py run.sh sim_common.sh cyclonedds_ttaw_unicast.xml ../env.sh 2>&1 | sed 's/^/  /')
  echo "scripts tree sha256 (sorted sha256 list of every file below the scripts dir): $(cd "$SD" && find . -type f -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)"
  if git -C "$SD" rev-parse --show-toplevel >/dev/null 2>&1; then
    echo "git: HEAD $(git -C "$SD" rev-parse HEAD 2>&1), uncommitted changes below the scripts dir: $(git -C "$SD" status --porcelain -- . 2>/dev/null | wc -l) file(s) (a live checkout, not a frozen copy)"
  else echo "git: the scripts dir is not inside a git checkout (a frozen copy)"; fi
  echo "host: $(hostname) nproc $(nproc) loadavg at start: $(cat /proc/loadavg)"
  echo "other ttaw-aw-* containers running at start:${stacks:- none}"
} >>"$OUT/provenance.txt" 2>&1
log "provenance: $(grep -m1 '^BASELINE' "$OUT/provenance.txt" || echo 'no BASELINE line')"

# ---- the replay
log "replay_inside.sh: ${INSIDE[*]}"
sim_exec "${INSIDE[@]}" </dev/null 2>&1 | tee "$OUT/replay_inside.console.txt"
rc=${PIPESTATUS[0]}
[ "$BACKEND" != tensorrt ] || nvidia-smi >"$OUT/nvidia_smi_end.txt" 2>&1
kill "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null; LOAD_PID=""
{
  echo "loadavg at end: $(cat /proc/loadavg)"
  awk '{ if (NF >= 4) { n++; s += $2; if (min == "" || $2 < min) min = $2; if ($2 > max) max = $2 } } END { if (n) printf "loadavg 1-min over the run (%d samples every 2 s): min %.2f mean %.2f max %.2f (host has %d logical CPUs)\n", n, min, s / n, max, '"$(nproc)"' }' "$OUT/loadavg.txt"
  echo "replay_inside.sh exit code: $rc"
} >>"$OUT/provenance.txt"

# ---- what happened, in a few lines (host side; reads the JSON the container wrote)
python3 -I - "$OUT" "$rc" <<'PY' | tee "$OUT/summary.txt"
import json, os, sys
out, rc = sys.argv[1], sys.argv[2]
print("replay summary (%s), replay_inside.sh exit code %s" % (out, rc))
p = os.path.join(out, "compare_vs_ref.json")
if not os.path.isfile(p):
    print("  no compare_vs_ref.json (--no-compare, or the replay produced no candidate trajectories)")
    sys.exit(0)
d = json.load(open(p))
for label, b in d["bags"].items():
    if label == d["ref"]["label"]:
        continue
    it, pt, cp = b["inference_time_ms"], b["processing_time_ms"], b.get("candidate_period_ms", {})
    print("  %s: %d frames; inference_time_ms p50/p95/p99/max %s/%s/%s/%s; processing_time_ms p50/p95/p99/max %s/%s/%s/%s; candidate period ms p50/p99/max %s/%s/%s" % (
        label, b["frames"], *(it.get(k) for k in ("p50", "p95", "p99", "max")), *(pt.get(k) for k in ("p50", "p95", "p99", "max")),
        cp.get("p50"), cp.get("p99"), cp.get("max")))
    if "inference_status" in b:
        print("  inference_status: %s" % json.dumps(b["inference_status"]["levels"]))
for c in d["comparisons"]:
    for key, pair in c["pairings"].items():
        m = pair["metrics"]
        if not pair["compared"]:
            print("  %s, %s pairing: matched %d, nothing compared" % (c["name"], key, pair["matched"]))
            continue
        print("  %s, %s pairing: matched %d (%s only %d, %s only %d); pos max p50/p95/max %s/%s/%s m; crosstrack max p95/max %s/%s m; turn agree %d of %d; stop/go agree %d of %d" % (
            c["name"], key, pair["matched"], c["a"], pair["%s_only" % c["a"]], c["b"], pair["%s_only" % c["b"]],
            m["pos_max_m"]["p50"], m["pos_max_m"]["p95"], m["pos_max_m"]["max"], m["crosstrack_max_m"]["p95"], m["crosstrack_max_m"]["max"],
            pair["turn_command_in_candidate"]["agree"], pair["turn_command_in_candidate"]["compared"], pair["stop_go"]["agree"], pair["stop_go"]["compared"]))
PY
log "done (exit $rc); output $OUT"
exit "$rc"
