#!/usr/bin/env bash
# replay_yolox.sh - Phase 3b replay of a recorded camera bag into a STANDALONE YOLOX node (host side), and the comparison of replays (mirror of replay_cp.sh).
#
# The input bag is a YOLOX camera bag of the converter ($TTAW_HOME/data/bags/pandaset_<seq>_yolox_<camera>, scripts/autoware/pandaset_to_bag.py --track yolox: 80 frames
# of one camera at 10 Hz on /sensing/camera/camera0/image_rect_color). This script starts ONE container, plays the image topic into a standalone node
# (replay_yolox_inside.sh, replay_yolox.launch.xml = the stock launch of autoware_tensorrt_yolox) and records the node's outputs (objects, mask, timing topics).
# compare_yolox.py then compares the outputs of two runs. The replay runs on WALL time: no /clock, no use_sim_time (docs/phase3/yolox-design.md 6.8).
#   --backend tt         the node runs in a --no-gpu container (no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty), workspace $TTAW_HOME/aw_ws_tt (patched YOLOX package,
#                        patch 0003), parameter file made with make_tt_yolox_param.py from the stock yolox_s_plus_opt.param.yaml, inference on the TT server (--tt-url)
#   --backend tensorrt   the node runs in a GPU container with the PREBUILT package of the image (no overlay: a private empty workspace, so aw_ws is never written to).
#                        --stack patched runs the PATCHED package with backend tensorrt instead (GPU, aw_ws_tt): the regression test that the patch left the stock path alone
#                        TensorRT int8 is deterministic (docs/phase3/yolox-design.md B3): two same-input TensorRT replays are identical, the noise floor of the comparison is
#                        therefore NOT a TensorRT repeat but the fp32 reference (ref_yolox_cpu.py), see phase3b_report.py
#
# USAGE
#   scripts/autoware/replay_yolox.sh IN_BAG --backend tensorrt|tt [--stack prebuilt|patched] [--out DIR] [--label L] [--tt-url URL] [--tt-timeout-ms N]
#                                    [--tt-image-format jpeg|npy] [--tt-jpeg-quality N] [--name NAME] [--rate R] [--delay S] [--param-ref DIR|FILE] [--in-topic T] [--dry-run]
#   scripts/autoware/replay_yolox.sh --compare --out DIR --run LABEL=PATH [--run LABEL=PATH ...] [--pair B:A[:cross|noise|floor|other] ...] [--input-bag BAG] [--name NAME] [--dry-run]
#     IN_BAG      input bag directory (metadata.yaml inside), mounted read-only
#     --stack     prebuilt (default for tensorrt: the image's package) or patched (default and only choice for tt: the staging workspace aw_ws_tt)
#     --out DIR   output directory (must not exist or be empty). Default $TTAW_HOME/logs/replay_yolox/<UTC>_<input>_<backend>[_<label>]
#     --label L   suffix of the default output directory
#     --tt-url    server URL for --backend tt as seen from the container (default http://tt-model-yolox-p150-clip6:20000, the real server on the docker network ttaw
#                 after `ttserve.sh start yolox --attach-net ttaw`). Checked before anything is launched: GET /health must say status ok and model yolox-p150
#     --tt-timeout-ms N   tt.request_timeout_ms of the node (default: the node's own default, 100)
#     --tt-image-format   tt.image_format: jpeg (default of the node: the rate pass) or npy (lossless: the accuracy pass, use --rate 0.2 --tt-timeout-ms 500)
#     --tt-jpeg-quality N tt.jpeg_quality (default of the node: 95)
#     --warmup N  (tt) N warm-up requests (the first frame of the bag, as the node would send it) before the node starts (default 2, 0 = none; written to warmup.txt): a fresh
#                 server answers its first request slowly and a 100 ms deadline would lose the first frames to the client's drain guard
#     --name      container name (default ttaw-p3b-replay; must start with ttaw- and not with ttaw-aw-)
#     --rate R    bag play rate (default 1.0 = real time; only 1.0 gives meaningful rate figures)
#     --delay S   seconds the bag player sleeps before the first message (default 3: DDS discovery of the late joining player)
#     --param-ref the output directory (or the yolox_params_effective.yaml) of an earlier replay: the parameter reference of param_check.txt
#                 (use the first TensorRT replay for every TT replay: the parameters must be equal except backend and tt.*)
#     --in-topic  image topic of the bag when it is not the stock /sensing/camera/camera0/image_rect_color (remapped by the player)
#     --launch F  launch file inside the container instead of replay_yolox.launch.xml (plumbing tests with a stand-in node only)
#     --dry-run   check the arguments and print the container commands, start nothing (no docker run, no GPU or server access)
#     --compare   no replay: start a --no-gpu container and run compare_yolox.py on the given runs; writes compare.json, compare.md and csv/ to --out.
#                 PATH is a replay output directory (with replay_bag/), a bag directory, or a run file directory (yolox_run.json: ref_yolox_cpu.py, compare_yolox.py dump).
#                 --input-bag BAG: the camera bag that was played (its image stamps give the frames that should come out)
# Preflight (exit 3 and nothing started when it fails): no container of that name; tensorrt: no compute process on the GPU and the model files exist; tt: the server
#   answers as above; no other ttaw-aw-* container running (TTAW_SIM_ALLOW_OTHER_STACKS=1 turns that into a recorded warning: the host CPU is shared, timing-sensitive
#   runs should be alone) and no other replay container. The container is ALWAYS removed on exit (trap).
# Output directory: provenance.txt (image, workspace, backend, GPU devices present or not, YOLOX package state and binary sha256, input bag sha256, scripts sha256, git
#   state, load average), loadavg.txt, gpu_apps_host.txt (tt: host compute apps and the container pids every 3 s), replay_bag/ (the node outputs), node.log,
#   node_log_summary.txt, param_check.txt, topic_info.txt, replay_meta.json, replay_yolox_inside.console.txt, summary.txt.
# Long runs: start this script from a FROZEN COPY of the scripts directory (phase3b_matrix.sh does): bash reads scripts lazily and the container mounts the dir.
# Exit codes: 0 done; 2 usage; 3 preflight refused; 4 container start failed; otherwise the exit code of replay_yolox_inside.sh (see its header).
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SD/sim_common.sh"      # env.sh (real rootless docker), sim_exec, sim_dds_env
# shellcheck source=p3_common.sh
source "$SD/p3_common.sh"       # p3_gpu_sampler_start/stop, p3_scripts_provenance
# shellcheck source=p3b_common.sh
source "$SD/p3b_common.sh"      # p3b_tt_health, p3b_yolox_provenance

CMP_BAG=""; IN_BAG=""; BACKEND=""; STACK=""; OUT=""; LABEL=""; TT_URL=""; TT_TIMEOUT=""; TT_FORMAT=""; TT_QUALITY=""; WARMUP=2; NAME=""; RATE=1.0; DELAY=3; PARAM_REF=""; IN_TOPIC=""; LAUNCH=""
DRY=0; MODE=replay; RUNS=(); PAIRS=()
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "replay_yolox.sh: $*" >&2; exit "${RC:-2}"; }
refuse() { echo "replay_yolox.sh: REFUSED: $*" >&2; exit 3; }
log() { echo "[replay_yolox $(date -u +%H:%M:%S)] $*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --stack) STACK="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --tt-timeout-ms) TT_TIMEOUT="${2:?}"; shift 2 ;;
    --tt-image-format) TT_FORMAT="${2:?}"; shift 2 ;;
    --tt-jpeg-quality) TT_QUALITY="${2:?}"; shift 2 ;;
    --warmup) WARMUP="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --delay) DELAY="${2:?}"; shift 2 ;;
    --param-ref) PARAM_REF="${2:?}"; shift 2 ;;
    --in-topic) IN_TOPIC="${2:?}"; shift 2 ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --compare) MODE=compare; shift ;;
    --run) RUNS+=("${2:?}"); shift 2 ;;
    --pair) PAIRS+=("${2:?}"); shift 2 ;;
    --input-bag) CMP_BAG="${2:?}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option '$1' (see --help)" ;;
    *) [ -z "$IN_BAG" ] || die "more than one IN_BAG ('$IN_BAG', '$1')"; IN_BAG="$1"; shift ;;
  esac
done
[[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--rate must be a positive number"
[[ "$DELAY" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--delay must be a non-negative number"
[ -z "$TT_TIMEOUT" ] || [[ "$TT_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || die "--tt-timeout-ms must be a positive integer"
[ -z "$TT_FORMAT" ] || case "$TT_FORMAT" in jpeg|npy) ;; *) die "--tt-image-format jpeg|npy" ;; esac
[ -z "$TT_QUALITY" ] || { [[ "$TT_QUALITY" =~ ^[0-9]+$ ]] && [ "$TT_QUALITY" -ge 1 ] && [ "$TT_QUALITY" -le 100 ]; } || die "--tt-jpeg-quality must lie in 1..100"
[[ "$WARMUP" =~ ^[0-9]+$ ]] || die "--warmup must be a non-negative integer"
[ -z "$IN_TOPIC" ] || [[ "$IN_TOPIC" =~ ^/[A-Za-z0-9_/.-]+$ ]] || die "--in-topic must be a topic name"
name_ok() { [[ "$1" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$1" =~ ^ttaw-aw- ]] || die "container name '$1' must match ^ttaw-... and must not start with ttaw-aw- (those are the simulator stacks)"; }
exists() { docker inspect "$1" >/dev/null 2>&1; }
empty_dir() { [ ! -e "$1" ] || { [ -d "$1" ] && [ -z "$(ls -A "$1" 2>/dev/null)" ]; }; }
q() { printf '%q ' "$@"; echo; }

# =================================================================================================== compare mode
if [ "$MODE" = compare ]; then
  [ -n "$OUT" ] || die "--compare needs --out DIR"
  [ "${#RUNS[@]}" -ge 2 ] || die "--compare needs at least two --run LABEL=PATH"
  [ -n "$NAME" ] || NAME=ttaw-p3b-compare
  name_ok "$NAME"
  mounts=(); cargs=()
  for r in "${RUNS[@]}"; do
    [[ "$r" == *=* ]] || die "--run wants LABEL=PATH, got '$r'"
    l="${r%%=*}"; p="${r#*=}"
    [[ "$l" =~ ^[A-Za-z0-9_.-]+$ ]] || die "label '$l' must match [A-Za-z0-9_.-]+"
    if [ -f "$p/yolox_run.json" ]; then :
    elif [ -f "$p/replay_bag/metadata.yaml" ]; then :       # the replay output directory: compare_yolox.py reads replay_bag/ and topic_info.txt next to it
    elif [ ! -f "$p/metadata.yaml" ]; then die "$p is neither a replay output directory (replay_bag/metadata.yaml), a bag directory nor a run file directory (yolox_run.json)"; fi
    p="$(readlink -f "$p")"
    mounts+=(-v "$p:/ttaw_cmp/$l:ro"); cargs+=(--run "$l=/ttaw_cmp/$l")
  done
  if [ -n "$CMP_BAG" ]; then [ -f "$CMP_BAG/metadata.yaml" ] || die "--input-bag $CMP_BAG is not a bag directory"; mounts+=(-v "$(readlink -f "$CMP_BAG"):/ttaw_cmp_in:ro"); cargs+=(--input-bag /ttaw_cmp_in); fi
  for p in "${PAIRS[@]}"; do cargs+=(--pair "$p"); done
  empty_dir "$OUT" || die "--out $OUT exists and is not empty"
  CMD=("$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$TTAW_HOME/aw_ws_tt" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" "${mounts[@]}" -v "$OUT:/ttaw_out" --
       python3 /ttaw_scripts/compare_yolox.py "${cargs[@]}" --json /ttaw_out/compare.json --md /ttaw_out/compare.md --csv /ttaw_out/csv --quiet)
  if [ "$DRY" = 1 ]; then q "${CMD[@]}"; exit 0; fi
  exists "$NAME" && refuse "container $NAME exists"
  mkdir -p "$OUT"; q "${CMD[@]}" >"$OUT/compare_command.txt"
  TTAW_AW_QUIET=1 "${CMD[@]}" </dev/null 2>&1 | tee "$OUT/compare_console.txt"
  rc=${PIPESTATUS[0]}
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  [ "$rc" != 0 ] || log "wrote $OUT/compare.md and compare.json"
  exit "$rc"
fi

# =================================================================================================== replay mode
[ -n "$IN_BAG" ] || die "IN_BAG missing (see --help)"
[ -f "$IN_BAG/metadata.yaml" ] || die "$IN_BAG/metadata.yaml not found: IN_BAG is a rosbag2 directory (pandaset_to_bag.py --track yolox output)"
IN_BAG="$(readlink -f "$IN_BAG")"
INB="$(basename "$IN_BAG")"
case "$BACKEND" in tensorrt|tt) ;; *) die "--backend tensorrt|tt is required" ;; esac
[ -n "$STACK" ] || { [ "$BACKEND" = tt ] && STACK=patched || STACK=prebuilt; }
case "$STACK" in prebuilt|patched) ;; *) die "--stack prebuilt|patched" ;; esac
[ "$BACKEND" != tt ] || [ "$STACK" = patched ] || die "--backend tt needs the patched package (--stack patched)"
[ -z "$LAUNCH" ] || [[ "$LAUNCH" =~ ^/ttaw_scripts/[A-Za-z0-9._/-]+$ ]] || die "--launch must be a path inside the container below /ttaw_scripts/"
MODEL_DIR="$AUTOWARE_DATA/ml_models/tensorrt_yolox"
if [ "$BACKEND" = tt ]; then
  [ -n "$TT_URL" ] || TT_URL="$P3B_DEFAULT_URL"
  [[ "$TT_URL" =~ ^https?://[A-Za-z0-9._-]+(:[0-9]+)?(/[A-Za-z0-9._/-]*)?$ ]] || die "--tt-url '$TT_URL' is not http(s)://host[:port][/path]"
  SIM_GPU=0
else
  [ -z "$TT_URL" ] || die "--tt-url needs --backend tt"
  [ -z "$TT_TIMEOUT" ] || die "--tt-timeout-ms needs --backend tt"
  [ -z "$TT_FORMAT" ] || die "--tt-image-format needs --backend tt"
  [ -z "$TT_QUALITY" ] || die "--tt-jpeg-quality needs --backend tt"
  SIM_GPU=1
fi
if [ "$STACK" = patched ]; then
  WS="$TTAW_HOME/aw_ws_tt"
  [ -d "$WS/install/autoware_tensorrt_yolox" ] || die "$WS/install/autoware_tensorrt_yolox missing: scripts/autoware/build_yolox_node.sh"
else
  WS="$TTAW_HOME/tmp/ws_yolox_prebuilt"      # empty: the node is the image's prebuilt package, nothing of the baseline workspace is mounted or written
  [ "$DRY" = 1 ] || mkdir -p "$WS"
fi
[ -n "$NAME" ] || NAME=ttaw-p3b-replay
name_ok "$NAME"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/replay_yolox/$(date -u +%Y%m%dT%H%M%SZ)_${INB}_${BACKEND}${LABEL:+_$LABEL}"
for f in label.txt semseg_color_map.csv yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx; do [ -f "$MODEL_DIR/$f" ] || die "$MODEL_DIR/$f missing (scripts/data/fetch_ml_models.sh)"; done
if [ "$BACKEND" = tensorrt ]; then
  [ -f "$MODEL_DIR/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.engine" ] || log "NOTE: no TensorRT engine in $MODEL_DIR: the node will build one (minutes; scripts/autoware/build_trt_engines.sh --models yolox does it beforehand)"
fi
empty_dir "$OUT" || die "--out $OUT exists and is not empty"
PREF_MOUNT=(); PREF_ARG=()
if [ -n "$PARAM_REF" ]; then
  if [ -d "$PARAM_REF" ]; then [ -f "$PARAM_REF/yolox_params_effective.yaml" ] || die "--param-ref $PARAM_REF has no yolox_params_effective.yaml"; PREF_MOUNT=(-v "$(readlink -f "$PARAM_REF"):/ttaw_pref:ro")
  elif [ -f "$PARAM_REF" ]; then PREF_MOUNT=(-v "$(dirname "$(readlink -f "$PARAM_REF")"):/ttaw_pref:ro"); PREF_ARG=(--param-ref "/ttaw_pref/$(basename "$PARAM_REF")")
  else die "--param-ref $PARAM_REF is neither a directory nor a file"; fi
fi
SIM_NAME="$NAME"; SIM_WS="$WS"; SIM_RUN_DIR="$OUT"; SIM_RUN_CDIR=/ttaw_out; SIM_DDS=unicast
sim_dds_env      # SIM_ENV: CYCLONEDDS_URI (and CUDA_VISIBLE_DEVICES= for the --no-gpu container)

GPU_ARGS=(); [ "$SIM_GPU" = 1 ] || GPU_ARGS=(--no-gpu)
ENV_ARGS=(); for v in "${SIM_ENV[@]}"; do ENV_ARGS+=(-e "$v"); done
START=("$SD/run.sh" --detach --name "$NAME" --ws "$WS" "${GPU_ARGS[@]}" "${ENV_ARGS[@]}" -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" -v "$IN_BAG:/ttaw_in:ro" "${PREF_MOUNT[@]}" -v "$OUT:/ttaw_out")
INSIDE=(bash /ttaw_scripts/replay_yolox_inside.sh --backend "$BACKEND" --rate "$RATE" --delay "$DELAY" "${PREF_ARG[@]}")
[ "$BACKEND" != tt ] || INSIDE+=(--tt-url "$TT_URL")
[ -z "$TT_TIMEOUT" ] || INSIDE+=(--tt-timeout-ms "$TT_TIMEOUT")
[ -z "$TT_FORMAT" ] || INSIDE+=(--tt-image-format "$TT_FORMAT")
[ -z "$TT_QUALITY" ] || INSIDE+=(--tt-jpeg-quality "$TT_QUALITY")
[ -z "$IN_TOPIC" ] || INSIDE+=(--in-topic "$IN_TOPIC")
[ -z "$LAUNCH" ] || INSIDE+=(--launch "$LAUNCH")
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "input bag: $IN_BAG   backend: $BACKEND   stack: $STACK   workspace: $WS   out: $OUT   container: $NAME   gpu: $SIM_GPU   tt url: ${TT_URL:--}   tt timeout: ${TT_TIMEOUT:-node default}   tt format: ${TT_FORMAT:-node default}"
  q "${START[@]}"
  q TTAW_AW_QUIET=1 "$SD/run.sh" --name "$NAME" --exec "${ENV_ARGS[@]}" -- "${INSIDE[@]}"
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
  p3_gpu_sampler_stop
  if [ "$CREATED" = 1 ]; then docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
{ printf '%q ' "$0" "$@"; echo; } >"$OUT/command.txt"
( while :; do echo "$(date -u +%FT%TZ) $(cat /proc/loadavg)"; sleep 2; done ) >"$OUT/loadavg.txt" 2>/dev/null &
LOAD_PID=$!
[ "$BACKEND" != tensorrt ] || nvidia-smi >"$OUT/nvidia_smi_start.txt" 2>&1
log "starting container $NAME (backend $BACKEND, stack $STACK, ws $WS, gpu $SIM_GPU), output $OUT"
CREATED=1
TTAW_AW_QUIET=1 "${START[@]}" >/dev/null || { RC=4; die "could not start the container $NAME"; }

if [ "$BACKEND" = tt ]; then      # the server must answer before the node is launched (inside the container: the name resolves on the ttaw network only there)
  log "checking $TT_URL (health, info) from inside the container"
  p3b_tt_health "$TT_URL" || { cat "$OUT/tt_health.txt" >&2; refuse "the TT server at $TT_URL is not healthy or is not model yolox-p150 (start it: scripts/tt/ttserve.sh start yolox --wait 1500 --attach-net ttaw)"; }
  log "$(tr '\n' ' ' <"$OUT/tt_health.txt" | cut -c1-300)"
  if [ "$WARMUP" -gt 0 ]; then
    p3b_tt_warm "$TT_URL" "$WARMUP" || log "WARNING: a warm-up request failed (see $OUT/warmup.txt)"
    log "$(tr '\n' ' ' <"$OUT/warmup.txt" 2>/dev/null | cut -c1-300)"
  fi
  p3_gpu_sampler_start      # the GPU-hidden evidence from the host side: compute apps the host sees and the host pids of the container, every 3 s
fi

# ---- provenance (image, workspace, backend, GPU devices, YOLOX package state, input and scripts sha, load)
{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "image: $(docker inspect -f '{{.Config.Image}} {{.Image}}' "$NAME" 2>/dev/null)"
  echo "ws: $WS   stack: $STACK"
  echo "dds: $SIM_DDS ${SIM_ENV[*]:-}"
  if [ "$SIM_GPU" = 1 ]; then echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null)"
  else echo "gpu: none (container started with --no-gpu; the host GPU is not used)"; fi
  echo "CUDA_VISIBLE_DEVICES in container: [$(sim_exec bash -c 'echo ${CUDA_VISIBLE_DEVICES-unset}')]"
  [ "$SIM_GPU" = 1 ] || echo "nvidia device nodes in container: [$(sim_exec bash -c 'ls /dev/nvidia* 2>/dev/null | paste -sd" " -')]"
  echo "--- replay"
  echo "tt warm-up requests before the node starts: $([ "$BACKEND" = tt ] && echo "$WARMUP" || echo n/a)"
  echo "backend: $BACKEND   container: $NAME   tt_url: ${TT_URL:--}   tt_timeout_ms_requested: ${TT_TIMEOUT:-node default}   tt_image_format_requested: ${TT_FORMAT:-node default}   tt_jpeg_quality_requested: ${TT_QUALITY:-node default}   rate: $RATE   delay: $DELAY   workspace: $WS"
  echo "model dir: $MODEL_DIR"
  ls -la "$MODEL_DIR"/*.engine 2>/dev/null | sed 's/^/  engine: /'
  echo "input bag: $IN_BAG"
  echo "input bag sha256 (db3 files and metadata):"
  (cd "$IN_BAG" && sha256sum ./*.db3 metadata.yaml 2>&1 | sed 's/^/  /')
  p3b_yolox_provenance
  p3_scripts_provenance replay_yolox.sh replay_yolox_inside.sh replay_yolox.launch.xml compare_yolox.py make_tt_yolox_param.py p3_param_check.py p3b_common.sh
  echo "host: $(hostname) nproc $(nproc) loadavg at start: $(cat /proc/loadavg)"
  echo "other ttaw-aw-* containers running at start:${stacks:- none}"
} >"$OUT/provenance.txt" 2>&1
log "provenance written: $(grep -m1 '^  universe HEAD' "$OUT/provenance.txt" || echo 'no package git state')"

# ---- the replay
log "replay_yolox_inside.sh: ${INSIDE[*]}"
sim_exec "${INSIDE[@]}" </dev/null 2>&1 | tee "$OUT/replay_yolox_inside.console.txt"
rc=${PIPESTATUS[0]}
[ "$BACKEND" != tensorrt ] || nvidia-smi >"$OUT/nvidia_smi_end.txt" 2>&1
kill "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null; LOAD_PID=""
p3_gpu_sampler_stop
{
  echo "loadavg at end: $(cat /proc/loadavg)"
  awk '{ if (NF >= 4) { n++; s += $2; if (min == "" || $2 < min) min = $2; if ($2 > max) max = $2 } } END { if (n) printf "loadavg 1-min over the run (%d samples every 2 s): min %.2f mean %.2f max %.2f (host has %d logical CPUs)\n", n, min, s / n, max, '"$(nproc)"' }' "$OUT/loadavg.txt"
  echo "replay_yolox_inside.sh exit code: $rc"
} >>"$OUT/provenance.txt"

# ---- what happened, in a few lines (host side; reads the JSON the container wrote)
python3 -I - "$OUT" "$rc" <<'PY' | tee "$OUT/summary.txt"
import json, os, sys
out, rc = sys.argv[1], sys.argv[2]
print("replay summary (%s), replay_yolox_inside.sh exit code %s" % (out, rc))
p = os.path.join(out, "replay_meta.json")
if not os.path.isfile(p):
    print("  no replay_meta.json (the container script stopped before the summary)")
    sys.exit(0)
m = json.load(open(p))
print("  backend %s: %d input images, %d objects messages and %d masks recorded, player exit code %s" % (m["backend"], m["frames_in"], m["objects_out"], m["masks_out"], m["play_exit_code"]))
if m.get("failed"):
    print("  FAILED (container-side rc %s, node failed: %s): %s" % (m["failed"]["rc"], "yes" if m["failed"]["sut"] else "no", m["failed"]["reason"]))
c = m.get("node_log_counts")
if c is None:
    print("  node.log: none (the run stopped before the node was started)")
else:
    print("  node.log: ERROR %s, WARN %s, process_died %s, cuda_error %s, detection_failed %s, no_reply %s, to_down %s, probation_failed %s" % tuple(
        c.get(k) for k in ("error", "warn", "process_died", "cuda_error", "detection_failed", "no_reply", "to_down", "probation_failed")))
PY
log "done (exit $rc); output $OUT"
exit "$rc"
