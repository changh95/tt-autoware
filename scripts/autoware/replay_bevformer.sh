#!/usr/bin/env bash
# replay_bevformer.sh - Phase 3d replay of a recorded SIX-CAMERA bag into a STANDALONE BEVFormer node (autoware_tensorrt_bevformer), host side (mirror of replay_bevdet.sh).
#
# The input bag is a BEVFormer bag of the converter ($TTAW_HOME/data/bags/pandaset_<seq>_bevformer, scripts/autoware/pandaset_to_bag.py --track bevformer: 16 key frames at 2 Hz of
# six 1600x900 bgr8 cameras on /nuscenes/<CAM>/image, camera_info repeated during a 10 s lead-in, a static TF stored 3 s before, the dynamic world -> base_link TF and the can_bus
# KinematicState; NO /clock). This script starts ONE container, starts the node first (replay_bevformer_inside.sh, replay_bevformer.launch.xml = the stock launch + use_sim_time) and
# waits for its ready line, plays the WHOLE bag with the player making the clock (ros2 bag play, clock option at 100 Hz; never --start-offset: it swallows the transient-local /tf_static)
# and records the node's output /tensorrt_bevformer/output_boxes (a rosbag2 in the format compare_detections.py reads, plus bevdet_recorder.py's jsonl, REUSED: same message type,
# the topic is an argument; it records the full-precision fields, the classification probability (the score of this node) and a receive time per message).
#   --backend tensorrt   the node runs in a GPU container. --stack prebuilt (default): the image's PREBUILT node (the as-deployed baseline, a private empty workspace, aw_ws is never
#                        touched); --stack patched: the PATCHED package of the workspace given by --ws (default $TTAW_HOME/aw_ws_tt) with backend tensorrt (the regression run)
#   --backend tt         HOOK for the tt backend (lane D: patch 0005, its parameter-file maker): the node runs in a --no-gpu container (no /dev/nvidia*, CUDA_VISIBLE_DEVICES empty),
#                        workspace --ws (default $TTAW_HOME/aw_ws_tt when the package is installed there, else the private $TTAW_HOME/tmp/p3d/ws_bevformer), parameter file --param-file
#                        (backend, tt.server_url, tt.request_timeout_ms, tt.image_format, tt.jpeg_quality, tt.stream_id ...). The harness passes the file through unchanged
#   --no-gpu             with --backend tensorrt: the NEGATIVE CONTROL (the stock node in a container without GPU must fail on CUDA)
#
# THE GUARD. The stock node is not patched; the harness guards instead: after every TensorRT attempt bevformer_trt_guard.py judges the recorded output, and an attempt that does not give
# N outputs (N = key frames - 1 = 15) or whose output is empty after frame 0 is DISCARDED and the node is restarted (new attempt, same container, whole bag again). Every attempt is kept
# under attempts/aK/ with its verdict, and retries.json counts and records every retry. At most --max-attempts attempts (default 10); with none accepted the run fails (exit 8). A tt run
# is NEVER retried (an empty or short TT output is a result); its verdict is recorded. Whether the stock BEVFormer node needs the guard at all is what bevformer_trt_smoke.sh counts
# (docs/phase3/bevformer-baseline.md): the guard stays on because it is cheap and its retries are counted, not hidden.
# No CUDA JIT cache: the plugin library of the node carries sm_120 binaries (cuobjdump), there is no first-frame JIT delay.
#
# USAGE
#   scripts/autoware/replay_bevformer.sh IN_BAG --backend tensorrt|tt [--stack prebuilt|patched] [--ws DIR] [--precision fp16|fp32] [--score-threshold X] [--out DIR] [--label L]
#        [--param-file F] [--tt-url URL] [--rate R] [--clock-hz H] [--delay S] [--settle S] [--max-attempts N] [--no-image-probe] [--no-gpu] [--dds unicast|relaxed|fastrtps]
#        [--name NAME] [--launch F] [--ready-regex RE] [--expect N] [--node-env K=V] [--ref-time-source now|front_stamp] [--node-param K=V] [--ws-install-ro] [--record-debug] [--dry-run]
#     IN_BAG            input bag directory (metadata.yaml inside), mounted read-only
#     --precision       fp16 (default: the node's own) or fp32; the engine file must exist (the harness does not build engines: bevformer_trt_smoke.sh does)
#     --score-threshold post_process_params.score_thre of the node (stock 0.2; the accuracy pass runs both backends at 0.1); written into the parameter file copy
#     --param-file      a ready parameter file, passed through unchanged (the tt hook); excludes --precision / --score-threshold (they would be ignored): refused
#     --tt-url          backend tt: read-only GET /health and /info of the server before anything starts (the node does its own warm-up); the node's URL is in the param file
#     --clock-hz H      rate of the /clock the player publishes (default 100; 1000 shrinks the jitter of the node's reference time, bevformer-bag.md 6a)
#     --rate R          bag play rate (default 1.0 = the 2 Hz of the bag; the lossless TT pass uses 0.2)
#     --delay S         seconds the bag player sleeps before its first message (default 3: DDS discovery of the late joining player)
#     --settle S        seconds after the player ended before the recorders stop (default 4; a slow TT pass needs its deadline)
#     --max-attempts N  TensorRT attempts including the first (default 10)
#     --node-env K=V    extra environment variable of the node process (repeatable; MALLOC_PERTURB_=1 exposes uninitialised heap memory: a test of the guard)
#     --ref-time-source S   (--stack patched) the ref_time_source parameter of the patched node (patch 0005): now = the stock behaviour (TF reference time = the node's clock at the callback; also what
#                       the node does without the parameter) or front_stamp (the front camera's stamp: deterministic, decision L3 of docs/phase3/bevformer-decisions.md). Written as a top-level key into the
#                       copy of the stock parameter file and CHECKED on the running node (ros2 param get; exit 3 when it is not set): the prebuilt node does not declare the parameter and would ignore it
#                       silently, so the option is refused with --stack prebuilt. Absent: nothing is written (the node's own default applies, = now)
#     --node-param K=V  generic form of the above, repeatable; accepted: ref_time_source=now|front_stamp and backend=tensorrt|trt (an EXPLICIT backend: the patched node's default is tensorrt anyway).
#                       Refused together with --param-file (that file is passed through unchanged: put the keys in it) and with --stack prebuilt
#     --ws-install-ro   (--stack patched) bind the workspace's install/ read-only over /ws/install in the container, so that nothing a replay does can write into the installed packages of the
#                       workspace (the owner's simulator runs from aw_ws_tt/install). Off by default (unchanged behaviour)
#     --ready-regex RE  the node log line the replay waits for before it starts the bag player. Default (both backends): 'BEVFormer Node Initialization Complete', printed right after the node's start. The
#                       former default for --backend tt, 'bevformer tt: ready', is printed only after the node's warm-up request, which the node sends only after it has the six camera_info and the static TF,
#                       i.e. after the player has started the lead-in: waiting for it before starting the player is a DEADLOCK (300 s, then exit 4; decision O5 of docs/phase3/bevformer-matrix.md). With
#                       the default the warm-up happens inside the bag's 10 s lead-in, and the inside script says at the end of the play whether `bevformer tt: ready` was logged. An explicit RE still wins
#     --record-debug    (--backend tt; off by default = the behaviour before this option existed) also record the node's four per-request debug topics /tensorrt_bevformer/debug/tt/{encode_ms,
#                       roundtrip_ms, server_total_ms, request_bytes} to debug.jsonl, with a receive time per value (bevformer_debug_recorder.py; decision L12 of docs/phase3/bevformer-decisions.md: the
#                       evidence that was missing when a late output of the BEVDet session could not be located). replay_meta.json then has `debug_topic_lines`. It also starts a HOST pressure sampler (decision O8):
#                       /proc/pressure/cpu and /proc/loadavg at 10 Hz into pressure.jsonl (bevformer_debug_recorder.py --pressure-out: its own process, nice 19, no ROS, off the measurement path)
# Preflight (exit 3 and nothing started when it fails): no container of that name; tensorrt: no compute process on the GPU (TTAW_P3D_ALLOW_GPU_BUSY=1 overrides, recorded) and the ONNX and
#   the engine of the precision exist; no other replay container; no other ttaw-aw-* container running unless TTAW_SIM_ALLOW_OTHER_STACKS=1 (the owner's RViz container is one: a
#   recorded warning). The container is ALWAYS removed on exit (trap).
# Output directory (--out, default $TTAW_HOME/logs/replay_bevformer/<UTC>_<bag>_<backend>_<precision>_t<thr>[_label]): command.txt, provenance.txt, loadavg.txt, gpu_apps_host.txt (tt),
#   attempts/<a1..>/ (every attempt's files incl. verdict.json), retries.json, and of the ACCEPTED attempt (copied up): replay_bag/ (compare_detections.py format, storage time = wall
#   receive time), bboxes.jsonl, images.jsonl, node.log, node_log_at_end_of_play.txt, replay_meta.json, bevformer_param.yaml, bevformer_params_effective.yaml, topic_info.txt;
#   run_meta.json, summary.txt, summary.json (bevformer_trt_guard.py summary).
# Exit codes: 0 done and accepted; 2 usage; 3 preflight refused; 4 container start failed; 8 no attempt accepted by the guard (tensorrt); 9 the node died before producing anything in three
#   attempts in a row (setup fault); otherwise the exit code of replay_bevformer_inside.sh for a tt run (see its header).
# Long runs: start this script from a FROZEN COPY of the scripts directory (bevformer_trt_prep.sh does): bash reads scripts lazily and the container mounts the dir.
# There is no --compare mode: the host-side tool is bevformer_trt_guard.py compare (jsonl, classification probability as the score); the card-rule comparison is lane C's compare tool.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SD/sim_common.sh"      # env.sh (real rootless docker), sim_exec, sim_dds_env
# shellcheck source=p3_common.sh
source "$SD/p3_common.sh"       # p3_gpu_sampler_start/stop, p3_scripts_provenance
# shellcheck source=p3d_common.sh
source "$SD/p3d_common.sh"      # p3d_tt_health, p3d_bevformer_provenance, p3d_engine_path

IN_BAG=""; BACKEND=""; STACK=""; PREC=""; THR=""; OUT=""; LABEL=""; PARAM_FILE=""; TT_URL=""; RATE=1.0; DELAY=3; SETTLE=""; MAXA=10; PROBE=1; NOGPU=0; DDS=unicast
NAME=""; LAUNCH=""; READY_RE=""; EXPECT=""; NODE_ENV=(); DRY=0; WSARG=""; CLOCK_HZ=100; NODE_PARAMS=(); INSTALL_RO=0; RECORD_DEBUG=0
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "replay_bevformer.sh: $*" >&2; exit "${RC:-2}"; }
refuse() { echo "replay_bevformer.sh: REFUSED: $*" >&2; exit 3; }
log() { echo "[replay_bevformer $(date -u +%H:%M:%S)] $*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --stack) STACK="${2:?}"; shift 2 ;;
    --ws) WSARG="${2:?}"; shift 2 ;;
    --precision) PREC="${2:?}"; shift 2 ;;
    --score-threshold) THR="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --label) LABEL="${2:?}"; shift 2 ;;
    --param-file) PARAM_FILE="${2:?}"; shift 2 ;;
    --tt-url) TT_URL="${2:?}"; shift 2 ;;
    --rate) RATE="${2:?}"; shift 2 ;;
    --delay) DELAY="${2:?}"; shift 2 ;;
    --settle) SETTLE="${2:?}"; shift 2 ;;
    --max-attempts) MAXA="${2:?}"; shift 2 ;;
    --clock-hz) CLOCK_HZ="${2:?}"; shift 2 ;;
    --no-image-probe) PROBE=0; shift ;;
    --no-gpu) NOGPU=1; shift ;;
    --dds) DDS="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    --ready-regex) READY_RE="${2:?}"; shift 2 ;;
    --expect) EXPECT="${2:?}"; shift 2 ;;
    --node-env) NODE_ENV+=("${2:?}"); shift 2 ;;
    --ref-time-source) NODE_PARAMS+=("ref_time_source=${2:?}"); shift 2 ;;
    --node-param) NODE_PARAMS+=("${2:?}"); shift 2 ;;
    --ws-install-ro) INSTALL_RO=1; shift ;;
    --record-debug) RECORD_DEBUG=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option '$1' (see --help)" ;;
    *) [ -z "$IN_BAG" ] || die "more than one IN_BAG ('$IN_BAG', '$1')"; IN_BAG="$1"; shift ;;
  esac
done
[[ "$RATE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--rate must be a positive number"
[[ "$DELAY" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--delay must be a non-negative number"
[ -z "$SETTLE" ] || [[ "$SETTLE" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--settle must be a non-negative number"
[[ "$MAXA" =~ ^[1-9][0-9]*$ ]] || die "--max-attempts must be a positive integer"
[ -z "$THR" ] || [[ "$THR" =~ ^0([.][0-9]+)?$|^1([.]0+)?$ ]] || die "--score-threshold must lie in [0, 1]"
[ -z "$EXPECT" ] || [[ "$EXPECT" =~ ^[1-9][0-9]*$ ]] || die "--expect must be a positive integer"
for e in "${NODE_ENV[@]}"; do [[ "$e" =~ ^[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_./:-]*$ ]] || die "--node-env wants K=V with simple characters, got '$e'"; done
case "$DDS" in unicast|relaxed|fastrtps) ;; *) die "--dds unicast|relaxed|fastrtps" ;; esac
[ -z "$LAUNCH" ] || [[ "$LAUNCH" =~ ^/ttaw_scripts/[A-Za-z0-9._/-]+$ ]] || die "--launch must be a path inside the container below /ttaw_scripts/"
name_ok() { [[ "$1" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$1" =~ ^ttaw-aw- ]] && [[ ! "$1" =~ ^ttaw-r3 ]] && [[ ! "$1" =~ ^ttaw-p3cs ]] \
  || die "container name '$1' must match ^ttaw-..., must not start with ttaw-aw- (simulator stacks), ttaw-r3 or ttaw-p3cs (measurement containers)"; }
exists() { docker inspect "$1" >/dev/null 2>&1; }
empty_dir() { [ ! -e "$1" ] || { [ -d "$1" ] && [ -z "$(ls -A "$1" 2>/dev/null)" ]; }; }
q() { printf '%q ' "$@"; echo; }

[ -n "$IN_BAG" ] || die "IN_BAG missing (see --help)"
[ -f "$IN_BAG/metadata.yaml" ] || die "$IN_BAG/metadata.yaml not found: IN_BAG is a rosbag2 directory (pandaset_to_bag.py --track bevformer output)"
IN_BAG="$(readlink -f "$IN_BAG")"
INB="$(basename "$IN_BAG")"
case "$BACKEND" in tensorrt|tt) ;; *) die "--backend tensorrt|tt is required" ;; esac
[ -n "$STACK" ] || { [ "$BACKEND" = tt ] && STACK=patched || STACK=prebuilt; }
case "$STACK" in prebuilt|patched) ;; *) die "--stack prebuilt|patched" ;; esac
[ "$BACKEND" != tt ] || [ "$STACK" = patched ] || die "--backend tt needs the patched package (--stack patched)"
seen_keys=" "
for kv in ${NODE_PARAMS[@]+"${NODE_PARAMS[@]}"}; do
  case "$kv" in
    ref_time_source=now|ref_time_source=front_stamp|backend=tensorrt|backend=trt) ;;
    *) die "--ref-time-source / --node-param: only ref_time_source=now|front_stamp and backend=tensorrt|trt are accepted (got '$kv')" ;;
  esac
  case "$seen_keys" in *" ${kv%%=*} "*) die "--node-param: the key '${kv%%=*}' is given twice" ;; esac
  seen_keys="$seen_keys${kv%%=*} "
done
[ ${#NODE_PARAMS[@]} -eq 0 ] || [ "$STACK" = patched ] || die "--ref-time-source / --node-param need --stack patched (the prebuilt node does not declare these parameters and would ignore them silently)"
[ ${#NODE_PARAMS[@]} -eq 0 ] || [ "$BACKEND" = tensorrt ] || die "--ref-time-source / --node-param are for --backend tensorrt (a tt run passes its own --param-file through unchanged: put the keys in that file)"
[ "$INSTALL_RO" = 0 ] || [ "$STACK" = patched ] || die "--ws-install-ro needs --stack patched"
[ "$RECORD_DEBUG" = 0 ] || [ "$BACKEND" = tt ] || die "--record-debug needs --backend tt (the debug/tt topics exist only under the tt backend)"
if [ -n "$PARAM_FILE" ]; then
  [ -f "$PARAM_FILE" ] || die "--param-file $PARAM_FILE not found"
  [ -z "$PREC" ] && [ -z "$THR" ] || die "--param-file is passed through unchanged: it excludes --precision and --score-threshold (set them in the file)"
  PARAM_FILE="$(readlink -f "$PARAM_FILE")"
fi
[ "$BACKEND" != tt ] || [ -n "$PARAM_FILE" ] || die "--backend tt needs --param-file (the parameter file of the tt backend of lane D)"
[ ${#NODE_PARAMS[@]} -eq 0 ] || [ -z "$PARAM_FILE" ] || die "--ref-time-source / --node-param cannot be combined with --param-file (that file is passed through unchanged: put the keys in it)"
[ "$BACKEND" = tt ] || [ -z "$TT_URL" ] || die "--tt-url needs --backend tt"
[ -n "$PREC" ] || PREC=fp16
case "$PREC" in fp16|fp32) ;; *) die "--precision fp16|fp32" ;; esac
if [ "$BACKEND" = tt ]; then SIM_GPU=0; [ "$NOGPU" = 0 ] || log "--no-gpu is implied by --backend tt"
elif [ "$NOGPU" = 1 ]; then SIM_GPU=0
else SIM_GPU=1; fi
NEG=0; [ "$BACKEND" = tensorrt ] && [ "$SIM_GPU" = 0 ] && NEG=1
[ -n "$SETTLE" ] || { [ "$BACKEND" = tt ] && SETTLE=8 || SETTLE=4; }
if [ "$STACK" = patched ]; then
  if [ -n "$WSARG" ]; then WS="$(readlink -f "$WSARG")"
  elif [ -d "$TTAW_HOME/aw_ws_tt/install/autoware_tensorrt_bevformer" ]; then WS="$TTAW_HOME/aw_ws_tt"
  else WS="$TTAW_HOME/tmp/p3d/ws_bevformer"; fi
  [ -d "$WS/install/autoware_tensorrt_bevformer" ] || die "$WS/install/autoware_tensorrt_bevformer missing: the patched package is built by lane D, never by this script (use --ws DIR)"
else
  WS="$TTAW_HOME/tmp/p3d/ws_bevformer_prebuilt"      # empty: the node is the image's prebuilt package, nothing of the baseline workspace is mounted or written
  [ "$DRY" = 1 ] || mkdir -p "$WS"
fi
[ -n "$NAME" ] || NAME=ttaw-p3d-replay
name_ok "$NAME"
TAG="${PREC}_t${THR:-def}"; [ "$BACKEND" = tt ] && TAG="tt_${PREC}"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/replay_bevformer/$(date -u +%Y%m%dT%H%M%SZ)_${INB}_${BACKEND}_${TAG}${LABEL:+_$LABEL}"
MODEL_DIR="$AUTOWARE_DATA/$P3D_MODEL_DIR_REL"
[ -f "$MODEL_DIR/$P3D_ONNX_NAME" ] || die "$MODEL_DIR/$P3D_ONNX_NAME missing (scripts/autoware/bevformer_export_onnx.sh makes it)"
if [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ]; then
  [ -f "$(p3d_engine_path "$PREC")" ] || { RC=3; die "no $PREC engine: $(p3d_engine_path "$PREC") (the node would build it in 38 to 83 s inside the attempt: build it first, scripts/autoware/bevformer_trt_smoke.sh --precision $PREC)"; }
fi
empty_dir "$OUT" || die "--out $OUT exists and is not empty"
SIM_NAME="$NAME"; SIM_WS="$WS"; SIM_RUN_DIR="$OUT"; SIM_RUN_CDIR=/ttaw_out; SIM_DDS="$DDS"
sim_dds_env      # SIM_ENV: CYCLONEDDS_URI (and CUDA_VISIBLE_DEVICES= for the --no-gpu container)

GPU_ARGS=(); [ "$SIM_GPU" = 1 ] || GPU_ARGS=(--no-gpu)
ENV_ARGS=(); for v in "${SIM_ENV[@]}"; do ENV_ARGS+=(-e "$v"); done
PF_MOUNT=(); [ -z "$PARAM_FILE" ] || PF_MOUNT=(-v "$PARAM_FILE:/ttaw_param/$(basename "$PARAM_FILE"):ro")
RO_MOUNT=(); [ "$INSTALL_RO" = 0 ] || RO_MOUNT=(-v "$WS/install:/ws/install:ro")   # a nested read-only bind over the rw workspace mount of run.sh
START=("$SD/run.sh" --detach --name "$NAME" --ws "$WS" "${GPU_ARGS[@]}" "${ENV_ARGS[@]}" -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" -v "$IN_BAG:/ttaw_in:ro" "${PF_MOUNT[@]}" "${RO_MOUNT[@]}" -v "$OUT:/ttaw_out")
inside_cmd() {   # inside_cmd ATTEMPT_NAME -> the docker exec command of one attempt
  local c=(bash /ttaw_scripts/replay_bevformer_inside.sh --attempt-dir "/ttaw_out/attempts/$1" --backend "$BACKEND" --precision "$PREC" --rate "$RATE" --delay "$DELAY" --settle "$SETTLE")
  [ -z "$THR" ] || c+=(--score-threshold "$THR")
  [ -z "$PARAM_FILE" ] || c+=(--param-file "/ttaw_param/$(basename "$PARAM_FILE")")
  [ "$CLOCK_HZ" = 100 ] || c+=(--clock-hz "$CLOCK_HZ")
  [ "$PROBE" = 1 ] || c+=(--no-image-probe)
  [ "$NEG" = 0 ] || c+=(--negative-control)
  [ "$RECORD_DEBUG" = 0 ] || c+=(--record-debug)
  [ -z "$LAUNCH" ] || c+=(--launch "$LAUNCH")
  [ -z "$READY_RE" ] || c+=(--ready-regex "$READY_RE")
  [ -z "$EXPECT" ] || c+=(--expect "$EXPECT")
  local e; for e in "${NODE_ENV[@]}"; do c+=(--node-env "$e"); done
  for e in ${NODE_PARAMS[@]+"${NODE_PARAMS[@]}"}; do c+=(--node-param "$e"); done
  printf '%s\0' "${c[@]}"
}
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "input bag: $IN_BAG   backend: $BACKEND   stack: $STACK   precision: $PREC   score_thre: ${THR:-stock}   workspace: $WS   out: $OUT   container: $NAME   gpu: $SIM_GPU   negative control: $NEG"
  echo "guard: $([ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && echo "on, max $MAXA attempts" || echo "off (no retry for tt / negative control)")"
  echo "node params: ${NODE_PARAMS[*]:-none}   workspace install read-only: $([ "$INSTALL_RO" = 1 ] && echo yes || echo no)"
  [ "$RECORD_DEBUG" = 0 ] || echo "debug topics: recorded to debug.jsonl (bevformer_debug_recorder.py)"
  [ "$RECORD_DEBUG" = 0 ] || echo "host pressure sampler: /proc/pressure/cpu and /proc/loadavg at 10 Hz to pressure.jsonl (own process, nice 19)"
  q "${START[@]}"
  mapfile -d '' -t IC < <(inside_cmd a1)
  q TTAW_AW_QUIET=1 "$SD/run.sh" --name "$NAME" --exec "${ENV_ARGS[@]}" -- "${IC[@]}"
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
  case "$c" in ttaw-aw-*) stacks="$stacks $c" ;; *replay*|ttaw-r3*|ttaw-p3cs*) others="$others $c" ;; esac
done <<<"$all"
[ -z "$others" ] || refuse "another replay or measurement container is running:$others (one stack at a time for timing-sensitive runs)"
if [ -n "$stacks" ]; then
  [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" = 1 ] || refuse "other ttaw-aw-* containers are running:$stacks (the host CPU is shared; TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them anyway and records the deviation)"
  log "WARNING: TTAW_SIM_ALLOW_OTHER_STACKS=1: starting next to the running containers:$stacks (not touched; the host CPU is shared, see loadavg.txt)"
fi
GPU_BUSY_NOTE=""
if [ "$SIM_GPU" = 1 ]; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)" || refuse "nvidia-smi failed: $busy"
  if [ -n "$busy" ]; then
    [ "${TTAW_P3D_ALLOW_GPU_BUSY:-0}" = 1 ] || refuse "the GPU has compute processes (a TensorRT replay needs it free; TTAW_P3D_ALLOW_GPU_BUSY=1 overrides and is recorded):
$busy"
    GPU_BUSY_NOTE="GPU compute processes present at start (TTAW_P3D_ALLOW_GPU_BUSY=1): $busy"; log "WARNING: $GPU_BUSY_NOTE"
  fi
fi

# ---- start
mkdir -p "$OUT/attempts"
CREATED=0; LOAD_PID=""; PRESS_PID=""
cleanup() {
  [ -z "$LOAD_PID" ] || kill "$LOAD_PID" 2>/dev/null
  [ -z "$PRESS_PID" ] || kill "$PRESS_PID" 2>/dev/null
  p3_gpu_sampler_stop
  if [ "$CREATED" = 1 ]; then docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; docker rm "$NAME" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
{ printf '%q ' "$0" "$@"; echo; } >"$OUT/command.txt"
( while :; do echo "$(date -u +%FT%TZ) $(cat /proc/loadavg)"; sleep 2; done ) >"$OUT/loadavg.txt" 2>/dev/null &
LOAD_PID=$!
if [ "$RECORD_DEBUG" = 1 ]; then      # --record-debug: the host pressure sampler (decision O8), host side only, its own process at nice 19; absent: nothing here runs
  nice -n 19 python3 -I "$SD/bevformer_debug_recorder.py" --pressure-out "$OUT/pressure.jsonl" --pressure-hz 10 >"$OUT/pressure.log" 2>&1 </dev/null &
  PRESS_PID=$!
fi
[ "$SIM_GPU" = 0 ] || nvidia-smi >"$OUT/nvidia_smi_start.txt" 2>&1
log "starting container $NAME (backend $BACKEND $PREC, stack $STACK, ws $WS, gpu $SIM_GPU), output $OUT"
CREATED=1
TTAW_AW_QUIET=1 "${START[@]}" >/dev/null || { RC=4; die "could not start the container $NAME"; }

if [ "$BACKEND" = tt ]; then
  if [ -n "$TT_URL" ]; then
    log "checking $TT_URL (health, info; read-only GETs) from inside the container"
    p3d_tt_health "$TT_URL" || { cat "$OUT/tt_health.txt" >&2; refuse "the TT server at $TT_URL is not healthy or is not model bevformer-p150"; }
    log "$(tr '\n' ' ' <"$OUT/tt_health.txt" | cut -c1-300)"
  fi
  p3_gpu_sampler_start      # the GPU-hidden evidence from the host side: compute apps the host sees and the host pids of the container, every 3 s
fi

# ---- provenance (image, node and plugin library, engine, ONNX, bag, scripts, load)
{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "ws: $WS   stack: $STACK"
  echo "dds: $SIM_DDS ${SIM_ENV[*]:-}"
  if [ "$SIM_GPU" = 1 ]; then echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null)"
  else echo "gpu: none (container started with --no-gpu; the host GPU is not used)"; fi
  [ -z "$GPU_BUSY_NOTE" ] || echo "$GPU_BUSY_NOTE"
  echo "CUDA_VISIBLE_DEVICES in container: [$(sim_exec bash -c 'echo ${CUDA_VISIBLE_DEVICES-unset}')]"
  [ "$SIM_GPU" = 1 ] || echo "nvidia device nodes in container: [$(sim_exec bash -c 'ls /dev/nvidia* 2>/dev/null | paste -sd" " -')]"
  echo "--- replay (sim time: the player makes the clock, the node runs with use_sim_time true)"
  echo "backend: $BACKEND   precision: $PREC   score_thre requested: ${THR:-stock 0.2}   container: $NAME   negative control: $NEG   rate: $RATE   delay: $DELAY   settle: $SETTLE   workspace: $WS"
  echo "param file passed through: ${PARAM_FILE:-none (stock-derived)}$([ -n "$PARAM_FILE" ] && echo "  sha256 $(sha256sum "$PARAM_FILE" | cut -d' ' -f1)")"
  echo "guard: $([ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && echo "on, max attempts $MAXA" || echo off)   tt url: ${TT_URL:--}"
  echo "node params added to the parameter file copy and checked on the running node: ${NODE_PARAMS[*]:-none}   /ws/install bound read-only: $([ "$INSTALL_RO" = 1 ] && echo yes || echo no)"
  p3d_bevformer_provenance "$PREC" "$IN_BAG"
  p3_scripts_provenance replay_bevformer.sh replay_bevformer_inside.sh replay_bevformer.launch.xml bevdet_recorder.py bevformer_trt_guard.py p3d_common.sh compare_detections.py $([ "$RECORD_DEBUG" = 0 ] || echo bevformer_debug_recorder.py)
  echo "host: $(hostname) nproc $(nproc) loadavg at start: $(cat /proc/loadavg)"
  echo "other ttaw-aw-* containers running at start:${stacks:- none}"
} >"$OUT/provenance.txt" 2>&1
log "provenance written (see $OUT/provenance.txt)"

# ---- attempts
GUARD=0; [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && GUARD=1
leftover_check() {   # processes of a previous attempt that survived its stop (the container is ours: restart it when there are any)
  local n
  n="$(docker top "$NAME" -eo pid,args 2>/dev/null | grep -cE 'autoware_tensorrt_bevformer_node|ros2 (bag|launch)|bevdet_recorder')"
  if [ "${n:-0}" -gt 0 ]; then log "WARNING: $n leftover process(es) of the previous attempt: restarting the container"; echo "leftover processes: $n (container restarted)" >>"$OUT/attempts/leftovers.txt"; docker restart -t 5 "$NAME" >/dev/null 2>&1; sleep 2; fi
}
run_attempt() {   # run_attempt NAME  -> sets ATT_RC; writes attempts/NAME/verdict.json (guard verdict of the recorded output)
  local an="$1" ic
  mapfile -d '' -t ic < <(inside_cmd "$an")
  mkdir -p "$OUT/attempts/$an"
  log "attempt $an: ${ic[*]}"
  sim_exec "${ic[@]}" </dev/null 2>&1 | tee "$OUT/attempts/$an/console.txt" | grep -E '^\[replay_bevformer_inside' | sed 's/^/    /' >&2
  ATT_RC=${PIPESTATUS[0]}
  [ "$ATT_RC" != 2 ] && [ "$ATT_RC" != 3 ] || return 0
  local nexp; nexp="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("expected_outputs") or 15)' "$OUT/attempts/$an/replay_meta.json" 2>/dev/null || echo 15)"
  python3 -I "$SD/bevformer_trt_guard.py" verdict --attempt "$OUT/attempts/$an" --expect "${nexp:-15}" --out "$OUT/attempts/$an/verdict.json" >/dev/null 2>&1
  ATT_VERDICT_RC=$?
  python3 -I - "$OUT/attempts/$an/verdict.json" "$an" "$ATT_RC" <<'PY'
import json, sys
p, an, rc = sys.argv[1:4]
v = json.load(open(p)); v["attempt"] = an; v["inside_exit_code"] = int(rc); v["prime"] = False
json.dump(v, open(p, "w"), indent=1)
print("    verdict %s: %s (messages %s, objects per frame %s)" % (an, v["reason"], v["messages"], v["objects_per_frame"]), file=sys.stderr)
PY
  return 0
}
ACC=""; N=0; ABORT=0; DEADSTART=0
while [ "$ABORT" = 0 ]; do
  N=$((N + 1)); an="a$N"
  run_attempt "$an"
  if [ "$ATT_RC" = 2 ] || [ "$ATT_RC" = 3 ]; then ABORT=1; break; fi
  if [ "$GUARD" = 0 ]; then ACC="$an"; break; fi
  if [ "${ATT_VERDICT_RC:-1}" = 0 ]; then ACC="$an"; break; fi
  # a node that dies before it ever ran (inside exit 4, no message) three times in a row is not a start-up defect of the stock node: stop instead of retrying a broken setup
  if [ "$ATT_RC" = 4 ] && [ "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["messages"])' "$OUT/attempts/$an/verdict.json" 2>/dev/null)" = 0 ]; then DEADSTART=$((DEADSTART + 1)); else DEADSTART=0; fi
  if [ "$DEADSTART" -ge 3 ]; then log "ABORT: the node died before producing anything in $DEADSTART consecutive attempts (see attempts/*/node.log): a setup fault"; ABORT=1; ATT_RC=9; break; fi
  log "attempt $an DISCARDED by the guard ($(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["reason"])' "$OUT/attempts/$an/verdict.json" 2>/dev/null))"
  [ "$N" -lt "$MAXA" ] || break
  leftover_check
done
[ "$SIM_GPU" = 0 ] || nvidia-smi >"$OUT/nvidia_smi_end.txt" 2>&1
kill "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null; LOAD_PID=""
[ -z "$PRESS_PID" ] || { kill -TERM "$PRESS_PID" 2>/dev/null; wait "$PRESS_PID" 2>/dev/null; PRESS_PID=""; }
p3_gpu_sampler_stop

# ---- result: copy the accepted (or last) attempt's files up, the retry record, the summary
python3 -I "$SD/bevformer_trt_guard.py" retries --run "$OUT" --out "$OUT/retries.json" >/dev/null 2>&1
SRC="${ACC:-a$N}"
[ -d "$OUT/attempts/$SRC" ] || SRC=""
READY_DEF='BEVFormer Node Initialization Complete'      # (the line the replay waited for, both backends; decision O5: the tt warm-up line P3D_TT_READY_RE needs the player and cannot be waited for)
if [ -n "$SRC" ]; then
  cp -a "$OUT/attempts/$SRC"/. "$OUT"/ 2>/dev/null
  [ -n "$ACC" ] || log "no attempt accepted: the files of the LAST attempt ($SRC) were copied up for inspection"
  python3 -I "$SD/bevformer_trt_guard.py" summary --run "$OUT" --expect "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("expected_outputs") or 15)' "$OUT/replay_meta.json" 2>/dev/null || echo 15)" \
    --ready-regex "${READY_RE:-$READY_DEF}" --json "$OUT/summary.json" --md "$OUT/summary.txt" >/dev/null 2>&1
fi
python3 -I - "$OUT" "$BACKEND" "$PREC" "${THR:-}" "$GUARD" "$ACC" "$N" "$MAXA" "$STACK" "${ATT_RC:-}" "$INSTALL_RO" ${NODE_PARAMS[@]+"${NODE_PARAMS[@]}"} <<'PY'
import json, os, sys
out, backend, prec, thr, guard, acc, n, maxa, stack, rc, install_ro = sys.argv[1:12]
node_params = dict(kv.split("=", 1) for kv in sys.argv[12:])
r = json.load(open(out + "/retries.json")) if os.path.isfile(out + "/retries.json") else {}
json.dump({"backend": backend, "stack": stack, "precision": prec, "score_threshold_requested": float(thr) if thr else None, "guard": guard == "1",
           "accepted_attempt": acc or None, "scored_attempts": int(n), "max_attempts": int(maxa), "retries": r.get("retries") if guard == "1" else None, "discard_reasons": r.get("discard_reasons") if guard == "1" else None,
           "last_inside_exit_code": int(rc) if rc else None, "node_params": node_params, "ws_install_read_only": install_ro == "1"}, open(out + "/run_meta.json", "w"), indent=1)
print("run: backend %s %s thr %s, guard %s, scored attempts %s, accepted %s, retries %s, discard reasons %s" % (backend, prec, thr or "stock", "on" if guard == "1" else "off", n, acc or "NONE", r.get("retries"), r.get("discard_reasons")))
PY
{
  echo "loadavg at end: $(cat /proc/loadavg)"
  awk '{ if (NF >= 4) { n++; s += $2; if (min == "" || $2 < min) min = $2; if ($2 > max) max = $2 } } END { if (n) printf "loadavg 1-min over the run (%d samples every 2 s): min %.2f mean %.2f max %.2f (host has %d logical CPUs)\n", n, min, s / n, max, '"$(nproc)"' }' "$OUT/loadavg.txt"
} >>"$OUT/provenance.txt"
[ ! -f "$OUT/summary.txt" ] || sed 's/^/  /' "$OUT/summary.txt" >&2
log "done; output $OUT"
if [ "$ABORT" = 1 ]; then exit "${ATT_RC:-2}"; fi
if [ "$GUARD" = 1 ] && [ -z "$ACC" ]; then exit 8; fi
[ "$BACKEND" = tt ] && exit "${ATT_RC:-0}"
exit 0
