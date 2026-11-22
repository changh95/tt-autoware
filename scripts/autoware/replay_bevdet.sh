#!/usr/bin/env bash
# replay_bevdet.sh - Phase 3c replay of a recorded SIX-CAMERA bag into a STANDALONE BEVDet node (autoware_tensorrt_bevdet), host side (mirror of replay_yolox.sh).
#
# The input bag is a BEVDet bag of the converter ($TTAW_HOME/data/bags/pandaset_<seq>_bevdet, scripts/autoware/pandaset_to_bag.py --track bevdet: 16 key frames at 2 Hz of
# six 1600x900 bgr8 cameras on /nuscenes/<CAM>/image, camera_info and a static TF repeated during a 10 s lead-in). This script starts ONE container, starts the node first
# (replay_bevdet_inside.sh, replay_bevdet.launch.xml = the stock launch), plays the WHOLE bag (never --start-offset: it swallows the transient-local /tf_static) and records
# the node's output /bboxes (a rosbag2 in the format compare_detections.py reads, plus bevdet_recorder.py's jsonl with full precision and a receive time per message).
#   --backend tensorrt   the node runs in a GPU container. --stack prebuilt (default): the image's PREBUILT node (the as-deployed baseline of lead decision D1, a private empty
#                        workspace, aw_ws is never touched); --stack patched: the PATCHED package of $TTAW_HOME/aw_ws_tt with backend tensorrt (the regression run: the patch
#                        must not change the TensorRT path)
#   --backend tt         HOOK for the tt backend (written by lane B: patch 0004, make_tt_bevdet_param.py): the node runs in a --no-gpu container (no /dev/nvidia*,
#                        CUDA_VISIBLE_DEVICES empty), workspace aw_ws_tt, parameter file --param-file (made by make_tt_bevdet_param.py: backend, tt.server_url,
#                        tt.request_timeout_ms (deadline), tt.jpeg_quality, tt.image_format (transport jpeg|npy), tt.stream_id). The harness passes the file through unchanged
#   --no-gpu             with --backend tensorrt: the NEGATIVE CONTROL of D6 (the stock node in a container without GPU must fail on CUDA)
#
# THE GUARD (lead decision D1). The stock node has an uninitialised-memory defect (ego2global_* in camParams: 6 of 18 starts publish empty detections from frame 1) and aborts on
# SIGINT. Neither the stock node nor the TensorRT path of the patched node is patched; the harness guards instead: after every TensorRT attempt bevdet_trt_guard.py judges the
# recorded output, and an attempt that does not give N outputs (N = key frames - 1 = 15) or whose output is empty after frame 0 is DISCARDED and the node is restarted
# (new attempt, same container, whole bag again). Every attempt is kept under attempts/aK/ with its verdict, and retries.json counts and records every retry. At most
# --max-attempts attempts (default 10); with none accepted the run fails (exit 8). A tt run is NEVER retried (an empty or short TT output is a result); its verdict is recorded.
#
# CUDA JIT cache: the vendor library carries only sm_52 PTX, the driver JIT-compiles it and the FIRST frame of a node in a fresh container takes about 2 s (the node would
# lose the next 4 sets of a 2 Hz bag). The cache directory $TTAW_HOME/cache/nv_compute_cache is mounted at /root/.nv/ComputeCache (a persistent cache is what a production
# deployment needs, docs/phase3/bevdet-baseline.md 4); when it is empty, one unscored PRIME attempt (attempts/a0_prime) fills it first (--jit-prime auto|yes|no).
#
# USAGE
#   scripts/autoware/replay_bevdet.sh IN_BAG --backend tensorrt|tt [--stack prebuilt|patched] [--precision fp16|fp32] [--score-threshold X] [--out DIR] [--label L]
#        [--param-file F] [--tt-url URL] [--rate R] [--delay S] [--settle S] [--max-attempts N] [--jit-prime auto|yes|no] [--no-image-probe] [--no-gpu] [--dds unicast|relaxed|fastrtps]
#        [--name NAME] [--launch F] [--ready-regex RE] [--expect N] [--node-env K=V] [--dry-run]
#   scripts/autoware/replay_bevdet.sh --compare --out DIR --run LABEL=PATH [--run LABEL=PATH ...] [--pair B:A[:cross|noise|floor|other] ...] [--dry-run]
#     IN_BAG            input bag directory (metadata.yaml inside), mounted read-only
#     --precision       fp16 (default: the node's own; the as-deployed engine) or fp32 (the bracket); the engine file must exist (the harness does not build engines)
#     --score-threshold post_process_params.score_threshold of the node (stock 0.2; the accuracy pass of the design runs both backends at 0.1); written into the parameter file
#     --param-file      a ready parameter file, passed through unchanged (the tt hook); excludes --precision / --score-threshold (they would be ignored): refused
#     --tt-url          backend tt: read-only GET /health and /info of the server before anything starts (the node does its own warm-up); the node's URL is in the param file
#     --rate R          bag play rate (default 1.0 = the 2 Hz of the bag; the lossless TT pass uses 0.2)
#     --delay S         seconds the bag player sleeps before its first message (default 3: DDS discovery of the late joining player)
#     --settle S        seconds after the player ended before the recorders stop (default 4; a slow TT pass needs its deadline)
#     --max-attempts N  TensorRT attempts including the first (default 10)
#     --node-env K=V    extra environment variable of the node process (repeatable; MALLOC_PERTURB_=1 makes the stock uninitialised-memory defect frequent: a test of the guard)
#     --compare         no replay: run compare_detections.py (--topic /bboxes) on the given replay directories in a --no-gpu container (compare.json, compare.md, csv/)
# Preflight (exit 3 and nothing started when it fails): no container of that name; tensorrt: no compute process on the GPU and the weights and the engine of the precision exist;
#   no other replay container; no other ttaw-aw-* container running unless TTAW_SIM_ALLOW_OTHER_STACKS=1 (the owner's RViz container is one: a recorded warning).
#   The container is ALWAYS removed on exit (trap).
# Output directory (--out, default $TTAW_HOME/logs/replay_bevdet/<UTC>_<bag>_<backend>_<precision>_t<thr>[_label]): command.txt, provenance.txt, loadavg.txt, gpu_apps_host.txt (tt),
#   attempts/<a0_prime|a1..>/ (every attempt's files incl. verdict.json), retries.json, and of the ACCEPTED attempt (copied up): replay_bag/ (compare_detections.py format, storage time
#   = wall receive time), bboxes.jsonl, images.jsonl, node.log, node_log_at_end_of_play.txt, replay_meta.json, bevdet_param.yaml, bevdet_params_effective.yaml, topic_info.txt;
#   run_meta.json, summary.txt, summary.json (bevdet_trt_guard.py summary).
# Exit codes: 0 done and accepted; 2 usage; 3 preflight refused; 4 container start failed; 8 no attempt accepted by the guard (tensorrt); otherwise the exit code of
#   replay_bevdet_inside.sh for a tt run (see its header).
# Long runs: start this script from a FROZEN COPY of the scripts directory (bevdet_trt_prep.sh does): bash reads scripts lazily and the container mounts the dir.
set -uo pipefail
SD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=sim_common.sh
source "$SD/sim_common.sh"      # env.sh (real rootless docker), sim_exec, sim_dds_env
# shellcheck source=p3_common.sh
source "$SD/p3_common.sh"       # p3_gpu_sampler_start/stop, p3_scripts_provenance
# shellcheck source=p3c_common.sh
source "$SD/p3c_common.sh"      # p3c_tt_health, p3c_bevdet_provenance, p3c_engine_path

IN_BAG=""; BACKEND=""; STACK=""; PREC=""; THR=""; OUT=""; LABEL=""; PARAM_FILE=""; TT_URL=""; RATE=1.0; DELAY=3; SETTLE=""; MAXA=10; JITP=auto; PROBE=1; NOGPU=0; DDS=unicast
NAME=""; LAUNCH=""; READY_RE=""; EXPECT=""; NODE_ENV=(); DRY=0; MODE=replay; RUNS=(); PAIRS=()
usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "replay_bevdet.sh: $*" >&2; exit "${RC:-2}"; }
refuse() { echo "replay_bevdet.sh: REFUSED: $*" >&2; exit 3; }
log() { echo "[replay_bevdet $(date -u +%H:%M:%S)] $*" >&2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?}"; shift 2 ;;
    --stack) STACK="${2:?}"; shift 2 ;;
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
    --jit-prime) JITP="${2:?}"; shift 2 ;;
    --no-image-probe) PROBE=0; shift ;;
    --no-gpu) NOGPU=1; shift ;;
    --dds) DDS="${2:?}"; shift 2 ;;
    --name) NAME="${2:?}"; shift 2 ;;
    --launch) LAUNCH="${2:?}"; shift 2 ;;
    --ready-regex) READY_RE="${2:?}"; shift 2 ;;
    --expect) EXPECT="${2:?}"; shift 2 ;;
    --node-env) NODE_ENV+=("${2:?}"); shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --compare) MODE=compare; shift ;;
    --run) RUNS+=("${2:?}"); shift 2 ;;
    --pair) PAIRS+=("${2:?}"); shift 2 ;;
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
case "$JITP" in auto|yes|no) ;; *) die "--jit-prime auto|yes|no" ;; esac
case "$DDS" in unicast|relaxed|fastrtps) ;; *) die "--dds unicast|relaxed|fastrtps" ;; esac
[ -z "$LAUNCH" ] || [[ "$LAUNCH" =~ ^/ttaw_scripts/[A-Za-z0-9._/-]+$ ]] || die "--launch must be a path inside the container below /ttaw_scripts/"
name_ok() { [[ "$1" =~ ^ttaw-[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && [[ ! "$1" =~ ^ttaw-aw- ]] || die "container name '$1' must match ^ttaw-... and must not start with ttaw-aw- (those are the simulator stacks)"; }
exists() { docker inspect "$1" >/dev/null 2>&1; }
empty_dir() { [ ! -e "$1" ] || { [ -d "$1" ] && [ -z "$(ls -A "$1" 2>/dev/null)" ]; }; }
q() { printf '%q ' "$@"; echo; }

# =================================================================================================== compare mode
if [ "$MODE" = compare ]; then
  [ -n "$OUT" ] || die "--compare needs --out DIR"
  [ "${#RUNS[@]}" -ge 2 ] || die "--compare needs at least two --run LABEL=PATH"
  [ -n "$NAME" ] || NAME=ttaw-p3c-compare
  name_ok "$NAME"
  mounts=(); cargs=()
  for r in "${RUNS[@]}"; do
    [[ "$r" == *=* ]] || die "--run wants LABEL=PATH, got '$r'"
    l="${r%%=*}"; p="${r#*=}"
    [[ "$l" =~ ^[A-Za-z0-9_.-]+$ ]] || die "label '$l' must match [A-Za-z0-9_.-]+"
    [ -f "$p/replay_bag/metadata.yaml" ] || [ -f "$p/metadata.yaml" ] || die "$p is neither a replay output directory (replay_bag/metadata.yaml) nor a bag directory"
    p="$(readlink -f "$p")"
    mounts+=(-v "$p:/ttaw_cmp/$l:ro"); cargs+=(--run "$l=/ttaw_cmp/$l")
  done
  for p in "${PAIRS[@]}"; do cargs+=(--pair "$p"); done
  empty_dir "$OUT" || die "--out $OUT exists and is not empty"
  WSC="$TTAW_HOME/tmp/ws_bevdet_prebuilt"
  CMD=("$SD/run.sh" --no-gpu --rm --name "$NAME" --ws "$WSC" -e CUDA_VISIBLE_DEVICES= -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" "${mounts[@]}" -v "$OUT:/ttaw_out" --
       python3 /ttaw_scripts/compare_detections.py "${cargs[@]}" --topic "$P3C_OUT_TOPIC" --json /ttaw_out/compare.json --md /ttaw_out/compare.md --csv /ttaw_out/csv --quiet)
  if [ "$DRY" = 1 ]; then q "${CMD[@]}"; exit 0; fi
  exists "$NAME" && refuse "container $NAME exists"
  mkdir -p "$OUT" "$WSC"; q "${CMD[@]}" >"$OUT/compare_command.txt"
  TTAW_AW_QUIET=1 "${CMD[@]}" </dev/null 2>&1 | tee "$OUT/compare_console.txt"
  rc=${PIPESTATUS[0]}
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  [ "$rc" != 0 ] || log "wrote $OUT/compare.md and compare.json"
  exit "$rc"
fi

# =================================================================================================== replay mode
[ -n "$IN_BAG" ] || die "IN_BAG missing (see --help)"
[ -f "$IN_BAG/metadata.yaml" ] || die "$IN_BAG/metadata.yaml not found: IN_BAG is a rosbag2 directory (pandaset_to_bag.py --track bevdet output)"
IN_BAG="$(readlink -f "$IN_BAG")"
INB="$(basename "$IN_BAG")"
case "$BACKEND" in tensorrt|tt) ;; *) die "--backend tensorrt|tt is required" ;; esac
[ -n "$STACK" ] || { [ "$BACKEND" = tt ] && STACK=patched || STACK=prebuilt; }
case "$STACK" in prebuilt|patched) ;; *) die "--stack prebuilt|patched" ;; esac
[ "$BACKEND" != tt ] || [ "$STACK" = patched ] || die "--backend tt needs the patched package (--stack patched)"
if [ -n "$PARAM_FILE" ]; then
  [ -f "$PARAM_FILE" ] || die "--param-file $PARAM_FILE not found"
  [ -z "$PREC" ] && [ -z "$THR" ] || die "--param-file is passed through unchanged: it excludes --precision and --score-threshold (set them in the file)"
  PARAM_FILE="$(readlink -f "$PARAM_FILE")"
fi
[ "$BACKEND" != tt ] || [ -n "$PARAM_FILE" ] || die "--backend tt needs --param-file (the parameter file of make_tt_bevdet_param.py)"
[ "$BACKEND" = tt ] || [ -z "$TT_URL" ] || die "--tt-url needs --backend tt"
[ -n "$PREC" ] || PREC=fp16
case "$PREC" in fp16|fp32) ;; *) die "--precision fp16|fp32" ;; esac
if [ "$BACKEND" = tt ]; then SIM_GPU=0; [ "$NOGPU" = 0 ] || log "--no-gpu is implied by --backend tt"
elif [ "$NOGPU" = 1 ]; then SIM_GPU=0
else SIM_GPU=1; fi
NEG=0; [ "$BACKEND" = tensorrt ] && [ "$SIM_GPU" = 0 ] && NEG=1
[ -n "$SETTLE" ] || { [ "$BACKEND" = tt ] && SETTLE=8 || SETTLE=4; }
if [ "$STACK" = patched ]; then
  WS="$TTAW_HOME/aw_ws_tt"
  [ -d "$WS/install/autoware_tensorrt_bevdet" ] || die "$WS/install/autoware_tensorrt_bevdet missing: the patched package is built by lane B (build_bevdet_node.sh), never by this script"
else
  WS="$TTAW_HOME/tmp/ws_bevdet_prebuilt"      # empty: the node is the image's prebuilt package, nothing of the baseline workspace is mounted or written
  [ "$DRY" = 1 ] || mkdir -p "$WS"
fi
[ -n "$NAME" ] || NAME=ttaw-p3c-replay
name_ok "$NAME"
TAG="${PREC}_t${THR:-def}"; [ "$BACKEND" = tt ] && TAG="tt_${PREC}"
[ -n "$OUT" ] || OUT="$TTAW_HOME/logs/replay_bevdet/$(date -u +%Y%m%dT%H%M%SZ)_${INB}_${BACKEND}_${TAG}${LABEL:+_$LABEL}"
MODEL_DIR="$AUTOWARE_DATA/$P3C_MODEL_DIR_REL"
[ -f "$MODEL_DIR/bevdet_one_lt_d.onnx" ] || die "$MODEL_DIR/bevdet_one_lt_d.onnx missing (scripts/autoware/bevdet_trt_smoke.sh fetches the weights)"
if [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ]; then
  [ -f "$(p3c_engine_path "$PREC")" ] || { RC=3; die "no $PREC engine: $(p3c_engine_path "$PREC") (the node would build it in 37 to 74 s, the bag's lead-in is 10 s: build it first, scripts/autoware/bevdet_trt_smoke.sh --precision $PREC)"; }
fi
empty_dir "$OUT" || die "--out $OUT exists and is not empty"
SIM_NAME="$NAME"; SIM_WS="$WS"; SIM_RUN_DIR="$OUT"; SIM_RUN_CDIR=/ttaw_out; SIM_DDS="$DDS"
sim_dds_env      # SIM_ENV: CYCLONEDDS_URI (and CUDA_VISIBLE_DEVICES= for the --no-gpu container)

GPU_ARGS=(); [ "$SIM_GPU" = 1 ] || GPU_ARGS=(--no-gpu)
ENV_ARGS=(); for v in "${SIM_ENV[@]}"; do ENV_ARGS+=(-e "$v"); done
JIT_MOUNT=(); [ "$SIM_GPU" = 0 ] || JIT_MOUNT=(-v "$P3C_JIT_CACHE:/root/.nv/ComputeCache")
PF_MOUNT=(); [ -z "$PARAM_FILE" ] || PF_MOUNT=(-v "$PARAM_FILE:/ttaw_param/$(basename "$PARAM_FILE"):ro")
START=("$SD/run.sh" --detach --name "$NAME" --ws "$WS" "${GPU_ARGS[@]}" "${ENV_ARGS[@]}" -e ROS_LOG_DIR=/ttaw_out/ros_log
       -v "$SD:/ttaw_scripts:ro" -v "$IN_BAG:/ttaw_in:ro" "${JIT_MOUNT[@]}" "${PF_MOUNT[@]}" -v "$OUT:/ttaw_out")
inside_cmd() {   # inside_cmd ATTEMPT_NAME -> the docker exec command of one attempt
  local c=(bash /ttaw_scripts/replay_bevdet_inside.sh --attempt-dir "/ttaw_out/attempts/$1" --backend "$BACKEND" --precision "$PREC" --rate "$RATE" --delay "$DELAY" --settle "$SETTLE")
  [ -z "$THR" ] || c+=(--score-threshold "$THR")
  [ -z "$PARAM_FILE" ] || c+=(--param-file "/ttaw_param/$(basename "$PARAM_FILE")")
  [ "$PROBE" = 1 ] || c+=(--no-image-probe)
  [ "$NEG" = 0 ] || c+=(--negative-control)
  [ -z "$LAUNCH" ] || c+=(--launch "$LAUNCH")
  [ -z "$READY_RE" ] || c+=(--ready-regex "$READY_RE")
  [ -z "$EXPECT" ] || c+=(--expect "$EXPECT")
  local e; for e in "${NODE_ENV[@]}"; do c+=(--node-env "$e"); done
  printf '%s\0' "${c[@]}"
}
if [ "$DRY" = 1 ]; then
  echo "# dry run: nothing is started"
  echo "input bag: $IN_BAG   backend: $BACKEND   stack: $STACK   precision: $PREC   score_threshold: ${THR:-stock}   workspace: $WS   out: $OUT   container: $NAME   gpu: $SIM_GPU   negative control: $NEG"
  echo "guard: $([ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && echo "on, max $MAXA attempts" || echo "off (no retry for tt / negative control)")   jit cache: $([ "$SIM_GPU" = 1 ] && echo "$P3C_JIT_CACHE (prime: $JITP)" || echo none)"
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
  case "$c" in ttaw-aw-*) stacks="$stacks $c" ;; *replay*) others="$others $c" ;; esac
done <<<"$all"
[ -z "$others" ] || refuse "another replay container is running:$others (one stack at a time for timing-sensitive runs)"
if [ -n "$stacks" ]; then
  [ "${TTAW_SIM_ALLOW_OTHER_STACKS:-0}" = 1 ] || refuse "other ttaw-aw-* containers are running:$stacks (the host CPU is shared; TTAW_SIM_ALLOW_OTHER_STACKS=1 starts next to them anyway and records the deviation)"
  log "WARNING: TTAW_SIM_ALLOW_OTHER_STACKS=1: starting next to the running containers:$stacks (not touched; the host CPU is shared, see loadavg.txt)"
fi
if [ "$SIM_GPU" = 1 ]; then
  busy="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1)" || refuse "nvidia-smi failed: $busy"
  [ -z "$busy" ] || refuse "the GPU has compute processes (a TensorRT replay needs it free):
$busy"
  mkdir -p "$P3C_JIT_CACHE"
fi

# ---- start
mkdir -p "$OUT/attempts"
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
[ "$SIM_GPU" = 0 ] || nvidia-smi >"$OUT/nvidia_smi_start.txt" 2>&1
log "starting container $NAME (backend $BACKEND $PREC, stack $STACK, ws $WS, gpu $SIM_GPU), output $OUT"
CREATED=1
TTAW_AW_QUIET=1 "${START[@]}" >/dev/null || { RC=4; die "could not start the container $NAME"; }

if [ "$BACKEND" = tt ]; then
  if [ -n "$TT_URL" ]; then
    log "checking $TT_URL (health, info; read-only GETs) from inside the container"
    p3c_tt_health "$TT_URL" || { cat "$OUT/tt_health.txt" >&2; refuse "the TT server at $TT_URL is not healthy or is not model bevdet-p150"; }
    log "$(tr '\n' ' ' <"$OUT/tt_health.txt" | cut -c1-300)"
  fi
  p3_gpu_sampler_start      # the GPU-hidden evidence from the host side: compute apps the host sees and the host pids of the container, every 3 s
fi

# ---- provenance (image, node and vendor library, engine, weights, bag, scripts, load)
{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "ws: $WS   stack: $STACK"
  echo "dds: $SIM_DDS ${SIM_ENV[*]:-}"
  if [ "$SIM_GPU" = 1 ]; then echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null)"
  else echo "gpu: none (container started with --no-gpu; the host GPU is not used)"; fi
  echo "CUDA_VISIBLE_DEVICES in container: [$(sim_exec bash -c 'echo ${CUDA_VISIBLE_DEVICES-unset}')]"
  [ "$SIM_GPU" = 1 ] || echo "nvidia device nodes in container: [$(sim_exec bash -c 'ls /dev/nvidia* 2>/dev/null | paste -sd" " -')]"
  echo "--- replay"
  echo "backend: $BACKEND   precision: $PREC   score_threshold requested: ${THR:-stock 0.2}   container: $NAME   negative control: $NEG   rate: $RATE   delay: $DELAY   settle: $SETTLE   workspace: $WS"
  echo "param file passed through: ${PARAM_FILE:-none (stock-derived)}$([ -n "$PARAM_FILE" ] && echo "  sha256 $(sha256sum "$PARAM_FILE" | cut -d' ' -f1)")"
  echo "guard: $([ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && echo "on, max attempts $MAXA" || echo off)   jit prime: $JITP   tt url: ${TT_URL:--}"
  p3c_bevdet_provenance "$PREC" "$IN_BAG"
  p3_scripts_provenance replay_bevdet.sh replay_bevdet_inside.sh replay_bevdet.launch.xml bevdet_recorder.py bevdet_trt_guard.py p3c_common.sh compare_detections.py
  echo "host: $(hostname) nproc $(nproc) loadavg at start: $(cat /proc/loadavg)"
  echo "other ttaw-aw-* containers running at start:${stacks:- none}"
} >"$OUT/provenance.txt" 2>&1
log "provenance written ($(grep -m1 -c . "$OUT/provenance.txt") ... see $OUT/provenance.txt)"

# ---- attempts
GUARD=0; [ "$BACKEND" = tensorrt ] && [ "$NEG" = 0 ] && GUARD=1
leftover_check() {   # processes of a previous attempt that survived its stop (the container is ours: restart it when there are any)
  local n
  n="$(docker top "$NAME" -eo pid,args 2>/dev/null | grep -cE 'autoware_tensorrt_bevdet_node|ros2 (bag|launch)|bevdet_recorder')"
  if [ "${n:-0}" -gt 0 ]; then log "WARNING: $n leftover process(es) of the previous attempt: restarting the container"; echo "leftover processes: $n (container restarted)" >>"$OUT/attempts/leftovers.txt"; docker restart -t 5 "$NAME" >/dev/null 2>&1; sleep 2; fi
}
run_attempt() {   # run_attempt NAME  -> sets ATT_RC; writes attempts/NAME/verdict.json (guard verdict of the recorded output)
  local an="$1" ic
  mapfile -d '' -t ic < <(inside_cmd "$an")
  mkdir -p "$OUT/attempts/$an"
  log "attempt $an: ${ic[*]}"
  sim_exec "${ic[@]}" </dev/null 2>&1 | tee "$OUT/attempts/$an/console.txt" | grep -E '^\[replay_bevdet_inside' | sed 's/^/    /' >&2
  ATT_RC=${PIPESTATUS[0]}
  [ "$ATT_RC" != 2 ] && [ "$ATT_RC" != 3 ] || return 0
  local nexp; nexp="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("expected_outputs") or 15)' "$OUT/attempts/$an/replay_meta.json" 2>/dev/null || echo 15)"
  python3 -I "$SD/bevdet_trt_guard.py" verdict --attempt "$OUT/attempts/$an" --expect "${nexp:-15}" --out "$OUT/attempts/$an/verdict.json" >/dev/null 2>&1
  ATT_VERDICT_RC=$?
  python3 -I - "$OUT/attempts/$an/verdict.json" "$an" "$ATT_RC" <<'PY'
import json, sys
p, an, rc = sys.argv[1:4]
v = json.load(open(p)); v["attempt"] = an; v["inside_exit_code"] = int(rc); v["prime"] = an.endswith("_prime")
json.dump(v, open(p, "w"), indent=1)
print("    verdict %s: %s (messages %s, objects per frame %s)" % (an, v["reason"], v["messages"], v["objects_per_frame"]), file=sys.stderr)
PY
  return 0
}
ACC=""; N=0; ABORT=0; DEADSTART=0
if [ "$GUARD" = 1 ] && { [ "$JITP" = yes ] || { [ "$JITP" = auto ] && [ -z "$(ls -A "$P3C_JIT_CACHE" 2>/dev/null)" ]; }; }; then
  log "the CUDA JIT cache is empty (or --jit-prime yes): one unscored PRIME attempt first (the cold first frame takes ~2 s and loses the next sets)"
  run_attempt a0_prime
  [ "$ATT_RC" != 2 ] && [ "$ATT_RC" != 3 ] || ABORT=1
  [ "$ABORT" = 1 ] || leftover_check
fi
while [ "$ABORT" = 0 ]; do
  N=$((N + 1)); an="a$N"
  run_attempt "$an"
  if [ "$ATT_RC" = 2 ] || [ "$ATT_RC" = 3 ]; then ABORT=1; break; fi
  if [ "$GUARD" = 0 ]; then ACC="$an"; break; fi
  if [ "${ATT_VERDICT_RC:-1}" = 0 ]; then ACC="$an"; break; fi
  # a node that dies before it ever ran (inside exit 4, no message) three times in a row is not the stock defect (that one starts fine): stop instead of retrying a broken setup
  if [ "$ATT_RC" = 4 ] && [ "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["messages"])' "$OUT/attempts/$an/verdict.json" 2>/dev/null)" = 0 ]; then DEADSTART=$((DEADSTART + 1)); else DEADSTART=0; fi
  if [ "$DEADSTART" -ge 3 ]; then log "ABORT: the node died before producing anything in $DEADSTART consecutive attempts (see attempts/*/node.log): a setup fault, not the stock defect"; ABORT=1; ATT_RC=9; break; fi
  log "attempt $an DISCARDED by the guard ($(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["reason"])' "$OUT/attempts/$an/verdict.json" 2>/dev/null))"
  [ "$N" -lt "$MAXA" ] || break
  leftover_check
done
[ "$SIM_GPU" = 0 ] || nvidia-smi >"$OUT/nvidia_smi_end.txt" 2>&1
kill "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null; LOAD_PID=""
p3_gpu_sampler_stop

# ---- result: copy the accepted (or last) attempt's files up, the retry record, the summary
python3 -I "$SD/bevdet_trt_guard.py" retries --run "$OUT" --out "$OUT/retries.json" >/dev/null 2>&1
SRC="${ACC:-a$N}"
[ -d "$OUT/attempts/$SRC" ] || SRC=""
if [ -n "$SRC" ]; then
  cp -a "$OUT/attempts/$SRC"/. "$OUT"/ 2>/dev/null
  [ -n "$ACC" ] || log "no attempt accepted: the files of the LAST attempt ($SRC) were copied up for inspection"
  python3 -I "$SD/bevdet_trt_guard.py" summary --run "$OUT" --expect "$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("expected_outputs") or 15)' "$OUT/replay_meta.json" 2>/dev/null || echo 15)" \
    --ready-regex "${READY_RE:-$([ "$BACKEND" = tt ] && echo 'bevdet tt: ready' || echo 'Successfully created bevdet!')}" --json "$OUT/summary.json" --md "$OUT/summary.txt" >/dev/null 2>&1
fi
python3 -I - "$OUT" "$BACKEND" "$PREC" "${THR:-}" "$GUARD" "$ACC" "$N" "$MAXA" "$STACK" "${ATT_RC:-}" <<'PY'
import json, sys
out, backend, prec, thr, guard, acc, n, maxa, stack, rc = sys.argv[1:11]
r = json.load(open(out + "/retries.json")) if __import__("os").path.isfile(out + "/retries.json") else {}
json.dump({"backend": backend, "stack": stack, "precision": prec, "score_threshold_requested": float(thr) if thr else None, "guard": guard == "1",
           "accepted_attempt": acc or None, "scored_attempts": int(n), "max_attempts": int(maxa), "retries": r.get("retries") if guard == "1" else None, "discard_reasons": r.get("discard_reasons") if guard == "1" else None,
           "last_inside_exit_code": int(rc) if rc else None}, open(out + "/run_meta.json", "w"), indent=1)
print("run: backend %s %s thr %s, guard %s, scored attempts %s, accepted %s, retries %s, discard reasons %s" % (backend, prec, thr or "stock", "on" if guard == "1" else "off", n, acc or "NONE", r.get("retries"), r.get("discard_reasons")))
PY
{
  echo "loadavg at end: $(cat /proc/loadavg)"
  awk '{ if (NF >= 4) { n++; s += $2; if (min == "" || $2 < min) min = $2; if ($2 > max) max = $2 } } END { if (n) printf "loadavg 1-min over the run (%d samples every 2 s): min %.2f mean %.2f max %.2f (host has %d logical CPUs)\n", n, min, s / n, max, '"$(nproc)"' }' "$OUT/loadavg.txt"
} >>"$OUT/provenance.txt"
[ ! -f "$OUT/summary.txt" ] || sed 's/^/  /' "$OUT/summary.txt" >&2
log "done; output $OUT"
if [ "$ABORT" = 1 ]; then exit "${ATT_RC:-2}"; fi
if [ "$GUARD" = 1 ] && [ -z "$ACC" ]; then exit 8; fi   # 9: setup fault (see above) is returned via ABORT
[ "$BACKEND" = tt ] && exit "${ATT_RC:-0}"
[ "$NEG" = 1 ] && exit 0
exit 0
