#!/usr/bin/env bash
# build_trt_engines.sh - pre-warm the TensorRT engine cache for the Autoware models (tt-autoware, track A).
#
# Starts ONE container through scripts/autoware/run.sh (name ttaw-aw-engines) and runs each package's own launch file with
# build_only:=true, so every engine is built by exactly the code path the real node uses (same plugins, precision, profiles).
# Engines are written next to the ONNX files under $AUTOWARE_DATA/ml_models/** (bind mount, persists on the host).
# Engines are tied to GPU architecture + TensorRT version (here sm_120 + 10.8.0.43): never copy them to another machine or commit
# them (*.engine is in .gitignore); run this script on the new machine instead.
#
# USAGE
#   scripts/autoware/build_trt_engines.sh [--models LIST] [--force] [--bench] [--dry-run]
#     --models LIST  comma separated subset of: dp, centerpoint, centerpoint_tiny, yolox, yolox_tiny, tlr   (default: all)
#                      dp                diffusion planner v5.0: encoder + decoder + turn-indicator (fp32, TensorRT's default TF32 math)
#                      centerpoint       lidar_centerpoint base  (pts_voxel_encoder + pts_backbone_neck_head, fp16)
#                      centerpoint_tiny  lidar_centerpoint tiny  (fp16)
#                      yolox             tensorrt_yolox yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls (int8 with the fixed dynamic range
#                                        clip_value 6.0 from the shipped param file, no calibration images; see docs)
#                      yolox_tiny        tensorrt_yolox yolox-tiny (fp16)
#                      tlr               traffic-light fine detector (yolox-s, batch 6) + car/pedestrian classifiers (mobilenetv2, batch 6);
#                                        the stock logging simulator starts these even without cameras
#     --force        rebuild the selected models even if their engines are fine: the existing engine (+ .json profile) files are moved
#                    to <name>.bak first and dropped only after the new engines passed the checks below; if the rebuild fails the
#                    .bak files are put back (so a failed --force never leaves you without engines)
#     --bench        afterwards compile scripts/autoware/probe/trt_bench.cpp in the container and print steady-state latency of every
#                    selected engine (needs the GPU idle: close other GPU jobs for clean numbers)
#     --dry-run      print per model what would be done, without building: skip | build (engine missing) | rebuild(stale) (ONNX newer
#                    than the engine) | rebuild(corrupt) (empty, or TensorRT cannot deserialize it) | rebuild(forced), with the reason
#                    per engine. To tell corrupt from fine it runs the engine check below (one short container, GPU needed).
#   Idempotent: a model is skipped only when all its engines exist, are not older than their ONNX and load into TensorRT. The load
#   check compiles scripts/autoware/probe/trt_bench.cpp in the container (<1 s) and deserializes + runs every present engine once
#   (~0.3 s each). It catches truncated / garbage / wrong-TensorRT-version engines; TensorRT has no checksum, so bit flips inside
#   the weights are not detected (use --force for those). A check that cannot run (no GPU, no image) is reported as FAILED and never
#   treated as "corrupt". Stale or corrupt engines are moved to .bak, rebuilt by the node, and the .bak is dropped only once the new
#   engine exists, is not older than its ONNX and loads; otherwise the old file is put back and the script exits 1. A build whose
#   ros2 launch printed "process has died" counts as failed even though ros2 launch returned 0. Leftover *.bak (kill -9 only: INT/TERM
#   to the process group restore them) can be renamed back by hand. A plain "kill PID" (SIGTERM to the script alone) is handled
#   by bash only after the running build step ends: use Ctrl-C, or signal the process group, to stop at once.
#
# PREREQUISITES
#   scripts/data/fetch_ml_models.sh has installed the ONNX bundles under $AUTOWARE_DATA/ml_models, the Autoware image is pulled
#   (see scripts/autoware/run.sh), the NVIDIA CDI device is visible to Docker, and the GPU is NOT being used by another heavy job.
#   No sudo, no network access needed. Nothing is written to the repo: logs go to $TTAW_HOME/logs/build_trt_engines_<time>.log.
#   The container uses an empty workspace ($TTAW_ENGINE_WS, default $TTAW_HOME/engine_ws), never the colcon overlay in aw_ws.
#   Container names: ttaw-aw-engines, -check and -bench (base name overridable with TTAW_ENGINE_CONTAINER, e.g. for a parallel test run).
#
# MEASURED (RTX 5090, sm_120, TensorRT 10.8.0.43, driver 580.126.18, 32-core host; wall seconds incl. container exec + ROS start, one model at a time)
#   dp 34 s | centerpoint 29 s | centerpoint_tiny 29 s | yolox (int8) 299 s | yolox_tiny (fp16) 204 s | tlr 319 s (fine detector 235 s + two classifiers 45 s + 39 s)
#   => ~15 min for the full cold cache. The conv nets (YOLOX family) dominate: TensorRT 10.8 tactic search on sm_120 is slow, not hung.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"

MODELS="dp,centerpoint,centerpoint_tiny,yolox,yolox_tiny,tlr"
FORCE=0; BENCH=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --models)  [ $# -ge 2 ] || { echo "--models needs a value" >&2; exit 1; }; MODELS="$2"; shift 2 ;;
    --force)   FORCE=1; shift ;;
    --bench)   BENCH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "build_trt_engines.sh: unknown option '$1' (see --help)" >&2; exit 1 ;;
  esac
done
MODELS="$(printf '%s\n' ${MODELS//,/ } | awk '!seen[$0]++' | paste -sd, -)"   # a model listed twice is built once
for m in ${MODELS//,/ }; do
  case "$m" in dp|centerpoint|centerpoint_tiny|yolox|yolox_tiny|tlr) ;; *) echo "unknown model '$m' (dp, centerpoint, centerpoint_tiny, yolox, yolox_tiny, tlr)" >&2; exit 1 ;; esac
done

ML_HOST="$AUTOWARE_DATA/ml_models"
# Engines depend only on the ONNX files, the prebuilt packages in the image and TensorRT, so the container gets its own EMPTY
# workspace: a colcon overlay in the shared aw_ws (/ws/install) would otherwise be sourced and silently change which binaries run.
ENGINE_WS="${TTAW_ENGINE_WS:-$TTAW_HOME/engine_ws}"
LOG_DIR="$TTAW_HOME/logs"; mkdir -p "$LOG_DIR" "$ENGINE_WS"
CNAME="${TTAW_ENGINE_CONTAINER:-ttaw-aw-engines}"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/build_trt_engines_$STAMP.log"

# --- model table: ONNX inputs (relative to ml_models) that must exist --------------------------------------------------------
declare -A ONNX=(
  [dp]="diffusion_planner/v5.0/diffusion_planner_encoder.onnx diffusion_planner/v5.0/diffusion_planner_decoder.onnx diffusion_planner/v5.0/diffusion_planner_turn_indicator.onnx"
  [centerpoint]="lidar_centerpoint/base/pts_voxel_encoder.onnx lidar_centerpoint/base/pts_backbone_neck_head.onnx"
  [centerpoint_tiny]="lidar_centerpoint/tiny/pts_voxel_encoder.onnx lidar_centerpoint/tiny/pts_backbone_neck_head.onnx"
  [yolox]="tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx"
  [yolox_tiny]="tensorrt_yolox/yolox-tiny.onnx"
  [tlr]="traffic_light_fine_detector/tlr_car_ped_yolox_s_batch_6.onnx traffic_light_classifier/traffic_light_classifier_mobilenetv2_batch_6.onnx traffic_light_classifier/ped_traffic_light_classifier_mobilenetv2_batch_6.onnx"
)
# engines the node writes (relative to ml_models), index-paired with ONNX above (the i-th engine is built from the i-th ONNX)
declare -A ENGINES=(
  [dp]="diffusion_planner/v5.0/diffusion_planner_encoder_batch1_fp32.engine diffusion_planner/v5.0/diffusion_planner_decoder_batch1_fp32.engine diffusion_planner/v5.0/diffusion_planner_turn_indicator_batch1_fp32.engine"
  [centerpoint]="lidar_centerpoint/base/pts_voxel_encoder.engine lidar_centerpoint/base/pts_backbone_neck_head.engine"
  [centerpoint_tiny]="lidar_centerpoint/tiny/pts_voxel_encoder.engine lidar_centerpoint/tiny/pts_backbone_neck_head.engine"
  [yolox]="tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.engine"
  [yolox_tiny]="tensorrt_yolox/yolox-tiny.engine"
  [tlr]="traffic_light_fine_detector/tlr_car_ped_yolox_s_batch_6.engine traffic_light_classifier/traffic_light_classifier_mobilenetv2_batch_6.engine traffic_light_classifier/ped_traffic_light_classifier_mobilenetv2_batch_6.engine"
)
# launch command run inside the container (data_path / model paths are container paths: $AUTOWARE_DATA is mounted at /root/autoware_data)
ML=/root/autoware_data/ml_models   # container path
declare -A LAUNCH=(
  [dp]="ros2 launch autoware_diffusion_planner diffusion_planner.launch.xml data_path:=$ML build_only:=true"
  [centerpoint]="ros2 launch autoware_lidar_centerpoint lidar_centerpoint.launch.xml data_path:=$ML model_path:=$ML/lidar_centerpoint/base build_only:=true"
  [centerpoint_tiny]="ros2 launch autoware_lidar_centerpoint lidar_centerpoint.launch.xml data_path:=$ML model_path:=$ML/lidar_centerpoint/tiny build_only:=true"
  [yolox]="ros2 launch autoware_tensorrt_yolox yolox_s_plus_opt.launch.xml data_path:=$ML use_decompress:=false build_only:=true"
  [yolox_tiny]="ros2 launch autoware_tensorrt_yolox yolox_tiny.launch.xml data_path:=$ML use_decompress:=false build_only:=true"
  [tlr]="ros2 launch autoware_traffic_light_fine_detector traffic_light_fine_detector.launch.xml data_path:=$ML build_only:=true && ros2 launch autoware_traffic_light_classifier car_traffic_light_classifier.launch.xml data_path:=$ML build_only:=true && ros2 launch autoware_traffic_light_classifier pedestrian_traffic_light_classifier.launch.xml data_path:=$ML build_only:=true"
)

# --- preflight ---------------------------------------------------------------------------------------------------------------
missing=0
for m in ${MODELS//,/ }; do
  for f in ${ONNX[$m]}; do
    [ -f "$ML_HOST/$f" ] || { echo "build_trt_engines.sh: missing $ML_HOST/$f (run scripts/data/fetch_ml_models.sh)" >&2; missing=1; }
  done
done
[ "$missing" = 0 ] || exit 1
echo "engine cache pre-warm: models=$MODELS force=$FORCE bench=$BENCH log=$LOG"
# --- which models need work ------------------------------------------------------------------------------------------------
# Per engine: ok | missing | stale (ONNX newer than the engine) | corrupt (empty, or TensorRT cannot load it) | forced (--force) |
# unknown (could not be checked). Per model: skip | build | rebuild(stale) | rebuild(corrupt) | rebuild(forced) | FAILED.
# Engines that are present and fresh are loaded by the compiled probe trt_bench in ONE short container: exit 0/4 = loads (4 = random
# inputs gave non-finite outputs), "deserializeCudaEngine failed" without an out-of-memory/CUDA message = BAD, anything else = ERR.
# Only BAD means corrupt: a wrong verdict would move a 5-minute engine away, so a check that cannot run is FAILED, never "corrupt".
VSCRIPT='set -u; cd /tmp
g++ -std=c++17 -O2 /probe/trt_bench.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lcudart -ldl -o /tmp/trt_bench \
  || { for e in "$@"; do echo "CHECK $e ERR probe compile failed"; done; exit 0; }
PL=/opt/autoware/autoware_tensorrt_plugins/share/autoware_tensorrt_plugins/plugins/libautoware_tensorrt_plugins.so; pa=""; [ ! -f $PL ] || pa="--plugins $PL"
for e in "$@"; do
  out=$(/tmp/trt_bench --engine "$e" $pa --iters 1 --warmup 0 --warmup-ms 0 2>&1); rc=$?
  msg=$(grep -m1 -E "Error Code|cannot|failed|CUDA" <<<"$out" | cut -c1-200 || true)
  if [ $rc = 0 ] || [ $rc = 4 ]; then echo "CHECK $e OK"
  elif [ $rc = 1 ] && grep -q "deserializeCudaEngine failed" <<<"$out" && ! grep -qE "OutOfMemory|out of memory|Cuda Runtime|CUDA" <<<"$out"; then echo "CHECK $e BAD $msg"
  else echo "CHECK $e ERR rc=$rc $msg"; fi
done'
declare -A CHK=() EST=() STATE=()
check_engines() {  # check_engines REL_ENGINE... -> CHK[rel]=OK|BAD|ERR
  local e line f st rest out; local -a args=()
  for e in "$@"; do args+=("$ML/$e"); CHK[$e]=ERR; done
  out="$("$SCRIPT_DIR/run.sh" --name "$CNAME-check" --rm --ws "$ENGINE_WS" -v "$SCRIPT_DIR/probe:/probe:ro" -- bash -c "$VSCRIPT" bash "${args[@]}" 2>&1 || true)"
  case "$out" in *"CHECK "*) ;; *) echo "    engine check could not run: $(tail -n 3 <<<"$out")" ;; esac
  while IFS= read -r line; do
    case "$line" in "CHECK "*) read -r _ f st rest <<<"$line"; CHK[${f#"$ML/"}]="$st"; [ "$st" = OK ] || echo "    check $st ${f#"$ML/"}: $rest" ;; esac
  done <<<"$out"
}
classify() {
  local m e o i s detail; local -a eng onx pend=()
  for m in ${MODELS//,/ }; do
    eng=(${ENGINES[$m]}); onx=(${ONNX[$m]})
    for i in "${!eng[@]}"; do
      e=${eng[$i]}; o=${onx[$i]}
      if   [ ! -e "$ML_HOST/$e" ]; then EST[$e]=missing
      elif [ "$FORCE" = 1 ]; then EST[$e]=forced
      elif [ ! -s "$ML_HOST/$e" ]; then EST[$e]=corrupt
      elif [ "$ML_HOST/$o" -nt "$ML_HOST/$e" ]; then EST[$e]=stale
      else EST[$e]=ok; pend+=("$e"); fi
    done
  done
  if [ ${#pend[@]} -gt 0 ]; then
    check_engines "${pend[@]}"
    for e in "${pend[@]}"; do case "${CHK[$e]}" in OK) ;; BAD) EST[$e]=corrupt ;; *) EST[$e]=unknown ;; esac; done
  fi
  for m in ${MODELS//,/ }; do
    s=skip; detail=""
    for e in ${ENGINES[$m]}; do
      [ "${EST[$e]}" = ok ] || detail+=" ${e##*/}=${EST[$e]}"
      case "${EST[$e]}" in
        unknown) s=FAILED ;;
        corrupt) [ "$s" = FAILED ] || s="rebuild(corrupt)" ;;
        stale)   case "$s" in FAILED|"rebuild(corrupt)") ;; *) s="rebuild(stale)" ;; esac ;;
        forced)  s="rebuild(forced)" ;;
        missing) [ "$s" != skip ] || s=build ;;
      esac
    done
    STATE[$m]=$s
    echo "  [$s] $m:${detail:- all engines present, not older than their ONNX, load into TensorRT}"
  done
}
classify
if [ "$DRY" = 1 ]; then
  rc=0
  for m in ${MODELS//,/ }; do
    case "${STATE[$m]}" in skip) ;; FAILED) rc=1 ;; *) echo "  $m would run: ${LAUNCH[$m]}" ;; esac
  done
  exit $rc
fi
TODO=(); FAILED=()
for m in ${MODELS//,/ }; do
  case "${STATE[$m]}" in skip) ;; FAILED) FAILED+=("$m(cannot check engines)") ;; *) TODO+=("$m") ;; esac
done

# --- engines that get replaced are moved to <engine>.bak (+ .json.bak) and dropped only after the new ones passed the checks -------
PENDING=()   # models whose .bak files are not settled yet
aside() {  # aside MODEL: move the stale / corrupt / forced engines (+ profile json) away so the node builds a fresh one
  local e
  PENDING+=("$1")
  for e in ${ENGINES[$1]}; do
    case "${EST[$e]}" in stale|corrupt|forced) ;; *) continue ;; esac
    [ ! -e "$ML_HOST/$e" ] || mv -f "$ML_HOST/$e" "$ML_HOST/$e.bak"
    [ ! -e "$ML_HOST/${e%.engine}.json" ] || mv -f "$ML_HOST/${e%.engine}.json" "$ML_HOST/${e%.engine}.json.bak"
  done
}
settle() {  # settle MODEL keep|restore: drop the .bak files, or put them back over whatever the failed build left
  local e j x; local -a left=()
  for e in ${ENGINES[$1]}; do
    case "${EST[$e]}" in stale|corrupt|forced) ;; *) continue ;; esac   # only what aside() moved
    j="${e%.engine}.json"
    if [ "$2" = restore ] && [ -e "$ML_HOST/$e.bak" ]; then
      rm -f "$ML_HOST/$e" "$ML_HOST/$j"; mv -f "$ML_HOST/$e.bak" "$ML_HOST/$e"
      [ ! -e "$ML_HOST/$j.bak" ] || mv -f "$ML_HOST/$j.bak" "$ML_HOST/$j"
    fi
    rm -f "$ML_HOST/$e.bak" "$ML_HOST/$j.bak"
  done
  for x in "${PENDING[@]}"; do [ "$x" = "$1" ] || left+=("$x"); done
  PENDING=("${left[@]}")
}
# Ctrl-C / SIGTERM / error exit while a rebuild is under way: stop the build container first (it would keep writing engines for
# minutes after this script is gone), then put the old engines back
rollback() { [ ${#PENDING[@]} -eq 0 ] || { docker stop -t 10 "$CNAME" >/dev/null 2>&1 || true; for m in "${PENDING[@]}"; do settle "$m" restore; done; }; }
trap rollback EXIT
trap 'exit 130' INT; trap 'exit 143' TERM; trap 'exit 129' HUP

# --- build ---------------------------------------------------------------------------------------------------------------------
if [ ${#TODO[@]} -gt 0 ]; then
  for m in "${TODO[@]}"; do aside "$m"; done
  SCRIPT="set -u; fail=0"
  for m in "${TODO[@]}"; do
    # ros2 launch returns 0 even when the node died ("process has died ... exit code 1"), so the output is kept and searched as well
    SCRIPT+="; echo \"=== BUILD $m\"; t0=\$(date +%s.%N); ( ${LAUNCH[$m]} ) 2>&1 | tee /tmp/ttaw_build_$m.out; rc=\${PIPESTATUS[0]}; t1=\$(date +%s.%N)"
    SCRIPT+="; if grep -q 'process has died' /tmp/ttaw_build_$m.out; then echo 'BUILD_ERROR model=$m: a launched process has died (ros2 launch itself exits 0)'; rc=1; fi"
    SCRIPT+="; printf 'BUILD_RESULT model=$m rc=%s seconds=%s\n' \$rc \$(awk \"BEGIN{printf \\\"%.1f\\\", \$t1 - \$t0}\"); [ \$rc = 0 ] || fail=1"
  done
  SCRIPT+="; exit \$fail"
  echo "building: ${TODO[*]} (the first run takes minutes per model: conv nets 3-5 min each on sm_120 / TensorRT 10.8; see $LOG)"
  set +e
  "$SCRIPT_DIR/run.sh" --name "$CNAME" --rm --ws "$ENGINE_WS" -- bash -c "$SCRIPT" 2>&1 | tee "$LOG" | grep --line-buffered -E "^=== BUILD|BUILD_RESULT|Engine generation completed|ERROR|\[E\]|rror:" 
  RC=${PIPESTATUS[0]}
  set -e
  # settle every model: the node's exit code is not enough (the node can reuse an old engine), so look at the files themselves
  declare -a post=()
  declare -A WHY=()
  for m in "${TODO[@]}"; do
    res="$(grep -E "^BUILD_RESULT model=$m rc=" "$LOG" || true)"
    case "$res" in *" rc=0 "*) WHY[$m]="" ;; "") WHY[$m]="no BUILD_RESULT (the build did not run)" ;; *) WHY[$m]="build failed (rc!=0 or a launched process died)" ;; esac
    eng=(${ENGINES[$m]}); onx=(${ONNX[$m]})
    for i in "${!eng[@]}"; do
      e=${eng[$i]}; o=${onx[$i]}
      if [ ! -s "$ML_HOST/$e" ]; then WHY[$m]+="; ${e##*/} missing"
      elif [ "$ML_HOST/$o" -nt "$ML_HOST/$e" ]; then WHY[$m]+="; ${e##*/} is older than ${o##*/} (the node reused the stale engine, or the ONNX mtime is in the future: check the clock)"
      elif [ "${EST[$e]}" != ok ]; then post+=("$e"); fi
    done
  done
  if [ ${#post[@]} -gt 0 ]; then
    echo "checking the new engines:"; CHK=(); check_engines "${post[@]}"
    for m in "${TODO[@]}"; do
      for e in ${ENGINES[$m]}; do
        [ "${EST[$e]}" != ok ] && [ -s "$ML_HOST/$e" ] || continue   # only engines this run replaced (missing ones are reported above)
        case "${CHK[$e]:-}" in OK) ;; BAD) WHY[$m]+="; ${e##*/} does not load into TensorRT" ;; *) WHY[$m]+="; ${e##*/} could not be validated (check ${CHK[$e]:-ERR})" ;; esac
      done
    done
  fi
  for m in "${TODO[@]}"; do
    if [ -z "${WHY[$m]}" ]; then settle "$m" keep; echo "  [ok] $m: ${STATE[$m]} done"
    else settle "$m" restore; FAILED+=("$m"); echo "  [FAILED] $m: ${WHY[$m]#; } (engines moved aside for the rebuild were put back)" >&2; fi
  done
  [ "$RC" = 0 ] || [ ${#FAILED[@]} -gt 0 ] || FAILED+=("run.sh rc=$RC")
fi
[ ${#FAILED[@]} -eq 0 ] || { echo "build_trt_engines.sh: FAILED: ${FAILED[*]}; see $LOG" >&2; exit 1; }

# --- verify --------------------------------------------------------------------------------------------------------------------
echo; echo "engine                                                                          size"
bad=0
for m in ${MODELS//,/ }; do
  for e in ${ENGINES[$m]}; do
    if [ -s "$ML_HOST/$e" ]; then printf '  %-80s %10s B\n' "$e" "$(stat -c %s "$ML_HOST/$e")"; else printf '  %-80s MISSING\n' "$e"; bad=1; fi
  done
done
[ "$bad" = 0 ] || { echo "build_trt_engines.sh: some engines are missing, see $LOG" >&2; exit 1; }

# --- optional latency benchmark ------------------------------------------------------------------------------------------------
if [ "$BENCH" = 1 ]; then
  echo; echo "benchmark (trt_bench, 300 iterations after a 1.5 s warm-up, random inputs; GPU latency in ms)"
  BSCRIPT='set -e; g++ -std=c++17 -O2 /probe/trt_bench.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvinfer_plugin -lcudart -ldl -o /tmp/trt_bench'
  for m in ${MODELS//,/ }; do
    for e in ${ENGINES[$m]}; do
      # dynamic-shape CenterPoint engines are timed at the optimization profile's opt and max shapes, everything else at opt
      profiles="opt"; case "$e" in lidar_centerpoint/*) profiles="opt max" ;; esac
      for pr in $profiles; do
        BSCRIPT+="; /tmp/trt_bench --engine $ML/$e --profile $pr --label ${e}@$pr 2>&1 | grep -E '^BENCH|failed|rror'"
      done
    done
  done
  "$SCRIPT_DIR/run.sh" --name "$CNAME-bench" --rm --ws "$ENGINE_WS" -v "$SCRIPT_DIR/probe:/probe:ro" -- bash -c "$BSCRIPT" 2>&1 \
    | tee -a "$LOG" | sed -E 's/^BENCH label=([^ ]+) mode=[^ ]+ profile=[^ ]+ iters=[0-9]+ mean_ms=([0-9.]+) median_ms=([0-9.]+) p95_ms=([0-9.]+) p99_ms=([0-9.]+).*/  \1  mean \2  median \3  p95 \4  p99 \5/'
fi
echo "done. Engines live under $ML_HOST (tied to this GPU + TensorRT version; never commit or copy them)."
