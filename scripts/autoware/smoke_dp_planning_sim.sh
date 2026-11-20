#!/usr/bin/env bash
# smoke_dp_planning_sim.sh - run the Autoware planning simulator headless with the diffusion planner (TensorRT) and report its latency.
#
# Proves the whole DP node (map -> lanelet preprocessing -> TensorRT encoder + 11 decoder calls + DPM solver -> trajectory) runs on the
# RTX 5090 inside the prebuilt image: sets an initial pose and a goal on sample-map-planning, then samples the node's own
# debug/inference_time_ms and debug/processing_time_ms topics and the candidate_trajectories rate.
#
# USAGE: scripts/autoware/smoke_dp_planning_sim.sh [--cuda-graph]
#   --cuda-graph  run with model.use_cuda_graph: true (default false, as shipped)
# Needs: the Autoware image, scripts/data/fetch_autoware_samples.sh + fetch_ml_models.sh done, the DP engines (build_trt_engines.sh --models dp;
#   otherwise the node builds them on first start, ~35 s), network access once for `apt-get install ros-humble-demo-nodes-cpp` inside the
#   ephemeral container (the image lacks it, planning_launch needs it for planning_setting:=diffusion_planner).
# Takes ~3 min. Environment: SIM_WAIT, SAMPLE_S, START, GOAL (see probe/psim_dp_inner.sh). Logs: $TTAW_ENGINE_WS/ttaw_psim/ (sim.log, stats.txt).
# Exit 0 when inference samples were seen. Uses a private empty workspace so a colcon overlay in aw_ws cannot change what runs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../env.sh
source "$SCRIPT_DIR/../env.sh"
CG=0
for a in "$@"; do case "$a" in --cuda-graph) CG=1 ;; -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;; *) echo "unknown option $a" >&2; exit 1 ;; esac; done
WS="${TTAW_ENGINE_WS:-$TTAW_HOME/engine_ws}"; mkdir -p "$WS"
for f in "$AUTOWARE_DATA/maps/sample-map-planning/lanelet2_map.osm" "$AUTOWARE_DATA/ml_models/diffusion_planner/v5.0/diffusion_planner_encoder.onnx"; do
  [ -f "$f" ] || { echo "missing $f (run scripts/data/fetch_autoware_samples.sh / fetch_ml_models.sh)" >&2; exit 1; }
done
exec "$SCRIPT_DIR/run.sh" --name ttaw-aw-dp-smoke --rm --ws "$WS" -v "$SCRIPT_DIR/probe:/probe:ro" -e "CUDA_GRAPH=$CG" \
  -e "SIM_WAIT=${SIM_WAIT:-75}" -e "SAMPLE_S=${SAMPLE_S:-25}" ${START:+-e "START=$START"} ${GOAL:+-e "GOAL=$GOAL"} -- bash /probe/psim_dp_inner.sh
