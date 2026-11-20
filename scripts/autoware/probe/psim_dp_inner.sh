#!/usr/bin/env bash
# psim_dp_inner.sh - runs INSIDE the Autoware container (started by scripts/autoware/smoke_dp_planning_sim.sh): headless planning simulator
# with planning_setting:=diffusion_planner, sets an initial pose + goal on the sample map, then samples the diffusion planner's own timing topics.
# Environment (all optional): SIM_WAIT (s to wait for the stack, 75), SAMPLE_S (s to sample, 25), RUN_DIR (log dir, /ws/ttaw_psim),
#   START="x y z yaw", GOAL="x y z yaw" (map frame; defaults = start/goal on lanelet 103 of sample-map-planning), CUDA_GRAPH=1 to set model.use_cuda_graph.
# Deliberately "set -uo pipefail" WITHOUT -e: a failing step must not skip the cleanup and the report; steps print their own rc and the script ends with an explicit verdict.
set -uo pipefail
RUN_DIR="${RUN_DIR:-/ws/ttaw_psim}"; mkdir -p "$RUN_DIR"
SIM_WAIT="${SIM_WAIT:-75}"; SAMPLE_S="${SAMPLE_S:-25}"
START="${START:-3639.794 73596.619 19.58 -1.44394}"
GOAL="${GOAL:-3651.339 73505.982 18.97 -1.44418}"
MAP=/root/autoware_data/maps/sample-map-planning

# autoware_planning_launch 0.53 starts a demo_nodes_cpp/parameter_blackboard (velocity_smoother stand-in) for the diffusion planner; the image lacks it.
if ! ros2 pkg prefix demo_nodes_cpp >/dev/null 2>&1; then
  echo "[psim] installing ros-humble-demo-nodes-cpp inside this (ephemeral) container (root in the container = host user; needs network)"
  (apt-get update -qq && apt-get install -y -qq --no-install-recommends ros-humble-demo-nodes-cpp) >"$RUN_DIR/apt.log" 2>&1 || { echo "[psim] apt install failed, see $RUN_DIR/apt.log" >&2; exit 2; }
  # shellcheck disable=SC1091
  set +u; source /opt/ros/humble/setup.bash; [ -f /opt/autoware/setup.bash ] && source /opt/autoware/setup.bash; set -u
fi

EXTRA=()
[ "${CUDA_GRAPH:-0}" = 1 ] && EXTRA+=("diffusion_planner_param_path:=/ws/ttaw_psim/dp_cuda_graph.param.yaml") && \
  sed 's/use_cuda_graph: false/use_cuda_graph: true/' "$(ros2 pkg prefix autoware_diffusion_planner)/share/autoware_diffusion_planner/config/diffusion_planner.param.yaml" >"$RUN_DIR/dp_cuda_graph.param.yaml"

ros2 launch autoware_launch planning_simulator.launch.xml map_path:=$MAP vehicle_model:=sample_vehicle sensor_model:=sample_sensor_kit \
  rviz:=false planning_setting:=diffusion_planner "${EXTRA[@]}" >"$RUN_DIR/sim.log" 2>&1 &
LAUNCH_PID=$!
echo "[psim] launched (pid $LAUNCH_PID), waiting ${SIM_WAIT}s for the stack"; sleep "$SIM_WAIT"
kill -0 "$LAUNCH_PID" 2>/dev/null || { echo "[psim] launch died, see $RUN_DIR/sim.log" >&2; tail -5 "$RUN_DIR/sim.log" >&2; exit 3; }

yaml_pose() { python3 -c "
import math,sys; x,y,z,yaw=map(float,sys.argv[1:5])
print('{position: {x: %f, y: %f, z: %f}, orientation: {x: 0.0, y: 0.0, z: %f, w: %f}}'%(x,y,z,math.sin(yaw/2),math.cos(yaw/2)))" $1; }
for i in 1 2 3; do
  timeout 20 ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
    "{header: {frame_id: map}, pose: {pose: $(yaml_pose "$START"), covariance: [0.25,0,0,0,0,0, 0,0.25,0,0,0,0, 0,0,0.01,0,0,0, 0,0,0,0.01,0,0, 0,0,0,0,0.01,0, 0,0,0,0,0,0.0685]}}" >/dev/null 2>&1
  sleep 3
done
sleep 10
timeout 20 ros2 topic pub --once /planning/mission_planning/goal geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: $(yaml_pose "$GOAL")}" >/dev/null 2>&1
sleep 8

echo "[psim] diffusion planner topics:"; ros2 topic list | grep -i diffusion_planner | sed 's/^/    /'
echo "[psim] candidate_trajectories rate:"; timeout 8 ros2 topic hz /planning/generator/diffusion_planner/candidate_trajectories 2>&1 | grep -E "average rate" | tail -1
python3 /probe/rt_topic_stats.py 'diffusion_planner.*debug/(inference|processing)_time_ms' --seconds "$SAMPLE_S" | tee "$RUN_DIR/stats.txt"
echo "[psim] route-less warnings in node log (expected only before the goal was set):"
grep -c "There is no input data" "$RUN_DIR/sim.log" || true

kill -INT "$LAUNCH_PID" 2>/dev/null; sleep 8; kill -TERM "$LAUNCH_PID" 2>/dev/null; wait "$LAUNCH_PID" 2>/dev/null
grep -q "STAT .*inference_time_ms n=[1-9]" "$RUN_DIR/stats.txt" && echo "[psim] PASS: the diffusion planner ran inference inside the planning simulator" || { echo "[psim] FAIL: no inference_time_ms samples" >&2; exit 1; }
