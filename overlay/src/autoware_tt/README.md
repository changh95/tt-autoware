# autoware_tt

Launch-only ROS 2 package of the tt-autoware overlay (Phase 4, `docs/phase4/README.md`): one `backend` argument that
decides whether the Diffusion Planner and CenterPoint run on TensorRT (stock) or on a Tenstorrent model server. There is
no code, no node and no parameter file in it. `bin/autoware-tt` does not depend on this package; it is the in-ROS form
of what `bin/autoware-tt launch` already does through `scripts/autoware/run_planning_sim.sh` and
`scripts/autoware/run_logging_p3.sh`.

**Status: UNVERIFIED end to end.** The files were checked for well-formed XML only. No ROS container was started, no
colcon build was run and `ros2 launch` was never called on this package. See "What is not verified" below.

## What it does

```
ros2 launch autoware_tt autoware_tt.launch.xml map_path:=<map dir> backend:=tt planning_setting:=diffusion_planner
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `backend` | `tensorrt` | `tensorrt` or `tt`; the default of the two arguments below |
| `planner_backend` | `$(var backend)` | Diffusion Planner backend |
| `centerpoint_backend` | `$(var backend)` | CenterPoint backend |
| `simulator` | `planning_simulator` | `planning_simulator` or `logging_simulator`: the launch file of `autoware_launch` that is included |
| `map_path` | none (required) | map directory, as the included launch file requires |
| `vehicle_model`, `sensor_model` | `sample_vehicle`, `sample_sensor_kit` | forwarded unchanged |

With `tt` the launch file sets, before it includes the simulator launch file:

| Module | Launch argument set | File it points at |
| --- | --- | --- |
| Diffusion Planner | `diffusion_planner_param_path` | `$TTAW_TT_PARAM_DIR/diffusion-planner.param.yaml` |
| CenterPoint | `centerpoint_common_param_path` | `$TTAW_TT_PARAM_DIR/centerpoint.param.yaml` |

With `tensorrt` it sets nothing and the stock launch file runs as it is. Any other value for the backend arguments
behaves like `tensorrt` (nothing is set): spell it `tt` exactly.

Other arguments of the stock launch files (`rviz:=false`, `lidar_detection_model:=centerpoint`, `planning_setting:=...`)
are not declared here; give them on the command line as for the stock launch files. Two of them matter:

- The Diffusion Planner node only starts with `planning_setting:=diffusion_planner` (the stock default is `rule_based`).
  `planner_backend:=tt` alone leaves the parameter file unused.
- CenterPoint only runs in `logging_simulator` (the planning simulator starts no perception) and needs
  `lidar_detection_model:=centerpoint` (or `centerpoint/centerpoint_tiny`); see the argument list in the header of
  `scripts/autoware/run_logging_p3.sh` for the set a working run used.

## Modules not covered

YOLOX, BEVDet and BEVFormer have no integrated launch here (they are replay-only, `scripts/autoware/replay_*.sh`).
This wrapper deliberately does not set `yolox_param_path` (declared by three YOLOX launch files, so one setting would hit
the traffic light detector too) or `param_file` (a generic name shared by BEVDet and BEVFormer; `autoware_launch` does
not forward it for BEVDet and does not include BEVFormer at all; section 7 of `docs/phase3/bevdet-backend.md` and of
`docs/phase3/bevformer-backend.md`, "The integrated launch is not covered"). Their rendered files are still written by
`bin/autoware-tt backend render` for the replay scripts.

## TTAW_TT_PARAM_DIR

The parameter files come from `bin/autoware-tt backend render`, which writes `<model>.param.yaml` files plus
`render.json` into one directory (default `$TTAW_HOME/logs/aw_sim/autoware_tt_params/<layout>`). Each file differs from
the stock file by four added lines: `backend: "tt"`, `tt:`, `server_url` and `request_timeout_ms` (in the planner file the
existing `backend` line is replaced by the first of them, and its trailing comment is kept).

`TTAW_TT_PARAM_DIR` must name that directory **as the container sees it**. The simulator scripts start the container with
the log root (`$SIM_LOG_ROOT`, default `$TTAW_HOME/logs/aw_sim`) bind-mounted at `/ttaw_logs`
(`scripts/autoware/sim_common.sh`, the `run.sh` call with `-v "$SIM_LOG_ROOT:/ttaw_logs"`). With the default render
directory that gives:

```
TTAW_TT_PARAM_DIR=/ttaw_logs/autoware_tt_params/machine1        # layout machine1, default --out
```

A container started some other way needs the same mount and variable, for example with `run.sh`:

```
scripts/autoware/run.sh --ws "$TTAW_HOME/aw_ws_tt" -v "$TTAW_HOME/logs/aw_sim:/ttaw_logs" \
  -e TTAW_TT_PARAM_DIR=/ttaw_logs/autoware_tt_params/machine1 \
  -- ros2 launch autoware_tt autoware_tt.launch.xml map_path:=/root/autoware_data/maps/sample-map-planning backend:=tt ...
```

The variable has no default in the launch file: with `backend:=tt` and the variable unset, the launch stops with an error
(it is only read for `tt`). The server URL inside each rendered file is the in-network name of the container
(`http://tt-model-<package>-<profile>:<port>`), so the Autoware container must be on the same docker network as the
server (`ttaw`, the `run.sh` default), and the server must be running (`bin/autoware-tt up <model>`) before the launch.

## Getting it into the workspace

`overlay/src/<package>/` is the source of truth for new packages: `scripts/autoware/overlay_sync.sh apply` loops over
`overlay/src/*/package.xml` and copies this package to `universe/autoware_universe/ttaw/autoware_tt/` of the staging
workspace `$TTAW_HOME/aw_ws_tt`, with no script change. Building is a second step and needs an extra pin:
`overlay_sync.sh build` pins `autoware_diffusion_planner`, `autoware_lidar_centerpoint` and `autoware_tt_client` only, and
`build_overlay.sh` selects an unchanged package only when it is pinned, so the root README's install path (section 3, steps
6 and 7) does not build this package by itself. Extra arguments of `build` are forwarded to `build_overlay.sh`, where `--pin`
can be repeated, so `scripts/autoware/overlay_sync.sh build --pin autoware_tt` should select it. What was checked: the
forwarding in both scripts, and `build_overlay.sh --dry-run` with the four pins printed all four `--pin` flags; the colcon
build itself was not run (UNVERIFIED). `bin/autoware-tt doctor` reports the package as item `aw.pkg.autoware_tt` (WARN while
it is not installed; it is optional). A launch-only package has nothing to compile; launching the file by its path
(`ros2 launch /ws/src/universe/autoware_universe/ttaw/autoware_tt/launch/autoware_tt.launch.xml ...`) should also work
without building it (not tried).

`apply` and `build` must not run while another session has `aw_ws_tt` mounted in a running container. They were not run
for this package.

## What is not verified

- Everything about the launch behaviour. The central assumption: a `let` tag in this file sets a launch configuration, and
  the arguments that the nested launch files declare with a default (`planning.launch.xml`, `object_recognition_*.launch.xml`)
  keep a configuration that is already set when they are reached through the includes. `run_planning_sim.sh` relies on the
  same mechanism with the command-line form `diffusion_planner_param_path:=...`; the `let` form was never run.
- That the `if="$(eval ...)"` condition and the `$(env TTAW_TT_PARAM_DIR)` without a default behave as described (the
  `eval` form is the one the stock launch files use; the unset-variable failure is the documented behaviour of `$(env)`).
- That `colcon` accepts the package and installs the launch directory (the `CMakeLists.txt` is the minimal ament form).
- That a simulator started this way reaches the same state as the one `run_planning_sim.sh` and `run_logging_p3.sh` start.
  Those two scripts are the measured paths of Phase 1 to 3; this wrapper is not.
