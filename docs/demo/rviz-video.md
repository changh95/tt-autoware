# Demo video: the Diffusion Planner on a route with bus, pedestrian and car interventions

The owner asked for a video of the planner working: a start pose, a checkpoint and a goal chosen arbitrarily, with buses, pedestrians and cars put in the ego's way, recorded while the ego handles them. This page is about the tooling that records such a take and grades it. A take is never edited or faked: every take gets a verdict computed from what was measured, and failed takes are kept.

Status (2026-12-03): `showcase_1` has been driven by the real planner on the Tenstorrent backend. Take 2 (2026-11-25) and take 3 (2026-12-03 00:38 KST, repo 3e4c4ab) are both **PASS** (arrived, no footprint overlap). Take 3 is published in the GitHub release [`demo-videos`](https://github.com/changh95/tt-autoware/releases/tag/demo-videos) as `diffusion_planner_tt_p150_showcase_1.mp4` (142.5 s, 1920x1080, 15 fps): parked car passed at 2.05 m, pedestrian 1 yielded (min gap 2.23 m), bus yielded (4.18 m), slow car yielded and followed (5.95 m), pedestrian 2 yielded (5.32 m), max speed 4.5 m/s, max offset from the route centre line 0.63 m. The text below up to "Next run" is the round 3 record of 2026-11-25 and is kept as it was.

| File | What it is |
| --- | --- |
| `scripts/autoware/record_rviz_video.sh` | host side: a second RViz offscreen (Xvfb in the container, software GL), ffmpeg, the take (detached, polled), checks, cleanup |
| `scripts/autoware/video_scenario.py` | in the container: route, interventions, live captions, ground truth, verdict; `--check`, `--pick-route`, `--make-rviz-config`, `--traffic-from-log` need no ROS; `--emergency-cleanup` is the recorder's last resort |
| `scripts/autoware/video_lib.py` | the pure logic of both (map, placement, motion, monitor, captions, verdict, rviz_assist log parsing, RViz config copy), standard library + PyYAML |
| `scripts/autoware/video_scenarios/showcase_1.json` | the default take (frozen route and interventions) |
| `scripts/autoware/video_scenarios/hard_blocked_lane.json` | the known failure, on request only (`--allow-hard`) |
| `scripts/autoware/test_video_scenario.py` | host tests, including whole takes against a fake ROS stack |

## Record a take

Prerequisites: the interactive session is running (`scripts/autoware/run_rviz_sim.sh --backend tt`, container `ttaw-aw-viz`, started from this checkout so that `/ttaw_scripts` has the new scripts; a different copy there is warned about, the take runs the container's copy), and the Tenstorrent planner server answers `GET /health` with `"status": "ok"`.

```bash
scripts/autoware/record_rviz_video.sh --dry-run                     # prints every command, touches nothing
scripts/autoware/record_rviz_video.sh                               # = --scenario showcase_1, 1920x1080, 15 fps, top-down view
scripts/autoware/record_rviz_video.sh --scenario showcase_1 --view follow --size 1280x720
scripts/autoware/record_rviz_video.sh --scenario hard_blocked_lane --allow-hard   # the known failure, on request
```

What it does, in order:
1. A lock: one take at a time (exit 3 while another runs).
2. Preflight: container up, mounts, script hashes, planner server healthy (exit 3 otherwise). `video_scenario.py --check` inside the container.
3. Tools in the container: `ffmpeg xvfb x11-utils` (+ `libgl1-mesa-dri`) with apt when missing, as root in the container, `timeout 600`. `TTAW_VIDEO_APT=0` forbids apt. The install is **refused (exit 3)** when `apt-get install -s` shows that it would upgrade (`Inst PKG [OLDVER] ...`) or remove (`Remv PKG ...`) a package that is already installed: the running stack and the owner's RViz have libraries such as libavcodec and mesa loaded. The better route is to bake the tools into the derived image: add `ffmpeg xvfb x11-utils` to the `apt-get install` line of `scripts/autoware/Dockerfile.derived`, rebuild with `scripts/autoware/build_derived_image.sh`, and start the session with `TTAW_AW_IMAGE=ttaw-autoware:humble-2.0.0-dp`.
4. Xvfb on the first free display from `:99`. A copy of the session's `autoware.rviz` made for the video. `rviz2` on that display with `LIBGL_ALWAYS_SOFTWARE=1`, `LP_NUM_THREADS=4`, `nice 10`. Wait for its window and 8 s of rendering (`--warmup`).
5. The take: `video_scenario.py` runs detached in the container with pid, log and exit-code files, with `--wait-recording 30`. The recorder polls it and streams its console. The take waits for the localization and operation-mode states (not for odometry: an ego that is not localized publishes none), puts the ego at the start, sets the counts and the route, and places the objects that stand from the start. Then it writes `report.ready`.
6. On `report.ready`, `ffmpeg -f x11grab` starts at `nice 10` (H.264, yuv420p, constant frame rate, `+faststart`), cropped to the 3D panel ("The frame" below). Once ffmpeg runs, the recorder touches `report.recording`. The take then shows its start caption for the 3 s pre-roll and engages. Without `report.recording` within 30 s the take goes on, and its report has a warning. A take that ends before `report.ready` (setup failed, crash) records no video.
7. ffmpeg stopped with SIGINT, so the mp4 is finalised. ffprobe check (codec, size, duration, frame count).
8. rviz2 and Xvfb stopped through their pid files. The files are moved (or copied and compared) out of `/ttaw_logs/video_work/<id>`, which is removed only when every file arrived. Otherwise it is kept, and the exit code is 4.

**The frame.** The RViz window has chrome around its 3D render panel:
- the menu bar and the tool bar with the interactive 2D Dummy tools (71 px at the top);
- the dock handles (25 px on each side);
- the status bar with "Reset" and "15 fps" (38 px at the bottom).

These margins were measured at 1920x1080 on frames 10, 40 and 80 of the first take, and are the same on all three. `--crop auto` (the default) records only the panel, `crop=1870:970:25:71`. The panel is centred and padded back to the full size with the render background colour (`pad=1920:1080:25:55:color=0x0f1417`), so there is no scaling and no distortion, and the video keeps `--size`. Other sizes use the same margins (1280x720 gives a 1230x610 panel), but they were measured only at 1920x1080. `--crop none` records the whole window; `--crop L,R,T,B` sets other margins.

A trap does the stopping on every exit path. It ignores a second Ctrl-C while it cleans up (exit 130). The take gets SIGTERM and up to 40 s to delete its objects, restore the counts and write its report. If the take left **no** report (killed: exit 137, or crashed early), the trap runs `video_scenario.py --emergency-cleanup`: a `DELETE_ALL` (otherwise the take's vehicles would keep moving on their last speed in the owner's RViz) and the three counts restored. It then writes a stub `report.json` with verdict `ERROR`. The stub's note says whether the emergency cleanup worked. If it did not, delete the objects with RViz "Delete All Objects" and publish the counts by hand.

The owner's session is not touched. Every X client of the recording gets `DISPLAY=:<our display>`. The owner's RViz on `:1`, the container, `rviz_assist.py` and the planner server are never stopped or restarted. What a take does change in the simulator, by necessity:
- The ego is moved to the start and drives the route, and the route is replaced. After the take the ego stands at the goal (or where it stopped) in STOP mode, and the take's objects are deleted.
- The roaming objects of `rviz_assist.py` are cleared for the take and brought back afterwards; the next section has the details.
- If the ego was not initialized before the take (as in the first take), `rviz_assist.py` adopts the take's start as its Reset start pose. Its log says "reset: start pose = the ego pose now (3880.7, 73752.8), the first one seen while initialized". This matters only for a session started with `--reset-ego start`: its RViz Reset then puts the ego at the take's start.

**Roaming cars, buses, pedestrians.** By default a take is a clean scene:
- At the start: `DELETE_ALL`, then `/ttaw/traffic/count 0`, `/ttaw/buses/count 0` and `/ttaw/pedestrians/count 0`.
- With `--traffic N` / `--buses N` / `--pedestrians N`, exactly N fresh ones come during the take. Any of them still starts with `DELETE_ALL`: the cars-only `rviz_assist.py` (before the scene seeding) does not remove cars when a lower count arrives; the scene-seeding one removes the farthest at once, and the `DELETE_ALL` is kept for both.
- `DELETE_ALL` also removes objects the owner placed by hand. `--keep-traffic` changes nothing (no `DELETE_ALL`, no count).
- After the take the counts are restored to the last values `rviz_assist.log` reports. With the cars-only `rviz_assist.py` (before the scene seeding) a kind the log never mentions falls back to 10 cars / 0 buses / 0 pedestrians; with the scene-seeding one (the current node), to 10 / 2 / 6; without a log, to 10 / 2 / 6 (the cars-only node does not subscribe to the bus and pedestrian topics, so those messages are harmless there). `--restore-traffic`, `--restore-buses` and `--restore-pedestrians` override.
- Both node versions are handled. `command.txt` records the values and where they came from.

Output (never inside the repo): `$TTAW_HOME/logs/video_<UTC>_<scenario>_take<N>/` with:
- `video.mp4`, `report.json`, `events.jsonl`, `ffprobe.json`;
- `scenario.json`, `scenario_check.txt`;
- `command.txt`: command line, repo commit, container image, script hashes, server health, counts and their source, llvmpipe threads, host load at the start and the end, and the result line;
- `take_console.log`, `take.log` (the take's own log, which also holds its last lines after a Ctrl-C), `rviz_offscreen.log`, `ffmpeg.log`, `xvfb.log`, `video.rviz`, and `apt.log` / `emergency.log` when used.

Exit codes:
- 0 take PASS, video verified (`showcase_ok` in the report says whether it is a clean showcase);
- 1 take FAIL, video verified;
- 2 bad arguments, invalid scenario, setup failed, or an internal error (verdict `SETUP_FAILED` / `ERROR`), also a take that ended without a report (stub report, verdict `ERROR`);
- 3 preflight refused, another take running, or apt would upgrade or remove installed packages;
- 4 recording failed (tools, Xvfb, rviz2 or ffmpeg did not start, or the mp4 failed the ffprobe check), or a file could not be moved out of the work directory (kept; the log names it);
- 130 interrupted;
- 137 the take was killed (stub report, verdict `ERROR`).

A take that fails before `report.ready` records no video and exits with its own code (normally 2, `SETUP_FAILED`).

## Reading report.json

| Field | Meaning |
| --- | --- |
| `verdict`, `verdict_reasons`, `exit` | `PASS` only if the take **arrived** and no footprint overlapped any object. `FAIL` with each reason otherwise (`did not arrive: ...`, `footprint overlap with NAME (min gap -x.xx m, n samples)`). `SETUP_FAILED` when the take never engaged; `ERROR` when it crashed. Arrived = route state ARRIVED **and** the ego within 2 m of the scenario goal **and** every checkpoint passed (a route replaced mid-take by somebody's 2D Goal Pose does not count) |
| `verdict_text`, `verdict_notes`, `showcase_ok` | a PASS that is not a clean showcase says so, e.g. `PASS (1 of 5 not encountered)` or `PASS (2 pedestrians gave way)`. `showcase_ok` is true only for a plain PASS. The end caption shows `verdict_text`, never a plain PASS then |
| `arrived`, `end_reason`, `duration_s` | `end_reason`: arrived / stood still N s at s=... / timeout / never started to move / route ARRIVED x m from the scenario goal / route ARRIVED without passing N checkpoint(s) / aborted |
| `route` | the lanelets the planner routed (`/api/routing/route`), their length, and whether they match the scenario's `route_hint` |
| `planner` | the Diffusion Planner node and its `model.backend` parameter as read from the running node (`tt` = the Tenstorrent server). The caption names the backend from this, not from an assumption |
| `interventions.NAME` | see the list below |
| `other_objects` | everything perception reported that is not an intervention (traffic when kept, objects left by others): label, min gap, overlap samples. These count for the verdict too |
| `take.count_subscribers`, `counts_restored` | which counts were published to how many subscribers (0 on the bus / pedestrian topics with the cars-only `rviz_assist.py`, 1 with the scene-seeding one), and the values restored |
| `ego`, `ego_trace_t_x_y_v_s_l` | time to first motion, max progress, time to arrival, max speed, largest offset from the route centre line; the trace at 2.5 Hz |
| `session_before`, `session_after`, `left_in_stop_mode` | what the take found and left |

Fields of `interventions.NAME`, per object:
- Description: kind, category, class, evidence (measured before or not), `appear` and the trigger.
- Lifecycle: the plan it was spawned with (from the ego's actual position and speed then), who moves it (`driver`), when and why it was removed (`removed`: `t_s` and `reason`, also for the objects deleted at the end of the take).
- Gaps: `min_gap_m` (against perception, the planner's view) and `min_gap_commanded_m` (against where the simulator was told to put it). `overlap_samples_perception` and `overlap_samples_commanded` are both counted in `overlap_samples`.
- Encounter: `encountered` (came within 20 m), `yield_spans_s`, `follow_spans_s`, `left_lane_near_it`, `ped_reacted`, `min_ego_speed_within_15m_mps`, and `behaviour` (one word, below).

`behaviour` per intervention, the most severe that applies:
- `overlap`: footprints overlapped.
- `not_encountered`.
- `ped_reacted`: a pedestrian walked by `rviz_assist.py` turned more than 10 deg off its plan or stopped while within 15 m of the ego. It made (part of) the gap itself; nothing is credited to the ego.
- `evaded`: the ego centre was more than 1.6 m off its lane centre near the object, away from it.
- `yielded`: the ego was below 0.5 m/s with the object ahead within a 15 m footprint gap, and the object within 3.5 m of the ego's line or heading into it.
- `followed`: behind it in the same lane at its speed, within 1 m/s, for 2 s.
- `passed`.

`events.jsonl` has one line per event with `t_wall` (epoch), `t_ros` (the node's ROS clock; the system clock unless `use_sim_time`) and `t_take` (seconds since AUTO was accepted; empty before). The events are: session, at_start, counts_set, route_set, spawned (with the object's uuid), ready, recording / recording_not_seen, engaged, first_motion, started, in_view, encountered, yield_start / yield_end, follow_start / follow_end, overlap_start / overlap_end, ped_reacted, passed (with `how`: passed / clear / left / overlap), checkpoint, removed, arrived, stopped, aborted, counts_restored, finished.

## Captions

One line, published as a `TEXT_VIEW_FACING` marker on `/ttaw/video/caption` 22 m south of the ego (`--caption-offset`). In the first take it sat about 21 m (about 340 px) below the ego, about 40 px high and readable. With the default crop and the 120 m span, its lower edge is about 373 px below the panel centre, inside the panel's 485 px half height (`video_lib.caption_in_frame`). The offscreen RViz shows it; the owner's RViz does not have that display. There are also small labels over the objects and markers on the checkpoint and the goal. Every caption comes from the events, never from the plan:
- "Start: route 350 m via 1 checkpoint", then "Driving: Diffusion Planner on Tenstorrent p150a" (backend read from the node).
- The object's description for 6 s after it appears ("Pedestrian crossing ahead"). An object placed before AUTO gets it when it first comes within 60 m of the ego, or when it starts to move, whichever comes first.
- "...: ego yields (stopped)" only while a yield is measured and the pedestrian did not give way itself.
- "...: the pedestrian gave way itself (walked by rviz_assist)" (amber) when it did.
- "...: ego follows" only while following is measured.
- "...: passed / clear / left the scene, min gap X m" when the encounter ends.
- "...: drove through it (overlap, min gap X m)" in red after any overlap, never a green "passed".
- "...: ego evades (left its lane)" only if the ego left its lane away from the object.
- "...: FOOTPRINTS OVERLAP (simulator has no collision model)" in red during an overlap.
- "Goal reached (N s)".
- Finally the verdict on its own short line ("Take verdict: PASS" green; "Take verdict: PASS (1 of 5 not encountered)" amber; "Take verdict: FAIL" red), with the reasons on a second, smaller line. A take that never engaged shows "Take verdict: SETUP_FAILED" with the reason (the first take ended on its start caption instead).

A scenario's label may only describe the object; words about the ego are refused by the validator.

## The scenarios

**`showcase_1`**
- Map sample-map-planning, 349.6 m, lanelets 133 -> 27 -> 115 -> 21 -> 9232 -> 8 -> 137 -> 91 -> 103: three straight-through junctions, then a left turn onto the south road.
- Start (3880.656, 73752.846); checkpoint on lanelet 137 (3680.039, 73648.182) at s = 226 m; goal on lanelet 103 (3645.615, 73550.908).
- Left-hand traffic: the opposite lane is on the right all the way, and the left side is the road edge.
- The poses are `pick_route(seed 3, 300-450 m)`; how seed 3 was chosen is in the file (`how_chosen`).

| Intervention | Kind (category) | Appears / starts | What it does | Evidence for the Diffusion Planner |
| --- | --- | --- | --- | --- |
| parked_1 | parked_beside, CAR | before AUTO (205 m away) | car standing at the left road edge at s 205, l = +3.8 m | measured for this geometry: clearance 1.85-1.94 m (`cars`, `mixed`) |
| ped_1 | ped_cross | ego at s 38 | pedestrian from the left road edge, 1.3 m/s, on the ego's line 3 m ahead of where a non-reacting ego would be (about s 55.5): an ego that does not react overlaps it | measured with 10 m (yields, 4.5-5.1 m); 3 m is harder and unmeasured |
| bus_1 | car_cut_in, BUS | waits in side street 112 from the start (107 m away), starts at ego s 66 | turns into the ego lane at s 105-115 (radius 10 m, like lanelet 19), 3 m/s, leaves at junction 8 into side street 109 (like lanelet 11) | unmeasured (no cut-in was ever run) |
| car_1 | lead_car_slow, CAR | stands at the left road edge (s 228) from the start, starts at ego s 190 | pulls out over 15 m, 2 m/s for 48 m (through the left turn), then 7 m/s and gone | measured: follows (`lead_slow` 1.2 m/s, gap 4.6-5.1 m) |
| ped_2 | ped_cross | ego at s 302 | pedestrian from the right, 0.7 m beyond the opposite lane, across both lanes, about s 322, 28 m before the goal | as ped_1 |

How objects appear and are removed:
- Vehicles and parked objects that appear while driving must appear at least 75 m from the ego (outside the 120 x 67.5 m frame), both along the route and in a straight line. Around a bend, 75 m along the route can be much closer in the picture. The validator, `--check` and the take refuse less. In `showcase_1` they are placed before AUTO.
- Crossing objects (pedestrians) appear at the road edge when they are triggered: that pop-in is inside the frame and accepted.
- Objects are removed only outside the frame: 70 m behind the ego, 90 m ahead (vehicles that drove away), or after their lifetime once 70 m away. An object still waiting for its trigger, or a parked object the ego has not reached, is never removed early.

**`hard_blocked_lane`** (on request only): the `short` route with a stationary car in the lane at s 55, the `blocked` scene of `obstacle_scenario.py`. Expected: FAIL with an overlap, as measured in Phase 0 and Phase 2.

**Intervention kinds** (`video_lib.KINDS`), all category `showcase` except one:
- `ped_cross`.
- `bus_cross`: a vehicle crossing straight across.
- `car_cut_in`: from the adjacent lane, or from a side street with `turn_radius_m`, optionally leaving with `exit_turn`.
- `lead_car_slow`: in the lane, or pulling out from the road edge with `merge_m`.
- `parked_beside`.
- `oncoming_bus`.
- `blocked_in_lane`: category `hard`, refused without `--allow-hard`.

`appear` (`"at_start"` or `{"when_ego_passes_s": X}`) separates appearance from the motion start (`trigger`) for vehicles and parked objects. A stationary object can only be `parked_beside` (outside the lane, checked) or `blocked_in_lane`.

**New route.** `python3 -B scripts/autoware/video_scenario.py --pick-route --seed N --min-len 250 --max-len 450` prints a scenario with an arbitrary start, checkpoint and goal:
- lane centre points with the lane heading;
- never within 20 m of a map edge or a dead end, never near the known non-driving start (3700.0, 73726.2);
- inside the container it also checks the route with the real lanelet2 routing graph.

Save it under `video_scenarios/` and add interventions. Then `--check` it, on the host too: it prints the route and where each intervention will appear and how far from the ego. Freeze it, and change it only with a note in the file.

## Honest limits

- **The planner.** The Diffusion Planner yields to pedestrians and follows slower cars (measured). It does not swerve around anything, and it **drives into a stationary object in its own lane** (Phase 0: 3 of 3 runs; Phase 2 TT -1.77 m; the stock planner stops 4.9 m before it). That is why `blocked_in_lane` is `hard` and not in the default take. A cut-in, a crossing vehicle, oncoming traffic and a pedestrian placed 3 m ahead have never been measured with it.
- **No collision model.** An overlap does not stop anything. This tooling reports it, and `rviz_assist.py` draws its red collision box, which the video shows.
- **Dummy objects do not react to the ego, except pedestrians.**
  - Vehicles of a take are added with speed 0 so that `rviz_assist.py` does not put them on a lane. They are moved by the dummy publisher (straight line) or by `video_scenario.py` (10 Hz along the route).
  - Pedestrians are walked by `rviz_assist.py` when it runs (`ped_walk.py`). A walker does not walk up to a standing **or slow** ego: it stops, or steps around it, and a walker whose body touches a vehicle leaves by the nearest side. So a late or creeping ego can be saved by the pedestrian.
  - The take records such a departure from the plan near the ego as `ped_reacted`. It then never captions "ego yields", and the verdict text says so.
  - It may also turn a stuck walker around or remove it; the take records "deleted by another node" and does not extrapolate a pose it no longer gets.
- **Footprints.** Gaps are footprint rectangles (ego 3.79 m ahead / 1.1 m behind `base_link`, half width 0.95 m; a pedestrian is a 0.6 m square), the method of `obstacle_scenario.py`.
- **Rendering.** The offscreen RViz renders with software GL (Mesa llvmpipe, 4 threads, nice 10): slower than the owner's RViz, same data.
  - Its top-down view tracks `base_link` (north-up, `--span` metres across). The session's own view targets `viewer`, which in this Autoware is a static `map -> viewer` transform at the map centre (`map_tf_generator`), so it would not follow the ego.
  - It reads the lanelet map once from the latched `/map/vector_map_marker` (Transient Local), not from `rviz_assist.py`'s 3 s relay (the offscreen RViz is never Reset).
  - Its displays: vehicle model, speed overlay, lanelet map, perceived objects, route, goal, mission details, the planner's trajectory and route marker, `rviz_assist`'s collision markers, the caption. The 28 MB point cloud map and all sensor/debug displays are off.
- **One run.** Each take is one run of a sampling planner: another take of the same scenario can differ.

## First take (2026-11-24, `logs/video_20261124T173333Z_showcase_1_take1`)

**The pipeline worked.**
- ffprobe: H.264, yuv420p, 1920x1080, 15 fps; 97.1 s, 1457 frames, 0.8 MB. The picture was static.
- ffmpeg ran at speed 0.988x under host load 10-12 and stopped cleanly on SIGINT.
- rviz_offscreen.log: OpenGL 4.5 (llvmpipe), clean exit. The latched lanelet map was shown.
- rviz_assist.log: the roaming traffic was cleared for the take and restored afterwards (10 cars).

**Verdict `SETUP_FAILED`**: "change_to_autonomous never accepted (autonomous mode not available)".
- The health check at the start answered `"status": "ok"` (`command.txt`). According to the coordinator, the planner server was down during the take, so AUTO never became available.
- Nothing about the planner's driving can be read from this take.

**Findings, fixed in round 3:**
- The first 25 s showed an empty view. ffmpeg started before the take, and the take waited 20 s for odometry that an ego that is not localized never sends. Now ffmpeg starts on `report.ready`, and the take waits only for the localization and operation-mode states.
- The window chrome was in every frame. Now the video is cropped to the 3D panel.
- The video ended on the start caption, without a verdict. Now a SETUP_FAILED verdict caption is shown.
- `removed` in report.json was empty. Now it is filled.
- `take.log` was lost after a Ctrl-C. Now it is moved out.

**Not yet seen on the real stack:**
- the ready / recording handshake;
- the crop margins (measured on this take's frames only);
- a driving take. x264 will work much harder than on this static picture: watch `speed=` in ffmpeg.log, and below about 0.95 use `--size 1280x720`.

## Next run

1. `python3 -B -I scripts/autoware/test_video_scenario.py` (host, expect "test_video_scenario: N checks passed").
2. `scripts/autoware/record_rviz_video.sh --dry-run`.
3. A real take. Use `--no-server-check` on the TensorRT session if the chip is busy, to see the tooling work end to end. Look at:
   - the first seconds of `video.mp4`: the ego already at the start, the crop margins, the caption position;
   - `events.jsonl`: `ready` and then `recording` before `engaged`;
   - `rviz_offscreen.log`;
   - `command.txt`: script hashes and count sources.
4. Adjust if needed, recording every change in `showcase_1.json` (`status`, `how_chosen`) and here: `--caption-offset` (it assumes a north-up top view), `--span`, `--crop`, trigger positions.
5. The takes on the Tenstorrent backend, once its planner server is healthy: `scripts/autoware/record_rviz_video.sh`. Keep every take directory, PASS or FAIL.

**Tests:** `scripts/autoware/test_video_scenario.py` covers, on the host:
- Map and geometry: geometry, the MGRS projection (checked against the route presets of `drive_planning_sim.py`: within 1 cm of the lanelet centre lines), the lanelet successor graph, seeded route picking on a synthetic map and on the sample map.
- Scenario validation, including the frame rules for appearing and removing objects. Placement and motion of every kind, including waiting objects.
- The monitor (yield with the lateral rule, follow, pass, overlap that ends as "drove through it", evade away from the object, pedestrian reactions, not encountered), the verdict, verdict text and notes, the arrival rule.
- The `rviz_assist.log` parser for both node versions, with fixture lines.
- Captions, including 300 random event sequences: no caption claims more than the events.
- The RViz config copy (synthetic and the session's file).
- `record_rviz_video.sh`: `bash -n`, shellcheck when installed, `--dry-run` with docker, curl and apt-get that fail if called, the interrupt path, the lock, the command order (take, then `report.ready`, then ffmpeg, then `report.recording`), the crop for the default and another size, and the apt guard on real `apt-get install -s` lines (upgrade, removal).
- `record_rviz_video.sh` for real, against a stub `docker` that runs the container commands locally on mapped paths, with stub Xvfb / rviz2 / ffmpeg / ffprobe first on PATH. A guard `rclpy` makes every real ROS import fail. The cases:
  - a take that leaves no report (the real `video_scenario.py`, which cannot import rclpy): emergency cleanup, stub `ERROR` report saying the cleanup failed, exit 2, no video;
  - a passing take: ffmpeg only after `report.ready`, cropped; every file moved; the work directory removed;
  - a move that fails: the work directory is kept with the video and the report, exit 4;
  - Ctrl-C right after the take started: the take is stopped, exit 130, no process left.
- Whole takes of `video_scenario.py` against a fake ROS stack on a simulated clock:
  - the N1 order with an ego that publishes no odometry before it is initialized (route, objects, `report.ready`, `report.recording`, AUTO), a recorder that never answers, the SETUP_FAILED caption, the labels of objects placed before AUTO, `removed` filled;
  - outcomes: clean PASS, a pedestrian-blind planner that FAILs, the stationary car, a planner that stops for good, timeout, an ego that never moves, a replaced route, a checkpoint not passed, `PASS (1 of 6 not encountered)`, errors before and after arrival, setup failure, SIGTERM, `--traffic keep`, the current `rviz_assist.py`, no `rviz_assist` at all;
  - each overlap source alone, a foreign object in the lane, lagging and offset perception;
  - pedestrians: one that gives way, one removed mid-yield, one that silently vanishes.

The fake stack checks the logic, not the real ROS interfaces.
