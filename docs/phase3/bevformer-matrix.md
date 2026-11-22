# Phase 3d: the BEVFormer measurement session (exclusive chip use): orchestration, session layout, tests, rehearsal, open decisions

Written 2026-11-22 by the harness task of the Phase 3d workflow (wave 2) on Machine 1. **Status: written and tested chip-free, not run on the chip, not reviewed by a second reader, not frozen.**
The files are `scripts/autoware/phase3d_matrix.sh` (the orchestrator), `scripts/autoware/phase3d_pins.sh` (the pins), `scripts/autoware/test_phase3d_matrix.sh` (the tests and the rehearsal),
`scripts/autoware/bevformer_debug_recorder.py` (new: the per-request debug topics) and two additive options of `replay_bevformer.sh` / `replay_bevformer_inside.sh` (`--record-debug`).
The template is the BEVDet orchestration of the revision-3 state (`scripts/autoware/phase3c_matrix.sh`, commit `2a728cf`, tag `p3c-freeze`, read completely; not edited). The decisions that rule the session are `docs/phase3/bevformer-decisions.md` (L1 to L12); where
`bevformer-design.md` disagrees, the decisions page wins.

Tags: **VERIFIED** = seen in command output in this task; **REPORTED** = read in a document or in source code, not run; **INFERENCE** = derived, not measured.
**Nothing in this task touched the Tenstorrent chip**: no TT server was started, no `tt-smi`, no `/dev/tenstorrent`, port 20000 was never contacted (`ss` lists listeners; nothing connected to it), the owner's containers (`tt-model-diffusion-planner-p150-default`, `ttaw-aw-viz`) have the same
`StartedAt` and `RestartCount` before and after (section 9). `scripts/tt/ttserve.sh` was never run; the real `ttserve.sh preflight` that the real preflight calls can read the chip (it runs `tt-smi -s` under a momentary lock when the chip is free), so **a bare
`preflight` of the real session is read-only for the files and containers but not strictly for the chip** (section 11, open decision O6).

## 1. What the session is

One measurement session (exclusive chip use), run by `phase3d_matrix.sh all`. Order (`--dry-run all` prints the plan, every command and the schedule; **VERIFIED**: it starts nothing and writes nothing):

| Step | What | Chip |
| --- | --- | --- |
| 0 | preflight: pins, commit check, selftests, load, disk, ports, other stacks, no pre-existing server, no other chip holder, weights in the Hugging Face cache, tt-model resolver, planner state | `ttserve.sh preflight bevformer accurate` only |
| 1 | prepare: the request material of the contract check, exported with `ref_time_source=front_stamp` into `$TTAW_HOME/tmp/p3d/contract_frames/<bag>/<name>-latfront_stamp` (docker, no chip; skipped when present) | no |
| (opt.) | `--gpu-neg-control`: the stock TensorRT path of the patched node in a container without GPU must fail on CUDA (`replay/<first cell>__gpu_neg`) | no |
| 2 | stop the owner's RViz (`--stop-viz`) and Diffusion Planner server (`--stop-dp-server`); per serve profile, **accurate first** (the gating profile, L7), **then fast** (reported): `ttserve.sh start bevformer <profile> --wait 1800 --attach-net ttaw` -> serve-profile check -> contract check (the first client) -> deadlines decided -> `ttserve.sh smoke bevformer <profile> -n 1` -> the cells -> GPU-hidden scan -> `ttserve.sh stop bevformer <profile>` | yes, only through `ttserve.sh` |
| 3 | restart the planner server on every exit path (`--restart-dp-server`); RViz is never restarted by the script; the last log lines say what the owner has to do | no |

`ttserve.sh` takes the chip flock itself: **it is never wrapped in `flock`** and a server is stopped only by `ttserve.sh stop bevformer <profile>` (SIGTERM; the script never uses `kill -9` or `docker kill`).
The serve containers are `tt-model-bevformer-p150-accurate` and `tt-model-bevformer-p150-fast` (**VERIFIED** with the tt-model resolver of the pulled package, pure Python, no docker and no chip; the default profile of the package is `fast`).
**The node's own default `tt.server_url` and `P3D_DEFAULT_URL` in `p3d_common.sh` name `tt-model-bevformer-p150-default`, which does not exist**: every parameter file of this session carries the profile's URL, and the preflight compares the resolver's names with the script's.

### 1.1 The cells (all against the profile's server; every replay is a fresh container, a fresh node, a fresh stream id)

| Id (`<cell>.<role>`, cell = `p019`, `p090`) | Profile | Pass | Format | Replay rate | `ref_time_source` | Parity dump | Deadline | Gated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tt_lossless_1`, `tt_lossless_2` | accurate | lossless | PNG level 1 | 0.2 | `front_stamp` | on (`/ttaw_out/parity`, 2 float tensors) | 3000 ms or the rule's | yes |
| `tt_jpeg_1`, `tt_jpeg_2` | accurate | rate | JPEG q95 | 1.0 (2 Hz) | `front_stamp` | off | 450 ms or the rule's | yes |
| `tt_now_jpeg_1` | accurate | rate | JPEG q95 | 1.0 | **`now` (stock timing)** | off | as the JPEG pass | reported; bag 090 is **expected** to be refused for 14 of 15 sets by the server's capacity check (decision L3) |
| `ttf_lossless_k`, `ttf_jpeg_k` (k = 1 .. `--fast-repeats`, default 1) | fast | lossless / rate | as above | 0.2 / 1.0 | `front_stamp` | off | per fast contract check | reported (the reduced set) |
| `gpu_hidden` | accurate and fast | evidence scan | | | | | | criterion d |

All cells run at `post_process_params.score_thre` 0.1 (the 0.2 band is applied offline), with the patched package of `aw_ws_tt` (patch 0005, pinned) in a container **without GPU**, the workspace `install/` bound **read-only** (`--ws-install-ro`: the owner's simulator reads `aw_ws_tt`).
The 14 planned runs are listed in `--dry-run`; the run order inside the accurate server run is: per bag lossless 1, lossless 2, JPEG 1, JPEG 2 (p019 then p090), then the stock-timing cells (p019, p090).
"One repeat" of the fast set was read as **one run per pass and bag** (the reduced set); `--fast-repeats 2` gives a repeat (open decision O4).

**The ready line.** `replay_bevformer.sh --backend tt` waits (up to 300 s) for the node log line `bevformer tt: ready` before it starts the bag player. The patched node prints that line only after its warm-up request, which it sends only after it has the six
`camera_info` and the static TF, i.e. after the player has started the lead-in. **The default therefore deadlocks and fails after 300 s (VERIFIED in the first smoke run of this task, `--fake-server stub`: the node sat in "Waiting for camera info..." for more than 4 minutes and no player was started; the run was stopped by hand).** The scripts
are not changed for this (they are pinned and another lane owns them); the matrix passes `--ready-regex 'BEVFormer Node Initialization Complete'` (the stock line, printed right after the node's start), the warm-up then happens inside the bag's 10 s lead-in
and `bevformer tt: ready` appears in the node log afterwards (**VERIFIED**: 147 ms warm-up against the stand-in server; `matrix_cell.json` has `tt_ready_line_seen` and `warmup_failed_lines`). The default of the replay scripts for `tt` is still wrong (open decision O5).

### 1.2 The deadline rule (decided once per profile, from that profile's contract check, before any replay)

The numbers are the `D_*` constants at the top of the script and are meant to move into the criteria of the next wave. Inputs: `idle_roundtrip.p99_ms` (30 JPEG requests, a new calibration every frame) and `transports.png1.client_ms` of `contract.json`.

* **JPEG pass**: `tt.request_timeout_ms` = 450 ms (start value: the period 500.1 ms minus about 50 ms of host work, `bevformer-backend.md` section 3) while 1.5 x the idle p99 latency is within it; above that it is raised in steps of 50 ms to 1.5 x p99, but never above the cap `--jpeg-cap-ms` (default 450, equal to the start value, so by default the rule only **records** that the 1.5 x margin is not reachable: `cap_binds`).
* **lossless pass**: 3000 ms (start value) or, when larger, 4 x the PNG level 1 round trip rounded up to 500 ms.
* `--jpeg-timeout-ms` / `--lossless-timeout-ms` fix a deadline: no rule, a `[numeric]` deviation. The decision is written to `contract/deadline_decision.json` and **kept** by every later server run of the session (a resumed session, a second run of the same profile).
* **VERIFIED** (`test_phase3d_matrix.sh quick`, the read-only helper `phase3d_matrix.sh --decide-deadlines contract.json`): p99 100 ms -> 450 / 3000; p99 310 ms -> cap binds (465 > 450), recorded; p99 400 ms with `--jpeg-cap-ms 700` -> 600; slow PNG (900 ms) -> lossless 4000; a contract check without round trips keeps the start values and says so.

## 2. Commands

```
source scripts/env.sh                                                   # once per shell: the real rootless Docker (never the podman shim)
scripts/autoware/phase3d_matrix.sh --dry-run all                        # the plan, every command, the schedule and the estimate; starts nothing, writes nothing
scripts/autoware/phase3d_matrix.sh --session p3d_pf1 --stop-viz --stop-dp-server --restart-dp-server preflight       # a throwaway session name: a reused one keeps its old frozen copy
scripts/autoware/phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh       # after the LAST change to a chain file, the patch or a rebuild; then commit
scripts/autoware/phase3d_matrix.sh --session p3d_w1 --stop-viz --stop-dp-server --restart-dp-server --load-wait 300 all     # the session: a FRESH session name
scripts/autoware/phase3d_matrix.sh --session p3d_w1 --resume --stop-viz --stop-dp-server --restart-dp-server --load-wait 300 all     # continue: runs with a result are skipped
scripts/autoware/phase3d_matrix.sh --decide-deadlines <contract.json>   # read-only: the deadline decision for a contract.json
scripts/autoware/test_phase3d_matrix.sh [quick|flow|all|rehearsal]      # the tests (no chip) and the end-to-end rehearsal
```

`--preflight` is an alias of the subcommand `preflight`. `--load-wait 300` is a recorded non-numeric deviation (default 180); the 3c session used it too. The options and their deviation records are in the header of the script (`--help`).

### 2.1 Exit codes (as 3c, plus the per-profile cases)

| Code | Meaning |
| --- | --- |
| 0 | every planned run has a result |
| 1 | usage |
| 2 | some planned run has no completed result at the end (listed in the log) |
| 4 | a gate refused (load, a pre-existing server, another chip holder, another `ttaw-aw-*` stack, a replay container in the way, a planner stop that left the chip in use, a server start that failed) |
| 5 | preflight failed |
| 6 | two infrastructure failures in a row, or a request-material export that could not be made |
| 7 | the contract check failed, or the serve-profile check found another profile (the server is stopped, the planner restarted) |
| 8 | `ttserve.sh stop bevformer <profile>` failed at both tries and the container still exists: **the chip may still be held**, the planner server was **not** restarted, the log says what to do |
| 9 | everything else went well but the restart of the Diffusion Planner server failed or was cut: **the owner's planner is down**; the last log lines carry the manual command |
| 129 / 130 / 143 | HUP / INT / TERM: our containers are removed, a server we started is stopped, the planner is restarted (if the flags say so), the NOTE lines are printed |

## 3. What was carried over from the 3c session (the R3 fixes), and where it is tested

All of it is in the new script and exercised by `test_phase3d_matrix.sh flow` against a **fake `ttserve.sh`** (logs every call, refuses every model but `bevformer` and `diffusion-planner`) and **dummy containers** (`ubuntu:22.04 sleep`, names `p3dtest-*`) that stand in for the planner server, the bevformer server and the RViz container. The hooks that make this possible (`TTAW_P3D_*`) are honoured only together with the fake `ttserve.sh`, and a stray hook variable without it is refused at parse time.

| Fix of 3c | In `phase3d_matrix.sh` | Test (section 9) |
| --- | --- | --- |
| R3-1 SIGPIPE-proof cleanup: the console reader may go away | `trap '' PIPE`, `env --default-signal=PIPE` for children, the console copied to fd 3, `orchestrator.log` has every line | closed console then SIGINT: exit 130, stop and planner restart ran |
| R3-2 a pre-existing server is refused and never stopped | `chip_gate` / `existing_servers` over **both** serve profiles, before the planner is touched | exit 4, no `ttserve.sh` call |
| R3-3 exit 9 and the manual command printed last | `final_notes`, `PLANNER_FAILED` | exit 9, last two log lines |
| R3-4 another `tt-model-*` holder or a container with a `/dev/tenstorrent*` device is not "the planner" | `other_chip_holders` | exit 4 |
| R3-5 a cosmetic failure of the planner stop does not abort; a stop log with `[FAIL] fuser` / `flock` / "still alive" does | `release_owner`, `stop_log_clean` | both sides tested |
| R3-6 / R3-7 a successful second try of a failed stop withdraws exit 8; a signal during the stop does not cause a second stop | the second try now sits **inside the server run** (a failed first stop of the accurate profile no longer costs the fast profile), `SERVER_UP=2` | second try tested; the signal during the stop is **read only** (not tested) |
| R3-8 a child that ignores TERM is killed after 10 s | `cleanup` | tested |
| R3-9 / R3-14 another `ttaw-aw-*` stack stops the session before the planner is stopped; `--stop-viz` in a rehearsal needs a dummy RViz container | `replay_blockers`, parse-time refusal | tested against the owner's running RViz (read only) |
| R3-10 a failed stop is judged by the container and the stop log | `server_stop` | tested |
| R3-11 / R3-12 a bare `preflight` runs the chip check; weights are compared by **content** | `preflight` (the 3c check compared the cache blob's name and failed on the shared blob store; the weights of this package are the same case: the link resolves to `hub/blobs/c7/c7ad629c...`, 238 MB) | tested (present, not its verdict) |
| S1-B1/B2/B3: stops and restart in their own session (`setsid -w`), `--restart-dp-server` needs `--stop-dp-server`, a planner that was down is not started | same | tested |

New in this script: `ttserve.sh start` exit 4 (READY but the network attach failed) is repaired by `docker network connect ttaw` instead of losing the session; the serve profile is read back from the container's environment; a node that dies **after** its ready line is a result (`bad_result`), not an infrastructure failure (3c retried it once); a rehearsal with the fake `ttserve.sh` **must** name a host URL that is not port 20000 (the 3c session's contract check once sent read-only GETs to the owner's planner on 20000).

## 4. The recorder (decision L12): what a late output needs

**Next to the output topic, every cell records** (all under `replay/<cell>__<role>/`, the same host wall clock everywhere):

| File | Content | Source |
| --- | --- | --- |
| `debug.jsonl` | one line per received value of the node's four per-request debug topics `/tensorrt_bevformer/debug/tt/{encode_ms, roundtrip_ms, server_total_ms, request_bytes}` (`autoware_internal_debug_msgs/Float64Stamped`): `{"name", "idx", "data", "stamp_ns", "recv_wall", "recv_mono"}` | `bevformer_debug_recorder.py`, started by `replay_bevformer_inside.sh --record-debug` (new, default off) |
| `bboxes.jsonl`, `replay_bag/` | the outputs with `t_recv_wall` / `t_recv_mono`, and the bag in the format `compare_detections.py` reads | unchanged |
| `server_access.log` | `docker logs --timestamps --since <cell start - 3 s> <server container>`, captured by the matrix **at the end of the cell** | `cell_epilogue` |
| `matrix_cell.json` | what the matrix knew: profile, pass, format, gating, parity, `ref_time_source`, deadline, rate, parameter file and its sha256, server container and its `StartedAt`, start and end wall times, `tt_ready_line_seen`, `warmup_failed_lines`, the files present | `cell_epilogue` |
| `replay_meta.json` | as before, plus `debug_topic_lines` (only when the debug recorder ran) | `replay_bevformer_inside.sh` |

**Topic names** were read in patch 0005 (`create_publisher(... "~/debug/tt/<name>")`) and in the plumbing recordings `$TTAW_HOME/logs/phase3d/plumbing/20261122T111418Z_patchfix_jpeg/tt/debug.jsonl` (**VERIFIED**; the gtests use `/tensorrt_bevformer_node/debug/tt/...` because the test node has the constructor's name; under the replay launch the node is renamed `tensorrt_bevformer`).
**Join rule** (stated in the recorder's header): the node publishes the four values immediately **before** the output of the set, so the k-th value of every name belongs to the k-th line of `bboxes.jsonl` (a set whose request failed publishes neither). With it, `roundtrip_ms - server_total_ms` is the transfer and client time outside the server, `server_total_ms` is the time inside it, `encode_ms` is the node's image encode.
A late output can then be placed: `debug.jsonl` (`recv_wall`) against `bboxes.jsonl` (`t_recv_wall`) against `server_access.log` (RFC 3339 nanosecond stamps of the server container's own log lines, UTC).

**Not available, said once:** the real server logs only uvicorn access lines (**REPORTED**, `bevdet-results.md` 5.1: the line marks the response, not the arrival, and carries no timing); the reply's `timing_ms` fields exist only as `server_total_ms` here. Host CPU scheduling at 100 ms or finer is not recorded (`loadavg.txt` is every 2 s), the item (3) of the data list in `bevdet-results.md` 5.1; `/proc/pressure/cpu` at 10 Hz would be a further additive recorder if the lead wants it (open decision O8).

**Additive changes to the replay scripts** (`replay_bevformer.sh`, `replay_bevformer_inside.sh`): the option `--record-debug`, off by default; without it the dry-run output, the inside command, `replay_meta.json` and the provenance are unchanged (**VERIFIED**: `replay_bevformer_test.sh` of the trt-front task still passes **40 of 40** after the change, and 40 of 40 before it; `bevformer_debug_recorder.py --selftest` passes; the tests of the new option are in `test_phase3d_matrix.sh quick`). The sha256 of both files before the change are in `$TTAW_HOME/tmp/p3d/harness/pre/sha_before.txt` (`replay_bevformer.sh` `cd79628c...`, `replay_bevformer_inside.sh` `4fde14bb...`) and the diff against the pre-change copies is **10 lines added and 3 changed** in `replay_bevformer.sh` (usage line, the variable line, the provenance file list) and **24 added and 4 changed** in `replay_bevformer_inside.sh` (usage line, the variable line, the `write_meta` call, the EXIT trap); every added line is inside `--record-debug` or its parsing.

## 5. The pins (`phase3d_pins.sh`) and the measurement chain

`phase3d_matrix.sh --print-pins > scripts/autoware/phase3d_pins.sh` writes (read-only: docker inspect and hashes): the Autoware image id, the TT image `tt-model/bevformer-p150:1d6a797b9128` and its id, the sha256 of patch 0005, of the installed `libautoware_tensorrt_bevformer.so` of `aw_ws_tt` (a rebuild with the same patch is a WARN), of the reconstructed ONNX, the md5 of the two engines (B16, B32; never rebuilt), the weights revision and the sha256 of the checkpoint in the Hugging Face cache, the sha256 of the pulled `tt_kernel_manifest.json` (it holds the two serve profiles' environments), the db3 hashes of the two bags, and the **sha256 of every file of the measurement chain** (`PIN_FILE_SHA`). Preflight compares the **frozen copy** (what actually runs; it takes the working tree) against them and refuses a real session when the chain files are not committed (`--allow-uncommitted` is a recorded numeric deviation, for rehearsals).

**The list is not frozen.** It is one array, `CHAIN_FILES`, in `phase3d_matrix.sh` (also printed by `--print-files`; the commit check, the pins and the preflight read it), with a comment that says what the next wave adds: `scripts/autoware/phase3d_report.py` (the report tool and the criteria's CRIT / FROZEN LOGIC blocks, which the matrix should then read its numbers from), `scripts/autoware/test_phase3d_report.py`, `scripts/autoware/compare_bevformer.py`, `scripts/autoware/compare_detections.py`, `scripts/autoware/bevformer_compare.sh`, `scripts/autoware/bevformer_jpeg_sensitivity.py` (the floors), and the documents `docs/phase3/bevformer-criteria.md` (documents are commit-checked, never hash-pinned). `PIN_BASELINE_DB3` (the TensorRT baseline runs) is declared and **empty**: the report wave fills it. **The pins file must be regenerated after any change to a chain file** (this task last regenerated it after its own last edit; any later edit makes the real preflight fail `file_pins`, which is the intended signal). Also pinned in the chain on purpose: `ref_bevdet_cpu.py` (imported by `ref_bevformer_cpu.py`), `bevdet_recorder.py` (reused for the output topic), `ttserve.sh`, `run.sh`, `env.sh`, the DDS file.

## 6. Session layout on disk (the contract for the report tool of the next wave)

`$TTAW_HOME/logs/phase3d/<session>/`. Parallel to `logs/phase3c/<session>/`; **differences from 3c** are marked. Data, engines, bags and logs stay out of git.

```
commands.txt                  one line per invocation: UTC and the arguments
orchestrator.log              every log line (UTC); line 2 names the ttserve.sh in use; the frozen copy and its tree sha256 are noted first
preflight.txt                 PASS|WARN|FAIL|SKIP <check>: <detail>, overwritten by every preflight (the checks are named in section 7)
pins.txt                      every observed hash: images, patch, library, onnx, engines, manifest, weights, bags, chain files, parameter files
chain_commit.txt              HEAD and the last commit that changed the chain          (3c: criteria_commit.txt)
chain_diff_vs_freeze_tag.txt  git diff --stat of the chain against the tag p3d-freeze, or "no tag"
deviations.txt                one line per departure from the plan; the prefix "[numeric] " marks one that changes a number, a deadline, a rate, an instrument or the way a result is chosen
owner_stopped.txt             only with --stop-viz / --stop-dp-server: what was stopped, the RViz container's Cmd / Env / mounts / top, and the exact restart commands, written BEFORE each stop
runs.jsonl                    one record per ATTEMPT: id, cell, role, kind (tt | negctl), profile, status (ok | bad_result | infra_failed | interrupted), attempt, rc, dir, reason, t_utc
manifest.json                 the runs (the FIRST completed attempt of an id is the run), runs_discarded, deviations, the settings keys, chain_commit; written at the end of every `replay`
settings.json                 profiles, cells, rates, formats, PNG level, JPEG quality, score_thre, parity frames, fast repeats, stock cells, fixed deadlines, the decided deadlines per profile, fake_server label, CPU model, workspace
env/                          host.txt (host, CPU, memory, hugepages, load, git HEAD), images.txt, tt_kernel_manifest.json (a copy: both profiles' environments), env_vars.txt          (new)
params/                       <profile>__<pass>_<ref_time_source>_p<parity>_<deadline ms>.yaml and their .log: keyed by every setting that makes two files different
contract/deadline_decision.json   {"accurate": {...}, "fast": {...}}: jpeg_timeout_ms, lossless_timeout_ms, idle_p99_ms, png1_client_ms, the two rules in words, notes (cap_binds, raised, lossless_raised, no_idle_p99, no_png), constants, decided_utc   (3c: deadline_decision.txt, one number)
contract/<profile>/check/     bevformer_contract_check.sh's own output: contract.json, contract.txt, step1_console.txt, sample/        (3c: contract/check, one server)
contract/<profile>/contract.json     a copy, deleted before each check (a failed check leaves no earlier PASS behind)
server/boot.txt               "start profile=<p> rc=<n> boot_s=<s> started_utc=<UTC> log=<file>" and "stop profile=<p> rc=<n> reason=<..> utc=<UTC>" for every boot and stop (both profiles)
server/ttserve_preflight.txt, ttserve_stop_diffusion_planner.log, ttserve_start_diffusion_planner.log
server/<profile>/             ttserve_start.<UTC>.log, ttserve_status_after_start.<UTC>.txt, ttserve_state.txt (a copy of $TTAW_HOME/run/ttserve/<container>.state), ttserve_smoke.log, container_inspect.json,
                              profile_check.txt (manifest BEVFORMER_PRECISION against the container's), container_devices.json, gpu_apps_server.txt (every 3 s: host compute apps against the container's pids),
                              container_<profile>.<UTC>.log (the full `docker logs --timestamps`, taken just before the stop), ttserve_stop.log        (3c: server/ flat)
                              [rehearsal only: container_stub.<UTC>.log, stub_record/ = what the real server code computed per request]
replay/<seq>__<role>/         one directory per run, e.g. p019__tt_jpeg_1: the output of replay_bevformer.sh (bboxes.jsonl, images.jsonl, debug.jsonl, replay_bag/, replay_meta.json, node.log,
                              node_log_at_end_of_play.txt, node_log_summary.txt, env_check.txt, gpu_apps_host.txt, loadavg.txt, provenance.txt, tt_health.txt, tt_info.json, topic_info.txt, summary.json,
                              run_meta.json, params_effective_key_lines.txt, parity/ (accurate lossless only), attempts/a1/ ...) plus matrix_cell.json and server_access.log
                              a re-attempt after an infrastructure failure moves the earlier one to <dir>.attempt<N>; --rerun writes <dir>.rerun<N>
replay/<seq>__gpu_neg/        only with --gpu-neg-control
gpu_hidden/summary.json|txt   criterion d collected from every TT run so far (written after every server run and at the end): per run no_nvidia_device_nodes, cuda_visible_devices_empty,
                              no_cuda_or_tensorrt_error_line, no_container_pid_among_host_compute_apps, and the server containers' devices; verdict PASS | FAIL | INCOMPLETE; negative_control.txt   (new)
console/                      one file per run attempt, the contract checks, the exports, the selftests, rehearsal_console.txt
```

Not in the session directory (the report tool reads them from where they are): the TensorRT baselines (`$TTAW_HOME/logs/phase3d/trt_front`, `trt_prep`; 3c linked them into `baselines/`; the next wave decides), the CPU references (`$TTAW_HOME/logs/phase3d/ref*`), the floors, the complete `ttserve` container logs (`$TTAW_HOME/logs/ttserve_<container>_<UTC>.container.log`).

**Ids and roles** the report tool can key on: `p019.tt_lossless_1`, `p019.tt_lossless_2`, `p019.tt_jpeg_1`, `p019.tt_jpeg_2`, `p019.tt_now_jpeg_1`, `p019.ttf_lossless_1`, `p019.ttf_jpeg_1` (and the same for `p090`), `p019.gpu_neg`. The directory of an id is `replay/<seq>__<role>` (the `dir` field of `runs.jsonl`). A server run's boot, deadline decision and contract check are per profile.

**Join keys.** Output k of a run = line k of `bboxes.jsonl` = the k-th value of each name in `debug.jsonl`; the output's input set is identified by `stamp_ns` (the front camera stamp: the same key `compare_detections.py` pairs by); `images.jsonl` has the receive time of every camera frame; times are host wall seconds (`t_recv_wall`, `recv_wall`, `start_wall`) except the `stamp_ns` fields (bag / sim time). **Not stored by the matrix:** a verdict. The matrix records `ok | bad_result | infra_failed | interrupted` per attempt and the evidence; the criteria and the report are the next wave.

## 7. Preflight: the checks, all read-only

`docker` (not the podman shim), `image_autoware`, `image_tt`, `patch_sha`, `patched_worktree` (`aw_ws_tt/overlay_patch.sha256` lists the pinned patch), `patched_lib`, `onnx`, `engine_fp16`, `engine_fp32`, `param_src`, `manifest`, `profiles` (both serve profiles in the pulled manifest), `weights_cached` (content hash of the checkpoint, revision pin), `weights_provenance`, `bag_p019`, `bag_p090`, `chain_committed`, `file_pins`, `freeze_tag` (WARN until the lead tags `p3d-freeze`), `load` (1-minute average <= 3.0), `disk` (>= 20 GB), `other_stacks`, `network_ttaw`, `replay_clear`, `ports` (20000 free or held by the planner that `--stop-dp-server` stops; a rehearsal's own port free and **never 20000**), `server_absent` (neither `tt-model-bevformer-p150-accurate` nor `-fast` exists), `resolver` (tt-model's container names equal the script's), `planner_server`, `contract_frames` (WARN: step 1 exports them), `selftests` (`bevformer_contract_check.py --selftest`, `bevformer_debug_recorder.py --selftest`, `test_make_tt_bevformer_param.py`, `replay_bevformer_test.sh`, `bash -n`), `chip` (`ttserve.sh preflight bevformer <first profile>`; with the planner still running only the refusals `containers`, `fuser`, `port` are accepted; any other holder fails it).
The **load gate** (<= 3.0, `--load-wait S`) is applied before the first server start and before every later server start, and before every run; `--accept-load` records a numeric deviation.

## 8. Findings of this task

1. **The replay harness cannot replay with `--backend tt` as it stands** (section 1.1, the ready line): a deadlock until its 300 s timeout. VERIFIED in the first smoke run; worked around in the matrix without editing the scripts. This is a defect that would have cost the first run of the measurement session.
2. **The contract check's request material is wrong for the gated cells.** `bevformer_contract_check.sh` exports its material with the node's stock timing model (`--ref-latency-s 0.003`, about 0.5 s after the key frame); with it the second bag's calibrations are refused by the server's capacity check, so check C6 fails. **VERIFIED** against the real server application with its stand-in model: `C6 the second bag's calibrations (3 frames) are accepted ... [[200, 400, 400]]`, exit 1. With `ref_time_source=front_stamp` material the same check passes (exit 0, 5 WARN that a stand-in model must give). A FAIL there would have stopped the session (exit 7) after the planner was stopped. The matrix exports the material with `--ref-time-source front_stamp` into the cache key `...-latfront_stamp` and passes `--ref-latency-s front_stamp` as a label only (the export never runs because the directory exists); the contract check script is not edited.
3. **The `fast` profile can fail the contract check by design.** The check's C3 numeric gate (max score error 0.05 against the stored fp32 reference) is the accurate profile's; the card says `fast` moves scores by up to 0.156 (**REPORTED**, `bevformer-design.md` 10.3). On a chip a failed numeric gate is a FAIL, exit 1. The matrix lets the fast server run go on when **all** FAIL rows are the two C3 rows (a recorded deviation); any other FAIL stops it; the accurate profile never gets the exception. Whether the fast profile fails C3 at all is unknown until the chip runs.
4. **The serve profile cannot be read over HTTP** (`bevformer-reference.md` 8.3). The matrix reads `BEVFORMER_PRECISION` from the container's environment and compares it with the pulled manifest's profile; a mismatch stops the server run (exit 7). That tt-model passes the profile's environment as container environment variables is **INFERENCE** (not verifiable without starting a server): when the variable is not visible the check is a recorded WARNING, not a stop. The logic is tested against dummy containers.
5. **A refused set does not trip the client's Down gate.** `autoware_tt_client/src/client.cpp` handles an HTTP 4xx as "a request bug: no state change, no failure count" (**REPORTED**, source read), so the 14 capacity refusals of the stock-timing cell of bag 090 do not put the client Down, do not arm the drain guard and do not start a probation; the node logs `detection failed: client_4xx: calibration not supported: ...` (rate limited). Every cell uses a fresh node with its own stream id, so nothing can carry over to the next cell on the client side. What a refused request does to the server's history for that stream (whether the temporal state advances before the capacity check) is not visible chip-free (**INFERENCE**: confined to that stream; the stand-in mirrors only the host half). The server keeps 4 streams, LRU: two ids per cell (warm-up twin and the node's), so each cell evicts older ones by design.
6. **The weights cache check of 3c would have failed again** (same shared blob store, `bevdet-results.md` section 4 item 6): the check here hashes the content.
7. **A cosmetic-failure policy for the stop exists on both servers**, and the second try of a failed stop now happens inside the server run so the second profile is not lost.

## 9. Tests and the rehearsal (chip-free)

### 9.1 The tests (`scripts/autoware/test_phase3d_matrix.sh all`)

**VERIFIED** (final run, `test_phase3d_matrix.sh all`, no chip, no TT server): **ALL 143 CHECKS PASSED** (63 in `quick`, 80 in `flow`). The history of the runs, stated as it was: the first complete flow run had 78 of 79 passing (the failing check was a call without the `--` separator in the test itself, rc 127); the second complete run had 140 of 141 (the SIGHUP test: the test script had been started with `nohup`, which makes SIGHUP ignored on entry, and a script cannot trap a signal that was ignored on entry; a defect of the test, not of the matrix; the test now restores the default signal dispositions in the child); the third complete run passed everything. No check was weakened to make it pass. Between the runs the matrix gained: the vocabulary pass (no "chip window"), `TTSERVE_BOOT_TIMEOUT`, the second try of a failed stop inside the server run, the exit-4 attach repair and the C3-only exception for the fast profile, each with a test; the matrix file of the final run is the one of the rehearsal (sha256 `0eb8465c...`).
Also run after the additive change to the replay scripts (**VERIFIED**): `replay_bevformer_test.sh` 40 of 40, `test_make_tt_bevformer_param.py` 30 checks, `bevformer_debug_recorder.py --selftest`, `bevformer_contract_check.py --selftest`, `bevformer_trt_guard.py selftest`, `compare_bevformer.py --selftest` (17 tests); a full preflight against a trivial fake `ttserve.sh` ends 0 with `file_pins` PASS for the 21 files (the WARNs are the uncommitted chain, the missing freeze tag, the owner's RViz stack and the absent dummy planner).

**What they cover** (one line per check on the console; the fake `ttserve.sh`, dummy containers and stand-ins are written by the test itself):

* **quick** (no Docker, about 2 s): argument parsing and every refusal (an unknown option, `--force`, `--restart-dp-server` without `--stop-dp-server`, a bad cell, profile, prefix, port, rate, PNG level, cap, `--fake-server` with `--use-running-server`, `--use-running-server` with two profiles, a stray test hook without the fake `ttserve.sh`, the fake `ttserve.sh` without a host URL or with port 20000, `--stop-viz` in a rehearsal without a dummy RViz container); `--dry-run` (writes nothing; the plan has one start, one stop and the node URL of each profile, no `flock`, 8 gated and 6 reported cells with the right formats, timing sources, parity and rates, the read-only workspace bind, the ready regex, the access-log capture, the schedule and the estimate, 14 planned runs; a reduced plan; a rehearsal plan with no `ttserve.sh` command); `--print-files`; the deadline rule on synthetic contract files; the recorder's selftest; the additive replay options (the dry-run output is unchanged without `--record-debug`, the option reaches the inside command, is refused with the `tensorrt` backend, `write_meta` cut out of the real script gives the same JSON without the option and `debug_topic_lines` with it); the trt-front tests of the replay scripts (`replay_bevformer_test.sh`, 40 checks) and `test_make_tt_bevformer_param.py` (30 checks) still pass.
* **flow** (real Docker, dummy containers, fake `ttserve.sh`, stand-ins for the replay script and the contract check; about 10 minutes): the success path with both profiles (call order, one start and one stop per profile, `TTSERVE_BOOT_TIMEOUT=1800`, 7 runs, the planner and RViz handling, `owner_stopped.txt`, one contract check and one deadline decision per profile, the parameter files and their keys, `ref_time_source` of every cell, PNG level, parity, rates, `--record-debug`, `matrix_cell.json`, `server_access.log`, `boot.txt`, `manifest.json`, `gpu_hidden/summary.json`, deviations); refusals before anything of the owner's is touched (a pre-existing server, another holder, a stale replay container, another `ttaw-aw-*` stack: the owner's running RViz stack is read, not touched); contract check failures (accurate: exit 7; fast: exit 7 with the accurate results kept; the fast C3-only exception and its limits); a `ttserve.sh start` that fails (exit 4) or exits 4 (network attach by hand); exit 8 (stop fails, tried twice, planner not restarted, manual commands last); a cosmetic stop failure; a successful second try of a failed stop; exit 9; the planner stop judged by its log; a planner that was down; SIGINT during the boot with a second SIGINT during the planner restart; SIGTERM during a cell; SIGHUP; a closed console then SIGINT; a child that ignores TERM; resume (no server run is started); the retry of an infrastructure failure, two in a row (exit 6), `--rerun`, a bad result, a node that died after its ready line; `[numeric]` deviations; a fixed deadline; the rule on a slow server; one profile only; the GPU-hidden scan (an NVIDIA node, a container pid among the compute apps, bad results covered); the logic of the serve-profile check against dummy containers (match, mismatch, variable not visible); preflight (every check present, only the fake `ttserve.sh preflight` called, a pre-existing server, the load limit, another holder, a busy port); `--print-pins` (a valid bash file, one hash per chain file, no empty hash).
* **rehearsal** (one run, section 9.2): not part of `all`.

**Not covered by any test:** a signal that arrives while the final `ttserve.sh stop` runs (`SERVER_UP=2`, read only); `--use-running-server` (only its refusals); the real `ttserve.sh`; the real serve-profile environment; the real boot, contract check and timing. `--gpu-neg-control` was run once for real in a short session (9.3), not in the test file.

### 9.2 The end-to-end rehearsal (`test_phase3d_matrix.sh rehearsal`, session `$TTAW_HOME/logs/phase3d/p3d_rehearsal1`, kept: 556 MB, 12:48 to 13:13 UTC)

The fake `ttserve.sh` started, per profile, the **real server application of the TT image** (`tt_bevformer.server.app`) with its stand-in model (`bevformer_stub_server.py`, `--delay-ms 35 --first-delay-ms 300 --record`) in a container with no device on host port **20011** (never 20000); the real preflight, the real exports of the request material, the real `bevformer_contract_check.sh`, the real `replay_bevformer.sh` / `replay_bevformer_inside.sh` with the patched node of `aw_ws_tt` (install bound read-only, container without GPU, `--ready-regex`, `--record-debug`), the real `make_tt_bevformer_param.py`, a dummy planner container (stopped and started by the fake) and a dummy RViz container (`--stop-viz`). The command: `TTAW_P3D_TTSERVE=<fake> TTAW_P3D_HOST_URL=http://127.0.0.1:20011 TTAW_P3D_CONTRACT_KIND=stub TTAW_P3D_PLANNER_CTR=p3drh-planner TTAW_P3D_SERVER_CTR=p3drh-server TTAW_P3D_VIZ_CTR=p3drh-viz phase3d_matrix.sh --session p3d_rehearsal1 --name-prefix ttaw-p3drh --stop-viz --stop-dp-server --restart-dp-server --allow-other-stacks --allow-uncommitted --load-wait 300 all` (matrix sha256 `0eb8465ce9cd...`; the owner's RViz stack was running throughout, so the load and the latencies are not a benchmark).

**VERIFIED results**

| | |
| --- | --- |
| exit code, runs | **0**; **14 of 14** runs `ok` on attempt 1 (8 gated, 2 stock-timing, 4 fast); 24.5 minutes in all (the 30 s `docker stop` of the dummy RViz included) |
| `ttserve.sh` calls (fake) | 11, in this order: `preflight bevformer accurate`, `stop diffusion-planner`, `start bevformer` (accurate), `status`, `smoke`, `stop bevformer`, `start bevformer` (fast), `status`, `smoke`, `stop bevformer`, `start diffusion-planner` |
| contract check, both profiles | **0 FAIL, 5 WARN of 71 checks** each (the five a stand-in model must give), exit 0, with `front_stamp` material; bag 090's calibrations accepted |
| deadline decisions | accurate: JPEG 450 ms, lossless 3000 ms (idle p99 latency 185.1 ms); fast: 450 / 3000 (194.9 ms); the rule's text and inputs are in `contract/deadline_decision.json` |
| accurate JPEG cells (rate 1.0) | output period p50 about 499 ms, **p99 505.6 to 506.6 ms** (four runs; the input period is 500.1 ms), 15 of 15 outputs, round trip 177 to 195 ms (p019 `tt_jpeg_1`: median 184.8, max 194.7 ms), no failure line |
| lossless cells (PNG level 1, rate 0.2, parity on) | 15 of 15 outputs, round trip median 409 ms, 17 parity files and 130 MB per run (two 68 MB float tensors and 15 JSON files) |
| debug topics | 60 values (4 names x 15) in every run with 15 outputs and `replay_meta.json` `debug_topic_lines` equal to it; `bevformer tt: ready` seen in every node log, 0 `warm-up failed` lines |
| the join (p019 `tt_jpeg_1`) | output k arrives 0.4 to 0.95 ms after its four debug values, which arrive **0.3 to 0.6 ms after the server's access-log line** of the same POST; `roundtrip_ms - server_total_ms` is 4.9 to 6.9 ms (median 5.5), `encode_ms` 6.0 to 7.7 ms: a late output could be placed. **Caution found in the same data:** for the PNG run the access-log line precedes the node's receipt of the reply by a stable **172 to 216 ms**, not by 0.5 ms: the offset between the server's log time and the node's receive time depends on the transport and is not a constant (cause not investigated: INFERENCE that the stand-in's response path differs for the 26 MB request; the report tool must not assume a constant) |
| stock-timing cells (`ref_time_source=now`, JPEG) | **p019: 15 of 15 outputs; p090: 1 of 15 outputs and 14 HTTP 400** `calibration not supported: a camera sees 6153 BEV queries, above the SCA capacity 6144 (per camera: [3530, 6133, 6153, ...])` from the real capacity code (counts 6133 to 6261 as measured in `bevformer-backend.md` 5.4); **the node's log shows 14 `request rejected by the server: client_4xx` lines (5 `detection failed` lines after the rate limit), 0 `Up -> Down` and 0 `probation request failed`**: a refused set did not trip the client's Down gate (the source says it would not, section 8 item 5) |
| GPU-hidden | `gpu_hidden/summary.json`: **PASS over 14 TT runs** (no NVIDIA device node, `CUDA_VISIBLE_DEVICES` empty, no CUDA or TensorRT error line, no container pid among the host's compute apps, 0 samples with one) |
| the owner's stacks | the dummy planner running again, the dummy RViz stopped and not restarted, the last log lines tell the owner so; **no server or replay container left behind**; the owner's `ttaw-aw-viz` and `tt-model-diffusion-planner-p150-default` have the same `StartedAt` and `RestartCount` as before (`docker inspect`) |
| `aw_ws_tt` | the first form of the check (any file newer than the start) flagged five files under `aw_ws_tt/ros_log`: they are the node logs of the owner's running simulator (`ttaw-aw-viz` mounts `aw_ws_tt` at `/ws` with `ROS_LOG_DIR=/ws/ros_log`), not ours (our replays log to `/ttaw_out/ros_log`). **That check was too broad and failed in the rehearsal (5 of 6 rehearsal checks passed)**; it was refined to `install/`, `src/`, `build/` and the top of the workspace, and run by hand against the same marker: **0 newer files**. The refined check is in the file now; the rehearsal as a whole was not run again |
| disk | the session directory 556 MB (527 MB of it replays) |

**What the stand-in cannot show.** Anything about the chip: the boot time, the first request and the warm-up after a cold boot, the device time (the stand-in sleeps 35 ms; its 170 to 190 ms JPEG server time is the real app's host stages on this host), the idle p99 latency that decides the deadlines, the real `timing_ms`, thermal and power behaviour, the accuracy and the agreement with the TensorRT baseline (its boxes are synthetic), the `fast` profile's numerics, the real `ttserve.sh` (flock, holder, state file, post-stop checks, attach), the serve profile's container environment, the real server's `/info`, the host load a real server adds, a real timeout of the client (no request came near 450 ms), the real SCA behaviour on frames at the capacity edge, and whether a refused set advances the server's stream history. What it does show is the wire and the harness: the real server code decodes, checks and answers the node's requests, the node's debug topics, access log and outputs line up, and the capacity refusal of the stock-timing cell is reproduced by the real code.

### 9.3 Other runs of this task

* **Smoke runs** (`--fake-server stub`, fast profile, one bag): the first one stopped by hand after 4 minutes in the ready-line deadlock (section 1.1; its SIGTERM cleanup was a useful test: the run was recorded `interrupted` (143), the stand-in container removed); the second and third ran 2 of 2 runs `ok`.
* **`--gpu-neg-control`** (`p3d_negctl1`, fake server, fast profile, one bag): `replay/p019__gpu_neg`: the stock TensorRT path of the patched node in a container without GPU printed `createInferRuntime: Error Code 6 ... CUDA initialization failure with error: 35` and published nothing; recorded `bad_result`, `gpu_hidden/negative_control.txt` says PASS, and the session ended 0 with the two fast runs `ok`.
* The same matrix file (sha256 `0eb8465c...`, unchanged since 12:48 UTC, checked again at the end) ran the final flow tests, the rehearsal and the negative control; the pins file, the test file (the `aw_ws_tt` check, the signal helper, two plan tests) and this page were edited after the rehearsal.
* At the end of the task the owner's `ttaw-aw-viz` (`StartedAt` 08:25:50.97 UTC) and `tt-model-diffusion-planner-p150-default` (08:24:04.49 UTC) had `RestartCount` 0 and the same `StartedAt` as at the start of the task (`docker inspect`, compared with the record taken at the first smoke run); no container of this task is left; `$TTAW_HOME/tmp/HOLD_HEAVY` was not present at any time.

## 10. Schedule and estimate

`--dry-run all` prints the table. With the constants at the top of the script the **chip hold** (from `ttserve.sh start` of the first profile to the end of the last stop) is **41 to 77 minutes** (**INFERENCE**: no BEVFormer server has ever been booted on this host): cold boot 2 to 8 minutes per profile (the BEVDet, CenterPoint and YOLOX cold boots took 52, 30 and 54.5 s here, the BEVFormer card says "several minutes"), contract check 3 to 6, smoke 1 to 2, stop 1 to 3, a lossless run 2.8 to 3.6 and a JPEG run 1.3 to 2.1 minutes (bag 20.75 s / rate + 3 s delay + settle + 5 s between runs + 40 to 90 s of container, node start and warm-up). The owner's Diffusion Planner server is down about 4 minutes longer (its own stop and restart, and the RViz stop).

* **VERIFIED in the rehearsal (stand-in server, shared host):** a lossless run took 142 s and a JPEG run 54 to 55 s; the 14 runs together 21.5 minutes (22.7 with the 5 s between runs) against 27 to 39 minutes in the estimate: the "40 to 90 s of container, node and warm-up" per run is about 20 s here, so the replay part of the estimate is high. A chip server may add to it (a larger first request, a slower reply), which the stand-in cannot say.
* With 5 to 15 minute cold boots instead of 2 to 8 the table gives **47 to 91 minutes**; the lead's estimate of 60 to 90 minutes is consistent with the upper half of it. **The dominant unknown is the cold boot of two profiles**, then the idle p99 latency that decides how much of the JPEG deadline is used.
* **No allowance** is made for a boot that takes the whole `--wait 1800`, load-gate waits (up to 180 s each, before each server run and each run), a retried run or a contract check on the chip that needs more than 6 minutes. There is no overall time limit in the script (as in 3c; the bounds per step are `--wait` 1800 s, the contract check `timeout` 1200 s, `smoke` 300 s, a run 1020 s). A worst case with two 30 minute boots is above two hours (**INFERENCE from the constants**).

## 11. Open decisions and risks

| # | Item | Why it matters | Suggested handling |
| --- | --- | --- | --- |
| O1 | **Deadline cap against decision L10.** The JPEG deadline is capped at 450 ms (period minus host work). L10 accepts an output period p99 of 750.1 ms. A request that takes 500 to 700 ms completes inside L10's budget but is refused by a 450 ms deadline: no output for that set, an output period of 1000 ms or more | the rate row may fail for a reason that is the deadline, not the chip | the lead decides before the criteria are written: `--jpeg-cap-ms 700` (the rule then raises the deadline when 1.5 x the idle p99 exceeds 450) or a fixed 450 with the finding stated |
| O2 | **Boot time of two cold profiles.** The pulled package's JIT cache directory does not exist yet on this host; `ttserve.sh start --wait 1800` per profile; `fast` and `accurate` share one cache directory but compile different kernels | the hold can be far above the estimate; the owner's planner is down all that time | a time box decided by the lead (Ctrl-C releases everything: cleanup tested); consider booting `accurate` once in a separate short exclusive session to warm the cache |
| O3 | **Disk.** The parity dump is 2 x 68 MB per accurate lossless run (about 0.5 GB for 4 runs), the new request material 0.42 GB (cache), `docker logs` and the bags' recordings are small; 313 GB are free, `--min-disk-gb` 20 | none expected | none |
| O4 | **"One repeat" of the fast set** is read as one run per pass and bag | a second run per pass doubles the fast replay time (about 9 min more) and gives a repeat floor for fast | `--fast-repeats 2` if the lead wants it |
| O5 | **The replay scripts' default ready line for `tt`** deadlocks (section 1.1) | the matrix works around it; any other caller still deadlocks | fix the default in a later wave (the scripts are pinned: a revision) |
| O6 | **Real `ttserve.sh preflight` reads the chip** (`tt-smi -s` under a momentary lock when the chip is free) | a bare `preflight` of the real session is not strictly chip-free; not run in this task | the lead runs it knowingly, or with the owner's stacks stopped |
| O7 | **Refused sets and later cells.** One refused set must not poison later cells | see finding 5: client side no; server side unknown for the same stream only | a fresh node per cell (done); the report treats the stock-timing cell of bag 090 as reported |
| O8 | **No CPU-scheduling record finer than 2 s** (item 3 of the data list of `bevdet-results.md` 5.1) | a late output that is neither in the node's encode / transfer nor in the server stays unexplained | an additive 10 Hz `/proc/pressure/cpu` sampler per run, if wanted |
| O9 | **The server's access log marks the response, not the arrival**, and has no timing | `server_access.log` locates a late output only to the response time | none in this task (`server_total_ms` and `roundtrip_ms` come from the node) |
| O10 | **Pins are stale after any edit** of a chain file | the real preflight refuses (intended) | regenerate and commit after the next wave's files are added |
| O11 | **`bad_result` for a node that dies after its ready line** differs from 3c (retried once there) | a SUT failure is not hidden by a retry | keep; the pre-registration should say it |
| O12 | **Host load.** The session shares the 32-core host; the owner's RViz stack was running during every rehearsal; the load gate is 3.0 | the rate figures are not a benchmark unless the owner's stacks are stopped (as in 3c) | `--stop-viz` for the session |
| O13 | **No overall time limit**, and RViz is never restarted by the script | as 3c (S1-m15 deferred) | the lead watches; `owner_stopped.txt` has the commands |
| O14 | **`ttserve.sh stop` post-checks read the chip** (`tt-smi`, kernel log) by design | as O6 | none |
| O15 | **The access-log time is not a constant offset from the node's receive time.** Rehearsal, stand-in server: 0.3 to 0.6 ms before the node's debug values for JPEG requests, a stable 172 to 216 ms for 26 MB PNG requests (section 9.2) | a report that locates a late output by the access-log time must use the per-run offset, not a constant | the report tool reads the offset per run from the first outputs; the cause was not investigated |
| O16 | **The fast profile may fail the contract check's C3 numeric gate** (the card: scores move by up to 0.156, the gate is 0.05) | handled (a C3-only failure of the fast profile does not stop its server run, recorded), but whether it happens is unknown until the chip runs | the lead may prefer to stop on it; then remove the exception in `run_profile` |

## 12. Not done, not verified

* Nothing was run against a TT server; the real `ttserve.sh` was not executed (not even `preflight`, `status` or `--help`); `--stop-viz` and `--stop-dp-server` were exercised only against dummy containers; the real restart of the owner's planner server was not exercised.
* The serve-profile check against a real server container; the real boot time; the real contract check on the chip (its idle p99 and PNG round trip decide the deadlines); the fast profile's C3 behaviour.
* The `SERVER_UP=2` path (a signal during the final stop) is read-only.
* `--use-running-server` was not exercised (it is refused in the tests for two profiles); `--gpu-neg-control` was only planned (`--dry-run`), not run.
* The criteria, the report, the floors and the pre-registration are the next wave; the pins are not frozen.
