# Phase 3d: the chip-free reference of BEVFormer (fp32 CPU), its JPEG sensitivity, the BEVFormer comparison profile and the contract check, and the floors of the TT-versus-TensorRT comparison

Written 2026-11-22 on Machine 1 as LANE C of the Phase 3d workflow. **Nothing here touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`** (the image `tt-model/bevformer-p150:1d6a797b9128` was already loaded; every container of this lane ran WITHOUT `--device`; the rehearsal servers listened on host port 20012, never on 20000; the owner's RViz container and the Diffusion Planner server were not touched). The 5090 was not used by this lane. `aw_ws`, `aw_ws_tt` and the files pinned for the BEVDet measurement session were not modified: the sha256 of every pinned file is unchanged (section 9). Everything that follows lives in git except data, weights, bags, run outputs and logs (`$TTAW_HOME/logs/phase3d/...`, `$TTAW_HOME/tmp/p3d/laneC/...`).

Tags: **VERIFIED** = seen in command output in this task. **REPORTED** = read in a document, not re-checked. **INFERENCE** = derived, not measured.

Reading order for the lead: section 3 (a finding that changes the plan: the TT server cannot serve PandaSet 090 as the node drives it), section 6 (the numbers of the reference and its sensitivity), section 7 (the floors), section 8 (what the contract check can and cannot prove before the measurement session), section 10 (commands for the matrix harness), section 1 (the pin line).

## 0. Files (lane C)

| File | What |
| --- | --- |
| `scripts/autoware/ref_bevformer_cpu.py` | the package's fp32 CPU reference on the frames of a BEVFormer bag, fed as the stock node feeds its engine (runs inside the TT image, no device). Also: `--export-frames` (the request material of a bag), `--verify-dump` (this tool's port of the node's host arithmetic against the values the real node dumped), `--sca-capacity` (the SCA capacity of the node's per-frame calibrations), `--no-network` (the request path up to the network input), `--selftest`; wave 2: `--ref-time-source front_stamp` (section 12) |
| `scripts/autoware/compare_bevformer.py` | NEW: the BEVFormer profile of the comparison. Imports `compare_detections.py` as a library and edits nothing in it |
| `scripts/autoware/test_compare_bevformer.py` | 17 tests with synthetic data, including the proof that `compare_detections.py` is unaffected |
| `scripts/autoware/bevformer_compare.sh` | `compare_bevformer.py` in a `--no-gpu` Autoware container over replay outputs, bags, run files or recorder directories (the twin of `bevdet_compare.sh`) |
| `scripts/autoware/bevformer_contract_check.py`, `.sh` | the wire contract of the node's request writer against a bevformer-p150 server (measurement session step 1) and its chip-free rehearsal |
| `scripts/autoware/bevformer_contract_server.py` | the REAL `tt_bevformer.server.app` with a model that needs no chip (`stub` or the fp32 reference) plus negative-control switches. `bevdet_contract_server.py` is NOT reused: it imports `tt_bevdet`, another package in another image |
| `scripts/autoware/bevformer_jpeg_sensitivity.py` | `run` (reference variants on both bags in containers) and `analyze`; JPEG qualities and the ref_time variants |
| `docs/phase3/bevformer-reference.md` | this page |

Library use of BEVDet files (read, imported, not modified): `ref_bevdet_cpu.py` (the CDR cursor class `Cdr`) and `bevdet_contract_check.py` (`Client`, `Report`, the card agreement rule, the image encoders) are imported by the BEVFormer tools; `test_compare_bevdet.py` (the byte-identity regression guard of the default profile) is imported by `test_compare_bevformer.py`. If those files are renamed or merged after the BEVDet session, the three import lines move with them.

## 1. The TT package: state and pin (VERIFIED unless tagged)

Nothing was pulled, no server was started. The image had been pulled by another task (`$TTAW_HOME/run/t1_tt_tooling.json` records only the three earlier packages: the provenance of how this image got here is not in that file); this lane re-checked it read-only.

| Item | Value |
| --- | --- |
| HF repo / head now | `changh95/bevformer-p150` `ebb837a0ae52c3e62e65eea55866f0f189842509` (HF API `sha`, `lastModified` 2026-11-15, asked 2026-11-22 16:0x KST: the head the lead named) |
| weights repo / head | `changh95/bevformer-small-weights` `0e6d9d9c7b8aca95820b264491e19a72d10f0608` (HF API; the cached snapshot has the same name); the cached file `bevformer_small_epoch_24.safetensors` has sha256 `51ba31289d85df5b90da32126bea21f284b03f08521323f6765459f1663c95d7` = the package constant `WEIGHTS_SHA256`; the reference refuses any other file |
| image tag | `tt-model/bevformer-p150:1d6a797b9128`, present in the real rootless Docker |
| manifest (OCI index) digest | `sha256:1d6a797b9128fa63d7e728ebe9ee08d9ca23e93824b4fce4f445c1aa73d46715` (`build_info.json` of the HF head, field `image.digest`; the tag suffix is its first 12 hex) |
| docker image ID = OCI config digest | `sha256:0bd54cc401fb741876dfac37416be30fda79c3f189cf5e0a3adf73cbcde3ae98`: the HF head publishes the OCI index (`image/blobs/sha256/1d6a797b...`), its linux/amd64 manifest `sha256:945f8a2c3442bcec...` names exactly this config; the same chain `install_tt_tooling.sh` walks for the other packages (`oci_config`), repeated here with a ten-line script because running the installer would pull |
| code equals the head | `diff -rq --exclude=__pycache__ <image>/opt/tt-metal/tt_bevformer <HF head copy>/code/tt_bevformer` printed no difference (the HF copy is `$TTAW_HOME/tmp/p3d/export/pkg/code`, fetched at `ebb837a` by the recon task) |
| `tt_kernel_manifest.json` | `$HOME/.cache/tt-model/pulled/changh95__bevformer-p150/`, sha256 `4ea7447955889d767df8ed01a75e6feedd0d905840c5a2533802a0ab326012cc` (equal to the copy in the recon's package directory) |
| `build_info.json` | image built 2026-10-17, `code_sha256` `d0ced5772640351263e136d59e189104c120cbbb6135c2b8da03b3f9c483f0a9` (REPORTED; not reproduced) |
| image contents used | Python 3.12.15, torch 2.11.0+cpu, numpy 1.26.4, PIL 13.0.0 (libjpeg-turbo, `PIL.features` 6.2 jpg), fastapi 0.143.3, pydantic 2.14.1, numba 0.68.0, uvicorn 0.54.0. **No OpenCV** (the BEVDet image has it), no `httpx`; the tools of this lane need none |

**Pin line for the lead** (`scripts/tt/install_tt_tooling.sh` is a pinned file: not edited here). In its default `TTAW_MODEL_REVISIONS` (line 65) append

```
changh95/bevformer-p150@ebb837a0ae52c3e62e65eea55866f0f189842509
```

(the same text goes into the comment of line 38), and `changh95/bevformer-p150` into the `--models` help (line 21 already says "also available"). The installer then checks `tag_suffix`, `docker_present`, `recorded_id`, `build_info` and `oci_config` for it as for the others; the first four are expected to pass for this image, `recorded_id` needs the installer's own record of the image load (`run/t1_tt_tooling.json`), which this image does not have: the first run of the installer with the pin will either record it or report it, and the lead should read that verdict before relying on it.

## 2. `ref_bevformer_cpu.py`: the reference, fed as the node feeds its engine

Command (one container per run; **no `--device`**; the script also refuses to run if `/dev/tenstorrent` exists, and the run record lists `device_nodes_visible: []`):

```
docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=16 -e TTAW_IMAGE_TAG=tt-model/bevformer-p150:1d6a797b9128 \
    -v $TTAW_HOME/data/bags/pandaset_019_bevformer:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v ~/.cache/huggingface/hub:/ttaw_hf:ro -v $OUT:/ttaw_out \
    tt-model/bevformer-p150:1d6a797b9128 /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out [--transport lossless|jpeg:Q] [--threads 16] [--max-frames N] [--sets node|all] [--ref-latency-s 0.003] [--ref-times FILE]
```

(The whole hub directory is mounted because the snapshot files of the weights are symlinks into `hub/blobs`; mounting only the model directory leaves them dangling: found by trying.)

| What the node does (design 2, 4 to 6) | What the reference run does |
| --- | --- |
| six `bgr8` images per set; `cloneAndResize` brings any size to 1600x900 (INTER_LINEAR) | the same frames read from the `.db3` (own CDR reader); a size other than 1600x900 goes through the package's bit-exact emulation of `cv::resize` (the BEVFormer bags of lane B are 1600x900: no resize) |
| `K` = the FIRST `CameraInfo.k` of each camera as floats (fx, cx, fy, cy; skew ignored); never rescaled | the same, `calibration.scale_intrinsics = false`. The bag must be geometry-consistent (K scaled with the image); the tool does not correct a bag |
| per frame: `sensor2lidar` from the ego pose at each camera's image stamp, at `ref_time`, and the static `base_link <- CAM_*`, `base_link <- LIDAR_TOP`; a failed lookup at a camera stamp is a silent identity pose | the same arithmetic (tf2 linear / slerp interpolation of the 10 Hz `world <- base_link` samples), float32-rounded like the node's members, `frame_id = LIDAR_TOP`; the silent identity is reproduced and counted per frame (0 in both bags) |
| `ref_time = this->now()`: under sim time the clock when the ApproximateTime synchroniser releases a set, i.e. when the first message of the NEXT set arrives (section 2.2) | a MODEL: ref_time(k) = storage time of the FIRST of the 7 messages of set k+1 + `--ref-latency-s` (default 0.003 s), or the per-output values of `--ref-times`. It is the one input that is not read from the bag; section 2.2 |
| `can_bus`: `[0:3]` position and `[3:7]` quaternion (w, x, y, z) of the TF at `ref_time` (as it is), `[7:10]` `twist.linear`, `[10:13]` `twist.angular`, `[13:16]` `accel.linear` of the KinematicState, `[16]`, `[17]` patch angle from that quaternion | the same vector, built in float32 as the node does, **handed to the package's temporal step in place of the package's own request vector** (the package forces w >= 0 and uses the training layout; the difference is recorded per frame: at most 1.0e-5 (019) and 1.7e-5 (090), quaternion w 0.418 to 0.451 and 0.985 to 0.986, i.e. positive in both bags, so the two paths agree) |
| temporal step after inference: first frame `use_prev_bev` 0 with zero position and angle, later differences to the previous frame, yaw not wrapped | the package's `TemporalState` (float64 differences, then float32), one stream per run, reset only at output 0 |
| first frame: random-normal `prev_bev`, `use_prev_bev` 0 | zeros, `use_prev_bev` 0: bit-identical outputs (VERIFIED by the recon for the node's engine, `bevformer-baseline-recon.md` R1) |
| `prev_bev` = the previous `bev_embed`, kept on the host | the same, kept by `BEVFormerReference.step` |
| ApproximateTime holds the newest set back: N-1 = 15 sets published | the first 15 of the 16 key frames (`--sets all` runs 16, the last with an extrapolated `ref_time`, and is refused when the TF does not reach it: it does not in either bag) |
| `score_thre` 0.2 (node), top-300 of 900 x 10 scores, last decoder layer, no NMS | decode threshold 0.1 (the node runs of the comparison use `score_thre` 0.1 too); `<out>/s0.2/` holds the same run cut at 0.2 |
| `box3DToDetectedObjects`: header frame `LIDAR_TOP`, stamp = front image stamp; `classification[0].probability` = score, `existence_probability` 0; position z = centre; yaw `-rot + pi`; dimensions (x: w, y: l, z: h); twist.linear = (vx, vy) with `has_twist` false; bus, trailer, construction_vehicle publish TRUCK, barrier and traffic_cone UNKNOWN | `node_objects()` builds the same fields (the format-identity check of the comparison tool compares them; test `test_reference_objects_are_what_the_node_publishes`); the network class, query, raw `rot` and (vx, vy) are kept in `detections_ext.json` because the message does not carry them |

Output: `detections_run.json` (the run-file format of `compare_detections.py`), `s0.2/detections_run.json`, `detections_ext.json`, `ref_run_info.json` (versions, weights sha256, CPU and wall time per frame, the fed numbers per frame: `ref_time`, `use_prev_bev`, the can_bus step vector, the checks above). The reference output is lossless of the network's float32 values: **the TT replies are rounded (1 mm, 1e-4 rad, 4-decimal scores)**, so the floors below contain no rounding.

### 2.1 What was verified about the port of the node's arithmetic (chip-free, VERIFIED)

`--verify-dump` compares this tool's code with the values that the REAL stock node dumped on `pandaset_019_camera` (private rebuild of the node with a dump, `$TTAW_HOME/tmp/p3d/b3/runs/e_dump`, design 4.6; 15 callbacks). `ref_time` is taken from the dump, so only the arithmetic is tested; the six camera stamps of the n-th-image pairing equal the node's in 15 of 15 frames:

| Quantity | Worst difference | Tolerance |
| --- | --- | --- |
| ego position at `ref_time` | 1.0e-6 m | 1e-5 |
| ego quaternion | 3.2e-9 | 1e-7 |
| `sensor2lidar` rotation | 3.0e-8 | 1e-6 |
| `sensor2lidar` translation | 2.6e-6 m | 1e-4 |
| initial can_bus (18 slots) | 2.3e-5 | 1e-3 |
| `lidar2img` from the package's formula, relative | 4.5e-6 | 1e-5 |

Output of the run: `$TTAW_HOME/tmp/p3d/laneC/verify_dump_019.txt`. The TT package's own request path (K, `sensor2lidar`, `scale_intrinsics` false) then gives the node's `lidar2img` to 1.2e-7 relative (design 4.6, not repeated).

### 2.2 `ref_time` is the one modelled input: the rule, the first model that was wrong, and the fit

What the node does (design 6.2, VERIFIED on the old bag): `ref_time = now()` in the callback; under the player's `/clock` that is the time at which the 7-input ApproximateTime synchroniser releases set k, which happens when set k+1 is seen; the callback of the last set never runs. Everything in the node's output frame (LIDAR_TOP at `ref_time`, the per-camera `sensor2lidar`, the can_bus pose) depends on it; the node does not log it.

**Rule used now: release at the FIRST message of the next set, plus a delivery delay (default 0.003 s).** Why the first and not the last message (INFERENCE from the source of `message_filters` `approximate_time.h`, VERIFIED by the fit below): a message of set k+1 has a stamp so much later than the candidate set k that no later candidate can be better, and the policy publishes the candidate at once ("provably optimal" branch); it does not wait for the other six topics. In the old camera bag all seven messages of a set were stored at one instant, so first and last coincided and the earlier measurement (mean delay 0.0282 s, 0.0225 to 0.0345 s in two clusters a clock tick of 10 ms apart, 15 callbacks of the real node, `verify_dump_019.txt`; the model with 0.028 s is within -6.5 to +5.5 ms of the node's value) says nothing about the rule. The lane-B bags store the messages of one set up to 0.1 s apart (a camera at its own stamp + 0.05 s, the KinematicState at its lidar stamp + 0.05 s).

**The first model of this lane (release at the LAST message of the next set, plus 0.028 s) was wrong by about 0.12 s on the lane-B bags.** It showed as soon as the TensorRT baseline existed: the reference against B32 matched 11 % of the boxes at 0.5 m although both runs find the same objects with the same sizes (and 0 % at output 0, which has no history); the matched pairs were shifted by one common +1.3 m along the heading, which is 0.12 s at the ego's 11 m/s. All runs of section 6 and the floors of section 7 were redone; the runs of the first model are kept in `$TTAW_HOME/logs/phase3d/ref_old_model/` and are not used. A second iteration with a delay of 0.012 s (`ref_d012/`) was 9 ms late and is not used either.

**The fit** (`ref_bevformer_cpu.py --fit-ref-time TRT_RUN --ref-run REF_RUN [--fit-window 0.05 0.05]`): the boxes of a reference run (made with a model `ref_time`) are moved into the LIDAR_TOP frame of a trial time t with the TF; the cost of t is the sum over the TensorRT run's boxes (score >= 0.3 on both sides) of the distance to the nearest same-class reference box, truncated at 0.5 m; the estimate is the median of the 1 ms trial times whose cost is within 2 % of the minimum. No network, seconds; unit-tested on a synthetic scene (a 7 ms delay recovered to 0 ms error with a reference made 13 ms off). The network is not exactly shift-equivariant (a BEV cell is 0.68 m), so the estimate is good only when the reference run is already close in time: **the first pass, made from the 0.12 s wrong model, gave a delay of 0.0115 s (019) and 0.0029 s (090); the second pass, from a reference 9 ms off, gave the values below and almost all boxes match (for example 34 of 34, 44 of 44).** The delay of the estimate after the first message of the next set, second pass:

| bag / TensorRT run | mean | min to max over the 15 outputs |
| --- | --- | --- |
| 019, B32 fp32 run 1 (the one used for `reffit`) | 0.0044 s | +0.0005 to +0.0120 |
| 019, B32 fp32 run 2 | 0.0049 s | -0.0010 to +0.0130 |
| 019, B32 fp32 `--clock 1000` | 0.0056 s | +0.0030 to +0.0105 |
| 019, B16 fp16 run 1 | 0.0068 s | +0.0020 to +0.0155 |
| 019, B16 fp16 run 2 | 0.0035 s | -0.0005 to +0.0105 |
| 090, B32 fp32 run 1 (used for `reffit`) | 0.0018 s | -0.0015 to +0.0060 |
| 090, B32 fp32 run 2 | 0.0003 s | -0.0015 to +0.0020 |

Measured against the LAST message of the next set the same estimates are about -0.09 s: the node's `now()` would lie before the message that triggers it, which cannot be: that is the check that the first-message rule is the right one. The per-output delay scatters by 3.6 ms (019) and 2.0 ms (090) around the mean and is nearly uncorrelated from run to run (0.14 between the two 019 B32 runs, 0.53 with the 1 kHz clock run), so it is jitter and the fit's own precision, not a pattern a model could remove; the mean differs between the bags (0.0044 and 0.0018 s) and between runs by a few ms. **Default 0.003 s**, the middle of the means; the remaining error of the model is 3 to 5 ms (3 to 5 cm along the heading at 11 m/s), which section 6.2 prices. Two ways to feed the reference, both reported in section 7:

* `ref`: the model (first message + 0.003 s). Independent of the baseline;
* `reffit`: `--ref-times ref_times.json`, the per-output estimates of the second pass from B32 run 1 (`$TTAW_HOME/logs/phase3d/ref_times/<seq>/ref_times.json`; the first pass is kept as `ref_times_iter1.json`). It uses one number per output from the baseline's own boxes, so it is a calibration of the baseline's unlogged input and not a free comparison; it is checked against B32 run 2 and B16, which it did not see.

For the TT run the node logs its own `ref_time` per frame (design 6.2), so the TT comparison does not need either: the log can be passed as `--ref-times`. The delay does not depend on the player's clock rate (0.0056 s at `--clock 1000` against 0.0044 s at 100 on 019): the 10 ms tick is not what limits the model.

## 3. A finding that changes the plan: the TT server's SCA capacity against the node's real calibration

The server refuses a calibration in which any camera sees more than 6,144 BEV cells (HTTP 400, `host.geometry.sca_tables`, `SCA_CAPACITY`; design 4.3: "the margin is 7 percent"). Design 4.3 computed the numbers with `ref_time` about the key frame's own stamp. The node's real `ref_time` is 0.5 s later (design 6.2): the ego has moved 5 to 6 m between a camera's image stamp and `ref_time`, so in the LIDAR_TOP frame of `ref_time` the cameras sit that far behind the grid centre and see more cells. `ref_bevformer_cpu.py --sca-capacity` computes, with the package's own point sampling, the cells every camera sees under the node's per-frame calibration for every set of a bag (`$TTAW_HOME/tmp/p3d/laneC/sca3_*`, console `sca3_table.txt`, earlier passes `sca2_*`, `sca_*`):

| Bag | `ref_time` | largest camera of the 15 sets | margin to 6,144 | sets refused of 15 |
| --- | --- | --- | --- | --- |
| 019 | the key frame's own time (design 4.3's case) | 5,703 | 7.2 % | 0 |
| **019** | **the node's: model (first message of the next set + 0.003 s)** | **6,002** | **2.3 %** | 0 |
| 019 | fitted per output (section 2.2) | 6,006 | 2.2 % | 0 |
| 019 | model delay -7 / +13 ms | 5,993 / 6,013 | 2.5 / 2.1 % | 0 |
| 090 | the key frame's own time | 5,709 | 7.1 % | 0 |
| **090** | **the node's: model** | **6,258** | **-1.9 %** | **14** |
| 090 | fitted per output | 6,260 | -1.9 % | 14 |
| 090 | model delay -7 / +13 ms | 6,243 / 6,271 | -1.6 / -2.1 % | 13 / 15 |

Per set the largest camera of 090 grows from 6,135 (set 0, the only one under the limit) to 6,258 (set 14); the offending cameras are the front-left and front-right ones; of 019 it stays between 5,959 and 6,002. The height of `LIDAR_TOP` does not help (`--lidar-z` 0, 1.0, 1.84, 2.2 m: 019 6,002 to 6,010, 090 6,260 to 6,269, measured with the delay 0.012 s).

Consequences (INFERENCE where tagged):

1. With the node as it is and the lane-B bags, **requests of PandaSet 090 get an HTTP 400 from the TT server in 13 to 15 of the 15 sets, and the `tt` node would publish nothing for them**; 019 passes with a margin of 2 %, so a sequence a little different from 019 may fail too. The contract check (section 8) shows the refusal with the real code on the reference server: the second bag's first three frames (exported with the delay 0.012 s: 6,145, 6,161 and 6,178 cells; with the final delay 0.003 s the first would be 6,135 and pass, the other two stay refused) got 400 on all three.
2. This is not a property of the model but of the node's `ref_time` under a replay at 2 Hz: at a live 10 Hz the offset would be 0.1 s and the margin the 7 % of the first rows (INFERENCE from the first rows).
3. Options for the lead, none implemented here: (a) the TT backend sends the calibration with the camera poses relative to the key frame's own ego pose instead of `ref_time` (the TT output would then be in another frame than TensorRT's: a documented deviation, and a comparison that needs the displacement of section 5); (b) a larger static capacity in the TT package (a change of the owner's package, and a different SCA kernel size); (c) a bag with a smaller offset (key frames closer together: the model was not trained on that); (d) report 090 as "refused by the TT backend" and keep 019 as the only gated cell. Which one is the owner's decision.

## 4. The request material export

`--export-frames` writes, for the contract check and for adapter tests, the request each set would carry: the six images (lossless: `<i>_<camera>.npy`, RGB uint8; `jpeg:95`: the JPEG bytes), and `frames.json` (format `ttaw-bevformer-frames/1`): per frame `stamp_ns` (front image), `ref_time_s`, `calibration` (the node's K, `T_ref_from_camera` = THIS frame's `sensor2lidar`, `frame_id LIDAR_TOP`, `scale_intrinsics false`), `stream.T_world_from_ego`, `ego` under the swapped names of design D2, and the node's can_bus before the temporal step. Cached by the contract check under `$TTAW_HOME/tmp/p3d/contract_frames/`.

JPEG bytes: **PIL in the TT image gives the same bytes as the OpenCV 4.5.4 of the Autoware image** (`cv::imencode` of the BGR frame, what the node sends) at q90, q95 and q100 on two 1600x900 frames, one with added noise (`$TTAW_HOME/tmp/p3d/laneC/jpegtest`: `identical bytes True` six times of six). So the TT image needs no OpenCV. INFERENCE only for the step "the C++ call equals the Python binding of the same library" (the BEVDet lane made the same step).

## 5. `compare_bevformer.py`: the BEVFormer profile

A new file; `compare_detections.py` is imported as a library and is not edited. `install()` registers the profile in the imported module's `PROFILES`, replaces its score reader, `compare_pair`, `render_extras` and `read_run_file` for the duration of one command-line run; `uninstall()` restores them (also on an exception); importing the file changes nothing. After the BEVDet session the additions can be merged into the shared file.

What the profile changes against the default profile (the matching, the format-identity check, the run summaries, the JSON and markdown are the tool's own):

| | |
| --- | --- |
| score | `classification[0].probability` (the node never sets `existence_probability`: it is 0 on every object; the tool's default reader would see score 0 everywhere). The value of `existence_probability` is kept per object and REPORTED; the verdict says whether it is 0 in both runs |
| frame | both runs publish `LIDAR_TOP`; matching does not use the frame; the verdict requires the frame id to be exactly `LIDAR_TOP` in both |
| classes | the published labels: CAR, TRUCK (four network classes), BICYCLE, MOTORCYCLE, PEDESTRIAN, UNKNOWN (two); a flip inside TRUCK or UNKNOWN is invisible in the messages |
| bands, radius | all / lt0.2 / ge0.2 (criterion band, score by the object's own run) / 0.2-0.5 / ge0.5 / ge0.9; class aware greedy matching by A score; 0.5 m primary (the card's rule), 0.25 / 1.0 / 2.0 m reported; the strict variant (both lists cut at 0.2 first) and the card's two-sided rule come from the tool |
| velocity | `twist.linear.x, y` read as (vx, vy) although `has_twist` is false in both runs; error of the matched pairs |
| per output index | one row per output: counts, recall and precision of the criterion band at 0.5 and 1.0 m, the median (dx, dy) of B against A, the largest centre error; output 0 (no history: the per-frame numerics alone) summarised apart from outputs 1 and later (the history is recurrent over the whole sequence: each frame depends on the one before) |
| displacement | the median of the per-frame medians of (dx, dy), and the largest per-frame |dx|, |dy|: a `ref_time` difference between two runs shows as one common shift (section 2.2) |
| default topic | `/tensorrt_bevformer/output_boxes` (the launch file of lane A); `--topic` overrides |

Tests (`python3 scripts/autoware/test_compare_bevformer.py`, 17 tests, all pass with numpy installed; without numpy, for example `python3 -I` on a bare host, three of them (the reference-objects test, the helper test and the byte-identity guard of item 3 of the proof below) are reported SKIP and 14 run; also `python3 scripts/autoware/compare_bevformer.py --selftest`): the profile and its score reader, bands and radius, the card rule and strict variant, velocity without `has_twist`, per-index rows, output 0 against later outputs, the common displacement of a constant 0.15 / -0.05 m shift recovered to 1e-6, a missing start (indices 0 and 1 reported missing, run not complete), the verdicts catching a filled `existence_probability` and a wrong frame id, the label histogram, the markdown, a command-line run on run files, and the reference's objects against the node's message fields.

**Proof that `compare_detections.py` is unaffected** (it is not edited; VERIFIED):

1. its sha256 equals the one recorded at the start of this lane (`e77017d7005f3c12777be47b07d7e40a6422c0cb52ee68308e73c0bf06cbf166`; every other pinned file also equals its start value: section 9);
2. `python3 scripts/autoware/compare_detections.py --selftest --no-ros` prints the same text before and after (`diff` empty; saved as `cd_selftest_before.txt` / `cd_selftest_after.txt`) and ends `selftest: PASS`;
3. `test_compare_bevformer.py` runs the byte-identity guard of `test_compare_bevdet.py` (the default profile's JSON, markdown and CSV rows hash to the golden value `db51cd36...`) before and after a complete BEVFormer comparison in the same process, checks that `install`/`uninstall` restore every function and the profile table, and that importing `compare_bevformer` alone changes nothing; `test_compare_bevdet.py` itself still passes (12 tests, 0 failed).

## 6. The reference and its sensitivity

Runs: `$TTAW_HOME/logs/phase3d/ref/<seq>/<variant>/`, 18 runs (9 per bag), written by `bevformer_jpeg_sensitivity.py run` and analysed into `ref/jpeg_sensitivity.{md,json}` (the tables below are copied from it): `lossless`, `lossless_r2`, `jpeg_q90`, `jpeg_q95`, `jpeg_q100`, `lossless_lat0000` and `lossless_lat0100` (the delay of the `ref_time` model moved by -3 and +7 ms), `lossless_fit` and `jpeg_q95_fit` (the per-output `ref_time` fitted from B32 run 1, section 2.2). Weights sha256 `51ba3128...c95d7` in every `ref_run_info.json`, `device_nodes_visible: []`, torch 2.11.0+cpu, 16 threads. Two earlier sets of runs are kept and not used: `ref_old_model/` (the first `ref_time` model, section 2.2) and `ref_d012/` (the delay 0.012 s, 9 ms later than the fit: it equals a `ref_time` variant).

**Cost (VERIFIED, 18 runs, this host, other lanes' jobs running at the same time).** Model load 0.2 s. Per frame 9.0 to 10.8 s wall (p50 10.0, p95 10.5), 129 CPU-seconds (median); a 15-frame run 147 to 158 s wall (median 152), about 1,900 to 2,000 CPU-seconds. The design's estimate was 10.5 s per frame.

**The instrument is deterministic (VERIFIED).** `lossless` and `lossless_r2` (the same bag, the same command, two containers) have bit-identical frames and objects on both bags (`a == b` over the parsed run files); their comparison gives recall = precision = 1.0 and every error 0.

**What the reference finds** (decode threshold 0.1, lossless pixels, node-fed, model `ref_time`): PandaSet 019: 1,533 objects in 15 outputs (68 to 124 per output, median 104), 860 of them >= 0.2 (25 to 71, median 59); by network class 711 pedestrians, 656 cars, 72 bicycles, 60 trucks, 21 buses, 11 traffic cones, 2 construction vehicles; highest score 0.975. PandaSet 090: 1,455 objects (54 to 145 per output, median 102), 677 >= 0.2 (25 to 64, median 46); 1,152 cars, 205 trucks, 44 pedestrians, 30 buses, 8 trailers, 7 bicycles, 5 traffic cones, 3 motorcycles, 1 barrier; highest score 0.977. Both are far from the degenerate case (a reference median below 2 per frame).

### 6.1 JPEG sensitivity (the deployment pass sends JPEG; VERIFIED chip-free)

The reference on JPEG-decoded pixels against the reference on lossless pixels (A = lossless; both with the model `ref_time`). Band ge0.2, class aware, the model card's rule at 0.5 m; 15 outputs each; "strict" cuts both lists at 0.2 before matching.

| bag | variant | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | objects A / B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | jpeg q100 | 0.9965 / 0.9965 | 0.9988 / 0.9988 | 0.9756 / 0.9801 | 0.0327 / 0.4937 | 0.137 / 0.494 | 0.112 | 0.137 | 0.9946 | 1533 / 1517 |
| 019 | **jpeg q95** | **0.9860 / 0.9884** | 0.9965 / 0.9977 | 0.9628 / 0.9606 | 0.0454 / 0.6203 | 0.218 / 0.446 | 0.150 | 0.173 | 0.9972 | 1533 / 1502 |
| 019 | jpeg q90 | 0.9802 / 0.9821 | 0.9907 / 0.9952 | 0.9372 / 0.9618 | 0.0750 / 0.6867 | 0.283 / 0.499 | 0.247 | 0.335 | 0.9942 | 1533 / 1477 |
| 090 | jpeg q100 | 0.9985 / 1.0000 | 0.9985 / 1.0000 | 0.9527 / 0.9743 | 0.0362 / 0.5314 | 0.172 / 0.441 | 0.069 | 0.078 | 0.9935 | 1455 / 1446 |
| 090 | **jpeg q95** | **0.9970 / 0.9970** | 0.9985 / 0.9985 | 0.9409 / 0.9593 | 0.0543 / 0.1654 | 0.209 / 0.448 | 0.087 | 0.115 | 0.9949 | 1455 / 1450 |
| 090 | jpeg q90 | 0.9897 / 0.9925 | 0.9985 / 1.0000 | 0.9350 / 0.9548 | 0.0763 / 0.5379 | 0.246 / 0.491 | 0.100 | 0.142 | 0.9873 | 1455 / 1458 |

Band ge0.5 (the confident objects, 322 in 019 and 258 in 090): q95 recall 0.9969 / precision 0.9937 (019) and 0.9961 / 0.9962 (090) at 0.5 m; q90 and q100 reach 1.0 on 090 and 0.9907 / 0.9937 and 1.0 on 019. Reading (INFERENCE where tagged):

* JPEG q95 costs about 0.3 to 1.4 % of the matches at 0.5 m (recall 0.986 and 0.997) and about 4 to 6 % when both lists are cut at 0.2 first (strict 0.94 to 0.96): the objects that change are the ones near the threshold, and a few scores move a lot (max score error 0.17 to 0.62, p95 0.045 to 0.054). The class of matched pairs stays 0.995 to 0.997. q90 costs more than q95 (recall 0.980 and 0.990, strict 0.937 and 0.935) and q100 still costs 0.2 to 0.4 %.
* **This is milder than the first sample of the design** (4 frames of 019: recall 0.944, precision 0.962 at 0.5 m, `bevformer-design.md` 4.1). Not explained: that sample used other inputs (`ref_time` at the key frame's stamp + 0.06 s, the geometry of the old camera bag) and four frames; this run is 15 outputs of two bags with the node's real calibration. The criterion text should use the 15-output numbers.
* The effect is not larger at later outputs than at output 0 (019: output 0 0.960 / 0.960 with 25 objects in the band, one miss; outputs 1 and later 0.987 / 0.988; 090: 1.000 / 1.000 and 0.997 / 0.995). By index the lowest recall is 0.95 (q95, 019, output 6), 0.94 (q90) and 0.98 (090 q95), and it does not fall with the index (`jpeg_sensitivity.md`): the recurrent history does not make a JPEG difference grow over 15 outputs in these two sequences (15 outputs are a short test of that).
* The common shift of the matched boxes is below 5 mm in dx and 4 mm in dy: JPEG changes detections, not the frame.

### 6.2 What the modelled input, `ref_time`, does to the reference (VERIFIED chip-free)

The reference with the delay of the model moved by -3 ms (0.000 s) and +7 ms (0.010 s) and with the fitted per-output `ref_time`, against the model run (A = `lossless`):

| bag | variant | recall / precision 0.5 m | strict recall / precision 0.5 m | centre err p95 / max m | yaw err p95 rad | common shift dx / dy m |
| --- | --- | --- | --- | --- | --- | --- |
| 019 | delay -3 ms | 0.9977 / 1.0000 | 0.9884 / 0.9884 | 0.059 / 0.367 | 0.023 | -0.001 / +0.024 |
| 019 | delay +7 ms | 0.9837 / 0.9861 | 0.9698 / 0.9630 | 0.136 / 0.498 | 0.066 | +0.003 / -0.053 |
| 019 | fitted per output | 0.9953 / 0.9954 | 0.9884 / 0.9838 | 0.096 / 0.421 | 0.030 | 0.000 / -0.012 |
| 090 | delay -3 ms | 0.9970 / 0.9985 | 0.9823 / 0.9837 | 0.081 / 0.363 | 0.022 | -0.002 / +0.030 |
| 090 | delay +7 ms | 0.9970 / 0.9897 | 0.9705 / 0.9648 | 0.172 / 0.485 | 0.044 | +0.005 / -0.072 |
| 090 | fitted per output | 0.9985 / 0.9985 | 0.9911 / 0.9853 | 0.079 / 0.411 | 0.017 | -0.001 / +0.012 |

A `ref_time` error of 3 to 7 ms moves every box by 2 to 7 cm along the heading (dy) and costs 0.2 to 1.6 % of the matches (1 to 4 % when both lists are cut at 0.2 first): **the same order as JPEG q95**, and it cannot be removed by a better codec. It is a floor of any comparison against a baseline whose `ref_time` the tool only models; the common-shift column is what shows it. The runs of `ref_d012` (delay 0.012 s) are the same as a +9 ms variant of the default.


## 7. The floors against the TensorRT baselines

Lane A's TensorRT cells exist (`$TTAW_HOME/logs/phase3d/trt_prep/p<seq>_<fp32|fp16>_t<0.1|0.2>_r<1|2>`, written by `bevformer_trt_prep.sh`; all cells of both bags, one attempt each, no retry). `bevformer_jpeg_sensitivity.py floors` compared them with the reference runs of section 6 (output: `$TTAW_HOME/logs/phase3d/floors/floors.{json,md}` and `<seq>/<set>/compare.{json,md}`, `csv/`). **Numbers only: no criterion is proposed here.** A = the baseline of each pair, B = compared against it; `b32` / `b16` = the stock node on the reconstructed ONNX with the fp32 / fp16 engine (run 1; `r` = the repeat run 2, kind `noise`); `ref` = the fp32 CPU reference with the model `ref_time`; `reffit` = the same with the per-output `ref_time` fitted from B32 run 1 (section 2.2; B32 run 2, B16 and the JPEG pairs are the checks it did not see); `refj95` / `reffitj95` = the same on JPEG q95 pixels. Band ge0.2 (score by the object's own run), class aware, the model card's rule at 0.5 m (primary) and 1.0 m; 15 outputs of 15 paired in every row; the node threshold of the cells is 0.1 (the accuracy pass) in the first table of a bag and 0.2 (the node's default) in the second, where the reference is cut at 0.2.

#### PandaSet 019, node score threshold 0.1

| pair | kind | frames | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | common shift dx / dy m | output 0 recall / precision | outputs 1+ recall / precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b32r vs b32 | noise | 15 | 0.9954 / 0.9942 | 0.9977 / 0.9977 | 0.9803 / 0.9826 | 0.0343 / 0.8594 | 0.0348 / 0.1254 / 0.4489 | 0.0512 | 0.0715 | 0.9974 | 0.0000 / 0.0041 | 0.9583 / 0.9615 | 0.9964 / 0.9952 |
| b16r vs b16 | noise | 15 | 0.9884 / 0.9860 | 0.9965 / 0.9942 | 0.9744 / 0.9756 | 0.0371 / 0.6013 | 0.0469 / 0.1799 / 0.3727 | 0.0655 | 0.0960 | 0.9987 | 0.0000 / 0.0000 | 0.9200 / 0.9231 | 0.9904 / 0.9880 |
| ref vs b32 | cross | 15 | 0.9965 / 0.9953 | 0.9977 / 0.9977 | 0.9803 / 0.9860 | 0.0270 / 0.6492 | 0.0298 / 0.1050 / 0.4468 | 0.0350 | 0.0585 | 0.9987 | -0.0002 / 0.0076 | 0.9583 / 0.9600 | 0.9976 / 0.9964 |
| b16 vs b32 | cross | 15 | 0.9861 / 0.9884 | 0.9965 / 0.9988 | 0.9676 / 0.9721 | 0.0463 / 0.8635 | 0.0794 / 0.1898 / 0.4849 | 0.0881 | 0.1181 | 0.9986 | 0.0020 / -0.0264 | 1.0000 / 1.0000 | 0.9857 / 0.9868 |
| ref vs b16 | cross | 15 | 0.9895 / 0.9849 | 0.9977 / 0.9965 | 0.9756 / 0.9767 | 0.0333 / 0.7979 | 0.0609 / 0.1650 / 0.4384 | 0.0718 | 0.1023 | 1.0000 | -0.0023 / 0.0061 | 0.9600 / 0.9600 | 0.9904 / 0.9856 |
| refj95 vs b32 | cross | 15 | 0.9861 / 0.9872 | 0.9942 / 0.9942 | 0.9526 / 0.9559 | 0.0507 / 0.6220 | 0.0677 / 0.2332 / 0.4698 | 0.1591 | 0.1776 | 0.9986 | -0.0045 / -0.0094 | 0.9583 / 0.9600 | 0.9869 / 0.9869 |
| ref vs b32r | cross | 15 | 0.9988 / 0.9977 | 1.0000 / 0.9988 | 0.9861 / 0.9895 | 0.0262 / 0.6289 | 0.0139 / 0.1159 / 0.4184 | 0.0424 | 0.0460 | 0.9987 | 0.0000 / 0.0046 | 1.0000 / 1.0000 | 0.9988 / 0.9976 |
| reffit vs b32 | cross | 15 | 1.0000 / 0.9988 | 1.0000 / 1.0000 | 0.9954 / 0.9965 | 0.0063 / 0.1008 | 0.0080 / 0.0322 / 0.1785 | 0.0098 | 0.0147 | 1.0000 | 0.0004 / -0.0059 | 1.0000 / 1.0000 | 1.0000 / 0.9988 |
| reffit vs b32r | cross | 15 | 0.9942 / 0.9942 | 0.9988 / 0.9988 | 0.9815 / 0.9803 | 0.0356 / 0.6311 | 0.0335 / 0.1249 / 0.4835 | 0.0500 | 0.0678 | 0.9973 | -0.0004 / -0.0062 | 0.9615 / 0.9600 | 0.9952 / 0.9952 |
| reffit vs b16 | cross | 15 | 0.9907 / 0.9884 | 0.9988 / 0.9965 | 0.9756 / 0.9722 | 0.0409 / 0.7995 | 0.0754 / 0.1759 / 0.4770 | 0.0751 | 0.1172 | 0.9987 | -0.0030 / 0.0114 | 1.0000 / 1.0000 | 0.9904 / 0.9881 |
| reffitj95 vs b32 | cross | 15 | 0.9861 / 0.9883 | 0.9942 / 0.9965 | 0.9549 / 0.9650 | 0.0436 / 0.4052 | 0.0504 / 0.2189 / 0.4423 | 0.1497 | 0.1756 | 0.9986 | -0.0027 / -0.0051 | 0.9583 / 0.9600 | 0.9869 / 0.9892 |
| reffitj95 vs b32r | cross | 15 | 0.9861 / 0.9883 | 0.9942 / 0.9953 | 0.9536 / 0.9614 | 0.0583 / 0.6261 | 0.0746 / 0.2462 / 0.4453 | 0.1729 | 0.1766 | 0.9951 | -0.0020 / -0.0101 | 1.0000 / 1.0000 | 0.9857 / 0.9868 |

#### PandaSet 019, node score threshold 0.2

| pair | kind | frames | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | common shift dx / dy m | output 0 recall / precision | outputs 1+ recall / precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b32r vs b32 | noise | 15 | 0.9849 / 0.9803 | 0.9872 / 0.9838 | 0.9849 / 0.9803 | 0.0332 / 0.6418 | 0.0458 / 0.1146 / 0.4405 | 0.0645 | 0.0697 | 0.9976 | 0.0005 / -0.0090 | 1.0000 / 1.0000 | 0.9844 / 0.9797 |
| b16r vs b16 | noise | 15 | 0.9756 / 0.9848 | 0.9814 / 0.9895 | 0.9756 / 0.9836 | 0.0225 / 0.5952 | 0.0391 / 0.1398 / 0.4627 | 0.0521 | 0.0713 | 1.0000 | 0.0000 / 0.0000 | 0.9600 / 0.9600 | 0.9761 / 0.9843 |
| ref vs b32 | cross | 15 | 0.9884 / 0.9884 | 0.9884 / 0.9895 | 0.9884 / 0.9884 | 0.0208 / 0.6472 | 0.0331 / 0.1019 / 0.3730 | 0.0397 | 0.0640 | 1.0000 | -0.0001 / 0.0169 | 1.0000 / 1.0000 | 0.9880 / 0.9880 |
| b16 vs b32 | cross | 15 | 0.9767 / 0.9768 | 0.9826 / 0.9826 | 0.9767 / 0.9756 | 0.0353 / 0.5901 | 0.0578 / 0.1654 / 0.3624 | 0.0571 | 0.0985 | 0.9976 | 0.0005 / -0.0048 | 0.9600 / 0.9600 | 0.9772 / 0.9761 |
| ref vs b16 | cross | 15 | 0.9791 / 0.9802 | 0.9849 / 0.9860 | 0.9791 / 0.9802 | 0.0250 / 0.6180 | 0.0522 / 0.1504 / 0.4134 | 0.0624 | 0.1012 | 0.9976 | -0.0003 / 0.0067 | 0.9200 / 0.9200 | 0.9809 / 0.9820 |
| refj95 vs b32 | cross | 15 | 0.9593 / 0.9571 | 0.9674 / 0.9664 | 0.9593 / 0.9571 | 0.0458 / 0.6076 | 0.0682 / 0.2267 / 0.4586 | 0.1501 | 0.1829 | 1.0000 | -0.0033 / 0.0166 | 0.9600 / 0.9600 | 0.9593 / 0.9570 |
| reffit vs b32 | cross | 15 | 0.9872 / 0.9826 | 0.9872 / 0.9826 | 0.9872 / 0.9826 | 0.0298 / 0.2754 | 0.0426 / 0.1304 / 0.4920 | 0.0494 | 0.0693 | 1.0000 | -0.0001 / -0.0003 | 1.0000 / 1.0000 | 0.9868 / 0.9821 |
| reffit vs b32r | cross | 15 | 0.9757 / 0.9757 | 0.9815 / 0.9803 | 0.9757 / 0.9757 | 0.0485 / 0.6224 | 0.0498 / 0.1401 / 0.3598 | 0.0567 | 0.0898 | 0.9988 | -0.0005 / -0.0021 | 0.9600 / 0.9600 | 0.9762 / 0.9762 |
| reffitj95 vs b32 | cross | 15 | 0.9570 / 0.9603 | 0.9628 / 0.9673 | 0.9570 / 0.9614 | 0.0497 / 0.5907 | 0.0743 / 0.2345 / 0.4590 | 0.1660 | 0.1776 | 1.0000 | -0.0032 / -0.0097 | 1.0000 / 1.0000 | 0.9557 / 0.9603 |

#### PandaSet 090, node score threshold 0.1

| pair | kind | frames | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | common shift dx / dy m | output 0 recall / precision | outputs 1+ recall / precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b32r vs b32 | noise | 15 | 0.9971 / 0.9970 | 0.9985 / 0.9985 | 0.9838 / 0.9926 | 0.0152 / 0.4804 | 0.0005 / 0.1004 / 0.3155 | 0.0149 | 0.0097 | 1.0000 | -0.0000 / 0.0001 | 1.0000 / 1.0000 | 0.9969 / 0.9969 |
| b16r vs b16 | noise | 15 | 0.9926 / 0.9956 | 0.9941 / 0.9970 | 0.9661 / 0.9689 | 0.0484 / 0.8325 | 0.0625 / 0.2188 / 0.4531 | 0.0372 | 0.0697 | 0.9986 | 0.0000 / 0.0000 | 0.9375 / 1.0000 | 0.9954 / 0.9938 |
| ref vs b32 | cross | 15 | 0.9985 / 0.9985 | 1.0000 / 0.9985 | 0.9809 / 0.9852 | 0.0311 / 0.7248 | 0.0397 / 0.0956 / 0.3981 | 0.0252 | 0.0329 | 0.9972 | 0.0015 / -0.0272 | 1.0000 / 1.0000 | 0.9985 / 0.9969 |
| b16 vs b32 | cross | 15 | 0.9868 / 0.9838 | 0.9941 / 0.9911 | 0.9529 / 0.9558 | 0.0652 / 0.8617 | 0.0853 / 0.2407 / 0.4899 | 0.0504 | 0.0784 | 0.9943 | 0.0032 / -0.0363 | 1.0000 / 0.9375 | 0.9862 / 0.9861 |
| ref vs b16 | cross | 15 | 0.9926 / 0.9926 | 0.9956 / 0.9970 | 0.9676 / 0.9690 | 0.0560 / 0.5564 | 0.0711 / 0.2036 / 0.4804 | 0.0391 | 0.0610 | 0.9979 | -0.0022 / 0.0223 | 1.0000 / 1.0000 | 0.9923 / 0.9892 |
| refj95 vs b32 | cross | 15 | 0.9912 / 0.9925 | 0.9971 / 0.9970 | 0.9368 / 0.9593 | 0.0631 / 0.7224 | 0.0687 / 0.2344 / 0.4638 | 0.0859 | 0.1235 | 0.9927 | 0.0025 / -0.0173 | 1.0000 / 1.0000 | 0.9908 / 0.9922 |
| ref vs b32r | cross | 15 | 0.9985 / 0.9970 | 1.0000 / 0.9985 | 0.9837 / 0.9793 | 0.0459 / 0.7248 | 0.0572 / 0.1066 / 0.4105 | 0.0292 | 0.0400 | 0.9972 | 0.0027 / -0.0343 | 1.0000 / 1.0000 | 0.9984 / 0.9969 |
| reffit vs b32 | cross | 15 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9941 / 0.9927 | 0.0107 / 0.1280 | 0.0130 / 0.0454 / 0.1738 | 0.0107 | 0.0160 | 1.0000 | 0.0006 / -0.0092 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| reffit vs b32r | cross | 15 | 0.9970 / 0.9971 | 0.9985 / 0.9985 | 0.9896 / 0.9794 | 0.0200 / 0.1863 | 0.0229 / 0.1173 / 0.2995 | 0.0184 | 0.0261 | 1.0000 | 0.0013 / -0.0172 | 1.0000 / 1.0000 | 0.9969 / 0.9969 |
| reffit vs b16 | cross | 15 | 0.9853 / 0.9868 | 0.9926 / 0.9941 | 0.9572 / 0.9530 | 0.0650 / 0.8206 | 0.0778 / 0.2359 / 0.4600 | 0.0437 | 0.0670 | 0.9964 | -0.0045 / 0.0358 | 0.9688 / 1.0000 | 0.9861 / 0.9816 |
| reffitj95 vs b32 | cross | 15 | 0.9941 / 0.9955 | 0.9985 / 0.9970 | 0.9441 / 0.9611 | 0.0536 / 0.2205 | 0.0541 / 0.2128 / 0.4669 | 0.0791 | 0.1142 | 0.9919 | 0.0011 / -0.0043 | 1.0000 / 1.0000 | 0.9939 / 0.9938 |
| reffitj95 vs b32r | cross | 15 | 0.9926 / 0.9940 | 0.9985 / 0.9970 | 0.9436 / 0.9521 | 0.0680 / 0.3705 | 0.0716 / 0.2140 / 0.4677 | 0.0828 | 0.1211 | 0.9919 | 0.0029 / -0.0140 | 1.0000 / 1.0000 | 0.9922 / 0.9922 |

#### PandaSet 090, node score threshold 0.2

| pair | kind | frames | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | common shift dx / dy m | output 0 recall / precision | outputs 1+ recall / precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b32r vs b32 | noise | 15 | 0.9970 / 0.9970 | 0.9970 / 0.9970 | 0.9970 / 0.9970 | 0.0068 / 0.3118 | 0.0010 / 0.0616 / 0.2213 | 0.0086 | 0.0032 | 1.0000 | -0.0000 / 0.0007 | 1.0000 / 1.0000 | 0.9969 / 0.9969 |
| b16r vs b16 | noise | 15 | 0.9735 / 0.9837 | 0.9735 / 0.9851 | 0.9735 / 0.9837 | 0.0433 / 0.5508 | 0.0547 / 0.1562 / 0.3916 | 0.0347 | 0.0529 | 1.0000 | 0.0000 / 0.0469 | 0.9655 / 0.9655 | 0.9739 / 0.9845 |
| ref vs b32 | cross | 15 | 0.9822 / 0.9778 | 0.9837 / 0.9778 | 0.9822 / 0.9778 | 0.0385 / 0.7248 | 0.0593 / 0.1108 / 0.4134 | 0.0286 | 0.0410 | 1.0000 | 0.0023 / -0.0513 | 0.9655 / 0.9655 | 0.9829 / 0.9784 |
| b16 vs b32 | cross | 15 | 0.9763 / 0.9662 | 0.9777 / 0.9676 | 0.9763 / 0.9676 | 0.0504 / 0.7229 | 0.0688 / 0.1739 / 0.3075 | 0.0425 | 0.0642 | 0.9970 | 0.0011 / -0.0430 | 0.9655 / 0.9655 | 0.9767 / 0.9677 |
| ref vs b16 | cross | 15 | 0.9794 / 0.9838 | 0.9794 / 0.9838 | 0.9794 / 0.9838 | 0.0241 / 0.3316 | 0.0497 / 0.1528 / 0.4804 | 0.0224 | 0.0506 | 1.0000 | 0.0008 / -0.0118 | 1.0000 / 1.0000 | 0.9785 / 0.9830 |
| refj95 vs b32 | cross | 15 | 0.9407 / 0.9548 | 0.9451 / 0.9593 | 0.9407 / 0.9548 | 0.0666 / 0.7227 | 0.0786 / 0.2252 / 0.4590 | 0.0806 | 0.1264 | 0.9968 | 0.0012 / -0.0492 | 0.8966 / 0.9630 | 0.9426 / 0.9545 |
| reffit vs b32 | cross | 15 | 0.9896 / 0.9794 | 0.9911 / 0.9809 | 0.9896 / 0.9794 | 0.0202 / 0.1596 | 0.0246 / 0.1228 / 0.3326 | 0.0199 | 0.0256 | 1.0000 | 0.0006 / -0.0281 | 0.9655 / 0.9655 | 0.9907 / 0.9801 |
| reffit vs b32r | cross | 15 | 0.9896 / 0.9794 | 0.9911 / 0.9809 | 0.9896 / 0.9794 | 0.0193 / 0.2767 | 0.0222 / 0.1193 / 0.3568 | 0.0197 | 0.0252 | 1.0000 | 0.0008 / -0.0192 | 0.9655 / 0.9655 | 0.9907 / 0.9801 |
| reffitj95 vs b32 | cross | 15 | 0.9451 / 0.9551 | 0.9510 / 0.9581 | 0.9451 / 0.9536 | 0.0608 / 0.2422 | 0.0725 / 0.2086 / 0.4701 | 0.0757 | 0.1179 | 0.9984 | -0.0003 / -0.0213 | 0.8966 / 0.9630 | 0.9473 / 0.9532 |

**Reading of the tables (the numbers are in them; VERIFIED unless tagged).**

1. **The reference agrees with B32 as well as B32 agrees with its own repeat** at the accuracy threshold 0.1: PandaSet 019 recall / precision 0.9965 / 0.9953 (`ref vs b32`) against 0.9954 / 0.9942 (`b32r vs b32`); 090 0.9985 / 0.9985 against 0.9971 / 0.9970. Centre error p50 / p95 0.030 / 0.105 m (019) and 0.040 / 0.096 m (090). At the node's default threshold 0.2 the reference is a little farther than the repeat on 090 (0.982 / 0.978 against 0.997 / 0.997) and as close on 019 (0.988 / 0.988 against 0.985 / 0.980): the 0.2 cut turns near-threshold objects into misses.
2. **With the baseline's `ref_time` fitted the reference equals B32 to centimetres** (019: recall 1.000, precision 0.9988, centre error p50 0.008 m, p95 0.032 m, yaw p95 0.010 rad, score error p95 0.006; 090: 1.000 / 1.000, p50 0.013 m). Against B32's repeat, which the fit did not see, the same reference is back at the repeat floor (019 0.994 / 0.994, 090 0.997 / 0.997): the remaining difference is the run-to-run difference of the node's own `ref_time`, not the network.
3. **TensorRT is not bit-repeatable here**: `b32r vs b32` gives 0.995 / 0.994 (019) and 0.997 / 0.997 (090) at 0.1, with a centre error p50 of 0.035 m (019) and 0.0005 m (090) and a common shift of at most 4 mm; the objects that flip are near the threshold, and the maximum score error is 0.86 (019) and 0.48 (090) in the repeat itself. INFERENCE: the 019 repeat differs by the node's `ref_time` (a few ms), the 090 repeat does not (p50 0.5 mm), and the flips are TensorRT's own non-determinism (TF32 math and atomics); a gate on the maximum score error would fail TensorRT against itself.
4. **fp16 (B16) against fp32 (B32)**: 0.986 / 0.988 (019) and 0.987 / 0.984 (090) at 0.1, centre error p50 / p95 0.079 / 0.19 m and 0.085 / 0.24 m; the fp16 repeat against itself is at 0.988 / 0.986 and 0.993 / 0.996. The fp16 difference is of the size of the fp16 run-to-run noise; this lane did not look for a plugin defect like the one of the BEVDet fp16 note (lane A's `bevformer-baseline.md` has the tensor-level checks).
5. **The reference against B16** is 0.990 / 0.985 (019) and 0.993 / 0.993 (090) at 0.1: the fp32 reference is as close to the fp16 engine as the fp16 engine is to the fp32 one.
6. **JPEG q95 on top**: `refj95 vs b32` is 0.986 / 0.987 (019) and 0.991 / 0.993 (090) at 0.1, strict 0.953 / 0.956 and 0.937 / 0.959; at the threshold 0.2 0.959 / 0.957 (019) and 0.941 / 0.955 (090). That is the JPEG effect of section 6.1 added to the reference-to-B32 distance.
7. **Output 0** (no history) is 0.958 / 0.960 (019, 25 objects in the band: one miss) and 1.000 / 1.000 (090); outputs 1 and later 0.998 / 0.996 and 0.9985 / 0.997. The differences do not grow with the output index in these 15 outputs.
8. The median common shift of B against A is at most 5 mm in dx and 0.05 m in dy for every pair; the largest dy are at the threshold 0.2 on 090, where an output has 12 to 20 objects in the band (`ref vs b32` -0.051 m, the b16 repeat against itself +0.047 m); at 0.1 `ref vs b32` is +0.008 m (019) and -0.027 m (090), i.e. 0.7 and 2.5 ms of `ref_time` at the ego's 11 m/s. The TensorRT cells are the player's `--clock 100` (lane A's `c1000` cells were not compared here).
9. What the comparison cannot show: accuracy against labels (no labels are used), the TT backend (no TT run exists), and anything beyond 15 outputs of two sequences.


## 8. The contract check

`bevformer_contract_check.py` is the first client of a fresh server (the chip's tenant starts it; the check only sends HTTP): the wire contract of the node's request writer (design 4.3 to 4.5, 5, 8). `bevformer_contract_check.sh --rehearse` runs the same script against the REAL server application of the TT image (`tt_bevformer.server.app`: FastAPI with `extra=forbid`, the request decoding, the size limits, the error contract) with a model that needs no chip, in a container without any device (`chip_free_proof.txt` in every output: 0 devices passed, not privileged, 0 `tenstorrent` nodes visible), on host port 20012.

### 8.1 What it checks (71 checks; every line says PASS, FAIL, WARN or INFO with the number behind it)

| | |
| --- | --- |
| C0 | the node's warm-up request (black 1600x900 JPEG frames, the first frame's calibration, its own stream with `reset: true`, deadline 20 s), timed; the first real frame after it |
| C1 | `/health`, `/v1/health`, `/`: 200, status ok, model `bevformer-p150`; on the chip ETH dispatch and the 12x10 grid |
| C2 | `/info`: pinned weights repo and revision, camera order, the ten Autoware labels (bus, trailer, construction_vehicle -> TRUCK; barrier, traffic_cone -> UNKNOWN), runtime defaults (`score_threshold` 0.2, `max_num` 300, `physical_boxes` false), body size limit |
| C3 | the package's shipped synthetic sample against its stored fp32 reference: recall and precision >= 0.95 at 0.5 m, max score error <= 0.05, the expected objects at 0.2 |
| C4 | the node's own request on a PandaSet set: lossless `.npy`, `frame_id LIDAR_TOP` with THIS frame's `sensor2lidar` and raw K, `scale_intrinsics` false, `T_world_from_ego`, `ego` under the swapped names, a fresh stream, NO `timestamp_s`; the reply meets the strict reply contract (frame_id, labels, positive sizes, sorted scores, yaw = -rot + pi to 3e-4, `meta.rot`, `meta.query`, `meta.stream` `{id, fresh, use_prev_bev}`) |
| C5 | streams: fresh then continuing (use_prev_bev 0, 1, 1); two ids independent; `reset` restarts; the history changes the reply on identical pixels and pose; `timestamp_s` 100.0 fresh, +0.5 s continues, +2.5 s restarts, backwards restarts, +0.5 s continues; **without** `timestamp_s` a pose jump of 100 km does not restart (the node never resets); a fifth id evicts the least recently used one |
| C6 | the 400 contract: unknown parameter, `score_threshold` 1.5, `max_num` 0 and 9001, a string for a boolean, an unknown ego key, an ego vector of the wrong length, five cameras, a duplicated and an unknown camera, no calibration, `calibration.frame_id` map, a malformed `T_world_from_ego`, bad base64, an undecodable image, a point cloud; a calibration beyond the SCA capacity (fx = fy = 150 on the node's calibration: VERIFIED to overflow with the package's code); the second bag's calibrations accepted |
| C7 | the 422 contract: unknown top-level, image and stream fields, wrong types, `output_format` xml, an image format bmp, `reset` that is no boolean, a malformed body; 405 and 404 |
| C8 | transports: PNG level 1 and `.npy` give identical replies; JPEG q95 against `.npy` on this server (the card's rule, reported); there is no unread-rows option (BEVFormer reads every pixel) |
| C9 | `calibration.scale_intrinsics`: true and false identical at 1600x900; at half resolution with K halved true recovers the geometry, false (the node's quirk: a raw K for a resized image) is refused by the SCA check |
| C10 | `frame_id base_link` with `T_ref_from_lidar` against `LIDAR_TOP`: the same cameras give the same reply; `base_link` without `T_ref_from_lidar` (the virtual nuScenes LIDAR_TOP) differs |
| C11 | the ego fields: the pose and the dynamics change the reply of frame 1; the natural names change it differently |
| C12 | idle round trips (n >= 30 JPEG q95 requests in order, a new calibration every frame), p50 / p95 / p99 / max of the round trip and of `timing_ms`; the deadline rule of design 8.1 (idle p99 <= 280 ms keeps `tt.request_timeout_ms` at 400); the same frame twice (geometry cache hit); the first real frame within 1.5 x the idle median |

### 8.2 Rehearsal results (VERIFIED)

* **Stub model** (the package's own `StubModel` plus the stream table of the real server emulated, `--model stub`; lane-B bags 019 and 090): `$TTAW_HOME/logs/phase3d/laneC/contract_stub_bags`: **0 FAIL, 7 WARN of 71**. The warnings are the ones a stub must give (device, the sample's numerics twice, the history effect, ego and pose effects, the scale flag at half resolution): the stub's boxes depend on the pixels and the calibration only. The wire contract (C1, C2, C5 to C7, C10) is the real application's.
* **fp32 CPU reference behind the real application** (`--model reference`: the package's `BEVFormerReference` with per-stream history, the real host code and the real SCA capacity check; about 10.8 s per request): `$TTAW_HOME/logs/phase3d/laneC/contract_reference`: **61 PASS, 1 WARN (the device), 1 FAIL**. The FAIL is the finding of section 3: **the three frames of the second bag (PandaSet 090) get HTTP 400 `calibration not supported`**. All numerical checks pass: the sample against its stored reference gives recall = precision = 1.000 with zero score and centre error (so the reference server is the package's reference, and the stand-in is faithful); the node's request is accepted and its reply meets the strict contract; the history acts (frame 1 differs from frame 0: 26 against 41 detections); `timestamp_s` and the pose jump behave as designed; five ids evict the first; `.npy` and PNG replies are identical, JPEG q95 against `.npy` on one frame gives recall 0.917 and precision 0.957 in the band >= 0.2 (24 against 23 boxes; one frame, not a statistic); the same cameras in `base_link` with `T_ref_from_lidar` give the identical reply (0.00000 m, 0.00000 score); the dynamics and the pose change the reply (frame 1 against the node's own request: recall 0.80 / precision 0.74 without ego, 0.63 / 0.68 at a static pose) and the natural-name ego differs from the swapped-name ego (recall 0.78, precision 0.61), so design D2's swapped names matter; a calibration with a wide field of view and K at half resolution without scaling are refused by the capacity check. Round trip p50 10.85 s (server `model_call` 10.79 s, decode 54 ms): CPU time, not a prediction for the chip.
* **Negative controls** (`bevformer_contract_server.py --mutate`, the stub model, 4 idle requests): each deliberate defect makes the check FAIL, on the check that should catch it:

| defect | caught by |
| --- | --- |
| `nohistory` (every request starts a fresh history) | C5 x3: the three-request sequence, the timestamp sequence, the 100 km pose jump |
| `noreset` (`reset: true` ignored) | C5 reset |
| `noevict` (no LRU eviction) | C5 five ids |
| `nogap` (a timestamp gap does not restart) | C5 timestamp sequence |
| `labels` (Autoware labels reversed) | C3 and C4 reply contract |
| `wrongmodel` (model name `bevformer-p151`) | C3 and C4 |
| `sortscore` (detections in ascending score order) | C3 and C4 |
| `frameid` (frame_id `base_link`) | C3 and C4 |

  (`nocapacity` exists for the reference model: the capacity check is skipped; it was not run because it needs the 25-minute reference rehearsal; the capacity probe itself was run with the package's functions on the node's calibration (section 3 and the C6 line of the reference run).)

Two defects of the BEVDet check's client, found by the first reference rehearsal and fixed in the BEVFormer check without touching the BEVDet file: the keep-alive connection keeps the socket timeout of its first call (the 5 s health poll), which breaks a model that needs 10 s (`Client` subclass with a per-call timeout); and a warm-up deadline written as a socket timeout.

### 8.3 What the real server application does that the check had to be written around (VERIFIED by reading the code of the image)

* `/info` carries no stream table and no knobs: `ServerSpec.info_extra` is unset in `tt_bevformer.server.app`, so the 4-id table, the eviction rule, the 2 s gap and **the serve profile (`fast` or `accurate`) cannot be read over HTTP**. The stream behaviour is checked behaviourally (C5); the profile must be recorded by the harness from the serve command and the boot log.
* pydantic reads `"yes"`, `"no"`, `"on"`, `"off"` as booleans: `stream.reset: "yes"` is accepted (200), only a string such as `"perhaps"` is a 422.
* The reply carries the Autoware label in `label` (not the network class) and the raw angle and decoder query in `meta`; there is no `twist` or `autoware_label` field (those are BEVDet's).
* The SCA capacity refusal is raised by the model, not the app: a stub does not refuse; the reference stand-in reproduces it with the package's own function.

### 8.4 What only the chip can prove

* Dispatch ETH, the 12x10 grid and the pinned weights revision as the real device reports them (C1, C2: WARN off the chip).
* The numerical gates of the chip: C3 against the stored reference with bf16 activations (`fast`) or fp32 weights (`accurate`), the JPEG effect on the served numerics (C8), and every comparison of section 7 for the TT backend.
* The timing: warm-up and first-request time (the card says about 6 s for the first request of a boot), idle and loaded round trips and the deadline rule (C12), the geometry cost of a calibration the server has not seen (every frame of the node's request is one). The reference stand-in costs 10.8 s per request on 16 CPU threads; the card's `fast` profile is 49 ms per frame on the device.
* `/health` `starting`, the 503 while the model loads and the 500 on a device failure.
* That the device-resident history (bf16, ping-pong state banks) behaves like the host emulation of the stream table: the reference proves the semantics of `StreamBanks.select` read from the package source; the chip proves the bank switch.
* Which serve profile runs (not visible in `/info`).


## 9. What was not touched

Nothing of the Tenstorrent side was started or touched: no TT server container, no `tt-smi`, no `/dev/tenstorrent`, port 20000 untouched; the rehearsal servers listened on 20012 in containers without a device and were removed (`docker ps -a` shows no container of this lane). The owner's `ttaw-aw-viz` and `tt-model-diffusion-planner-p150-default` containers and the other lanes' containers were not touched. `$TTAW_HOME/aw_ws` and everything under `aw_ws_tt` were not modified; `scripts/tt/install_tt_tooling.sh`, `scripts/env.sh` and `scripts/tt/ttserve.sh` are unchanged.

Pinned files of the BEVDet measurement session. The sha256 of every one of them was recorded at the start of this lane (`$TTAW_HOME/tmp/p3d/laneC/pinned_sha256_start.txt`) and compared at the end (`pinned_sha256_now.txt`): **22 of the 27 are identical, among them `compare_detections.py`, `ref_bevdet_cpu.py`, `bevdet_contract_check.{py,sh}`, `bevdet_contract_server.py`, `bevdet_compare.sh`, `p3c_common.sh`, `p3_common.sh`, `sim_common.sh`, `run.sh`, `env.sh`, `ttserve.sh` and `0004-bevdet-tt-backend.patch`.** Five differ: `phase3c_matrix.sh`, `phase3c_pins.sh`, `test_phase3c_report.py`, `docs/phase3/bevdet-criteria.md` and `docs/phase3/bevdet-backend.md`. They were modified between 16:23 and 16:57 KST by the lead's own work on the BEVDet session (their working-tree content equals commit `2a728cf` of 17:02 KST, "pre-registration REVISION 3"); no script of this lane writes to any of them. Everything this lane writes is in the new files of section 0 and in `$TTAW_HOME/{logs/phase3d,tmp/p3d}`. Disk added: about 1.7 GB (the request-material cache 1.3 GB, the run outputs and logs under 0.4 GB), well under 40 GB.

Heavy work: no heavy step ran while `$TTAW_HOME/tmp/HOLD_HEAVY` existed (the file was present from the start of the lane until 08:25 UTC; the heavy queue, `$TTAW_HOME/tmp/p3d/laneC/heavy_chain.sh` and `chain3.sh`, polled it every 120 s before every step). Light work (reading, python tests, the request-path runs of seconds, the contract check against the stub) ran during the hold.


## 10. Commands and interfaces for the matrix harness

Environment: `source scripts/env.sh` once per shell (real rootless Docker), `TTAW_HOME=/home/deepgadget/ttaw-phase0`.

**Reference run of one bag** (heavy: 10.5 s per frame on 16 threads; waits for `$TTAW_HOME/tmp/HOLD_HEAVY` when started through `bevformer_jpeg_sensitivity.py`)

```
python3 scripts/autoware/bevformer_jpeg_sensitivity.py run --out $TTAW_HOME/logs/phase3d/ref --seqs 019 090 --qualities 90 95 100 [--latency-variants] [--fit-ref-times-dir $TTAW_HOME/logs/phase3d/ref_times] [--threads 16] [--bag-template pandaset_%s_bevformer]
#   -> $TTAW_HOME/logs/phase3d/ref/<seq>/<variant>/{detections_run.json, s0.2/detections_run.json, detections_ext.json, ref_run_info.json, console.txt}
#      variants: lossless, lossless_r2, jpeg_q<Q>, lossless_lat0000, lossless_lat0100 (the delay moved by -3 / +7 ms), lossless_fit, jpeg_q95_fit (the fitted per-output ref_times)
python3 scripts/autoware/bevformer_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3d/ref      # -> jpeg_sensitivity.{json,md} (variants against lossless)
```

or one run by hand (section 2); with the node parameter `ref_time_source=front_stamp` add `--ref-time-source front_stamp` (no `--ref-latency-s`, no `--ref-times`: section 12). `--transport jpeg:95` is the deployment pass's pixels; `--ref-latency-s` the delay of the `ref_time` model (default 0.003 s after the first message of the next set), `--ref-times FILE` per-output `ref_time` values (the TT node's own log, or the fit below).

**Request material of a bag** (what the node sends, for adapter tests and the contract check; no torch, seconds):

```
docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v $BAG:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v $OUT:/ttaw_out tt-model/bevformer-p150:1d6a797b9128 \
    /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out --export-frames --transport lossless|jpeg:95 [--max-frames N]
```

Other modes of the same script (all seconds, no weights): `--verify-dump DIR [--ref-latency-s 0.028]` (port against a node dump; 0.028 is the old camera bag's delay), `--sca-capacity [--lidar-z Z] [--ref-latency-s S] [--ref-times FILE] [--sets all]` (the SCA check of section 3), `--fit-ref-time RUN_DIR --ref-run REF_DIR --out DIR [--fit-window 0.05 0.05]` (the node's `ref_time` per output estimated from a TensorRT or TT run's boxes; section 2.2), `--no-network` (the request path and the fed numbers up to the network input).

**Comparison** (Autoware container without GPU; reads rosbag2 replay outputs, run-file directories and recorder directories):

```
scripts/autoware/bevformer_compare.sh --out $OUT --run b32=$TRT/p019_fp32_t0.1_r1 --run tt=$TT_OUT --run ref=$TTAW_HOME/logs/phase3d/ref/019/lossless --pair tt:b32:cross --pair ref:b32:cross
#   -> compare.json (comparisons[i].bevformer: per-output rows, output_0 / outputs_1_and_later, common_displacement, velocity_error_mps, verdicts), compare.md, csv/
python3 scripts/autoware/bevformer_jpeg_sensitivity.py floors --trt-root $TTAW_HOME/logs/phase3d/trt_prep --ref-root $TTAW_HOME/logs/phase3d/ref --out $TTAW_HOME/logs/phase3d/floors
#   -> the section 7 table for every sequence and both thresholds (needs lane A's cells p<seq>_<fp32|fp16>_t<0.1|0.2>_r<1|2>)
```

A pair is `B:A[:KIND]`, A the baseline. Use the labels `b32` (the gating baseline), `b32r` (its repeat, kind `noise`). A TT run and a TensorRT run are paired by equal header stamp (the front image stamp: the node copies it in both backends); `--expect-frames 15 --frame-step 5` are set by the script. On the host without ROS, `python3 scripts/autoware/compare_bevformer.py --run LABEL=DIR ...` reads run-file and recorder directories (the recorder's `cls_prob` is read as the score).

**Contract check** (the first client of a fresh server; the chip's tenant starts the server, this script only sends HTTP):

```
scripts/autoware/bevformer_contract_check.sh --first [--url http://127.0.0.1:20000] [--bag $TTAW_HOME/data/bags/pandaset_019_bevformer] [--bag2 .../pandaset_090_bevformer] [--out DIR]
#   -> contract.json / contract.txt / step1_console.txt; exit 0 when no FAIL
scripts/autoware/bevformer_contract_check.sh --rehearse --model stub|reference [--mutate nohistory,noreset,noevict,nogap,labels,wrongmodel,sortscore,frameid,nocapacity] [--port 20012]
#   chip-free: the real server app in a container with no device (port 20012); --model reference is heavy and waits for HOLD_HEAVY
```

Which serve profile runs (`fast` or `accurate`) cannot be read over HTTP: the app's `/info` does not carry the knobs (section 8.3); the harness must record it from the serve command and the boot log.

**Interfaces the matrix harness can rely on**

* Run-file format `ttaw-detections-run/1` (`compare_detections.py write_run_file`): frames keyed by the FRONT camera stamp in ns, `frame_id` `LIDAR_TOP`, objects with the node's message fields (`score` = `cls_prob` = classification probability, `lin` = (vx, vy, 0), `has_twist` false).
* `ref_run_info.json`: `frames[]` per output with `ref_time_s`, `use_prev_bev`, `can_bus_step`, `lidar2img_sum`, `request_can_bus_vs_node_max_abs`, `quat_w`, `silent_identity_cameras`, `wall_s`, `cpu_s`; `weights_sha256`, `ref_latency_s`, `torch`, `device_nodes_visible` (must be `[]`).
* `frames.json` of the export (`ttaw-bevformer-frames/1`): per frame `calibration`, `stream.T_world_from_ego`, `ego`, `can_bus_node`, images by file name. A TT adapter test can send exactly these requests.
* compare.json: `comparisons[i].bevformer.verdicts.{frame_id_is_LIDAR_TOP, existence_probability_zero_everywhere, has_twist_false_everywhere}` are the format checks of the BEVFormer messages; `.complete` is true only when all 15 outputs are paired.

## 11. Review corrections (wave 2)

Four independent reviewers read the wave-1 files of this page. Each claim was re-checked first; what changed:

* `bevformer_jpeg_sensitivity.py`, module docstring (scripts-measure W1, reference-bag-contract W1, both confirmed): it said the `--latency-variants` move the `ref_time` delay "by -4.5 ms and +5.5 ms". The code (`LATENCIES`) and section 6 of this page were right: 0.000 s and 0.010 s, that is -3 ms and +7 ms from the default 0.003 s. The docstring now says so, and adds the range actually fitted (VERIFIED from `ref_times/<seq>/ref_times.json`: 0.5 to 12 ms on bag 019, -1.5 to 6 ms on bag 090, that is -4.5 to +9 ms from the default); the two test points are asymmetric because a delivery slower than modelled is likelier than a faster one. No number of section 6 changes.
* `test_compare_bevformer.py` (scripts-measure W5, confirmed for a Python without numpy; `python3` of this host has numpy in the user site, `python3 -I` does not): the numpy-dependent imports are optional and the three tests that need them are reported SKIP instead of stopping the run. With numpy: 17 tests, 0 failed (VERIFIED, also through `compare_bevformer.py --selftest`); `python3 -I`: 17 tests, 0 failed, 3 SKIPPED. The sentence about the tests in section 5 is corrected accordingly.
* Statements of the reviewers that confirm this page (REPORTED by them, not re-run in wave 2; no change): bag sha256 and sizes, the reference object counts, the 136 checks of the bag checker, the contract-check rehearsals and negative controls, the SCA capacity numbers, the JPEG sensitivity numbers, the floors table, the identity of the five older bag tracks.

## 12. Addendum (wave 2): reference with ref_time = front stamp

Written 2026-11-22 (task ref-front of wave 2). **Nothing here touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`** (every container ran without `--device`; the runs print `device_nodes_visible: []`; no TT server was started, port 20000 untouched, no container of the owner touched). `aw_ws` and `aw_ws_tt` were not modified. Tags: **VERIFIED** = seen in command output in this task (including numbers read from the files of the other wave 2 tasks), **REPORTED** = read in a document, **INFERENCE** = derived, not measured.

Why: decision L3 of `bevformer-decisions.md` runs both backends of the gated cells with the node parameter `ref_time_source=front_stamp` (patch 0005). Under the stock `now` the reference had to MODEL the node's `ref_time` (section 2.2), and the model error (3 to 5 ms) was the floor of every reference-against-baseline comparison (section 6.2). With `front_stamp` the node's `ref_time` is a value in the bag, so the reference can compute it and nothing has to be modelled.

### 12.1 What was added to `ref_bevformer_cpu.py`

* **`--ref-time-source {node-model,front_stamp}`**, default `node-model`. It acts in a run, in `--export-frames` and in `--sca-capacity`.
  * `node-model` is the behaviour of waves 1 and 2 so far (a model of the stock `now()`; `--ref-latency-s`, `--ref-times`).
  * `front_stamp` mirrors patch 0005 line for line (read in the patch and in the stock node, `bevformer_node.cpp`): `rclcpp::Time ref_time = ref_time_front_stamp_ ? rclcpp::Time(msg_f_img->header.stamp) : this->now();`. `msg_f_img` is the second argument of the callback, bound to `~/input/topic_img_f`, which the launch file remaps to the CAM_FRONT image (read in `bevformer.launch.xml`; the same stamp is the output header stamp and the run-file frame key). The output k therefore has `ref_time` = the header stamp of the CAM_FRONT image of key frame k, **in exact integer nanoseconds**. The node then does `canTransform` / `lookupTransform("world", "base_link", ref_time)` for the ego pose (can_bus, `T_world_from_ego`), and `calculateSensor2LidarTransformsFromTF` looks up the same transform at each camera's own stamp (CAM_FRONT at `ref_time` itself, so the front camera does not move relative to LIDAR_TOP; the other cameras are stamped -50.1 ms (CAM_BACK) to +31.3 ms (CAM_BACK_RIGHT) from it, the same offsets in every key frame of both bags, VERIFIED from the bag headers) and composes `sensor2lidar` with the static `base_link <- CAM_*` and `base_link <- LIDAR_TOP`. The reference uses the arithmetic that sections 2 and 2.1 already verified; only the time argument changed.
  * The lookups use integer nanoseconds (`NodeHost.pose_at_ns`): `rclcpp::Time` gives tf2 integer nanoseconds, while a float64 of seconds holds a 1.56e9 s stamp only to 0.24 us (a rounding of up to 0.12 us, about 1 um of ego motion at 11 m/s; measured 1.1e-6 m, section 12.2). The `node-model` path keeps its float-second round trip on purpose: its output is the base of the wave 1 floors and stays byte-identical (below).
  * Nothing is modelled under `front_stamp`: `--ref-latency-s` and `--ref-times` are an error with it (not silently ignored), and `--fit-ref-time` (which estimates a modelled `ref_time`) is refused. With `--sets all` the last key frame uses its own front stamp (no extrapolation; the TF of both bags reaches it; the node never publishes that set).
  * Output fields only in `front_stamp` runs: `ref_time_ns` (exact) per frame in `ref_run_info.json` and `frames.json`, `ref_time_source` in the run info and the run file's meta, `ref_latency_s: null`. `ref_time_s` stays (rounded to 0.1 ms in the run info, as before). A `node-model` run has exactly the keys and values it had.
* **`--verify-dump` reads the parity dump of patch 0005** (`tt.parity_dump_dir`, files `frame_NNNN.json`) next to the older `f<nnn>.json` format. With `--ref-time-source front_stamp` the dump's `ref_time` is NOT taken: it is computed here and compared with the node's front stamp (0 ns allowed), so `ref_time`, the ego pose at it, `sensor2lidar` and the can_bus are tested end to end against the real node.
* `--selftest`: 28 checks before, **42 now (14 new, all ok)**: front stamp in exact nanoseconds, the pose at that stamp, CAM_FRONT sees no ego motion, a camera 40 ms earlier sits behind by that motion, a refused `ref_time_s`, an unknown source, a front stamp outside the TF (the node publishes nothing), `pose_at_ns` exact at a 1.56e9 s stamp (error 0 m, the float path 6.8e-7 m), and the option rules. `test_compare_bevformer.py` (which runs the selftest): 17 tests, 0 failed.

### 12.2 The default is unchanged, and the new mode agrees with the real node (VERIFIED)

**Byte identity of the default** (the script of git HEAD against the edited one, the same container, `--stream-id fixed`, bag 019; scratch `$TTAW_HOME/tmp/p3d/ref_front/byteid/`):

| mode (default source) | result |
| --- | --- |
| `--no-network --transport jpeg:95` | `ref_run_info.json` equal in every key and value except `total_wall_s` |
| `--export-frames --max-frames 2 --ref-latency-s 0.007` | `frames.json` byte-identical (14,331 bytes) and the 12 `.npy` files byte-identical |
| network run, 2 frames, 16 threads | frames and objects of `detections_run.json` and of `s0.2/` identical, `detections_ext.json` byte-identical (57,817 bytes), `ref_run_info.json` rows equal; `detections_run.json` differs only in the wall and CPU seconds of its meta |
| `--sca-capacity` (default source) | 019 largest camera 6,002 of 6,144 cells, margin 2.3 %, 0 refused; 090 6,258 (-1.9 %), 14 refused: the numbers of section 3 |

**The new mode against the real patched node.** The parity dumps of two plumbing runs of the other tasks, made by the patched node with `ref_time_source: front_stamp` (their `tt_parity.param.yaml` says so) on the two bags with a stub server: `logs/phase3d/plumbing/20261122T094210Z_front019/tt_parity_parity` and `.../20261122T094009Z_front090/tt_parity_parity` (15 frames each). `ref_bevformer_cpu.py --verify-dump DIR --ref-time-source front_stamp` (TT image, output `$TTAW_HOME/tmp/p3d/ref_front/verify_dump/`):

| quantity | 019 worst | 090 worst | tolerance |
| --- | --- | --- | --- |
| `ref_time` computed here minus the node's front stamp | 0 ns | 0 ns | 0 ns |
| node's own `ref_time_s` minus that stamp | 0 s | 0 s | 1e-6 s |
| ego position at `ref_time` | **0** m (identical doubles) | **0** m | 1e-5 |
| ego quaternion | 5.2e-11 | 2.2e-12 | 1e-7 |
| `sensor2lidar` rotation / translation | 3.0e-8 / 5.8e-8 m | 3.0e-8 / 5.8e-8 m | 1e-6 / 1e-4 |
| initial can_bus (18 slots) | 1.5e-5 | 4.8e-7 | 1e-3 |
| `lidar2img` from the package's formula, relative | 6.7e-6 | 4.1e-7 | 1e-5 |
| the six camera stamps of the n-th-image pairing | 15 of 15 | 15 of 15 | all |

Both end `verify-dump: PASS`. A control: the same 019 dump through the `node-model` arithmetic (the dump's float `ref_time_s` as the time) gives an ego position difference of 1.1e-6 m and a `lidar2img` difference of 2.6e-5, over its tolerance (`EXCEEDED`): the exact-nanosecond path is the one that equals the node. The dump carries K as doubles and the reference rounds K to float32 as the stock node's design does (section 2): the largest difference is 5.6e-5 px on fx near 1,000, 6e-8 relative (INFERENCE: negligible; it exists in both modes).

**What `front_stamp` changes in the fed numbers** (no network, `ref_run_info.json` of both modes): the modelled `now()` was 0.5027 to 0.5033 s (019, mean 0.5030) and 0.5028 to 0.5032 s (090) after the front stamp. `--sca-capacity` with `front_stamp`: 019 largest camera **5,686** of 6,144 cells (margin 7.5 %), 090 **5,684** (7.5 %), 0 of 15 sets refused on both (decision L3's 7.5 % margin). Silent identity camera poses: 0 in all 30 frames; the largest can_bus difference between the package's request path and the node's vector 1.3e-5 (019) and 1.6e-5 (090); quaternion w 0.417 to 0.450 and 0.984 to 0.986 (positive).

### 12.3 The runs

`$TTAW_HOME/logs/phase3d/ref_front/<seq>/<variant>/` (new directory; `logs/phase3d/ref/` was not touched). One container per run, 16 threads (`OMP_NUM_THREADS=16`, `--threads 16`), no device, one run at a time, decode threshold 0.1, one stream id per bag (`ttaw-ref-front-<seq>`), image `tt-model/bevformer-p150:1d6a797b9128`, weights sha256 `51ba3128...c95d7` in every run info:

```
docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=16 -e TTAW_IMAGE_TAG=tt-model/bevformer-p150:1d6a797b9128 \
    -v $TTAW_HOME/data/bags/pandaset_<seq>_bevformer:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v ~/.cache/huggingface/hub:/ttaw_hf:ro -v $OUT:/ttaw_out \
    tt-model/bevformer-p150:1d6a797b9128 /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --out /ttaw_out --transport lossless|jpeg:95|jpeg:90 --threads 16 \
    --label <variant> --ref-time-source front_stamp --decode-threshold 0.1 --stream-id ttaw-ref-front-<seq>
```

| bag | variant | pixels | objects (>= 0.2) | wall s | CPU s |
| --- | --- | --- | --- | --- | --- |
| 019 | `lossless` | as in the bag | 1,550 (857) | 151.3 | 1,954 |
| 019 | `lossless_r2` | as in the bag (repeat) | 1,550 (857) | 149.9 | 1,937 |
| 019 | `jpeg_q95` | JPEG q95 through PIL | 1,522 (846) | 156.4 | 1,985 |
| 019 | `jpeg_q90` | JPEG q90 | 1,485 (845) | 146.1 | 1,893 |
| 090 | `lossless` | as in the bag | 1,513 (702) | 155.6 | 1,983 |
| 090 | `lossless_r2` | as in the bag (repeat) | 1,513 (702) | 156.5 | 1,991 |
| 090 | `jpeg_q95` | JPEG q95 | 1,493 (699) | 156.8 | 1,992 |
| 090 | `jpeg_q90` | JPEG q90 | 1,503 (706) | 151.3 | 1,940 |

15 frames each (the 15 outputs of the node), 8 of 8 runs rc 0, 146 to 157 s per run. The run directories hold `detections_run.json`, `s0.2/detections_run.json`, `detections_ext.json`, `ref_run_info.json`, `console.txt`. The first run (019 `lossless`) started before the last edits of the `--verify-dump` code and docstring of the script; the run path did not change, and the final script (sha256 `53ac1ff7...f12b94`) reproduces its first two frames exactly (VERIFIED, `$TTAW_HOME/tmp/p3d/ref_front/final2`). The driver script is a scratch file (`$TTAW_HOME/tmp/p3d/ref_front/runs.sh`), not in git.

### 12.4 Determinism (VERIFIED)

`lossless` and `lossless_r2` of each bag (two containers, same command, 16 threads) are **bit-identical**:

| | 019 | 090 |
| --- | --- | --- |
| frames of `detections_run.json` (every field of every object, parsed) | equal, 1,550 objects | equal, 1,513 objects |
| `detections_ext.json` (the network floats of every object), sha256 | equal, `3bffeb95...6c19bf` | equal, `a6b8acff...82d5a0` |
| `s0.2/` frames | equal | equal |
| the fed numbers per frame (`ref_time_ns`, can_bus step, `lidar2img_sum`, ...) | equal | equal |
| `compare_bevformer.py`, `reffs_r2` against `reffs` | recall = precision = 1.0000, every error 0.0000 | same |

The wave 1 reference was bit-repeatable too (section 6). What is new is that no input is modelled any more: `ref_time` is a value read from the bag, so the run needs no fit and reads no baseline output.

### 12.5 Sanity: the reference against the fp32 TensorRT cells with `front_stamp` (VERIFIED)

The cells were made by the task trt-front, `$TTAW_HOME/logs/phase3d/trt_front/p<seq>_fs_fp32_r<n>` (patched node, backend `tensorrt`, fp32 engine, `ref_time_source=front_stamp`, rate 0.5, score threshold 0.1; `matrix.log` shows each cell with `exit 0; accepted a1 ... retries 0`). They were complete when this task's runs ended (the background poll of this task saw the r1 cell of both bags at 20:41 KST, so no waiting was needed); the cells used are r1, r2 and r3 of both bags, each with its `exit 0` line in `matrix.log` when the comparison ran (about 20:46 KST; the 090 comparison was first run with r1 and r2 and rerun with r3 as soon as that cell had finished: same numbers). Compared with `bevformer_compare.sh` (Autoware container without GPU; A = the TensorRT cell, B = the reference; band ge0.2 class aware, card rule at 0.5 m; output `$TTAW_HOME/logs/phase3d/ref_front/compare/{019,090}/compare.{json,md}`, 15 outputs of 15 paired in every row):

| bag | pair | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p50 / p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | common shift dx / dy m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | `reffs` vs `b32fs_r1` | **1.0000 / 1.0000** | 1.0000 / 1.0000 | 0.9942 / 1.0000 | 0.0046 / 0.1238 | 0.0026 / 0.0137 / 0.1042 | 0.0075 | 0.0103 | 1.0000 | 0.0002 / -0.0001 |
| 019 | `reffs` vs `b32fs_r2`, `b32fs_r3` | the same numbers as r1 | | | | | | | | |
| 090 | `reffs` vs `b32fs_r1` | **1.0000 / 1.0000** | 1.0000 / 1.0000 | 0.9986 / 0.9957 | 0.0034 / 0.1463 | 0.0020 / 0.0114 / 0.1267 | 0.0026 | 0.0038 | 0.9987 | 0.0001 / 0.0000 |
| 090 | `reffs` vs `b32fs_r2`, `b32fs_r3` | the same numbers as r1 | | | | | | | | |

(`reffs` = `ref_front/<seq>/lossless`; `b32fs_rN` = the fp32 `front_stamp` cell, repeat N.) Objects: 019 reference 1,550 against 1,548 of the cell, 090 1,513 against 1,512.

**Against what wave 1 expected** (section 7, stock timing, 0.1 threshold, band ge0.2, 0.5 m):

| bag | `ref` vs `b32` (model `ref_time`, stock `now` cells) | `reffit` vs `b32` (`ref_time` fitted to that baseline's boxes) | **`reffs` vs `b32fs_r1` (this task)** |
| --- | --- | --- | --- |
| 019 | 0.9965 / 0.9953, centre p50 / p95 0.030 / 0.105 m | 1.0000 / 0.9988, 0.008 / 0.032 m | **1.0000 / 1.0000**, 0.0026 / 0.0137 m |
| 090 | 0.9985 / 0.9985, 0.040 / 0.096 m | 1.0000 / 1.0000, 0.013 / 0.045 m | **1.0000 / 1.0000**, 0.0020 / 0.0114 m |

The `front_stamp` reference is **not worse than expected: it is better than the expected 0.9965 / 0.9953 and 0.9985 / 0.9985, and better than the fitted reference of wave 1**, so no investigation of the `ref_time` arithmetic or the TF interpolation was needed (the arithmetic is also checked against the node's own values in 12.2). What remains between the CPU fp32 reference and the TensorRT fp32 engine is the numerical difference of the network alone: centre error p95 1.4 cm and 1.1 cm, the largest 10 cm and 13 cm, score error p95 0.005 and 0.003 (maximum 0.12 and 0.15, boxes near a score threshold), no common shift (0.2 mm), class agreement 1.0000 and 0.9987. The strict reading (both lists cut at 0.2 first) is 0.9942 / 1.0000 and 0.9986 / 0.9957.

**The TensorRT fp32 cells repeat exactly under `front_stamp`** (VERIFIED): the object lists of `p019_fs_fp32_r1`, `r2`, `r3` are equal to the last digit of every field (1,548 objects in 15 outputs) and so are `p090_fs_fp32_r1`, `r2` and `r3` (1,512 objects); `compare_bevformer.py` gives recall = precision = 1.0000 and every error 0.0000 for the four repeat pairs (r2 and r3 against r1, on each bag). So **the noise floor of the TensorRT fp32 baseline under `front_stamp` is zero in these cells**, as that of the reference (12.4). INFERENCE: the repeat differences of wave 1 (`b32r` against `b32`: 0.995 / 0.994 on 019 and 0.997 / 0.997 on 090) came from the jitter of the stock node's `now()` and not from the engine; item 3 of the reading in section 7 ("the flips are TensorRT's own non-determinism, TF32 math and atomics") is not supported by these cells and should be read as superseded. That is the measured fact for the fp32 engine on these two bags, this GPU and these three repeats of each; it says nothing about the fp16 engine, which this task did not compare.

### 12.6 The JPEG sensitivity with `front_stamp` (VERIFIED)

The reference on JPEG pixels against the reference on lossless pixels (`bevformer_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3d/ref_front --seqs 019 090`, written to `ref_front/jpeg_sensitivity.{md,json}`; band ge0.2, class aware, card rule at 0.5 m; wave 1 values of section 6.1 in the last column, `ref_time` modelled there):

| bag | variant | recall / precision 0.5 m | recall / precision 1.0 m | strict recall / precision 0.5 m | score err p95 / max | centre err p95 / max m | yaw err p95 rad | velocity err p95 m/s | class agreement | wave 1 recall / precision 0.5 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | jpeg q95 | 0.9942 / 0.9976 | 0.9977 / 0.9988 | 0.9557 / 0.9681 | 0.0511 / 0.6313 | 0.2437 / 0.4763 | 0.1701 | 0.1736 | 0.9986 | 0.9860 / 0.9884 |
| 019 | jpeg q90 | 0.9697 / 0.9763 | 0.9918 / 0.9941 | 0.9230 / 0.9361 | 0.0885 / 0.6408 | 0.2917 / 0.4660 | 0.3039 | 0.3212 | 0.9971 | 0.9802 / 0.9821 |
| 090 | jpeg q95 | 0.9957 / 0.9943 | 0.9986 / 0.9986 | 0.9644 / 0.9685 | 0.0391 / 0.2648 | 0.2079 / 0.4980 | 0.0807 | 0.1251 | 0.9817 | 0.9970 / 0.9970 |
| 090 | jpeg q90 | 0.9858 / 0.9887 | 0.9972 / 0.9958 | 0.9573 / 0.9518 | 0.0626 / 0.5113 | 0.2740 / 0.4800 | 0.1104 | 0.1439 | 0.9835 | 0.9897 / 0.9925 |

The JPEG effect is of the same size as in wave 1 (q95: 0.4 to 0.6 % of the matches at 0.5 m; q90: 1.1 to 3 %; the changes are in the objects near the 0.2 threshold). Against wave 1, q95 on 019 is better (recall 0.994 against 0.986) and on 090 equal within 0.2 % (0.996 against 0.997), and q90 is worse on both (0.970 against 0.980 on 019, 0.986 against 0.990 on 090); the two runs of a pair in wave 1 both used a modelled `ref_time`, so this is not a like-for-like difference. The object count changes by -1.8 % (019 q95), -4.2 % (019 q90), -1.3 % (090 q95), -0.7 % (090 q90). By output index the lowest recall of q95 is 0.968 (019, output 6) and 0.972 (090, output 13), of q90 0.896 (019, output 1) and 0.957 (090, output 9); output 0 (no history) is 1.000 / 1.000 for q95 on both bags and does not fall with the index (outputs 1 and later: q95 0.994 / 0.995 and 0.996 / 0.991): the recurrent history does not make a JPEG difference grow in these 15 outputs. The common shift is at most 3 mm in dx and 7 mm in dy.

The JPEG reference against the TensorRT fp32 cell (`refj95` and `refj90` against `b32fs_r1`; `compare/<seq>/`) is the JPEG effect on top of the network difference of 12.5: 019 q95 0.9942 / 0.9976, q90 0.9710 / 0.9763 (centre error p50 / p95 0.051 / 0.239 m and 0.071 / 0.295 m); 090 q95 0.9943 / 0.9928, q90 0.9857 / 0.9887 (0.051 / 0.206 m and 0.063 / 0.275 m). Wave 1's `refj95` against the stock-timing `b32` was 0.9861 / 0.9872 (019) and 0.9912 / 0.9925 (090). The numbers are within 0.15 % of the reference-only table above, i.e. the cell adds almost nothing to the JPEG effect: the network difference is far below it (12.5).

### 12.7 What this changes in the earlier sections and what it does not

* Sections 2 to 7 describe the `node-model` source and stay true for the stock-timing cells (`ref_time_source=now`): those cells keep their `ref_time` floor of 3 to 5 ms (section 6.2) and their repeat noise. For the gated cells (`front_stamp`, decision L3) the reference has no `ref_time` floor and the TensorRT fp32 baseline no repeat noise (12.4, 12.5); the floors that remain are the network difference reference against TensorRT fp32 (12.5) and the JPEG effect (12.6). A margin for an acceptance criterion on those cells should be set from these numbers, not from the section 7 table: that decision (L11) is the lead's and is not taken here.
* The TT backend is still unmeasured: when a TT run with `ref_time_source=front_stamp` exists, `reffs` (lossless) and `refj95` (the deployment pixels) are its references and the pair `tt:reffs` has no modelled input.
* Limits: two bags and 15 outputs each; no labels, so no accuracy against ground truth; one GPU model; the reference is PyTorch fp32 on the CPU, not TensorRT; the TensorRT cells used are fp32 `front_stamp` r1 to r3 of both bags (the fp16 cells, the stock-timing cells and the rate 1.0 cells were not compared here).
* Not done: no edit of any file other than `scripts/autoware/ref_bevformer_cpu.py` and this page; nothing committed or pushed (the lead commits).

### 12.8 Commands

```
# reference run, ref_time = front stamp (heavy: about 2.6 min per bag on 16 threads); the container command of section 2 with
#   --ref-time-source front_stamp        (no --ref-latency-s, no --ref-times)
# the arithmetic against the parity dump of the real patched node (seconds, TT image, no weights)
docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -v $BAG:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v $DUMP:/ttaw_dump:ro tt-model/bevformer-p150:1d6a797b9128 \
    /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --verify-dump /ttaw_dump --ref-time-source front_stamp
# the SCA capacity under front_stamp (seconds)
... /ttaw_scripts/ref_bevformer_cpu.py --bag /ttaw_in --sca-capacity --ref-time-source front_stamp
# the sanity comparison
scripts/autoware/bevformer_compare.sh --out $OUT --name ttaw-p3d-reffront-cmp-019 --run reffs=$TTAW_HOME/logs/phase3d/ref_front/019/lossless --run b32fs_r1=$TTAW_HOME/logs/phase3d/trt_front/p019_fs_fp32_r1 --pair reffs:b32fs_r1:cross
python3 scripts/autoware/bevformer_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3d/ref_front --seqs 019 090
```
