# Phase 3c: the chip-free reference of BEVDet (fp32 CPU), its JPEG sensitivity, the comparison tool and the contract check, and the floor of the TT-versus-TensorRT criteria

Written 2026-11-22 on Machine 1 as LANE C of the Phase 3c workflow. **Nothing here touched the Tenstorrent chip, a TT server, `tt-smi` or `/dev/tenstorrent`** (the one image pulled was loaded into the Docker daemon, every container ran WITHOUT `--device`; the rehearsal servers listen on host port 20011, never 20000; the owner's RViz and the Diffusion Planner server container were not touched). The 5090 was not used by this lane (the TensorRT runs it consumes were made by lane A). `aw_ws` and `aw_ws_tt` were not touched (comparison containers use an empty scratch workspace). Everything that follows lives in git except data, weights, bags, run outputs and logs (`$TTAW_HOME/logs/phase3c/...`).

Tags: **VERIFIED** = seen in command output in this task. **REPORTED** = read in a document, not re-checked. **INFERENCE** = derived, not measured.

Reading order for the lead: section 7 (what the numbers say: they change the plan for the criteria), section 6 (the floor), section 3 (JPEG), section 5 (what the contract check can and cannot prove before the chip window), section 9 (commands for the matrix harness), section 1 (what was pulled).

## 0. Files (lane C)

| File | What |
| --- | --- |
| `scripts/autoware/ref_bevdet_cpu.py` | the package's fp32 CPU reference on the frames of a BEVDet bag, fed as the node feeds its engine (run inside the TT image, no device); `--export-frames` writes the request material (images as the node sends them, calibration) for the contract check; self-test of its CDR readers |
| `scripts/autoware/bevdet_jpeg_sensitivity.py` | `run` (all reference variants on both bags in containers) and `analyze` (JPEG against lossless); self-test |
| `scripts/autoware/compare_detections.py` | EXTENDED: `--profile bevdet` (+ run files, recorder reader, per-flag blocks); the default profile is byte-identical to before (section 4) |
| `scripts/autoware/test_compare_bevdet.py` | 12 tests of the additions with synthetic data, including the byte-identity regression guard |
| `scripts/autoware/bevdet_compare.sh` | `compare_detections.py --profile bevdet` in a `--no-gpu` container over replay outputs, bags, run files or recorder directories |
| `scripts/autoware/bevdet_contract_check.py`, `.sh` | the wire contract of the node's request writer against a bevdet-p150 server (chip window step 1) and its chip-free rehearsal |
| `scripts/autoware/bevdet_contract_server.py` | the REAL `tt_bevdet.server.app` with a model that needs no chip (`stub` or the fp32 reference), plus negative-control switches (the rehearsal server; lane B may reuse `--model stub` for node plumbing tests) |

## 1. The TT package: pull, pin, digests (VERIFIED unless tagged)

Mechanism: the project's own `scripts/tt/install_tt_tooling.sh` (tt-model-manager `0ca9e400`, `tt-model pull`), which downloads the OCI layers from the HF repo and `docker load`s them, then runs the script's own verification (tag suffix, docker presence, `build_info.json`, the OCI config digest walked through the OCI index published in the HF repo, tt-model's own record). No server was started.

```
TTAW_MODEL_REVISIONS="changh95/bevdet-p150@f9463c446e1544a81887156e2df784561d34e84e" \
    scripts/tt/install_tt_tooling.sh --models changh95/bevdet-p150 --skip-cli     # log: $TTAW_HOME/logs/p3c_pull_bevdet.log, t1_pull_bevdet-p150.log
```

| Item | Value |
| --- | --- |
| HF repo / revision pulled | `changh95/bevdet-p150` @ `f9463c446e1544a81887156e2df784561d34e84e` = the repo head at the time of pulling (HF API `sha`, `lastModified` 2026-11-15, checked 2026-11-22 11:09 KST: head unchanged since the recon) |
| image tag | `tt-model/bevdet-p150:ab6668853281` |
| manifest (OCI index) digest | `sha256:ab666885328129a77bd254a3e631e816464f655655e5b0c9e9518fc334b51e33` (= `build_info.json` `image.digest`; the tag suffix is its first 12 hex) |
| docker image ID (= OCI config digest of the amd64 manifest) | `sha256:f5b361b04045c13fe44ec7fde68a81ec79ea71b02f00ddff7143c08337504a40`, 3,361,892,953 bytes loaded (1,026,815,305 compressed layer bytes), verdict `OK` on all five checks |
| `tt_kernel_manifest.json` | `$HOME/.cache/tt-model/pulled/changh95__bevdet-p150/`, sha256 `e6de23e07ef246c91cc2839025a4f0367748b70e16fa26252770d5ba776772bc` |
| `build_info.json` | built 2026-10-17, tt-metal `44d66500520f` (dirty, + 2 patches), `code_sha256` `434224b18fba83a3...` (REPORTED; I could not reproduce that hash from the files and did not need it) |
| **R13 closed**: image code equals the repo head | `diff -rq --exclude=__pycache__ <image>/opt/tt-metal/tt_bevdet <HF head>/code/tt_bevdet`: no difference (the repo head `code/tt_bevdet` was downloaded to `$TTAW_HOME/tmp/p3c/hf_head`, the image's copy to `$TTAW_HOME/tmp/p3c/img_code`). So the design's reading of the repo head (which lacked `reference/model.py`, `plugins.py`, `port_form.py` in the first partial copy) equals what the image runs |
| weights | `AutowareFoundation/tensorrt_bevdet` @ `391466349a1b...`, `bevdet_one_lt_d.onnx` sha256 `47f156cb63ca...d800d77` = `ONNX_SHA256` of the package = the file of the TensorRT baseline (the reference run refuses any other file) |
| image contents used | Python 3.12.15, torch 2.11.0+cpu, numpy 1.26.4, **cv2 4.11.0 (libjpeg-turbo 3.0.3), PIL 13.0.0**, fastapi 0.143.3, pydantic 2.14.1, numba 0.68.0, uvicorn 0.54.0; `tt_bevdet/{reference,tests/stubs.py,server,...}` under `/opt/tt-metal` |

`$TTAW_HOME/run/t1_tt_tooling.json` (the script's result record, outside git) was overwritten with the single-model run by the script; I restored the two earlier records and appended this one (backup `$TTAW_HOME/tmp/p3c/ref/t1_tt_tooling.json.bak`). `scripts/tt/install_tt_tooling.sh` itself is NOT edited (not my file): **to do for the lead: add `changh95/bevdet-p150@f9463c446e1544a81887156e2df784561d34e84e` to its default `TTAW_MODEL_REVISIONS` and model list (design 7.3, Q10)**.

## 2. `ref_bevdet_cpu.py`: the reference, fed exactly as the node feeds the engine

Command (one container per run; **no `--device`**; the script also refuses to run if `/dev/tenstorrent` exists, and the run record lists `device_nodes_visible: []`):

```
docker run --rm --user 0:0 --entrypoint python3 -e PYTHONPATH=/opt/tt-metal -e OMP_NUM_THREADS=8 -e TTAW_IMAGE_TAG=tt-model/bevdet-p150:ab6668853281 \
    -v $TTAW_HOME/data/bags/pandaset_019_bevdet:/ttaw_in:ro -v $PWD/scripts/autoware:/ttaw_scripts:ro -v ~/autoware_data/ml_models/tensorrt_bevdet:/ttaw_models:ro -v $OUT:/ttaw_out \
    tt-model/bevdet-p150:ab6668853281 /ttaw_scripts/ref_bevdet_cpu.py --bag /ttaw_in --out /ttaw_out [--transport lossless|jpeg:Q|jpeg:Q:blank|jpeg:Q:blank16] [--threads 8] [--max-frames N] [--sets node|all]
```

| What the node does (source, `bevdet-design.md` 2, `bevdet-bag.md` 1) | What the reference run does |
| --- | --- |
| six `bgr8` 1600x900 frames; `cloneAndResize` is a no-op on this bag; BGR to RGB on the host | the same frames read from the `.db3` (own CDR reader, **verified message by message against `rosbags`**: every one of the 216 camera_info, the TFMessage and the first 40 images of both bags equal, bytes and fields); converted to RGB; any other size is refused (D2: the raw-K quirk does not apply) |
| `K` = the FIRST `CameraInfo.k` per camera, kept as float; never rescaled | the first camera_info per camera, cast to float32, `calibration.scale_intrinsics = false` |
| `lookupTransform(base_link, camera frame, Time(0))` = the static TF | the six static TF transforms `base_link <- CAM_*`; quaternion cast to float32, sent as `rotation_wxyz` |
| no ego alignment (the node never sets the pose), no reset, one process = one stream | ONE stream per run with a fresh id, `reset` never, no `T_world_from_ego`; the package's `TemporalState` then starts like the node's `adjFrame` (zero ring, `flag` 1 on every frame, the first frame fuses 8 zero maps, the first save fills all 8 slots): **checked against `bevdet_vendor` 0.2.1 `include/bevdet.h` (`adjFrame`) and `src/bevdet.cpp` (`GetAdjBEVFeature`, `saveFrameBuffer`)** and, stronger, empirically (sections 6 and 7: the reference equals the TensorRT fp32 engine on all 15 outputs including the first 8) |
| ApproximateTime holds the newest set back: N-1 = 15 sets published | the first 15 of the 16 key frames (`--sets all` runs 16) |
| `score_threshold` 0.2 filter in the node, vendor decode at 0.1 | the run is made at decode 0.1 AND publication 0.1 (every box the vendor decodes); `<out>/s0.2/` holds the same run cut at 0.2 (what a default-threshold node publishes: VERIFIED against the TensorRT default-threshold run, section 7 item 3) |
| `box3DToDetectedObjects`: position z = gravity centre, yaw straight from the head, label by `getSemanticType` (construction_vehicle, barrier, traffic_cone become UNKNOWN), `twist.linear.x = sqrt(vx^2+vy^2)`, `twist.angular.z = 2 (atan2(vy,vx) - yaw)` in float | `node_objects()` builds the same fields (float32 twist, one classification entry with probability 1.0, `BOUNDING_BOX`, everything else default); the format-identity check of the comparison tool reports **IDENTICAL** between these run files and the TensorRT node's bags (field population, value sets, matched pairs) |

Output: `detections_run.json` (the run-file format of `compare_detections.py`; frames keyed by the FRONT camera stamp, like the node's output), `s0.2/detections_run.json`, `ref_run_info.json` (torch version, ONNX sha, wall and CPU seconds per frame, the calibration used). The reference output is lossless of the network's float32 values: **the TT replies are rounded (1 mm, 1e-4 rad, 4-decimal scores)**, so the floor below contains no rounding.

**CPU cost (VERIFIED, 8 torch threads, 32-core host, load about 1):** model load 0.5 s; **0.91 to 1.07 s wall and about 7 to 8 CPU-seconds per frame**; a 15-frame run 15 s wall and 106 to 110 CPU-seconds (about 19 s per container including start). Two lossless runs of the same bag (`lossless`, `lossless_r2`) give **identical** detections (recall = precision = 1, every error 0): the instrument is deterministic.

## 3. The JPEG sensitivity of the detections, chip-free (`bevdet_jpeg_sensitivity.py`)

The deployment pass sends JPEG q95 (design D3). This is the reference on JPEG-decoded pixels against the same reference on lossless pixels (`$TTAW_HOME/logs/phase3c/ref/jpeg_sensitivity.{md,json}`; runs in `.../ref/<seq>/<variant>/`). Encoder: **`cv2.imencode` of the BGR frame, decoder: PIL of the server's own `ttaw.io.decode_image` in the TT image.** VERIFIED: the JPEG bytes of cv2 4.11 of the TT image and of OpenCV 4.5.4 of the Autoware image (the library the node links; the Python binding of the same libopencv) are **bit-identical** for the six cameras of one PandaSet frame at q90, q95 and q100 (sha256 of the six encodings equal), so the reference sees what the node's `cv::imencode` will send (INFERENCE only for the step "the C++ call equals the Python binding of the same library").

Band ge0.2 (the criterion band), class aware, the model card's rule (a reference box >= 0.2 is recalled when a same-class box of the other run is within the radius whatever its score; same for precision), 15 outputs each:

| PandaSet | variant (B vs lossless A) | recall / precision 0.5 m | recall / precision 1.0 m | strict (both cut at 0.2) recall / precision 0.5 m | score err p95 / max | centre err p95 | class agreement | ge0.5 band recall / precision 0.5 m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | jpeg q100 | 0.946 / 0.947 | 0.973 / 0.976 | 0.913 / 0.927 | 0.017 / 0.221 | 0.017 m | 0.998 | 0.989 / 0.989 |
| 019 | **jpeg q95** | **0.917 / 0.915** | 0.967 / 0.964 | 0.874 / 0.886 | 0.026 / 0.252 | 0.025 m | 0.998 | 0.984 / 0.989 |
| 019 | jpeg q90 | 0.902 / 0.898 | 0.955 / 0.951 | 0.856 / 0.863 | 0.033 / 0.202 | 0.032 m | 0.998 | 0.984 / 0.989 |
| 090 | jpeg q100 | 0.878 / 0.879 | 0.971 / 0.972 | 0.856 / 0.841 | 0.022 / 0.047 | 0.023 m | 1.000 | 0.957 / 0.958 |
| 090 | **jpeg q95** | **0.834 / 0.831** | 0.955 / 0.955 | 0.802 / 0.789 | 0.027 / 0.073 | 0.034 m | 1.000 | 0.948 / 0.951 |
| 090 | jpeg q90 | 0.828 / 0.819 | 0.951 / 0.941 | 0.807 / 0.777 | 0.025 / 0.100 | 0.034 m | 1.000 | 0.940 / 0.941 |

Reading (VERIFIED numbers, INFERENCE for the causes):

* **JPEG is not free on this model, and q100 is not lossless.** At q95 about 8 percent (019) to 17 percent (090) of the >= 0.2 boxes of the lossless run have no partner within 0.5 m; at 1.0 m the loss is 3 to 5 percent, at the confident band (>= 0.5) 1.6 to 5 percent at 0.5 m and none at 1.0 m. The lost boxes are mostly the many low-score ones (each frame carries about 250 boxes >= 0.1 on 019 and about 100 on 090): flicker around thresholds and NMS winners moving to a neighbouring BEV cell. Matched pairs are close (centre error p95 2.5 to 3.4 cm, size 1 to 2 percent), so JPEG changes WHICH boxes survive far more than where they are.
* The effect is of the same size in the first 8 outputs (ring filling) and later (`jpeg_sensitivity.md`, per index split).
* **Zeroing the unread rows (`:blank`, rows 0..315) is NOT exactly neutral for JPEG** (recall / precision 0.998 / 0.999 against plain JPEG q95 on 019, 0.997 / 0.996 on 090; score error max 0.003): 316 is not a multiple of the 8x8 DCT block / 16-row 4:2:0 MCU, so the block that contains rows 312..319 mixes zeroed and real rows. **`:blank16` (rows 0..303, an MCU multiple) is bit-exact: recall = precision = 1.0, score and centre error 0 on both bags** (DCT blocks are coded independently, so the decoded pixels of every row the network reads are unchanged). The design's `tt.blank_unread_rows` (D6, zero `[0, first_read_row - 2)`) should round the number of zeroed rows DOWN to a multiple of 16 for JPEG (304 for the stock files); for `.npy` / PNG (lossless) 316 is exact (the contract check C8 tests it on the server; and `tests/test_*` of the patch should test both). D3 keeps zeroing off by default; this is the documented tail fix.

## 4. What was done to `compare_detections.py` (and the proof that nothing else changed)

New, all in the same file:

* `--profile bevdet` (default stays `centerpoint`): bands `all, lt0.2, ge0.2 (criterion), 0.2-0.5, ge0.5, ge0.9`; criterion threshold 0.2 for the per-class table, the per-pair error statistics and the CSV; primary radius 0.5 m, 0.25 / 1 / 2 m reported; default topic `/bboxes`; no debug timing topics and no `/diagnostics` filtering (the BEVDet node has none); markdown title and headers follow the profile.
* Blocks added to every comparison in that profile (and by `--per-frame --strict --card-rule --velocity-vector` in any profile): **`strict_both_cut_at_0.2_by_distance_m`** (both lists cut at 0.2 before matching), **`card_rule_by_distance_m`** (the package's `host/agreement.py` rule: recall of A >= 0.2 into ALL of B and precision of B >= 0.2 into ALL of A as two independent greedy matchings, with the max and p95 score error of the recalled pairs), **`bevdet_velocity_vector_error_mps`** (`theta = angular.z / 2 + yaw`, `(vx, vy) = linear.x (cos theta, sin theta)`: the exact inverse of the node's twist formula, which does not wrap; the old `velocity_mps` stays the speed difference), **`per_frame`** (one row per output index: counts, recall and precision at 0.5 and 1.0 m in the criterion band; `first_8_outputs_history_filling` against `outputs_8_and_later`; `--frame0-ns`, `--frame-step 5` for the key-frame number, `--expect-frames 15` makes `complete` true only when all 15 outputs are paired and none is A-only or B-only; `missing_indices`).
* Inputs: a **run-file directory** (`detections_run.json`: `write_run_file()` / `read_run_file()`, written by `ref_bevdet_cpu.py`), and a **probe recorder directory** (`bboxes.jsonl` of `bevdet_recorder.py`, full-precision objects; used only when the directory is no rosbag2 directory; the format-identity fields the recorder does not carry are filled with the node's values, so format verdicts must come from rosbag2 directories). `read_run` accepts all three.

**Existing uses unchanged (VERIFIED):** (1) `compare_detections.py --selftest --no-ros` PASS; (2) `phase3_report.py --selftest` PASS (it imports the tool); (3) a byte-identity check old against new on a synthetic three-run scenario (40 frames, cross and noise pairs): `json.dumps(result)`, `render_md` and the CSV rows are equal (the old file was `git show HEAD:...`, sha256 of the three together `db51cd36e272...`), and this digest is frozen as `GOLDEN_SHA256` in `test_compare_bevdet.py::test_default_profile_is_byte_identical`, so any later edit that changes the default profile fails a test; the default profile adds no key to the JSON. (4) `test_compare_bevdet.py`: 12 tests, all PASS (band edges at 0.2 / 0.199, card rule with a 0.12-score partner, strict variant, radius swap at 0.7 m, velocity decoder on 500 random vectors to 1e-9 plus the speed-versus-vector distinction, per output index including a missing output and a start offset, a desynchronised start visible by index, markdown, run-file and recorder round trips, command line in both profiles, reference objects equal the node's fields). **Mutation check:** the tests catch deliberate defects in a scratch copy: wrong velocity formula, band edge 0.25, hard-coded 0.5 in the per-class table, hard-coded 0.5 in the error statistics, the card rule matching into the cut list, a wrong period.

## 5. What the contract check does and what the rehearsal proves

`bevdet_contract_check.py` (host python3: numpy + Pillow; stdlib HTTP, one keep-alive connection like the node's client) + `.sh`. Checks C0 to C10 are listed in the file header; in short: **C0** the node's warm-up request (black JPEG frames, the bag's calibration, own stream, 10 s deadline) timed, then the first real frame; **C1/C2** `/health`, `/v1/health`, `/`, `/info` (the pinned weights revision, camera order, the ten labels and the Autoware mapping, the runtime defaults against the values the node sends, `streams.max_streams` 4, `max_body_bytes`); **C3** the shipped synthetic sample against the stored reference with the card's gates; **C4** the node's own request on a PandaSet frame (six `.npy` RGB frames, `scale_intrinsics: false`, a fresh stream, the node's params) against the strict reply contract of design T12 (model, `frame_id`, counts, labels, finite, sorted, twist, stream meta); **C5** streams (frame counter, independent ids, `reset` gives flag 0, the history changes the reply, eviction by a fifth id); **C6** the 400 contract (11 cases + the BEVPool capacity probe); **C7** the 422 contract (`extra=forbid` at four levels, wrong types, bad enums, malformed body, 405, 404); **C8** transports (PNG equals `.npy` exactly; the zeroed unread rows equal the original on `.npy`; JPEG q95 against `.npy` on the server, request sizes and times); **C9** `scale_intrinsics` (identical at 1600x900; at half resolution with K halved, `true` recovers the geometry and `false` does not); **C10** idle round trips (n >= 30, two streams), the deadline-rule input (design 5.3 a: idle p99 <= 200 ms keeps 300 ms), the cost of a calibration the server has not seen. It reads `ref_bevdet_cpu.py --export-frames` output (`.npy`, and `cv2.imencode` JPEG bytes identical to the node's).

`bevdet_contract_check.sh --rehearse --model stub|reference` starts the **real** `tt_bevdet.server.app` in a container of the pulled image with **no device** (the script verifies `HostConfig.Devices` empty, not privileged, and no `tenstorrent` node visible inside, writes `chip_free_proof.txt`, refuses otherwise, never uses port 20000) and runs the same check against it. Two models behind the real app: **`stub`** = the package authors' `StubModel` (+ a stream emulation of ours, since the package's stub has none) and **`reference`** = the package's fp32 CPU reference behind the same model interface (real detections from the real network, the real `TemporalState` ring, about 1 s per request, the 4-id LRU table emulated).

Results (`$TTAW_HOME/logs/phase3c/contract_rehearsal_{stub,reference}/contract.{txt,json}`):

| Rehearsal | Checks | FAIL | WARN | Reading |
| --- | --- | --- | --- | --- |
| `--model reference` | 58 | **0** | 1 | the warning is the device line (cpu-stub dispatch instead of ETH 12x10, expected); all numerical checks PASS: sample against the stored reference recall = precision = 1.000, score error 0; `.npy` = PNG; zeroed rows = original (299 detections identical); history changes the reply (194 versus 264 detections); `scale_intrinsics` half-resolution test: true recall 0.785 / precision 0.866, false 0.045 / 0.000; JPEG q95 against `.npy` on one frame: recall 0.969, precision 0.955, score error max 0.032 |
| `--model stub` | 58 | **0** | 5 | the warnings are the device line and the numerical checks a model without a network cannot meet (sample accuracy, history, capacity, half-resolution geometry); the wire contract (400 / 422 / 405 / 404 texts, schema, params, sizes) is the real code's |
| negative controls (`--mutate`, stub) | 58 each | **1 or 2 each** | | six deliberate server defects, **all caught**: frame counter stuck at 0, `reset` not giving flag 0, no LRU eviction, wrong `autoware_labels` mapping, wrong model name, detections in ascending score order |

**What the rehearsal proves (VERIFIED):** the request the node will send is accepted by the real application (pydantic `extra=forbid` at all levels, base64, `.npy`, PNG and JPEG decoding with the TT image's PIL 13, calibration preset and inline, stream, params validated by the package's own `validate_params`); the error contract and its texts; the reply fields and rounding; the twist rule; the stream table semantics (as emulated, see below); body limits (34.6 MB lossless request accepted, `max_body_bytes` 256 MB); that the checker itself detects server defects; the host stages of the server for this body (decode: 52 ms for six JPEG q95 frames, about 240 ms for six `.npy` frames of 34.6 MB, **measured with the package's own decoders on this host, in the TT image**: the design's 60 ms / 314 ms estimates came from the Autoware image's PIL 9.0.1); that the first-request mechanics of the node (warm-up on its own stream, then a real frame) work against the app.

**What only the chip window can prove (NOT proven here):** ETH dispatch and the 12x10 grid in `/health`; the real `/info` (`streams` from the real runner, `knobs`); **the accuracy of the chip**: the shipped sample against its stored reference on the device (bf16 activations), the JPEG effect on the chip; the **real stream table** (the ring banks, LRU of 4, `reset` semantics, `meta.stream.frame` after a reset: my emulation counts on, the real server's counter after `reset` is unverified); the first-request cost (card: 0.5 s after boot, 0.18 to 1.6 s for a new calibration) and whether the node's warm-up absorbs it; **round-trip percentiles and the deadline rule** (the rehearsal's 1.07 s idle p99 is the CPU reference's, not a prediction); the **BEVPool capacity 400** (`tt_bevdet.api.BEVDet` calls `check_capacity`, the reference and the stub do not: the probe with fx = fy = 1e6 answered 200 in both rehearsals, INFO; chip-free evidence that the probe is valid: the offline tables of that calibration have M = 449,152 > 370,000, `$TTAW_HOME/tmp/p3c/ref/probe_cap.py`); device timing breakdown; loaded-host behaviour.

Findings of the rehearsal that matter for the patch (VERIFIED):

1. **The reply's `twist` cannot be re-derived from the rounded `velocity` for slow objects.** `velocity` is rounded to 1 mm/s, so for `|v| < 0.01` the sign pattern `[-0.0, 0.0]` fixes no direction, while the reply's `twist.angular_z` (computed from the unrounded values) is, for example, 5.55 for a stationary cone. The design's adapter (D2, section 3.3) recomputes the twist itself from `velocity` and `yaw` through the stock `box3DToDetectedObjects`; for stationary or slow objects its `angular.z` is then arbitrary (up to +-2 pi apart from the TensorRT node's), `linear.x` is right. Impact: none on position, size, yaw, score; `angular.z` of slow objects will differ from the TensorRT node's (a format-value difference the criteria do not gate, `c7` is report-only; but unit test T10 "the node's twist equals the reply's twist within rounding" must exempt `|v| < 0.1 m/s`, as the contract check does). If the owner wants TensorRT-identical twists the adapter would have to take `twist` from the reply (4-decimal rounded, still unwrapped) instead of recomputing.
2. The package's `StubModel` puts only `class_names` into `meta` (no `autoware_labels`, no `score_threshold`, no stream): a parser that requires them (design T12) fails against the stub. `bevdet_contract_server.py` adds them.
3. **The calibration of both bags is close to the BEVPool capacity**: M = 320,805 of 370,000 (019) and 320,804 (090), **N = 12,848 and 12,837 of 14,000** (92 percent). The margin is thin but sufficient (TensorRT has the same limits and accepted both bags in lane A's runs).

## 6. The floor: the fp32 reference against TensorRT, with the brackets (compare tool, profile bevdet)

TensorRT runs: lane A's `$TTAW_HOME/logs/phase3c/trt_prep/` (`pNNN_fp16_t0.1_r1`, `_r2`, `pNNN_fp32_t0.1_r1`, `pNNN_fp16_t0.2_r1`; the stock node as deployed, fp16 engine; the stock defect is guarded by lane A's harness: `p090_fp16_t0.1_r2` was accepted on its 4th attempt after 3 discarded starts with empty output, `p090_fp32_t0.1_r1` on its 2nd; the guard's discard reasons are in `matrix.log`). Comparison: `bevdet_compare.sh` over those bags and my run files (section 9), output `$TTAW_HOME/logs/phase3c/floor/p019/` and `p090/` (`compare.json`, `compare.md`, `csv/`). All pairs are complete: 15 outputs paired, none A-only or B-only, strict format identity IDENTICAL between the reference run files and the TensorRT bags. A = the TensorRT run, B = the other; all numbers in the band ge0.2 unless said ("card" = the card's rule; "strict" = both lists cut at 0.2 first; "ge0.5" = the confident band, class-aware matching of the tool). **No criterion is derived here; these are the numbers.**

#### PandaSet 019 (A = the baseline of the row, B = the run named first; 15 outputs, all paired: True)

| pair (B vs A) | role | boxes >= 0.2 A / B | card recall 0.5 m | card precision 0.5 m | card recall 1.0 m | card precision 1.0 m | strict recall / precision 0.5 m | band ge0.5 recall / precision 0.5 m | same at 1.0 m | score err p95 / max (matched) | centre err p95 m | yaw err mod pi p50 / p95 rad | size err p95 l / w / h | class agreement | velocity vector err p95 m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ref vs trt16 | F: fp32 reference vs TRT fp16 (the floor) | 2514 / 3129 | 0.249 | 0.215 | 0.332 | 0.291 | 0.233 / 0.187 | 0.629 / 0.648 | 0.878 / 0.912 | 0.231 / 0.399 | 0.352 | 0.546 / 1.460 | 0.355 / 0.187 / 0.119 | 0.900 | 6.714 |
| trt32 vs trt16 | precision only: TRT fp32 vs TRT fp16 | 2514 / 3125 | 0.247 | 0.215 | 0.331 | 0.291 | 0.232 / 0.187 | 0.629 / 0.652 | 0.878 / 0.917 | 0.231 / 0.399 | 0.352 | 0.545 / 1.459 | 0.355 / 0.187 / 0.119 | 0.900 | 6.716 |
| ref vs trt32 | implementation only: reference vs TRT fp32 | 3125 / 3129 | 0.999 | 0.997 | 0.999 | 0.998 | 0.997 / 0.996 | 1.000 / 0.995 | 1.000 / 0.995 | 0.001 / 0.009 | 0.001 | 0.001 / 0.007 | 0.001 / 0.000 / 0.000 | 1.000 | 0.006 |
| trt16b vs trt16 | TRT fp16 repeat (r2 vs r1) | 2514 / 2514 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.000 | 0.000 |
| trt16_02 vs trt16 | default-threshold run (0.2) vs the 0.1 run | 2514 / 2514 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.000 | 0.000 |
| refj95 vs trt16 | reference on JPEG q95 pixels vs TRT fp16 | 2514 / 3087 | 0.245 | 0.214 | 0.330 | 0.292 | 0.228 / 0.185 | 0.616 / 0.644 | 0.878 / 0.925 | 0.223 / 0.446 | 0.360 | 0.524 / 1.431 | 0.344 / 0.186 / 0.122 | 0.900 | 6.381 |
| refj95 vs ref | reference JPEG q95 vs reference lossless | 3129 / 3087 | 0.917 | 0.915 | 0.967 | 0.964 | 0.874 / 0.886 | 0.984 / 0.989 | 1.000 / 1.000 | 0.026 / 0.252 | 0.025 | 0.020 / 0.257 | 0.020 / 0.013 / 0.008 | 0.998 | 0.269 |

#### PandaSet 090 (A = the baseline of the row, B = the run named first; 15 outputs, all paired: True)

| pair (B vs A) | role | boxes >= 0.2 A / B | card recall 0.5 m | card precision 0.5 m | card recall 1.0 m | card precision 1.0 m | strict recall / precision 0.5 m | band ge0.5 recall / precision 0.5 m | same at 1.0 m | score err p95 / max (matched) | centre err p95 m | yaw err mod pi p50 / p95 rad | size err p95 l / w / h | class agreement | velocity vector err p95 m/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ref vs trt16 | F: fp32 reference vs TRT fp16 (the floor) | 1164 / 1102 | 0.129 | 0.153 | 0.255 | 0.320 | 0.122 / 0.129 | 0.463 / 0.569 | 0.787 / 0.905 | 0.278 / 0.456 | 0.356 | 0.119 / 1.284 | 0.143 / 0.077 / 0.137 | 0.944 | 11.370 |
| trt32 vs trt16 | precision only: TRT fp32 vs TRT fp16 | 1164 / 1102 | 0.129 | 0.153 | 0.255 | 0.319 | 0.122 / 0.129 | 0.463 / 0.569 | 0.787 / 0.905 | 0.278 / 0.457 | 0.355 | 0.119 / 1.293 | 0.142 / 0.077 / 0.137 | 0.944 | 11.372 |
| ref vs trt32 | implementation only: reference vs TRT fp32 | 1102 / 1102 | 0.996 | 0.996 | 0.998 | 0.998 | 0.996 / 0.996 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.001 | 0.000 | 0.000 / 0.002 | 0.000 / 0.000 / 0.000 | 1.000 | 0.007 |
| trt16b vs trt16 | TRT fp16 repeat (r2 vs r1) | 1164 / 1164 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.000 | 0.000 |
| trt16_02 vs trt16 | default-threshold run (0.2) vs the 0.1 run | 1164 / 1164 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.000 | 0.000 | 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 1.000 | 0.000 |
| refj95 vs trt16 | reference on JPEG q95 pixels vs TRT fp16 | 1164 / 1121 | 0.128 | 0.148 | 0.253 | 0.310 | 0.122 / 0.127 | 0.470 / 0.533 | 0.799 / 0.893 | 0.290 / 0.462 | 0.363 | 0.125 / 1.249 | 0.143 / 0.079 / 0.151 | 0.929 | 11.293 |
| refj95 vs ref | reference JPEG q95 vs reference lossless | 1102 / 1121 | 0.834 | 0.831 | 0.955 | 0.955 | 0.802 / 0.789 | 0.948 / 0.951 | 1.000 / 1.000 | 0.027 / 0.073 | 0.034 | 0.012 / 0.164 | 0.023 / 0.009 / 0.011 | 1.000 | 0.421 |

Per output index for the floor pair (`ref vs trt16`, recall at 0.5 m of the ge0.2 band; the 8-slot ring fills over the first 8 outputs):

* 019: 0.34 0.26 0.23 0.18 0.21 0.20 0.20 0.16 | 0.13 0.12 0.30 0.42 0.33 0.47 0.45 (first 8 outputs 0.220 / 0.190 recall / precision, outputs 8 to 14 0.286 / 0.248)
* 090: 0.33 0.24 0.25 0.24 0.18 0.16 0.14 0.11 | 0.11 0.07 0.08 0.05 0.10 0.06 0.10 (first 8: 0.199 / 0.177, later 0.077 / 0.124)
* the same pair with TensorRT **fp32**: every output at or above 0.99 on both bags (019: 1.0 for 12 of 15 outputs, lowest 0.992; 090: lowest 0.967 at output 4), first 8 outputs 0.998 / 0.997 (019), 0.994 / 0.994 (090).

Band table of the floor pair at 0.5 m / 1.0 m (019; counts are boxes in the 15 paired frames): all >= 0.1: recall 0.210 / 0.282, precision 0.192 / 0.258; < 0.2: 0.113 / 0.158; >= 0.2: 0.249 / 0.332 (A 2514, B 3129); 0.2 to 0.5: 0.209 / 0.275; **>= 0.5 (A 237, B 182): recall 0.629 / 0.878, precision 0.648 / 0.912**. 090: >= 0.2: 0.129 / 0.255 (A 1164, B 1102); >= 0.5 (A 164, B 116): 0.463 / 0.787, precision 0.569 / 0.905. Matched pairs of the floor (019, A >= 0.2, n = 625): centre error p50 0.084 m, p95 0.352 m; z error p50 0.42 m; yaw error mod pi p50 0.55 rad; BEV IoU p50 0.67; score error p50 0.065, signed (B - A) -0.028 (TensorRT fp16 scores are lower). Class agreement of class-agnostic matches 0.900 (019) / 0.944 (090): 019 `UNKNOWN` (construction_vehicle, barrier, traffic_cone) is 1089 of the 2514 reference boxes >= 0.2 and **only 3 of the 3129 TensorRT fp16 boxes** (recall of that class 0.002).

## 7. What the numbers say (VERIFIED numbers; the causes are INFERENCE)

1. **The reference reproduces the TensorRT fp32 engine on real PandaSet data**: recall 0.999 / 0.996, precision 0.997 / 0.996 (019 / 090) at 0.5 m, score error p95 0.0006, centre error p95 1 mm (019) and below 1 mm (090), yaw error p95 0.007 / 0.002 rad, class agreement 1.000, velocity vector error p95 0.006 / 0.007 m/s, including the first 8 outputs. So: the node's semantics as modelled here (raw first-frame K, the static TF, RGB conversion, no ego alignment, the 8-slot ring from zeros, Scale-NMS, the filter) ARE reproduced to float noise by the package's reference; the few mismatches (4 boxes in 3129) sit in the first 8 outputs, where TF32 versus fp32 matters most (INFERENCE).
2. **The TensorRT fp16 engine of the stock node is far from fp32 on these frames, and that dominates the floor.** TensorRT fp32 against TensorRT fp16 (same node, same inputs, precision alone) gives recall 0.247 / 0.129 and precision 0.215 / 0.153 at 0.5 m (>= 0.2 band) and 0.629 / 0.463 and 0.652 / 0.569 in the >= 0.5 band: **the floor F of the design's criterion table c1 / c2 is about 0.25 (019) and 0.13 (090), not the 0.9+ the draft margins assume**, and it equals the reference-against-fp16 numbers to the third decimal (the reference IS the fp32 engine). Even confident boxes (>= 0.5) match only 63 / 46 percent within 0.5 m and 88 / 79 percent within 1.0 m; matched-pair yaw is arbitrary (median mod-pi error 0.55 rad on 019, 0.12 on 090), z differs by 0.3 to 0.4 m, scores are lower. The fp16 baseline also publishes almost no `UNKNOWN`-class boxes at 0.2 (3 of 3129 on 019 against 1089 of 2514 for fp32). (Lane A's earlier smoke on the synthetic sample showed the same direction: the fp16 truck's yaw 78 degrees off, score 0.45 against 0.72.)
3. **Consequence for the draft criteria (`bevdet-design.md` 8.4), stated, not decided:** with a TT backend that is as faithful as the reference (the card reports 0.98 to 0.99 against the reference, REPORTED; the chip-free instrument cannot say), the TT-versus-TensorRT-fp16 agreement WILL be about the floor: c1 / c2 as drafted (`>= max(0.90, F - 0.02)`) fail by construction, the `0.90` clause cannot license anything; c3 (score error p95 <= F + 0.02) and c4 (centre error p95 <= F + 0.05 m) are meaningful only as "no worse than the floor", where the floor itself is 0.23 in score and 0.35 m in centre. D1/D5 (the baseline is the fp16 engine, fp32 only a bracket) are the lead's: the data say that an agreement claim against fp16 is a claim about fp16 noise, and that **TT against TensorRT fp32 (or against the reference) is the comparison in which the chip's faithfulness is visible** (reference versus fp32 engine already agree to 0.999). The 0.2 band with a 0.1 node threshold works as designed: a default-threshold TensorRT run equals the >= 0.2 subset of the 0.1 run exactly (recall = precision = 1, errors 0, both bags).
4. **TensorRT fp16 repeat: identical** (r2 against r1: recall = precision = 1, every error 0, on both bags) for the accepted attempts: **c8 holds**; the non-determinism the design feared (R24) is absent here; the stock defect (empty output after frame 0 for some starts, lane A) is the only run-to-run difference and is handled by the guard.
5. **JPEG against lossless is a second, independent source of disagreement** (section 3): reference on JPEG q95 pixels against TensorRT fp16 differs from the lossless one only in the third decimal (0.245 / 0.214 against 0.249 / 0.215 on 019): on top of the fp16 floor the JPEG effect is invisible, against a precise baseline (reference or fp32) it is 8 to 17 percent of the boxes.
6. **The first-8 versus later split** shows no ring-start artefact for fp32 (1.0 from the first output on) and no systematic one for fp16 (019: 0.22 against 0.29, 090: 0.20 against 0.08: noise of a thin sample).
7. **Scale of the data**: 019 has 200 to 260 boxes >= 0.1 per frame, 090 about 100; most are low-score pedestrian / `UNKNOWN`-class boxes (the bag's PandaSet rig is not the training rig, R2); the confident band (>= 0.5) has 237 / 164 reference boxes in 15 frames: statistics are thin, which is why the radius 1.0 m column and the ge0.5 band are reported next to the criterion band.

## 8. Not done / limits

* No TT output exists, so no TT-versus-reference or TT-versus-TensorRT number; the c9 sanity (TT against the reference) is for the chip window. The package's stored synthetic-sample reference is the only TT-relevant on-device check available before it, and it is in the contract check (C3).
* The reference is fp32 CPU; the chip serves bf16 activations. The floor above is for an ideal-precision implementation, TT-blind; the on-chip numerics can only be worse.
* `UNKNOWN` merges three network classes (construction_vehicle, barrier, traffic_cone) in the published message in both backends: a label flip among them is invisible in the comparison (design 3.3).
* The JPEG measurement is for q90 / q95 / q100 on the 15 outputs of two bags; the rest of the chain (the node's `cv::imencode` C++ call) was checked through the Python binding of the same libopencv.
* The rehearsal's timings (idle p99 1.07 s) are the CPU reference's; the stub's (73 ms) are the host stages of the app alone. Neither predicts the chip.
* The 10 Hz bag and the node-level behaviour (replay with the patched node) belong to other lanes.
* `scripts/tt/install_tt_tooling.sh` (pin) and `overlay_sync.sh` are not edited here.

## 9. Interfaces for the later matrix harness (exact commands and paths)

Paths (all outside git; `source scripts/env.sh` once per shell):

| What | Path |
| --- | --- |
| pulled image | `tt-model/bevdet-p150:ab6668853281` (docker id `sha256:f5b361b0...`), package revision `f9463c446e1544a81887156e2df784561d34e84e` |
| reference run files (the floor / sanity baseline) | `$TTAW_HOME/logs/phase3c/ref/<019|090>/<lossless|lossless_r2|jpeg_q90|jpeg_q95|jpeg_q100|jpeg_q95_blank|jpeg_q95_blank16>/detections_run.json` (+ `s0.2/`, `ref_run_info.json`) |
| JPEG sensitivity | `$TTAW_HOME/logs/phase3c/ref/jpeg_sensitivity.{md,json}` |
| the floor comparison | `$TTAW_HOME/logs/phase3c/floor/p019/`, `p090/` (`compare.json`, `compare.md`, `csv/`, `compare_command.txt`) |
| contract rehearsals | `$TTAW_HOME/logs/phase3c/contract_rehearsal_{stub,reference}/`, negative controls `contract_neg_<mutation>/` |
| exported request material (cache) | `$TTAW_HOME/tmp/p3c/contract_frames/<bag>/{npy,jpeg95,npy_first}/` |

Commands:

```
# 1. reference runs (both bags, all variants, then the analysis); idempotent, skips what exists; ~12 min (8 threads, 2 bags x 8 variants x ~19 s)
python3 scripts/autoware/bevdet_jpeg_sensitivity.py run --out $TTAW_HOME/logs/phase3c/ref [--seqs 019 090] [--qualities 90 95 100] [--threads 8] [--force]
python3 scripts/autoware/bevdet_jpeg_sensitivity.py analyze --out $TTAW_HOME/logs/phase3c/ref
# one reference run by hand: ref_bevdet_cpu.py in the TT image, see section 2 (--transport lossless|jpeg:95|...)

# 2. comparison of any runs (TRT bags, TT replay outputs, reference run files, recorder dirs): label=PATH; --pair B:A:KIND, A = the baseline
scripts/autoware/bevdet_compare.sh --out $OUT --run trt=<replay dir of the TRT run> --run tt=<replay dir of the TT run> --run ref=$TTAW_HOME/logs/phase3c/ref/019/lossless \
    --pair tt:trt:cross --pair ref:trt:other --pair tt:ref:other [--pair trt2:trt:noise] [-- --dist 0.25,0.5,1,2]
#    -> compare.json: comparisons[].{match_by_distance_m, card_rule_by_distance_m, strict_both_cut_at_0.2_by_distance_m, errors_matched_pairs_ge0.2, per_class_at_primary_dist,
#       class_agreement_at_primary_dist, bevdet_velocity_vector_error_mps, per_frame{complete, missing_indices, history_groups, rows}, frames{paired,a_only,b_only}, format{strict_identical}}
#    profile bevdet, --frame-step 5 --expect-frames 15 are set by the script; the topic defaults to /bboxes.

# 3. chip window, step 1 (FIRST client of the fresh server; the lead has stopped the owner's containers and started `ttserve.sh start bevdet --wait 1500 --attach-net ttaw`)
scripts/autoware/bevdet_contract_check.sh --first --kind chip [--url http://127.0.0.1:20000] [--out DIR]       # exit 0 = no FAIL; --no-evict if anything else uses the server
#    -> contract.json (idle_roundtrip, first_request / warmup_request, first_real_request_ms, new_calibration_ms, jpeg_vs_npy_on_this_server, sample_vs_reference, transports, history_effect, info, streams_after)
# 4. the chip-free rehearsal of step 3 (no chip, host port 20011): 
scripts/autoware/bevdet_contract_check.sh --rehearse --model reference|stub [--mutate frame0,noreset,noevict,labels,wrongmodel,sortscore] [--out DIR]
# 5. tests
python3 scripts/autoware/test_compare_bevdet.py ; python3 scripts/autoware/compare_detections.py --selftest --no-ros ; python3 scripts/autoware/ref_bevdet_cpu.py --selftest
python3 scripts/autoware/bevdet_jpeg_sensitivity.py --selftest ; python3 scripts/autoware/bevdet_contract_check.py --selftest
```

Notes for the harness and the patch: a TT replay output compares directly (the node copies the FRONT stamp: stamps equal the reference's and TensorRT's); run the TT node at `score_threshold 0.1` for the accuracy pass (the 0.2 band is applied by the tool); the recorder directory form (`bboxes.jsonl`) needs no ROS but carries no format information; the contract check wants the chip server's `/info` runtime defaults to equal the node's YAML (it compares them: C2).
