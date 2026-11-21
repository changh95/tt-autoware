# Phase 0 data: Autoware samples, ML models, PandaSet subset

Part of the Phase 0 record, see `README.md` for the overall status. Verified by an independent pass (see the last section).

Status: complete for Phase 0. Everything below was observed on Machine 1 on 2026-11-20. Statements are tagged
**[observed]** (a command was run here), **[source]** (read from the pinned source), **[recon]** (from the earlier
recon, not re-run) or **[inferred]**. Machine-specific paths are written with the variables from `scripts/env.sh`
(`$AUTOWARE_DATA`, `$TTAW_DATA`); on Machine 1 they are `~/autoware_data` and `~/data/tt-autoware`.

No data, weights or logs are in the git repository. Everything lives under `$AUTOWARE_DATA`, `$TTAW_DATA` and `~/ttaw-phase0`.

## 1. Summary

| Item | Where | Size | Integrity | Status |
| --- | --- | --- | --- | --- |
| Autoware sample maps (planning, rosbag replay) | `$AUTOWARE_DATA/maps/` | 34,628,434 B | zip sha256 verified (2 of 2) | done (D0) |
| Autoware sample rosbag (no images) | `$AUTOWARE_DATA/recordings/bags/sample-rosbag/` | 275,438,314 B | zip sha256 verified | done (D0) |
| Autoware ML bundles (5, pinned tags) | `$AUTOWARE_DATA/ml_models/` | 600,023,679 B | size + sha256 vs Hub (5 of 5) | done (D0), re-verified today |
| PandaSet subset, sequences 019 and 090 | `$TTAW_DATA/pandaset/` | 866,640,745 B (1,488 files) | CRC32 vs zip central directory (twice), `sha256sum -c`, layout check, pickle scan CLEAN | done (D1) |

Disk: `$AUTOWARE_DATA` 910,090,427 B (869M) when the data stage finished, plus `$TTAW_DATA` 830M. TensorRT engines and their `*.json` sidecars were added later next to the ONNX files under `ml_models/` (about 230 MB in the end, see `autoware.md`). They are host and TensorRT specific build products: `fetch_ml_models.sh` ignores them, never copy them to another machine.

Scripts (all in `scripts/data/`, idempotent, no sudo): `fetch_autoware_samples.sh`, `fetch_ml_models.sh`,
`check_ml_model_paths.py` (D0); `pandaset_extract.py`, `scan_pickles.sh`, `scan_pickles.py`, `pandaset_inspect.py` (D1).

## 2. Conventions: what the Autoware stages mount

- `scripts/autoware/run.sh` mounts `$AUTOWARE_DATA` read-write at `/root/autoware_data` and runs as container root with
  `HOME=/root` (the host uid 1000 in rootless Docker), so Autoware's default `data_path` (`$(env HOME)/autoware_data/ml_models`)
  resolves correctly without extra arguments. (The official Autoware docker image convention is `/home/aw/autoware_data` for user
  `aw`; this project bypasses that user because it cannot write the host-owned bind mounts.)
- `data_path` is `/root/autoware_data/ml_models` (Autoware's default is `$HOME/autoware_data/ml_models`, not `$HOME/autoware_data`).
- `map_path:=/root/autoware_data/maps/sample-map-rosbag` for the logging simulator,
  `.../maps/sample-map-planning` for the planning simulator. `~` cannot be used in `map_path`.
- Bag: `ros2 bag play /root/autoware_data/recordings/bags/sample-rosbag -s sqlite3` (rate: see `autoware.md`; the Autoware docs use `-r 0.2`).
- `ml_models` must be writable: TensorRT engines are written next to the ONNX (diffusion planner:
  `<onnx_stem>_batch<N>_<precision>.engine`) or relative to `model_path` (CenterPoint:
  `pts_voxel_encoder.engine`, `pts_backbone_neck_head.engine`). Verified in source for those two, and observed for YOLOX too (its engines appear under `ml_models/tensorrt_yolox/`).
- PandaSet: mount `$TTAW_DATA/pandaset` read-only, for example `-v "$TTAW_DATA/pandaset:/data/pandaset:ro"`.

## 3. Autoware sample assets (D0)

Source: `https://autoware-files.s3.us-west-2.amazonaws.com` (same URLs and sha256 as the upstream ansible role
`demo_artifacts`). `scripts/data/fetch_autoware_samples.sh` downloads, verifies the zip sha256 BEFORE extraction,
extracts, and `chmod -R a+rX` (the rosbag map's `pointcloud_map.pcd` ships mode 0600). A stamp per asset makes re-runs a no-op (0.019 s).

| Asset | Zip bytes | Zip sha256 | Extracted |
| --- | --- | --- | --- |
| `maps/demos/sample-map-planning.zip` | 15,888,534 | `5536fce7bb8db7688fdf94ec004118b898637ad0d5b6175108b10989dd6e93b9` | `maps/sample-map-planning/{lanelet2_map.osm,pointcloud_map.pcd,map_projector_info.yaml,map_config.yaml}`; MGRS 54SVE (Kashiwanoha) |
| `maps/demos/sample-map-rosbag.zip` | 3,069,199 | `07e2da0b0bf12e2324f7083c2ce5556fb8044c50cef1da6428ab9084c3903bc8` | `maps/sample-map-rosbag/{lanelet2_map.osm,pointcloud_map.pcd,map_projector_info.yaml}`; MGRS 54SUE (use each map only with its own scenario) |
| `recordings/bags/demos/sample-rosbag.zip` | 202,493,259 | `5f9d36353393b3d249212153c19049822b1298db56512aa045b4f7f6fc37cf88` | `recordings/bags/sample-rosbag/{metadata.yaml,sample-rosbag_0.db3}` |

The sample rosbag [recon, quick_check and message count re-checked in D0]: rosbag2 sqlite3 (version 5, written by
Humble), 8,262 messages, 29.87 s. Topics: `/clock`, `/sensing/gnss/ublox/*`, `/sensing/imu/tamagawa/imu_raw`,
`/sensing/lidar/{left,right,top}/velodyne_packets` (raw `VelodyneScan`), `/vehicle/status/*`. **No camera, no
PointCloud2, no TF, no `/localization/*`.** It serves CenterPoint (and localization with an initial pose); it is useless
for camera models. The `steering_status` type string lacks `/msg/`, so check that the container can open it.
Its publisher states no licence (legal-review item).

## 4. ML artifacts (D0)

Hugging Face `AutowareFoundation/<repo>` at the tags pinned by the upstream ansible role, fetched with the `hf` CLI by
`scripts/data/fetch_ml_models.sh` (`--verify-only` re-checks size and sha256 against the Hub). No token needed; all five repos are public, ungated, tagged apache-2.0.

| Bundle | Tag | Hub commit | Files | Size | Role |
| --- | --- | --- | --- | --- | --- |
| `diffusion_planner` | v5.0 | 423efde67f54 | 9 | 118.9 MB | core (Phase 2 baseline), installed as `diffusion_planner/v5.0` |
| `lidar_centerpoint` | v4.1 | 494c8171def4 | 19 | 74.2 MB | core, `{base,tiny,sigma,short_range}/` |
| `tensorrt_yolox` | v1.0 | 424d6b9cb94c | 16 | 238.2 MB | core |
| `traffic_light_fine_detector` | v3.0 | 3f0616ffda0c | 8 | 107.4 MB | optional |
| `traffic_light_classifier` | v4.0 | 527c4905afd8 | 14 | 61.2 MB | optional |

Total 600,023,679 B (about 0.6 GB; the earlier briefing figure of 2.62 GB was wrong for these tags). The checker
`check_ml_model_paths.py` resolved 42 distinct model paths from the launch and param files at universe 9ceaccf and autoware_launch f8385426: 42 of 42 exist.
Caveats: the stock logging simulator also starts the traffic-light stack, which is why the optional bundles are installed (switching it off with
`use_traffic_light_recognition:=false` was verified later at run time, see `autoware.md` part 4); and `diffusion_planner.launch.xml` defaults `data_path` inconsistently, so standalone launches must pass `data_path:=<ml_models>`.

## 5. PandaSet subset

### 5.1 Source and provenance

PandaSet's official download route is dead (pandaset.org DNS broken, the Scale pages return 404). The only verified source is the
**unaffiliated** Hugging Face mirror `georghess/pandaset`, one file `pandaset.zip`, public and ungated, which honours HTTP Range.

| Field | Value [observed 2026-11-20] |
| --- | --- |
| Repo / revision (pinned) | `georghess/pandaset` @ `e2e123aea3b3132c67f4b395ec6120f63e190271` (last modified 2024-04-25) |
| File | `pandaset.zip`, 44,520,528,731 B |
| Published sha256 (Hub LFS oid = `x-linked-etag`) | `6e2f978fe8e98a8708ca00acae86415096868eccc2effe9826db57514582433e` |
| Xet hash | `89e5c639d294ae849ba026653cc1e839a1b31ac10497547cea56da6d46d57607` |
| Archive | 75,758 entries, 103 sequences (ids 001 to 158, non-contiguous), 44.73 GB uncompressed |
| Per sequence | 359.5 MB (063) to 475.8 MB (124), mean 434.3 MB; 76 of 103 have semantic segmentation |
| Hub license tag | `cc-by-4.0` (the tag omits the Dataset Terms, see 5.6) |

**The full-zip sha256 was deliberately not recomputed** (it would need all 44.5 GB). What is checked instead, in order:

1. The HEAD of the pinned revision must report the expected size, LFS sha256 and `x-repo-commit`, or the tool aborts (the revision is immutable, so any drift is an error).
2. Every Range response must be HTTP 206 with a consistent `Content-Range` total (a server ignoring Range would otherwise stream 44.5 GB into memory).
3. Each member is inflated (bounded) and its size and CRC32 must equal the zip central directory entry. CRC32 catches corruption, not tampering.
4. A second pass re-reads every file from disk and re-checks size and CRC32, then records sha256 per file in `SHA256SUMS`. That sha256 is a local trust-on-first-use record (usable with `sha256sum -c`), not proof of authenticity.

### 5.2 Extraction

```bash
source scripts/env.sh
python3 -I scripts/data/pandaset_extract.py --seq 019 090 --dry-run   # central directory only (about 2.5 s)
python3 -I scripts/data/pandaset_extract.py --seq 019 090             # fetch + verify (125 s, 8 workers)
python3 -I scripts/data/pandaset_extract.py --seq 019 090 --verify [--offline]
python3 -I scripts/data/pandaset_extract.py --list                    # every sequence in the archive
```

019 and 090 are the pair the p150 authors validated (CenterPoint on both, BEVFormer on 019). The tool is stdlib only, takes an
exclusive lock, refuses unsafe member paths and symlink entries, resumes per file, re-fetches a file whose size or CRC32 is wrong, and merges new sequences into the same manifest.
Measured: 866.6 MB written (862.9 MB over the wire; compression types stored 94, deflate 1,394) in 125 s.

Failure injection [observed]: one flipped bit, one truncated file and one deleted file were all flagged by `--verify`
(online and offline, exit 1) and repaired by a plain re-run; a second plain re-run fetched 0 files.

### 5.3 Layout and sizes

The zip's leading `pandaset/` directory is stripped, so the dataset directory holds the sequences directly (this is what the
devkit and pandaset2bag take as `--dataset-dir`). Provenance sits OUTSIDE it.

```
$TTAW_DATA/pandaset/<seq>/
    LICENSE.txt                                   (Dataset Terms, 5,507 B, sha256 b198d2cb...cdcf7, identical in both)
    camera/{front,front_left,front_right,left,right,back}_camera/{00..79.jpg, intrinsics.json, poses.json, timestamps.json}
    lidar/{00..79.pkl.gz, poses.json, timestamps.json}
    annotations/cuboids/00..79.pkl.gz
    annotations/semseg/{00..79.pkl.gz, classes.json}
    meta/{gps.json, timestamps.json}
$TTAW_DATA/pandaset.provenance/{provenance.json, manifest.json, SHA256SUMS, pickle-scan.json}
```

| Sequence | Files | Bytes | cameras | lidar | cuboids | semseg | meta + LICENSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 019 | 744 | 450,762,950 | 122,040,042 (498 files) | 323,676,561 (82) | 2,263,347 (80) | 2,764,472 (81) | 13,021 + 5,507 |
| 090 | 744 | 415,877,795 | 117,003,512 (498) | 294,915,701 (82) | 1,650,023 (80) | 2,290,053 (81) | 12,999 + 5,507 |
| total | 1,488 | 866,640,745 | | | | | |

Record hashes: `SHA256SUMS` `b134a17f95d13b6328dc580c58af1a6069b18da6140bd70f4e344504190205ea`, `manifest.json`
`58daf1aa5544faa521e8320db83bbee7669f4e6907bed1cd7461c383bbebdc15` (both depend only on file content).
Layout check [observed]: 6 cameras x 80 frames, all 1920x1080 and whole JPEGs; every side json has 80 entries; lidar stamps monotonic at 9.999 Hz (019) and 10.001 Hz (090) over 7.9 s; semseg present in both.

### 5.4 Measured facts about the data (static, no unpickling)

`scripts/data/pandaset_inspect.py` (numpy only) cuts the raw buffers out of the pickle opcode stream and asserts the layout it relies on. Results over frames 0, 20, 40, 60, 79 of both sequences:

| Fact | Value |
| --- | --- |
| Cloud layout | two buffers per file: float64 (5, N) = `x y z i t`, int64 (N) = `d` |
| Points per frame | 146,867 to 174,148 over all 160 frames (independent count; the five-frame sample gave 150,804 to 170,904). `d=0` (spinning Pandar64) about 96k to 107k, `d=1` (forward solid-state PandarGT) 49,594 to 68,569 |
| Frame of the points | **world frame**; world origin = lidar pose at frame 0 (`(0,0,0)` in both sequences); `p_sensor = R^T (p_world - t)` with the `(w,x,y,z)` pose of `lidar/poses.json` |
| Sensor axes | x right, y forward, z up (100% of the `d=1` points have y > 0 in this frame) |
| Intensity | integer-valued 0 to 255 (stored as float64), mean about 11 to 22; NOT scaled to [0,1] |
| Per-point time `t` | absolute Unix seconds. Relative to `lidar/timestamps.json[frame]`: `d=0` -0.101 to +0.002 s, `d=1` -0.155 to +0.082 s (independent check over all frames; do not merge the two sensors into one range) |
| Pose-frame origin vs road | RANSAC ground plane (Pandar64, r 4 to 25 m): 0.199 to 0.396 m below the origin (median 0.289 m, n = 9 frames; one outlier 0.992 m at 090 frame 60 with 5.4 deg tilt) |
| Cameras | optical frames are OpenCV (front: x=(1,0,0), y=(0,0,-1), z=(0,1,0) in the lidar-pose frame); positions z = +1.54 to +1.82 m above the pose origin; yaw of the optical axis: front 0, front_left +58, front_right -57, left +92, right -88, back 178 deg |
| Camera extrinsic stability | rotation drift <= 0.010; position drift 0.00 to 0.02 m (019), 0.06 to 0.35 m (090, which accelerates 14 to 17.5 m/s): use a per-camera median |
| Timing | 80 frames at 10 Hz, 7.9 s; camera stamps precede lidar stamps by 0.050 s |
| Intrinsics | `fx, fy, cx, cy` only (front fx = 1970.01, cx = 970.0, cy = 483.3; side cameras fx about 930.45); no distortion terms |
| `meta/gps.json` | per frame `lat, long, height, xvel, yvel`; `xvel` is about 0 and `yvel` is the speed (019: 10.5 to 11.4 m/s, 090: 13.9 to 17.5 m/s), so the velocities look body-frame [inferred] |
| Scenes | 019: San Francisco waterfront street, 87.2 m travelled; 090: Silicon Valley arterial, 129.9 m travelled |

**This corrects an assumption in the recon (F20):** the converter's `ego_vehicle` / lidar-pose origin is not the roof lidar about 1.8 m above the road.
It is a ground-referenced ego point about 0.3 m above the road, with the cameras 1.5 to 1.8 m above it. A `base_link` shift of -1.8 m would be wrong; at most about -0.29 m puts the road at z = 0.

### 5.5 Pickle safety

The lidar and annotation `*.pkl.gz` files are gzipped pickles of pandas DataFrames from a third-party mirror. Unpickling executes code, so **nothing is ever unpickled in Phase 0**.

```bash
scripts/data/scan_pickles.sh            # selftest first, then the real scan; exit 0 = CLEAN
scripts/data/scan_pickles.sh --selftest # negative controls only
```

The wrapper creates an isolated venv (`~/ttaw-phase0/venv/scan`, Python 3.12.13, `picklescan==1.0.5`, `fickling==0.1.13`, nothing else) and runs `scan_pickles.py`, which takes three independent views of every file and reports the strictest:

1. Own stdlib opcode pass (`pickletools.genops`): every GLOBAL / STACK_GLOBAL / INST target (STACK_GLOBAL arguments resolved through the memo, fail-closed to UNRESOLVED), plus EXT / PERSID opcodes, concatenated streams and parse errors. Each `(module, name)` must be in an exact-pair allowlist reviewed by hand (default-deny, no wildcards).
2. picklescan API (`scan_pickle_bytes`): no dangerous global, no scan error, and its global set must equal view 1.
3. fickling API: every callable it reports must be an allowlisted name (its severity is always LIKELY_UNSAFE for pandas/numpy, which is expected and ignored).

**Trap:** `picklescan -p <dir>` ignores `*.pkl.gz` (its extension list has no `.gz`) and prints `Scanned files: 0`. The wrapper gunzips (bounded to 256 MiB) and calls the API instead, and cross-checks the scanned count against the extractor manifest.

Result [observed, 2026-11-20T10:49:14Z]: **480 files scanned in 11.6 s, verdict CLEAN.**

| Category | Files | gz | raw |
| --- | --- | --- | --- |
| lidar | 160 | 618.6 MB | 1,219.1 MB |
| annotations/cuboids | 160 | 3.9 MB | 11.8 MB |
| annotations/semseg | 160 | 5.1 MB | 203.3 MB |

Pickle protocol 3 in all 480. Nine distinct globals, each in all 480 files, all allowlisted: `builtins.slice`, `numpy.dtype`, `numpy.ndarray`,
`numpy.core.multiarray._reconstruct`, `pandas.core.frame.DataFrame`, `pandas.core.indexes.base.Index`, `pandas.core.indexes.base._new_Index`,
`pandas.core.indexes.range.RangeIndex`, `pandas.core.internals.managers.BlockManager`. Opcode totals: GLOBAL 4,320, NEWOBJ 960, REDUCE 7,360, BUILD 5,440. No `os`, `subprocess`, `builtins.eval/exec`, `numpy.load` or `pandas.read_pickle` anywhere.

Negative controls: 11 of 11 verdicts correct (a benign `slice` pickle passes; `os.system` via GLOBAL, `builtins.eval` via STACK_GLOBAL, `os.system` via memo-recalled STACK_GLOBAL arguments, an unresolved STACK_GLOBAL, EXT1, a second concatenated stream, `pandas.read_pickle`, `numpy.load`, a truncated stream and a non-gzip file are all flagged).

Residual risk, stated plainly: the scan proves what the pickles import, not that pandas' `__setstate__` is harmless on hostile state.
Rules for Phase 3: never use `pandas.read_pickle`, the devkit `DataSet` or `pickle.load` on these files in the main environment. Either read the two raw buffers statically
(as `pandaset_inspect.py` does, asserting the layout) or use a restricted `Unpickler` whose `find_class` allows only `scan_pickles.ALLOWED`, in a throwaway no-network container. Re-run the scan after every new extraction.

### 5.6 Licence, obligations and attribution

Governing text: the `LICENSE.txt` in each sequence (the "Dataset Terms of Use" of Scale AI, Inc. and Hesai Photonics Technology Co., Ltd., the "Licensors"). The data are
provided under **CC BY 4.0 with the additional Dataset Terms; where the two conflict, the Dataset Terms control.** The Hub tag `cc-by-4.0` alone is therefore incomplete.
The archived official page described the data as available for both academic and commercial use [recon]. This is a summary of the obligations, not legal advice.

| Obligation | What it means for this project |
| --- | --- |
| Attribution (CC BY 4.0 s.3) | Keep: creator identification, a copyright/licence notice, a link to the licence, the disclaimer notice, a link to the material where reasonably practicable, and an indication that the material was modified (and of earlier modifications). Any reasonable manner is allowed for the medium. |
| Derivatives | Converted bags, subsampled frames, renders and model overlays are "data derived from the Datasets" and carry the same terms. State that they were modified. |
| Privacy | You may not use the data to identify or invade the privacy of any person whose personal data was incidentally collected, even if otherwise legal. Removal requests go to privacy@scaleapi.com. **The camera JPEGs are not anonymised** (a legible licence plate and pedestrians are visible in 019 front_camera frame 40). |
| No publicity rights | No name, trademark, official mark, emblem or logo of Scale AI or Hesai, and nothing that represents or implies an association or affiliation, except the names needed for the CC BY attribution. No logos, no "powered by Hesai", no endorsement language. |
| Termination | The Licensors may terminate access to all or any part of the Datasets at any time, with or without cause or notice, effective immediately. Warranty disclaimers, indemnity and liability limits survive. |
| Indemnification | You indemnify the Licensors against claims arising from your use, your access, your violation of the terms, or infringement by you. |
| Law and venue | California law; state or federal courts of San Francisco. |
| Miscellaneous | You are responsible for compliance with privacy, data-protection, security and export-control law in your use and publication; the Licensors may amend the terms (and promise notice); you may not assign the terms. By downloading you accept on behalf of your organisation. |

Status of the source: pandaset.org and the Scale terms page are dead, so the canonical URL for the terms and for amendment notices no longer exists
(the per-sequence `LICENSE.txt` and an archived copy are the only record). The mirror says "I am not affiliated with the creators of PandaSet (Scale and Hesai)", and whether it may redistribute the data is **unreviewed: it is on the planned legal-review list** together with
the Autoware sample rosbag and maps, whose publisher states no licence. Practical rules until that review: do not re-host PandaSet data or derived bags publicly; do not show camera frames in booth
material without a decision (lidar-only renders avoid the privacy question); avoid Hesai product names in promotional text.

**Attribution text for booth material (use verbatim; keep the model outputs clearly separate from the data):**

> Contains PandaSet data by Scale AI, Inc. and Hesai Photonics Technology Co., Ltd., licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) together with the PandaSet Dataset Terms of Use. Source: https://huggingface.co/datasets/georghess/pandaset (unofficial mirror of https://pandaset.org). The data were modified: converted to ROS 2 messages, subsampled and overlaid with model output. Scale AI and Hesai are not affiliated with and do not endorse this work.

Long form for READMEs and papers: add the citation P. Xiao et al., "PandaSet: Advanced Sensor Suite Dataset for Autonomous Driving", 2021 IEEE International Intelligent Transportation Systems Conference (ITSC), pp. 3095-3101, doi:10.1109/ITSC48978.2021.9565009.

## 6. Phase 3 converter contract

Scope: what the converter step must produce. No bag has been written yet (Phase 3 needs custom remap and TF code); nothing in this section was run end to end.
**Update 2026-11-22 (Phase 3):** the converter now exists (`scripts/autoware/pandaset_to_bag.py`), bags were written and replayed, and the lidar bags were consumed by the real CenterPoint nodes; the sentence above is the state at Phase 0. This section stays as the contract the converter was built from; where the build found a statement wrong or settled an open item it is marked **[Phase 3]** inline (details and evidence: `docs/phase3/README.md`, sections 10 and 14).
Source tags: **[measured]** = section 5.4, **[source]** = read at universe 9ceaccf (the checkout kept at `~/ttaw-phase0/tmp/universe-9ceaccf-shallow`), **[recon]** = earlier recon, **[inferred]** = reasoning, to be confirmed in Phase 3.

### 6.1 Why a converter is needed

The off-the-shelf PandaSet converter (`bplus-group/pandaset2bag` v1.3.4, MIT, rosbags 0.10.7, sqlite3 bags) emits `/panda/ego_vehicle/*`, `world -> ego_vehicle`, no `/clock`, no `base_link`, no `map`, no `/nuscenes/*`
[recon]. Autoware needs `base_link`, `map`/`world`, a localization stream and, for BEVFormer, the nuScenes topic contract. No ready-made converter produces that. The converter must also never unpickle (rules in 5.5).

### 6.2 Common to both tracks

| Item | Requirement |
| --- | --- |
| Output | one rosbag2 per sequence; sqlite3 `.db3` for the Humble image (the format `ros2 bag play -s sqlite3` reads); type strings with `/msg/`; a custom `autoware_localization_msgs/msg/KinematicState` definition must be registered in the writer's typestore [inferred] |
| Time base | `header.stamp` = `lidar/timestamps.json[frame]` (Unix s, mid-sweep) for lidar, TF, odometry; camera images and camera_info use the camera's own stamp (0.050 s earlier) [measured] |
| `/clock` | `rosgraph_msgs/msg/Clock`, continuous (the logging simulator hard-sets `use_sim_time:=true`); pandaset2bag writes none, or play with `--clock` [recon] |
| Frames | `map` (identity to `world`), `world` (PandaSet world; origin = lidar pose at frame 0), `base_link` (Autoware: x forward, y left, z up) |
| `/tf_static` | `map -> world` identity; `base_link -> LIDAR_TOP`; `base_link -> CAM_*` (camera track) |
| `/tf` | `world -> base_link` at every lidar stamp (10 Hz), from `lidar/poses.json`: the pose frame is x right / y forward, so `q_world_base = q_world_lidar * Rz(+90 deg)`; translation = pose position, optionally with a z offset of about -0.29 m so the road is at z = 0 (make it a parameter, default 0) [measured, inferred] |
| Ego state | `/localization/kinematic_state` (`nav_msgs/msg/Odometry`, frame `map`, child `base_link`) and `/localization/acceleration` (`geometry_msgs/msg/AccelWithCovarianceStamped`) at 10 Hz; velocity from `meta/gps.json` (body frame: forward = `yvel`, left = `-xvel`) or finite differences [recon, inferred] |
| Launch assumption | `sensing:=false localization:=false` with the bag played `--clock`; PandaSet has no Lanelet2 or PCD map, so a dummy map or map-free options are needed [recon] |
| Duration | 7.9 s per sequence, 80 frames. A booth loop needs stitching or a clean restart handling for the TF/clock jump [open] |

### 6.3 Lidar track (CenterPoint)

| Topic | Type | Frame | Rate | Content |
| --- | --- | --- | --- | --- |
| `/sensing/lidar/concatenated/pointcloud` | `sensor_msgs/msg/PointCloud2` | `base_link` | 10 Hz | one cloud per frame (default input of `object_recognition_lidar.launch.xml`) [source] |

Required point layout [source: `lib/centerpoint_trt.cpp` L224, `point_type.hpp`]: exactly `PointXYZIRC`, `point_step = 16`: `x`, `y`, `z` FLOAT32 at offsets 0, 4, 8; `intensity` UINT8 at 12; `return_type` UINT8 at 13; `channel` UINT16 at 14. Any other layout makes the node log
"Expected PointXYZIRC (point_step 16)..." and skip the frame. Conversion per point: `p_world -> p_sensor = R^T (p_world - t)` with the lidar pose, then the fixed rotation to `base_link` (x_b = y_sensor, y_b = -x_sensor, z unchanged); `intensity` = the raw 0..255 value cast to uint8 (do not scale to [0,1]; the kernel casts it to float unscaled); `return_type` = 0; `channel` = 0 (no ring in PandaSet).
Which points: default Pandar64 only (`d = 0`); the p150 CenterPoint card's PandaSet frame (213,007 points for 2 sweeps) matches 2 x about 106k, which is `d = 0` alone, whereas `d = 0 + 1` would be about 340k [inferred]. Keep `d = 1` as an option.
CenterPoint also needs TF `map -> base_link` at the cloud stamps: densification uses `world_frame_id: map`, `num_past_frames: 1` [source]; the tracker needs it too [recon].
Per-point `t` is available (absolute seconds) if deskewing is ever wanted; it is not needed for CenterPoint.

### 6.4 Camera track (BEVFormer)

| Topic | Type | Frame | Rate | Content |
| --- | --- | --- | --- | --- |
| `/nuscenes/CAM_FRONT/image`, `_FRONT_LEFT`, `_FRONT_RIGHT`, `_BACK`, `_BACK_LEFT`, `_BACK_RIGHT` | `sensor_msgs/msg/Image` | the camera frame (same name) | 2 Hz | 1920x1080, `bgr8` (node calls `cv_bridge::toCvShare(msg, "bgr8")`) [source] |
| `/nuscenes/CAM_*/camera_info` | `sensor_msgs/msg/CameraInfo` | same | 2 Hz | `K` from `intrinsics.json` (`fx, fy, cx, cy`), `D = 0`, `plumb_bob`, 1920x1080 |
| `/nuscenes/can_bus` | `autoware_localization_msgs/msg/KinematicState` | `world` | 2 Hz | pose (position + orientation w,x,y,z), twist linear and angular, accel linear; same stamp as the lidar frame [source: `extractCanBusFromKinematicState`]. **[Phase 3]** the node writes twist.linear to can_bus[7:10], twist.angular to [10:13] and accel.linear to [13:16], whereas BEVFormer's training layout is accel, rotation rate, velocity: a client that talks to the TT server must map the fields (`ego.accel` = can_bus[7:10], `ego.rotation_rate` = [10:13], `ego.velocity` = [13:16]) |

- The node synchronises 6 images + can_bus with an ApproximateTime policy (queue 10, 7 inputs) [source].
- TF it looks up [source]: static `base_link <- <camera_info frame_id>` at Time(0); static `base_link <- LIDAR_TOP` (waits 1 s); dynamic `world -> base_link` at `this->now()` (waits 0.5 s). Frames `world`, `base_link`, `LIDAR_TOP` are hard-coded. Output boxes come out in frame `LIDAR_TOP`.
- Subsample images, camera_info and can_bus to 2 Hz (every 5th frame, 16 key frames per sequence): BEVFormer was trained on 2 Hz key frames [recon]. **Keep `/tf` and `/clock` at the full 10 Hz**: the node asks for `world -> base_link` at its own clock, so sparse TF would fail the lookup [inferred from the source, not run]. **[Phase 3]** the converter's key frames are frames 1, 6, ..., 76 (not 0, 5, ...), because the camera stamp of frame 0 is 50 ms before the first TF; the node subscribes to the images only after ALL six `camera_info` (first message per camera, QoS depth 1) and the static `base_link <- LIDAR_TOP` have arrived, so `camera_info` should be published earlier than the first key frame; a lookup at the node's `now()` (the cloud arrives 50 ms after its stamp) fails immediately and needs the node's 0.5 s wait.
- Camera slot mapping (geometric, inferred): `front -> CAM_FRONT`, `front_left -> CAM_FRONT_LEFT`, `front_right -> CAM_FRONT_RIGHT`, `left -> CAM_BACK_LEFT`, `right -> CAM_BACK_RIGHT`, `back -> CAM_BACK`. The measured optical-axis yaws (+92 and -88 deg for the side cameras versus nuScenes +-110 deg, a narrow 52 deg front lens versus the nuScenes front camera) differ from the nuScenes rig, so feed the REAL extrinsics through TF; the model reads them from there.
- Static camera TF: `T_base_cam` = per-camera median over all 80 frames of `inverse(T_world_base[f]) * T_world_cam[f]` (optical frame is already OpenCV, so no extra optical rotation) [measured]; expect up to 0.35 m of noise in 090.
  **[Phase 3 correction]** this recipe is biased by the 50 ms offset between the camera stamp and the lidar stamp: the vehicle moves 0.55 m (seq 019, 11 m/s) and 0.82 m (seq 090, 16 m/s) in that time. The converter first interpolates the lidar pose to each camera stamp (lerp + slerp, frame 0 skipped) and then takes the median / SVD-projected median: the interpolated CAM_FRONT x is 0.855 m in both sequences (the same rig), the naive pairing gives 0.307 m (019) and 0.013 m (090).
- `LIDAR_TOP`: virtual, x right / y forward / z up. Choose its pose relative to `base_link` explicitly: the pose frame itself (`Rz(-90 deg)` from `base_link`, zero translation) is the natural default; the p150 package's convention is about 1.84 m above the road, and the right value is an open decision [recon, open]. **[Phase 3]** the converter default is the pose frame itself (translation (0, 0, -M) in `base_link` for a base_link z offset M, rotation `Rz(-90 deg)`); `--lidar-top-xyz` overrides it (for example `0 0 1.84`); the TT BEVFormer package's own PandaSet sample puts the virtual `LIDAR_TOP` 1.84 m above the road, so the height is still an open decision.
- Expectations: 22 of 63 published boxes matched the 78 annotations on 019 frame 40 in the p150 card, so judge TT versus TensorRT agreement on identical input, not accuracy against PandaSet labels [recon].

### 6.5 Open items for Phase 3

1. `base_link` height (0 versus -0.29 m) and `LIDAR_TOP` pose; confirm by running both models on the converted frames.
2. CenterPoint input sensors (`d = 0` only versus both) against the p150 card's frame 40 result.
3. Whether the loop-play of a 7.9 s bag works, or whether the converter should stitch repeats with continuing time and pose. **[Phase 3, partly resolved]** `ros2 bag play -l` (26 s, 3 seams) keeps TF working (258 of 258 lookups, including the first 3 clouds after every seam) but `/clock` and the cloud stamps jump back at every seam, so the first frame of each loop sees a backwards stamp (the TT node sends `reset=true` then); comparisons stay single-pass; no stitching was implemented.
4. rosbags typestore for `KinematicState`, and whether the Autoware container opens a bag with those types. **[Phase 3, resolved]** registered in the typestore from the `autoware_msgs` definition; rosbags writer version 8 (version 9 is unreadable by Humble); `ros2 bag info` / `play` and a subscriber in the `--no-gpu` container read all bags, the custom type included.
5. Annotations (`cuboids`, `semseg`) are not needed for the TT-versus-TensorRT comparison; decide whether to convert cuboids to `DetectedObjects` for a ground-truth overlay (read them statically, never unpickle).

## 7. Re-verify everything

```bash
source scripts/env.sh
scripts/data/fetch_autoware_samples.sh                  # no-op when stamps match
scripts/data/fetch_ml_models.sh --verify-only
python3 -I scripts/data/pandaset_extract.py --seq 019 090 --verify
(cd "$TTAW_DATA/pandaset" && sha256sum -c --quiet ../pandaset.provenance/SHA256SUMS)
scripts/data/scan_pickles.sh
python3 -I scripts/data/pandaset_inspect.py --root "$TTAW_DATA/pandaset" --seq 019 090   # needs numpy
```

## 8. Risks and open questions

- Legal: mirror redistribution status, Dataset Terms that can be terminated at any time, no live canonical copy of the terms, unanonymised camera frames, Hesai product names in promotion, Autoware sample bag/maps without a stated licence.
- Integrity: the zip sha256 is not independently recomputed (by design); CRC32 plus the pinned revision are the checks.
- Pickle residual risk as in 5.5; keep unpickling out of the main environment.
- The 0.29 m pose-frame offset and the camera slot mapping come from static analysis; confirm in Phase 3.
- Not run (state at Phase 0): the converter, pandaset2bag, any ROS 2 playback of these data, TensorRT engine builds on the sample data. **[Phase 3]** the converter was written and run, the bags were played back in the Autoware container and consumed by the TensorRT and TT CenterPoint nodes (`docs/phase3/README.md`); the camera bags were played back to a subscriber only; the PandaSet engine builds stay not run.

## Appendix A. ML model path mapping and what the Phase 0 exit criterion needs

### Resolved mapping: package -> param path -> file on disk (data_path = `$AUTOWARE_DATA/ml_models`)

Generated and checked by `scripts/data/check_ml_model_paths.py` (42 distinct paths, 105 launch/param files scanned, 0 missing).

| Package | Param / launch arg (default) | File on disk (below data_path) | Bytes |
|---|---|---|---|
| autoware_diffusion_planner | `model.base_model_directory = $(var data_path)/diffusion_planner/v5.0` (same value in autoware_planning_config) | `diffusion_planner/v5.0/` | dir |
| | `model.args_filename` | `diffusion_planner/v5.0/diffusion_planner.param.json` | 109,201 |
| | `multi_step_model.encoder_onnx_model_filename` | `diffusion_planner/v5.0/diffusion_planner_encoder.onnx` | 30,156,777 |
| | `multi_step_model.decoder_onnx_model_filename` | `diffusion_planner/v5.0/diffusion_planner_decoder.onnx` | 28,595,826 |
| | `multi_step_model.turn_indicator_onnx_model_filename` | `diffusion_planner/v5.0/diffusion_planner_turn_indicator.onnx` | 6,849 |
| | `single_step_model.onnx_model_filename` | `diffusion_planner/v5.0/diffusion_planner.onnx` | 60,024,785 |
| autoware_lidar_centerpoint | `model_path = .../lidar_centerpoint/base` (default `lidar_detection_model:=centerpoint`; `centerpoint/centerpoint_tiny` -> `tiny`) | `lidar_centerpoint/base/` | dir |
| | `$(var model_path)/ml_package.param.yaml` | `lidar_centerpoint/base/ml_package.param.yaml` | 1,595 |
| | `encoder_onnx_path` | `lidar_centerpoint/base/pts_voxel_encoder.onnx` | 7,429 |
| | `head_onnx_path` | `lidar_centerpoint/base/pts_backbone_neck_head.onnx` | 20,140,082 |
| | `class_remapper_param_path` | `lidar_centerpoint/base/detection_class_remapper.param.yaml` | 2,667 |
| | (`*_engine_path`) | `pts_voxel_encoder.engine`, `pts_backbone_neck_head.engine` built on first run, relative to model_path | - |
| | same four files for variants | `lidar_centerpoint/{tiny,sigma,short_range}/...` | present |
| autoware_tensorrt_yolox | `model_path` (yolox.launch.xml / yolox_s_plus_opt) | `tensorrt_yolox/yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls.onnx` | 62,174,009 |
| | `label_path` | `tensorrt_yolox/label.txt` | 57 |
| | `semantic_segmentation_color_map_path` | `tensorrt_yolox/semseg_color_map.csv` | 357 |
| | yolox_tiny.launch.xml | `tensorrt_yolox/yolox-tiny.onnx` | 21,446,789 |
| | yolox_traffic_light_detector / whole-image TL | `tensorrt_yolox/yolox_s_car_ped_tl_detector_960_960_batch_1.onnx`, `car_ped_tl_detector_labels.txt` | 35,794,200 / 50 |
| autoware_traffic_light_fine_detector | `model_path`, `label_path` | `traffic_light_fine_detector/tlr_car_ped_yolox_s_batch_6.onnx`, `tlr_labels.txt` | 35,794,092 / 50 |
| autoware_traffic_light_classifier | car `model_path` (classifier_type 1), ped `model_path` | `traffic_light_classifier/traffic_light_classifier_mobilenetv2_batch_6.onnx`, `ped_traffic_light_classifier_mobilenetv2_batch_6.onnx` | 8,926,648 / 8,885,654 |
| | classifier_type 2 | `traffic_light_classifier/traffic_light_lamp_recognizer_comlops.onnx` | 7,775,783 |
| | labels / lamp recognizer | `lamp_labels.txt` (118), `lamp_labels_ped.txt` (17), `lamp_recognizer_ml.param.yaml` (368) | - |

Referenced by default launch files but not fetched (other models): bevfusion, image_projection_based_fusion, lidar_transfusion, ptv3, tensorrt_bevdet.

Upstream quirk at 9ceaccf: the diffusion planner's own standalone launch defaults `data_path` to `.../ml_models/diffusion_planner`, which combined with its param file would resolve to `.../diffusion_planner/diffusion_planner/v5.0`. The full stack passes `data_path=<ml_models>` explicitly (planning.launch.xml:170), so it is unaffected; for standalone runs pass `data_path:=<ml_models>`.

### Phase 0 exit criterion: core vs optional

- Core (fetch always): diffusion_planner v5.0, lidar_centerpoint v4.1, tensorrt_yolox v1.0 = 431.3 MB.
- Optional: traffic_light_fine_detector v3.0, traffic_light_classifier v4.0 = 168.6 MB. From the launch files (not run): the default logging simulator at this pin starts traffic-light recognition (`use_traffic_light_recognition=true`, `fine_detection`, classifier_type 1), so these ONNX files would be needed by an unmodified launch even though the bag has no images. They are installed. Passing `use_traffic_light_recognition:=false` on the top-level command line skips them: verified at run time with `run_logging_sim.sh --no-traffic-light` (the stack starts and CenterPoint is the only GPU process, see `autoware.md` part 4).
- YOLOX is only reached via camera paths (camera_2d_detector fusion modes, whole-image TL detector); the default lidar-only object recognition loads only CenterPoint.

### Gotchas for later stages

- Container HOME: `run.sh` uses `--user 0:0` (HOME `/root`) and mounts `$AUTOWARE_DATA` at `/root/autoware_data`, so the default `$(env HOME)/autoware_data/ml_models` works. Pass `map_path:=...` explicitly (`~` does not expand there).
- ml_models must be mounted read-write: TensorRT engines are written next to the ONNX (diffusion planner: `<stem>_batch<N>_<precision>.engine`, verified in source) or relative to model_path (CenterPoint). YOLOX engines were observed next to the ONNX too (see `autoware.md`).
- `env.local.sh` used to override `AUTOWARE_DATA`/`TTAW_DATA`/`TTAW_CHIP_LOCK`. Fixed: `scripts/env.sh` now keeps values the caller already set, so `AUTOWARE_DATA=/tmp/x scripts/data/fetch_ml_models.sh` works. For a throwaway tree use a fresh shell (`env TTAW_HOME=... AUTOWARE_DATA=... bash -c 'source scripts/env.sh; ...'`): values left over from an earlier `source scripts/env.sh` in the same shell also count as caller-supplied.
- Since this note was written the assets were exercised by the Autoware stages: the planning simulator with the sample map, the logging simulator with the sample bag and map, and TensorRT 10.8 engines on the RTX 5090 (see `autoware.md`).

## Independent verification

An independent verifier re-checked this track (result: **pass**; of 20 claims 16 were confirmed, 2 refuted (both reporting slips in the stage summaries, see below) and 2 uncertain; none blocking):

- Re-observed: the three sample archive sha256 values, the installed layouts, all 42 model paths resolving at the pinned commits, the five ML bundles bit-exact against the Hub revisions, per-file CRC32 of the whole PandaSet subset against a live zip central directory, 480 pickles clean with two other scanners, repo contains no data, weights or binaries.
- Reproduced independently: the road is about 0.3 m below the lidar-pose origin (not 1.8 m); `picklescan -p` silently skips `*.pkl.gz`; the camera frames are not anonymised (a licence plate is legible in sequence 019 frame 40, so the legal review item stands).
- Corrected in this document after the check: the Hub verification covers 66 files (an earlier summary said 83), the per-frame point-count and per-point-time ranges above, and the byte totals (engines were added to `ml_models/` after the data stage).
- Still untested by the verifier: the whole-zip sha256 of `pandaset.zip`. (The traffic-light override `use_traffic_light_recognition:=false` was verified later at run time, see `autoware.md` part 4; the stock logging simulator starts the traffic-light stack by default and therefore wants the two optional bundles.)
- Script defects found and fixed after the check: see the fix table (M1 to M6) in `autoware.md` part 5.
