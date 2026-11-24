# YOLOX: a one-time server pause after every start (investigation of 2026-11-24)

Written by the lead after the owner unfroze patch `0003`. All numbers come from the runs named below (logs under `$TTAW_HOME/logs/p5_w2/`, `p5_yolox_e1/`, `p5_yolox_e2/`; the probe scripts were throw-away files in a scratchpad, the reusable version is `scripts/tt/ttaw_streamprobe.py`, see `streamprobe.md`).

## The symptom
In session `w2` all three YOLOX replays lost about 0.4 s of detections (76 of 80 outputs, one gap of about 500 ms, one `detection failed: timeout: no reply within 100 ms`), always 2.3 to 2.6 s into the stream. See `results.md` section 4.

## What it is not
- **Not the node or its client.** A stand-alone Python client (`http.client`, one connection, 10 Hz, the same JSON body shape) sees the same thing: on every fresh server boot one request is slow. Five fresh boots out of five.
- **Not the connection.** The 26 to 28 requests before the gap were on one connection and the first one after it opened a new one, but that is what the client does after any timeout. The server log shows the late request was answered on the old connection.
- **Not the model or the chip.** In the slow request the stages the server measures itself (`decode`, `preprocess`, `device`, `postprocess`) are normal: `device` 8.25 ms, `model_call` 12.7 ms. The missing 140 ms sits in the Python code around them (the part of `total` that is not decode and not model call, normally 4 ms), or, in other runs, before the handler starts (round trip 174 ms with server `total` 26.6 ms). One pause, landing in different places.
- **Not frame content.** The slow request is a different bag frame in each run.

## What it is
- **One server thread burns CPU for about 150 ms.** A host-side sampler of `/proc/<pid>/task/*/stat` (every 4 ms) shows one worker thread of the server in state R for the whole stall: 15 user ticks, 0 system ticks (normal: 2 to 3 per 164 ms). All other threads sleep. So it is pure user-space computation, not page faults, not waiting for the device, not the network.
- **It happens once per server process.** 6000 requests at 33 Hz (3 minutes) on a fresh server: one stall of 252 ms at request 42, nothing like it afterwards. A second replay on the same server (`p5_yolox_e1/r2`) was clean.
- **It depends on work done, not on time.** Position of the stall counted from the first request of a fresh boot: 39, 39, 39, 42, 42 (five boots, stand-alone client). After `ttserve smoke -n 64` or `-n 48` the following 130 requests are clean (max 35.6 and 35.2 ms); after `-n 32` the stall still comes (247.6 ms at request 3 of the stream); after 100 real-frame requests it comes at request 42 of those and the stream is clean. Gray images do almost no work and count about 0.4 of a real request (100 gray requests: the stall comes at request 2 of the real frames; 30 gray: at request 28), noise images (expensive to decode) absorb it.
- **Reading.** That is the profile of a Python full garbage collection (allocation-driven, once, CPU-bound in whichever thread allocates when the threshold is crossed, so it can fall inside the handler or before it) in a process that holds a very large heap. **This is an interpretation, not a proof:** the server image cannot be instrumented from here (`ttserve.sh` has no hook for extra mounts or environment, and no `py-spy` or `gdb` is in the container). What is proven: server side, one thread, user-space CPU, once per start, count dependent, removed by a warm-up burst.

## What fixes it
| | Where | Status |
| --- | --- | --- |
| Warm-up burst after every start: about 64 requests of the package sample (9 detections) | our side: `warm_requests` per model in `config/autoware_tt.ini`, sent by `autoware-tt up` and `switch` (`ttserve.sh smoke -n 64`) | measured: fresh server, `smoke -n 64`, then 130 requests: max 35.6 ms. With the real node (`replay_yolox.sh --warmup 80`, 100 ms deadline): 3 of 3 runs 80 of 80 outputs, no timeout, longest output period 104 to 109 ms; control with the default 2 warm-up requests on a fresh server: 76 of 80, gap 496 ms |
| `gc.collect(); gc.freeze()` at the end of the warm-up in the server's lifespan (`tt_yolox/ttaw/server/app.py`, vendored from `common/ttaw`, so every bundle gets it) | the server package, owner's repository | **suggestion, not tested here** (the image cannot be rebuilt from this checkout). Check: fresh boot, no warm-up, `ttaw_streamprobe.py ... --n 130 --fail-over 60` must pass |

The stopgap hides the pause, it does not remove it. A server that restarts under a running node (Down then Up) has the pause again about 40 requests later: one lost output, once per restart.

## What patch `0003` needs
Nothing. The cause is not in the node client, so the unfrozen patch was not changed (its SHA is the same as at tag `p3c-freeze`).

## Not verified
- The garbage collector as the cause (above).
- The other servers (planner, CenterPoint, BEVDet, BEVFormer): their `w2` runs show no such gap, but their first 40 requests after a start may simply fall inside the smoke request or the warm-up of the harness. Not measured.
- QB2, other chips, concurrent servers.
- Whether another pause appears after hours (6000 requests, 3 minutes, showed none).
