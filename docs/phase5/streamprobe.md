# streamprobe: a camera-rate request stream that finds one-off server pauses

`scripts/tt/ttaw_streamprobe.py` sends `POST <URL>/predict` the way a camera node does: one persistent HTTP/1.1 connection and a fixed schedule (request i is due at start + i x interval; if the server is late the next request goes out at once, the schedule never shifts). It records the round trip of every request and the server's own `timing_ms` from the reply, and lists the slow ones. Python standard library only; it sends nothing but those requests and writes no files.

## Why it exists (the YOLOX finding)

- A YOLOX server on the p150a stopped for about 150-250 ms in ONE request, roughly 40 requests after the server started.
- A short test never sees it; the Autoware node loses about 0.4 s of detections to it.
- It is on the server side and CPU-bound, probably a full Python garbage collection in the server process (not proven).
- It was found with a throw-away script; this tool is that script made reusable (planner, CenterPoint, BEVDet, BEVFormer, QB2: use `--kind raw --body-file F` for a body that is not YOLOX, `--path P` for another endpoint).
- The server owner's check for a fix: fresh boot, 130 requests, none slower than 60 ms (example 1).

## Examples

    BAG=~/ttaw-phase0/data/bags/pandaset_019_yolox_front/pandaset_019_yolox_front.db3
    # 1. verify a fix: start the server fresh, send NOTHING else first, then
    python3 -B -I scripts/tt/ttaw_streamprobe.py http://127.0.0.1:20000 --frames $BAG --n 130 --rate-hz 10 --fail-over 60
    # 2. long run (3 minutes at 33 Hz), one JSON object for later comparison
    python3 -B -I scripts/tt/ttaw_streamprobe.py http://127.0.0.1:20000 --frames $BAG --n 6000 --rate-hz 33 --json --tag soak > soak.json
    # 3. prewarm check: does a burst of 60 requests use the pause up before the paced stream starts?
    python3 -B -I scripts/tt/ttaw_streamprobe.py http://127.0.0.1:20000 --frames $BAG --prewarm 60 --n 70 --rate-hz 10

`--frames` is a bag `.db3` (topic suffix `--bag-topic-suffix`, default `/compressed`), a directory of .jpg/.png (natural name order) or one image; only the first `--n + --prewarm` frames are loaded, then cycled. The yolox body is the node's: camera0, thresholds 0.35 / 0.7 (`--score-threshold`, `--nms-threshold`), both overlay flags off. `--help` lists the rest.

## What the probe does not copy from the node

The node re-encodes its raw Image to JPEG at quality 95 before each request; the probe sends the bag's recorded JPEGs unchanged (298-356 KB bodies for the pandaset bag). The server sees the same kind of request, not the same bytes, and the node's own encode time is not in the probe.
After a long stall the probe catches up with a burst of back-to-back requests (the schedule never shifts). The node keeps at most 5 frames queued, so it would drop frames where the probe sends all of them.

## Reading the output

- `round trip ms` is write-to-last-byte on the client (no connect, no JSON parsing). `server total ms` is the `timing_ms.total` the server reports. Their difference is printed per outlier as `outside the server`.
- Outside part small: the time was spent inside the server's handler. Outside part large: queueing, the network, or a stall the server's own timer does not count.
- `late ms` is how long after its due time a request was sent (after a stall the next requests are late and catch up). Outliers are requests above `--slow-ms` (default 60), each with its two neighbours; `#i (absolute #n)` counts prewarm requests too.
- Percentiles are over the HTTP 200 requests. Failures (transport error, timeout, non-200) are listed apart and the stream goes on; only a transport error reopens the connection. Before each request the probe checks whether the server closed the kept-alive connection while it was idle and, if so, reconnects first and sends once (counted in `connection_reopened_stale`, request numbers in `stale_request_indexes`; an error while WRITING to a reused connection gets one retry on a fresh one, counted the same way). A connection lost AFTER the request was written (no reply, reset, timeout) is a failure and is never retried: the server may have processed it, so a silent second send would hide a stall; the time waited is in the failure's round trip.

Exit code: 0 ok, 1 a request failed or a round trip exceeded `--fail-over` (prewarm requests count too), 2 usage error, 3 the first connection could not be opened, 4 unexpected error or Ctrl-C (the partial report is still printed).

## Limits

The probe adds its own small load and was tested only against a fake server (`scripts/tt/test_ttaw_streamprobe.py`). The split needs a `timing_ms.total` in the reply. A cold first request after a boot counts like any other.
