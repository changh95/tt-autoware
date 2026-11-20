# autoware_tt_client

ROS-free C++17 client for the Tenstorrent model servers (`diffusion-planner-p150` first). Part of the tt-autoware
overlay (`docs/phase1/design.md`, section 4, work item P1-4). Namespace `autoware::tt_client`, headers
`#include <autoware/tt_client/tt_client.hpp>` (umbrella of `error.hpp`, `base64.hpp`, `npz.hpp`, `client.hpp`).

Dependencies (all in the Autoware image): libcurl, nlohmann_json, zlib (CRC32 only), `tl::expected`.
`package.xml` uses the rosdep keys `libcurl-dev`, `zlib`, `nlohmann-json-dev`, `libexpected-dev`
(`rosdep check` passes in the image; `libexpected-dev` provides `<tl/expected.hpp>`, the header the planner's
`InferenceResult` uses).

## API

```cpp
ClientConfig cfg; cfg.base_url = "http://tt-model-diffusion-planner-p150-default:20000";
cfg.expected_model = "diffusion-planner-p150";            // request_timeout_ms 80, connect 20, health 30,
Client client(cfg, [](LogLevel, const std::string& s) {...});   // backoff 200..2000 ms, guard 200 ms, 3 failures
std::string b64 = npz_stored_base64({NamedF32{"ego_current_state", {1, 10}, ptr}, ...});   // 15 members
std::string body = R"({"inputs":{"format":"npz","data":")" + b64 +
  R"("},"params":{"velocity_smoothing_window":1,"stopping_threshold":0.0},"output_format":"npz"})";
Result<nlohmann::json> reply = client.predict(body);       // tl::expected<json, Error>
if (reply) { Result<NdF32> poses = decode_array((*reply)["arrays"]["poses"]); ... }
else       { reply.error().kind /* Unreachable Timeout Starting WrongModel Client4xx Server5xx BadResponse Backoff */ }
```

`health()` is a single probe without state change, `wait_ready(ms)` polls it (tests and CLIs only), `status()`
returns state, consecutive failures, probation flag, last error, time to the next allowed probe, drain-guard
time left. `predict(body, CallStats*)` optionally reports total/probe/connect/start-transfer time, whether the
request opened a new connection, HTTP status and reply size. `ClientConfig::clock` (tests) replaces the time
source used by the state machine; libcurl deadlines always run in real time.

## Behaviour (design 4.3, 4.4)

- The constructor never contacts the server and never throws on an unreachable one.
- `predict()` blocks at most `request_timeout_ms` in total (probe and request share the deadline), never retries
  inside a call, and logs only on transitions (`Unknown -> Down`, `Up -> Down`, `Down -> Up` with the outage
  duration and probe count, `probation request failed`; identical 4xx replies at most every 5 s).
- `Unknown`/`Down` with an expired backoff: `GET /health` (30 ms). `ok` and the right model: `Up` on probation and
  the request is sent in the same call. `starting`, `error`, refused, timeout, wrong model: stay `Down`, the
  backoff doubles (0.2, 0.4, ... 2 s). `Down` with the backoff pending: `Error::Backoff` at once, no I/O.
- `Up`: a timeout, connection error, 5xx, non-JSON reply or wrong model counts as one failure; 3 in a row go
  `Down`. HTTP 503 goes `Down` at once. 400/422 and other 4xx come back as `Client4xx` with the server's
  `detail` and change nothing.
- Probation: the first request after `Down -> Up` must succeed, one failure sends the client straight back to
  `Down` with the backoff still doubling. Only a successful probation request resets the backoff; `/health` ok
  alone never does (a hung device keeps `/health` answering).
- Drain guard: after a `Timeout` (request fully sent) no request is made for `timeout_guard_ms`; the cycles
  inside it return `Backoff` ("draining ...") and are not failures.
- Wire details: `CURLOPT_NOSIGNAL`, `CURLOPT_NOPROXY="*"`, `Expect:` removed (`disable_expect`), HTTP/1.1
  keep-alive on one easy handle, `CURLOPT_DNS_CACHE_TIMEOUT=0`, the handle is destroyed on every transition to
  `Down` so the next probe resolves the name again and opens a fresh TCP connection, reply size cap
  `max_response_bytes`, no `FAILONERROR` (status and FastAPI `{"detail":...}` are read directly).
- npz: `npz_stored` writes a plain stored zip (npy 1.0, `<f4`, CRC32 by zlib); `npz_read`/`decode_array` read
  stored npz only, tolerate numpy's ZIP64 local headers (32-bit sizes `0xffffffff` or real sizes plus a zip64
  extra field), take the member length from the `.npy` shape, verify CRC32, and refuse deflate.

## Build and test

```
colcon build --packages-select autoware_tt_client --cmake-args -DBUILD_TESTING=ON   # -Wall -Wextra -Wpedantic -Werror
colcon test  --packages-select autoware_tt_client && colcon test-result --verbose
TTAW_SMOKE_JSON=/path/to/tt-model-diffusion-planner-p150-default.smoke.json ...    # optional: the real Phase 0 reply
```

`test_codec` (base64, npz writer/reader against numpy, the committed synthetic replies, the real ZIP64 blob when
`TTAW_SMOKE_JSON` is set) and `test_client` (state machine, deadlines, drain guard, probation, connections, wire
details, probe CLI) need `python3` (stdlib) for the fake server; the numpy tests skip without numpy.

- `test/fake_ttaw_server.py`: stdlib HTTP server with the diffusion-planner contract; validates requests like the
  real server (base64, zip CRC32, npy headers, 15 names and shapes, params), replays `test/data/*.json`, one
  "device" lock, fault injection (delay, hang, status, drop/reset, wrong CRC, raw body, starting) through a control
  port. Run it standalone: `python3 -I test/fake_ttaw_server.py --host 0.0.0.0 --port 20000` (docstring lists the
  control commands). It is what the node-level rehearsal (P1-5b) uses.
- `test/gen_fixtures.py` regenerates `test/data/*.json` (needs numpy); the files hold made-up values, JSON text
  only, no npz files are committed.
- `tt_client_probe --url URL [--npz FILE | --synthetic] [--n N | --loop] [--period-ms P]`: sends planner inputs,
  prints one line per call and the client's transition logs, writes the last reply with `--out`; `--help` lists
  the options (`--with-expect` measures libcurl's `Expect: 100-continue`).

## Not covered

The real server (uvicorn) was not contacted: its `Expect: 100-continue` handling, idle keep-alive timeout and the
decode time of a 1.75 MB request are measured in P1-6. A request body that cannot be sent within the deadline
(slow upload) is classified `Timeout` without the drain guard; that branch has no test.
