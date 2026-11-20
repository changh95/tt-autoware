// SPDX-License-Identifier: Apache-2.0
#ifndef AUTOWARE__TT_CLIENT__CLIENT_HPP_
#define AUTOWARE__TT_CLIENT__CLIENT_HPP_

#include "autoware/tt_client/error.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace autoware::tt_client
{

struct ClientConfig
{
  std::string base_url;          ///< http://host:port (no path)
  std::string expected_model;    ///< e.g. "diffusion-planner-p150"; empty = accept any
  int request_timeout_ms = 80;   ///< overall deadline of one predict() call, probe included (provisional)
  int connect_timeout_ms = 20;
  int health_timeout_ms = 30;
  int backoff_initial_ms = 200;
  int backoff_max_ms = 2000;
  int timeout_guard_ms = 200;    ///< after a Timeout: no new request for this long (server may still be busy)
  int down_after_failures = 3;   ///< consecutive failures that send an Up client to Down
  std::size_t max_response_bytes = 16u << 20;
  bool disable_expect = true;    ///< send "Expect:" (empty) so libcurl never waits for 100-continue
  /// Time source; empty = std::chrono::steady_clock. Tests inject a manual clock to step the backoff
  /// without sleeping; curl's own timeouts always run in real time.
  std::function<std::chrono::steady_clock::time_point()> clock;
};

enum class State { Unknown, Up, Down };

enum class LogLevel { Info, Warn, Error };
/// Called on state TRANSITIONS only (never per cycle): "Unknown -> Down", "Up -> Down", "Unknown -> Up",
/// "Down -> Up ... outage of X s, N probe(s)"; on "probation request failed, staying Down" (the first one, then
/// when the error kind changes and as a reminder every 10 s, with the number of identical failures left out);
/// and on rate-limited 4xx replies (identical ones at most every 5 s).
/// It runs on the calling thread WHILE THE CLIENT HOLDS ITS I/O LOCK: it must not call predict() or health()
/// (deadlock); status() is safe.
using LogFn = std::function<void(LogLevel, const std::string &)>;

struct Status
{
  State state = State::Unknown;
  int consecutive_failures = 0;   ///< failures since the last success while Up
  bool probation = false;         ///< Up, but the first predict after Down->Up has not succeeded yet
  std::optional<Error> last_error;  ///< latest real error (Backoff replies do not overwrite it)
  std::chrono::milliseconds next_probe_in{0};   ///< Down: time until a probe is allowed again (0 = now)
  std::chrono::milliseconds guard_remaining{0}; ///< drain guard after a Timeout (0 = none)
  int last_backoff_ms = 0;        ///< wait scheduled by the latest failure; 0 after a probation success
};

/// Optional per-call measurements (predict() fills it when given).
struct CallStats
{
  double total_ms = 0.0;          ///< whole call including a health probe
  double probe_ms = 0.0;          ///< health probe done inside this call (0 = none)
  double connect_ms = 0.0;        ///< libcurl connect time of the request (0 when the connection was reused)
  double starttransfer_ms = 0.0;  ///< time to first reply byte of the request
  bool new_connection = false;    ///< the request opened a new TCP connection
  long http_status = 0;
  std::size_t response_bytes = 0;
};

const char * to_string(State state);

/// Deadline-bound client for a ttaw model server (POST /predict, GET /health).
///
/// The constructor never contacts the server and never throws on an unreachable server.
/// predict() blocks at most request_timeout_ms in total (name lookup, probe and request share the deadline) and
/// the client's own code never retries inside a call. Exception: libcurl itself re-sends a POST once,
/// transparently, when a kept-alive connection turns out to be dead before any reply byte arrives (no option
/// switches this off in libcurl 7.81 short of giving up keep-alive); the server may then see one request twice,
/// within the same deadline. States: Unknown/Down probe /health first (backoff 0.2 s doubling to 2 s; Backoff
/// errors cost no I/O); the first predict after a successful probe is a probation request; a Timeout starts a
/// drain guard of timeout_guard_ms. See README.md.
/// Name lookup: a host NAME in base_url is resolved by the client on a helper thread, waited for at most
/// min(connect_timeout_ms, remaining deadline), and the numeric result is given to libcurl (CURLOPT_RESOLVE),
/// because libcurl 7.81 does not bound its own lookup. A lookup that does not finish is Unreachable; the next
/// call waits for the same lookup again (one helper thread at most), so a stalled resolver costs at most
/// connect_timeout_ms per call, never a stalled node cycle.
/// Thread safety: ONE CALLING THREAD is intended. Calls are serialised by a plain (not fair) mutex and the
/// deadline starts after the lock is taken, so a second concurrent caller can wait much longer than
/// request_timeout_ms. status() may be called from any thread at any time.
class Client
{
public:
  explicit Client(ClientConfig config, LogFn log = {});
  ~Client();
  Client(const Client &) = delete;
  Client & operator=(const Client &) = delete;

  /// One GET /health probe (health_timeout_ms). Does not change the state machine. Returns the JSON body
  /// when status == "ok" and the model matches; Starting / WrongModel / Unreachable / ... otherwise.
  Result<nlohmann::json> health();

  /// POST /predict with `body` (a complete JSON text). Returns the parsed JSON reply.
  Result<nlohmann::json> predict(const std::string & body, CallStats * stats = nullptr);

  /// Blocks until health() succeeds or `timeout` passes (polls every 50 ms). For tests and CLIs only.
  Result<void> wait_ready(std::chrono::milliseconds timeout);

  Status status() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace autoware::tt_client

#endif  // AUTOWARE__TT_CLIENT__CLIENT_HPP_
