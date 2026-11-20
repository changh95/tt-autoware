// SPDX-License-Identifier: Apache-2.0
#include "autoware/tt_client/client.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>

namespace autoware::tt_client
{

const char * to_string(Error::Kind kind)
{
  switch (kind) {
    case Error::Unreachable: return "unreachable";
    case Error::Timeout: return "timeout";
    case Error::Starting: return "starting";
    case Error::WrongModel: return "wrong_model";
    case Error::Client4xx: return "client_4xx";
    case Error::Server5xx: return "server_5xx";
    case Error::BadResponse: return "bad_response";
    case Error::Backoff: return "backoff";
  }
  return "unknown";
}

std::string describe(const Error & error)
{
  std::string s = std::string(to_string(error.kind)) + ": " + error.message;
  if (error.http_status != 0) {
    s += " (HTTP " + std::to_string(error.http_status) + ")";
  }
  return s;
}

const char * to_string(State state)
{
  switch (state) {
    case State::Unknown: return "Unknown";
    case State::Up: return "Up";
    case State::Down: return "Down";
  }
  return "?";
}

namespace
{
using SteadyClock = std::chrono::steady_clock;
using TimePoint = SteadyClock::time_point;
using Ms = std::chrono::milliseconds;

struct Sink
{
  std::string buf;
  std::size_t cap = 0;
  bool overflow = false;
};

std::size_t write_cb(char * data, std::size_t size, std::size_t count, void * user)
{
  auto * sink = static_cast<Sink *>(user);
  const std::size_t n = size * count;
  if (sink->buf.size() + n > sink->cap) {
    sink->overflow = true;
    return 0;  // makes curl_easy_perform fail with CURLE_WRITE_ERROR
  }
  sink->buf.append(data, n);
  return n;
}

/// Outcome of one transfer (before any HTTP-level interpretation).
struct Http
{
  CURLcode rc = CURLE_OK;
  std::string error_text;
  long status = 0;
  std::string body;
  bool overflow = false;
  bool request_issued = false;  // the request line and headers went out
  bool body_sent = false;       // the whole request body went out
  bool new_connection = false;
  double connect_ms = 0.0;
  double starttransfer_ms = 0.0;
};

int ceil_ms(TimePoint from, TimePoint to)
{
  if (to <= from) {
    return 0;
  }
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(to - from).count();
  return static_cast<int>((us + 999) / 1000);
}

double elapsed_ms(TimePoint from, TimePoint to)
{
  return std::chrono::duration<double, std::milli>(to - from).count();
}

std::string trim_text(std::string s, std::size_t max = 300)
{
  if (s.size() > max) {
    s.resize(max);
    s += "...";
  }
  return s;
}
}  // namespace

struct Client::Impl
{
  struct Machine
  {
    State state = State::Unknown;
    int failures = 0;
    bool probation = false;
    int next_backoff_ms = 0;   // what the next failure schedules
    int last_backoff_ms = 0;
    TimePoint next_probe_at{};
    TimePoint guard_until{};
    std::optional<Error> last_error;
  };

  ClientConfig cfg;
  LogFn log;
  std::string base;
  CURL * easy = nullptr;
  curl_slist * post_headers = nullptr;
  curl_slist * get_headers = nullptr;

  std::mutex io_mu;  // serialises health()/predict()
  Machine m;         // touched under io_mu only
  mutable std::mutex snap_mu;
  Machine snap;      // copy for status()

  bool in_outage = false;
  TimePoint outage_start{};
  int outage_probes = 0;
  std::optional<Error::Kind> logged_kind;  // last error kind logged while Down
  bool have_4xx_log = false;
  TimePoint last_4xx_log{};
  std::string last_4xx_msg;

  explicit Impl(ClientConfig c, LogFn l)
  : cfg(std::move(c)), log(std::move(l))
  {
    static std::once_flag once;
    std::call_once(once, [] {curl_global_init(CURL_GLOBAL_DEFAULT);});
    base = cfg.base_url;
    while (!base.empty() && base.back() == '/') {
      base.pop_back();
    }
    cfg.backoff_initial_ms = std::max(1, cfg.backoff_initial_ms);
    cfg.backoff_max_ms = std::max(cfg.backoff_initial_ms, cfg.backoff_max_ms);
    cfg.down_after_failures = std::max(1, cfg.down_after_failures);
    m.next_backoff_ms = cfg.backoff_initial_ms;
    snap = m;
    post_headers = curl_slist_append(post_headers, "Content-Type: application/json");
    post_headers = curl_slist_append(post_headers, "Accept: application/json");
    if (cfg.disable_expect) {
      post_headers = curl_slist_append(post_headers, "Expect:");  // never wait for "100 Continue"
    }
    get_headers = curl_slist_append(get_headers, "Accept: application/json");
  }

  ~Impl()
  {
    reset_handle();
    curl_slist_free_all(post_headers);
    curl_slist_free_all(get_headers);
  }

  TimePoint now() const {return cfg.clock ? cfg.clock() : SteadyClock::now();}
  void emit(LogLevel level, const std::string & text) const {if (log) {log(level, text);}}
  void publish() {std::lock_guard<std::mutex> lock(snap_mu); snap = m;}

  /// Destroys the easy handle: closes the kept-alive connection and drops its resolver state, so the next
  /// request resolves the host name again and opens a fresh TCP connection.
  void reset_handle()
  {
    if (easy != nullptr) {
      curl_easy_cleanup(easy);
      easy = nullptr;
    }
  }

  // ---- transport ---------------------------------------------------------------------------------

  Http transfer(const char * path, const std::string * body, int timeout_ms, int connect_timeout_ms)
  {
    Http out;
    if (easy == nullptr) {
      easy = curl_easy_init();
    }
    if (easy == nullptr) {
      out.rc = CURLE_FAILED_INIT;
      out.error_text = "curl_easy_init failed";
      return out;
    }
    Sink sink;
    sink.cap = cfg.max_response_bytes;
    char errbuf[CURL_ERROR_SIZE] = {0};
    const std::string url = base + path;
    curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
    curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);               // threads + no SIGALRM resolver timeouts
    curl_easy_setopt(easy, CURLOPT_NOPROXY, "*");               // a proxy variable must never capture it
    curl_easy_setopt(easy, CURLOPT_DNS_CACHE_TIMEOUT, 0L);      // resolve again on every new connection
    curl_easy_setopt(easy, CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));
    curl_easy_setopt(easy, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, static_cast<long>(std::max(1, timeout_ms)));
    curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT_MS, static_cast<long>(std::max(1, connect_timeout_ms)));
    curl_easy_setopt(easy, CURLOPT_USERAGENT, "autoware_tt_client/0.1");
    curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(easy, CURLOPT_WRITEDATA, &sink);
    curl_easy_setopt(easy, CURLOPT_ERRORBUFFER, errbuf);
    if (body != nullptr) {
      curl_easy_setopt(easy, CURLOPT_POST, 1L);
      curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body->data());
      curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body->size()));
      curl_easy_setopt(easy, CURLOPT_HTTPHEADER, post_headers);
    } else {
      curl_easy_setopt(easy, CURLOPT_HTTPGET, 1L);
      curl_easy_setopt(easy, CURLOPT_HTTPHEADER, get_headers);
    }
    out.rc = curl_easy_perform(easy);
    out.error_text = errbuf[0] != 0 ? errbuf : curl_easy_strerror(out.rc);
    long request_size = 0;
    long connects = 0;
    curl_off_t uploaded = 0;
    curl_off_t connect_us = 0;
    curl_off_t start_us = 0;
    curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &out.status);
    curl_easy_getinfo(easy, CURLINFO_REQUEST_SIZE, &request_size);
    curl_easy_getinfo(easy, CURLINFO_SIZE_UPLOAD_T, &uploaded);
    curl_easy_getinfo(easy, CURLINFO_NUM_CONNECTS, &connects);
    curl_easy_getinfo(easy, CURLINFO_CONNECT_TIME_T, &connect_us);
    curl_easy_getinfo(easy, CURLINFO_STARTTRANSFER_TIME_T, &start_us);
    out.request_issued = request_size > 0;
    out.body_sent = body == nullptr || static_cast<std::size_t>(uploaded) >= body->size();
    out.new_connection = connects > 0;
    out.connect_ms = static_cast<double>(connect_us) / 1000.0;
    out.starttransfer_ms = static_cast<double>(start_us) / 1000.0;
    out.overflow = sink.overflow;
    out.body = std::move(sink.buf);
    curl_easy_reset(easy);  // keeps the live connection; drops the pointers to this frame's locals
    return out;
  }

  /// libcurl failure -> Error. `sent` (out) tells whether the server may be working on the request.
  Error transport_error(const Http & h, int timeout_ms, bool * sent) const
  {
    *sent = false;
    if (h.overflow) {
      return {Error::BadResponse, 0, "response larger than " + std::to_string(cfg.max_response_bytes) + " bytes"};
    }
    if (h.rc == CURLE_OPERATION_TIMEDOUT) {
      if (!h.request_issued) {
        return {Error::Unreachable, 0, "connect timed out (" + h.error_text + ")"};
      }
      *sent = h.body_sent;
      return {Error::Timeout, 0, "no reply within " + std::to_string(timeout_ms) + " ms" +
             (h.body_sent ? "" : " (request body not fully sent)")};
    }
    return {Error::Unreachable, 0, h.error_text};
  }

  static std::string server_detail(const Http & h)
  {
    const auto j = nlohmann::json::parse(h.body, nullptr, false);
    if (j.is_object() && j.contains("detail")) {
      return trim_text(j["detail"].is_string() ? j["detail"].get<std::string>() : j["detail"].dump());
    }
    return trim_text(h.body.empty() ? std::string("(empty body)") : h.body);
  }

  bool model_ok(const nlohmann::json & j, bool required) const
  {
    if (cfg.expected_model.empty()) {
      return true;
    }
    if (!j.contains("model") || !j["model"].is_string()) {
      return !required;
    }
    return j["model"].get<std::string>() == cfg.expected_model;
  }

  // ---- /health -----------------------------------------------------------------------------------

  Result<nlohmann::json> probe(int timeout_ms)
  {
    const Http h = transfer("/health", nullptr, timeout_ms, std::min(timeout_ms, cfg.connect_timeout_ms));
    if (h.rc != CURLE_OK) {
      bool sent = false;
      Error e = transport_error(h, timeout_ms, &sent);
      if (e.kind == Error::Timeout) {
        e.message = "health probe: " + e.message;
      }
      return tl::unexpected<Error>(std::move(e));
    }
    if (h.status != 200) {
      return make_error(Error::BadResponse, "GET /health answered HTTP " + std::to_string(h.status), static_cast<int>(h.status));
    }
    auto j = nlohmann::json::parse(h.body, nullptr, false);
    if (!j.is_object() || !j.contains("status") || !j["status"].is_string()) {
      return make_error(Error::BadResponse, "GET /health: " + trim_text(h.body, 120));
    }
    const std::string status = j["status"].get<std::string>();
    if (status == "starting") {
      return make_error(Error::Starting, "server is starting");
    }
    if (status == "error") {
      return make_error(Error::Starting, "server reports a failed start: " + trim_text(j.value("error", std::string("?")), 200));
    }
    if (status != "ok") {
      return make_error(Error::BadResponse, "GET /health status '" + trim_text(status, 40) + "'");
    }
    if (!model_ok(j, true)) {
      return make_error(Error::WrongModel, "server model '" + trim_text(j.value("model", std::string("?")), 80) +
                        "', expected '" + cfg.expected_model + "'");
    }
    return j;
  }

  // ---- state machine -----------------------------------------------------------------------------

  void schedule_probe(TimePoint t)
  {
    m.last_backoff_ms = m.next_backoff_ms;
    m.next_probe_at = t + Ms(m.last_backoff_ms);
    m.next_backoff_ms = std::min(m.next_backoff_ms * 2, cfg.backoff_max_ms);
  }

  std::string outage_text(TimePoint t) const
  {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.2f s, %d probe(s)", elapsed_ms(outage_start, t) / 1000.0, outage_probes);
    return buf;
  }

  void begin_outage(TimePoint t)
  {
    if (!in_outage) {
      in_outage = true;
      outage_start = t;
      outage_probes = 0;
    }
  }

  /// A probe failed while Unknown or Down.
  void on_probe_failure(const Error & e, TimePoint t)
  {
    m.last_error = e;
    if (!in_outage) {
      begin_outage(t);
      emit(LogLevel::Warn, std::string(to_string(m.state)) + " -> Down: " + describe(e) + "; probing /health with " +
           std::to_string(cfg.backoff_initial_ms) + "-" + std::to_string(cfg.backoff_max_ms) + " ms backoff");
      logged_kind = e.kind;
    } else if (logged_kind != e.kind) {
      logged_kind = e.kind;
      emit(LogLevel::Info, "still Down: " + describe(e));
    }
    ++outage_probes;
    m.state = State::Down;
    m.failures = 0;
    schedule_probe(t);
    reset_handle();
  }

  void on_probe_ok()
  {
    m.state = State::Up;
    m.probation = true;
    m.failures = 0;
    ++outage_probes;
  }

  /// The request failed (`guard`: the server may still be working on it).
  void on_predict_failure(const Error & e, TimePoint t, bool guard, bool down_now)
  {
    m.last_error = e;
    if (guard) {
      m.guard_until = t + Ms(cfg.timeout_guard_ms);
    }
    ++m.failures;
    if (m.probation || down_now || m.failures >= cfg.down_after_failures) {
      if (m.probation) {
        emit(LogLevel::Warn, "probation request failed, staying Down: " + describe(e));
      } else {
        emit(LogLevel::Warn, "Up -> Down: " + describe(e) + " (" + std::to_string(m.failures) + " failure(s) in a row)");
      }
      begin_outage(t);
      logged_kind = e.kind;
      m.state = State::Down;
      m.probation = false;
      m.failures = 0;
      schedule_probe(t);
      reset_handle();
    }
  }

  void on_predict_ok()
  {
    m.failures = 0;
    if (m.probation) {
      m.probation = false;
      m.next_backoff_ms = cfg.backoff_initial_ms;
      m.last_backoff_ms = 0;
      if (in_outage) {
        emit(LogLevel::Info, "Down -> Up: server answers again after an outage of " + outage_text(now()));
      } else {
        emit(LogLevel::Info, "Unknown -> Up: first request succeeded");
      }
      in_outage = false;
      logged_kind.reset();
    }
  }

  std::optional<Error> blocked(TimePoint t) const
  {
    if (t < m.guard_until) {
      return Error{Error::Backoff, 0, "draining after a timeout, " + std::to_string(ceil_ms(t, m.guard_until)) + " ms left"};
    }
    if (m.state == State::Down && t < m.next_probe_at) {
      std::string text = "down, next probe in " + std::to_string(ceil_ms(t, m.next_probe_at)) + " ms";
      if (m.last_error) {
        text += " (last error " + describe(*m.last_error) + ")";
      }
      return Error{Error::Backoff, 0, text};
    }
    return std::nullopt;
  }

  void note_client_error(const Error & e)
  {
    const TimePoint t = now();
    if (!have_4xx_log || e.message != last_4xx_msg || t - last_4xx_log > std::chrono::seconds(5)) {
      have_4xx_log = true;
      last_4xx_msg = e.message;
      last_4xx_log = t;
      emit(LogLevel::Warn, "request rejected by the server: " + describe(e));
    }
  }

  // ---- predict -----------------------------------------------------------------------------------

  Result<nlohmann::json> predict(const std::string & body, CallStats & st)
  {
    const TimePoint t0 = now();
    const TimePoint deadline = t0 + Ms(cfg.request_timeout_ms);
    if (auto b = blocked(t0)) {
      return tl::unexpected<Error>(std::move(*b));
    }
    if (m.state != State::Up) {
      const auto p0 = SteadyClock::now();
      auto h = probe(std::max(1, std::min(cfg.health_timeout_ms, ceil_ms(t0, deadline))));
      st.probe_ms = elapsed_ms(p0, SteadyClock::now());
      if (!h) {
        on_probe_failure(h.error(), now());
        return tl::unexpected<Error>(h.error());
      }
      on_probe_ok();
    }
    const int left = ceil_ms(now(), deadline);
    if (left <= 0) {
      return make_error(Error::Timeout, "the deadline was used up by the health probe");
    }
    Http h = transfer("/predict", &body, left, std::min(left, cfg.connect_timeout_ms));
    st.connect_ms = h.connect_ms;
    st.starttransfer_ms = h.starttransfer_ms;
    st.new_connection = h.new_connection;
    st.http_status = h.status;
    st.response_bytes = h.body.size();
    const TimePoint t = now();
    if (h.rc != CURLE_OK) {
      bool sent = false;
      Error e = transport_error(h, left, &sent);
      on_predict_failure(e, t, sent && e.kind == Error::Timeout, false);
      return tl::unexpected<Error>(std::move(e));
    }
    if (h.status == 503) {
      Error e{Error::Starting, 503, "server not ready: " + server_detail(h)};
      on_predict_failure(e, t, false, true);
      return tl::unexpected<Error>(std::move(e));
    }
    if (h.status >= 500) {
      Error e{Error::Server5xx, static_cast<int>(h.status), server_detail(h)};
      on_predict_failure(e, t, false, false);
      return tl::unexpected<Error>(std::move(e));
    }
    if (h.status >= 400) {  // a request bug: no state change, no failure count
      Error e{Error::Client4xx, static_cast<int>(h.status), server_detail(h)};
      note_client_error(e);
      return tl::unexpected<Error>(std::move(e));
    }
    auto bad = [&](Error::Kind kind, std::string text) {
        Error e{kind, static_cast<int>(h.status), std::move(text)};
        on_predict_failure(e, t, false, false);
        return tl::unexpected<Error>(std::move(e));
      };
    if (h.status != 200) {
      return bad(Error::BadResponse, "POST /predict answered HTTP " + std::to_string(h.status));
    }
    auto j = nlohmann::json::parse(h.body, nullptr, false);
    if (!j.is_object()) {
      return bad(Error::BadResponse, "POST /predict reply is not a JSON object: " + trim_text(h.body, 120));
    }
    if (!model_ok(j, false)) {
      return bad(Error::WrongModel, "reply from model '" + j.value("model", std::string("?")) + "', expected '" +
                 cfg.expected_model + "'");
    }
    on_predict_ok();
    return j;
  }
};

Client::Client(ClientConfig config, LogFn log)
: impl_(std::make_unique<Impl>(std::move(config), std::move(log)))
{
}

Client::~Client() = default;

Result<nlohmann::json> Client::health()
{
  std::lock_guard<std::mutex> lock(impl_->io_mu);
  auto r = impl_->probe(impl_->cfg.health_timeout_ms);
  if (!r) {
    impl_->reset_handle();
  }
  return r;
}

Result<nlohmann::json> Client::predict(const std::string & body, CallStats * stats)
{
  std::lock_guard<std::mutex> lock(impl_->io_mu);
  CallStats local;
  CallStats & st = stats != nullptr ? *stats : local;
  st = CallStats{};
  const auto t0 = SteadyClock::now();
  auto r = impl_->predict(body, st);
  st.total_ms = elapsed_ms(t0, SteadyClock::now());
  impl_->publish();
  return r;
}

Result<void> Client::wait_ready(std::chrono::milliseconds timeout)
{
  const auto end = SteadyClock::now() + timeout;
  Error last{Error::Timeout, 0, "no probe was made"};
  for (;;) {
    auto h = health();
    if (h) {
      return {};
    }
    last = h.error();
    const auto t = SteadyClock::now();
    if (t >= end) {
      break;
    }
    std::this_thread::sleep_for(std::min<std::chrono::nanoseconds>(Ms(50), end - t));
  }
  return make_error(last.kind, "not ready after " + std::to_string(timeout.count()) + " ms: " + last.message,
                    last.http_status);
}

Status Client::status() const
{
  Impl::Machine s;
  {
    std::lock_guard<std::mutex> lock(impl_->snap_mu);
    s = impl_->snap;
  }
  const TimePoint t = impl_->now();
  Status out;
  out.state = s.state;
  out.consecutive_failures = s.failures;
  out.probation = s.probation;
  out.last_error = s.last_error;
  out.last_backoff_ms = s.last_backoff_ms;
  if (s.state == State::Down) {
    out.next_probe_in = Ms(ceil_ms(t, s.next_probe_at));
  }
  out.guard_remaining = Ms(ceil_ms(t, s.guard_until));
  return out;
}

}  // namespace autoware::tt_client
