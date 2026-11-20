// SPDX-License-Identifier: Apache-2.0
// Client state machine, deadlines, drain guard, probation, connection handling and wire details, against the
// Python fake server (test/fake_ttaw_server.py). Real time for the I/O deadlines; a manual clock steps the backoff.
#include "autoware/tt_client/tt_client.hpp"
#include "planner_tensors.hpp"
#include "test_util.hpp"

#include <gtest/gtest.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

using namespace autoware::tt_client;  // NOLINT
using tt_test::FakeServer;
using Steady = std::chrono::steady_clock;
using nlohmann::json;

namespace
{
constexpr const char * kModel = "diffusion-planner-p150";

struct ManualClock
{
  Steady::time_point t{std::chrono::hours(1)};
  void advance(int ms) {t += std::chrono::milliseconds(ms);}
  std::function<Steady::time_point()> fn() {return [this] {return t;};}
};

struct LogRecorder
{
  std::mutex mu;
  std::vector<std::string> lines;
  LogFn fn()
  {
    return [this](LogLevel, const std::string & s) {std::lock_guard<std::mutex> l(mu); lines.push_back(s);};
  }
  int count(const std::string & needle)
  {
    std::lock_guard<std::mutex> l(mu);
    int n = 0;
    for (const auto & s : lines) {
      n += s.find(needle) != std::string::npos ? 1 : 0;
    }
    return n;
  }
};

std::string wrap_body(const std::string & b64, const std::string & params = R"({"velocity_smoothing_window":1,"stopping_threshold":0.0})")
{
  return R"({"inputs":{"format":"npz","data":")" + b64 + R"("},"params":)" + params + R"(,"output_format":"npz"})";
}

void sleep_ms(int ms) {std::this_thread::sleep_for(std::chrono::milliseconds(ms));}

// libcurl must be initialised before the first thread touches it
const int kCurlInit = [] {curl_global_init(CURL_GLOBAL_DEFAULT); return 0;}();

/// A tiny valid body for servers started with --schema none: fast to decode, so deadlines are not about decoding.
const std::string & small_body()
{
  static const std::string body = [] {
      static const std::vector<float> v = {1.f, 2.f, 3.f, 4.f};
      return wrap_body(npz_stored_base64({NamedF32{"x", {1, 4}, v.data()}}));
    }();
  return body;
}

std::vector<std::vector<float>> & full_storage()
{
  static std::vector<std::vector<float>> storage;
  return storage;
}

/// The real-size request: the 15 planner tensors (about 1.75 MB), valid for the default --schema planner.
const std::string & full_body()
{
  static const std::string body = wrap_body(npz_stored_base64(make_synthetic_inputs(full_storage())));
  return body;
}

double ms_since(Steady::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Steady::now() - t0).count();
}

struct EnvGuard
{
  std::string name;
  explicit EnvGuard(const char * n, const char * value) : name(n) {setenv(n, value, 1);}
  ~EnvGuard() {unsetenv(name.c_str());}
};

class ClientTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    server = std::make_unique<FakeServer>(std::vector<std::string>{"--schema", "none"});
    ASSERT_TRUE(server->start());
  }

  ClientConfig config()
  {
    ClientConfig c;
    c.base_url = server->url();
    c.expected_model = kModel;
    return c;
  }

  std::unique_ptr<FakeServer> server;
};
}  // namespace

TEST_F(ClientTest, ConstructorNeverContactsTheServerAndNeverThrows)
{
  Client c(config());
  ClientConfig dead_cfg;
  dead_cfg.base_url = "http://127.0.0.1:1";
  Client dead(dead_cfg);
  EXPECT_EQ(c.status().state, State::Unknown);
  EXPECT_EQ(dead.status().state, State::Unknown);
  EXPECT_EQ(server->stats()["connections"], 0);
  EXPECT_EQ(server->stats()["requests"].size(), 0u);
}

TEST_F(ClientTest, HealthProbeReportsReadyStartingAndWrongModel)
{
  Client c(config());
  auto ok = c.health();
  ASSERT_TRUE(ok.has_value()) << describe(ok.error());
  EXPECT_EQ((*ok)["status"], "ok");
  EXPECT_EQ(c.status().state, State::Unknown);  // health() does not drive the state machine

  server->ctl({{"health", {{"health", "starting"}}}});
  auto starting = c.health();
  ASSERT_FALSE(starting.has_value());
  EXPECT_EQ(starting.error().kind, Error::Starting);

  server->ctl({{"health", {{"health", "error"}}}});
  auto failed = c.health();
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ(failed.error().kind, Error::Starting);
  EXPECT_NE(failed.error().message.find("failed start"), std::string::npos);

  server->ctl({{"health", {{"model", "centerpoint-p150"}}}});
  auto wrong = c.health();
  ASSERT_FALSE(wrong.has_value());
  EXPECT_EQ(wrong.error().kind, Error::WrongModel);

  ClientConfig any = config();
  any.expected_model.clear();
  EXPECT_TRUE(Client(any).health().has_value());  // empty expected_model accepts any model
}

TEST_F(ClientTest, PredictReturnsTheReplyAndReusesOneConnection)
{
  Client c(config());
  CallStats first;
  auto r = c.predict(small_body(), &first);
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  EXPECT_EQ((*r)["model"], kModel);
  EXPECT_FALSE(first.new_connection) << "the connection was opened by the health probe of the same call";
  EXPECT_GT(first.probe_ms, 0.0);
  EXPECT_EQ(first.http_status, 200);
  const auto poses = decode_array((*r)["arrays"]["poses"]);
  ASSERT_TRUE(poses.has_value()) << describe(poses.error());
  EXPECT_EQ(poses->shape, (std::vector<std::int64_t>{80, 7}));
  Status s = c.status();
  EXPECT_EQ(s.state, State::Up);
  EXPECT_FALSE(s.probation);
  EXPECT_EQ(s.consecutive_failures, 0);

  for (int i = 0; i < 20; ++i) {
    CallStats st;
    ASSERT_TRUE(c.predict(small_body(), &st).has_value());
    EXPECT_FALSE(st.new_connection) << i;
    EXPECT_EQ(st.probe_ms, 0.0);  // no health probe while Up
  }
  const auto stats = server->stats();
  EXPECT_EQ(stats["connections"], 1);  // /health and 21 predicts on one kept-alive connection
  EXPECT_EQ(stats["predict_count"], 21);
  EXPECT_EQ(stats["health_count"], 1);
}

TEST(ClientWire, RequestReachesTheServerIntactWithTheDocumentedHeaders)
{
  FakeServer server;  // --schema planner (default): names and shapes of the 15 tensors are checked
  ASSERT_TRUE(server.start());
  ClientConfig cfg;
  cfg.base_url = server.url();
  cfg.expected_model = kModel;
  cfg.request_timeout_ms = 2000;
  Client c(cfg);
  auto r = c.predict(full_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());

  const auto stats = server.stats();
  const auto last = stats["last_request"];
  ASSERT_TRUE(last.is_object());
  EXPECT_EQ(last["output_format"], "npz");
  EXPECT_EQ(last["params"]["velocity_smoothing_window"], 1);
  EXPECT_EQ(last["params"]["stopping_threshold"], 0.0);
  ASSERT_EQ(last["inputs"].size(), 15u);
  // the fake decoded the npz with the stdlib zipfile (member CRC32 verified); compare the data CRC32 per tensor
  const auto & specs = planner_input_specs();
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto & item = last["inputs"][specs[i].name];
    ASSERT_TRUE(item.is_array()) << specs[i].name;
    EXPECT_EQ(item[0].get<std::vector<std::int64_t>>(), specs[i].shape);
    const auto & v = full_storage()[i];
    EXPECT_EQ(item[1].get<std::uint32_t>(), static_cast<std::uint32_t>(crc32(0, reinterpret_cast<const Bytef *>(v.data()), static_cast<uInt>(v.size() * 4)))) << specs[i].name;
  }
  // headers of the POST (requests[0] is the /health probe)
  const auto post = stats["requests"][1];
  EXPECT_EQ(post["method"], "POST");
  EXPECT_EQ(post["path"], "/predict");
  EXPECT_EQ(FakeServer::header(post, "content-type"), "application/json");
  EXPECT_EQ(FakeServer::header(post, "content-length"), std::to_string(full_body().size()));
  EXPECT_GT(full_body().size(), 1700000u);
  EXPECT_EQ(FakeServer::header(post, "expect"), "") << "libcurl must not wait for 100-continue";
  EXPECT_EQ(FakeServer::header(post, "connection"), "");  // HTTP/1.1 keep-alive, no Connection header
}

TEST(ClientWire, WithoutTheOptionLibcurlSendsExpectForLargeBodies)
{
  // The pitfall of design 4.3: this documents what libcurl does when disable_expect is off.
  FakeServer server;
  ASSERT_TRUE(server.start());
  ClientConfig cfg;
  cfg.base_url = server.url();
  cfg.request_timeout_ms = 2000;
  cfg.disable_expect = false;
  Client c(cfg);
  ASSERT_TRUE(c.predict(full_body()).has_value());
  EXPECT_EQ(FakeServer::header(server.stats()["requests"][1], "expect"), "100-continue");
}

TEST_F(ClientTest, ProxyEnvironmentIsIgnored)
{
  EnvGuard a("http_proxy", "http://127.0.0.1:9");
  EnvGuard b("all_proxy", "http://127.0.0.1:9");
  // sanity: a plain libcurl handle follows the variable and fails to reach the (closed) proxy
  CURL * plain = curl_easy_init();
  curl_easy_setopt(plain, CURLOPT_URL, (server->url() + "/health").c_str());
  curl_easy_setopt(plain, CURLOPT_TIMEOUT, 3L);
  curl_easy_setopt(plain, CURLOPT_WRITEFUNCTION, +[](char *, std::size_t s, std::size_t n, void *) {return s * n;});
  EXPECT_NE(curl_easy_perform(plain), CURLE_OK) << "http_proxy has no effect here, the test would prove nothing";
  curl_easy_cleanup(plain);

  Client c(config());
  auto r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());
}

TEST_F(ClientTest, RefusedBackoffScheduleAndRecovery)
{
  const int port = server->port();
  server->stop();  // nothing listens on `port` any more: connection refused

  ManualClock clock;
  LogRecorder log;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg, log.fn());

  auto t0 = Steady::now();
  auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Unreachable);
  EXPECT_LT(ms_since(t0), 30.0);
  EXPECT_EQ(c.status().state, State::Down);
  EXPECT_EQ(c.status().next_probe_in.count(), 200);
  EXPECT_EQ(c.status().last_backoff_ms, 200);

  // backoff pending: no I/O, no blocking
  t0 = Steady::now();
  for (int i = 0; i < 100; ++i) {
    auto b = c.predict(small_body());
    ASSERT_FALSE(b.has_value());
    ASSERT_EQ(b.error().kind, Error::Backoff) << describe(b.error());
    EXPECT_NE(b.error().message.find("next probe in 200 ms"), std::string::npos) << b.error().message;
  }
  EXPECT_LT(ms_since(t0) / 100.0, 1.0) << "a Backoff reply must cost no network I/O";
  EXPECT_EQ(c.status().last_error->kind, Error::Unreachable);  // the real error is kept, Backoff does not replace it

  // 0.2 s, 0.4 s, ... capped at 2 s: every failed probe schedules the next one
  for (const int wait : {400, 800, 1600, 2000, 2000, 2000}) {
    clock.advance(static_cast<int>(c.status().next_probe_in.count()) - 1);
    ASSERT_EQ(c.status().next_probe_in.count(), 1);
    EXPECT_EQ(c.predict(small_body()).error().kind, Error::Backoff);  // 1 ms short of the expiry
    clock.advance(1);
    const auto probe = c.predict(small_body());
    ASSERT_FALSE(probe.has_value());
    EXPECT_EQ(probe.error().kind, Error::Unreachable);
    EXPECT_EQ(c.status().next_probe_in.count(), wait);
    EXPECT_EQ(c.status().last_backoff_ms, wait);
  }

  // the server comes back on the same port: the next probe after the backoff succeeds, probation passes
  ASSERT_TRUE(server->start(port));
  clock.advance(2000);
  r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  const Status s = c.status();
  EXPECT_EQ(s.state, State::Up);
  EXPECT_FALSE(s.probation);
  EXPECT_EQ(s.last_backoff_ms, 0);  // a successful probation request resets the backoff
  EXPECT_EQ(log.count("Unknown -> Down"), 1);
  EXPECT_EQ(log.count("Down -> Up"), 1);
  EXPECT_EQ(log.count("Down -> Up: server answers again after an outage of"), 1);
}

TEST_F(ClientTest, ServerStartingKeepsTheClientDownUntilHealthIsOk)
{
  ManualClock clock;
  LogRecorder log;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg, log.fn());
  server->ctl({{"starting", true}});

  auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Starting);
  EXPECT_EQ(c.status().state, State::Down);
  EXPECT_EQ(c.status().next_probe_in.count(), 200);
  clock.advance(200);
  EXPECT_EQ(c.predict(small_body()).error().kind, Error::Starting);
  EXPECT_EQ(c.status().next_probe_in.count(), 400);

  server->ctl({{"starting", false}});
  clock.advance(399);
  EXPECT_EQ(c.predict(small_body()).error().kind, Error::Backoff);
  clock.advance(1);
  r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  EXPECT_EQ(c.status().state, State::Up);
  EXPECT_EQ(server->stats()["predict_count"], 1) << "no /predict is sent while /health says starting";
  EXPECT_EQ(log.count("Unknown -> Down"), 1);
  EXPECT_EQ(log.count("Down -> Up"), 1);
}

TEST_F(ClientTest, Http503WhileUpGoesDownAtOnceAndProbationFailureKeepsDoubling)
{
  ManualClock clock;
  LogRecorder log;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg, log.fn());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().state, State::Up);

  server->ctl({{"predict", {{"status", 503}}}});  // /health keeps saying ok
  auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Starting);
  EXPECT_EQ(r.error().http_status, 503);
  EXPECT_EQ(c.status().state, State::Down) << "503 'starting' goes Down immediately, not after 3 failures";
  EXPECT_EQ(c.status().next_probe_in.count(), 200);
  EXPECT_EQ(log.count("Up -> Down"), 1);

  // probe ok -> Up on probation -> the first predict fails -> straight back to Down, backoff keeps doubling
  clock.advance(200);
  r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(c.status().state, State::Down);
  EXPECT_FALSE(c.status().probation);
  EXPECT_EQ(c.status().next_probe_in.count(), 400);
  clock.advance(400);
  ASSERT_FALSE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().next_probe_in.count(), 800);
  // identical probation failures are not logged each time (a hung device would repeat them for the whole
  // outage): the first one is, the second one only counts
  EXPECT_EQ(log.count("probation request failed"), 1);
  EXPECT_EQ(c.status().last_error->kind, Error::Starting);

  server->ctl({{"predict", json::object()}});
  clock.advance(800);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().state, State::Up);
  EXPECT_EQ(c.status().last_backoff_ms, 0);
  EXPECT_EQ(log.count("Down -> Up"), 1);
}

TEST_F(ClientTest, RepeatedProbationFailuresAreLoggedOnceAndThenAsRemindersNotPerAttempt)
{
  // /health stays ok while /predict fails: the outage of a hung or broken device. Without de-duplication this
  // logged one WARN per probe (5 per second at first, one per backoff cap afterwards) for as long as it lasted.
  ManualClock clock;
  LogRecorder log;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg, log.fn());
  server->ctl({{"predict", {{"status", 500}}}});

  int failed = 0;
  int elapsed_ms = 0;
  while (elapsed_ms < 25000) {  // 25 s of virtual time, one attempt whenever the backoff allows it
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value());
    if (r.error().kind == Error::Server5xx) {
      ++failed;
    }
    const int step = std::max<int>(1, static_cast<int>(c.status().next_probe_in.count()));
    clock.advance(step);
    elapsed_ms += step;
  }
  EXPECT_GE(failed, 12) << "the client kept probing and sending probation requests at the backoff rate";
  EXPECT_EQ(log.count("Up -> Down"), 0);
  const int lines = log.count("probation request failed");
  EXPECT_GE(lines, 2) << "the first failure and at least one reminder";
  EXPECT_LE(lines, 3) << "the first failure, then reminders at most every 10 s of the 25 s (not " << failed << ")";
  EXPECT_EQ(log.count("identical failure(s) not logged"), lines - 1) << "every reminder says how many were left out";

  // a different error kind is news and is logged at once
  server->ctl({{"predict", {{"status", 503}}}});
  clock.advance(2000);
  ASSERT_FALSE(c.predict(small_body()).has_value());
  EXPECT_EQ(log.count("probation request failed"), lines + 1);

  server->ctl({{"predict", nlohmann::json::object()}});
  clock.advance(2000);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(log.count("Down -> Up"), 1);
  EXPECT_EQ(c.status().state, State::Up);
}

TEST_F(ClientTest, LibcurlMayResendOncePerCallOnADeadKeptAliveConnectionButNeverMore)
{
  // Documents the one exception to "no retry inside a call": libcurl re-sends a POST once when the reused
  // connection dies before any reply byte. The client's own code never retries.
  Client c(config());
  ASSERT_TRUE(c.predict(small_body()).has_value());  // the connection is now kept alive and will be reused
  const int before = server->stats()["predict_count"];
  server->ctl({{"predict", {{"drop", "close"}}}});  // every request is read and then the connection is closed
  const auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Unreachable) << describe(r.error());
  const int seen = server->stats()["predict_count"].get<int>() - before;
  RecordProperty("requests_seen_by_the_server_for_one_call", seen);
  EXPECT_GE(seen, 1);
  EXPECT_LE(seen, 2) << "at most libcurl's single transparent re-send";
  EXPECT_EQ(c.status().consecutive_failures, 1) << "it is one failure of the client, not two";
}

TEST_F(ClientTest, ProtocolsOtherThanHttpAreRefused)
{
  ClientConfig cfg = config();
  cfg.base_url = "ftp://127.0.0.1:" + std::to_string(server->port()) + "/";
  Client c(cfg);
  const auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Unreachable) << describe(r.error());
  EXPECT_EQ(server->stats()["connections"], 0) << "nothing was sent to the port";
  const auto h = c.health();
  ASSERT_FALSE(h.has_value());
  EXPECT_EQ(server->stats()["connections"], 0);
}

TEST_F(ClientTest, TimeoutRespectsTheDeadlineAndStartsTheDrainGuard)
{
  Client c(config());  // request_timeout_ms = 80
  ASSERT_TRUE(c.predict(small_body()).has_value());
  server->ctl({{"predict", {{"delay_ms", 400}}}});

  auto t0 = Steady::now();
  auto r = c.predict(small_body());
  const double took = ms_since(t0);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Timeout) << describe(r.error());
  EXPECT_LE(took, 90.0) << "the deadline must hold within 10 ms";
  EXPECT_GE(took, 70.0);
  Status s = c.status();
  EXPECT_EQ(s.state, State::Up);
  EXPECT_EQ(s.consecutive_failures, 1);
  EXPECT_GT(s.guard_remaining.count(), 0);
  EXPECT_LE(s.guard_remaining.count(), 200);

  // inside the guard: no I/O, not a failure
  t0 = Steady::now();
  for (int i = 0; i < 5; ++i) {
    auto g = c.predict(small_body());
    ASSERT_FALSE(g.has_value());
    EXPECT_EQ(g.error().kind, Error::Backoff);
    EXPECT_NE(g.error().message.find("draining"), std::string::npos) << g.error().message;
  }
  EXPECT_LT(ms_since(t0), 20.0);
  EXPECT_EQ(c.status().consecutive_failures, 1);
  EXPECT_EQ(server->stats()["predict_count"], 2);
}

TEST_F(ClientTest, DrainGuardAbsorbsTheCyclesAfterASlowReplyWithoutGoingDown)
{
  // The fake server serialises requests behind one lock like the real device. A reply delayed to 150 ms yields
  // exactly one Timeout at 80 ms; the abandoned request keeps the "device" until 150 ms. The 200 ms guard swallows
  // the 100 ms cycles at t=100 and t=200; the request at t=300 meets an idle device and succeeds.
  Client c(config());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  server->ctl({{"predict_queue", json::array({json{{"delay_ms", 150}}})}});

  std::vector<std::string> kinds;
  const auto start = Steady::now();
  for (int i = 0; i < 4; ++i) {
    std::this_thread::sleep_until(start + std::chrono::milliseconds(100 * i));
    const auto r = c.predict(small_body());
    kinds.push_back(r.has_value() ? "ok" : to_string(r.error().kind));
    EXPECT_EQ(c.status().state, State::Up) << "cycle " << i;
  }
  EXPECT_EQ(kinds, (std::vector<std::string>{"timeout", "backoff", "backoff", "ok"}));
  EXPECT_EQ(c.status().consecutive_failures, 0);
  const auto stats = server->stats();
  EXPECT_EQ(stats["predict_count"], 3) << "initial request, the slow one, the one after the guard: none inside the guard";
  EXPECT_EQ(stats["health_count"], 1) << "never Down, so never probed again";
  EXPECT_EQ(stats["peak_inflight"], 1);
  EXPECT_EQ(stats["connections"], 2) << "curl drops the connection of a timed-out request";
}

TEST_F(ClientTest, AHungDeviceTimesOutUntilTheFakeReleasesIt)
{
  Client c(config());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  server->ctl({{"predict", {{"hang", true}}}});
  const auto t0 = Steady::now();
  const auto r = c.predict(small_body());
  EXPECT_LE(ms_since(t0), 90.0);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Timeout);
  EXPECT_EQ(server->stats()["peak_inflight"], 1);

  server->ctl({{"predict", json::object()}, {"release", true}});  // the abandoned request finishes, the device is free
  sleep_ms(250);                                                    // past the 200 ms drain guard
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().consecutive_failures, 0);
}

TEST_F(ClientTest, ThreeTimeoutsGoDown)
{
  ManualClock clock;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  server->ctl({{"predict", {{"delay_ms", 150}}}});
  for (int i = 1; i <= 3; ++i) {
    clock.advance(200);  // past the drain guard of the previous timeout
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().kind, Error::Timeout);
    EXPECT_EQ(c.status().state, i < 3 ? State::Up : State::Down) << i;
  }
}

TEST_F(ClientTest, ThreeConsecutiveServerErrorsGoDownAndASuccessResetsTheCount)
{
  LogRecorder log;
  Client c(config(), log.fn());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  server->ctl({{"predict", {{"status", 500}, {"detail", "inference failed: boom"}}}});
  for (int k = 1; k <= 2; ++k) {
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().kind, Error::Server5xx);
    EXPECT_EQ(r.error().http_status, 500);
    EXPECT_NE(r.error().message.find("boom"), std::string::npos);
    EXPECT_EQ(c.status().state, State::Up);
    EXPECT_EQ(c.status().consecutive_failures, k);
  }
  server->ctl({{"predict", json::object()}});
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().consecutive_failures, 0);  // not "3 in total", "3 in a row"

  server->ctl({{"predict", {{"status", 500}}}});
  for (int k = 0; k < 3; ++k) {
    EXPECT_EQ(c.status().state, State::Up);
    ASSERT_FALSE(c.predict(small_body()).has_value());
  }
  EXPECT_EQ(c.status().state, State::Down);
  EXPECT_EQ(c.predict(small_body()).error().kind, Error::Backoff);
  EXPECT_EQ(log.count("Up -> Down"), 1);
}

TEST_F(ClientTest, ClientErrorsAreReturnedWithTheDetailAndDoNotChangeTheState)
{
  LogRecorder log;
  Client c(config(), log.fn());
  ASSERT_TRUE(c.predict(small_body()).has_value());

  auto r = c.predict(R"({"params":{}})");
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Client4xx);
  EXPECT_EQ(r.error().http_status, 400);
  EXPECT_NE(r.error().message.find("needs `inputs`"), std::string::npos) << r.error().message;

  const std::string b64 = small_body().substr(small_body().find("data\":\"") + 7);
  r = c.predict(wrap_body(b64.substr(0, b64.find('"')), R"({"nope":1})"));
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().http_status, 400);
  EXPECT_NE(r.error().message.find("unknown parameter"), std::string::npos) << r.error().message;

  r = c.predict("{not json");
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Client4xx);
  EXPECT_EQ(r.error().http_status, 422);

  for (int i = 0; i < 20; ++i) {
    ASSERT_FALSE(c.predict("{not json").has_value());
  }
  const Status s = c.status();
  EXPECT_EQ(s.state, State::Up);
  EXPECT_EQ(s.consecutive_failures, 0);
  EXPECT_FALSE(s.last_error.has_value());
  EXPECT_LE(log.count("rejected"), 3) << "identical 4xx replies must not be logged at the call rate";
  EXPECT_TRUE(c.predict(small_body()).has_value());
}

TEST_F(ClientTest, HealthAloneNeverResetsTheBackoffOnlyASuccessfulProbationRequestDoes)
{
  ManualClock clock;
  LogRecorder log;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg, log.fn());
  server->ctl({{"predict", {{"delay_ms", 150}}}});  // a hung device: /health still answers ok

  ASSERT_FALSE(c.predict(small_body()).has_value());  // probe ok, probation request times out
  EXPECT_EQ(c.status().state, State::Down);
  EXPECT_EQ(c.status().next_probe_in.count(), 200);
  EXPECT_EQ(log.count("Unknown"), 0);
  EXPECT_EQ(log.count("probation request failed"), 1);
  clock.advance(200);
  auto r = c.predict(small_body());  // health is ok again, the probation request times out again
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Timeout);
  EXPECT_EQ(c.status().next_probe_in.count(), 400) << "health ok must not reset the backoff";
  clock.advance(400);
  ASSERT_FALSE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().next_probe_in.count(), 800);
  EXPECT_EQ(server->stats()["health_count"], 3);

  server->ctl({{"predict", json::object()}});
  sleep_ms(600);  // the three abandoned requests still occupy the fake device (3 x 150 ms)
  clock.advance(800);
  r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  EXPECT_EQ(c.status().state, State::Up);
  EXPECT_FALSE(c.status().probation);
  EXPECT_EQ(c.status().last_backoff_ms, 0);
  EXPECT_EQ(log.count("Down -> Up"), 1);
}

TEST_F(ClientTest, FreshTcpConnectionAfterDownToUp)
{
  ManualClock clock;
  ClientConfig cfg = config();
  cfg.clock = clock.fn();
  Client c(cfg);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(server->stats()["connections"], 1);

  server->ctl({{"predict", {{"drop", "reset"}}}});  // the connection dies under the client, three times
  for (int k = 0; k < 3; ++k) {
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value());
    EXPECT_EQ(r.error().kind, Error::Unreachable);
  }
  ASSERT_EQ(c.status().state, State::Down);
  const int before = server->stats()["connections"];

  server->ctl({{"predict", json::object()}});
  clock.advance(200);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(server->stats()["connections"], before + 1) << "probe and probation request share one fresh connection";
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(c.predict(small_body()).has_value());
  }
  EXPECT_EQ(server->stats()["connections"], before + 1) << "and it is kept alive afterwards";
}

TEST_F(ClientTest, ConnectionDropsAndResetsAreFailures)
{
  Client c(config());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  for (const char * how : {"close", "reset"}) {
    server->ctl({{"predict", {{"drop", how}}}});
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value()) << how;
    EXPECT_EQ(r.error().kind, Error::Unreachable) << how << ": " << describe(r.error());
  }
  EXPECT_EQ(c.status().consecutive_failures, 2);
}

TEST_F(ClientTest, MalformedRepliesAreFailures)
{
  ClientConfig cfg = config();
  Client c(cfg);
  ASSERT_TRUE(c.predict(small_body()).has_value());

  server->ctl({{"predict", {{"raw_body", "<html>boom</html>"}}}});
  auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::BadResponse);
  EXPECT_EQ(c.status().consecutive_failures, 1);

  server->ctl({{"predict", {{"raw_body", "[1,2]"}}}});
  EXPECT_EQ(c.predict(small_body()).error().kind, Error::BadResponse);

  server->ctl({{"predict", {{"model", "centerpoint-p150"}}}});
  r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::WrongModel);
  EXPECT_EQ(c.status().state, State::Down) << "three failures in a row";

  ClientConfig capped = config();
  capped.max_response_bytes = 1000;
  Client small(capped);
  server->ctl({{"predict", json::object()}});
  r = small.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::BadResponse);
  EXPECT_NE(r.error().message.find("larger than 1000"), std::string::npos) << r.error().message;
}

TEST(ClientWire, CorruptNpzReplyIsRejectedByTheReaderAndTheGoodOneParses)
{
  FakeServer server({"--schema", "none", "--response", tt_test::test_dir() + "/data/response_3_neighbors.json"});
  ASSERT_TRUE(server.start());
  ClientConfig cfg;
  cfg.base_url = server.url();
  cfg.expected_model = kModel;
  Client c(cfg);

  server.ctl({{"predict", {{"bad_crc", true}}}});
  auto r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << "the client does not look inside the arrays: " << describe(r.error());
  for (const char * which : {"poses", "predicted_agents"}) {
    const json & blob = std::string(which) == "poses" ? (*r)["arrays"]["poses"] : (*r)["predicted_agents"];
    const auto a = decode_array(blob);
    ASSERT_FALSE(a.has_value()) << which;
    EXPECT_NE(a.error().message.find("CRC32"), std::string::npos) << a.error().message;
  }

  server.ctl({{"predict", json::object()}});
  r = c.predict(small_body());
  ASSERT_TRUE(r.has_value());
  const auto agents = decode_array((*r)["predicted_agents"]);
  ASSERT_TRUE(agents.has_value()) << describe(agents.error());
  EXPECT_EQ(agents->shape, (std::vector<std::int64_t>{3, 80, 5}));
  EXPECT_EQ((*r)["meta"]["predicted_agent_rows"], (json{3, 7, 12}));
}

TEST(ClientDeadline, UnroutableAddressAndUnknownHostStayInsideTheDeadline)
{
  const char * urls[] = {"http://10.255.255.1:20000", "http://ttaw-no-such-host.invalid:20000"};
  for (const char * url : urls) {
    ClientConfig cfg;
    cfg.base_url = url;
    Client c(cfg);
    const auto t0 = Steady::now();
    const auto r = c.predict(small_body());
    const double took = ms_since(t0);
    ASSERT_FALSE(r.has_value()) << url;
    EXPECT_EQ(r.error().kind, Error::Unreachable) << url << ": " << describe(r.error());
    EXPECT_LE(took, cfg.request_timeout_ms + 10.0) << url << " took " << took << " ms (" << describe(r.error()) << ")";
    EXPECT_LE(took, cfg.health_timeout_ms + 10.0) << url << " the probe is bounded by health_timeout_ms";
    EXPECT_EQ(c.status().state, State::Down);
    const auto t1 = Steady::now();
    EXPECT_EQ(c.predict(small_body()).error().kind, Error::Backoff);
    EXPECT_LT(ms_since(t1), 5.0);
  }
}

TEST_F(ClientTest, ProbeAndPredictShareOneDeadline)
{
  server->ctl({{"health", {{"delay_ms", 25}}}, {"predict", {{"delay_ms", 500}}}});
  Client c(config());
  CallStats st;
  const auto t0 = Steady::now();
  const auto r = c.predict(small_body(), &st);
  const double took = ms_since(t0);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Timeout);
  EXPECT_LE(took, 90.0) << "probe (" << st.probe_ms << " ms) and request share request_timeout_ms";
  EXPECT_GE(st.probe_ms, 20.0);

  // a probe that does not answer within health_timeout_ms ends the call after 30 ms, not 80
  server->ctl({{"reset", true}, {"health", {{"delay_ms", 300}}}});
  Client slow(config());
  const auto t1 = Steady::now();
  const auto s = slow.predict(small_body());
  EXPECT_LE(ms_since(t1), 40.0);
  ASSERT_FALSE(s.has_value());
  EXPECT_EQ(s.error().kind, Error::Timeout);
  EXPECT_EQ(slow.status().state, State::Down);
  EXPECT_EQ(server->stats()["predict_count"], 0) << "the slow probe ended the call: no /predict was sent";
}

TEST_F(ClientTest, WaitReadyBlocksUntilHealthIsOk)
{
  server->ctl({{"starting", true}});
  Client c(config());
  std::thread opener([this] {sleep_ms(300); server->ctl({{"starting", false}});});
  const auto t0 = Steady::now();
  const auto r = c.wait_ready(std::chrono::milliseconds(3000));
  opener.join();
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  EXPECT_GE(ms_since(t0), 250.0);
  EXPECT_LT(ms_since(t0), 1500.0);

  server->ctl({{"starting", true}});
  const auto late = c.wait_ready(std::chrono::milliseconds(150));
  ASSERT_FALSE(late.has_value());
  EXPECT_EQ(late.error().kind, Error::Starting);
  EXPECT_NE(late.error().message.find("not ready after 150 ms"), std::string::npos);
}

#ifdef TT_CLIENT_PROBE_EXE
TEST(ProbeCli, SendsRequestsPrintsTimingsAndWritesTheReply)
{
  FakeServer server;
  ASSERT_TRUE(server.start());
  const std::string out = tt_test::make_temp_dir() + "/reply.json";
  std::string text;
  const std::string exe = TT_CLIENT_PROBE_EXE;
  EXPECT_EQ(tt_test::run_capture(exe + " --url " + server.url() + " --model " + kModel + " --n 4 --timeout-ms 1000 --out " + out, &text), 0) << text;
  EXPECT_NE(text.find("summary: calls=4 ok=4"), std::string::npos) << text;
  EXPECT_NE(text.find("rtt_ms (ok calls): p50="), std::string::npos) << text;
  EXPECT_NE(text.find("Unknown -> Up"), std::string::npos) << text;
  const auto reply = json::parse(tt_test::read_file(out), nullptr, false);
  ASSERT_TRUE(reply.is_object());
  EXPECT_TRUE(decode_array(reply["arrays"]["poses"]).has_value());
  const auto stats = server.stats();
  EXPECT_EQ(stats["predict_count"], 4);
  EXPECT_EQ(stats["last_request"]["inputs"].size(), 15u);  // --synthetic is the default: the 15 planner tensors
  EXPECT_EQ(stats["last_request"]["params"]["stopping_threshold"], 0.0);
  EXPECT_EQ(stats["connections"], 1);

  EXPECT_EQ(tt_test::run_capture(exe + " --url " + server.url() + " --model other --n 1", &text), 1);
  EXPECT_NE(text.find("wrong_model"), std::string::npos) << text;
  EXPECT_EQ(tt_test::run_capture(exe + " --url http://127.0.0.1:1 --n 2", &text), 1);
  EXPECT_NE(text.find("summary: calls=2 ok=0 backoff=1 unreachable=1"), std::string::npos) << text;
  EXPECT_EQ(tt_test::run_capture(exe + " --bogus 2>&1", &text), 2);
}
#endif
