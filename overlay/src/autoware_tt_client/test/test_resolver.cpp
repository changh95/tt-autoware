// SPDX-License-Identifier: Apache-2.0
// Name resolution of the client: a stalled resolver must not stall predict()/health(). This executable defines
// its own getaddrinfo() (it interposes the libc one for libcurl and for the client's lookup thread) so that
// the resolver can be stalled or failed on demand, for the names below only; every other name goes to libc.
//
//   ttaw-stall.test   sleeps g_stall_ms, then answers 127.0.0.1
//   ttaw-fail.test    fails at once with EAI_NONAME
//   ttaw-v6.test      answers ::1
#include "autoware/tt_client/tt_client.hpp"
#include "test_util.hpp"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <netdb.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

using namespace autoware::tt_client;  // NOLINT
using tt_test::FakeServer;
using Steady = std::chrono::steady_clock;

namespace
{
constexpr const char * kModel = "diffusion-planner-p150";
std::atomic<int> g_stall_ms{0};
std::atomic<int> g_stall_calls{0};  // getaddrinfo() calls for ttaw-stall.test
std::atomic<int> g_all_calls{0};    // getaddrinfo() calls for any name

const int kCurlInit = [] {curl_global_init(CURL_GLOBAL_DEFAULT); return 0;}();

double ms_since(Steady::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Steady::now() - t0).count();
}

void sleep_ms(int ms) {std::this_thread::sleep_for(std::chrono::milliseconds(ms));}

std::string small_body()
{
  static const std::vector<float> v = {1.f, 2.f, 3.f, 4.f};
  return R"({"inputs":{"format":"npz","data":")" + npz_stored_base64({NamedF32{"x", {1, 4}, v.data()}}) +
         R"("},"params":{"velocity_smoothing_window":1,"stopping_threshold":0.0},"output_format":"npz"})";
}
}  // namespace

extern "C" int getaddrinfo(const char * node, const char * service, const struct addrinfo * hints, struct addrinfo ** res)
{
  using Fn = int (*)(const char *, const char *, const struct addrinfo *, struct addrinfo **);
  static const Fn real = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "getaddrinfo"));
  ++g_all_calls;
  if (node != nullptr && std::strcmp(node, "ttaw-fail.test") == 0) {
    return EAI_NONAME;
  }
  if (node != nullptr && std::strcmp(node, "ttaw-stall.test") == 0) {
    ++g_stall_calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(g_stall_ms.load()));
    return real("127.0.0.1", service, hints, res);
  }
  if (node != nullptr && std::strcmp(node, "ttaw-v6.test") == 0) {
    return real("::1", service, hints, res);
  }
  return real(node, service, hints, res);
}

class ResolverTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    server = std::make_unique<FakeServer>(std::vector<std::string>{"--schema", "none"});
    ASSERT_TRUE(server->start());
    g_stall_ms = 0;
    g_stall_calls = 0;
    g_all_calls = 0;
  }

  void TearDown() override
  {
    sleep_ms(g_stall_ms.load() + 50);  // let an abandoned lookup thread finish before the process may exit
  }

  ClientConfig config(const std::string & host)
  {
    ClientConfig c;
    c.base_url = "http://" + host + ":" + std::to_string(server->port());
    c.expected_model = kModel;
    return c;
  }

  std::unique_ptr<FakeServer> server;
};

TEST_F(ResolverTest, ShimIsInEffect)
{
  // guards the premise of this file: the interposed getaddrinfo() is the one libcurl and the client call
  addrinfo * res = nullptr;
  g_stall_ms = 0;
  ASSERT_EQ(getaddrinfo("ttaw-stall.test", "80", nullptr, &res), 0);
  freeaddrinfo(res);
  EXPECT_EQ(g_stall_calls.load(), 1);
  EXPECT_EQ(getaddrinfo("ttaw-fail.test", "80", nullptr, &res), EAI_NONAME);
}

TEST_F(ResolverTest, StalledLookupStaysInsideTheDeadlineAndTheLateAnswerIsUsed)
{
  g_stall_ms = 700;
  Client c(config("ttaw-stall.test"));  // request_timeout_ms 80, connect 20, health 30
  const auto start = Steady::now();

  auto t0 = Steady::now();
  auto r = c.predict(small_body());
  double took = ms_since(t0);
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Unreachable) << describe(r.error());
  EXPECT_NE(r.error().message.find("name lookup"), std::string::npos) << describe(r.error());
  EXPECT_LE(took, 30.0 + 15.0) << "the probe is bounded by connect/health timeout, took " << took << " ms";
  EXPECT_EQ(c.status().state, State::Down);

  t0 = Steady::now();
  EXPECT_EQ(c.predict(small_body()).error().kind, Error::Backoff);
  EXPECT_LT(ms_since(t0), 5.0);

  // health() during the stall: still bounded, and still the same single lookup (no thread per call)
  for (int i = 0; i < 5; ++i) {
    t0 = Steady::now();
    const auto h = c.health();
    took = ms_since(t0);
    ASSERT_FALSE(h.has_value());
    EXPECT_EQ(h.error().kind, Error::Unreachable) << describe(h.error());
    EXPECT_LE(took, 30.0 + 15.0) << "health() #" << i << " took " << took << " ms";
    sleep_ms(20);
  }
  EXPECT_EQ(g_stall_calls.load(), 1) << "one lookup is shared by all calls while it runs";
  EXPECT_EQ(server->stats()["connections"], 0);

  // the lookup ends: its answer is collected by the next call, libcurl gets the numeric address and connects
  Result<nlohmann::json> h = c.health();
  while (!h.has_value() && ms_since(start) < 5000) {
    sleep_ms(20);
    h = c.health();
  }
  ASSERT_TRUE(h.has_value()) << describe(h.error());
  EXPECT_GE(ms_since(start), 600.0) << "the stalled resolver answered after about 700 ms";
  EXPECT_EQ(g_stall_calls.load(), 1) << "libcurl must not have looked the name up itself";

  // the backoff of the first failed probe (200 ms) has long expired
  CallStats st;
  const auto ok = c.predict(small_body(), &st);
  ASSERT_TRUE(ok.has_value()) << describe(ok.error());
  EXPECT_EQ(c.status().state, State::Up);
  EXPECT_EQ(g_stall_calls.load(), 1) << "the resolved address is kept while the server answers";
  for (int i = 0; i < 5; ++i) {
    ASSERT_TRUE(c.predict(small_body()).has_value());
  }
  EXPECT_EQ(g_stall_calls.load(), 1);
  EXPECT_EQ(server->stats()["connections"], 1);
}

TEST_F(ResolverTest, FailedLookupIsUnreachableWithTheResolverMessage)
{
  Client c(config("ttaw-fail.test"));
  const auto t0 = Steady::now();
  const auto r = c.predict(small_body());
  ASSERT_FALSE(r.has_value());
  EXPECT_EQ(r.error().kind, Error::Unreachable);
  EXPECT_NE(r.error().message.find("Could not resolve host"), std::string::npos) << describe(r.error());
  EXPECT_NE(r.error().message.find("ttaw-fail.test"), std::string::npos) << describe(r.error());
  EXPECT_LE(ms_since(t0), 20.0);
  EXPECT_EQ(c.status().state, State::Down);
}

TEST_F(ResolverTest, AddressIsLookedUpAgainAfterAConnectionFailure)
{
  Client c(config("ttaw-stall.test"));  // g_stall_ms = 0: answers at once
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(g_stall_calls.load(), 1);
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(g_stall_calls.load(), 1) << "kept while the connection works";

  server->ctl({{"predict", {{"drop", "close"}}}});
  ASSERT_FALSE(c.predict(small_body()).has_value());
  EXPECT_EQ(c.status().state, State::Up);  // one failure of three
  server->ctl({{"predict", nlohmann::json::object()}});
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(g_stall_calls.load(), 2) << "a transport failure invalidates the address (the server may have moved)";
}

TEST_F(ResolverTest, IpLiteralsAreNotLookedUp)
{
  Client c(config("127.0.0.1"));
  ASSERT_TRUE(c.predict(small_body()).has_value());
  ASSERT_TRUE(c.predict(small_body()).has_value());
  EXPECT_EQ(g_all_calls.load(), 0) << "no lookup thread for an address literal, and libcurl needs none";
}

TEST_F(ResolverTest, UnparsableOrForeignUrlsFailCleanlyWithoutALookup)
{
  for (const char * url : {"", "http://", "ftp://127.0.0.1:9/", "gopher://ttaw-stall.test:70/"}) {
    ClientConfig cfg;
    cfg.base_url = url;
    Client c(cfg);
    const auto t0 = Steady::now();
    const auto r = c.predict(small_body());
    ASSERT_FALSE(r.has_value()) << url;
    EXPECT_EQ(r.error().kind, Error::Unreachable) << url << ": " << describe(r.error());
    EXPECT_LE(ms_since(t0), 80.0 + 10.0) << url;
  }
  EXPECT_EQ(g_stall_calls.load(), 0);
}

TEST(ResolverIpv6, NameResolvingToAnIpv6AddressConnectsThroughCurlopt_resolve)
{
  FakeServer server({"--schema", "none", "--host", "::1"});  // the later --host wins over the helper's default
  if (!server.start()) {
    GTEST_SKIP() << "no IPv6 loopback here";
  }
  g_all_calls = 0;
  ClientConfig cfg;
  cfg.base_url = "http://ttaw-v6.test:" + std::to_string(server.port());
  cfg.expected_model = kModel;
  Client c(cfg);
  const auto r = c.predict(small_body());
  ASSERT_TRUE(r.has_value()) << describe(r.error());
  EXPECT_EQ(g_all_calls.load(), 1) << "one lookup by the client, none by libcurl";
  EXPECT_EQ(server.stats()["connections"], 1);

  ClientConfig literal;
  literal.base_url = "http://[::1]:" + std::to_string(server.port());
  literal.expected_model = kModel;
  Client l(literal);
  ASSERT_TRUE(l.predict(small_body()).has_value());
  EXPECT_EQ(g_all_calls.load(), 1) << "an IPv6 literal needs no lookup";
}
