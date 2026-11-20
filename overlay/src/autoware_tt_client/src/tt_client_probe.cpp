// SPDX-License-Identifier: Apache-2.0
// tt_client_probe: sends planner inputs to a ttaw model server through autoware_tt_client, prints one line per
// call (wall-clock stamp, result, timings, client state) and the client's transition logs.
#include "autoware/tt_client/tt_client.hpp"
#include "planner_tensors.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace autoware::tt_client;  // NOLINT

namespace
{
volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) {g_stop = 1;}

const char kUsage[] =
  "usage: tt_client_probe --url URL [options]\n"
  "  --model NAME           expected model name (default: accept any)\n"
  "  --npz FILE             send this .npz file (base64 of the file as is) as inputs.data\n"
  "  --synthetic            send 15 synthetic planner tensors (default when no --npz)\n"
  "  --params tt|default|JSON   tt: stopping_threshold=0, velocity_smoothing_window=1 (default);\n"
  "                         default: no params; or a JSON object text\n"
  "  --output-format npz|json   (default npz)\n"
  "  --n N                  number of calls (default 1)\n"
  "  --loop                 run until SIGINT/SIGTERM\n"
  "  --period-ms P          start a call every P ms (default 0: back to back)\n"
  "  --timeout-ms T         request deadline (default 80)\n"
  "  --connect-timeout-ms T (default 20)   --health-timeout-ms T (default 30)\n"
  "  --backoff-initial-ms T (default 200)  --backoff-max-ms T (default 2000)\n"
  "  --guard-ms T           drain guard after a timeout (default 200)\n"
  "  --failures N           consecutive failures before Down (default 3)\n"
  "  --with-expect          do NOT send the empty Expect header (measures libcurl's 100-continue)\n"
  "  --wait-ready S         block up to S seconds for /health before the first call\n"
  "  --health-only          only probe /health (once per period) and print the reply\n"
  "  --out FILE             write the last successful reply (JSON) to FILE\n"
  "  -q                     no per-call lines, only transitions and the summary\n"
  "exit status: 0 if the last call succeeded, 1 otherwise, 2 on usage errors\n";

double wall_s()
{
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double percentile(std::vector<double> v, double p)
{
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(pos);
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

double timing(const nlohmann::json & reply, const char * key)
{
  if (reply.contains("timing_ms") && reply["timing_ms"].is_object() && reply["timing_ms"].contains(key) &&
    reply["timing_ms"][key].is_number())
  {
    return reply["timing_ms"][key].get<double>();
  }
  return -1.0;
}
}  // namespace

int main(int argc, char ** argv)
{
  ClientConfig cfg;
  std::string npz_file;
  std::string params = "tt";
  std::string output_format = "npz";
  std::string out_file;
  long n = 1;
  bool loop = false;
  bool quiet = false;
  bool health_only = false;
  int period_ms = 0;
  double wait_ready_s = 0.0;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&]() -> std::string {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "%s needs a value\n%s", a.c_str(), kUsage);
          std::exit(2);
        }
        return argv[++i];
      };
    if (a == "--url") {cfg.base_url = value();}
    else if (a == "--model") {cfg.expected_model = value();}
    else if (a == "--npz") {npz_file = value();}
    else if (a == "--synthetic") {npz_file.clear();}
    else if (a == "--params") {params = value();}
    else if (a == "--output-format") {output_format = value();}
    else if (a == "--n") {n = std::stol(value());}
    else if (a == "--loop") {loop = true;}
    else if (a == "--period-ms") {period_ms = std::stoi(value());}
    else if (a == "--timeout-ms") {cfg.request_timeout_ms = std::stoi(value());}
    else if (a == "--connect-timeout-ms") {cfg.connect_timeout_ms = std::stoi(value());}
    else if (a == "--health-timeout-ms") {cfg.health_timeout_ms = std::stoi(value());}
    else if (a == "--backoff-initial-ms") {cfg.backoff_initial_ms = std::stoi(value());}
    else if (a == "--backoff-max-ms") {cfg.backoff_max_ms = std::stoi(value());}
    else if (a == "--guard-ms") {cfg.timeout_guard_ms = std::stoi(value());}
    else if (a == "--failures") {cfg.down_after_failures = std::stoi(value());}
    else if (a == "--with-expect") {cfg.disable_expect = false;}
    else if (a == "--wait-ready") {wait_ready_s = std::stod(value());}
    else if (a == "--health-only") {health_only = true;}
    else if (a == "--out") {out_file = value();}
    else if (a == "-q") {quiet = true;}
    else if (a == "-h" || a == "--help") {std::fputs(kUsage, stdout); return 0;}
    else {std::fprintf(stderr, "unknown option %s\n%s", a.c_str(), kUsage); return 2;}
  }
  if (cfg.base_url.empty() || (output_format != "npz" && output_format != "json")) {
    std::fputs(kUsage, stderr);
    return 2;
  }

  // ---- request body: inputs (+ params) (+ output_format) ----
  std::string npz_b64;
  std::vector<std::vector<float>> storage;
  if (!npz_file.empty()) {
    std::ifstream f(npz_file, std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "cannot read %s\n", npz_file.c_str());
      return 2;
    }
    const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    npz_b64 = base64_encode(raw.data(), raw.size());
  } else {
    npz_b64 = npz_stored_base64(make_synthetic_inputs(storage));
  }
  std::string body = R"({"inputs":{"format":"npz","data":")" + npz_b64 + R"("})";
  if (params == "tt") {
    body += R"(,"params":{"velocity_smoothing_window":1,"stopping_threshold":0.0})";
  } else if (params != "default") {
    if (!nlohmann::json::parse(params, nullptr, false).is_object()) {
      std::fputs("--params: expected tt, default or a JSON object\n", stderr);
      return 2;
    }
    body += ",\"params\":" + params;
  }
  if (output_format == "npz") {
    body += R"(,"output_format":"npz")";
  }
  body += "}";

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  const auto log = [](LogLevel level, const std::string & text) {
      std::printf("%.3f LOG %s %s\n", wall_s(), level == LogLevel::Info ? "info" : level == LogLevel::Warn ? "warn" : "error",
                  text.c_str());
      std::fflush(stdout);
    };
  Client client(cfg, log);

  if (wait_ready_s > 0.0) {
    const auto r = client.wait_ready(std::chrono::milliseconds(static_cast<long>(wait_ready_s * 1000)));
    std::printf("%.3f wait_ready %s\n", wall_s(), r ? "ok" : describe(r.error()).c_str());
    std::fflush(stdout);
  }

  std::vector<double> rtt_ok;
  std::vector<double> server_total;
  std::vector<double> server_decode;
  std::map<std::string, long> errors;
  long calls = 0;
  long ok = 0;
  bool last_ok = false;
  nlohmann::json last_reply;
  auto next_start = std::chrono::steady_clock::now();

  while (!g_stop && (loop || calls < n)) {
    ++calls;
    CallStats st;
    Result<nlohmann::json> reply = nlohmann::json();
    const double stamp = wall_s();
    if (health_only) {
      const auto t0 = std::chrono::steady_clock::now();
      reply = client.health();
      st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else {
      reply = client.predict(body, &st);
    }
    const Status s = client.status();
    last_ok = static_cast<bool>(reply);
    if (reply) {
      ++ok;
      rtt_ok.push_back(st.total_ms);
      last_reply = *reply;
      const double total = timing(*reply, "total");
      const double decode = timing(*reply, "decode");
      if (total >= 0.0) {server_total.push_back(total);}
      if (decode >= 0.0) {server_decode.push_back(decode);}
      if (!quiet && health_only) {
        std::printf("%.3f #%ld ok health status=%s model=%s rtt=%.2fms\n", stamp, calls,
                    reply->value("status", "?").c_str(), reply->value("model", "?").c_str(), st.total_ms);
      } else if (!quiet) {
        std::printf("%.3f #%ld ok http=%ld rtt=%.2fms server_total=%.2f decode=%.2f newconn=%d connect=%.2fms state=%s bytes=%zu\n",
                    stamp, calls, st.http_status, st.total_ms, total, decode, st.new_connection ? 1 : 0, st.connect_ms,
                    to_string(s.state), st.response_bytes);
      }
    } else {
      ++errors[to_string(reply.error().kind)];
      if (!quiet) {
        std::printf("%.3f #%ld ERR kind=%s http=%d rtt=%.2fms state=%s fail=%d msg=\"%s\"\n", stamp, calls,
                    to_string(reply.error().kind), reply.error().http_status, st.total_ms, to_string(s.state),
                    s.consecutive_failures, reply.error().message.c_str());
      }
    }
    std::fflush(stdout);
    if (period_ms > 0) {
      next_start += std::chrono::milliseconds(period_ms);
      const auto now = std::chrono::steady_clock::now();
      if (next_start > now) {
        std::this_thread::sleep_for(next_start - now);
      } else {
        next_start = now;  // overran the period: do not burst to catch up
      }
    }
  }

  std::printf("summary: calls=%ld ok=%ld", calls, ok);
  for (const auto & kv : errors) {
    std::printf(" %s=%ld", kv.first.c_str(), kv.second);
  }
  std::printf("\n");
  if (!rtt_ok.empty()) {
    std::printf("rtt_ms (ok calls): p50=%.2f p95=%.2f p99=%.2f max=%.2f\n", percentile(rtt_ok, 0.5), percentile(rtt_ok, 0.95),
                percentile(rtt_ok, 0.99), percentile(rtt_ok, 1.0));
  }
  if (!server_total.empty()) {
    std::printf("server total_ms: p50=%.2f p95=%.2f max=%.2f   decode_ms: p50=%.2f p95=%.2f max=%.2f\n",
                percentile(server_total, 0.5), percentile(server_total, 0.95), percentile(server_total, 1.0),
                percentile(server_decode, 0.5), percentile(server_decode, 0.95), percentile(server_decode, 1.0));
  }
  if (!out_file.empty() && ok > 0) {
    std::ofstream(out_file) << last_reply.dump() << "\n";
  }
  return last_ok ? 0 : 1;
}
