// SPDX-License-Identifier: Apache-2.0
// Test helpers: run the Python fake server as a child process, talk to its control port, call python3.
#ifndef TEST_UTIL_HPP_
#define TEST_UTIL_HPP_

#include <curl/curl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef TT_CLIENT_TEST_DIR
#error "TT_CLIENT_TEST_DIR must point at the package's test directory"
#endif

namespace tt_test
{

inline std::string python_exe()
{
  const char * p = std::getenv("TT_CLIENT_TEST_PYTHON");
  return p != nullptr ? p : "python3";
}

/// Runs a shell command, returns its exit status and captured stdout.
inline int run_capture(const std::string & command, std::string * out)
{
  std::string text;
  FILE * pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return -1;
  }
  char buf[4096];
  std::size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, pipe)) > 0) {
    text.append(buf, n);
  }
  const int status = pclose(pipe);
  if (out != nullptr) {
    *out = text;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

inline bool python_has_numpy()
{
  static const bool ok = run_capture(python_exe() + " -B -c 'import numpy' >/dev/null 2>&1", nullptr) == 0;
  return ok;
}

inline std::string test_dir() {return TT_CLIENT_TEST_DIR;}

inline std::string read_file(const std::string & path)
{
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

inline std::vector<std::string> & temp_dirs()
{
  static std::vector<std::string> dirs;
  return dirs;
}

/// A fresh directory under /tmp, removed when the test process exits.
inline std::string make_temp_dir()
{
  static const bool registered = [] {
      temp_dirs();  // construct the registry first so that it outlives the atexit handler
      std::atexit([] {
          for (const auto & d : temp_dirs()) {
            std::error_code ec;
            std::filesystem::remove_all(d, ec);
          }
        });
      return true;
    }();
  (void)registered;
  char tmpl[] = "/tmp/tt_client_test_XXXXXX";
  const char * d = mkdtemp(tmpl);
  if (d == nullptr) {
    return "/tmp";
  }
  temp_dirs().push_back(d);
  return d;
}

namespace detail
{
inline std::size_t sink(char * p, std::size_t s, std::size_t n, void * u)
{
  static_cast<std::string *>(u)->append(p, s * n);
  return s * n;
}
}  // namespace detail

/// Plain blocking HTTP helper for the control port (separate from the client under test).
inline nlohmann::json http_json(const std::string & url, const std::string * post_body = nullptr)
{
  CURL * c = curl_easy_init();
  std::string out;
  curl_slist * h = curl_slist_append(nullptr, "Content-Type: application/json");
  curl_easy_setopt(c, CURLOPT_URL, url.c_str());
  curl_easy_setopt(c, CURLOPT_NOPROXY, "*");
  curl_easy_setopt(c, CURLOPT_TIMEOUT, 10L);
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, detail::sink);
  curl_easy_setopt(c, CURLOPT_WRITEDATA, &out);
  if (post_body != nullptr) {
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, post_body->c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, h);
  }
  const CURLcode rc = curl_easy_perform(c);
  curl_slist_free_all(h);
  curl_easy_cleanup(c);
  return rc == CURLE_OK ? nlohmann::json::parse(out, nullptr, false) : nlohmann::json();
}

/// The Python fake server (test/fake_ttaw_server.py) as a child process.
class FakeServer
{
public:
  explicit FakeServer(std::vector<std::string> extra_args = {}) : extra_(std::move(extra_args)) {}
  ~FakeServer() {stop();}

  /// Starts the server on `port` (0: any free port; pass the old port to restart on it).
  bool start(int port = 0)
  {
    dir_ = dir_.empty() ? make_temp_dir() : dir_;
    const std::string portfile = dir_ + "/port.json";
    std::remove(portfile.c_str());
    pid_ = fork();
    if (pid_ < 0) {
      return false;
    }
    if (pid_ == 0) {
      std::vector<std::string> args = {python_exe(), "-I", "-B", test_dir() + "/fake_ttaw_server.py", "--host", "127.0.0.1",
        "--port", std::to_string(port), "--portfile", portfile};
      args.insert(args.end(), extra_.begin(), extra_.end());
      std::vector<char *> argv;
      for (auto & a : args) {
        argv.push_back(a.data());
      }
      argv.push_back(nullptr);
      execvp(argv[0], argv.data());
      _exit(127);
    }
    for (int i = 0; i < 300; ++i) {  // up to 15 s
      std::ifstream f(portfile);
      const auto j = nlohmann::json::parse(f, nullptr, false);
      if (j.is_object() && j.contains("port")) {
        port_ = j["port"];
        ctl_port_ = j["ctl_port"];
        return true;
      }
      int status = 0;
      if (waitpid(pid_, &status, WNOHANG) == pid_) {
        pid_ = -1;
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop();
    return false;
  }

  void stop()
  {
    if (pid_ > 0) {
      kill(pid_, SIGTERM);
      int status = 0;
      for (int i = 0; i < 100 && waitpid(pid_, &status, WNOHANG) == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      if (waitpid(pid_, &status, WNOHANG) == 0) {
        kill(pid_, SIGKILL);
        waitpid(pid_, &status, 0);
      }
      pid_ = -1;
    }
  }

  int port() const {return port_;}
  std::string url() const {return "http://127.0.0.1:" + std::to_string(port_);}

  nlohmann::json ctl(const nlohmann::json & command) const
  {
    const std::string body = command.dump();
    return http_json("http://127.0.0.1:" + std::to_string(ctl_port_) + "/ctl", &body);
  }

  nlohmann::json stats() const {return http_json("http://127.0.0.1:" + std::to_string(ctl_port_) + "/stats");}

  /// Header value (case-insensitive name) of the n-th recorded request, or "" if absent.
  static std::string header(const nlohmann::json & request, const std::string & name)
  {
    for (const auto & kv : request["headers"]) {
      std::string k = kv[0];
      std::string lower;
      for (char c : k) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
      }
      if (lower == name) {
        return kv[1];
      }
    }
    return "";
  }

private:
  std::vector<std::string> extra_;
  std::string dir_;
  pid_t pid_ = -1;
  int port_ = 0;
  int ctl_port_ = 0;
};

}  // namespace tt_test

#endif  // TEST_UTIL_HPP_
