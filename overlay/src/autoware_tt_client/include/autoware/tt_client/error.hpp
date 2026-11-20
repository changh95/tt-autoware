// SPDX-License-Identifier: Apache-2.0
#ifndef AUTOWARE__TT_CLIENT__ERROR_HPP_
#define AUTOWARE__TT_CLIENT__ERROR_HPP_

#include <tl/expected.hpp>

#include <string>
#include <utility>

namespace autoware::tt_client
{

/// What went wrong. `http_status` is 0 when no HTTP status was received.
struct Error
{
  enum Kind {
    Unreachable,  ///< resolve/connect failed or timed out, connection dropped, refused
    Timeout,      ///< the request was sent, the reply did not arrive within the deadline
    Starting,     ///< the server answers but is not ready (/health "starting"/"error", HTTP 503)
    WrongModel,   ///< /health or the reply names another model than ClientConfig::expected_model
    Client4xx,    ///< HTTP 4xx: a request bug, message holds the server's "detail"
    Server5xx,    ///< HTTP 5xx (other than 503)
    BadResponse,  ///< not JSON, unexpected status, oversized, malformed npz
    Backoff       ///< no I/O was done: Down with the backoff pending, or inside the drain guard
  };
  Kind kind = Unreachable;
  int http_status = 0;
  std::string message;
};

template <class T>
using Result = tl::expected<T, Error>;

const char * to_string(Error::Kind kind);

/// "<kind>: <message>" (plus the HTTP status when there is one), for logs and diagnostics.
std::string describe(const Error & error);

inline tl::unexpected<Error> make_error(Error::Kind kind, std::string message, int http_status = 0)
{
  return tl::unexpected<Error>(Error{kind, http_status, std::move(message)});
}

}  // namespace autoware::tt_client

#endif  // AUTOWARE__TT_CLIENT__ERROR_HPP_
