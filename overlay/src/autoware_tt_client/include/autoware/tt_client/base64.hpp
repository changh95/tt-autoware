// SPDX-License-Identifier: Apache-2.0
#ifndef AUTOWARE__TT_CLIENT__BASE64_HPP_
#define AUTOWARE__TT_CLIENT__BASE64_HPP_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace autoware::tt_client
{

/// Standard alphabet, '=' padding, no line breaks (what Python's base64.b64encode produces).
std::string base64_encode(const void * data, std::size_t size);

/// Same, appended to `out` (lets a caller build a request body without an extra copy).
void base64_encode_append(std::string & out, const void * data, std::size_t size);

/// Strict decoder: standard alphabet, padding required, no whitespace. nullopt on any violation.
std::optional<std::string> base64_decode(std::string_view text);

}  // namespace autoware::tt_client

#endif  // AUTOWARE__TT_CLIENT__BASE64_HPP_
