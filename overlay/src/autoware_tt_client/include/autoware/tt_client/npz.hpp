// SPDX-License-Identifier: Apache-2.0
#ifndef AUTOWARE__TT_CLIENT__NPZ_HPP_
#define AUTOWARE__TT_CLIENT__NPZ_HPP_

#include "autoware/tt_client/error.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace autoware::tt_client
{

/// A float32 array to write: a NON-OWNING view. `data` must stay valid until the writer returns and
/// hold product(shape) floats (C order, little-endian host). Example:
///   NamedF32{"ego_current_state", {1, 10}, v.data()}
struct NamedF32
{
  std::string name;
  std::vector<std::int64_t> shape;
  const float * data = nullptr;
};

/// A decoded float32 array (owning, C order).
struct NdF32
{
  std::vector<std::int64_t> shape;
  std::vector<float> data;
};

/// Number of elements of a shape; -1 on a negative dimension or overflow. The empty shape is a scalar (1).
std::int64_t element_count(const std::vector<std::int64_t> & shape);

/// Writes an UNCOMPRESSED (stored) .npz with one `<name>.npy` member (npy 1.0, '<f4', C order) per array.
/// Plain zip, no zip64: members must be below 4 GiB. numpy.load reads it back bit for bit.
/// Throws std::invalid_argument on an empty or duplicate name, a bad shape, a null `data` with elements,
/// or a member that does not fit a plain zip.
std::string npz_stored(const std::vector<NamedF32> & arrays);

/// npz_stored() followed by base64 (what `inputs.data` of POST /predict carries).
std::string npz_stored_base64(const std::vector<NamedF32> & arrays);

/// Reads every member of a STORED npz (compression method 0 only; no inflate in this library).
/// ZIP64-tolerant: members written by numpy's savez carry local headers whose 32-bit size fields are
/// 0xffffffff plus a zip64 extra field; the member length is taken from the .npy header (shape x 4 bytes)
/// and cross-checked against whatever size the header does give. The member CRC32 is verified.
/// Accepted: '<f4', C order (or fortran order for arrays of at most one dimension), npy 1.0 to 3.0.
/// Rejected with BadResponse: deflate, encryption, data descriptors, other dtypes, any inconsistency.
/// Keys are the member names without the ".npy" suffix.
Result<std::map<std::string, NdF32>> npz_read(std::string_view bytes);

/// Decodes the server's array envelope {format:"npz", key, dtype:"float32", shape, data:<base64 npz>}
/// (see ttaw `encode_array`) and returns the array named `key`. The shape in the envelope, when present,
/// must equal the shape in the npy header.
Result<NdF32> decode_array(const nlohmann::json & encoded);

}  // namespace autoware::tt_client

#endif  // AUTOWARE__TT_CLIENT__NPZ_HPP_
