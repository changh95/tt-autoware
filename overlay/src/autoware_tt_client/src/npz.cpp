// SPDX-License-Identifier: Apache-2.0
#include "autoware/tt_client/npz.hpp"

#include "autoware/tt_client/base64.hpp"

#include <zlib.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "autoware_tt_client writes raw little-endian float32; a big-endian host needs a byte swap"
#endif

namespace autoware::tt_client
{
namespace
{
constexpr std::uint32_t kLocalSig = 0x04034b50;
constexpr std::uint32_t kCentralSig = 0x02014b50;
constexpr std::uint32_t kEocdSig = 0x06054b50;
constexpr std::uint32_t kZip64EocdSig = 0x06064b50;
constexpr std::uint32_t kMax32 = 0xffffffffu;
constexpr std::size_t kMaxMembers = 1024;

void put16(std::string & s, std::uint32_t v)
{
  s.push_back(static_cast<char>(v & 0xff));
  s.push_back(static_cast<char>((v >> 8) & 0xff));
}

void put32(std::string & s, std::uint32_t v)
{
  put16(s, v & 0xffff);
  put16(s, v >> 16);
}

std::uint32_t get16(const unsigned char * p) {return p[0] | (std::uint32_t{p[1]} << 8);}
std::uint32_t get32(const unsigned char * p) {return get16(p) | (get16(p + 2) << 16);}
std::uint64_t get64(const unsigned char * p)
{
  return std::uint64_t{get32(p)} | (std::uint64_t{get32(p + 4)} << 32);
}

std::uint32_t crc_of(std::uint32_t crc, const void * data, std::size_t size)
{
  if (size == 0) {
    return crc;  // zlib treats a null buffer as "reset the CRC", which is wrong for an empty array
  }
  return static_cast<std::uint32_t>(
    ::crc32(crc, static_cast<const Bytef *>(data), static_cast<uInt>(size)));
}

/// npy 1.0 header for '<f4', C order; total length (magic included) is a multiple of 64 like numpy's.
std::string npy_header(const std::vector<std::int64_t> & shape)
{
  std::string d = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    d += (i ? ", " : "") + std::to_string(shape[i]);
  }
  d += shape.size() == 1 ? ",), }" : "), }";
  const std::size_t total = 10 + d.size() + 1;
  d.append((64 - total % 64) % 64, ' ');
  d.push_back('\n');
  std::string h = "\x93NUMPY";
  h.push_back(1);
  h.push_back(0);
  put16(h, static_cast<std::uint32_t>(d.size()));
  return h + d;
}

// ---- reader ------------------------------------------------------------------------------------

struct Npy
{
  std::vector<std::int64_t> shape;
  std::size_t header_bytes = 0;  // magic .. newline
  std::size_t data_bytes = 0;
};

/// Position of the value after `'key':` in an npy header dict text, or npos.
std::size_t find_value(std::string_view text, std::string_view key)
{
  for (const char quote : {'\'', '"'}) {
    const std::string needle = std::string(1, quote) + std::string(key) + quote;
    std::size_t pos = text.find(needle);
    if (pos == std::string_view::npos) {
      continue;
    }
    pos += needle.size();
    while (pos < text.size() && (text[pos] == ' ' || text[pos] == ':')) {
      ++pos;
    }
    return pos;
  }
  return std::string_view::npos;
}

Result<Npy> parse_npy(const unsigned char * p, std::size_t avail, const std::string & name)
{
  const auto bad = [&](const std::string & why) {
      return make_error(Error::BadResponse, "npz member '" + name + "': " + why);
    };
  if (avail < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0) {
    return bad("not an npy array");
  }
  const unsigned major = p[6];
  std::size_t hlen = 0;
  std::size_t prefix = 0;
  if (major == 1) {
    hlen = get16(p + 8);
    prefix = 10;
  } else if (major == 2 || major == 3) {
    if (avail < 12) {
      return bad("truncated npy header");
    }
    hlen = get32(p + 8);
    prefix = 12;
  } else {
    return bad("unsupported npy version " + std::to_string(major));
  }
  if (hlen > avail - prefix) {
    return bad("truncated npy header");
  }
  const std::string_view text(reinterpret_cast<const char *>(p) + prefix, hlen);

  // descr must be little-endian float32
  std::size_t v = find_value(text, "descr");
  if (v == std::string_view::npos || v + 5 > text.size() || text[v + 1] != '<' ||
    text.substr(v + 2, 2) != "f4" || text[v + 4] != text[v])
  {
    return bad("dtype is not '<f4'");
  }
  // fortran_order
  v = find_value(text, "fortran_order");
  if (v == std::string_view::npos) {
    return bad("no fortran_order");
  }
  const bool fortran = text.substr(v, 4) == "True";
  if (!fortran && text.substr(v, 5) != "False") {
    return bad("bad fortran_order");
  }
  // shape
  v = find_value(text, "shape");
  if (v == std::string_view::npos || v >= text.size() || text[v] != '(') {
    return bad("no shape");
  }
  Npy npy;
  std::size_t i = v + 1;
  while (i < text.size() && text[i] != ')') {
    if (text[i] == ' ' || text[i] == ',') {
      ++i;
      continue;
    }
    if (text[i] < '0' || text[i] > '9') {
      return bad("bad shape");
    }
    std::int64_t dim = 0;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
      if (dim > (std::numeric_limits<std::int64_t>::max() - 9) / 10) {
        return bad("shape too large");
      }
      dim = dim * 10 + (text[i] - '0');
      ++i;
    }
    npy.shape.push_back(dim);
  }
  if (i >= text.size()) {
    return bad("unterminated shape");
  }
  if (fortran && npy.shape.size() > 1) {
    return bad("fortran order arrays are not supported");
  }
  const std::int64_t n = element_count(npy.shape);
  if (n < 0 || static_cast<std::uint64_t>(n) > (avail - prefix - hlen) / 4) {
    return bad("shape does not fit the member");
  }
  npy.header_bytes = prefix + hlen;
  npy.data_bytes = static_cast<std::size_t>(n) * 4;
  return npy;
}

struct Member
{
  std::string name;
  Npy npy;
  const unsigned char * data = nullptr;  // first float
};

/// Walks the local headers of a stored zip; calls `keep(name)` and collects the members it accepts.
template <class Keep>
Result<std::vector<Member>> walk(std::string_view bytes, Keep keep)
{
  const auto * base = reinterpret_cast<const unsigned char *>(bytes.data());
  const std::size_t size = bytes.size();
  std::vector<Member> members;
  std::size_t pos = 0;
  for (;;) {
    if (size - pos < 4) {
      return make_error(Error::BadResponse, "npz: truncated (no central directory)");
    }
    const std::uint32_t sig = get32(base + pos);
    if (sig == kCentralSig || sig == kEocdSig || sig == kZip64EocdSig) {
      return members;
    }
    if (sig != kLocalSig) {
      return make_error(Error::BadResponse, "npz: bad zip signature at offset " + std::to_string(pos));
    }
    if (members.size() >= kMaxMembers) {
      return make_error(Error::BadResponse, "npz: too many members");
    }
    if (size - pos < 30) {
      return make_error(Error::BadResponse, "npz: truncated local header");
    }
    const unsigned char * h = base + pos;
    const std::uint32_t flags = get16(h + 6);
    const std::uint32_t method = get16(h + 8);
    const std::uint32_t crc = get32(h + 14);
    const std::uint32_t csize = get32(h + 18);
    const std::uint32_t usize = get32(h + 22);
    const std::size_t name_len = get16(h + 26);
    const std::size_t extra_len = get16(h + 28);
    if (size - pos - 30 < name_len + extra_len) {
      return make_error(Error::BadResponse, "npz: truncated local header");
    }
    std::string name(reinterpret_cast<const char *>(h) + 30, name_len);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
      name.resize(name.size() - 4);
    }
    if (flags & 1) {
      return make_error(Error::BadResponse, "npz member '" + name + "' is encrypted");
    }
    if (flags & 8) {
      return make_error(Error::BadResponse, "npz member '" + name + "' uses a data descriptor (unsupported)");
    }
    if (method != 0) {
      return make_error(
        Error::BadResponse, "npz member '" + name + "' is compressed (method " + std::to_string(method) +
        "); only stored npz is supported");
    }
    const std::size_t start = pos + 30 + name_len + extra_len;
    auto npy = parse_npy(base + start, size - start, name);
    if (!npy) {
      return tl::unexpected<Error>(npy.error());
    }
    const std::size_t total = npy->header_bytes + npy->data_bytes;
    if (total > size - start) {
      return make_error(Error::BadResponse, "npz member '" + name + "' is truncated");
    }
    // The 32-bit size fields are 0xffffffff when the writer used zip64 (numpy does): then the sizes sit in the
    // zip64 extra field. Never used to find the data; cross-checked against the npy-derived length.
    std::uint64_t claimed[2] = {total, total};
    bool have[2] = {false, false};
    if (usize != kMax32) {claimed[0] = usize; have[0] = true;}
    if (csize != kMax32) {claimed[1] = csize; have[1] = true;}
    if (!have[0] || !have[1]) {
      std::size_t e = 0;
      const unsigned char * x = h + 30 + name_len;
      while (e + 4 <= extra_len) {
        const std::size_t id = get16(x + e);
        const std::size_t len = get16(x + e + 2);
        if (e + 4 + len > extra_len) {
          break;
        }
        if (id == 1) {
          std::size_t off = e + 4;
          for (int k = 0; k < 2; ++k) {
            if (!have[k] && off + 8 <= e + 4 + len) {
              claimed[k] = get64(x + off);
              have[k] = true;
              off += 8;
            }
          }
        }
        e += 4 + len;
      }
    }
    for (int k = 0; k < 2; ++k) {
      if (have[k] && claimed[k] != total) {
        return make_error(
          Error::BadResponse, "npz member '" + name + "': zip size " + std::to_string(claimed[k]) +
          " does not match the npy length " + std::to_string(total));
      }
    }
    if (crc_of(0, base + start, total) != crc) {
      return make_error(Error::BadResponse, "npz member '" + name + "': CRC32 mismatch");
    }
    if (keep(name)) {
      const unsigned char * data = base + start + npy->header_bytes;
      members.push_back(Member{std::move(name), std::move(*npy), data});
    }
    pos = start + total;
  }
}

NdF32 to_nd(const Member & m)
{
  NdF32 a;
  a.shape = m.npy.shape;
  a.data.resize(m.npy.data_bytes / 4);
  if (m.npy.data_bytes != 0) {
    std::memcpy(a.data.data(), m.data, m.npy.data_bytes);
  }
  return a;
}
}  // namespace

std::int64_t element_count(const std::vector<std::int64_t> & shape)
{
  std::int64_t n = 1;
  for (const auto d : shape) {
    if (d < 0 || (d != 0 && n > std::numeric_limits<std::int64_t>::max() / d)) {
      return -1;
    }
    n *= d;
  }
  return n;
}

std::string npz_stored(const std::vector<NamedF32> & arrays)
{
  struct Entry
  {
    std::string name;
    std::string header;
    const float * data;
    std::size_t bytes;
    std::uint32_t crc;
    std::uint32_t offset;
  };
  std::vector<Entry> entries;
  std::set<std::string> seen;
  std::size_t total = 22;
  for (const auto & a : arrays) {
    if (a.name.empty() || a.name.size() > 0xffff || !seen.insert(a.name).second) {
      throw std::invalid_argument("npz_stored: empty, too long or duplicate array name '" + a.name + "'");
    }
    const std::int64_t n = element_count(a.shape);
    if (n < 0) {
      throw std::invalid_argument("npz_stored: bad shape for '" + a.name + "'");
    }
    if (n > 0 && a.data == nullptr) {
      throw std::invalid_argument("npz_stored: null data for '" + a.name + "'");
    }
    Entry e{a.name + ".npy", npy_header(a.shape), a.data, static_cast<std::size_t>(n) * 4, 0, 0};
    if (e.header.size() + e.bytes >= kMax32 || total >= kMax32) {
      throw std::invalid_argument("npz_stored: '" + a.name + "' does not fit a plain (non zip64) zip");
    }
    e.crc = crc_of(crc_of(0, e.header.data(), e.header.size()), e.data, e.bytes);
    total += 30 + e.name.size() + e.header.size() + e.bytes + 46 + e.name.size();
    entries.push_back(std::move(e));
  }
  if (total >= kMax32 || entries.size() > 0xffff) {
    throw std::invalid_argument("npz_stored: archive too large for a plain zip");
  }

  std::string out;
  out.reserve(total);
  for (auto & e : entries) {
    e.offset = static_cast<std::uint32_t>(out.size());
    const auto size = static_cast<std::uint32_t>(e.header.size() + e.bytes);
    put32(out, kLocalSig);
    put16(out, 20);    // version needed
    put16(out, 0);     // flags
    put16(out, 0);     // method: stored
    put16(out, 0);     // time
    put16(out, 0x21);  // date 1980-01-01 (what numpy writes)
    put32(out, e.crc);
    put32(out, size);
    put32(out, size);
    put16(out, static_cast<std::uint32_t>(e.name.size()));
    put16(out, 0);
    out += e.name;
    out += e.header;
    out.append(reinterpret_cast<const char *>(e.data), e.bytes);
  }
  const auto cd_offset = static_cast<std::uint32_t>(out.size());
  for (const auto & e : entries) {
    const auto size = static_cast<std::uint32_t>(e.header.size() + e.bytes);
    put32(out, kCentralSig);
    put16(out, 20);  // version made by
    put16(out, 20);  // version needed
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0x21);
    put32(out, e.crc);
    put32(out, size);
    put32(out, size);
    put16(out, static_cast<std::uint32_t>(e.name.size()));
    put16(out, 0);  // extra
    put16(out, 0);  // comment
    put16(out, 0);  // disk
    put16(out, 0);  // internal attributes
    put32(out, 0);  // external attributes
    put32(out, e.offset);
    out += e.name;
  }
  const auto cd_size = static_cast<std::uint32_t>(out.size()) - cd_offset;
  put32(out, kEocdSig);
  put16(out, 0);
  put16(out, 0);
  put16(out, static_cast<std::uint32_t>(entries.size()));
  put16(out, static_cast<std::uint32_t>(entries.size()));
  put32(out, cd_size);
  put32(out, cd_offset);
  put16(out, 0);
  return out;
}

std::string npz_stored_base64(const std::vector<NamedF32> & arrays)
{
  const std::string raw = npz_stored(arrays);
  return base64_encode(raw.data(), raw.size());
}

Result<std::map<std::string, NdF32>> npz_read(std::string_view bytes)
{
  auto members = walk(bytes, [](const std::string &) {return true;});
  if (!members) {
    return tl::unexpected<Error>(members.error());
  }
  std::map<std::string, NdF32> out;
  for (const auto & m : *members) {
    if (!out.emplace(m.name, to_nd(m)).second) {
      return make_error(Error::BadResponse, "npz: duplicate member '" + m.name + "'");
    }
  }
  return out;
}

Result<NdF32> decode_array(const nlohmann::json & encoded)
{
  const auto bad = [](const std::string & why) {return make_error(Error::BadResponse, "array: " + why);};
  if (!encoded.is_object()) {
    return bad("not a JSON object");
  }
  const std::string format = encoded.value("format", std::string("npz"));
  if (format != "npz") {
    return bad("unsupported encoding '" + format + "' (only stored npz is decoded)");
  }
  if (!encoded.contains("key") || !encoded["key"].is_string() || !encoded.contains("data") ||
    !encoded["data"].is_string())
  {
    return bad("missing key or data");
  }
  const std::string key = encoded["key"].get<std::string>();
  if (encoded.contains("dtype") && encoded["dtype"] != "float32") {
    return bad("dtype " + encoded["dtype"].dump() + " is not float32");
  }
  const auto raw = base64_decode(encoded["data"].get_ref<const std::string &>());
  if (!raw) {
    return bad("data is not valid base64");
  }
  auto members = walk(*raw, [&key](const std::string & n) {return n == key;});
  if (!members) {
    return tl::unexpected<Error>(members.error());
  }
  if (members->size() != 1) {
    return bad("npz has no member '" + key + "'");
  }
  NdF32 a = to_nd(members->front());
  if (encoded.contains("shape")) {
    std::vector<std::int64_t> want;
    if (!encoded["shape"].is_array() ||
      !std::all_of(
        encoded["shape"].begin(), encoded["shape"].end(), [](const nlohmann::json & d) {
          return d.is_number_integer();
        }))
    {
      return bad("shape is not an integer list");
    }
    want = encoded["shape"].get<std::vector<std::int64_t>>();
    if (want != a.shape) {
      return bad("shape " + encoded["shape"].dump() + " differs from the npy header of '" + key + "'");
    }
  }
  return a;
}

}  // namespace autoware::tt_client
