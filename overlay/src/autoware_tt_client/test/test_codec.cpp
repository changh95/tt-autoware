// SPDX-License-Identifier: Apache-2.0
// base64, stored-npz writer and zip64-tolerant npz reader (against numpy, the committed synthetic replies and
// the real Phase 0 reply when TTAW_SMOKE_JSON points at it).
#include "autoware/tt_client/tt_client.hpp"
#include "planner_tensors.hpp"
#include "test_util.hpp"

#include <gtest/gtest.h>
#include <zlib.h>

#include <cmath>
#include <cstring>
#include <random>

using namespace autoware::tt_client;  // NOLINT
using tt_test::python_exe;
using tt_test::python_has_numpy;

namespace
{
std::string bytes_of(const std::vector<float> & v)
{
  return std::string(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float));
}

nlohmann::json load_fixture(const std::string & name)
{
  return nlohmann::json::parse(tt_test::read_file(tt_test::test_dir() + "/data/" + name));
}

// Tensors with random bit patterns (negative zero, denormals, inf and NaN included).
std::vector<std::vector<float>> random_tensors(std::mt19937 & rng)
{
  std::vector<std::vector<float>> storage;
  for (const auto & spec : planner_input_specs()) {
    std::vector<float> v(static_cast<std::size_t>(element_count(spec.shape)));
    for (auto & x : v) {
      const std::uint32_t bits = static_cast<std::uint32_t>(rng());
      std::memcpy(&x, &bits, sizeof x);
    }
    storage.push_back(std::move(v));
  }
  return storage;
}
}  // namespace

// ---- base64 ----------------------------------------------------------------------------------------

TEST(Base64, Rfc4648Vectors)
{
  const std::pair<const char *, const char *> vectors[] = {
    {"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"}, {"foob", "Zm9vYg=="}, {"fooba", "Zm9vYmE="},
    {"foobar", "Zm9vYmFy"}};
  for (const auto & [plain, coded] : vectors) {
    EXPECT_EQ(base64_encode(plain, std::strlen(plain)), coded);
    const auto back = base64_decode(coded);
    ASSERT_TRUE(back.has_value()) << coded;
    EXPECT_EQ(*back, plain);
  }
}

TEST(Base64, RoundTripAllLengthsAndAppend)
{
  std::mt19937 rng(7);
  for (std::size_t n = 0; n < 300; ++n) {
    std::string raw(n, '\0');
    for (auto & c : raw) {
      c = static_cast<char>(rng());
    }
    const std::string coded = base64_encode(raw.data(), raw.size());
    EXPECT_EQ(coded.size(), (n + 2) / 3 * 4);
    EXPECT_EQ(base64_decode(coded).value_or("<fail>"), raw) << n;
    std::string appended = "x";
    base64_encode_append(appended, raw.data(), raw.size());
    EXPECT_EQ(appended, "x" + coded);
  }
}

TEST(Base64, RejectsMalformedInput)
{
  for (const char * bad : {"A", "AA", "AAA", "AAAAA", "A===", "AA=A", "A=AA", "=AAA", "AA\nA", "AA A", "AA-_", "Zm9v\n",
      "Zg==Zg==", "Zm9v!A=="})
  {
    EXPECT_FALSE(base64_decode(bad).has_value()) << bad;
  }
}

TEST(Base64, MatchesPython)
{
  std::mt19937 rng(11);
  std::string raw(100003, '\0');
  for (auto & c : raw) {
    c = static_cast<char>(rng());
  }
  const std::string dir = tt_test::make_temp_dir();
  const std::string path = dir + "/raw.bin";
  {
    std::ofstream(path, std::ios::binary) << raw;
  }
  std::string out;
  ASSERT_EQ(tt_test::run_capture(python_exe() + " -I -B -c \"import base64,sys; sys.stdout.write(base64.b64encode(open(sys.argv[1],'rb').read()).decode())\" " + path, &out), 0);
  EXPECT_EQ(base64_encode(raw.data(), raw.size()), out);
  const std::string coded = base64_encode(raw.data(), raw.size());
  EXPECT_EQ(base64_decode(out).value_or(""), raw);
  EXPECT_EQ(coded.size(), out.size());
}

// ---- npz writer ------------------------------------------------------------------------------------

TEST(NpzWriter, PlannerRequestSizeMatchesTheDesign)
{
  std::vector<std::vector<float>> storage;
  const auto views = make_synthetic_inputs(storage);
  ASSERT_EQ(views.size(), 15u);
  const std::string npz = npz_stored(views);
  const std::string b64 = npz_stored_base64(views);
  // 1,313,648 data bytes ("about 1.31 MB raw, about 1.75 MB base64", design 4.6) plus headers
  EXPECT_GT(npz.size(), 1313648u);
  EXPECT_LT(npz.size(), 1313648u + 15 * 400u);
  EXPECT_EQ(b64.size(), (npz.size() + 2) / 3 * 4);
  EXPECT_NEAR(static_cast<double>(b64.size()), 1.75e6, 0.01e6);
}

TEST(NpzWriter, NumpyReadsBitForBit)
{
  if (!python_has_numpy()) {
    GTEST_SKIP() << "python3 with numpy is not available";
  }
  std::mt19937 rng(42);
  const auto storage = random_tensors(rng);
  std::vector<NamedF32> views;
  nlohmann::json expected = nlohmann::json::object();
  const std::string dir = tt_test::make_temp_dir();
  const auto & specs = planner_input_specs();
  for (std::size_t i = 0; i < specs.size(); ++i) {
    views.push_back(NamedF32{specs[i].name, specs[i].shape, storage[i].data()});
    const std::string bin = dir + "/" + specs[i].name + ".bin";
    std::ofstream(bin, std::ios::binary) << bytes_of(storage[i]);
    expected[specs[i].name] = {{"shape", specs[i].shape}, {"bin", bin}};
  }
  // plus the awkward shapes: scalar, 1-D, empty
  const float scalar = 3.25f;
  const std::vector<float> one_d = {1.f, -0.f, 2.5f};
  views.push_back(NamedF32{"scalar", {}, &scalar});
  views.push_back(NamedF32{"one_d", {3}, one_d.data()});
  views.push_back(NamedF32{"empty", {0, 80, 5}, nullptr});
  std::ofstream(dir + "/scalar.bin", std::ios::binary) << bytes_of({scalar});
  std::ofstream(dir + "/one_d.bin", std::ios::binary) << bytes_of(one_d);
  std::ofstream(dir + "/empty.bin", std::ios::binary);
  expected["scalar"] = {{"shape", nlohmann::json::array()}, {"bin", dir + "/scalar.bin"}};
  expected["one_d"] = {{"shape", {3}}, {"bin", dir + "/one_d.bin"}};
  expected["empty"] = {{"shape", {0, 80, 5}}, {"bin", dir + "/empty.bin"}};
  {
    std::ofstream(dir + "/out.npz", std::ios::binary) << npz_stored(views);
    std::ofstream(dir + "/expected.json") << expected.dump();
  }
  std::string out;
  const int rc = tt_test::run_capture(
    python_exe() + " -B " + tt_test::test_dir() + "/npz_check.py check " + dir + "/out.npz " + dir + "/expected.json 2>&1", &out);
  EXPECT_EQ(rc, 0) << out;
}

TEST(NpzWriter, RoundTripsThroughOurReader)
{
  std::mt19937 rng(5);
  const auto storage = random_tensors(rng);
  std::vector<NamedF32> views;
  const auto & specs = planner_input_specs();
  for (std::size_t i = 0; i < specs.size(); ++i) {
    views.push_back(NamedF32{specs[i].name, specs[i].shape, storage[i].data()});
  }
  const float scalar = -0.0f;
  views.push_back(NamedF32{"scalar", {}, &scalar});
  views.push_back(NamedF32{"empty", {0, 80, 5}, nullptr});
  const auto back = npz_read(npz_stored(views));
  ASSERT_TRUE(back.has_value()) << describe(back.error());
  ASSERT_EQ(back->size(), 17u);
  EXPECT_TRUE(back->at("empty").data.empty());
  EXPECT_EQ(back->at("empty").shape, (std::vector<std::int64_t>{0, 80, 5}));
  EXPECT_TRUE(back->at("scalar").shape.empty());
  EXPECT_TRUE(std::signbit(back->at("scalar").data.at(0)));
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto & a = back->at(specs[i].name);
    EXPECT_EQ(a.shape, specs[i].shape);
    ASSERT_EQ(a.data.size(), storage[i].size());
    EXPECT_EQ(std::memcmp(a.data.data(), storage[i].data(), storage[i].size() * 4), 0) << specs[i].name;
  }
}

TEST(NpzWriter, RejectsBadInput)
{
  const float f = 1.f;
  EXPECT_THROW(npz_stored({NamedF32{"", {1}, &f}}), std::invalid_argument);
  EXPECT_THROW(npz_stored({NamedF32{"a", {1}, &f}, NamedF32{"a", {1}, &f}}), std::invalid_argument);
  EXPECT_THROW(npz_stored({NamedF32{"a", {2}, nullptr}}), std::invalid_argument);
  EXPECT_THROW(npz_stored({NamedF32{"a", {-1}, &f}}), std::invalid_argument);
  EXPECT_NO_THROW(npz_stored({}));
  EXPECT_EQ(element_count({1ll << 40, 1ll << 40}), -1);
}

// ---- npz reader ------------------------------------------------------------------------------------

TEST(NpzReader, ParsesNumpyWrittenFiles)
{
  if (!python_has_numpy()) {
    GTEST_SKIP() << "python3 with numpy is not available";
  }
  const std::string dir = tt_test::make_temp_dir();
  std::string out;
  ASSERT_EQ(tt_test::run_capture(python_exe() + " -B " + tt_test::test_dir() + "/npz_check.py make " + dir + " 2>&1", &out), 0) << out;
  const auto expected = nlohmann::json::parse(tt_test::read_file(dir + "/expected.json"));

  const auto plain = npz_read(tt_test::read_file(dir + "/plain.npz"));
  ASSERT_TRUE(plain.has_value()) << describe(plain.error());
  EXPECT_EQ(plain->size(), expected.size());
  for (const auto & [name, e] : expected.items()) {
    ASSERT_EQ(plain->count(name), 1u) << name;
    const auto & a = plain->at(name);
    EXPECT_EQ(a.shape, e["shape"].get<std::vector<std::int64_t>>()) << name;
    const std::string bin = tt_test::read_file(e["bin"]);
    ASSERT_EQ(a.data.size() * 4, bin.size()) << name;
    if (!bin.empty()) {
      EXPECT_EQ(std::memcmp(a.data.data(), bin.data(), bin.size()), 0) << name;
    }
  }

  const auto compressed = npz_read(tt_test::read_file(dir + "/compressed.npz"));
  ASSERT_FALSE(compressed.has_value());
  EXPECT_EQ(compressed.error().kind, Error::BadResponse);
  EXPECT_NE(compressed.error().message.find("compressed"), std::string::npos) << compressed.error().message;

  const auto fortran = npz_read(tt_test::read_file(dir + "/fortran.npz"));
  ASSERT_FALSE(fortran.has_value());
  EXPECT_NE(fortran.error().message.find("fortran"), std::string::npos) << fortran.error().message;

  const auto f64 = npz_read(tt_test::read_file(dir + "/float64.npz"));
  ASSERT_FALSE(f64.has_value());
  EXPECT_NE(f64.error().message.find("<f4"), std::string::npos) << f64.error().message;
}

TEST(NpzReader, DecodesCommittedSyntheticReplies)
{
  const auto three = load_fixture("response_3_neighbors.json");
  const auto poses = decode_array(three["arrays"]["poses"]);
  ASSERT_TRUE(poses.has_value()) << describe(poses.error());
  EXPECT_EQ(poses->shape, (std::vector<std::int64_t>{80, 7}));
  // the JSON trajectory is the same matrix rounded to 4 decimals
  for (std::size_t r = 0; r < 80; ++r) {
    for (std::size_t c = 0; c < 7; ++c) {
      EXPECT_NEAR(poses->data[r * 7 + c], three["trajectory"][r][c].get<double>(), 5.1e-5) << r << "," << c;
    }
  }
  // this blob has the 32-bit sizes of its local headers set to 0xffffffff (version 45, like the Phase 0 reply)
  const auto agents = decode_array(three["predicted_agents"]);
  ASSERT_TRUE(agents.has_value()) << describe(agents.error());
  EXPECT_EQ(agents->shape, (std::vector<std::int64_t>{3, 80, 5}));
  EXPECT_EQ(three["meta"]["predicted_agent_rows"], (nlohmann::json{3, 7, 12}));
  for (const float v : agents->data) {
    EXPECT_TRUE(std::isfinite(v));
  }

  const auto empty = load_fixture("response_empty_scene.json");
  const auto none = decode_array(empty["predicted_agents"]);
  ASSERT_TRUE(none.has_value()) << describe(none.error());
  EXPECT_EQ(none->shape, (std::vector<std::int64_t>{0, 80, 5}));
  EXPECT_TRUE(none->data.empty());
}

TEST(NpzReader, ParsesTheRealPhase0Zip64Blob)
{
  const char * path = std::getenv("TTAW_SMOKE_JSON");
  if (path == nullptr || !std::ifstream(path).good()) {
    GTEST_SKIP() << "TTAW_SMOKE_JSON (the Phase 0 smoke reply) is not available";
  }
  const auto reply = nlohmann::json::parse(tt_test::read_file(path));
  const auto agents = decode_array(reply["predicted_agents"]);
  ASSERT_TRUE(agents.has_value()) << describe(agents.error());
  EXPECT_EQ(agents->shape, (std::vector<std::int64_t>{88, 80, 5}));
  EXPECT_EQ(agents->data.size() * 4, 140928u - 128u);  // 140,928 bytes member = 128 byte npy header + data
  EXPECT_EQ(reply["meta"]["predicted_agent_rows"].size(), 88u);
  for (const float v : agents->data) {
    ASSERT_TRUE(std::isfinite(v));
  }
}

TEST(NpzReader, ErrorPaths)
{
  const auto three = load_fixture("response_3_neighbors.json");
  const nlohmann::json good = three["arrays"]["poses"];
  ASSERT_TRUE(decode_array(good).has_value());
  const auto kind_of = [](const nlohmann::json & j) {
      const auto r = decode_array(j);
      return r.has_value() ? std::string("OK") : std::string(to_string(r.error().kind)) + ": " + r.error().message;
    };

  EXPECT_NE(kind_of(nlohmann::json::array()).find("bad_response"), std::string::npos);
  auto j = good;
  j.erase("data");
  EXPECT_NE(kind_of(j).find("missing key or data"), std::string::npos);
  j = good;
  j["format"] = "raw";
  EXPECT_NE(kind_of(j).find("unsupported encoding"), std::string::npos);
  j = good;
  j["dtype"] = "float64";
  EXPECT_NE(kind_of(j).find("float32"), std::string::npos);
  j = good;
  j["key"] = "other";
  EXPECT_NE(kind_of(j).find("no member 'other'"), std::string::npos);
  j = good;
  j["shape"] = {80, 6};
  EXPECT_NE(kind_of(j).find("differs"), std::string::npos);
  j = good;
  j["shape"] = {"a"};
  EXPECT_NE(kind_of(j).find("integer"), std::string::npos);
  j = good;
  j["data"] = "!!!!";
  EXPECT_NE(kind_of(j).find("base64"), std::string::npos);

  // every prefix that cuts into the local entries fails, none crashes
  const std::string raw = *base64_decode(good["data"].get<std::string>());
  const std::size_t local_end = raw.find(std::string("PK\x01\x02"));
  ASSERT_NE(local_end, std::string::npos);
  for (std::size_t n = 0; n < local_end + 4; n += 7) {
    EXPECT_FALSE(npz_read(std::string_view(raw.data(), n)).has_value()) << "prefix " << n;
  }
  // every single-byte corruption is detected or harmless, none crashes (data bytes fail the CRC32)
  std::size_t detected = 0;
  for (std::size_t i = 0; i < raw.size(); i += 3) {
    std::string bad = raw;
    bad[i] = static_cast<char>(bad[i] ^ 0x5a);
    detected += npz_read(bad).has_value() ? 0 : 1;
  }
  EXPECT_GT(detected, raw.size() / 3 * 8 / 10);

  // a wrong CRC32 is reported as such
  std::string crc_bad = raw;
  crc_bad[14] = static_cast<char>(crc_bad[14] ^ 0xff);
  const auto crc = npz_read(crc_bad);
  ASSERT_FALSE(crc.has_value());
  EXPECT_NE(crc.error().message.find("CRC32"), std::string::npos) << crc.error().message;

  // a size field that disagrees with the npy header (here: the first 32-bit size) is an error, not trusted
  std::string size_bad = raw;
  size_bad[18] = static_cast<char>(size_bad[18] + 4);
  EXPECT_NE(npz_read(size_bad).error().message.find("does not match"), std::string::npos);

  // a header that claims more elements than the buffer holds must not allocate or crash
  const std::vector<float> two = {1.f, 2.f};
  std::string big = npz_stored({NamedF32{"a", {2}, two.data()}});
  const auto pos = big.find("(2,)");
  ASSERT_NE(pos, std::string::npos);
  big.replace(pos, 4, "(9,)");
  const auto huge = npz_read(big);
  ASSERT_FALSE(huge.has_value());
  const auto zero_length = npz_read("");
  ASSERT_FALSE(zero_length.has_value());
  EXPECT_EQ(zero_length.error().kind, Error::BadResponse);
}
