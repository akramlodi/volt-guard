// Plain checks, so that the build needs no test framework. Usage: unit_tests NAME GOLDEN_FILE FEATURES_YAML
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "config.hpp"
#include "features.hpp"
#include "protocol.hpp"

using namespace voltguard;

namespace {

int failures = 0;

#define CHECK(condition)                                                        \
  do {                                                                          \
    if (!(condition)) {                                                         \
      ++failures;                                                               \
      std::cerr << __FILE__ << ':' << __LINE__ << ": failed: " #condition "\n"; \
    }                                                                           \
  } while (false)

template <typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

Config config(const std::string& text) {
  std::istringstream in(text);
  return Config::parse(in);
}

void test_config(const std::string&, const std::string& features_yaml) {
  const Config c = config("# note\na: 2   # two\n\ngroup:\n  b: 0.5\n  c: -1e3\nlast: x\n");
  CHECK(c.number("a") == 2 && c.number("group.b") == 0.5 && c.number("group.c") == -1000);
  CHECK(c.positive_int("a") == 2);
  CHECK(throws([&] { (void)c.number("b"); }));
  CHECK(throws([&] { (void)c.number("last"); }));
  CHECK(throws([&] { (void)c.positive_int("group.b"); }));
  CHECK(throws([&] { (void)c.positive_int("group.c"); }));
  for (const char* bad : {"a 1\n", "a: [1]\n", "a: {b: 1}\n", "  a: 1\n", "a:\n  b:\n    c: 1\n", "a: 1\na: 2\n", "a:\n\tb: 1\n", ": 1\n"})
    CHECK(throws([&] { (void)config(bad); }));
  CHECK(throws([] { (void)Config::load("/nonexistent"); }));
  CHECK(FeatureExtractor(Config::load(features_yaml)).length() == 60);
}

std::vector<float> flat_window(std::size_t length) {
  std::vector<float> w(length * kSignals, 3.3F);
  for (std::size_t t = 0; t < length; ++t) {
    float* x = &w[t * kSignals];
    x[kSumCurrent] = t % 2 == 0 ? 10.0F : -10.0F;
    x[kChargeStatus] = 3;
    x[kMaxTemp] = 30;
    x[kMinTemp] = 25;
  }
  return w;
}

void test_features(const std::string&, const std::string& features_yaml) {
  FeatureExtractor e(Config::load(features_yaml));
  auto w = flat_window(e.length());
  for (std::size_t t = 0; t < e.length(); ++t) w[t * kSignals + kBaseSignals + 5] = 3.25F;  // one low cell
  std::array<float, kFeatures> f{};
  e.features(w, f);
  CHECK(f[0] == 0 && f[1] == 0 && f[2] == 10 && f[3] == 10);  // not charging; mean, std and peak current
  CHECK(std::abs(f[4] - 3300) < 1e-3F && f[5] == 0);          // median voltage in mV, no change
  CHECK(std::abs(f[6] + 50) < 1e-3F && f[7] == 0);            // lowest deviation is the low cell, next is zero
  CHECK(std::abs(f[10] - 50) < 1e-3F && f[11] == 0);
  CHECK(std::abs(f[21] - 50) < 1e-3F && f[23] == 5);
  w[(e.length() - 1) * kSignals + kChargeStatus] = 1;
  e.features(w, f);
  CHECK(f[0] == 1);

  std::vector<float> c(kChannels * e.length());
  e.channels(w, c);
  CHECK(std::abs(c[0] - 0.1F) < 1e-6F && std::abs(c[2 * e.length()] + 2.5F) < 1e-4F);
  CHECK(c[8 * e.length()] == 0 && c[9 * e.length() - 1] == 1);
  w[kBaseSignals] = 9.0F;  // far out of range, so the scaled value is clipped
  e.channels(w, c);
  CHECK(c[5 * e.length()] == 10);

  w.pop_back();
  CHECK(throws([&] { e.features(w, f); }));
  CHECK(throws([&] { e.channels(w, c); }));
}

/// Compares with the output of voltguard/features.py, written by tests/make_golden.py.
void test_golden(const std::string& golden, const std::string& features_yaml) {
  FeatureExtractor e(Config::load(features_yaml));
  std::ifstream in(golden, std::ios::binary);
  std::uint32_t n = 0;
  in.read(reinterpret_cast<char*>(&n), sizeof n);
  CHECK(in && n > 0 && n < 1000);
  const auto read = [&](std::size_t count) {
    std::vector<float> v(count);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(float)));
    CHECK(in.good());
    return v;
  };
  float worst = 0;
  for (std::uint32_t i = 0; i < n && in; ++i) {
    const auto window = read(e.window_size()), features = read(kFeatures), channels = read(kChannels * e.length());
    std::array<float, kFeatures> f{};
    std::vector<float> c(channels.size());
    e.features(window, f);
    e.channels(window, c);
    for (std::size_t k = 0; k < kFeatures; ++k) worst = std::max(worst, std::abs(f[k] - features[k]));
    for (std::size_t k = 0; k < c.size(); ++k) worst = std::max(worst, std::abs(c[k] - channels[k]));
  }
  std::cout << n << " windows, largest difference " << worst << "\n";
  CHECK(worst <= 1e-6F);
}

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

/// Runs serve() on `input` and returns the output. `failed` tells whether it threw.
std::vector<char> exchange(const std::vector<char>& input, const Hello& hello, bool& failed) {
  const File in(std::tmpfile(), std::fclose), out(std::tmpfile(), std::fclose);
  std::fwrite(input.data(), 1, input.size(), in.get());
  std::rewind(in.get());
  failed = throws([&] {
    serve(in.get(), out.get(), hello, [](std::span<const float> w, std::span<float> inputs) {
      std::fill(inputs.begin(), inputs.end(), 7.0F);
      return Scores{w.front(), w.back()};
    });
  });
  std::vector<char> result(static_cast<std::size_t>(std::ftell(out.get())));
  std::rewind(out.get());
  CHECK(std::fread(result.data(), 1, result.size(), out.get()) == result.size());
  return result;
}

void append(std::vector<char>& to, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const char*>(data);
  to.insert(to.end(), p, p + bytes);
}

void test_protocol(const std::string&, const std::string&) {
  Hello hello{kHelloMagic, kProtocolVersion, 2, 3, 1, 2, 0};
  bool failed = false;
  CHECK(exchange({}, hello, failed).size() == sizeof(Hello) && !failed);  // a clean end is not an error

  std::vector<char> input;
  const auto request = [&](std::uint32_t id, std::vector<float> w) {
    const RequestHeader h{kRequestMagic, id};
    append(input, &h, sizeof h);
    append(input, w.data(), w.size() * sizeof(float));
  };
  request(41, {1, 2, 3, 4, 5, 6});
  request(42, {1, NAN, 3, 4, 5, 6});
  request(43, {8, 2, 3, 4, 5, 9});
  auto out = exchange(input, hello, failed);
  CHECK(!failed && out.size() == sizeof(Hello) + 3 * sizeof(Response));
  CHECK(std::memcmp(out.data(), "VGWH", 4) == 0);
  std::array<Response, 3> r;
  std::memcpy(r.data(), out.data() + sizeof(Hello), sizeof r);
  CHECK(r[0].id == 41 && r[0].status == Status::kOk && r[0].xgboost == 1 && r[0].cnn == 6);
  CHECK(r[1].id == 42 && r[1].status == Status::kNotFinite && std::isnan(r[1].xgboost) && std::isnan(r[1].cnn));
  CHECK(r[2].id == 43 && r[2].status == Status::kOk && r[2].xgboost == 8 && r[2].cnn == 9);

  hello.emits_inputs = 1;
  out = exchange(input, hello, failed);
  CHECK(!failed && out.size() == sizeof(Hello) + 3 * (sizeof(Response) + 5 * sizeof(float)));

  hello.emits_inputs = 0;
  for (const std::size_t cut : {std::size_t{3}, std::size_t{20}}) {  // inside a header, inside a window
    exchange({input.begin(), input.begin() + static_cast<std::ptrdiff_t>(cut)}, hello, failed);
    CHECK(failed);
  }
  input[0] = 'X';
  exchange(input, hello, failed);
  CHECK(failed);
}

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<void(const std::string&, const std::string&)>> tests{
      {"config", test_config}, {"features", test_features}, {"golden", test_golden}, {"protocol", test_protocol}};
  if (argc != 4 || !tests.contains(argv[1])) {
    std::cerr << "usage: unit_tests config|features|golden|protocol GOLDEN_FILE FEATURES_YAML\n";
    return 2;
  }
  tests.at(argv[1])(argv[2], argv[3]);
  return failures == 0 ? 0 : 1;
}
