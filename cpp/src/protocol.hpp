#pragma once
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <vector>

namespace voltguard {

// Frames on stdin and stdout: little-endian, fixed size, no padding. See docs/cpp-runtime.md.
inline constexpr std::uint32_t kProtocolVersion = 1;
inline constexpr std::uint32_t kHelloMagic = 0x48574756;     // "VGWH"
inline constexpr std::uint32_t kRequestMagic = 0x51574756;   // "VGWQ"
inline constexpr std::uint32_t kResponseMagic = 0x52574756;  // "VGWR"

struct Hello {  // sent once, when the models are loaded
  std::uint32_t magic, version, length, signals, features, channels, emits_inputs;
};
struct RequestHeader {  // followed by length x signals float32
  std::uint32_t magic, id;
};
enum class Status : std::uint32_t { kOk = 0, kNotFinite = 1 };
struct Response {  // followed by features and channels when emits_inputs is 1
  std::uint32_t magic, id;
  Status status;
  std::uint32_t compute_ns;
  float xgboost, cnn;
};
static_assert(sizeof(Hello) == 28 && sizeof(RequestHeader) == 8 && sizeof(Response) == 24);

struct Scores {
  float xgboost, cnn;
};
/// Scores a window and writes the model inputs that it used to the second argument.
using ScoreFunction = std::function<Scores(std::span<const float> window, std::span<float> inputs)>;

/// Answers requests in order until `in` ends. Throws on a malformed or truncated stream,
/// because the position of the next frame is then unknown.
void serve(std::FILE* in, std::FILE* out, const Hello& hello, const ScoreFunction& score);

}  // namespace voltguard
