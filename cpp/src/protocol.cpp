#include "protocol.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace voltguard {
namespace {

static_assert(std::endian::native == std::endian::little);

void write_all(std::FILE* out, const void* data, std::size_t bytes) {
  if (std::fwrite(data, 1, bytes, out) != bytes) throw std::runtime_error("cannot write to the output stream");
}

void flush(std::FILE* out) {
  if (std::fflush(out) != 0) throw std::runtime_error("cannot write to the output stream");
}

}  // namespace

void serve(std::FILE* in, std::FILE* out, const Hello& hello, const ScoreFunction& score) {
  std::vector<float> window(std::size_t{hello.length} * hello.signals);
  std::vector<float> inputs(hello.features + std::size_t{hello.channels} * hello.length);
  write_all(out, &hello, sizeof hello);
  flush(out);
  while (true) {
    RequestHeader request{};
    const std::size_t got = std::fread(&request, 1, sizeof request, in);
    if (got == 0 && std::feof(in)) return;
    if (got != sizeof request) throw std::runtime_error("truncated request header");
    if (request.magic != kRequestMagic) throw std::runtime_error("bad request magic");
    if (std::fread(window.data(), sizeof(float), window.size(), in) != window.size())
      throw std::runtime_error("truncated window");

    const auto start = std::chrono::steady_clock::now();
    Response response{kResponseMagic, request.id, Status::kOk, 0, 0, 0};
    if (std::all_of(window.begin(), window.end(), [](float v) { return std::isfinite(v); })) {
      const Scores s = score(window, inputs);
      response.xgboost = s.xgboost;
      response.cnn = s.cnn;
    } else {
      response.status = Status::kNotFinite;
      response.xgboost = response.cnn = std::numeric_limits<float>::quiet_NaN();
      std::fill(inputs.begin(), inputs.end(), response.xgboost);
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    response.compute_ns = static_cast<std::uint32_t>(std::min<std::int64_t>(ns, std::numeric_limits<std::uint32_t>::max()));
    write_all(out, &response, sizeof response);
    if (hello.emits_inputs != 0) write_all(out, inputs.data(), inputs.size() * sizeof(float));
    flush(out);
  }
}

}  // namespace voltguard
