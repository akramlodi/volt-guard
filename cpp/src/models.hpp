#pragma once
#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace voltguard {

struct Threads {
  int intra_op, inter_op;
};

/// One ONNX model with a float input of a fixed shape and one float output.
class Model {
 public:
  /// Throws unless the model's input has this shape. The batch size may be dynamic.
  Model(Ort::Env& env, const std::string& path, Threads threads, std::vector<std::int64_t> shape);
  [[nodiscard]] float score(std::span<float> input);

 private:
  std::vector<std::int64_t> shape_;
  std::size_t size_ = 1;
  Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Session session_;
  std::string input_, output_;
};

}  // namespace voltguard
