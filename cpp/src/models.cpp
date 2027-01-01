#include "models.hpp"

#include <stdexcept>

namespace voltguard {
namespace {

Ort::SessionOptions options(Threads threads) {
  Ort::SessionOptions o;  // the CPU provider is the default and the only one in this build's use
  o.SetIntraOpNumThreads(threads.intra_op);
  o.SetInterOpNumThreads(threads.inter_op);
  return o;
}

}  // namespace

Model::Model(Ort::Env& env, const std::string& path, Threads threads, std::vector<std::int64_t> shape)
    : shape_(std::move(shape)), session_(env, path.c_str(), options(threads)) {
  if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
    throw std::runtime_error(path + ": expected one input and one output");
  const auto type = session_.GetInputTypeInfo(0);
  const auto info = type.GetTensorTypeAndShapeInfo();
  auto expected = info.GetShape();
  if (!expected.empty() && expected[0] == -1) expected[0] = 1;
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || expected != shape_)
    throw std::runtime_error(path + ": the model's input shape does not match the configuration");
  for (const auto d : shape_) size_ *= static_cast<std::size_t>(d);
  Ort::AllocatorWithDefaultOptions allocator;
  input_ = session_.GetInputNameAllocated(0, allocator).get();
  output_ = session_.GetOutputNameAllocated(0, allocator).get();
}

float Model::score(std::span<float> input) {
  if (input.size() != size_) throw std::invalid_argument("model input has the wrong size");
  const auto tensor = Ort::Value::CreateTensor<float>(memory_, input.data(), input.size(), shape_.data(), shape_.size());
  const char* in = input_.c_str();
  const char* out = output_.c_str();
  const auto result = session_.Run(Ort::RunOptions{nullptr}, &in, &tensor, 1, &out, 1);
  if (result[0].GetTensorTypeAndShapeInfo().GetElementCount() != 1) throw std::runtime_error("expected one score");
  return result[0].GetTensorData<float>()[0];
}

}  // namespace voltguard
