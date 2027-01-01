#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "config.hpp"

namespace voltguard {

// Column layout of a sample, as in voltguard/dataset.py.
enum Signal : std::size_t { kSumVoltage, kSumCurrent, kSoc, kChargeStatus, kMaxTemp, kMinTemp, kBaseSignals };
inline constexpr std::size_t kCells = 28;
inline constexpr std::size_t kSignals = kBaseSignals + kCells;
inline constexpr std::size_t kFeatures = 24;
inline constexpr std::size_t kChannels = 9;

/// Turns one window of samples into the inputs of the two models.
///
/// It gives the same numbers as voltguard/features.py. To do so it also follows
/// NumPy's order of additions, because floating-point sums depend on it.
class FeatureExtractor {
 public:
  explicit FeatureExtractor(const Config& features);

  [[nodiscard]] std::size_t length() const { return length_; }
  [[nodiscard]] std::size_t window_size() const { return length_ * kSignals; }

  /// `window` is row-major, (length, kSignals).
  void features(std::span<const float> window, std::span<float, kFeatures> out);
  /// `out` is row-major, (kChannels, length).
  void channels(std::span<const float> window, std::span<float> out) const;

 private:
  using Row = std::array<double, kCells>;

  std::size_t length_;
  float current_, voltage_offset_, voltage_, deviation_, clip_, temp_;
  std::vector<double> current_a_, centred_, median_, spread_;  // one value per sample
  std::vector<Row> dev_;                                       // mV from the pack median, per sample and cell
};

}  // namespace voltguard
