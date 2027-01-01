#include "features.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace voltguard {
namespace {

static_assert(kCells % 2 == 0, "median() assumes an even number of cells");

/// Sum along a contiguous axis, in the order NumPy uses for up to 128 values.
template <typename T>
T sum(std::span<const T> x) {
  T total = 0;
  std::size_t i = 0;
  if (x.size() >= 8) {
    std::array<T, 8> r;
    std::copy_n(x.begin(), 8, r.begin());
    for (i = 8; i + 8 <= x.size(); i += 8)
      for (std::size_t k = 0; k < 8; ++k) r[k] += x[i + k];
    total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  }
  for (; i < x.size(); ++i) total += x[i];
  return total;
}

template <typename T>
T mean(std::span<const T> x) {
  return sum(x) / static_cast<T>(x.size());
}

/// Population variance.
template <typename T>
T variance(std::span<const T> x) {
  constexpr std::size_t kMax = 128;  // above this, NumPy splits its sums and sum() would no longer match
  if (x.size() > kMax) throw std::logic_error("variance: too many values");
  const T m = mean(x);
  std::array<T, kMax> squares;
  std::transform(x.begin(), x.end(), squares.begin(), [m](T v) { return (v - m) * (v - m); });
  return mean(std::span<const T>(squares.data(), x.size()));
}

template <typename T>
T median_of_sorted(const std::array<T, kCells>& s) {
  return (s[kCells / 2 - 1] + s[kCells / 2]) / 2;
}

struct Extremes {
  double low, low2, high, high2;
};

Extremes extremes(std::array<double, kCells> x) {
  std::sort(x.begin(), x.end());
  return {x[0], x[1], x[kCells - 1], x[kCells - 2]};
}

}  // namespace

FeatureExtractor::FeatureExtractor(const Config& c)
    : length_(static_cast<std::size_t>(c.positive_int("window.length"))),
      current_(static_cast<float>(c.number("cnn_scales.current"))),
      voltage_offset_(static_cast<float>(c.number("cnn_scales.median_voltage_offset"))),
      voltage_(static_cast<float>(c.number("cnn_scales.median_voltage"))),
      deviation_(static_cast<float>(c.number("cnn_scales.deviation"))),
      clip_(static_cast<float>(c.number("cnn_scales.deviation_clip"))),
      temp_(static_cast<float>(c.number("cnn_scales.temp_spread"))),
      current_a_(length_), centred_(length_), median_(length_), spread_(length_), dev_(length_) {
  if (length_ < 3 || length_ > 128) throw std::runtime_error("window.length must be from 3 to 128");
}

void FeatureExtractor::features(std::span<const float> window, std::span<float, kFeatures> out) {
  if (window.size() != window_size()) throw std::invalid_argument("features: wrong window size");
  const std::size_t n = length_, third = n / 3;
  const auto count = static_cast<double>(n);
  double abs_current = 0, temp_spread = -INFINITY;
  for (std::size_t t = 0; t < n; ++t) {
    const auto x = window.subspan(t * kSignals, kSignals);
    Row cells;
    for (std::size_t c = 0; c < kCells; ++c) cells[c] = static_cast<double>(x[kBaseSignals + c]) * 1000;
    Row sorted = cells;
    std::sort(sorted.begin(), sorted.end());
    median_[t] = median_of_sorted(sorted);
    spread_[t] = sorted.back() - sorted.front();
    for (std::size_t c = 0; c < kCells; ++c) dev_[t][c] = cells[c] - median_[t];
    current_a_[t] = x[kSumCurrent];
    abs_current = std::max(abs_current, std::abs(current_a_[t]));
    temp_spread = std::max(temp_spread, static_cast<double>(x[kMaxTemp]) - static_cast<double>(x[kMinTemp]));
  }
  const std::span<const double> current(current_a_), med(median_), spread(spread_);
  const double mean_current = mean(current);
  for (std::size_t t = 0; t < n; ++t) centred_[t] = current_a_[t] - mean_current;
  // +1 A^2 keeps the slope near zero when current barely moves.
  const double current_var = variance(std::span<const double>(centred_)) + 1.0;

  Row mean_dev{}, slope{}, first{}, last{};
  for (std::size_t t = 0; t < n; ++t)
    for (std::size_t c = 0; c < kCells; ++c) {
      mean_dev[c] += dev_[t][c];
      slope[c] = std::fma(centred_[t], dev_[t][c], slope[c]);  // numpy.einsum fuses this on arm64
      if (t < third) first[c] += dev_[t][c];
      if (t >= n - third) last[c] += dev_[t][c];
    }
  Row drift;
  for (std::size_t c = 0; c < kCells; ++c) {
    mean_dev[c] /= count;
    slope[c] = slope[c] / count / current_var;
    drift[c] = last[c] / static_cast<double>(third) - first[c] / static_cast<double>(third);
  }
  const Extremes d = extremes(mean_dev), r = extremes(slope);
  const auto [drift_min, drift_max] = std::minmax_element(drift.begin(), drift.end());
  const std::array<double, kFeatures> row{
      window[(n - 1) * kSignals + kChargeStatus] == 1.0F ? 1.0 : 0.0,
      mean_current,
      std::sqrt(variance(current)),
      abs_current,
      mean(med),
      mean(med.last(third)) - mean(med.first(third)),
      d.low, d.low2, d.high, d.high2, d.low2 - d.low, d.high - d.high2,
      std::sqrt(variance(std::span<const double>(mean_dev))),
      r.low, r.low2, r.high, r.high2, r.low2 - r.low, r.high - r.high2,
      *drift_min, *drift_max,
      mean(spread), *std::max_element(spread.begin(), spread.end()),
      temp_spread};
  std::transform(row.begin(), row.end(), out.begin(), [](double v) { return static_cast<float>(v); });
}

void FeatureExtractor::channels(std::span<const float> window, std::span<float> out) const {
  if (window.size() != window_size() || out.size() != kChannels * length_)
    throw std::invalid_argument("channels: wrong buffer size");
  for (std::size_t t = 0; t < length_; ++t) {
    const auto x = window.subspan(t * kSignals, kSignals);
    std::array<float, kCells> dev;
    std::copy_n(x.begin() + kBaseSignals, kCells, dev.begin());
    std::sort(dev.begin(), dev.end());
    const float med = median_of_sorted(dev);
    for (float& v : dev) v -= med;
    const auto scaled = [this](float v) { return std::clamp(v / deviation_, -clip_, clip_); };
    const std::array<float, kChannels> row{
        x[kSumCurrent] / current_,
        (med - voltage_offset_) / voltage_,
        scaled(dev[0]), scaled(dev[1]), scaled(dev[kCells - 2]), scaled(dev[kCells - 1]),
        scaled(std::sqrt(variance(std::span<const float>(dev)))),
        (x[kMaxTemp] - x[kMinTemp]) / temp_,
        x[kChargeStatus] == 1.0F ? 1.0F : 0.0F};
    for (std::size_t c = 0; c < kChannels; ++c) out[c * length_ + t] = row[c];
  }
}

}  // namespace voltguard
