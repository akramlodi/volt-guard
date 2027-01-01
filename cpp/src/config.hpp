#pragma once
#include <istream>
#include <map>
#include <string>

namespace voltguard {

/// Settings from a small subset of YAML: `key: value` lines and one level of
/// nesting, which is all that configs/features.yaml and configs/runtime.yaml use.
/// Nested keys are joined with a dot. Anything else is an error, not a guess.
class Config {
 public:
  static Config parse(std::istream& in);
  static Config load(const std::string& path);

  [[nodiscard]] double number(const std::string& key) const;
  [[nodiscard]] int positive_int(const std::string& key) const;

 private:
  std::map<std::string, std::string> values_;
};

}  // namespace voltguard
