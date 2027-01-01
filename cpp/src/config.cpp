#include "config.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace voltguard {
namespace {

std::string trim(const std::string& s) {
  const auto a = s.find_first_not_of(" \r");
  return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \r") - a + 1);
}

}  // namespace

Config Config::parse(std::istream& in) {
  Config out;
  std::string line, section;
  for (int n = 1; std::getline(in, line); ++n) {
    const auto fail = [n](const std::string& why) { throw std::runtime_error("line " + std::to_string(n) + ": " + why); };
    line = line.substr(0, line.find('#'));
    if (line.find('\t') != std::string::npos) fail("tabs are not supported");
    const std::string text = trim(line);
    if (text.empty()) continue;
    const bool nested = line.front() == ' ';
    const auto colon = text.find(':');
    if (colon == std::string::npos || colon == 0) fail("expected 'key: value'");
    const std::string key = trim(text.substr(0, colon)), value = trim(text.substr(colon + 1));
    if (!value.empty() && (value.front() == '{' || value.front() == '[')) fail("only plain values are supported");
    if (nested && section.empty()) fail("unexpected indentation");
    if (nested && value.empty()) fail("only one level of nesting is supported");
    if (!nested) section = value.empty() ? key : "";
    if (value.empty()) continue;
    if (!out.values_.emplace(nested ? section + "." + key : key, value).second) fail("duplicate key '" + key + "'");
  }
  return out;
}

Config Config::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  try {
    return parse(in);
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

double Config::number(const std::string& key) const {
  const auto it = values_.find(key);
  if (it == values_.end()) throw std::runtime_error("missing setting '" + key + "'");
  std::size_t used = 0;
  double v = 0;
  try {
    v = std::stod(it->second, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used != it->second.size() || !std::isfinite(v)) throw std::runtime_error("setting '" + key + "' is not a number");
  return v;
}

int Config::positive_int(const std::string& key) const {
  const double v = number(key);
  if (v < 1 || v != std::floor(v) || v > std::numeric_limits<int>::max())
    throw std::runtime_error("setting '" + key + "' must be a positive whole number");
  return static_cast<int>(v);
}

}  // namespace voltguard
