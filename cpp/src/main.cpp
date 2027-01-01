// Inference service: reads telemetry windows on stdin and writes two scores per window on stdout.
// It only computes scores. Rules, states and alerts are decided in Python.
#include <csignal>
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

#include "config.hpp"
#include "features.hpp"
#include "models.hpp"
#include "protocol.hpp"

namespace {

struct Options {
  std::map<std::string, std::string> files{{"--features", ""}, {"--runtime", ""}, {"--xgboost", ""}, {"--cnn", ""}};
  bool emit_inputs = false;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--emit-inputs") {
      o.emit_inputs = true;
    } else if (o.files.contains(arg) && i + 1 < argc) {
      o.files[arg] = argv[++i];
    } else {
      throw std::invalid_argument("unexpected argument " + arg);
    }
  }
  for (const auto& [name, file] : o.files)
    if (file.empty()) throw std::invalid_argument("missing " + name);
  return o;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace voltguard;
  try {
    const Options o = parse(argc, argv);
    std::signal(SIGINT, SIG_IGN);  // Ctrl-C reaches the whole terminal group; the end of stdin stops us instead
    const Config runtime = Config::load(o.files.at("--runtime"));
    const Threads threads{runtime.positive_int("intra_op_threads"), runtime.positive_int("inter_op_threads")};
    FeatureExtractor extractor(Config::load(o.files.at("--features")));
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "voltguard");
    const std::size_t length = extractor.length();
    Model xgboost(env, o.files.at("--xgboost"), threads, {1, kFeatures});
    Model cnn(env, o.files.at("--cnn"), threads, {1, kChannels, static_cast<std::int64_t>(length)});

    const auto u32 = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
    const Hello hello{kHelloMagic, kProtocolVersion, u32(length), u32(kSignals), u32(kFeatures), u32(kChannels), o.emit_inputs ? 1U : 0U};
    serve(stdin, stdout, hello, [&](std::span<const float> window, std::span<float> inputs) {
      const auto features = inputs.first<kFeatures>();
      const auto channels = inputs.subspan(kFeatures);
      extractor.features(window, features);
      extractor.channels(window, channels);
      return Scores{xgboost.score(features), cnn.score(channels)};
    });
    return 0;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr,
                 "%s\nusage: voltguard-inference --features FILE --runtime FILE --xgboost FILE --cnn FILE [--emit-inputs]\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "voltguard-inference: %s\n", e.what());
    return 1;
  }
}
