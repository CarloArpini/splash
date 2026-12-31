#include "engine/AneMixersModel.hpp"
#include "StderrLine.hpp"
#include "ops/AneMixers.hpp"

#import <Foundation/Foundation.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::engine {

namespace {

// For tests by hand on this branch: SPLASH_ANE_CUT=ROWSxSEGMENTS, as 256x2, fixes how both sides are cut, so that a
// start times nothing else.
std::optional<ops::AneMixers::Cut> fixedCut(uint32_t inputs) {
  const char *text = std::getenv("SPLASH_ANE_CUT");
  if (!text) return std::nullopt;
  ops::AneMixers::Cut cut;
  char end = 0;
  if (std::sscanf(text, "%ux%u%c", &cut.rows, &cut.segments, &end) != 2 || !ops::AneMixers::cuts(inputs, cut))
    throw std::invalid_argument(std::string("SPLASH_ANE_CUT takes no ") + text + " for projections of " +
                                std::to_string(inputs) + " inputs");
  return cut;
}

} // namespace

AneMixersModel aneMixersModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                              const ops::ExecutionPlans &operators, std::string_view buildId,
                              std::function<bool()> cancelled, model::RuntimeModel *runtime) {
  const std::vector<const ops::Projection *> layers = model::aneMixerInputs(loaded);
  AneMixersModel model;
  model.layers = static_cast<uint32_t>(layers.size());
  if (layers.empty()) return model;
  if (const char *reason = ops::AneMixers::unsupported(layers)) {
    model.unsupported = reason;
    return model;
  }
  if (loaded.expertStore()) {
    model.unsupported = "its experts stream from the SSD, whose reads the layers wait for";
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  const std::vector<const ops::Projection *> outputs = model::aneMixerOutputs(loaded);
  model.plannedBytes = ops::AneMixers::plannedBytes(layers, outputs);
  const std::optional<ops::AneMixers::Cut> fixed = fixedCut(layers.front()->inputSize);
  if (fixed && !outputs.empty()) static_cast<void>(fixedCut(outputs.front()->inputSize));
  if (fixed)
    logLine("SPLASH_ANE_CUT: the Neural Engine takes ", fixed->rows, " rows at a time in ", fixed->segments,
            " segments on both sides.");
  // Checks every program of the split against the GPU, and returns the largest error.
  const auto check = [&operators, runtime](ops::AneMixers &split) {
    double error = 0.0;
    runtime->withPrefillMixer([&](const metal::MetalBuffer &normalized, const metal::MetalBuffer &projected,
                                  const ops::LinearScratch &scratch) {
      error = split.verify(operators.linear(), normalized, projected, scratch);
      // An output projection's rows go the other way.
      if (split.takesOutputs())
        error = std::max(error, split.verify(operators.linear(), projected, normalized, scratch,
                                             ops::AneMixers::Side::Output));
    });
    return error;
  };
  model.prepare = [&backend, layers, outputs, cancelled, check, fixed](ops::AneMixers::Shares shares, bool withOutputs,
                                                                uint32_t trial) {
    if (fixed) shares.cuts = {*fixed, *fixed};
    AneMixersPrepared prepared{std::make_unique<ops::AneMixers>(
        backend, layers, ops::AneMixers::kMinimumRows, cancelled,
        withOutputs ? std::span(outputs) : std::span<const ops::Projection *const>{}, shares, trial)};
    if (!trial) prepared.error = check(*prepared.split);
    prepared.outputs = prepared.split->takesOutputs();
    return prepared;
  };
  model.time = [runtime](uint32_t rows, uint32_t timed, ops::AneMixers *split, AneMixersForm form) {
    if (form == AneMixersForm::Alone) return runtime->timePrefill(rows, timed, nullptr);
    const uint32_t outputRows = split->outputRows();
    split->setOutputRows(form == AneMixersForm::Outputs ? 0 : ops::AneMixers::kMaximumRows + 1);
    const double milliseconds = runtime->timePrefill(rows, timed, split);
    split->setOutputRows(outputRows);
    return milliseconds;
  };
  model.cuts[size_t(ops::AneMixers::Side::Input)] = ops::AneMixers::firstCut(layers.front()->inputSize);
  if (!outputs.empty())
    model.cuts[size_t(ops::AneMixers::Side::Output)] = ops::AneMixers::firstCut(outputs.front()->inputSize);
  if (fixed) model.cuts = {*fixed, *fixed};
  model.timeCut = [cancelled, fixed, inputs = layers.front()->inputSize,
                   outputInputs = outputs.empty() ? 0 : outputs.front()->inputSize](
                      ops::AneMixers *split, ops::AneMixers::Side side, ops::AneMixers::Cut cut) {
    constexpr double none = std::numeric_limits<double>::infinity();
    if (fixed) return cut == *fixed ? 1.0 : none;
    if (!ops::AneMixers::cuts(side == ops::AneMixers::Side::Input ? inputs : outputInputs, cut)) return none;
    try {
      return split->timeCut(side, cut, cancelled);
    } catch (const ane::Refused &) {
      return none;
    }
  };
  model.give = [cancelled = std::move(cancelled), check](ops::AneMixers *split, ops::AneMixers::Shares shares,
                                                         uint32_t trial) {
    if (trial) {
      split->tryShares(shares, trial, cancelled);
      return 0.0;
    }
    split->setShares(shares, cancelled);
    return check(*split);
  };
  const std::string key = ops::AneMixers::calibrationKey(layers, operators.linear(), outputs) + " device " +
                          backend.capabilities().deviceName +
                          " macos " + [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String +
                          " build " + std::string(buildId) +
                          (fixed ? " cut " + std::to_string(fixed->rows) + "x" + std::to_string(fixed->segments) : "");
  model.recall = [key]() -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key);
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key, calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

} // namespace splash::engine
