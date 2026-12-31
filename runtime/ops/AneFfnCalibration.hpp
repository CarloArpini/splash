#pragma once

#include "AwakeClock.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Decides from timings how the prefill FFN's Neural Engine split runs; nothing here touches Metal or the ANE.
namespace splash::ops::ane_ffn {

// A full chunk's milliseconds a layer at `share`: the GPU's part, the split layer, and the GPU alone right before it.
struct Timing final {
  double share = 0.0, gpu = 0.0, split = 0.0, alone = 0.0;
};
// `highHalf` is the high share's evaluation of half a chunk's rows, `mixer` the rest of the GPU alone's layer.
struct Timings final {
  Timing low, high;
  double gpuAlone = 0.0, highHalf = 0.0, mixer = 0.0;
};

// In the order time() reads them; `split` returns the layer less `standIn`, `evaluation` the Neural Engine's own time.
struct Readers final {
  std::function<void(uint32_t aneUnits, bool half)> load;
  std::function<double()> gpuPart;
  std::function<double(uint32_t rows)> alone;
  std::function<double(uint32_t rows, double standIn)> split;
  std::function<double(uint32_t rows)> evaluation;
};
// Times the split at the two unit counts nearest its shares, the high one at most `limited`; `rows` are a full chunk's.
// The GPU's pace moves as the ANE's programs compile, so the GPU alone is read right before each split layer.
[[nodiscard]] Timings time(uint32_t units, uint32_t rows, const Readers &read, uint32_t limited);
// The same of a split of `aneUnits` alone.
[[nodiscard]] Timing time(uint32_t aneUnits, uint32_t units, uint32_t rows, const Readers &read);

// Throws unless `milliseconds` is finite and positive.
[[nodiscard]] double usable(double milliseconds);

// From one to all but one of `units`; throws for a share outside (0, 1) or fewer than two units.
[[nodiscard]] uint32_t nearestUnits(double share, uint32_t units);

struct Line final {
  double at0 = 0.0, slope = 0.0;
  [[nodiscard]] double operator()(double share) const noexcept { return at0 + slope * share; }
};
// One step at share s takes max(A(s), G(s) + u A(s)), u A(s) being the bandwidth the ANE takes from the GPU;
// two pipelined steps take max(H(s), M + G(s) + u H(s)), H the ANE's two halves and M the mixer.
struct Model final {
  Line gpu, ane, halves;
  double u = 0.0, mixer = 0.0;
  [[nodiscard]] double operator()(double share) const noexcept;
};
// Throws unless the low share is the lower.
[[nodiscard]] Model fit(const Timing &low, const Timing &high);
// `oneStep` as two steps; throws for a negative mixer.
[[nodiscard]] Model twoSteps(Model oneStep, const Timings &timings);
// Fits u to `split`, a layer timed at `share`, where the GPU's part takes the longer there.
[[nodiscard]] Model refit(Model model, double share, double split);

// Whether a predicted split saves enough time against the GPU alone.
[[nodiscard]] bool gainsEnough(double split, double gpuAlone) noexcept;

// The ANE's channel units, of the `units` the intermediate channels hold, at
// which chunks split, at most `maxAneUnits` of them: those at which T, or T a
// unit either way, is least at its longest (AneFfnCalibration.cpp); none if
// `model` predicts no gain worth the split there on `gpuAlone` milliseconds
// of the GPU alone.
[[nodiscard]] std::optional<uint32_t> choose(const Model &model, double gpuAlone, uint32_t units,
                                             uint32_t maxAneUnits);

// A chunk's FFN layer in milliseconds; the split's functions run from the most rows down.
struct ChunkTimings final {
  struct Gpu final {
    uint32_t rows = 0;
    double milliseconds = 0.0;
  };
  struct Function final {
    uint32_t least = 0, rows = 0;
    double split = 0.0;
  };
  std::array<Gpu, 2> gpu{};
  std::vector<Function> functions;
};
// The GPU alone's milliseconds by a chunk's rows: the line through its two timings.
[[nodiscard]] Line gpuAlone(const std::array<ChunkTimings::Gpu, 2> &gpu);
// The least rows from which every larger chunk splits; none when not even a full chunk does.
[[nodiscard]] std::optional<uint32_t> minimumRows(const ChunkTimings &timings);
// Whether `candidate` splits every chunk `incumbent` does, none slower beyond the timings' noise.
[[nodiscard]] bool slowerNowhere(const ChunkTimings &candidate, const ChunkTimings &incumbent);

// How the Neural Engine multiplies a chunk of a mixer's projection: so many of its rows at a time, and its inputs in so
// many equal segments, whose products it adds. The rows change no bit, the segments the order of a sum.
struct Cut final {
  static constexpr uint32_t kMostSegments = 8;
  uint32_t rows = 0, segments = 0;
  bool operator==(const Cut &) const = default;
};

// Of which the middle one counts: near the best share a command's time varies by up to 2.5%, as much as shares differ,
// and one that a Mac's other work slows by half may not decide.
inline constexpr uint32_t kTimings = 5;
// A form's middle timing and its least. As other work only ever lengthens one, the two tell how far they vary.
struct Middle {
  double milliseconds = 0.0, least = 0.0;
  // Whether it is quicker by more than either's timings vary: a start keeps the plainer of two forms as quick as each
  // other, so that starts agree.
  [[nodiscard]] bool beats(const Middle &other) const noexcept;
};
// Of kTimings of each of the forms, in turns there and back, so that a Mac that slows down meanwhile favors none.
[[nodiscard]] std::vector<Middle> inTurns(size_t forms, const std::function<double(size_t form)> &time);

// The cut in which a Neural Engine is quickest, by itself: `time` gives a timing of one, infinite where it takes none.
// First of all rows and halves of them, in the segments of `first`, then of all segments in those rows. The rows go
// first and are all tried, as a step may hide the best: one engine of an M3 Ultra takes as long with 1,024 rows as with
// 2,048, and a quarter less with 512.
[[nodiscard]] Cut quickestCut(Cut first, const std::function<double(Cut)> &time);

// The split a calibration found, which later starts take again; units of zero where one or two steps do not gain.
// `refusals` counts starts in a row whose split the Neural Engine refused; kRefusals leave the GPU alone.
// `alone` is the longer of the two timings of the GPU alone its units rest on, `verified` what verify() took the ANE.
// The mixers' split keeps its longest command's milliseconds a layer there, alone and split.
struct Calibration final {
  static constexpr uint32_t kRefusals = 2;
  uint32_t aneUnits = 0, minimumRows = 0;
  std::array<ChunkTimings::Gpu, 2> gpu{};
  uint32_t refusals = 0;
  uint32_t twoStepUnits = 0;
  double mixer = 0.0, alone = 0.0, verified = 0.0;
  // The least rows of a command whose mixers' outputs run there too, zero where the GPU keeps them.
  uint32_t outputRows = 0;
  // The part of the mixers' input columns that runs there.
  double share = 1.0;
  // Those of the mixers' inputs and of their outputs.
  std::array<Cut, 2> cuts{};

  // In a log's words.
  [[nodiscard]] static std::string nextStart(const std::optional<Calibration> &record);
  [[nodiscard]] std::string withoutSplit() const;
  // One line of text, and back; none for text that is not such a line.
  [[nodiscard]] std::string text() const;
  [[nodiscard]] static std::optional<Calibration> parse(std::string_view text);
};
// The record once the Neural Engine refused a split: `kept` with the refusal counted, and no split at kRefusals.
[[nodiscard]] Calibration refused(const std::optional<Calibration> &recalled, Calibration kept = {});

// Tells when a split that serves loses to the GPU alone.
class Breaker final {
public:
  // Never trips: for a split whose GPU alone was not timed.
  Breaker() = default;
  // `gpu` at the least and the most rows; throws unless rows ascend and times are usable.
  explicit Breaker(const std::array<ChunkTimings::Gpu, 2> &gpu, double mixer);

  // The GPU alone's milliseconds over a command's FFN layers, or whole layers; none for a breaker that never trips.
  [[nodiscard]] std::optional<double> alone(uint32_t rows, uint32_t layers, bool whole) const;
  // Why the split lost on a command that took the Neural Engine `milliseconds`; empty otherwise.
  [[nodiscard]] std::string judge(uint32_t rows, uint32_t layers, bool pipelined, double milliseconds) const;

private:
  std::optional<Line> gpu_;
  double mixer_ = 0.0;
  uint32_t mostRows_ = 0;
};

// A loss pauses the split for kLength; the next split command probes, and a losing probe stops it for good.
class Pause final {
public:
  enum class Verdict : uint8_t { Kept, Paused, Stopped };
  static constexpr AwakeClock::duration kLength = std::chrono::minutes(5);

  explicit Pause(AwakeClock::duration length = kLength) noexcept : length_(length) {}
  [[nodiscard]] bool paused() const noexcept { return until_.has_value(); }
  // Only while paused().
  [[nodiscard]] AwakeClock::time_point until() const { return until_.value(); }
  Verdict finished(AwakeClock::time_point now, bool split, bool losing);

private:
  std::optional<AwakeClock::time_point> until_;
  AwakeClock::duration length_;
  bool probing_ = false;
};

// What a command's buffers took, ascending, its longest evaluation, and what the GPU alone takes a buffer's layer, 0 if
// not timed.
struct Seconds final {
  std::vector<double> buffers;
  double evaluation = 0.0, alone = 0.0;
};
[[nodiscard]] double median(const Seconds &command) noexcept;

// Who was late where the longest buffer took over 1 s and ten times what nine in ten took; none otherwise.
enum class Late : uint8_t { NeuralEngine, Gpu };
[[nodiscard]] std::optional<Late> late(const Seconds &command) noexcept;

// Whether another process shared the GPU.
[[nodiscard]] bool shared(const Seconds &command) noexcept;

} // namespace splash::ops::ane_ffn
