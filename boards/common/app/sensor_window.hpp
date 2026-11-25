// Pieces of the sensor application (app_sensors.cpp) that need neither a board nor a network: how
// a window of samples becomes the input of the model, and the windows the application keeps of
// every class it was taught. tests/test_sensor_teaching.cpp runs them on the PC with the runtime.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "edgeist/edgeist.hpp"

namespace edgeist::app {

// What the model gets of a window of `steps` samples of `channels` channels.
enum class SensorInput : std::uint8_t {
    // Every sample: steps x channels values in time order, the channels of the oldest sample first.
    Samples,
    // Two values per channel: its mean over the window, then (after the means of all channels) its
    // standard deviation over the window. The mean says how the board lies or what a slow sensor
    // reads; the deviation says how much a channel moves, whatever the phase of the movement.
    Statistics,
};

[[nodiscard]] constexpr auto sensor_input_size(SensorInput mode, std::size_t steps, std::size_t channels) noexcept -> std::size_t
{
    return mode == SensorInput::Statistics ? 2U * channels : steps * channels;
}

// Writes the model input of the newest window. `ring` holds the last `steps` samples (`channels`
// values each), `head` is the ring position of the oldest one. Every value is divided by the
// typical magnitude of its channel (`scale`), so the inputs are of the order of 1 whatever the unit.
inline auto fill_sensor_input(SensorInput mode, ConstSpan<float> ring, std::size_t head, std::size_t steps, std::size_t channels, ConstSpan<float> scale,
    Span<float> input) noexcept -> void
{
    if (mode == SensorInput::Samples) {
        for (std::size_t t = 0; t < steps; ++t) {
            const float* sample = &ring[((head + t) % steps) * channels];
            for (std::size_t c = 0; c < channels; ++c) {
                input[t * channels + c] = sample[c] / scale[c];
            }
        }
        return;
    }
    for (std::size_t c = 0; c < channels; ++c) {
        // In time order, so that the sums do not depend on where the ring starts.
        float sum = 0.0F;
        for (std::size_t t = 0; t < steps; ++t) {
            sum += ring[((head + t) % steps) * channels + c];
        }
        const float mean = sum / static_cast<float>(steps);
        float squares = 0.0F;
        for (std::size_t t = 0; t < steps; ++t) {
            const float difference = ring[((head + t) % steps) * channels + c] - mean;
            squares += difference * difference;
        }
        input[c] = mean / scale[c];
        input[channels + c] = std::sqrt(squares / static_cast<float>(steps)) / scale[c];
    }
}

// What the application keeps of one channel over a measurement (the samples it took while one
// class was taught): how many values, their mean, their standard deviation, the smallest and the
// largest, in the unit of the channel. The mean and the sum of the squared differences are
// brought up to date value by value (Welford), so that a long measurement does not lose its
// digits in a float. A value that is not a number is left out.
struct ChannelStatistic {
    std::uint32_t count { 0 };
    float mean { 0.0F };
    float squares { 0.0F }; // the sum of (value - mean)^2
    float smallest { 0.0F };
    float largest { 0.0F };

    auto add(float value) noexcept -> void
    {
        if (!std::isfinite(value)) {
            return;
        }
        ++count;
        if (count == 1U) {
            mean = value;
            squares = 0.0F;
            smallest = value;
            largest = value;
            return;
        }
        const float before = value - mean;
        mean += before / static_cast<float>(count);
        squares += before * (value - mean);
        smallest = value < smallest ? value : smallest;
        largest = value > largest ? value : largest;
    }

    // Over the values, divided by their number: as SensorInput::Statistics has it for a window.
    [[nodiscard]] auto deviation() const noexcept -> float
    {
        return count == 0U || !(squares > 0.0F) ? 0.0F : std::sqrt(squares / static_cast<float>(count));
    }
};

inline constexpr std::size_t kRehearsalMaxClasses = 64;

// The windows the application keeps of every class it was taught, for rehearsal.
//
// The application learns one class after the other: `label 1` while the board is tilted, then
// `label 2` while it is shaken. Stochastic gradient descent on windows of one class only moves
// the model towards that class for every input, and the class taught last would win everywhere.
// So while a class is taught, every new window is trained together with one kept window of each
// class taught before (teach_window()): every step sees all classes, as a shuffled data set would
// give them. The windows live in RAM: after a reset the classes are still known (the weights are
// in the checkpoint), but teaching another class then needs the earlier ones taught again.
class Rehearsal {
public:
    // `pool` holds the windows of all classes: at most `max_keep` per class, fewer when the pool
    // is smaller than classes x max_keep x inputs values. An empty pool turns rehearsal off.
    auto configure(Span<float> pool, std::size_t classes, std::size_t inputs, std::size_t max_keep) noexcept -> void
    {
        pool_ = pool;
        classes_ = classes <= kRehearsalMaxClasses ? classes : 0U;
        inputs_ = inputs;
        const std::size_t fits = classes_ > 0U && inputs_ > 0U ? pool.size() / (classes_ * inputs_) : 0U;
        keep_ = fits < max_keep ? fits : max_keep;
        clear();
    }

    // Windows kept per class; 0: rehearsal is off.
    [[nodiscard]] auto keep() const noexcept -> std::size_t { return keep_; }
    [[nodiscard]] auto stored(std::size_t klass) const noexcept -> std::size_t { return klass < classes_ ? count_[klass] : 0U; }

    auto clear() noexcept -> void
    {
        count_.fill(0U);
        write_.fill(0U);
        read_.fill(0U);
    }

    // Keeps `window` as the newest one of its class; the oldest one goes when the class is full.
    auto store(std::size_t klass, ConstSpan<float> window) noexcept -> void
    {
        if (keep_ == 0U || klass >= classes_ || window.size() != inputs_) {
            return;
        }
        float* slot = slot_of(klass, write_[klass]);
        for (std::size_t i = 0; i < inputs_; ++i) {
            slot[i] = window[i];
        }
        write_[klass] = static_cast<std::uint16_t>((write_[klass] + 1U) % keep_);
        if (count_[klass] < keep_) {
            ++count_[klass];
        }
    }

    // The next kept window of a class, one after the other; empty if the class has none.
    [[nodiscard]] auto next(std::size_t klass) noexcept -> ConstSpan<float>
    {
        if (klass >= classes_ || count_[klass] == 0U) {
            return {};
        }
        const std::size_t index = read_[klass] % count_[klass];
        read_[klass] = static_cast<std::uint16_t>((index + 1U) % count_[klass]);
        return ConstSpan<float>(slot_of(klass, index), inputs_);
    }

private:
    [[nodiscard]] auto slot_of(std::size_t klass, std::size_t index) const noexcept -> float* { return pool_.data() + (klass * keep_ + index) * inputs_; }

    Span<float> pool_ {};
    std::size_t classes_ { 0 };
    std::size_t inputs_ { 0 };
    std::size_t keep_ { 0 };
    std::array<std::uint16_t, kRehearsalMaxClasses> count_ {};
    std::array<std::uint16_t, kRehearsalMaxClasses> write_ {};
    std::array<std::uint16_t, kRehearsalMaxClasses> read_ {};
};

// One taught window of class `klass`: trains it, keeps it, and trains one kept window of every
// other class. `train(window, class)` trains one sample and returns false when it failed (the
// rest is then left out); teach_window() returns what the last call returned.
template <typename Train>
auto teach_window(Rehearsal& rehearsal, std::size_t classes, std::size_t klass, ConstSpan<float> window, Train&& train) -> bool
{
    if (!train(window, klass)) {
        return false;
    }
    rehearsal.store(klass, window);
    for (std::size_t other = 0; other < classes; ++other) {
        if (other == klass) {
            continue;
        }
        const auto kept = rehearsal.next(other);
        if (!kept.empty() && !train(kept, other)) {
            return false;
        }
    }
    return true;
}

} // namespace edgeist::app
