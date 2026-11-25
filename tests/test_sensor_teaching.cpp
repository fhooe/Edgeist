// Teaching the sensor application one class after the other (boards/common/app/app_sensors.cpp,
// examples/gestures): what the model gets of a window (sensor_window.hpp: fill_sensor_input()),
// the windows the application keeps of every taught class (Rehearsal) and the step that trains
// them along (teach_window()), and what it counts of a channel while a class is taught
// (ChannelStatistic: the numbers the command `measured` reports).
//
// The last tests run the application's teaching on the PC, with the runtime and the model of
// examples/gestures: a stream of samples of the eight channels of the CodeCell C6 in which a
// board lies still, is tilted and is shaken, 15 s each with its label, then the same movements
// again without a label. The samples are made here (a real hand is not needed to see whether the
// teaching holds together); the numbers of the movements are those of the board lying on a desk
// (examples/sensors/README.md) and of a hand moving it. What the tests pin:
//   * with the statistics of a window as input and rehearsal, every class is recognised;
//   * without rehearsal the class taught first is lost, whatever the input;
//   * with the samples themselves as input, shaking is not learned in this time: its mean is that
//     of lying still, and its phase differs from window to window.
#include "sensor_window.hpp"
#include "test_support.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifndef EDGEIST_SOURCE_DIR
#define EDGEIST_SOURCE_DIR "."
#endif

namespace {

using namespace testsupport;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::app::ChannelStatistic;
using edgeist::app::Rehearsal;
using edgeist::app::SensorInput;
using edgeist::app::fill_sensor_input;
using edgeist::app::sensor_input_size;
using edgeist::app::teach_window;

// --- The model input of a window ----------------------------------------------------------------

void test_samples_are_in_time_order()
{
    // Three samples of two channels; the ring starts at position 1 (the oldest sample).
    const std::array<float, 6> ring { 30.0F, 300.0F, 10.0F, 100.0F, 20.0F, 200.0F };
    const std::array<float, 2> scale { 10.0F, 100.0F };
    std::array<float, 6> input {};
    fill_sensor_input(SensorInput::Samples, ConstSpan<float>(ring.data(), ring.size()), 1U, 3U, 2U, ConstSpan<float>(scale.data(), scale.size()),
        Span<float>(input.data(), input.size()));
    const std::array<float, 6> expected { 1.0F, 1.0F, 2.0F, 2.0F, 3.0F, 3.0F };
    EXPECT_TRUE(input == expected);
    EXPECT_EQ(sensor_input_size(SensorInput::Samples, 3U, 2U), 6U);
    EXPECT_EQ(sensor_input_size(SensorInput::Statistics, 3U, 2U), 4U);
}

void test_statistics_of_a_window()
{
    // Channel 0: 2, 4, 4, 4, 5, 5, 7, 9 (mean 5, standard deviation 2); channel 1: constant 3.
    const std::array<float, 8> first { 2.0F, 4.0F, 4.0F, 4.0F, 5.0F, 5.0F, 7.0F, 9.0F };
    const std::array<float, 2> scale { 2.0F, 6.0F };
    for (std::size_t head = 0; head < first.size(); ++head) {
        // The same window, stored from ring position `head` on: the result must not depend on it.
        std::array<float, 16> ring {};
        for (std::size_t t = 0; t < first.size(); ++t) {
            ring[((head + t) % first.size()) * 2U] = first[t];
            ring[((head + t) % first.size()) * 2U + 1U] = 3.0F;
        }
        std::array<float, 4> input {};
        fill_sensor_input(SensorInput::Statistics, ConstSpan<float>(ring.data(), ring.size()), head, first.size(), 2U,
            ConstSpan<float>(scale.data(), scale.size()), Span<float>(input.data(), input.size()));
        // The means of both channels, then the deviations of both, each divided by its scale.
        const std::array<float, 4> expected { 2.5F, 0.5F, 1.0F, 0.0F };
        EXPECT_TRUE(input == expected);
    }
}

// --- What a measurement keeps of a channel ---------------------------------------------------------

void test_a_channel_of_a_measurement()
{
    // 2, 4, 4, 4, 5, 5, 7, 9: mean 5, standard deviation 2, as the window of the test above.
    ChannelStatistic channel;
    EXPECT_EQ(channel.count, 0U);
    EXPECT_NEAR(channel.deviation(), 0.0F, 0.0F);
    for (const float value : { 2.0F, 4.0F, 4.0F, 4.0F, 5.0F, 5.0F, 7.0F, 9.0F }) {
        channel.add(value);
    }
    EXPECT_EQ(channel.count, 8U);
    EXPECT_NEAR(channel.mean, 5.0F, 1.0e-6F);
    EXPECT_NEAR(channel.deviation(), 2.0F, 1.0e-6F);
    EXPECT_NEAR(channel.smallest, 2.0F, 0.0F);
    EXPECT_NEAR(channel.largest, 9.0F, 0.0F);

    // A value that is not a number (a sensor that could not be read) is left out.
    channel.add(std::nanf(""));
    channel.add(INFINITY);
    EXPECT_EQ(channel.count, 8U);
    EXPECT_NEAR(channel.mean, 5.0F, 1.0e-6F);

    // One value: no deviation, and it is the smallest and the largest.
    ChannelStatistic one;
    one.add(-3.5F);
    EXPECT_EQ(one.count, 1U);
    EXPECT_NEAR(one.mean, -3.5F, 0.0F);
    EXPECT_NEAR(one.deviation(), 0.0F, 0.0F);
    EXPECT_NEAR(one.smallest, -3.5F, 0.0F);
    EXPECT_NEAR(one.largest, -3.5F, 0.0F);
}

void test_a_long_measurement_keeps_its_digits()
{
    // Ten minutes at 100 samples per second of a pressure near 1013 hPa that moves by 0.05 hPa:
    // sums of the values and of their squares in a float would lose the movement (1013^2 x 60000
    // needs eleven digits); the running mean and the running squared differences keep it.
    ChannelStatistic channel;
    double sum = 0.0;
    double squares = 0.0;
    const std::size_t samples = 60000;
    std::uint32_t state = 12345U;
    std::vector<float> values;
    values.reserve(samples);
    for (std::size_t i = 0; i < samples; ++i) {
        state = state * 1664525U + 1013904223U;
        const float noise = (static_cast<float>(state >> 8U) / 16777216.0F - 0.5F) * 0.02F;
        const float value = 1013.25F + 0.05F * std::sin(static_cast<float>(i) * 0.05F) + noise;
        values.push_back(value);
        channel.add(value);
        sum += static_cast<double>(value);
    }
    const double mean = sum / static_cast<double>(samples);
    for (const float value : values) {
        squares += (static_cast<double>(value) - mean) * (static_cast<double>(value) - mean);
    }
    const double deviation = std::sqrt(squares / static_cast<double>(samples));
    EXPECT_EQ(channel.count, static_cast<std::uint32_t>(samples));
    EXPECT_NEAR(static_cast<double>(channel.mean), mean, 2.0e-3);
    EXPECT_TRUE(deviation > 0.03 && deviation < 0.04);
    EXPECT_NEAR(static_cast<double>(channel.deviation()), deviation, 0.02 * deviation);
}

// --- The kept windows ---------------------------------------------------------------------------

void test_rehearsal_keeps_the_newest_windows()
{
    std::array<float, 12> pool {}; // 3 classes x 2 windows x 2 inputs
    Rehearsal rehearsal;
    rehearsal.configure(Span<float>(pool.data(), pool.size()), 3U, 2U, 32U);
    EXPECT_EQ(rehearsal.keep(), 2U); // what fits, below the limit of 32
    EXPECT_TRUE(rehearsal.next(1U).empty());

    const auto window = [](float a, float b) { return std::array<float, 2> { a, b }; };
    const auto first = window(1.0F, 2.0F);
    const auto second = window(3.0F, 4.0F);
    const auto third = window(5.0F, 6.0F);
    rehearsal.store(1U, ConstSpan<float>(first.data(), first.size()));
    EXPECT_EQ(rehearsal.stored(1U), 1U);
    EXPECT_EQ(rehearsal.next(1U)[0], 1.0F);
    EXPECT_EQ(rehearsal.next(1U)[0], 1.0F); // the only one, again
    rehearsal.store(1U, ConstSpan<float>(second.data(), second.size()));
    rehearsal.store(1U, ConstSpan<float>(third.data(), third.size())); // replaces the oldest
    EXPECT_EQ(rehearsal.stored(1U), 2U);
    const float a = rehearsal.next(1U)[0];
    const float b = rehearsal.next(1U)[0];
    EXPECT_TRUE((a == 3.0F && b == 5.0F) || (a == 5.0F && b == 3.0F)); // one after the other
    EXPECT_EQ(rehearsal.stored(0U), 0U); // the other classes are untouched
    EXPECT_TRUE(rehearsal.next(2U).empty());

    // A window of another size and a class beyond the last are not kept.
    const std::array<float, 3> wrong { 1.0F, 2.0F, 3.0F };
    rehearsal.store(0U, ConstSpan<float>(wrong.data(), wrong.size()));
    rehearsal.store(3U, ConstSpan<float>(first.data(), first.size()));
    EXPECT_EQ(rehearsal.stored(0U), 0U);
    EXPECT_EQ(rehearsal.stored(3U), 0U);

    rehearsal.clear();
    EXPECT_EQ(rehearsal.stored(1U), 0U);
    EXPECT_TRUE(rehearsal.next(1U).empty());

    // Too little memory for one window of every class, or none at all: rehearsal is off.
    rehearsal.configure(Span<float>(pool.data(), 5U), 3U, 2U, 32U);
    EXPECT_EQ(rehearsal.keep(), 0U);
    rehearsal.store(0U, ConstSpan<float>(first.data(), first.size()));
    EXPECT_TRUE(rehearsal.next(0U).empty());
    rehearsal.configure(Span<float>(), 3U, 2U, 32U);
    EXPECT_EQ(rehearsal.keep(), 0U);
    // The limit, with memory to spare.
    rehearsal.configure(Span<float>(pool.data(), pool.size()), 3U, 2U, 1U);
    EXPECT_EQ(rehearsal.keep(), 1U);
}

void test_a_taught_window_brings_the_other_classes_along()
{
    std::array<float, 12> pool {};
    Rehearsal rehearsal;
    rehearsal.configure(Span<float>(pool.data(), pool.size()), 3U, 2U, 2U);
    std::vector<std::pair<std::size_t, float>> trained; // class, first input
    const auto train = [&trained](ConstSpan<float> input, std::size_t klass) {
        trained.emplace_back(klass, input[0]);
        return true;
    };
    const std::array<float, 2> rest { 1.0F, 0.0F };
    const std::array<float, 2> tilt { 2.0F, 0.0F };
    const std::array<float, 2> shake { 3.0F, 0.0F };

    // The first class: nothing is kept yet, only the window itself is trained.
    EXPECT_TRUE(teach_window(rehearsal, 3U, 0U, ConstSpan<float>(rest.data(), rest.size()), train));
    EXPECT_EQ(trained.size(), 1U);
    // The second class: its window, then a kept window of the first.
    EXPECT_TRUE(teach_window(rehearsal, 3U, 1U, ConstSpan<float>(tilt.data(), tilt.size()), train));
    EXPECT_EQ(trained.size(), 3U);
    EXPECT_TRUE(trained[1] == std::make_pair(std::size_t { 1 }, 2.0F) && trained[2] == std::make_pair(std::size_t { 0 }, 1.0F));
    // The third: its window, then one of each class taught before.
    EXPECT_TRUE(teach_window(rehearsal, 3U, 2U, ConstSpan<float>(shake.data(), shake.size()), train));
    EXPECT_EQ(trained.size(), 6U);
    EXPECT_TRUE(trained[3].first == 2U && trained[4].first == 0U && trained[5].first == 1U);

    // A training that fails stops the step, and the window is not kept.
    const auto stored_before = rehearsal.stored(2U);
    EXPECT_TRUE(!teach_window(rehearsal, 3U, 2U, ConstSpan<float>(shake.data(), shake.size()), [](ConstSpan<float>, std::size_t) { return false; }));
    EXPECT_EQ(rehearsal.stored(2U), stored_before);

    // Without rehearsal a taught window is trained alone.
    rehearsal.configure(Span<float>(), 3U, 2U, 2U);
    trained.clear();
    EXPECT_TRUE(teach_window(rehearsal, 3U, 0U, ConstSpan<float>(rest.data(), rest.size()), train));
    EXPECT_TRUE(teach_window(rehearsal, 3U, 1U, ConstSpan<float>(tilt.data(), tilt.size()), train));
    EXPECT_EQ(trained.size(), 2U);
}

#if EDGEIST_ENABLE_TRAINING
// --- The movements of a board in a hand ---------------------------------------------------------

constexpr std::size_t kChannels = 8; // CodeCell C6: acceleration x, y, z, rotation x, y, z, light, proximity
constexpr std::array<float, kChannels> kScale { 9.81F, 9.81F, 9.81F, 2.0F, 2.0F, 2.0F, 500.0F, 1000.0F }; // boards/codecell-c6/board/sensors.c
constexpr std::size_t kRate = 25; // EDGEIST_BOARD_SENSOR_RATE_HZ
constexpr std::size_t kClasses = 3;
constexpr std::uint32_t kBatch = 5; // EDGEIST_BOARD_BATCH_SIZE
constexpr double kPi = 3.14159265358979323846;

enum class Movement : std::uint8_t { Rest = 0,
    Tilt = 1,
    Shake = 2 };

// A generator with the same numbers on every platform (xorshift64*); normal() adds up twelve
// uniform numbers.
class Random {
public:
    explicit Random(std::uint64_t seed)
        : state_(seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL)
    {
    }
    auto uniform() -> double
    {
        state_ ^= state_ >> 12U;
        state_ ^= state_ << 25U;
        state_ ^= state_ >> 27U;
        return static_cast<double>((state_ * 0x2545F4914F6CDD1DULL) >> 11U) / 9007199254740992.0;
    }
    auto uniform(double low, double high) -> double { return low + (high - low) * uniform(); }
    auto normal(double deviation) -> double
    {
        double sum = -6.0;
        for (int i = 0; i < 12; ++i) {
            sum += uniform();
        }
        return sum * deviation;
    }

private:
    std::uint64_t state_;
};

// One person's three movements: how they tilt and shake stays the same during a session; the
// noise and the phases are new with every repetition.
class Hand {
public:
    explicit Hand(std::uint64_t seed)
        : random_(seed)
    {
        tilt_axis_ = random_.uniform() < 0.5 ? 0U : 1U;
        tilt_sign_ = random_.uniform() < 0.5 ? -1.0 : 1.0;
        tilt_period_ = random_.uniform(2.0, 4.0);
        shake_hz_ = random_.uniform(3.0, 5.5);
        shake_amplitude_ = { random_.uniform(8.0, 20.0), random_.uniform(4.0, 15.0), random_.uniform(3.0, 10.0) };
        shake_rotation_ = random_.uniform(1.5, 4.0);
        begin(Movement::Rest);
    }

    // Starts a movement (again): new phases, a slightly different pace.
    auto begin(Movement movement) -> void
    {
        movement_ = movement;
        time_ = 0.0;
        for (auto& phase : phase_) {
            phase = random_.uniform(0.0, 2.0 * kPi);
        }
        pace_ = random_.uniform(0.9, 1.1);
        for (auto& strength : strength_) {
            strength = random_.uniform(0.7, 1.3);
        }
    }

    // The next sample, 1 / kRate s after the one before.
    auto sample(std::array<float, kChannels>& values) -> void
    {
        std::array<double, kChannels> v {};
        switch (movement_) {
        case Movement::Rest: // lying on the desk: gravity on z, a lit room, nothing near
            v = { 1.19 + random_.normal(0.02), -0.23 + random_.normal(0.02), 9.46 + random_.normal(0.02), random_.normal(0.02), random_.normal(0.02),
                random_.normal(0.02), 464.0 + random_.normal(1.0), 1.0 + std::floor(random_.uniform(0.0, 3.0)) };
            break;
        case Movement::Tilt: { // held on its edge, rocking slowly between 40 and 90 degrees
            const double angle = (65.0 + 25.0 * std::sin(2.0 * kPi * time_ / tilt_period_ + phase_[0])) * kPi / 180.0;
            v[tilt_axis_] = tilt_sign_ * 9.5 * std::sin(angle) + random_.normal(0.3);
            v[1U - tilt_axis_] = random_.normal(0.8);
            v[2] = 9.5 * std::cos(angle) + random_.normal(0.3);
            for (std::size_t c = 3; c < 6; ++c) {
                v[c] = random_.normal(0.25);
            }
            v[6] = std::max(5.0, 300.0 + 100.0 * std::sin(2.0 * kPi * time_ / 5.0 + phase_[1]) + random_.normal(20.0));
            v[7] = std::max(1.0, 20.0 + random_.normal(15.0));
            break;
        }
        case Movement::Shake: { // held flat and shaken: the mean of lying still, large swings
            const double hz = shake_hz_ * pace_;
            for (std::size_t c = 0; c < 3; ++c) {
                v[c] = shake_amplitude_[c] * strength_[c] * std::sin(2.0 * kPi * hz * time_ + phase_[c]) + random_.normal(1.5);
            }
            v[0] += 1.0;
            v[2] += 9.0;
            for (std::size_t c = 3; c < 6; ++c) {
                v[c] = shake_rotation_ * std::sin(2.0 * kPi * hz * time_ + phase_[c]) + random_.normal(0.4);
            }
            v[6] = std::max(5.0, 350.0 + random_.normal(60.0));
            v[7] = std::max(1.0, 20.0 + random_.normal(15.0));
            break;
        }
        }
        for (std::size_t c = 0; c < kChannels; ++c) {
            values[c] = static_cast<float>(v[c]);
        }
        time_ += 1.0 / static_cast<double>(kRate);
    }

private:
    Random random_;
    Movement movement_ { Movement::Rest };
    double time_ { 0.0 };
    std::size_t tilt_axis_ { 0 };
    double tilt_sign_ { 1.0 };
    double tilt_period_ { 3.0 };
    double shake_hz_ { 4.0 };
    std::array<double, 3> shake_amplitude_ {};
    double shake_rotation_ { 2.0 };
    std::array<double, 6> phase_ {};
    std::array<double, 3> strength_ {};
    double pace_ { 1.0 };
};

// --- The application's sampling and teaching, without a board -----------------------------------

struct Setup {
    SensorInput input { SensorInput::Statistics };
    const char* model { "examples/gestures/codecell_c6" };
    std::size_t steps { 25 }; // EDGEIST_BOARD_SENSOR_WINDOW; with samples as input: model inputs / channels
    bool rehearsal { true };
    float learning_rate { 0.2F }; // examples/gestures/prepare.py
};

auto load_bytes(const std::string& path) -> std::vector<std::byte>
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::vector<std::byte> bytes;
    if (!file) {
        fail("file can be read", __FILE__, __LINE__, path);
        return bytes;
    }
    bytes.resize(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

// What app_sensors.cpp does with a sample: the ring, a window every steps / 2 samples, the
// prediction, and with a label the training (micro batches of kBatch samples, SGD).
class Application {
public:
    explicit Application(const Setup& setup)
        : setup_(setup)
        , model_(load_bytes(std::string(EDGEIST_SOURCE_DIR) + "/" + setup.model + "/model.hex"))
        , weights_(load_bytes(std::string(EDGEIST_SOURCE_DIR) + "/" + setup.model + "/model_trainable.hex"))
        , scratch_(256U * 1024U)
        , arena_(ByteSpan(scratch_.data(), scratch_.size()))
        , storage_(ByteSpan(weights_.data(), weights_.size()))
        , inputs_(sensor_input_size(setup.input, setup.steps, kChannels))
        , ring_(setup.steps * kChannels)
        , window_(inputs_)
        , pool_(setup.rehearsal ? 32768U / sizeof(float) : 0U) // EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES
    {
        edgeist::TrainingConfig config;
        config.mode = edgeist::RuntimeMode::FullTraining;
        config.optimizer = edgeist::OptimizerKind::Sgd;
        config.loss = edgeist::LossKind::CrossEntropy;
        config.learning_rate = setup.learning_rate;
        EXPECT_OK(runtime_.init(edgeist::ModelView { ConstByteSpan(model_.data(), model_.size()), ConstByteSpan(weights_.data(), weights_.size()) }, storage_,
            arena_, config));
        rehearsal_.configure(Span<float>(pool_.data(), pool_.size()), kClasses, inputs_, 32U);
    }

    [[nodiscard]] auto rehearsal() const -> const Rehearsal& { return rehearsal_; }

    // `label <k>` (or -1: `label off`): the open micro batch is closed first.
    auto label(int klass) -> void
    {
        apply();
        label_ = klass;
    }

    // One sample of all channels. Returns the predicted class when this sample completed a window, else -1.
    auto sample(const std::array<float, kChannels>& values) -> int
    {
        std::copy(values.begin(), values.end(), ring_.begin() + static_cast<std::ptrdiff_t>(head_ * kChannels));
        head_ = (head_ + 1U) % setup_.steps;
        filled_ = std::min(filled_ + 1U, setup_.steps);
        ++samples_;
        if (filled_ != setup_.steps || samples_ % (setup_.steps / 2U) != 0U) {
            return -1;
        }
        fill_sensor_input(setup_.input, ConstSpan<float>(ring_.data(), ring_.size()), head_, setup_.steps, kChannels,
            ConstSpan<float>(kScale.data(), kScale.size()), Span<float>(window_.data(), window_.size()));
        std::array<float, kClasses> scores {};
        EXPECT_OK(runtime_.inference(ConstSpan<float>(window_.data(), window_.size()), Span<float>(scores.data(), scores.size())));
        const int best = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        if (label_ >= 0) {
            (void)teach_window(rehearsal_, kClasses, static_cast<std::size_t>(label_), ConstSpan<float>(window_.data(), window_.size()),
                [this](ConstSpan<float> input, std::size_t klass) { return train(input, klass); });
        }
        return best;
    }

private:
    auto train(ConstSpan<float> input, std::size_t klass) -> bool
    {
        std::array<float, kClasses> target {};
        target[klass] = 1.0F;
        if (batch_ == 0U) {
            EXPECT_OK(runtime_.begin_micro_batch());
        }
        float loss = 0.0F;
        EXPECT_OK(runtime_.train_sample(input, ConstSpan<float>(target.data(), target.size()), &loss));
        EXPECT_TRUE(std::isfinite(loss));
        if (++batch_ >= kBatch) {
            apply();
        }
        return true;
    }

    auto apply() -> void
    {
        if (batch_ > 0U) {
            EXPECT_OK(runtime_.apply_updates(batch_));
            batch_ = 0;
        }
    }

    Setup setup_;
    std::vector<std::byte> model_;
    std::vector<std::byte> weights_;
    std::vector<std::byte> scratch_;
    edgeist::ScratchArena arena_;
    edgeist::SramStorage storage_;
    edgeist::ModelRuntime runtime_;
    std::size_t inputs_;
    std::vector<float> ring_;
    std::vector<float> window_;
    std::vector<float> pool_;
    Rehearsal rehearsal_;
    std::size_t head_ { 0 };
    std::size_t filled_ { 0 };
    std::size_t samples_ { 0 };
    int label_ { -1 };
    std::uint32_t batch_ { 0 };
};

struct Recognised {
    std::array<double, kClasses> share {}; // of the windows of each movement that got its class
    [[nodiscard]] auto worst() const -> double { return *std::min_element(share.begin(), share.end()); }
};

// One session: every movement for `teach_seconds` with its label, in the order rest, tilt, shake,
// then every movement again for 20 s without a label. A window counts once all of its samples are
// of the movement (the first two after a change are mixed).
auto session(const Setup& setup, std::uint64_t seed, double teach_seconds = 15.0) -> Recognised
{
    Application application(setup);
    Hand hand(seed);
    std::array<float, kChannels> values {};
    const std::array<Movement, kClasses> movements { Movement::Rest, Movement::Tilt, Movement::Shake };
    for (const Movement movement : movements) {
        hand.begin(movement);
        application.label(static_cast<int>(movement));
        for (std::size_t i = 0; i < static_cast<std::size_t>(teach_seconds * static_cast<double>(kRate)); ++i) {
            hand.sample(values);
            (void)application.sample(values);
        }
    }
    application.label(-1);
    Recognised result;
    for (const Movement movement : movements) {
        hand.begin(movement);
        std::size_t windows = 0;
        std::size_t right = 0;
        std::size_t since_change = 0;
        for (std::size_t i = 0; i < 20U * kRate; ++i) {
            hand.sample(values);
            const int predicted = application.sample(values);
            ++since_change;
            if (predicted < 0 || since_change < 2U * setup.steps) {
                continue;
            }
            ++windows;
            right += predicted == static_cast<int>(movement) ? 1U : 0U;
        }
        result.share[static_cast<std::size_t>(movement)] = windows > 0U ? static_cast<double>(right) / static_cast<double>(windows) : 0.0;
    }
    return result;
}

constexpr std::uint64_t kSessions = 20;

void test_three_movements_are_learned_one_after_the_other()
{
    // The showcase of examples/gestures: statistics as input, rehearsal on.
    for (std::uint64_t seed = 1; seed <= kSessions; ++seed) {
        const auto recognised = session(Setup {}, seed);
        if (recognised.worst() < 0.9) {
            fail("every movement is recognised in 90 % of its windows", __FILE__, __LINE__,
                "session " + std::to_string(seed) + ": rest " + std::to_string(recognised.share[0]) + ", tilt " + std::to_string(recognised.share[1])
                    + ", shake " + std::to_string(recognised.share[2]));
        }
    }
}

void test_without_rehearsal_the_first_class_is_lost()
{
    Setup setup;
    setup.rehearsal = false;
    double rest = 0.0;
    double shake = 0.0;
    for (std::uint64_t seed = 1; seed <= kSessions; ++seed) {
        const auto recognised = session(setup, seed);
        rest += recognised.share[0] / static_cast<double>(kSessions);
        shake += recognised.share[2] / static_cast<double>(kSessions);
    }
    // Taught last, shaking is known; lying still, taught first, is taken for something else.
    EXPECT_TRUE(shake > 0.9);
    EXPECT_TRUE(rest < 0.5);
}

void test_samples_as_input_do_not_learn_shaking_in_this_time()
{
    // The model of examples/sensors: the 200 values of a window as they are.
    Setup setup;
    setup.input = SensorInput::Samples;
    setup.model = "examples/sensors";
    setup.learning_rate = 0.05F;
    double rest = 0.0;
    double tilt = 0.0;
    double shake = 0.0;
    for (std::uint64_t seed = 1; seed <= kSessions; ++seed) {
        const auto recognised = session(setup, seed);
        rest += recognised.share[0] / static_cast<double>(kSessions);
        tilt += recognised.share[1] / static_cast<double>(kSessions);
        shake += recognised.share[2] / static_cast<double>(kSessions);
    }
    // How the board lies is in the mean of the samples: learned. Shaking is not.
    EXPECT_TRUE(rest > 0.9);
    EXPECT_TRUE(tilt > 0.9);
    EXPECT_TRUE(shake < 0.7);
}
#endif // EDGEIST_ENABLE_TRAINING

} // namespace

auto main() -> int
{
    RUN_TEST(test_samples_are_in_time_order);
    RUN_TEST(test_statistics_of_a_window);
    RUN_TEST(test_a_channel_of_a_measurement);
    RUN_TEST(test_a_long_measurement_keeps_its_digits);
    RUN_TEST(test_rehearsal_keeps_the_newest_windows);
    RUN_TEST(test_a_taught_window_brings_the_other_classes_along);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_three_movements_are_learned_one_after_the_other);
    RUN_TEST(test_without_rehearsal_the_first_class_is_lost);
    RUN_TEST(test_samples_as_input_do_not_learn_shaking_in_this_time);
#endif
    return finish("sensor teaching");
}
