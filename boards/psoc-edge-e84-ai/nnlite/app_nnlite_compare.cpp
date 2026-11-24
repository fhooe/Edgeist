// PSOC Edge E84 AI Kit: software against NNLite, the neural processing unit of the chip, on the
// int8 model of a train_compare case. Selected with
//
//   -DEDGEIST_BOARD_APP=train_compare -DEDGEIST_BOARD_CASE_DIR=<an int8 case> -DEDGEIST_BOARD_NNLITE_COMPARE=ON
//
// (boards/psoc-edge-e84-ai/CMakeLists.txt puts this file in the place of the train_compare
// application; README.md, "NNLite"). The case is the one of examples/train_compare: its model,
// its initial weights and the 8-bit evaluation samples of its data set, from the flash. Nothing is
// trained and nothing is compared with the PC here: the firmware compares the two ways of
// computing the same inference on the board itself.
//
//   1. Software: every evaluation sample with the kernels of the runtime (the default,
//      AccelerationPolicy::SoftwareOnly). Time per sample; the outputs are kept.
//   2. NNLite: the same samples with AccelerationPolicy::PreferHardware. Time per sample; how many
//      layers ran in the NPU; the model outputs beside those of step 1.
//   3. Layer by layer: the same samples once more with an accelerator that lets the NPU compute a
//      layer and then computes the same layer, from the same input, with the software kernel. This
//      is the comparison with a tolerance: every output element of every layer must be within one
//      quantisation step. (The model outputs of step 2 can differ by more: every layer adds its
//      rounding to what the layers in front of it left.) The time of both per layer.
//   4. Random layers: 6000 Linear layers and convolutions of many shapes that the model does not
//      have (1 to 12 filters, kernels of 1 to 5, strides, paddings, depthwise convolutions whose
//      channels do not fill the NPU's stripes of four, every zero point, the three clamps), each
//      computed by the NPU, by the software kernel and by the model of the NPU's arithmetic
//      (nnlite::reference_compute()). Within one step of the software, again, and no element may
//      differ from the model of the arithmetic: the NPU computes what the backend believes it
//      computes. (This step found that the bias must not lie behind the weights in the workspace:
//      doc/hardware_acceleration.md, section 3.5.)
//
// The result is on the console; the lines that start with "@nnlite " are the ones a script reads,
// and the last of them says PASS or FAIL. Numbers are printed as integers (newlib-nano prints no
// float): times in microseconds, differences in quantisation steps. npu_crc is the CRC-32
// (edgeist::crc32) of everything the NPU computed for a layer over all samples, in the layout of
// the runtime: the same number from nnlite::reference_compute() on a PC says that the NPU computed
// exactly what the model of its arithmetic computes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include "board_platform.hpp" // edgeist::board::CycleTimer
#include "edgeist/edgeist.hpp"
#include "edgeist/platform/psoc_edge/nnlite_accelerator.hpp"
#include "train_compare/case_files.hpp"

#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"

#ifndef EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES
#define EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES 262144
#endif

extern "C" {
// assets.S: the files of the case
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_samples_start[];
extern const std::uint8_t edgeist_samples_end[];
}

namespace {

using edgeist::AccelerationPolicy;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::Status;
using edgeist::board::CycleTimer;
using edgeist::platform::psoc_edge::NnliteAccelerator;
namespace nnlite = edgeist::platform::psoc_edge::nnlite;
namespace tc = edgeist::train_compare;

constexpr std::size_t kMaxSamples = 256; // evaluation samples that are compared
constexpr std::size_t kMaxOutputs = 64; // model outputs (classes)
constexpr std::size_t kMaxLayers = 64; // Linear and Conv2d layers of the model
constexpr std::size_t kScratchBytes = 262144; // one layer output, for the software kernel of step 3

// All working memory: static, in the SoCMEM (the linker script puts .bss there), which is what the
// workspace of the NPU needs: NNLite reaches it as a bus master, and not the stack in the DTCM.
alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena;
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights;
alignas(32) std::array<std::byte, EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES> g_npu_workspace;
alignas(16) std::array<std::byte, kScratchBytes> g_scratch;
std::array<float, kMaxSamples * kMaxOutputs> g_software_outputs;

[[nodiscard]] auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> ConstByteSpan
{
    return ConstByteSpan(reinterpret_cast<const std::byte*>(first), static_cast<std::size_t>(last - first));
}

auto print_failure(const char* what, Status status) noexcept -> void
{
    const auto code = edgeist::to_string(status.code);
    std::printf("%s: %.*s: %.*s\r\n@nnlite result FAIL\r\nEdgeist: stopped\r\n", what, static_cast<int>(code.size()), code.data(),
        static_cast<int>(status.message.size()), status.message.data());
    board_led(BOARD_LED_ERROR, 1);
}

// What step 3 learns about one layer, over all samples.
struct LayerRecord {
    bool conv { false };
    bool depthwise { false };
    std::uint32_t kernel { 1 };
    std::uint32_t channels_in { 0 }; // Linear: inputs
    std::uint32_t channels_out { 0 }; // Linear: outputs
    std::uint32_t output_plane { 1 }; // Conv2d: output height times width
    std::uint32_t elements { 0 }; // output elements compared
    std::uint32_t different { 0 }; // of them, not equal
    std::uint32_t largest { 0 }; // largest difference, in steps
    std::uint32_t npu_crc { 0 }; // CRC-32 of everything the NPU computed for the layer, sample after sample
    std::uint64_t npu_micros { 0 };
    std::uint64_t software_micros { 0 };
};

// The accelerator of step 3: NNLite computes the layer into the tensor of the runtime, the
// software kernel computes it again into a scratch buffer, from the same input.
class CheckedNnlite final : public edgeist::InferenceAccelerator {
public:
    explicit CheckedNnlite(NnliteAccelerator& npu) noexcept
        : npu_(npu)
    {
    }

    auto begin_sample() noexcept -> void { call_ = 0; }
    [[nodiscard]] auto layers() const noexcept -> std::size_t { return layers_; }
    [[nodiscard]] auto record(std::size_t index) const noexcept -> const LayerRecord& { return records_[index]; }
    [[nodiscard]] auto scratch_too_small() const noexcept -> bool { return scratch_too_small_; }

    [[nodiscard]] auto is_available() const noexcept -> bool override { return npu_.is_available(); }
    [[nodiscard]] auto supports_linear(const edgeist::LinearOperation& operation) const noexcept -> bool override { return npu_.supports_linear(operation); }
    [[nodiscard]] auto supports_conv2d(const edgeist::Conv2dOperation& operation) const noexcept -> bool override { return npu_.supports_conv2d(operation); }

    [[nodiscard]] auto linear(const edgeist::LinearOperation& operation) noexcept -> Status override
    {
        LayerRecord* const record = next_record();
        if (record != nullptr) {
            record->channels_in = operation.input_size;
            record->channels_out = operation.output_size;
        }
        return checked(operation, operation.output_size, record, [this](const edgeist::LinearOperation& op) noexcept { return npu_.linear(op); });
    }

    [[nodiscard]] auto conv2d(const edgeist::Conv2dOperation& operation) noexcept -> Status override
    {
        LayerRecord* const record = next_record();
        const auto& p = operation.params;
        if (record != nullptr) {
            record->conv = true;
            record->depthwise = p.groups > 1U;
            record->kernel = p.kernel_h;
            record->channels_in = p.channels_in;
            record->channels_out = p.channels_out;
            record->output_plane = p.output_h * p.output_w;
        }
        return checked(operation, static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w, record,
            [this](const edgeist::Conv2dOperation& op) noexcept { return npu_.conv2d(op); });
    }

private:
    [[nodiscard]] auto next_record() noexcept -> LayerRecord*
    {
        if (call_ >= records_.size()) {
            return nullptr;
        }
        layers_ = std::max(layers_, call_ + 1U);
        return &records_[call_++];
    }

    template <typename Operation, typename Npu>
    [[nodiscard]] auto checked(const Operation& operation, std::size_t elements, LayerRecord* record, Npu&& npu) noexcept -> Status
    {
        CycleTimer timer;
        timer.start();
        const Status status = npu(operation);
        const std::uint64_t npu_micros = timer.elapsed_us();
        if (!status.ok() || record == nullptr) {
            return status;
        }
        if (elements > g_scratch.size()) {
            scratch_too_small_ = true;
            return status;
        }
        // The same layer in software, from the same input, beside the output of the NPU.
        Operation software = operation;
        software.output.bytes = ByteSpan(g_scratch.data(), elements);
        timer.start();
        const Status computed = edgeist::compute_in_software(software);
        record->software_micros += timer.elapsed_us();
        record->npu_micros += npu_micros;
        if (!computed.ok()) {
            return computed;
        }
        const auto* from_npu = reinterpret_cast<const std::int8_t*>(operation.output.bytes.data());
        const auto* from_software = reinterpret_cast<const std::int8_t*>(g_scratch.data());
        for (std::size_t i = 0; i < elements; ++i) {
            const int difference = static_cast<int>(from_npu[i]) - static_cast<int>(from_software[i]);
            const auto steps = static_cast<std::uint32_t>(difference < 0 ? -difference : difference);
            record->different += steps != 0U ? 1U : 0U;
            record->largest = std::max(record->largest, steps);
        }
        record->elements += static_cast<std::uint32_t>(elements);
        record->npu_crc = edgeist::crc32(ConstByteSpan(operation.output.bytes.data(), elements), record->npu_crc);
        return status;
    }

    NnliteAccelerator& npu_;
    std::array<LayerRecord, kMaxLayers> records_ {};
    std::size_t layers_ { 0 };
    std::size_t call_ { 0 };
    bool scratch_too_small_ { false };
};

// One pass over the evaluation samples with a runtime of the given configuration. `outputs`
// receives the model outputs, sample after sample; `micros` the time spent in inference_u8().
struct Pass {
    std::uint64_t micros { 0 };
    std::uint32_t correct { 0 };
    edgeist::RuntimeStats stats {};
};

[[nodiscard]] auto run_pass(const edgeist::ModelView& view, const tc::DatasetView& dataset, const edgeist::TrainingConfig& config, std::size_t samples,
    std::size_t outputs_per_sample, Span<float> outputs, Pass& pass, CheckedNnlite* checked = nullptr) noexcept -> Status
{
    static edgeist::ModelRuntime runtime; // its tables are allocated once per pass, at init
    static edgeist::ScratchArena arena { ByteSpan(g_arena.data(), g_arena.size()) };
    static edgeist::SramStorage storage { ByteSpan(g_weights.data(), g_weights.size()) };
    EDGEIST_RETURN_IF_ERROR(runtime.init(view, storage, arena, config));
    CycleTimer timer;
    pass = Pass {};
    for (std::size_t sample = 0; sample < samples; ++sample) {
        ConstSpan<std::uint8_t> pixels;
        std::uint32_t label = 0;
        EDGEIST_RETURN_IF_ERROR(dataset.pixels(tc::Split::Eval, static_cast<std::uint32_t>(sample), pixels, label));
        const Span<float> output = outputs.subspan(sample * outputs_per_sample, outputs_per_sample);
        if (checked != nullptr) {
            checked->begin_sample();
        }
        timer.start();
        const Status status = runtime.inference_u8(pixels, output);
        pass.micros += timer.elapsed_us();
        EDGEIST_RETURN_IF_ERROR(status);
        const auto best = static_cast<std::uint32_t>(std::max_element(output.begin(), output.end()) - output.begin());
        pass.correct += best == label ? 1U : 0U;
        edgeist_net_poll(); // the board keeps answering
    }
    pass.stats = runtime.stats();
    return Status::success();
}

// --- Step 4: random layers ------------------------------------------------------------------------------

constexpr std::size_t kRandomElements = 4096; // elements of a tensor of a random layer, at most
constexpr std::size_t kRandomWeights = 8192;
constexpr std::size_t kRandomChannels = 64;
constexpr std::size_t kRandomRounds = 6000;

std::array<std::int8_t, kRandomElements> g_random_input;
std::array<std::int8_t, kRandomWeights> g_random_weights;
std::array<float, kRandomChannels> g_random_bias;
std::array<float, kRandomChannels> g_random_scales;
std::array<std::int8_t, kRandomElements> g_random_npu; // the output of the NPU
std::array<std::int8_t, kRandomElements> g_random_software; // of the software kernel
std::array<std::int8_t, kRandomElements> g_random_model; // of the model of the NPU's arithmetic
alignas(32) std::array<std::byte, 32768> g_random_staged; // the staged buffers of that model

// xorshift64*: the same layers on every run.
class Random {
public:
    [[nodiscard]] auto next() noexcept -> std::uint64_t
    {
        state_ ^= state_ >> 12U;
        state_ ^= state_ << 25U;
        state_ ^= state_ >> 27U;
        return state_ * 0x2545F4914F6CDD1DULL;
    }
    // Uniform in [low, high].
    [[nodiscard]] auto range(std::uint32_t low, std::uint32_t high) noexcept -> std::uint32_t
    {
        return low + static_cast<std::uint32_t>((next() >> 33U) % (static_cast<std::uint64_t>(high) - low + 1U));
    }
    [[nodiscard]] auto real(float low, float high) noexcept -> float
    {
        return low + (high - low) * static_cast<float>(range(0U, 1000000U)) / 1000000.0F;
    }

private:
    std::uint64_t state_ { 0x9E3779B97F4A7C15ULL };
};

struct RandomTotals {
    std::uint32_t linear { 0 };
    std::uint32_t conv { 0 };
    std::uint32_t depthwise { 0 };
    std::uint32_t refused { 0 }; // layers the NPU did not take
    std::uint32_t failed { 0 }; // calls that returned an error
    std::uint32_t elements { 0 };
    std::uint32_t different { 0 }; // from the software kernel
    std::uint32_t largest { 0 }; // in steps
    std::uint32_t off_model { 0 }; // elements that differ from the model of the NPU's arithmetic
    std::uint32_t reported { 0 }; // layers named on the console
};

// The parts of a random layer that both kinds share: values, scales, zero points, the clamp.
struct RandomQuantisation {
    float input_scale { 0.0F };
    std::int32_t input_zero_point { 0 };
    float output_scale { 0.0F };
    std::int32_t output_zero_point { 0 };
    edgeist::ActivationKind activation { edgeist::ActivationKind::None };
    std::size_t scales { 0 }; // 0, 1 or one per output channel
};

[[nodiscard]] auto random_quantisation(Random& random, std::size_t input_elements, std::size_t weight_elements, std::size_t channels, std::size_t taps) noexcept
    -> RandomQuantisation
{
    for (std::size_t i = 0; i < input_elements; ++i) {
        g_random_input[i] = static_cast<std::int8_t>(static_cast<int>(random.range(0U, 255U)) - 128);
    }
    for (std::size_t i = 0; i < weight_elements; ++i) {
        g_random_weights[i] = static_cast<std::int8_t>(static_cast<int>(random.range(0U, 255U)) - 128);
    }
    RandomQuantisation q;
    q.input_scale = random.real(0.004F, 0.05F);
    q.input_zero_point = static_cast<std::int32_t>(random.range(0U, 255U)) - 128;
    const std::uint32_t kind = random.range(0U, 2U);
    q.scales = kind == 0U ? 0U : (kind == 1U ? 1U : channels);
    for (std::size_t c = 0; c < channels; ++c) {
        g_random_scales[c] = random.real(0.002F, 0.02F);
    }
    static constexpr std::array<edgeist::ActivationKind, 3> clamps { edgeist::ActivationKind::None, edgeist::ActivationKind::ReLU,
        edgeist::ActivationKind::ReLU6 };
    q.activation = clamps[random.range(0U, 2U)];
    // An output scale that spreads the sums over the int8 range, as a calibration would choose it.
    const float spread = 74.0F * 74.0F * std::sqrt(static_cast<float>(taps)) * q.input_scale * 0.011F;
    q.output_scale = q.activation == edgeist::ActivationKind::ReLU6 ? 6.0F / random.real(200.0F, 320.0F) : spread / random.real(30.0F, 90.0F);
    q.output_zero_point = q.activation == edgeist::ActivationKind::None ? static_cast<std::int32_t>(random.range(0U, 255U)) - 128 : -128;
    for (std::size_t c = 0; c < channels; ++c) {
        g_random_bias[c] = random.real(-1.0F, 1.0F) * spread;
    }
    return q;
}

template <typename Buffer>
[[nodiscard]] auto int8_tensor(const Buffer& buffer, std::size_t elements, float scale, std::int32_t zero_point) noexcept -> edgeist::ConstTypedTensorView
{
    return { ConstByteSpan(reinterpret_cast<const std::byte*>(buffer.data()), elements), edgeist::NumericDataType::Int8, elements, scale, zero_point };
}

template <typename Buffer>
[[nodiscard]] auto int8_output(Buffer& buffer, std::size_t elements, const RandomQuantisation& q) noexcept -> edgeist::MutableTypedTensorView
{
    return { ByteSpan(reinterpret_cast<std::byte*>(buffer.data()), elements), edgeist::NumericDataType::Int8, elements, q.output_scale, q.output_zero_point };
}

// One random layer three ways: the NPU, the software kernel, the model of the NPU's arithmetic.
// `plan` is nnlite::plan_linear or plan_conv2d, `npu` the call of the accelerator.
template <typename Operation, typename Plan, typename Npu>
auto check_random_layer(Operation operation, std::size_t elements, const RandomQuantisation& q, Plan&& plan, Npu&& npu, RandomTotals& totals) noexcept -> void
{
    operation.output = int8_output(g_random_npu, elements, q);
    std::fill(g_random_npu.begin(), g_random_npu.begin() + static_cast<std::ptrdiff_t>(elements), static_cast<std::int8_t>(99));
    const auto computed = npu(operation);
    if (!computed.first) {
        ++totals.refused;
        return;
    }
    if (!computed.second.ok()) {
        ++totals.failed;
        return;
    }
    Operation software = operation;
    software.output = int8_output(g_random_software, elements, q);
    Operation model = operation;
    model.output = int8_output(g_random_model, elements, q);
    nnlite::LayerPlan layer;
    if (!edgeist::compute_in_software(software).ok() || plan(model, layer) != nnlite::Refusal::None || nnlite::regions_of(layer).total > g_random_staged.size()) {
        ++totals.failed;
        return;
    }
    const auto regions = nnlite::regions_of(layer);
    std::byte* const base = g_random_staged.data();
    nnlite::stage_input(model, layer, reinterpret_cast<std::int8_t*>(base + regions.input));
    nnlite::stage_weights(model, layer, reinterpret_cast<std::int8_t*>(base + regions.weights));
    if (!nnlite::stage_parameters(model, layer, reinterpret_cast<std::int32_t*>(base + regions.bias), reinterpret_cast<float*>(base + regions.multipliers))) {
        ++totals.failed;
        return;
    }
    nnlite::reference_compute(layer, reinterpret_cast<const std::int8_t*>(base + regions.input), reinterpret_cast<const std::int8_t*>(base + regions.weights),
        reinterpret_cast<const std::int32_t*>(base + regions.bias), reinterpret_cast<const float*>(base + regions.multipliers),
        reinterpret_cast<std::int8_t*>(base + regions.output));
    nnlite::store_output(model, layer, reinterpret_cast<const std::int8_t*>(base + regions.output));
    std::uint32_t layer_largest = 0;
    std::uint32_t layer_off_model = 0;
    std::size_t first_off = elements;
    for (std::size_t i = 0; i < elements; ++i) {
        const int difference = static_cast<int>(g_random_npu[i]) - static_cast<int>(g_random_software[i]);
        const auto steps = static_cast<std::uint32_t>(difference < 0 ? -difference : difference);
        totals.different += steps != 0U ? 1U : 0U;
        layer_largest = std::max(layer_largest, steps);
        if (g_random_npu[i] != g_random_model[i]) {
            ++layer_off_model;
            first_off = std::min(first_off, i);
        }
    }
    totals.largest = std::max(totals.largest, layer_largest);
    totals.off_model += layer_off_model;
    totals.elements += static_cast<std::uint32_t>(elements);
    // A layer that the NPU did not compute as the model of its arithmetic says, or more than one
    // step away from the software: which one, for the log (the first ones).
    if ((layer_largest > 1U || layer_off_model != 0U) && totals.reported < 40U) {
        ++totals.reported;
        std::printf("random layer %lu: %s in=%lux%lux%lu kernel=%lux%lu pad=%lu,%lu stride=%lu,%lu out=%lux%lux%lu zp_in=%ld zp_out=%ld clip=%d..%d: largest %lu "
                    "steps, %lu of %lu elements differ from the model, first at %lu (npu %d model %d software %d)\r\n",
            static_cast<unsigned long>(totals.linear + totals.conv + totals.depthwise),
            layer.fetch == nnlite::Fetch::DepthwiseStriped ? "depthwise" : (layer.stride_width == 0U ? "linear" : "conv2d"),
            static_cast<unsigned long>(layer.input_channels), static_cast<unsigned long>(layer.input_height), static_cast<unsigned long>(layer.input_width),
            static_cast<unsigned long>(layer.filter_height), static_cast<unsigned long>(layer.filter_width), static_cast<unsigned long>(layer.pad_height),
            static_cast<unsigned long>(layer.pad_width), static_cast<unsigned long>(layer.stride_height), static_cast<unsigned long>(layer.stride_width),
            static_cast<unsigned long>(layer.channels_out), static_cast<unsigned long>(layer.output_height), static_cast<unsigned long>(layer.output_width),
            static_cast<long>(-layer.input_offset), static_cast<long>(layer.output_offset), static_cast<int>(layer.clip_min), static_cast<int>(layer.clip_max),
            static_cast<unsigned long>(layer_largest), static_cast<unsigned long>(layer_off_model), static_cast<unsigned long>(elements),
            static_cast<unsigned long>(first_off), first_off < elements ? static_cast<int>(g_random_npu[first_off]) : 0,
            first_off < elements ? static_cast<int>(g_random_model[first_off]) : 0, first_off < elements ? static_cast<int>(g_random_software[first_off]) : 0);
    }
}

auto run_random_layers(NnliteAccelerator& npu, RandomTotals& totals) noexcept -> void
{
    Random random;
    for (std::size_t round = 0; round < kRandomRounds; ++round) {
        const std::uint32_t kind = random.range(0U, 3U); // 0: Linear, 1 and 2: one group, 3: depthwise
        if (kind == 0U) {
            const std::uint32_t inputs = random.range(1U, 300U);
            const std::uint32_t outputs = random.range(1U, 24U);
            const auto q = random_quantisation(random, inputs, static_cast<std::size_t>(inputs) * outputs, outputs, inputs);
            edgeist::LinearOperation operation { int8_tensor(g_random_input, inputs, q.input_scale, q.input_zero_point),
                int8_tensor(g_random_weights, static_cast<std::size_t>(inputs) * outputs, 1.0F / 64.0F, 0),
                { ConstByteSpan(reinterpret_cast<const std::byte*>(g_random_bias.data()), outputs * sizeof(float)), edgeist::NumericDataType::Float32, outputs,
                    1.0F, 0 },
                {}, inputs, outputs, q.activation, { reinterpret_cast<const std::byte*>(g_random_scales.data()), q.scales } };
            ++totals.linear;
            check_random_layer(operation, outputs, q, [](const edgeist::LinearOperation& op, nnlite::LayerPlan& layer) noexcept { return nnlite::plan_linear(op, layer); },
                [&npu](const edgeist::LinearOperation& op) noexcept {
                    return npu.supports_linear(op) ? std::pair<bool, Status>(true, npu.linear(op)) : std::pair<bool, Status>(false, Status::success());
                },
                totals);
            continue;
        }
        const bool depthwise = kind == 3U;
        edgeist::layers::Conv2DParams p;
        p.channels_in = depthwise ? random.range(2U, 19U) : random.range(1U, 12U);
        p.channels_out = depthwise ? p.channels_in : random.range(1U, 12U);
        p.groups = depthwise ? p.channels_in : 1U;
        p.kernel_h = random.range(1U, 5U);
        p.kernel_w = random.range(1U, 5U);
        p.input_h = random.range(p.kernel_h, 12U);
        p.input_w = random.range(p.kernel_w, 12U);
        p.pad_h = random.range(0U, p.kernel_h - 1U);
        p.pad_w = random.range(0U, p.kernel_w - 1U);
        p.stride_h = random.range(1U, 3U);
        p.stride_w = random.range(1U, 3U);
        p.output_h = (p.input_h + 2U * p.pad_h - p.kernel_h) / p.stride_h + 1U;
        p.output_w = (p.input_w + 2U * p.pad_w - p.kernel_w) / p.stride_w + 1U;
        const std::size_t taps = static_cast<std::size_t>(p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
        const std::size_t input_elements = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
        const std::size_t output_elements = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
        if (input_elements > kRandomElements || output_elements > kRandomElements || taps * p.channels_out > kRandomWeights) {
            continue; // larger than the buffers of this test: the next one
        }
        const auto q = random_quantisation(random, input_elements, taps * p.channels_out, p.channels_out, taps);
        p.activation = q.activation;
        edgeist::Conv2dOperation operation { int8_tensor(g_random_input, input_elements, q.input_scale, q.input_zero_point),
            int8_tensor(g_random_weights, taps * p.channels_out, 1.0F / 64.0F, 0),
            { ConstByteSpan(reinterpret_cast<const std::byte*>(g_random_bias.data()), p.channels_out * sizeof(float)), edgeist::NumericDataType::Float32,
                p.channels_out, 1.0F, 0 },
            {}, p, { reinterpret_cast<const std::byte*>(g_random_scales.data()), q.scales } };
        ++(depthwise ? totals.depthwise : totals.conv);
        check_random_layer(operation, output_elements, q, [](const edgeist::Conv2dOperation& op, nnlite::LayerPlan& layer) noexcept { return nnlite::plan_conv2d(op, layer); },
            [&npu](const edgeist::Conv2dOperation& op) noexcept {
                return npu.supports_conv2d(op) ? std::pair<bool, Status>(true, npu.conv2d(op)) : std::pair<bool, Status>(false, Status::success());
            },
            totals);
        edgeist_net_poll();
    }
}

// A difference of two decoded outputs in quantisation steps of the output tensor, rounded.
[[nodiscard]] auto steps_between(float a, float b, float scale) noexcept -> std::uint32_t
{
    const float difference = (a > b ? a - b : b - a) / scale;
    return static_cast<std::uint32_t>(difference + 0.5F);
}

} // namespace

void edgeist_app_run(void)
{
    board_led(BOARD_LED_ERROR, 0);
    board_led(BOARD_LED_OK, 0);
    std::printf("\r\nEdgeist %s on %s at %lu MHz: software against NNLite on a train_compare case\r\n", EDGEIST_BOARD_VERSION, board_name(),
        static_cast<unsigned long>(board_core_clock_hz() / 1000000U));

    // --- The case: model, weights, evaluation samples ------------------------------------------------
    const ConstByteSpan model = blob(edgeist_model_start, edgeist_model_end);
    const ConstByteSpan trainable = blob(edgeist_trainable_start, edgeist_trainable_end);
    if (trainable.size() > g_weights.size()) {
        print_failure("case", edgeist::make_status(edgeist::ErrorCode::BufferTooSmall, "the trainable image does not fit its working copy"));
        return;
    }
    std::memcpy(g_weights.data(), trainable.data(), trainable.size());
    edgeist::ModelView view { model, ConstByteSpan(g_weights.data(), trainable.size()) };
    if (const auto valid = view.validate(); !valid.ok()) {
        print_failure("model", valid);
        return;
    }
    tc::DatasetView dataset;
    if (const auto parsed = dataset.parse(blob(edgeist_samples_start, edgeist_samples_end)); !parsed.ok()) {
        print_failure("data set", parsed);
        return;
    }
    const auto& info = view.info();
    std::size_t outputs_per_sample = 0;
    if (dataset.encoding() != tc::SampleEncoding::U8 || !(info.input_scale > 0.0F) || !info.output.elements(outputs_per_sample).ok()
        || outputs_per_sample > kMaxOutputs) {
        print_failure("case", edgeist::make_status(edgeist::ErrorCode::InvalidArgument,
                                  "the comparison needs an int8 case with 8-bit samples (export_case.py --data-type int8) and at most 64 outputs"));
        return;
    }
    const std::size_t samples = std::min<std::size_t>(dataset.count(tc::Split::Eval), kMaxSamples);
    const float output_scale = info.layers.back().output_scale > 0.0F ? info.layers.back().output_scale : 1.0F / 64.0F;
    std::size_t offered_layers = 0;
    for (const auto& layer : info.layers) {
        offered_layers += layer.id == edgeist::LayerId::Linear || layer.id == edgeist::LayerId::Conv2d ? 1U : 0U;
    }
    const std::size_t workspace_needed = nnlite::workspace_bytes(info);
    std::printf("Model: %lu layers, %lu of them Linear or Conv2d; %lu evaluation samples of %lu values; NNLite workspace %lu of %lu bytes\r\n",
        static_cast<unsigned long>(info.layers.size()), static_cast<unsigned long>(offered_layers), static_cast<unsigned long>(samples),
        static_cast<unsigned long>(dataset.elements()), static_cast<unsigned long>(workspace_needed), static_cast<unsigned long>(g_npu_workspace.size()));

    const bool have_clock = CycleTimer::enable();
    if (!have_clock) {
        std::printf("Warning: no cycle counter, the times are 0\r\n");
    }
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = edgeist::NumericDataType::Int8;
    config.training_data_type = edgeist::NumericDataType::Int8;

    // --- 1. Software ------------------------------------------------------------------------------------
    Pass software;
    const Span<float> software_outputs(g_software_outputs.data(), samples * outputs_per_sample);
    if (const auto status = run_pass(view, dataset, config, samples, outputs_per_sample, software_outputs, software); !status.ok()) {
        print_failure("software", status);
        return;
    }
    std::printf("@nnlite software samples=%lu us_per_sample=%lu correct=%lu\r\n", static_cast<unsigned long>(samples),
        static_cast<unsigned long>(software.micros / samples), static_cast<unsigned long>(software.correct));

    // --- 2. NNLite ---------------------------------------------------------------------------------------
    static NnliteAccelerator npu({ ByteSpan(g_npu_workspace.data(), g_npu_workspace.size()) });
    if (const auto status = npu.init(); !status.ok()) {
        print_failure("NNLite", status);
        return;
    }
    config.acceleration_policy = AccelerationPolicy::PreferHardware;
    config.inference_accelerator = &npu;
    static std::array<float, kMaxSamples * kMaxOutputs> npu_outputs;
    Pass hardware;
    if (const auto status = run_pass(view, dataset, config, samples, outputs_per_sample, Span<float>(npu_outputs.data(), samples * outputs_per_sample), hardware);
        !status.ok()) {
        print_failure("NNLite", status);
        return;
    }
    const auto& counters = npu.counters();
    std::printf("@nnlite hardware samples=%lu us_per_sample=%lu correct=%lu layers_in_npu_per_sample=%lu fallbacks_per_sample=%lu errors=%lu "
                "scaling_saturations=%lu last_causes=0x%03lx\r\n",
        static_cast<unsigned long>(samples), static_cast<unsigned long>(hardware.micros / samples), static_cast<unsigned long>(hardware.correct),
        static_cast<unsigned long>(hardware.stats.accelerated_layers / samples), static_cast<unsigned long>(hardware.stats.accelerator_fallbacks / samples),
        static_cast<unsigned long>(hardware.stats.accelerator_errors), static_cast<unsigned long>(counters.scaling_saturations),
        static_cast<unsigned long>(counters.last_interrupt_status));
    if (hardware.stats.accelerator_fallbacks != 0U) {
        std::printf("NNLite left layers to the software: %s%s\r\n", nnlite::refusal_text(counters.last_refusal),
            counters.workspace_too_small ? "; the workspace is too small for a layer" : "");
    }
    // The model outputs of both, in steps of the output tensor.
    std::uint32_t output_different = 0;
    std::uint32_t output_largest = 0;
    std::uint32_t same_class = 0;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        const float* a = g_software_outputs.data() + sample * outputs_per_sample;
        const float* b = npu_outputs.data() + sample * outputs_per_sample;
        for (std::size_t i = 0; i < outputs_per_sample; ++i) {
            const std::uint32_t steps = steps_between(a[i], b[i], output_scale);
            output_different += steps != 0U ? 1U : 0U;
            output_largest = std::max(output_largest, steps);
        }
        same_class += std::max_element(a, a + outputs_per_sample) - a == std::max_element(b, b + outputs_per_sample) - b ? 1U : 0U;
    }
    std::printf("@nnlite outputs elements=%lu different=%lu largest_steps=%lu same_class=%lu of=%lu\r\n",
        static_cast<unsigned long>(samples * outputs_per_sample), static_cast<unsigned long>(output_different), static_cast<unsigned long>(output_largest),
        static_cast<unsigned long>(same_class), static_cast<unsigned long>(samples));

    // --- 3. Layer by layer: NNLite and the software kernel on the same input ---------------------------
    static CheckedNnlite checked(npu);
    config.inference_accelerator = &checked;
    Pass both;
    if (const auto status = run_pass(view, dataset, config, samples, outputs_per_sample, Span<float>(npu_outputs.data(), samples * outputs_per_sample), both, &checked);
        !status.ok()) {
        print_failure("NNLite, layer by layer", status);
        return;
    }
    std::uint32_t layers_largest = 0;
    std::uint64_t layers_different = 0;
    std::uint64_t layers_elements = 0;
    for (std::size_t layer = 0; layer < checked.layers(); ++layer) {
        const auto& r = checked.record(layer);
        layers_largest = std::max(layers_largest, r.largest);
        layers_different += r.different;
        layers_elements += r.elements;
        if (r.conv) {
            std::printf("@nnlite layer %lu %s %lux%lu channels=%lu->%lu positions=%lu elements=%lu different=%lu largest_steps=%lu npu_us=%lu software_us=%lu "
                        "npu_crc=%08lx\r\n",
                static_cast<unsigned long>(layer), r.depthwise ? "depthwise" : "conv2d", static_cast<unsigned long>(r.kernel),
                static_cast<unsigned long>(r.kernel), static_cast<unsigned long>(r.channels_in), static_cast<unsigned long>(r.channels_out),
                static_cast<unsigned long>(r.output_plane), static_cast<unsigned long>(r.elements), static_cast<unsigned long>(r.different),
                static_cast<unsigned long>(r.largest), static_cast<unsigned long>(r.npu_micros / samples),
                static_cast<unsigned long>(r.software_micros / samples), static_cast<unsigned long>(r.npu_crc));
        } else {
            std::printf("@nnlite layer %lu linear %lu->%lu elements=%lu different=%lu largest_steps=%lu npu_us=%lu software_us=%lu npu_crc=%08lx\r\n",
                static_cast<unsigned long>(layer), static_cast<unsigned long>(r.channels_in), static_cast<unsigned long>(r.channels_out),
                static_cast<unsigned long>(r.elements), static_cast<unsigned long>(r.different), static_cast<unsigned long>(r.largest),
                static_cast<unsigned long>(r.npu_micros / samples), static_cast<unsigned long>(r.software_micros / samples),
                static_cast<unsigned long>(r.npu_crc));
        }
    }
    std::printf("@nnlite layers compared=%lu elements=%lu different=%lu largest_steps=%lu\r\n", static_cast<unsigned long>(checked.layers()),
        static_cast<unsigned long>(layers_elements), static_cast<unsigned long>(layers_different), static_cast<unsigned long>(layers_largest));
    if (checked.scratch_too_small()) {
        std::printf("A layer output did not fit the scratch buffer of the comparison and was not compared\r\n");
    }

    // --- 4. Random layers --------------------------------------------------------------------------------
    RandomTotals random;
    CycleTimer random_timer;
    random_timer.start();
    run_random_layers(npu, random);
    const std::uint64_t random_micros = random_timer.elapsed_us();
    std::printf("@nnlite random linear=%lu conv2d=%lu depthwise=%lu refused=%lu failed=%lu elements=%lu different=%lu largest_steps=%lu differ_from_model=%lu "
                "ms=%lu\r\n",
        static_cast<unsigned long>(random.linear), static_cast<unsigned long>(random.conv), static_cast<unsigned long>(random.depthwise),
        static_cast<unsigned long>(random.refused), static_cast<unsigned long>(random.failed), static_cast<unsigned long>(random.elements),
        static_cast<unsigned long>(random.different), static_cast<unsigned long>(random.largest), static_cast<unsigned long>(random.off_model),
        static_cast<unsigned long>(random_micros / 1000U));

    // --- Verdict -----------------------------------------------------------------------------------------
    // Every layer that the NPU computed, of the model and of the random ones, is within one step of
    // the software kernel on the same input; the NPU computed layers at all, took every random
    // layer, and none of its calls failed; and every element of the random layers is the one that
    // the model of the NPU's arithmetic computes (for the layers of the model, npu_crc says that).
    const bool pass = checked.layers() != 0U && layers_largest <= 1U && !checked.scratch_too_small() && hardware.stats.accelerator_errors == 0U
        && both.stats.accelerator_errors == 0U && random.elements != 0U && random.largest <= 1U && random.refused == 0U && random.failed == 0U
        && random.off_model == 0U;
    std::printf("@nnlite result %s\r\n", pass ? "PASS" : "FAIL");
    std::printf("Edgeist: done\r\n");
    board_led(pass ? BOARD_LED_OK : BOARD_LED_ERROR, 1);
}
