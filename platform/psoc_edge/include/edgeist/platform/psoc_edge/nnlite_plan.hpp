#pragma once

// NNLite, the small neural processing unit of the PSOC Edge E84 (MXNNLITE 2.0): what it is given
// for one Linear or Conv2d layer of Edgeist. This half of the backend knows no register and no
// driver: it turns an operation of the runtime (edgeist/runtime/inference_accelerator.hpp) into
// the numbers and buffers of the NPU, and it is compiled and tested on the host
// (tests/test_psoc_nnlite.cpp). nnlite_accelerator.hpp is the other half, on Infineon's PDL.
// Page: doc/hardware_acceleration.md.
//
// What the NPU computes for an output element of output channel c (the arithmetic of 8-bit
// TensorFlow Lite kernels, which Infineon's kernels for it implement; the register descriptions
// of the device's SVD and Infineon's cy_nn_kernel.c are the sources):
//
//   acc = bias_q[c] + sum over the taps of (x_q + input_offset) * w_q     integers; a position outside the input is pad_value
//   q   = clamp(round(acc * multiplier[c]) + output_offset, clip_min, clip_max)
//
// with bias_q a 32-bit integer and the multiplier a float32 of which the NPU uses 16 bits of
// mantissa; the product is rounded to the nearest integer, an exact half upwards (measured on the
// PSOC Edge E84 AI Kit: -1.5 becomes -1). What the runtime computes (doc/quantisation.md,
// section 1.4):
//
//   acc   = sum over the taps of (x_q - zeroPoint_in) * w_q
//   value = float(acc) * scale_in * weightScale[c] + bias[c]
//   q     = clamp(round(activation(value) / scale_out) + zeroPoint_out, -128, 127)
//
// The plan makes the first the second, up to the rounding:
//
//   input_offset  = -zeroPoint_in                              zero points other than 0 are handled
//   pad_value     = zeroPoint_in                               a padded position adds (zp - zp) * w = 0
//   bias_q[c]     = round(bias[c] / (scale_in * weightScale[c]))   the float32 bias in accumulator units
//   multiplier[c] = scale_in * weightScale[c] / scale_out          per channel, from the scales of the model
//   output_offset = zeroPoint_out
//   clip_min/max  = the int8 range, narrowed by a fused ReLU (not below the value of 0) or ReLU6
//                   (and not above the value of 6): clamping commutes with the rounding
//
// Differences that remain, and why the results are not the bits of the software: the bias is
// rounded to accumulator units (at most half a unit, which is half an output step times the
// multiplier), the multiplier has 16 bits of mantissa, and the NPU rounds an exact half upwards
// where the software rounds it away from zero. With a multiplier of at most 1 an output element is
// at most one step away from the software's, for the same input; a layer with a larger multiplier
// is not planned.
//
// Where the buffers lie in the workspace (regions_of()) follows from a measurement on the kit
// (doc/hardware_acceleration.md, section 3.5). With the bias behind the weights, 95 of 6000 random
// layers were wrong: an output channel was garbage at some positions, and the word of bias values
// of that channel lay one to three fetch words (of 128 bits) behind the last word of the weights,
// two in 85 of the layers; as if the NPU read on past the end of the weights and took what it had
// read ahead for the bias. With the bias in front of the weights none of the same 6000 was wrong.
// So bias and multipliers lie in front of the weights, and a guard of unused bytes lies behind
// the weights and behind the activations: nothing that the NPU fetches follows a buffer that it
// streams.
//
// Not planned (the layer then runs in software): tensors that are not all int8, fused
// activations that are not a clamp (Sigmoid, Tanh, HardSigmoid, HardSwish), dilation, groups other
// than 1 and other than a depthwise convolution with one output channel per input channel,
// shapes beyond the register fields, a multiplier outside [2^-24, 1], a bias outside 32 bits.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/inference_accelerator.hpp"
#include "edgeist/runtime/model_format.hpp"

namespace edgeist::platform::psoc_edge::nnlite {

// The data cache line of the Cortex-M55. Every buffer of the NPU starts on a line and owns its
// lines, so that the cache can be cleaned and invalidated per buffer.
inline constexpr std::size_t kCacheLine = 32;
// Channels that the NPU computes side by side in a depthwise convolution with 8-bit activations;
// its weights are stored in stripes of that many channels. Also the bias values of one fetch.
inline constexpr std::uint32_t kDepthwiseStripe = 4;
// Unused bytes behind the activations and behind the weights (the header says why): four fetch
// words of 128 bits.
inline constexpr std::size_t kGuard = 64;
// The multiplier of a channel that the NPU is given: its exponent must lie in [-24, 8]
// (cy_nnlite.h); above 1 the result could be more than one step away from the software's.
inline constexpr float kSmallestMultiplier = 1.0F / 16777216.0F; // 2^-24
inline constexpr float kLargestMultiplier = 1.0F;

// Why a layer is not planned.
enum class Refusal : std::uint8_t {
    None = 0, // planned
    DataType, // input, weights and output are not all int8, or a tensor is too short
    Activation, // the fused activation is not None, ReLU or ReLU6
    Dilation,
    Groups, // neither one group nor depthwise with one output channel per input channel
    Shape, // a dimension is 0 or beyond a register field of the NPU
    ZeroPoint, // a zero point outside the int8 range
    Scale, // a scale is not positive and finite, or a channel's multiplier is outside [2^-24, 1]
    Bias, // a bias value is not finite or does not fit into 32 bits of accumulator units
};

[[nodiscard]] auto refusal_text(Refusal refusal) noexcept -> const char*;

// How the NPU walks the activations and weights.
enum class Fetch : std::uint8_t {
    // Activations stored row, column, channel (channel minor); a kernel footprint with all its
    // channels is fetched once per output channel, against the weights of that output channel
    // stored kernel row, kernel column, input channel. Linear and Conv2d with one group.
    ChannelMinor = 0,
    // Depthwise: activations as above; a footprint is fetched a stripe of channels at a time,
    // against weights stored stripe, kernel row, kernel column, channel of the stripe.
    DepthwiseStriped,
};

// The NPU's view of one layer: the values of its registers, apart from the addresses.
struct LayerPlan {
    Fetch fetch { Fetch::ChannelMinor };
    // Activation streamer.
    std::uint32_t input_width { 1 };
    std::uint32_t input_height { 1 };
    std::uint32_t input_channels { 1 };
    std::uint32_t filter_width { 1 };
    std::uint32_t filter_height { 1 };
    std::uint32_t repeats { 1 }; // fetches of a footprint: the output channels (ChannelMinor), 1 (DepthwiseStriped)
    std::uint32_t pad_width { 0 }; // padded columns in front of column 0, rows in front of row 0
    std::uint32_t pad_height { 0 };
    std::uint32_t stride_width { 1 }; // 0 for a Linear layer: one footprint, the whole input
    std::uint32_t stride_height { 1 };
    std::int32_t input_offset { 0 };
    std::int16_t pad_value { 0 };
    // Weight streamer: the weights of one fetch.
    std::uint32_t weights_per_fetch { 0 };
    // Output streamer.
    std::uint32_t output_width { 1 };
    std::uint32_t output_height { 1 };
    std::uint32_t output_channels_register { 1 }; // 1 for ChannelMinor (as in Infineon's kernels), the channels for DepthwiseStriped
    std::int32_t output_offset { 0 };
    std::int16_t clip_min { -128 };
    std::int16_t clip_max { 127 };
    // Sizes of the buffers.
    std::uint32_t channels_out { 1 }; // output channels: one bias value and one multiplier each
    std::size_t input_elements { 0 };
    std::size_t weight_elements { 0 };
    std::size_t output_elements { 0 };
};

// Plans a layer. Checks everything, also every channel's multiplier and bias, so that a planned
// layer can be staged. Cost: a few operations per output channel.
[[nodiscard]] auto plan_linear(const LinearOperation& operation, LayerPlan& plan) noexcept -> Refusal;
[[nodiscard]] auto plan_conv2d(const Conv2dOperation& operation, LayerPlan& plan) noexcept -> Refusal;

// --- The pieces of a plan, one function each -------------------------------------------------------

// The multiplier of a channel as the NPU is given it: scale_in * weight_scale / scale_out, formed
// in double and rounded to float32 once.
[[nodiscard]] auto output_multiplier(float input_scale, float weight_scale, float output_scale) noexcept -> float;
// The multiplier that the NPU uses: 16 bits of mantissa, rounded to nearest. For the reference model.
[[nodiscard]] auto multiplier_as_used(float multiplier) noexcept -> double;
// A bias as accumulator units: round(bias / (scale_in * weight_scale)), a half away from zero.
// False when the bias is not finite or the result does not fit into an int32.
[[nodiscard]] auto bias_in_accumulator_units(float bias, float input_scale, float weight_scale, std::int32_t& units) noexcept -> bool;
// The range of the stored output of a layer with a fused activation. False for an activation that
// is not a clamp.
[[nodiscard]] auto clip_range(ActivationKind activation, float output_scale, std::int32_t output_zero_point, std::int16_t& clip_min,
    std::int16_t& clip_max) noexcept -> bool;

// --- Buffers ---------------------------------------------------------------------------------------

// Where the buffers of a layer lie in the workspace, as offsets from its start, in this order:
// input, a guard, bias (int32, a multiple of four values: the NPU fetches 128 bits at a time),
// multipliers (float32), weights, a guard, output. Each buffer starts on a cache line and is a
// multiple of it long. The order matters: see the header.
struct Regions {
    std::size_t input { 0 };
    std::size_t bias { 0 };
    std::size_t multipliers { 0 };
    std::size_t weights { 0 };
    std::size_t output { 0 };
    std::size_t parameters_end { 0 }; // end of what the CPU writes: [0, parameters_end)
    std::size_t output_bytes { 0 }; // length of the output region
    std::size_t total { 0 };
};
[[nodiscard]] auto regions_of(const LayerPlan& plan) noexcept -> Regions;

// The workspace that every layer of `model` needs that the NPU could take by its kind and shape
// (Linear, Conv2d with one group or depthwise); 0 for a model without such a layer. Whether a
// layer is planned in the end also depends on types and scales: this is the upper bound.
[[nodiscard]] auto workspace_bytes(const ModelInfo& model) noexcept -> std::size_t;

// Writes the tensors of an operation as the NPU reads them. `plan` is the plan of the operation.
// Input: row, column, channel. Weights: see Fetch. Bias and multipliers: one per output channel,
// the bias padded with zeros to a multiple of four values. False from stage_parameters() when
// a value cannot be represented (plan_*() would have refused the layer).
auto stage_input(const LinearOperation& operation, const LayerPlan& plan, std::int8_t* input) noexcept -> void;
auto stage_input(const Conv2dOperation& operation, const LayerPlan& plan, std::int8_t* input) noexcept -> void;
auto stage_weights(const LinearOperation& operation, const LayerPlan& plan, std::int8_t* weights) noexcept -> void;
auto stage_weights(const Conv2dOperation& operation, const LayerPlan& plan, std::int8_t* weights) noexcept -> void;
[[nodiscard]] auto stage_parameters(const LinearOperation& operation, const LayerPlan& plan, std::int32_t* bias, float* multipliers) noexcept -> bool;
[[nodiscard]] auto stage_parameters(const Conv2dOperation& operation, const LayerPlan& plan, std::int32_t* bias, float* multipliers) noexcept -> bool;
// Copies what the NPU wrote (row, column, channel) into the output tensor of the operation.
auto store_output(const LinearOperation& operation, const LayerPlan& plan, const std::int8_t* output) noexcept -> void;
auto store_output(const Conv2dOperation& operation, const LayerPlan& plan, const std::int8_t* output) noexcept -> void;

// --- Reference model -------------------------------------------------------------------------------

// The arithmetic of the NPU (the formula at the top) on staged buffers: for the tests on the host,
// which compare it with the software kernels, and for the comparison on the kit
// (boards/psoc-edge-e84-ai/nnlite), where the NPU computed the values of this function exactly, for
// the layers of a model and for random layers. The multiplier is taken with 16 bits of mantissa,
// the product is rounded to the nearest integer and an exact half upwards.
auto reference_compute(const LayerPlan& plan, const std::int8_t* input, const std::int8_t* weights, const std::int32_t* bias,
    const float* multipliers, std::int8_t* output) noexcept -> void;

} // namespace edgeist::platform::psoc_edge::nnlite
