// Models without quantisation parameters and without frozen blocks, and digests of what the
// runtime computes for them.
//
// Work package 7 (quantisation from the model, frozen parameter blocks) must not change a
// single bit of what such a model computes. The digests in tests/test_quantisation.cpp were
// recorded with this file compiled against the runtime of the commit before that work
// (90ee100): the functions below use nothing that did not exist there.
//
// The cases avoid everything whose result depends on the C library: no Softmax, Sigmoid or
// Tanh layer, the MSE loss, and Adam for one optimizer step only (its bias correction is
// pow(beta, 1) then). What remains is IEEE arithmetic in a fixed order (the runtime is built
// without contraction and fast-math) and square roots, so the digests are the same for every
// build of the same sources.
#pragma once

#include "test_support.hpp"

namespace legacy {

using testsupport::LayerSpec;

struct Case {
    const char* name;
    std::vector<LayerSpec> spec;
    std::uint8_t layout;
    bool trainable; // false: the case has a layer that training rejects (a fused HardSwish)
};

inline auto cases() -> std::vector<Case>
{
    using namespace testsupport;
    using edgeist::ActivationKind;
    const std::vector<LayerSpec> mlp { linear(6, 8), relu(8), linear(8, 6), relu6(6), linear(6, 5), hard_sigmoid(5), linear(5, 4), hard_swish(4),
        linear(4, 3) };
    const std::vector<LayerSpec> conv { conv2d(2, 4, 6, 6, 3, 1, 1), relu(144), maxpool2d(4, 6, 6, 2, 2), conv2d(4, 4, 3, 3, 3, 1, 1).grouped(4),
        batchnorm2d(4, 9), conv2d(4, 6, 3, 3, 1, 0, 1), adaptive_avgpool2d(6, 3, 3, 2, 1), flatten(12), dropout(12, 0.25F), linear(12, 5),
        batchnorm1d(5), adaptive_avgpool1d(1, 5, 3), linear(3, 2) };
    const std::vector<LayerSpec> fused { conv2d(2, 4, 5, 4, 3, 1, 2).fused(ActivationKind::ReLU6), conv2d(4, 4, 3, 2, 3, 2, 1).grouped(2).dilated(2),
        flatten(24), linear(24, 6).fused(ActivationKind::ReLU), linear(6, 3).fused(ActivationKind::HardSigmoid) };
    const std::vector<LayerSpec> swish { linear(5, 6).fused(ActivationKind::HardSwish), linear(6, 3) };
    const std::vector<LayerSpec> residual { linear(4, 8), relu(8), linear(8, 8), add(8, 0, 2).fused(ActivationKind::ReLU), linear(8, 8),
        add(8, 3, 4), linear(8, 3) };
    return {
        { "mlp", mlp, edgeist::kFormatLayout3, true },
        { "mlp_layout2", mlp, edgeist::kFormatLayout2, true },
        { "conv", conv, edgeist::kFormatLayout3, true },
        { "conv_layout2", conv, edgeist::kFormatLayout2, true },
        { "fused", fused, edgeist::kFormatLayout3, true },
        { "swish", swish, edgeist::kFormatLayout3, false },
        { "residual", residual, edgeist::kFormatLayout3, true },
    };
}

inline constexpr std::array<edgeist::DataEncodingId, 3> kEncodings { edgeist::DataEncodingId::Float32, edgeist::DataEncodingId::Float16,
    edgeist::DataEncodingId::Int8 };

// FNV-1a over the bit patterns of float32 values.
struct Digest {
    std::uint64_t value { 0xcbf29ce484222325ULL };

    void add(const std::vector<float>& values)
    {
        for (const float v : values) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            for (int shift = 0; shift < 32; shift += 8) {
                value ^= (bits >> shift) & 0xFFU;
                value *= 0x100000001b3ULL;
            }
        }
    }
};

inline auto build(const Case& c, edgeist::DataEncodingId encoding) -> testsupport::BuiltModel
{
    testsupport::BuildOptions options;
    options.encoding = encoding;
    options.layout = c.layout;
    return testsupport::build_model(c.spec, options);
}

inline auto inference_config(edgeist::DataEncodingId encoding) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = testsupport::kTestParamScale;
    config.quantization.bias_scale = testsupport::kTestParamScale;
    return config;
}

// Output and activation trace of `built` for one input; `ok` is cleared when a call fails.
inline auto run_inference(const testsupport::BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<float>& input, bool& ok)
    -> std::vector<float>
{
    auto trainable = built.trainable;
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelView view { testsupport::model_span(built), edgeist::ConstByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    if (!runtime.init(view, storage, arena, config).ok()) {
        ok = false;
        return {};
    }
    std::size_t trace_elements = 0;
    for (const auto& layer : runtime.model_view().info().layers) {
        std::size_t elements = 0;
        ok = layer.output_elements(elements).ok() && ok;
        trace_elements += elements;
    }
    std::vector<float> values(trace_elements + built.output_elements, 0.0F);
    std::vector<std::uint32_t> offsets(runtime.model_view().info().layers.size() + 1U, 0U);
    edgeist::ActivationTraceBuffer trace { edgeist::Span<float>(values.data(), trace_elements), edgeist::Span<std::uint32_t>(offsets.data(), offsets.size()) };
    ok = runtime.inference_with_trace(edgeist::ConstSpan<float>(input.data(), input.size()),
                    edgeist::Span<float>(values.data() + trace_elements, built.output_elements), trace)
             .ok()
        && ok;
    return values;
}

// Inference of a case in one encoding: every layer output and the model output for three
// samples in the range of exact_inputs() and three that saturate int8 activations.
inline auto inference_digest(const Case& c, edgeist::DataEncodingId encoding, bool& ok) -> std::uint64_t
{
    const auto built = build(c, encoding);
    Digest digest;
    for (std::size_t sample = 0; sample < 6U; ++sample) {
        auto input = testsupport::exact_inputs(built.input_elements, sample);
        if (sample >= 3U) {
            for (auto& value : input) {
                value *= 3.0F;
            }
        }
        digest.add(run_inference(built, inference_config(encoding), input, ok));
    }
    return digest.value;
}

#if EDGEIST_ENABLE_TRAINING
struct TrainingVariant {
    const char* name;
    edgeist::RuntimeMode mode;
    std::uint32_t frozen_prefix_layers;
    edgeist::OptimizerKind optimizer;
    std::uint32_t batch;
    std::size_t samples;
};

inline auto training_variants() -> std::vector<TrainingVariant>
{
    return {
        { "full sgd", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Sgd, 2, 6 },
        { "full momentum", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Momentum, 2, 6 },
        { "last adam", edgeist::RuntimeMode::LastLayerTraining, 0, edgeist::OptimizerKind::Adam, 3, 3 },
        { "prefix sgd", edgeist::RuntimeMode::FrozenLayerTraining, 3, edgeist::OptimizerKind::Sgd, 1, 4 },
    };
}

// Training of a case: the losses, the trainable image afterwards and the output afterwards.
inline auto training_digest(const Case& c, edgeist::DataEncodingId encoding, const TrainingVariant& variant) -> std::uint64_t
{
    testsupport::TrainSetup setup;
    setup.spec = c.spec;
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = testsupport::TargetMode::Regression;
    setup.optimizer = variant.optimizer;
    setup.learning_rate = 0.05F;
    setup.batch = variant.batch;
    setup.samples = variant.samples;
    setup.mode = variant.mode;
    setup.frozen_prefix_layers = variant.frozen_prefix_layers;
    setup.encoding = encoding;
    setup.layout = c.layout;
    const auto result = testsupport::run_single_device_training(setup);
    Digest digest;
    digest.add(result.losses);
    digest.add(result.final_trainable);
    digest.add(result.final_output);
    return digest.value;
}
#endif

} // namespace legacy
