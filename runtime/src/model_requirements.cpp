#include "edgeist/runtime/model_requirements.hpp"

namespace edgeist {

auto require_supported_parameter_blocks(const ModelInfo& info) noexcept -> Status
{
    for (const auto& layer : info.layers) {
        if ((layer.weights_frozen != 0U && layer.weights_trainable != 0U) || (layer.bias_frozen != 0U && layer.bias_trainable != 0U)) {
            return make_status(ErrorCode::UnsupportedLayer,
                "a parameter block is partly frozen and partly trainable: the runtime executes blocks that are entirely frozen or entirely trainable");
        }
    }
    return Status::success();
}

auto model_specifies_scales(const ModelInfo& info) noexcept -> bool
{
    if (info.input_scale != 0.0F) {
        return true;
    }
    for (const auto& layer : info.layers) {
        if (layer.output_scale != 0.0F || layer.weight_scale_count != 0U) {
            return true;
        }
    }
    return false;
}

auto require_supported_quantisation(const ModelInfo& info) noexcept -> Status
{
    const bool scales = model_specifies_scales(info);
    for (const auto& layer : info.layers) {
        const bool weighted_sum = layer.id == LayerId::Linear || layer.id == LayerId::Conv2d;
        if (layer_is_recurrent(layer.id) && scales) {
            return make_status(ErrorCode::UnsupportedLayer, "LSTM and GRU layers are not quantised: a model with them must not specify scales");
        }
        if (layer.weight_scale_count != 0U) {
            if (!weighted_sum) {
                return make_status(ErrorCode::UnsupportedLayer, "weight scales are executed for Linear and Conv2d layers only");
            }
            if (layer.data_encoding != DataEncodingId::Int8) {
                return make_status(ErrorCode::UnsupportedDataEncoding, "a layer has weight scales but its weights are not stored as int8");
            }
            if (layer.bias_encoding != DataEncodingId::Float32) {
                return make_status(ErrorCode::UnsupportedDataEncoding, "a layer with weight scales must store its bias as float32");
            }
        }
        if (layer.bias_encoding != layer.data_encoding && (!weighted_sum || layer.bias_encoding != DataEncodingId::Float32)) {
            return make_status(ErrorCode::UnsupportedDataEncoding,
                "a layer stores its bias in another encoding than its weights: only a float32 bias of a Linear or Conv2d layer is executed");
        }
    }
    return Status::success();
}

auto require_executable_parameters(const ModelInfo& info) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_supported_parameter_blocks(info));
    return require_supported_quantisation(info);
}

} // namespace edgeist
