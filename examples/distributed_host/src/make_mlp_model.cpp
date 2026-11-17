// edgeist-make-mlp-model: writes a small fully connected NMCF model with random
// initial weights, so the distributed demo has more layers to split than the
// two-layer fixture in examples/mnist_training.
//
//   edgeist-make-mlp-model --layers 784,32,10 --seed 1 --model mlp.hex --trainable mlp_trainable.hex
//
// gives Linear(784,32) ReLU Linear(32,10) Softmax. The model is validated with the
// runtime's own validator before it is written.

#include "edgeist/edgeist.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
void append(std::vector<std::byte>& out, const T& value)
{
    const auto* bytes = reinterpret_cast<const std::byte*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

// xorshift32: the same numbers on every platform.
struct Random {
    std::uint32_t state;
    auto uniform() -> float // [-1, 1)
    {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        return static_cast<float>(state >> 8U) / 8388608.0F - 1.0F;
    }
};

auto parse_layers(const std::string& text, std::vector<std::uint32_t>& sizes) -> bool
{
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t used = 0;
        unsigned long value = 0;
        try {
            value = std::stoul(text.substr(at), &used);
        } catch (const std::exception&) {
            return false;
        }
        if (value == 0 || value > 65535UL) {
            return false;
        }
        sizes.push_back(static_cast<std::uint32_t>(value));
        at += used;
        if (at < text.size()) {
            if (text[at] != ',') {
                return false;
            }
            ++at;
        }
    }
    return sizes.size() >= 2U;
}

auto write_file(const std::string& path, const std::vector<std::byte>& data) -> bool
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

} // namespace

int main(int argc, char** argv)
{
    std::vector<std::uint32_t> sizes;
    std::string model_path;
    std::string trainable_path;
    std::uint32_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--layers" && has_value) {
            if (!parse_layers(argv[++i], sizes)) {
                std::cerr << "--layers needs at least two sizes between 1 and 65535, for example 784,32,10\n";
                return 2;
            }
        } else if (arg == "--seed" && has_value) {
            seed = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--model" && has_value) {
            model_path = argv[++i];
        } else if (arg == "--trainable" && has_value) {
            trainable_path = argv[++i];
        } else {
            std::cerr << "Usage: " << argv[0] << " --layers <in,hidden...,out> [--seed <n>] --model <file> --trainable <file>\n";
            return 2;
        }
    }
    if (sizes.empty() || model_path.empty() || trainable_path.empty() || seed == 0U) {
        std::cerr << "Usage: " << argv[0] << " --layers <in,hidden...,out> [--seed <n != 0>] --model <file> --trainable <file>\n";
        return 2;
    }

    using namespace edgeist;
    // Linear after every size step, ReLU between them, Softmax at the end.
    const std::size_t linear_count = sizes.size() - 1U;
    const auto layer_count = static_cast<std::uint16_t>(2U * linear_count);
    ModelHeaderPrefix header {};
    header.headerSize = static_cast<std::uint16_t>(sizeof(ModelHeaderPrefix) + layer_count * sizeof(std::uint32_t));
    header.magicNumber = kNmcfMagic;
    header.version = { '0', '2', '.', '0', '0', '.', '0', '0' };
    header.layerNrs = layer_count;
    header.channelsIn = 1;
    header.dimensionInputY = 1;
    header.dimensionInputX = sizes.front();
    header.channelsOut = 1;
    header.dimensionOutputY = 1;
    header.dimensionOutputX = sizes.back();

    std::vector<std::byte> body;
    std::vector<std::byte> trainable;
    std::vector<std::uint32_t> offsets;
    Random random { seed };
    std::uint8_t layer_nr = 0;
    for (std::size_t i = 0; i < linear_count; ++i) {
        const auto in = sizes[i];
        const auto out = sizes[i + 1U];
        offsets.push_back(static_cast<std::uint32_t>(header.headerSize + body.size()));
        LinearHeader linear {};
        linear.id = static_cast<std::uint8_t>(LayerId::Linear);
        linear.layerNr = layer_nr++;
        linear.dimensionInputX = in;
        linear.dimensionOutputX = out;
        linear.dataEncoding = static_cast<std::uint8_t>(DataEncodingId::Float32);
        linear.weightsAmountTrainable = in * out;
        linear.biasAmountTrainable = out;
        linear.offsets.weightsTrainableOffset = static_cast<std::uint32_t>(trainable.size());
        // Glorot/Xavier uniform initialisation; biases start at zero.
        const float limit = std::sqrt(6.0F / static_cast<float>(in + out));
        for (std::uint32_t w = 0; w < in * out; ++w) {
            append(trainable, limit * random.uniform());
        }
        linear.offsets.biasTrainableOffset = static_cast<std::uint32_t>(trainable.size());
        for (std::uint32_t b = 0; b < out; ++b) {
            append(trainable, 0.0F);
        }
        append(body, linear);

        offsets.push_back(static_cast<std::uint32_t>(header.headerSize + body.size()));
        UnaryHeader activation {};
        activation.id = static_cast<std::uint8_t>(i + 1U < linear_count ? LayerId::ReLU : LayerId::Softmax);
        activation.layerNr = layer_nr++;
        activation.dimensionInputX = out;
        activation.dimensionOutputX = out;
        append(body, activation);
    }

    std::vector<std::byte> model;
    append(model, header);
    for (const auto offset : offsets) {
        append(model, offset);
    }
    model.insert(model.end(), body.begin(), body.end());

    ModelInfo info;
    const auto status = validate_model(ConstByteSpan(model.data(), model.size()), ConstByteSpan(trainable.data(), trainable.size()), &info);
    if (!status.ok()) {
        std::cerr << "generated model does not validate: " << to_string(status.code) << ": " << status.message << "\n";
        return 1;
    }
    if (!write_file(model_path, model) || !write_file(trainable_path, trainable)) {
        std::cerr << "cannot write " << model_path << " / " << trainable_path << "\n";
        return 1;
    }
    std::cout << "Wrote " << model_path << " (" << model.size() << " bytes, " << info.layers.size() << " layers) and " << trainable_path << " ("
              << trainable.size() << " bytes)\n";
    return 0;
}
