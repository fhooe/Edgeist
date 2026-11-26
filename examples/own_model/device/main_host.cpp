// The device program on the PC.
//
//   edgeist-own-model-vision                      the model that was linked into the program (embed.S)
//   edgeist-own-model-vision <directory>          model.hex, model_trainable.hex and samples.bin of a
//                                                 directory instead: a model you just exported, without
//                                                 building again
//   ... --expect-improvement                      fail unless the retraining made the model better
//   ... --restart                                 run a second time as after a reset: the RAM is
//                                                 cleared, the flash with the checkpoint stays. The
//                                                 device then has to start with the retrained weights
//
// A PC has a heap and files, a microcontroller has neither: firmware_app.cpp is the same with
// static buffers. Checkpoints go to a simulated flash, which is gone when the program ends.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "run_model.hpp"

extern "C" {
// embed.S
extern const unsigned char own_model_start[];
extern const unsigned char own_model_end[];
extern const unsigned char own_weights_start[];
extern const unsigned char own_weights_end[];
extern const unsigned char own_samples_start[];
extern const unsigned char own_samples_end[];
}

namespace {

auto embedded(const unsigned char* first, const unsigned char* last) -> std::vector<std::byte>
{
    std::vector<std::byte> bytes(static_cast<std::size_t>(last - first));
    std::memcpy(bytes.data(), first, bytes.size());
    return bytes;
}

auto file(const std::string& path, std::vector<std::byte>& bytes) -> bool
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "%s: cannot be read\n", path.c_str());
        return false;
    }
    bytes.resize(static_cast<std::size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(in);
}

auto microseconds() -> std::uint32_t
{
    using namespace std::chrono;
    return static_cast<std::uint32_t>(duration_cast<std::chrono::microseconds>(steady_clock::now().time_since_epoch()).count());
}

} // namespace

int main(int argc, char** argv)
{
    std::string directory;
    bool expect_improvement = false;
    bool restart = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect-improvement") == 0) {
            expect_improvement = true;
        } else if (std::strcmp(argv[i], "--restart") == 0) {
            restart = true;
        } else if (directory.empty() && argv[i][0] != '-') {
            directory = argv[i];
        } else {
            std::fprintf(stderr, "usage: %s [<directory with model.hex, model_trainable.hex, samples.bin>] [--expect-improvement] [--restart]\n", argv[0]);
            return 64;
        }
    }

    std::vector<std::byte> model;
    std::vector<std::byte> factory_weights;
    std::vector<std::byte> samples;
    if (directory.empty()) {
        model = embedded(own_model_start, own_model_end);
        factory_weights = embedded(own_weights_start, own_weights_end);
        samples = embedded(own_samples_start, own_samples_end);
    } else if (!file(directory + "/model.hex", model) || !file(directory + "/model_trainable.hex", factory_weights)
        || !file(directory + "/samples.bin", samples)) {
        return 66;
    }

    // The memory of the run. On a microcontroller these are static arrays (firmware_app.cpp).
    std::vector<std::byte> weights(factory_weights.size());
    std::vector<std::byte> arena(1024U * 1024U);
    std::vector<float> input(4096);
    std::vector<float> output(256);
    std::vector<float> target(256);
    own_model::Memory memory;
    memory.weights = edgeist::ByteSpan(weights.data(), weights.size());
    memory.arena = edgeist::ByteSpan(arena.data(), arena.size());
    memory.input = edgeist::Span<float>(input.data(), input.size());
    memory.output = edgeist::Span<float>(output.data(), output.size());
    memory.target = edgeist::Span<float>(target.data(), target.size());

    // Two checkpoint slots in a flash that exists in memory only.
    constexpr std::size_t sector_bytes = 4096;
    const auto slot_sectors = (weights.size() + 2U * edgeist::kCheckpointHeaderBytes + sector_bytes - 1U) / sector_bytes;
    edgeist::SimulatedFlashDriver flash(2U * slot_sectors * sector_bytes, sector_bytes, 16U);

    own_model::Device device;
    device.checkpoint_flash = &flash;
    device.microseconds = microseconds;
    own_model::Result result;
    const int status = own_model::run(edgeist::ConstByteSpan(model.data(), model.size()), edgeist::ConstByteSpan(factory_weights.data(), factory_weights.size()),
        edgeist::ConstByteSpan(samples.data(), samples.size()), memory, device, &result);
    if (status != 0) {
        return status;
    }
    if (expect_improvement) {
        const bool better = result.classification ? result.metric_after > result.metric_before : result.metric_after < result.metric_before;
        if (!better || !(result.loss_last_epoch < result.loss_first_epoch)) {
            std::printf("The retraining did not make the model better\n");
            return 3;
        }
    }
    if (restart) {
        // A reset: the RAM loses its content, the flash keeps the checkpoint. The device then has
        // to find the weights it retrained, so it starts where the first run ended.
        std::printf("\n--- restart: the RAM is cleared, the flash with the checkpoint stays ---\n");
        std::fill(weights.begin(), weights.end(), std::byte { 0 });
        std::fill(arena.begin(), arena.end(), std::byte { 0 });
        own_model::Result second;
        const int again = own_model::run(edgeist::ConstByteSpan(model.data(), model.size()),
            edgeist::ConstByteSpan(factory_weights.data(), factory_weights.size()), edgeist::ConstByteSpan(samples.data(), samples.size()), memory, device, &second);
        if (again != 0) {
            return again;
        }
        if (second.generation_loaded != result.generation_committed || second.generation_loaded == 0U || second.metric_before != result.metric_after) {
            std::printf("The second start did not find the retrained weights of the first\n");
            return 4;
        }
    }
    return 0;
}
