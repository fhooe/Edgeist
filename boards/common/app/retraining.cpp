#include "retraining.hpp"

#include <algorithm>
#include <cstdio>

namespace edgeist::app {

#if EDGEIST_ENABLE_TRAINING
auto retrain(const Engine& engine, const Samples& samples) noexcept -> void
{
    CycleTimer timer;
    for (std::uint32_t epoch = 0; epoch < EDGEIST_BOARD_TRAIN_EPOCHS; ++epoch) {
        float loss_sum = 0.0F;
        timer.start();
        for (std::size_t start = 0; start < samples.count; start += EDGEIST_BOARD_BATCH_SIZE) {
            const auto count = std::min<std::size_t>(EDGEIST_BOARD_BATCH_SIZE, samples.count - start);
            check(engine.begin_micro_batch(), "begin_micro_batch failed");
            for (std::size_t i = start; i < start + count; ++i) {
                samples.set_target(samples.load(i));
                float loss = 0.0F;
                check(engine.train_sample(ConstSpan<float>(g_input.data(), g_input.size()), ConstSpan<float>(g_target.data(), samples.classes), loss),
                    "train_sample failed");
                loss_sum += loss;
            }
            check(engine.apply_updates(static_cast<std::uint32_t>(count)), "apply_updates failed");
        }
        const auto elapsed = timer.elapsed_us();
        std::printf("Training epoch %lu of %lu: ", static_cast<unsigned long>(epoch + 1U), static_cast<unsigned long>(EDGEIST_BOARD_TRAIN_EPOCHS));
        print_milli("mean loss ", loss_sum / static_cast<float>(samples.count), ", ");
        std::printf("%lu us per sample\r\n", static_cast<unsigned long>(elapsed / samples.count));
    }
}

auto commit_checkpoint(CheckpointManager& checkpoints, ConstByteSpan weights) noexcept -> void
{
    CycleTimer timer;
    timer.start();
    CheckpointInfo committed;
    check(checkpoints.commit(weights, &committed), "checkpoint commit failed");
    std::printf("Checkpoint: generation %lu committed to %s in %lu ms\r\n", static_cast<unsigned long>(committed.sequence),
        source_name(committed.source), static_cast<unsigned long>(timer.elapsed_us() / 1000U));
}
#endif

auto source_name(CheckpointSource source) noexcept -> const char*
{
    switch (source) {
    case CheckpointSource::SlotA:
        return "slot A";
    case CheckpointSource::SlotB:
        return "slot B";
    case CheckpointSource::Factory:
        break;
    }
    return "factory image";
}

} // namespace edgeist::app
