#include "inference.hpp"

#include <algorithm>
#include <cstdio>

namespace edgeist::app {

auto evaluate(const Engine& engine, const Samples& samples, LossKind loss_kind, const char* label) noexcept -> void
{
    std::size_t correct = 0;
    float loss_sum = 0.0F;
    std::uint64_t total_us = 0;
    std::uint64_t worst_us = 0;
    CycleTimer timer;
    const Span<float> output(g_output.data(), samples.classes);
    for (std::size_t i = 0; i < samples.count; ++i) {
        const auto expected = samples.load(i);
        timer.start();
        check(engine.inference(ConstSpan<float>(g_input.data(), g_input.size()), output), "inference failed");
        const auto elapsed = timer.elapsed_us();
        total_us += elapsed;
        worst_us = std::max(worst_us, elapsed);
        const auto predicted = static_cast<std::size_t>(std::max_element(output.begin(), output.end()) - output.begin());
        correct += predicted == expected ? 1U : 0U;
        samples.set_target(expected);
        float loss = 0.0F;
        check(losses::value(loss_kind, ConstSpan<float>(output.data(), output.size()), ConstSpan<float>(g_target.data(), samples.classes), loss),
            "loss evaluation failed");
        loss_sum += loss;
        std::printf("  sample %lu: label %lu, predicted %lu, %lu us\r\n", static_cast<unsigned long>(i), static_cast<unsigned long>(expected),
            static_cast<unsigned long>(predicted), static_cast<unsigned long>(elapsed));
    }
    std::printf("Inference %s: %lu of %lu correct, ", label, static_cast<unsigned long>(correct), static_cast<unsigned long>(samples.count));
    print_milli("mean loss ", loss_sum / static_cast<float>(samples.count), ", ");
    std::printf("%lu us per sample (worst %lu us)\r\n", static_cast<unsigned long>(total_us / samples.count), static_cast<unsigned long>(worst_us));
}

} // namespace edgeist::app
