#include "edgeist/platform/esp32/second_core.hpp"

#include <cstdint>

#include "edgeist/platform/esp32/kernel_cores.h"
#include "esp_cpu.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdkconfig.h"

namespace edgeist::platform::esp32 {

namespace {
    // Measured on a D1 Mini ESP32 at 240 MHz (boards/d1-mini-esp32/README.md): a multiply-add of
    // the fp32 matrix kernel costs about 21 cycles; waking the helper until it has taken part and
    // is done costs about 5 500 cycles (23 us), a run that the caller finishes before the helper
    // wakes up about 1 100. A split pays from about 500 multiply-adds on; a loop below
    // kMinimumWork stays on its core. A chunk of kChunkWork multiply-adds (about 22 us) is small
    // enough that the caller takes over the chunks of a helper the network keeps busy.
    constexpr std::size_t kMinimumWork = 2048;
    constexpr std::size_t kChunkWork = 256;

    // The loops need little stack: no recursion, the biggest frame is that of an activation
    // function of the C library.
    constexpr std::uint32_t kHelperStackBytes = 4096;
    // Below every task of the network (the service task of the network layer has 5, lwIP and the
    // WLAN driver far more), above the idle task.
    constexpr unsigned kHelperPriority = 3;
} // namespace

SecondCoreExecutor::SecondCoreExecutor() noexcept
    : ParallelExecutor(kMinimumWork, kChunkWork)
{
}

auto SecondCoreExecutor::start(int core, unsigned priority) noexcept -> bool
{
    if (helper_ != nullptr) {
        return true;
    }
    SemaphoreHandle_t done = xSemaphoreCreateBinary();
    if (done == nullptr) {
        return false;
    }
    done_ = done;
    TaskHandle_t task = nullptr;
    if (xTaskCreatePinnedToCore(&SecondCoreExecutor::helper_main, "edgeist_kernel", kHelperStackBytes, this, priority, &task, core) != pdPASS) {
        vSemaphoreDelete(done);
        done_ = nullptr;
        return false;
    }
    helper_ = task;
    return true;
}

auto SecondCoreExecutor::run(std::size_t count, std::size_t grain, ParallelBody body, void* context) noexcept -> void
{
    // No helper, or one that is busy for another caller (or for the body this call comes from).
    if (helper_ == nullptr || busy_.exchange(true, std::memory_order_acquire)) {
        body(context, 0U, count);
        return;
    }
    split_.post(count, grain, body, context);
    xTaskNotifyGive(static_cast<TaskHandle_t>(helper_));
    split_.work();
    if (split_.caller_must_wait()) {
        xSemaphoreTake(static_cast<SemaphoreHandle_t>(done_), portMAX_DELAY);
    }
    busy_.store(false, std::memory_order_release);
}

void SecondCoreExecutor::helper_main(void* self_pointer)
{
    auto* self = static_cast<SecondCoreExecutor*>(self_pointer);
    for (;;) {
        // Several notifications count as one: a late wake-up for a run the caller has closed
        // finds no posted run and waits again.
        (void)ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (!self->split_.helper_joins()) {
            continue;
        }
        self->split_.work();
        (void)xSemaphoreGive(static_cast<SemaphoreHandle_t>(self->done_));
    }
}

} // namespace edgeist::platform::esp32

namespace {
// The executor of the firmware: one per chip, created at start-up (no heap), its task started by
// edgeist_esp32_start_kernel_helper().
edgeist::platform::esp32::SecondCoreExecutor g_second_core;
} // namespace

extern "C" int edgeist_esp32_start_kernel_helper(void)
{
#if defined(CONFIG_FREERTOS_NUMBER_OF_CORES) && CONFIG_FREERTOS_NUMBER_OF_CORES > 1
    const int other_core = esp_cpu_get_core_id() == 0 ? 1 : 0;
    if (!g_second_core.start(other_core, edgeist::platform::esp32::kHelperPriority)) {
        return 1;
    }
    edgeist::set_parallel_executor(&g_second_core);
    return 2;
#else
    return 1;
#endif
}
