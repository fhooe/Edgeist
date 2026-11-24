#pragma once

// The second core of an ESP32 for the loops of the kernels: an edgeist::ParallelExecutor
// (edgeist/runtime/parallel.hpp) whose helper is a FreeRTOS task on the other core.
//
// The firmware runs the Edgeist application in a task on the second core (APP_CPU) and leaves
// the first (PRO_CPU) to the WLAN driver, the network stack and the service task of the network
// layer (boards/common/firmware/main_espidf.c). Those wait for packets most of the time; the
// helper takes that time. Its priority is below that of every network task, so a packet is
// handled as quickly as before, and the caller of a kernel takes the chunks the helper does not
// get to: a kernel is never slower than on one core by more than the hand-over.
//
// A kernel's call posts the work, wakes the helper with a task notification and takes chunks
// itself; the helper joins if it wakes before the last chunk is gone and gives a semaphore when
// it is done (TwoThreadSplit, parallel_split.hpp). Between kernels the helper waits, so the idle
// task of the first core runs and the task watchdog that checks it stays quiet.
//
// The results are the same bits as on one core (parallel.hpp); EDGEIST_BOARD_KERNEL_CORES=1 at
// configure time leaves the helper out (boards/common/cmake/EdgeistEspIdf.cmake).

#include <atomic>
#include <cstddef>

#include "edgeist/runtime/parallel.hpp"
#include "edgeist/runtime/parallel_split.hpp"

namespace edgeist::platform::esp32 {

class SecondCoreExecutor final : public ParallelExecutor {
public:
    SecondCoreExecutor() noexcept;

    // Starts the helper task on `core` with `priority`. False when the task or its semaphore
    // could not be created; run() then does everything in the calling thread.
    auto start(int core, unsigned priority) noexcept -> bool;

    auto run(std::size_t count, std::size_t grain, ParallelBody body, void* context) noexcept -> void override;

private:
    static void helper_main(void* self);

    TwoThreadSplit split_ {};
    void* helper_ { nullptr }; // TaskHandle_t
    void* done_ { nullptr }; // SemaphoreHandle_t
    std::atomic<bool> busy_ { false };
};

} // namespace edgeist::platform::esp32
