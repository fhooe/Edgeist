// NUCLEO-F767ZI: the Edgeist drivers of this board's chip (platform/stm32f7).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family.
#pragma once

#include "edgeist/platform/stm32f7/cycle_timer.hpp"
#include "edgeist/platform/stm32f7/flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter of the Cortex-M7, extended by the HAL millisecond tick.
using CycleTimer = edgeist::platform::stm32f7::CycleTimer;
// Checkpoint slots in the internal flash (256 KiB sectors in single-bank mode, word programming).
using FlashDriver = edgeist::platform::stm32f7::Stm32F7FlashDriver;

} // namespace edgeist::board
