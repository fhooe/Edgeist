// Keil MCBSTM32F200: the Edgeist drivers of this board's chip (platform/stm32f2).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family.
#pragma once

#include "edgeist/platform/stm32f2/cycle_timer.hpp"
#include "edgeist/platform/stm32f2/flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter of the Cortex-M3, extended by the HAL millisecond tick.
using CycleTimer = edgeist::platform::stm32f2::CycleTimer;
// Checkpoint slots in the internal flash (128 KiB sectors 10 and 11, word programming).
using FlashDriver = edgeist::platform::stm32f2::Stm32F2FlashDriver;

} // namespace edgeist::board
