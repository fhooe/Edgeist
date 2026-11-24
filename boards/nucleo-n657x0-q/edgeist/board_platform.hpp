// NUCLEO-N657X0-Q: the Edgeist drivers of this board's chip (platform/stm32n6).
#pragma once

#include "edgeist/platform/stm32n6/cycle_timer.hpp"
#include "edgeist/platform/stm32n6/xspi_nor_flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter of the Cortex-M55, extended by the HAL millisecond tick.
using CycleTimer = edgeist::platform::stm32n6::CycleTimer;
// Checkpoint slots in the external NOR flash on XSPI2 (the chip has no internal flash);
// the flash itself is driven by board/board_nor.c.
using FlashDriver = edgeist::platform::stm32n6::XspiNorFlashDriver;

} // namespace edgeist::board
