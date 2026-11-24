// PSOC Edge E84 AI Kit: the Edgeist drivers of this board's chip (platform/psoc_edge).
#pragma once

#include "edgeist/platform/psoc_edge/cycle_timer.hpp"
#include "edgeist/platform/psoc_edge/qspi_nor_flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter of the Cortex-M55, extended by the board's millisecond tick.
using CycleTimer = edgeist::platform::psoc_edge::CycleTimer;
// Checkpoint slots in the external QSPI NOR flash on SMIF0 (the RRAM of the chip belongs to its boot
// firmware); the flash itself is driven by board/board_qspi.c.
using FlashDriver = edgeist::platform::psoc_edge::QspiNorFlashDriver;

} // namespace edgeist::board
