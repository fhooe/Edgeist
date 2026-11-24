// NUCLEO-H563ZI: the Edgeist drivers of this board's chip (platform/stm32h5).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family. A new board points them at its own platform/<family> drivers.
#pragma once

#include "edgeist/platform/stm32h5/cycle_timer.hpp"
#include "edgeist/platform/stm32h5/flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter, extended by the HAL millisecond tick.
using CycleTimer = edgeist::platform::stm32h5::CycleTimer;
// Checkpoint slots in the internal flash (8 KiB sectors, quad-word programming, ECC via NMI).
using FlashDriver = edgeist::platform::stm32h5::Stm32H5FlashDriver;

} // namespace edgeist::board
