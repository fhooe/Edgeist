// FRDM-MCXN947: the Edgeist drivers of this board's chip (platform/mcxn).
#pragma once

#include "edgeist/platform/mcxn/cycle_timer.hpp"
#include "edgeist/platform/mcxn/flash_driver.hpp"

namespace edgeist::board {

// DWT cycle counter, extended by board_millis().
using CycleTimer = edgeist::platform::mcxn::CycleTimer;
// Checkpoint slots in the internal flash through the boot-ROM flash driver (8 KiB sectors,
// 16-byte phrases, ECC errors reported as status).
using FlashDriver = edgeist::platform::mcxn::McxnFlashDriver;

} // namespace edgeist::board
