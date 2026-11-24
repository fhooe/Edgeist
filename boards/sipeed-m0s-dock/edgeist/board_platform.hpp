// Sipeed M0S Dock: the Edgeist drivers of this board's chip (platform/bl616).
#pragma once

#include "edgeist/platform/bl616/cycle_timer.hpp"
#include "edgeist/platform/bl616/flash_driver.hpp"

namespace edgeist::board {

// mcycle/mcycleh of the E907 (64 bits, no wrap).
using CycleTimer = edgeist::platform::bl616::CycleTimer;
// Checkpoint slots in the SPI NOR flash of the M0S module, through Bouffalo's flash driver
// (board/board_flash.c); 4 KiB sectors, 4-byte program unit, read in place through the cache.
using FlashDriver = edgeist::platform::bl616::Bl616FlashDriver;

} // namespace edgeist::board
