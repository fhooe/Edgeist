// Raspberry Pi Zero W: the Edgeist drivers of this board (platform/linux).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family or the operating system.
#pragma once

#include "edgeist/platform/linux/cycle_timer.hpp"
#include "edgeist/platform/linux/flash_driver.hpp"

namespace edgeist::board {

// The monotonic clock of Linux; cycles at the core clock of cpufreq (1 GHz).
using CycleTimer = edgeist::platform::linux_os::CycleTimer;
// Checkpoint slots in the storage file of the board (4 KiB sectors, written through to the SD card).
using FlashDriver = edgeist::platform::linux_os::LinuxFlashDriver;

} // namespace edgeist::board
