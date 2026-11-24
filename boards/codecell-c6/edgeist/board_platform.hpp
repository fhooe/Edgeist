// Microbots CodeCell C6: the Edgeist drivers of this board's chip (platform/esp32, which serves
// every ESP32 chip on ESP-IDF, the RISC-V ESP32-C6 included).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family.
#pragma once

#include "edgeist/platform/esp32/cycle_timer.hpp"
#include "edgeist/platform/esp32/flash_driver.hpp"

namespace edgeist::board {

// The cycle counter of the RISC-V core, extended by esp_timer's microsecond clock.
using CycleTimer = edgeist::platform::esp32::CycleTimer;
// Checkpoint slots in the "edgeist" partition of partitions.csv (4 KiB sectors).
using FlashDriver = edgeist::platform::esp32::Esp32FlashDriver;

} // namespace edgeist::board
