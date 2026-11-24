// Heltec WiFi Kit 8 (HTIT-W8266): the Edgeist drivers of this board's chip (platform/esp8266).
//
// The shared application (boards/common/app) uses only these names, so it does not depend
// on the chip family.
#pragma once

#include "edgeist/platform/esp8266/cycle_timer.hpp"
#include "edgeist/platform/esp8266/flash_driver.hpp"

namespace edgeist::board {

// CCOUNT of the Xtensa L106 core, extended by the SDK's microsecond clock.
using CycleTimer = edgeist::platform::esp8266::CycleTimer;
// Checkpoint slots in the "edgeist" partition of partitions.csv (4 KiB sectors).
using FlashDriver = edgeist::platform::esp8266::Esp8266FlashDriver;

} // namespace edgeist::board
