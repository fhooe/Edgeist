# edgeist::platform_bl616: checkpoints in the SPI NOR flash (Bl616FlashDriver over bl616_port.h)
# and the cycle timer for Bouffalo Lab BL616/BL618 devices (RISC-V, T-Head E907). The flash
# operations come from the board (bl616_port.h, implemented with Bouffalo's drivers), so this
# library needs no vendor headers.
add_library(edgeist_platform_bl616 STATIC
    src/cycle_timer.cpp
    src/flash_driver.cpp
)
add_library(edgeist::platform_bl616 ALIAS edgeist_platform_bl616)
target_include_directories(edgeist_platform_bl616 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_bl616 PUBLIC edgeist::runtime)
edgeist_apply_common_options(edgeist_platform_bl616)
