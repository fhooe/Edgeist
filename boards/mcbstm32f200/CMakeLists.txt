# Firmware for the Keil MCBSTM32F200 (STM32F207IGH6: Cortex-M3, 120 MHz, 1 MiB flash, 128 KiB
# SRAM, Ethernet with an ST802RT1A or KSZ8081RNA PHY), on the STM32F2 HAL.
#
#   cmake --preset mcbstm32f200-release && cmake --build --preset mcbstm32f200-release
#
# Everything board-specific is in this directory (startup/, board/, network/, edgeist/,
# drivers/, tools/); the application, main() and the network layer are shared
# (boards/common, see boards/README.md).
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/mcbstm32f200 is firmware: configure with one of the mcbstm32f200-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_drivers ${_board}/drivers)

# 128 KiB of RAM: the arena of the default application is what its MNIST model needs for full
# training (47120 bytes, doc/memory_budget.md) rounded up, not the 256 KiB of the other boards.
edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/STM32F207IG_FLASH.ld
    NETWORK lwip
    ARENA_BYTES 47616
)

# --- Vendor HAL (STMicroelectronics): an interface target with the include paths and defines,
#     and the sources as an OBJECT library. Not a static library: the linker would then leave out
#     objects whose symbols are only referenced weakly (startup/syscalls.c: __io_putchar) ----------
add_library(mcbstm32f200_hal INTERFACE)
target_include_directories(mcbstm32f200_hal INTERFACE
    ${_board}/board # stm32f2xx_hal_conf.h, board_hal.h
    ${_drivers}/STM32F2xx_HAL_Driver/Inc
    ${_drivers}/STM32F2xx_HAL_Driver/Inc/Legacy
    ${_drivers}/CMSIS/Device/ST/STM32F2xx/Include
    ${_drivers}/CMSIS/Include
)
target_compile_definitions(mcbstm32f200_hal INTERFACE USE_HAL_DRIVER STM32F207xx $<$<CONFIG:Debug>:DEBUG>)

set(_hal ${_drivers}/STM32F2xx_HAL_Driver/Src)
add_library(mcbstm32f200_hal_objects OBJECT
    ${_hal}/stm32f2xx_hal.c
    ${_hal}/stm32f2xx_hal_cortex.c
    ${_hal}/stm32f2xx_hal_dma.c
    ${_hal}/stm32f2xx_hal_exti.c
    ${_hal}/stm32f2xx_hal_flash.c
    ${_hal}/stm32f2xx_hal_flash_ex.c
    ${_hal}/stm32f2xx_hal_gpio.c
    ${_hal}/stm32f2xx_hal_pwr.c
    ${_hal}/stm32f2xx_hal_pwr_ex.c
    ${_hal}/stm32f2xx_hal_rcc.c
    ${_hal}/stm32f2xx_hal_rcc_ex.c
)
target_link_libraries(mcbstm32f200_hal_objects PUBLIC mcbstm32f200_hal)
target_compile_options(mcbstm32f200_hal_objects PRIVATE -w) # third-party code
set_target_properties(mcbstm32f200_hal_objects PROPERTIES C_STANDARD 11)

# --- The firmware ------------------------------------------------------------------------------------
# 128 KiB of RAM: a smaller lwIP heap and pbuf pool than the shared defaults (14 KiB, 16). In a
# cluster the lwip_tcp transport keeps one TCP receive window per peer (g_rx_storage of the
# application) next to the full trainable image: there the window is two segments instead of
# four (with four peers 11.7 instead of 23.4 KiB). Build a cluster node with a small arena too,
# e.g. -DEDGEIST_BOARD_ARENA_BYTES=8192 (a worker needs about 2 KiB).
set(_mcb_lwip_definitions MEM_SIZE=6144 PBUF_POOL_SIZE=8)
if(EDGEIST_BOARD_PEERS)
    list(APPEND _mcb_lwip_definitions TCP_WND=2920)
endif()

edgeist_firmware(
    TARGET edgeist-mcbstm32f200
    HAL_INTERFACE mcbstm32f200_hal
    HAL_OBJECTS mcbstm32f200_hal_objects
    PLATFORM stm32f2
    STARTUP_SOURCES
        ${_board}/startup/startup_stm32f207xx.s
        ${_board}/startup/system_stm32f2xx.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/sysmem.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/display.c
        ${_board}/board/font8x13.c
        ${_board}/board/rtt_console.c
        ${_board}/board/stm32f2xx_it.c
    NETWORK_SOURCES
        ${_board}/network/ethernetif.c
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
    LWIP_DEFINITIONS ${_mcb_lwip_definitions}
)

# What the display shows: the classes the models of the network recognise ("results"), or a log
# of the status lines ("status", as until November 2026).
edgeist_display_setting(_mcb_display_status)
set_source_files_properties(${_board}/board/board.c PROPERTIES COMPILE_DEFINITIONS "BOARD_DISPLAY_STATUS=${_mcb_display_status}")
