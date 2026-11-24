# NUCLEO-F767ZI (STM32F767ZI, Cortex-M7, 216 MHz, 2 MiB flash, 512 KiB RAM, Ethernet).
#
#   cmake --preset nucleo-f767zi-release
#   cmake --build --preset nucleo-f767zi-release
#
# Configured by hand, without STM32CubeMX: clock, pins and MPU are in board/board.c and
# network/ethernetif.c. The CPU flags come from the preset (EDGEIST_TARGET_CPU_FLAGS).
#
# Layout (the same in every boards/<name>):
#   startup/  vector table and reset handler, SystemInit, newlib stubs, linker scripts
#   board/    board_init(): clock, MPU, cache, console, LEDs (edgeist_board.h); HAL config
#   network/  Ethernet MAC + PHY as lwIP interface (edgeist_netif.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   drivers/  vendor code: ST HAL 1.3.3 (stm32f7xx-hal-driver), CMSIS device 1.2.9, CMSIS core
# See boards/README.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/nucleo-f767zi is firmware: configure with one of the nucleo-f767zi-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_drivers ${_board}/drivers)

edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/STM32F767ZI_FLASH.ld
    NETWORK lwip
)

# --- Vendor HAL (hardware abstraction only) ------------------------------------------------------
add_library(nucleo_f767zi_hal INTERFACE)
target_include_directories(nucleo_f767zi_hal INTERFACE
    ${_board}/board # stm32f7xx_hal_conf.h, board_hal.h
    ${_drivers}/STM32F7xx_HAL_Driver/Inc
    ${_drivers}/STM32F7xx_HAL_Driver/Inc/Legacy
    ${_drivers}/CMSIS/Device/ST/STM32F7xx/Include
    ${_drivers}/CMSIS/Include
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers # lan8742/inc/lan8742.h (LAN8742 PHY, shared by the ST boards)
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/inc
)
target_compile_definitions(nucleo_f767zi_hal INTERFACE USE_HAL_DRIVER STM32F767xx $<$<CONFIG:Debug>:DEBUG>)

set(_hal ${_drivers}/STM32F7xx_HAL_Driver/Src)
add_library(nucleo_f767zi_hal_objects OBJECT
    ${_hal}/stm32f7xx_hal.c
    ${_hal}/stm32f7xx_hal_cortex.c
    ${_hal}/stm32f7xx_hal_dma.c
    ${_hal}/stm32f7xx_hal_dma_ex.c
    ${_hal}/stm32f7xx_hal_eth.c
    ${_hal}/stm32f7xx_hal_exti.c
    ${_hal}/stm32f7xx_hal_flash.c
    ${_hal}/stm32f7xx_hal_flash_ex.c
    ${_hal}/stm32f7xx_hal_gpio.c
    ${_hal}/stm32f7xx_hal_pwr.c
    ${_hal}/stm32f7xx_hal_pwr_ex.c
    ${_hal}/stm32f7xx_hal_rcc.c
    ${_hal}/stm32f7xx_hal_rcc_ex.c
    ${_hal}/stm32f7xx_hal_uart.c
    ${_hal}/stm32f7xx_hal_uart_ex.c
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742.c
)
target_link_libraries(nucleo_f767zi_hal_objects PUBLIC nucleo_f767zi_hal)
target_compile_options(nucleo_f767zi_hal_objects PRIVATE -w) # third-party code
set_target_properties(nucleo_f767zi_hal_objects PROPERTIES C_STANDARD 11)

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-nucleo-f767zi
    HAL_INTERFACE nucleo_f767zi_hal
    HAL_OBJECTS nucleo_f767zi_hal_objects
    PLATFORM stm32f7
    STARTUP_SOURCES
        ${_board}/startup/startup_stm32f767xx.s
        ${_board}/startup/system_stm32f7xx.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/sysmem.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/stm32f7xx_it.c
        ${_board}/board/stm32f7xx_hal_msp.c
    NETWORK_SOURCES
        ${_board}/network/ethernetif.c
        ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742_guard.c # our code: full warnings
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
)
