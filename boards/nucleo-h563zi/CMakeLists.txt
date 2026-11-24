# NUCLEO-H563ZI (STM32H563ZI, Cortex-M33, 250 MHz, 2 MiB flash, 640 KiB RAM, Ethernet).
#
#   cmake --preset nucleo-h563zi-release
#   cmake --build --preset nucleo-h563zi-release
#
# Layout (the same in every boards/<name>):
#   startup/  vector table and reset handler, SystemInit, newlib stubs, linker scripts
#   board/    board_init(): clock, MPU, cache, console, LEDs (edgeist_board.h); HAL config
#   network/  Ethernet MAC + PHY as lwIP interface (edgeist_netif.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   drivers/  vendor code: ST HAL, CMSIS, NUCLEO BSP
# See boards/README.md and doc/stm32h563zi.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/nucleo-h563zi is firmware: configure with one of the nucleo-h563zi-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_drivers ${_board}/drivers)

edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/STM32H563xx_FLASH.ld # STM32H563xx_RAM.ld loads the firmware into RAM for debugging
    NETWORK lwip
)

# --- Vendor HAL (hardware abstraction only) ------------------------------------------------------
add_library(nucleo_h563zi_hal INTERFACE)
target_include_directories(nucleo_h563zi_hal INTERFACE
    ${_board}/board # stm32h5xx_hal_conf.h, stm32h5xx_nucleo_conf.h, board_hal.h
    ${_drivers}/STM32H5xx_HAL_Driver/Inc
    ${_drivers}/STM32H5xx_HAL_Driver/Inc/Legacy
    ${_drivers}/CMSIS/Device/ST/STM32H5xx/Include
    ${_drivers}/CMSIS/Include
    ${_drivers}/BSP/STM32H5xx_Nucleo
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers # lan8742/inc/lan8742.h (LAN8742 PHY, shared by the ST boards)
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/inc
)
target_compile_definitions(nucleo_h563zi_hal INTERFACE USE_HAL_DRIVER STM32H563xx $<$<CONFIG:Debug>:DEBUG>)

set(_hal ${_drivers}/STM32H5xx_HAL_Driver/Src)
add_library(nucleo_h563zi_hal_objects OBJECT
    ${_hal}/stm32h5xx_hal.c
    ${_hal}/stm32h5xx_hal_cortex.c
    ${_hal}/stm32h5xx_hal_dma.c
    ${_hal}/stm32h5xx_hal_dma_ex.c
    ${_hal}/stm32h5xx_hal_eth.c
    ${_hal}/stm32h5xx_hal_eth_ex.c
    ${_hal}/stm32h5xx_hal_exti.c
    ${_hal}/stm32h5xx_hal_flash.c
    ${_hal}/stm32h5xx_hal_flash_ex.c
    ${_hal}/stm32h5xx_hal_gpio.c
    ${_hal}/stm32h5xx_hal_icache.c
    ${_hal}/stm32h5xx_hal_pwr.c
    ${_hal}/stm32h5xx_hal_pwr_ex.c
    ${_hal}/stm32h5xx_hal_rcc.c
    ${_hal}/stm32h5xx_hal_rcc_ex.c
    ${_hal}/stm32h5xx_hal_uart.c
    ${_hal}/stm32h5xx_hal_uart_ex.c
    ${_drivers}/BSP/STM32H5xx_Nucleo/stm32h5xx_nucleo.c
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742.c
)
target_link_libraries(nucleo_h563zi_hal_objects PUBLIC nucleo_h563zi_hal)
target_compile_options(nucleo_h563zi_hal_objects PRIVATE -w) # third-party code
set_target_properties(nucleo_h563zi_hal_objects PROPERTIES C_STANDARD 11)

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-nucleo-h563zi
    HAL_INTERFACE nucleo_h563zi_hal
    HAL_OBJECTS nucleo_h563zi_hal_objects
    PLATFORM stm32h5
    STARTUP_SOURCES
        ${_board}/startup/startup_stm32h563xx.s
        ${_board}/startup/system_stm32h5xx.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/sysmem.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/stm32h5xx_it.c
        ${_board}/board/stm32h5xx_hal_msp.c
    NETWORK_SOURCES
        ${_board}/network/ethernetif.c
        ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742_guard.c # our code: full warnings
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
)
