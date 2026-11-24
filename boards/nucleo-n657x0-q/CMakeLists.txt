# NUCLEO-N657X0-Q (STM32N657X0, Cortex-M55, 600 MHz, no internal flash, 4.2 MiB AXI SRAM,
# Ethernet). The image runs from AXISRAM: loaded by the debugger in development boot
# (tools/n6_load.sh), or copied from the external flash by the loader in loader/ (boot from
# flash). Checkpoints are in the external NOR flash (XSPI2).
#
#   cmake --preset nucleo-n657x0-q-release
#   cmake --build --preset nucleo-n657x0-q-release
#
# Configured by hand, without STM32CubeMX: clock, pins, MPU and RIF are in board/board.c and
# network/ethernetif.c. The CPU flags come from the preset (EDGEIST_TARGET_CPU_FLAGS).
#
# Layout (the same in every boards/<name>):
#   startup/  vector table and reset handler, SystemInit, newlib stubs, linker scripts
#   board/    board_init(): clock, MPU, cache, console, LEDs (edgeist_board.h); HAL config
#   network/  Ethernet MAC + PHY as lwIP interface (edgeist_netif.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   drivers/  vendor code: ST HAL 1.4.0 (stm32n6xx-hal-driver), CMSIS device N6 1.4.0, CMSIS core
# See boards/README.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/nucleo-n657x0-q is firmware: configure with one of the nucleo-n657x0-q-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_drivers ${_board}/drivers)

edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/STM32N657X0_RAM.ld
    NETWORK lwip
)

# --- Vendor HAL (hardware abstraction only) ------------------------------------------------------
add_library(nucleo_n657x0_q_hal INTERFACE)
target_include_directories(nucleo_n657x0_q_hal INTERFACE
    ${_board}/board # stm32n6xx_hal_conf.h, board_hal.h
    ${_drivers}/STM32N6xx_HAL_Driver/Inc
    ${_drivers}/STM32N6xx_HAL_Driver/Inc/Legacy
    ${_drivers}/CMSIS/Device/ST/STM32N6xx/Include
    ${_drivers}/CMSIS/Include
    ${_drivers}/BSP/STM32N6xx_Nucleo # XSPI NOR (stm32n6xx_nucleo_xspi.h)
    ${_drivers}/BSP/Components/mx25um51245g
    ${PROJECT_SOURCE_DIR}/platform/stm32n6/include # nor_port.h, implemented in board/board_nor.c
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers # lan8742/inc/lan8742.h (LAN8742 PHY, shared by the ST boards)
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/inc
)
target_compile_definitions(nucleo_n657x0_q_hal INTERFACE USE_HAL_DRIVER STM32N657xx $<$<CONFIG:Debug>:DEBUG>)

set(_hal ${_drivers}/STM32N6xx_HAL_Driver/Src)
add_library(nucleo_n657x0_q_hal_objects OBJECT
    ${_hal}/stm32n6xx_hal.c
    ${_hal}/stm32n6xx_hal_cortex.c
    ${_hal}/stm32n6xx_hal_dma.c
    ${_hal}/stm32n6xx_hal_dma_ex.c
    ${_hal}/stm32n6xx_hal_eth.c
    ${_hal}/stm32n6xx_hal_eth_ex.c
    ${_hal}/stm32n6xx_hal_exti.c
    ${_hal}/stm32n6xx_hal_gpio.c
    ${_hal}/stm32n6xx_hal_pwr.c
    ${_hal}/stm32n6xx_hal_pwr_ex.c
    ${_hal}/stm32n6xx_hal_rcc.c
    ${_hal}/stm32n6xx_hal_rcc_ex.c
    ${_hal}/stm32n6xx_hal_uart.c
    ${_hal}/stm32n6xx_hal_uart_ex.c
    ${_hal}/stm32n6xx_hal_rif.c
    ${_hal}/stm32n6xx_hal_xspi.c
    ${_drivers}/BSP/STM32N6xx_Nucleo/stm32n6xx_nucleo_xspi.c
    ${_drivers}/BSP/Components/mx25um51245g/mx25um51245g.c
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742.c
)
target_link_libraries(nucleo_n657x0_q_hal_objects PUBLIC nucleo_n657x0_q_hal)
target_compile_options(nucleo_n657x0_q_hal_objects PRIVATE -w) # third-party code
set_target_properties(nucleo_n657x0_q_hal_objects PROPERTIES C_STANDARD 11)

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-nucleo-n657x0-q
    HAL_INTERFACE nucleo_n657x0_q_hal
    HAL_OBJECTS nucleo_n657x0_q_hal_objects
    PLATFORM stm32n6
    STARTUP_SOURCES
        ${_board}/startup/startup_stm32n657xx_fsbl.s
        ${_board}/startup/system_stm32n6xx_fsbl.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/sysmem.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/stm32n6xx_it.c
        ${_board}/board/stm32n6xx_hal_msp.c
        ${_board}/board/board_nor.c
    NETWORK_SOURCES
        ${_board}/network/ethernetif.c
        ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742_guard.c # our code: full warnings
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
)

# --- Boot loader (boot from flash) ------------------------------------------------------------------
# The FSBL the boot ROM starts in boot from flash: it copies the firmware from the external flash
# into AXISRAM1 and starts it (loader/loader.c). No Edgeist code. tools/n6_flash.sh signs it and
# writes it, together with the firmware image, to the external flash.
add_executable(edgeist-nucleo-n657x0-q-loader
    ${_board}/loader/loader.c
    ${_board}/board/board_nor.c
    ${_board}/startup/startup_stm32n657xx_fsbl.s
    ${_board}/startup/system_stm32n6xx_fsbl.c
    ${_board}/startup/syscalls.c
    ${_board}/startup/sysmem.c
    $<TARGET_OBJECTS:nucleo_n657x0_q_hal_objects>
)
target_link_libraries(edgeist-nucleo-n657x0-q-loader PRIVATE nucleo_n657x0_q_hal ${TOOLCHAIN_LINK_LIBRARIES})
target_link_options(edgeist-nucleo-n657x0-q-loader PRIVATE -T${_board}/loader/loader_fsbl.ld -Wl,--print-memory-usage)
set_target_properties(edgeist-nucleo-n657x0-q-loader PROPERTIES LINK_DEPENDS ${_board}/loader/loader_fsbl.ld)
add_custom_command(TARGET edgeist-nucleo-n657x0-q-loader POST_BUILD
    COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:edgeist-nucleo-n657x0-q-loader> ${CMAKE_CURRENT_BINARY_DIR}/edgeist-nucleo-n657x0-q-loader.bin
    VERBATIM)
add_dependencies(edgeist-nucleo-n657x0-q edgeist-nucleo-n657x0-q-loader)
