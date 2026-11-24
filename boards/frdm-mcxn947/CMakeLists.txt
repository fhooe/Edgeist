# FRDM-MCXN947 (NXP MCXN947, Cortex-M33 core 0 at 150 MHz, 2 MiB flash, 416 KiB RAM used,
# Ethernet with LAN8741A PHY).
#
#   cmake --preset frdm-mcxn947-release
#   cmake --build --preset frdm-mcxn947-release
#
# Configured by hand on the MCUXpresso SDK drivers, without the MCUXpresso Config Tools: clock
# and pins are in board/board.c and network/ethernetif.c; sensors and camera in board/.
#
# Layout (the same in every boards/<name>):
#   startup/  vector table and reset handler, SystemInit, newlib stubs, linker script
#   board/    board_init(): clock, tick, console, LEDs (edgeist_board.h); fault handlers;
#             sensors (edgeist_sensors.h: P3T1755DP on I3C1, touch pad on TSI0) and camera
#             (edgeist_camera.h: OV7675 through the SmartDMA, not tested on the board yet)
#   network/  ENET + PHY as lwIP interface (edgeist_netif.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   drivers/  vendor code: MCUXpresso SDK subset (device, drivers, boot-ROM flash API, SmartDMA
#             camera firmware), CMSIS core
# See boards/README.md and boards/frdm-mcxn947/README.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/frdm-mcxn947 is firmware: configure with one of the frdm-mcxn947-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_dev ${_board}/drivers/MCXN947)
set(_sdk ${_board}/drivers/mcuxsdk)
set(_common_drivers ${EDGEIST_BOARDS_COMMON_DIR}/drivers)

# The camera application: frames of 64 x 48 (the two QVGA frames of the capture take 300 KiB of the
# 416 KiB RAM, from the heap; the model's input is cut from the middle of these frames).
set(EDGEIST_BOARD_CAMERA_SIZE "64x48" CACHE STRING "camera: size of the camera's frames, <width>x<height> (the model's input is cut from their middle and scaled)")
edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/MCXN947_flash.ld
    NETWORK lwip
)

# --- Vendor SDK (hardware abstraction only) ------------------------------------------------------
add_library(frdm_mcxn947_hal INTERFACE)
target_include_directories(frdm_mcxn947_hal INTERFACE
    ${_board}/board # board_hal.h
    ${_dev}
    ${_dev}/periph
    ${_dev}/drivers
    ${_dev}/drivers/romapi/flash
    ${_sdk}/common
    ${_sdk}/gpio
    ${_sdk}/port
    ${_sdk}/lpflexcomm
    ${_sdk}/mcx_spc
    ${_sdk}/mcx_enet
    ${_sdk}/smartdma
    ${_board}/drivers/CMSIS/Include
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers # lan8742/inc/lan8742.h (register-compatible with the LAN8741A)
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/inc
)
target_compile_definitions(frdm_mcxn947_hal INTERFACE CPU_MCXN947VDF_cm33_core0 $<$<CONFIG:Debug>:DEBUG>)

add_library(frdm_mcxn947_hal_objects OBJECT
    ${_dev}/drivers/fsl_clock.c
    ${_dev}/drivers/fsl_reset.c
    ${_dev}/drivers/romapi/flash/src/fsl_flash.c
    ${_sdk}/common/fsl_common.c
    ${_sdk}/common/fsl_common_arm.c
    ${_sdk}/gpio/fsl_gpio.c
    ${_sdk}/lpflexcomm/fsl_lpflexcomm.c
    ${_sdk}/lpflexcomm/fsl_lpuart.c
    ${_sdk}/mcx_spc/fsl_spc.c
    ${_sdk}/mcx_enet/fsl_enet.c
    ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742.c
)
target_link_libraries(frdm_mcxn947_hal_objects PUBLIC frdm_mcxn947_hal)
target_compile_options(frdm_mcxn947_hal_objects PRIVATE -w) # third-party code
set_target_properties(frdm_mcxn947_hal_objects PROPERTIES C_STANDARD 11)

# The SDK startup code: clear .bss, then __libc_init_array() and main() (the __ATOLLIC__ path).
set_source_files_properties(${_board}/startup/startup_MCXN947_cm33_core0.S PROPERTIES
    COMPILE_DEFINITIONS "__STARTUP_CLEAR_BSS;__ATOLLIC__")

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-frdm-mcxn947
    HAL_INTERFACE frdm_mcxn947_hal
    HAL_OBJECTS frdm_mcxn947_hal_objects
    PLATFORM mcxn
    STARTUP_SOURCES
        ${_board}/startup/startup_MCXN947_cm33_core0.S
        ${_board}/startup/system_MCXN947_cm33_core0.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/sysmem.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/exceptions.c
    NETWORK_SOURCES
        ${_board}/network/ethernetif.c
        ${EDGEIST_BOARDS_COMMON_DIR}/drivers/lan8742/src/lan8742_guard.c # our code: full warnings
    SENSOR_SOURCES
        ${_board}/board/sensors.c
        ${_board}/board/board_i3c.c
        ${_board}/board/touch.c
    CAMERA_SOURCES
        ${_board}/board/camera.c
        ${_board}/board/dvp.c
        ${_board}/board/board_lpi2c.c
        ${_common_drivers}/ov7675/ov7675.c
        ${_sdk}/smartdma/fsl_smartdma_fw.c
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
        ${_common_drivers}/sensor_i2c
        ${_common_drivers}/ov7675
)
set_source_files_properties(
    ${_board}/board/sensors.c ${_board}/board/board_i3c.c ${_board}/board/touch.c
    ${_board}/board/camera.c ${_board}/board/dvp.c ${_board}/board/board_lpi2c.c ${_common_drivers}/ov7675/ov7675.c
    PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra")
# NXP's SmartDMA camera firmware (BSD-3-Clause), as distributed: it includes the SDK's fsl_smartdma.h,
# whose driver is not used here; board/stand-in has what it needs from it (SMARTDMA_HandleIRQ, board/dvp.c).
set_source_files_properties(${_sdk}/smartdma/fsl_smartdma_fw.c PROPERTIES
    INCLUDE_DIRECTORIES ${_board}/board/stand-in COMPILE_OPTIONS "-w")
