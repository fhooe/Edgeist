# Sipeed M0S Dock: the M0S module (Bouffalo Lab BL616: T-Head E907 RISC-V core with FPU at 320 MHz,
# 320 KiB OCRAM + 160 KiB WRAM, WLAN 6 / Bluetooth LE / 802.15.4, 4 MiB SPI NOR flash) on a carrier
# with USB-C (the chip's own USB 2.0 device), two red LEDs and the BOOT key.
#
#   cmake --preset sipeed-m0s-dock-release
#   cmake --build --preset sipeed-m0s-dock-release
#   python3 boards/sipeed-m0s-dock/tools/flash.py build/sipeed-m0s-dock-release/boards/sipeed-m0s-dock/edgeist-sipeed-m0s-dock.flash.bin
#
# Configured by hand, without a configurator: startup code, linker script and boot header in
# startup/; clocks, LEDs, console (USB serial port, UART0) and FreeRTOS in board/; the board's RF
# parameters and the WLAN radio in network/. The CPU flags come from the preset (EDGEIST_TARGET_CPU_FLAGS).
#
# Layout (the same in every boards/<name>):
#   startup/  reset code, core set-up, trap handling, Picolibc glue, boot header, linker script
#   board/    board_init(): clocks, LEDs, console (USB CDC ACM, UART0), flash port, FreeRTOS
#   network/  the WLAN radio of the board (edgeist_netif_wlan.h) and its RF parameters
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   drivers/  vendor code: parts of Bouffalo SDK 2.3.39 (drivers/bouffalo_sdk, same paths as in the
#             SDK; see README.md) and the SDK options they are built with (drivers/bouffalo_config.h)
#   tools/    boot header post-processing, flashing through the boot ROM, console
# See boards/README.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/sipeed-m0s-dock is firmware: configure with one of the sipeed-m0s-dock-* presets")
endif()
cmake_minimum_required(VERSION 3.24) # $<LINK_GROUP:RESCAN,...> for the vendor libraries

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_sdk ${_board}/drivers/bouffalo_sdk)
set(EDGEIST_BOARD_WLAN ON CACHE BOOL "Sipeed M0S Dock: use the WLAN (OFF: a firmware without network)")
if(EDGEIST_BOARD_WLAN)
    set(_network bouffalo)
else()
    set(_network none)
endif()

edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/sipeed_m0s_dock.ld
    NETWORK ${_network}
    # 320 KiB of OCRAM shared with FreeRTOS, lwIP and the WLAN driver: the arena of the CodeCell C6
    # (same class of chip) holds the default model.
    ARENA_BYTES 65536
)
if(EDGEIST_BOARD_WLAN)
    edgeist_wlan_config(${_board}) # edgeist_wlan_config.h: the WLAN the board joins
endif()

# --- Vendor code: include paths and defines (hardware abstraction only) --------------------------
# sipeed_m0s_dock_headers: what compiling against the vendor code needs; sipeed_m0s_dock_hal (below):
# that plus the vendor libraries, for the firmware.
add_library(sipeed_m0s_dock_headers INTERFACE)
target_include_directories(sipeed_m0s_dock_headers INTERFACE
    ${_board}/board # FreeRTOSConfig.h, usb_config.h, board_hal.h
    ${_board}/drivers # bouffalo_config.h
)
# The SDK's headers as system headers: our warning set stays on our code.
target_include_directories(sipeed_m0s_dock_headers SYSTEM INTERFACE
    ${_sdk}/drivers/lhal/include
    ${_sdk}/drivers/lhal/include/arch
    ${_sdk}/drivers/lhal/include/arch/risc-v/t-head
    ${_sdk}/drivers/lhal/include/arch/risc-v/t-head/Core/Include
    ${_sdk}/drivers/lhal/config/bl616
    ${_sdk}/drivers/lhal/src/flash
    ${_sdk}/drivers/soc/bl616/std/include
    ${_sdk}/drivers/soc/bl616/std/include/hardware
    ${_sdk}/components/os/freertos/include
    ${_sdk}/components/mm # mm.h: Bouffalo's heap interface, implemented in board/board_heap.c
    ${_sdk}/components/os/freertos/portable/GCC/RISC-V/common
    ${_sdk}/components/os/freertos/portable/GCC/RISC-V/common/chip_specific_extensions/RV32I_CLINT_no_extensions
    ${_sdk}/components/usb/cherryusb
    ${_sdk}/components/usb/cherryusb/common
    ${_sdk}/components/usb/cherryusb/core
    ${_sdk}/components/usb/cherryusb/class/cdc
    ${_sdk}/components/usb/cherryusb/class/hub # the host side of the USB driver, compiled, not used
    ${_sdk}/components/usb/cherryusb/port/ehci
    ${PROJECT_SOURCE_DIR}/platform/bl616/include # bl616_port.h, implemented in board/
)
target_compile_definitions(sipeed_m0s_dock_headers INTERFACE
    BL616 ARCH_RISCV BFLB_USE_HAL_DRIVER BFLB_USE_ROM_DRIVER CONFIG_IRQ_NUM=80
    BFLB_USE_PICOLIBC=1
    # The FreeRTOS port of the SDK: interrupts other than its tick go to interrupt_entry()
    # (startup/interrupt.c).
    portasmHANDLE_INTERRUPT=interrupt_entry default_interrupt_handler=freertos_risc_v_trap_handler
)

# The SDK's C code: built as Bouffalo builds it (GNU C99, short enums as in its binary libraries, no
# jump tables: code that runs from RAM while the flash is busy must not read tables from the flash;
# no built-in functions: at -O2 GCC would turn the loops of that code, arch_memset() among them, into
# calls of memset() and memcpy(), which lie in the flash; aligned accesses only: the core handles a
# misaligned access in hardware only in the cached memory, and this code reads the WLAN's frames in
# the uncached WRAM, where it is a fault (with -mno-strict-align the chip restarted at the first scan
# of the WLAN), with its options (bouffalo_config.h) in front and errno through __errno().
# GCC 14 makes some old C mistakes errors; the SDK turns them back into warnings (its compiler_flags).
set(_sdk_c_options -std=gnu99 -fshort-enums -fno-jump-tables -fno-builtin -mstrict-align -fno-common -fms-extensions -fstrict-volatile-bitfields
    "SHELL:-include ${_board}/drivers/bouffalo_config.h" -w
    -Wno-error=implicit-function-declaration -Wno-error=int-conversion -Wno-error=incompatible-pointer-types
    -Wno-error=return-mismatch -Wno-error=declaration-missing-parameter-type)
# APP_VER_*: the version Bouffalo's code records for the application (its version block, bflb_common.c).
set(_sdk_c_definitions __PICOLIBC_ERRNO_FUNCTION=__errno APP_VER_X=2 APP_VER_Y=1 APP_VER_Z=0)

# --- Chip drivers (LHAL, BL616 standard drivers on the ROM), FreeRTOS, CherryUSB ------------------
add_library(sipeed_m0s_dock_drivers STATIC
    ${_sdk}/drivers/soc/bl616/std/src/bl616_romapi_e907.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_romapi_patch.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_clock.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_common.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_ef_cfg.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_tzc_sec.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_mfg_efuse.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_mfg_flash.c
    ${_sdk}/drivers/soc/bl616/std/src/bl616_mfg_media.c
    ${_sdk}/drivers/soc/bl616/std/port/bl616_clock.c
    ${_sdk}/drivers/soc/bl616/std/port/bl616_gpio.c
    ${_sdk}/drivers/soc/bl616/std/port/bl616_reset.c
    ${_sdk}/drivers/lhal/config/bl616/device_table.c
    ${_sdk}/drivers/lhal/src/bflb_clock.c
    ${_sdk}/drivers/lhal/src/bflb_common.c
    ${_sdk}/drivers/lhal/src/bflb_ef_ctrl.c
    ${_sdk}/drivers/lhal/src/bflb_flash.c
    ${_sdk}/drivers/lhal/src/bflb_gpio.c
    ${_sdk}/drivers/lhal/src/bflb_irq.c
    ${_sdk}/drivers/lhal/src/bflb_l1c.c
    ${_sdk}/drivers/lhal/src/bflb_mtimer.c
    ${_sdk}/drivers/lhal/src/bflb_rtc.c
    ${_sdk}/drivers/lhal/src/bflb_rv_privilege.c
    ${_sdk}/drivers/lhal/src/bflb_sec_trng.c
    ${_sdk}/drivers/lhal/src/bflb_uart.c
    ${_sdk}/drivers/lhal/src/bflb_usb_v2.c
    ${_sdk}/drivers/lhal/src/flash/bflb_sf_cfg.c
    ${_sdk}/drivers/lhal/src/flash/bflb_sf_ctrl.c
    ${_sdk}/drivers/lhal/src/flash/bflb_sflash.c
    ${_sdk}/drivers/lhal/src/flash/bflb_xip_sflash.c
    ${_sdk}/components/os/freertos/tasks.c
    ${_sdk}/components/os/freertos/queue.c
    ${_sdk}/components/os/freertos/list.c
    ${_sdk}/components/os/freertos/timers.c
    ${_sdk}/components/os/freertos/event_groups.c
    ${_sdk}/components/os/freertos/stream_buffer.c
    ${_sdk}/components/os/freertos/portable/MemMang/heap_3.c
    ${_sdk}/components/os/freertos/portable/GCC/RISC-V/common/port.c
    ${_sdk}/components/os/freertos/portable/GCC/RISC-V/common/portASM.S
    ${_sdk}/components/usb/cherryusb/core/usbd_core.c
    ${_sdk}/components/usb/cherryusb/class/cdc/usbd_cdc_acm.c
)
target_link_libraries(sipeed_m0s_dock_drivers PUBLIC sipeed_m0s_dock_headers)
target_compile_options(sipeed_m0s_dock_drivers PRIVATE $<$<COMPILE_LANGUAGE:C>:${_sdk_c_options}>)
target_compile_definitions(sipeed_m0s_dock_drivers PRIVATE ${_sdk_c_definitions})

# edgeist_firmware() links the objects of an OBJECT library in full; the vendor code comes as static
# libraries (only what is used is linked), so the OBJECT library holds the board's RF parameters,
# which nothing references by symbol (the RF driver finds them through the linker script).
add_library(sipeed_m0s_dock_hal_objects OBJECT ${_board}/network/rf_params.c)
target_link_libraries(sipeed_m0s_dock_hal_objects PUBLIC sipeed_m0s_dock_headers)
set(_vendor_libraries sipeed_m0s_dock_drivers)

set(_network_sources)
if(EDGEIST_BOARD_WLAN)
    include(${_board}/drivers/bouffalo_wlan.cmake) # sipeed_m0s_dock_wlan: lwIP, WLAN driver, wpa_supplicant, mbedTLS
    list(APPEND _vendor_libraries sipeed_m0s_dock_wlan sipeed_m0s_dock_mbedtls)
    set(_network_sources ${_board}/network/network.c)
endif()

# The vendor libraries call each other (and the board code calls them): one group the linker
# searches until nothing is missing.
# (CMake knows the RESCAN group only for some platforms; GNU ld's --start-group does it.)
foreach(_lang C CXX)
    set(CMAKE_${_lang}_LINK_GROUP_USING_RESCAN "LINKER:--start-group" "LINKER:--end-group")
    set(CMAKE_${_lang}_LINK_GROUP_USING_RESCAN_SUPPORTED TRUE)
endforeach()
string(JOIN "," _vendor_group ${_vendor_libraries} ${_bouffalo_binary_libraries})
add_library(sipeed_m0s_dock_hal INTERFACE)
target_link_libraries(sipeed_m0s_dock_hal INTERFACE sipeed_m0s_dock_headers "$<LINK_GROUP:RESCAN,${_vendor_group}>")
if(EDGEIST_BOARD_WLAN)
    # The network layer (boards/common/network/bouffalo) compiles against the WLAN stack's headers.
    target_link_libraries(sipeed_m0s_dock_hal INTERFACE sipeed_m0s_dock_wlan_headers)
endif()

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-sipeed-m0s-dock
    HAL_INTERFACE sipeed_m0s_dock_hal
    HAL_OBJECTS sipeed_m0s_dock_hal_objects
    PLATFORM bl616
    STARTUP_SOURCES
        ${_board}/startup/start.S
        ${_board}/startup/system.c
        ${_board}/startup/interrupt.c
        ${_board}/startup/syscalls.c
        ${_board}/startup/libc_string.c
        ${_board}/startup/fw_header.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/board_flash.c
        ${_board}/board/board_rtos.c
        ${_board}/board/board_heap.c
        ${_board}/board/usb_console.c
    NETWORK_SOURCES ${_network_sources}
    BOARD_INCLUDES
        ${_board}/board
        ${_board}/edgeist
        ${_board}/network
)
set(_own_c_sources
    ${_board}/startup/system.c ${_board}/startup/interrupt.c ${_board}/startup/syscalls.c ${_board}/startup/fw_header.c
    ${_board}/board/board.c ${_board}/board/board_flash.c ${_board}/board/board_rtos.c ${_board}/board/board_heap.c ${_board}/board/usb_console.c
    ${_network_sources})
# Our C code meets the SDK's headers: the same enum size and bit-field access, and our warnings. Like
# the SDK's code it works on the hardware and the uncached buffers (USB, the console's buffer in the
# WRAM): aligned accesses only. (The Edgeist code keeps -mno-strict-align of EDGEIST_TARGET_CPU_FLAGS:
# its tensors lie in the cached RAM and the flash.)
set_source_files_properties(${_own_c_sources} PROPERTIES COMPILE_OPTIONS "-fshort-enums;-fstrict-volatile-bitfields;-mstrict-align;-Wall;-Wextra")
# The flash's set-up runs from RAM while the flash cannot be read (board_flash_init()): no jump tables or
# lookup tables of switches, no calls of memset() or memcpy() made by the compiler; all of them would lie
# in the flash.
set_source_files_properties(${_board}/board/board_flash.c PROPERTIES COMPILE_OPTIONS
    "-fshort-enums;-fstrict-volatile-bitfields;-mstrict-align;-Wall;-Wextra;-fno-jump-tables;-fno-tree-switch-conversion;-fno-builtin;-fno-tree-loop-distribute-patterns")
# memcpy(), memmove(), memset() in place of Picolibc's: the compiler must not turn their loops back
# into calls of themselves, and they copy from and to the uncached memory as well.
set_source_files_properties(${_board}/startup/libc_string.c PROPERTIES COMPILE_OPTIONS "-fno-builtin;-fno-tree-loop-distribute-patterns;-mstrict-align;-Wall;-Wextra")
if(EDGEIST_BOARD_WLAN)
    # board_init() powers the WLAN blocks and gives their interrupt to the MAC software; the console's
    # buffer stays out of the WRAM, which the WLAN's buffers take.
    set_source_files_properties(${_board}/board/board.c ${_board}/board/usb_console.c PROPERTIES COMPILE_DEFINITIONS BOARD_WLAN=1)
endif()

# The image for the flash: the boot header completed (CRC-32s, length, SHA-256) in front of the
# firmware, for flash offset 0 (tools/fw_image.py).
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_custom_command(TARGET edgeist-sipeed-m0s-dock POST_BUILD
    COMMAND ${Python3_EXECUTABLE} -I ${_board}/tools/fw_image.py ${CMAKE_CURRENT_BINARY_DIR}/edgeist-sipeed-m0s-dock.bin
        ${CMAKE_CURRENT_BINARY_DIR}/edgeist-sipeed-m0s-dock.flash.bin
    VERBATIM)
