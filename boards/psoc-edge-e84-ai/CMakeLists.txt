# PSOC Edge E84 AI Kit (KIT_PSE84_AI: PSE846GPS2DBZC4A, Cortex-M55 with Helium and Ethos-U55 NPU,
# Cortex-M33 with TrustZone, 5 MiB SoCMEM, 16 MiB HyperRAM, 64 MiB QSPI flash, WLAN/Bluetooth CYW55513, sensors,
# KitProg3 with USB-UART). The Edgeist firmware runs non-secure on the Cortex-M55; the starter in
# starter/ is the secure Cortex-M33 image that the boot firmware of the chip runs first and that
# hands the chip to the firmware.
#
#   cmake --preset psoc-edge-e84-ai-release
#   cmake --build --preset psoc-edge-e84-ai-release
#   boards/psoc-edge-e84-ai/tools/flash.sh build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/starter/edgeist-psoc-edge-starter.hex \
#       build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/edgeist-psoc-edge-e84-ai.hex
#
# Configured by hand, without the Device Configurator: protection (SAU, MPC, PPC), power and the
# start of the Cortex-M55 in starter/; startup, linker script, console, LEDs and the QSPI flash in
# startup/ and board/. The CPU flags come from the preset (EDGEIST_TARGET_CPU_FLAGS).
#
# Layout (the same in every boards/<name>):
#   startup/  vector table and reset handler, SystemInit, newlib stubs, linker script
#   board/    board_init(): tick, console, LEDs (edgeist_board.h), the HyperRAM; QSPI flash; memory layout
#   starter/  the secure Cortex-M33 image (a CMake project of its own, built from here)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   network/  the WLAN as lwIP interface (edgeist_netif.h) on Infineon's WHD; the WHD's HAL on the PDL
#   drivers/  vendor code: Infineon's BSP KIT_PSE84_AI 1.5.0, PDL mtb-dsl-pse8xxgp 1.8.0, core-lib
#             1.8.0, CMSIS core, FreeRTOS 10.6.2 (Infineon's freertos 10.6.203), abstraction-rtos
#             1.13.0, wifi-host-driver 5.3.1 (part of it). Not in the repository, fetched by
#             tools/fetch_drivers.py: mtb-srf 1.2.1, wifi-resources 3.0.6 (the Murata 2FY's NVRAM
#             and CLM blob) and emUSB-Host 2.3.1 (Infineon's end user licence), and the firmware
#             of the CYW55513 from wifi-host-driver (a binary)
# See boards/README.md.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "boards/psoc-edge-e84-ai is firmware: configure with one of the psoc-edge-e84-ai-* presets")
endif()

include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})
set(_common_drivers ${PROJECT_SOURCE_DIR}/boards/common/drivers)
set(_drivers ${_board}/drivers)
set(_bsp ${_drivers}/TARGET_KIT_PSE84_AI)
set(_pdl ${_drivers}/mtb-dsl-pse8xxgp/pdl)

# Three of Infineon's libraries are under its end user licence, and the firmware of the WLAN chip is
# a binary: they are not part of the repository (README.md, "Third-party code");
# tools/fetch_drivers.py gets them from Infineon.
foreach(_fetched emusb-host/USBH mtb-srf/include wifi-resources/clm
        wifi-host-driver/WHD/COMPONENT_WIFI6/resources/firmware/COMPONENT_55500/COMPONENT_SM/55500A1.trxcse)
    if(NOT EXISTS ${_drivers}/${_fetched})
        message(FATAL_ERROR "boards/psoc-edge-e84-ai/drivers/${_fetched} is missing: "
            "run python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py (it fetches emUSB-Host, mtb-srf and "
            "wifi-resources, which are under Infineon's end user licence, and the firmware of the CYW55513 "
            "from github.com/Infineon)")
    endif()
endforeach()

# The camera application: frames of 320 x 240 (a size USB cameras offer uncompressed; the model's
# input is cut from their middle).
set(EDGEIST_BOARD_CAMERA_SIZE "320x240" CACHE STRING "camera: size of the camera's frames, <width>x<height> (the model's input is cut from their middle and scaled)")
edgeist_firmware_options(
    LINKER_SCRIPT ${_board}/startup/psoc_edge_e84_ai.ld
    NETWORK lwip
    # The sensor application: 16 channels (board/sensors.c) x 25 samples.
    SENSOR_MODEL ${PROJECT_SOURCE_DIR}/examples/sensors/psoc_edge_e84_ai/model.hex
    SENSOR_TRAINABLE ${PROJECT_SOURCE_DIR}/examples/sensors/psoc_edge_e84_ai/model_trainable.hex
    # The camera application: the default model of every board (MobileNetV3-Small with all its
    # weights trainable, 4.1 MB): its trainable copy goes to the HyperRAM, beside the arena in the
    # SoCMEM (board/hyperram.c, startup/syscalls.c).
)
# The camera application on a kit without a camera: a moving test pattern (board/camera.c).
option(EDGEIST_BOARD_CAMERA_TEST_PATTERN
    "camera: without an OV7675 and a USB camera, a moving test pattern instead (for tests of the camera application on a kit without a camera)" OFF)
edgeist_wlan_config(${_board}) # edgeist_wlan_config.h: the WLAN the board joins
# The WPA2 key of that WLAN (the PMK: PBKDF2-HMAC-SHA1 of the passphrase over the SSID, 4096 rounds),
# computed here once: the radio would compute it itself on its first join, and that join then takes
# longer than the WHD waits for it (13 s). Like the passphrase, it ends up only in the build directory
# (edgeist_wlan_pmk.h); the passphrase reaches Python through the environment, not the command line.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(_wlan_pmk "")
if(NOT "${_wlan_ssid}" STREQUAL "" AND NOT "${_wlan_password}" STREQUAL "")
    set(ENV{EDGEIST_WLAN_SSID_FOR_PMK} "${_wlan_ssid}")
    set(ENV{EDGEIST_WLAN_PASSPHRASE_FOR_PMK} "${_wlan_password}")
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -I -c
            "import hashlib, os; print(hashlib.pbkdf2_hmac('sha1', os.environb[b'EDGEIST_WLAN_PASSPHRASE_FOR_PMK'], os.environb[b'EDGEIST_WLAN_SSID_FOR_PMK'], 4096, 32).hex())"
        OUTPUT_VARIABLE _wlan_pmk OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _pmk_result)
    unset(ENV{EDGEIST_WLAN_SSID_FOR_PMK})
    unset(ENV{EDGEIST_WLAN_PASSPHRASE_FOR_PMK})
    if(NOT _pmk_result EQUAL 0 OR NOT _wlan_pmk MATCHES "^[0-9a-f]+$")
        message(FATAL_ERROR "The WPA2 key of the WLAN could not be computed")
    endif()
endif()
file(CONFIGURE OUTPUT ${EDGEIST_FIRMWARE_GENERATED_DIR}/edgeist_wlan_pmk.h CONTENT
"/* Generated by boards/psoc-edge-e84-ai/CMakeLists.txt from the WLAN of edgeist_wlan_config.h: its
   WPA2 key (PMK). Do not edit, do not share. */
#ifndef EDGEIST_WLAN_PMK_H
#define EDGEIST_WLAN_PMK_H
#define EDGEIST_WLAN_PMK \"@_wlan_pmk@\"
#endif
" @ONLY)
# The CLM blob of the Murata 2FY (wifi-resources 3.0.6, customization v4 of 2024-10-09) knows GERMANY,
# UNITED_STATES and JAPAN among others, but not AUSTRIA, the European E0 or the worldwide XX/XV
# (tried on the board): GERMANY stands for the EU rules (ETSI), the same in Austria.
set(EDGEIST_BOARD_WLAN_COUNTRY "GERMANY" CACHE STRING
    "Regulatory domain of the WLAN radio: a WHD_COUNTRY_* name without the prefix that the CLM blob of the Murata 2FY knows (GERMANY for the EU rules, UNITED_STATES, JAPAN, ...)")

# --- Vendor drivers (hardware abstraction only) ---------------------------------------------------
add_library(psoc_edge_e84_ai_hal INTERFACE)
target_include_directories(psoc_edge_e84_ai_hal INTERFACE
    ${_board}/board # board_hal.h, board_layout.h, cycfg_system.h
    ${_bsp}
    ${_pdl}/drivers/include
    ${_pdl}/devices/include
    ${_pdl}/devices/include/ip
    ${_drivers}/core-lib/include
    ${_drivers}/mtb-srf/include # included by the PDL even without the Secure Request Framework
    ${_drivers}/CMSIS/Include
    ${PROJECT_SOURCE_DIR}/platform/psoc_edge/include # psoc_edge_port.h, implemented in board/board_qspi.c
)
# Non-secure Cortex-M55; no Secure Request Framework: the starter gives the peripherals to the
# non-secure side instead.
target_compile_definitions(psoc_edge_e84_ai_hal INTERFACE COMPONENT_CM55 COMPONENT_NON_SECURE_DEVICE CORE_NAME_CM55_0=1 CY_SRF_DISABLE)

set(_pdl_sources)
foreach(_name
        cy_dma cy_gpio cy_ipc_drv cy_ipc_sema cy_pdm_pcm_v2 cy_rram cy_scb_common cy_scb_i2c cy_scb_spi cy_scb_uart cy_sd_host cy_smif cy_sysclk_v2 cy_sysint_v2 cy_syslib
        cy_smif_memslot cy_smif_sfdp cy_smif_hb_flash # the memory slot of the HyperRAM (board/hyperram.c)
        cy_tcpwm_pwm cy_trigmux
        cy_nnlite # NNLite, the NPU (platform/psoc_edge: NnliteAccelerator); linked only into a firmware that uses it
        cy_syspm_pdcm cy_syspm_ppu cy_syspm_v4 ppu_v1)
    list(APPEND _pdl_sources ${_pdl}/drivers/source/${_name}.c)
endforeach()
add_library(psoc_edge_e84_ai_hal_objects OBJECT
    ${_pdl_sources}
    ${_pdl}/drivers/source/TOOLCHAIN_GCC_ARM/cy_syslib_ext.S
    ${_pdl}/devices/source/cy_device.c
)
target_link_libraries(psoc_edge_e84_ai_hal_objects PUBLIC psoc_edge_e84_ai_hal)
target_compile_options(psoc_edge_e84_ai_hal_objects PRIVATE -w) # third-party code
set_target_properties(psoc_edge_e84_ai_hal_objects PROPERTIES C_STANDARD 11)

# --- FreeRTOS 10.6.2 (Infineon's distribution): main() runs in a task (board/board_rtos.c) ------------
set(_freertos ${_drivers}/freertos/Source)
add_library(psoc_edge_e84_ai_rtos INTERFACE)
target_include_directories(psoc_edge_e84_ai_rtos INTERFACE
    ${_board}/board # FreeRTOSConfig.h
    ${_freertos}/include
    ${_freertos}/portable/COMPONENT_CM55/TOOLCHAIN_GCC_ARM
)
target_link_libraries(psoc_edge_e84_ai_hal INTERFACE psoc_edge_e84_ai_rtos)
target_sources(psoc_edge_e84_ai_hal_objects PRIVATE
    ${_freertos}/tasks.c
    ${_freertos}/queue.c
    ${_freertos}/list.c
    ${_freertos}/timers.c
    ${_freertos}/event_groups.c
    ${_freertos}/stream_buffer.c
    ${_freertos}/portable/COMPONENT_CM55/TOOLCHAIN_GCC_ARM/port.c
    ${_freertos}/portable/COMPONENT_CM55/TOOLCHAIN_GCC_ARM/portasm.c
    ${_freertos}/portable/MemMang/heap_3.c
)

# --- WLAN: Infineon's WHD 5.3.1 with abstraction-rtos 1.13.0 on FreeRTOS; the CYW55513 firmware of
# the WHD, the CLM blob and the NVRAM of the Murata 2FY module from wifi-resources 3.0.6 -------------
set(_whd ${_drivers}/wifi-host-driver)
set(_whd6 ${_whd}/WHD/COMPONENT_WIFI6)
set(_rtos_abstraction ${_drivers}/abstraction-rtos)
set(_wlan_firmware ${_whd6}/resources/firmware/COMPONENT_55500/COMPONENT_SM/55500A1.trxcse)
set(_wlan_clm ${_drivers}/wifi-resources/clm/COMPONENT_WIFI6/COMPONENT_55500/COMPONENT_MURATA-2FY/55500A1.clm_blob)
set(_wlan_nvram_text ${_drivers}/wifi-resources/nvram/COMPONENT_WIFI6/COMPONENT_55500/COMPONENT_MURATA-2FY/cyw55500-sdio-mur-2FY.txt)
set(_wlan_nvram ${CMAKE_CURRENT_BINARY_DIR}/wifi/cyw55500-sdio-mur-2FY.nvram)
# The NVRAM image the WHD downloads: the text file as NUL-separated entries (tools/nvram_image.py).
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/wifi)
execute_process(COMMAND ${Python3_EXECUTABLE} -I ${_board}/tools/nvram_image.py ${_wlan_nvram_text} ${_wlan_nvram}
    RESULT_VARIABLE _nvram_result)
if(NOT _nvram_result EQUAL 0)
    message(FATAL_ERROR "tools/nvram_image.py could not convert ${_wlan_nvram_text}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_wlan_nvram_text} ${_board}/tools/nvram_image.py)
file(SIZE ${_wlan_firmware} _wlan_firmware_bytes)
file(SIZE ${_wlan_clm} _wlan_clm_bytes)
file(SIZE ${_wlan_nvram} _wlan_nvram_bytes)

# Includes and defines of the code that uses the WHD (network/ and the WHD itself).
add_library(psoc_edge_e84_ai_wlan INTERFACE)
target_include_directories(psoc_edge_e84_ai_wlan INTERFACE
    ${_whd6}/inc
    ${_rtos_abstraction}/include
    ${_rtos_abstraction}/include/COMPONENT_FREERTOS
)
target_compile_definitions(psoc_edge_e84_ai_wlan INTERFACE
    CYBSP_WIFI_INTERFACE_TYPE=CYBSP_SDIO_INTERFACE
    COMPONENT_WIFI6 COMPONENT_55500 COMPONENT_SM BLHS_SUPPORT TRXV5 # the CYW55513 (BSP: DEVICE_DEFINES)
    EDGEIST_WLAN_COUNTRY=WHD_COUNTRY_${EDGEIST_BOARD_WLAN_COUNTRY}
)

file(GLOB _whd_sources ${_whd6}/src/*.c ${_whd6}/src/bus_protocols/*.c)
add_library(psoc_edge_e84_ai_whd_objects OBJECT
    ${_whd_sources}
    ${_whd6}/resources/resource_imp/whd_resources.c
    ${_rtos_abstraction}/source/COMPONENT_FREERTOS/cyabs_rtos_freertos.c
    ${_rtos_abstraction}/source/COMPONENT_FREERTOS/cyabs_freertos_common.c
)
target_link_libraries(psoc_edge_e84_ai_whd_objects PRIVATE psoc_edge_e84_ai_wlan)
# The WHD's stand-ins for a BSP and a HAL (External/): the kit's BSP is not the WHD's, and this
# firmware has no HAL; network/wlan_hal.c implements the HAL functions the WHD calls. (The stand-in
# cy_result.h is left out of drivers/: core-lib's, which the PDL uses, has everything it has.)
target_include_directories(psoc_edge_e84_ai_whd_objects BEFORE PRIVATE
    ${_whd}/External/bsp
    ${_drivers}/core-lib/include
    ${_whd}/External/hal
    ${_whd} # generated_mac_address.txt
    ${_whd6}/src
    ${_whd6}/src/include
    ${_whd6}/src/bus_protocols
    ${_whd6}/resources
    ${_whd6}/resources/firmware
    ${_whd6}/resources/resource_imp
    ${_board}/board # FreeRTOSConfig.h
    ${_freertos}/include
    ${_freertos}/portable/COMPONENT_CM55/TOOLCHAIN_GCC_ARM
    ${_drivers}/CMSIS/Include
)
target_compile_definitions(psoc_edge_e84_ai_whd_objects PRIVATE
    "FW_IMAGE_NAME=\"${_wlan_firmware}\"" FW_IMAGE_SIZE=${_wlan_firmware_bytes}
    "CLM_IMAGE_NAME=\"${_wlan_clm}\"" CLM_IMAGE_SIZE=${_wlan_clm_bytes}
    "NVRAM_IMAGE_NAME=\"${_wlan_nvram}\"" NVRAM_IMAGE_SIZE=${_wlan_nvram_bytes}
    WPRINT_ENABLE_WHD_ERROR
)
target_compile_options(psoc_edge_e84_ai_whd_objects PRIVATE -w) # third-party code
set_source_files_properties(${_whd6}/resources/resource_imp/whd_resources.c PROPERTIES
    OBJECT_DEPENDS "${_wlan_firmware};${_wlan_clm};${_wlan_nvram}")

# --- USB host: SEGGER's emUSB-Host 2.3.1 as Infineon distributes it for this chip, a library ---------
set(_emusb ${_drivers}/emusb-host)
set(_emusb_library ${_emusb}/USBH/COMPONENT_USBH_BASE/COMPONENT_PSE84/CONFIG_Release/COMPONENT_CM55/COMPONENT_HARDFP/TOOLCHAIN_GCC_ARM/gcc.a)

# --- Firmware -------------------------------------------------------------------------------------
edgeist_firmware(
    TARGET edgeist-psoc-edge-e84-ai
    HAL_INTERFACE psoc_edge_e84_ai_hal
    HAL_OBJECTS psoc_edge_e84_ai_hal_objects
    PLATFORM psoc_edge
    STARTUP_SOURCES
        ${_board}/startup/startup_cm55.c
        ${_board}/startup/system_cm55.c
        ${_board}/startup/syscalls.c
    BOARD_SOURCES
        ${_board}/board/board.c
        ${_board}/board/board_qspi.c
        ${_board}/board/board_rtos.c
        ${_board}/board/hyperram.c
    NETWORK_SOURCES
        ${_board}/network/wlan.c
        ${_board}/network/wlan_hal.c
    SENSOR_SOURCES
        ${_board}/board/sensors.c
        ${_board}/board/board_i2c.c
        ${_board}/board/sound.c
        ${_board}/board/radar.c
        ${_common_drivers}/bgt60trxx/infineon/xensiv_bgt60trxx.c
        ${_common_drivers}/bmi270/bmi270.c
        ${_common_drivers}/bmi270/bmi270_config.c
        ${_common_drivers}/bmm350/bmm350_sensor.c
        ${_common_drivers}/bmm350/bosch/bmm350.c
        ${_common_drivers}/dps368/dps368.c
        ${_common_drivers}/sht4x/sht4x.c
    CAMERA_SOURCES
        ${_board}/board/camera.c
        ${_board}/board/dvp.c
        ${_common_drivers}/ov7675/ov7675.c
        ${_board}/usb/camera_uvc.c
        ${_board}/usb/usb_host.c
        ${_emusb}/OS/usbh_os_abs_rtos.c
    BOARD_INCLUDES
        ${_whd}/External/bsp # first: the WHD's stand-in cybsp.h, not the kit's BSP
        ${_board}/board
        ${_board}/edgeist
        ${_board}/network
        ${_common_drivers}/sensor_i2c
        ${_common_drivers}/bmi270
        ${_common_drivers}/bmm350
        ${_common_drivers}/bmm350/bosch
        ${_common_drivers}/dps368
        ${_common_drivers}/sht4x
        ${_common_drivers}/bgt60trxx/infineon
        ${_common_drivers}/ov7675
        ${_board}/usb
        ${_emusb}/USBH
        ${_emusb}/USBH/COMPONENT_PSE84
        ${_emusb}/USBH/COMPONENT_USBH_BASE/COMPONENT_PSE84/CONFIG_Release
    # The WHD allocates pbufs in its own thread: lwIP's pools protected, its heap newlib's malloc,
    # and room in front of every frame for the WHD's headers (30 bytes). The radio computes no
    # checksums: lwIP does.
    LWIP_DEFINITIONS SYS_LIGHTWEIGHT_PROT=1 MEM_LIBC_MALLOC=1 PBUF_LINK_ENCAPSULATION_HLEN=32 PBUF_POOL_SIZE=32
        EDGEIST_LWIP_SOFTWARE_CHECKSUMS=1
)
target_sources(edgeist-psoc-edge-e84-ai PRIVATE $<TARGET_OBJECTS:psoc_edge_e84_ai_whd_objects>)
target_link_libraries(edgeist-psoc-edge-e84-ai PRIVATE psoc_edge_e84_ai_wlan ${_emusb_library})
# emUSB-Host's RTOS layer (on abstraction-rtos, from the WLAN): its critical sections through the
# stand-in mtb_hal.h of usb/stand-in.
set_source_files_properties(${_emusb}/OS/usbh_os_abs_rtos.c PROPERTIES
    INCLUDE_DIRECTORIES ${_board}/usb/stand-in COMPILE_DEFINITIONS COMPONENT_PSE84 COMPILE_OPTIONS "-w")
# The WHD's stand-in HAL headers after core-lib (whose cy_result.h the PDL needs): for these two only.
set_source_files_properties(${_board}/network/wlan.c ${_board}/network/wlan_hal.c PROPERTIES INCLUDE_DIRECTORIES ${_whd}/External/hal)
set_source_files_properties(
    ${_board}/startup/startup_cm55.c ${_board}/startup/system_cm55.c ${_board}/startup/syscalls.c
    ${_board}/board/board.c ${_board}/board/board_qspi.c ${_board}/board/board_rtos.c ${_board}/board/hyperram.c
    ${_board}/network/wlan.c ${_board}/network/wlan_hal.c
    ${_board}/board/sensors.c ${_board}/board/board_i2c.c ${_board}/board/sound.c ${_board}/board/radar.c
    ${_board}/board/camera.c ${_board}/board/dvp.c ${_board}/usb/camera_uvc.c ${_board}/usb/usb_host.c
    ${_common_drivers}/bmi270/bmi270.c ${_common_drivers}/bmm350/bmm350_sensor.c ${_common_drivers}/dps368/dps368.c
    ${_common_drivers}/sht4x/sht4x.c ${_common_drivers}/ov7675/ov7675.c
    PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra")
set_source_files_properties(${_common_drivers}/bmm350/bosch/bmm350.c ${_common_drivers}/bgt60trxx/infineon/xensiv_bgt60trxx.c
    PROPERTIES COMPILE_OPTIONS "-w") # third-party code
if(EDGEIST_BOARD_CAMERA_TEST_PATTERN)
    set_property(SOURCE ${_board}/board/camera.c APPEND PROPERTY COMPILE_DEFINITIONS BOARD_CAMERA_TEST_PATTERN=1)
endif()

# --- NNLite, the neural processing unit: software against the NPU on the board --------------------
# The applications of boards/common compute in software (the bits of the PC). This option puts the
# comparison of nnlite/app_nnlite_compare.cpp in the place of the train_compare application: the
# evaluation samples of an int8 case in software and with NNLite, layer by layer with a tolerance of
# one quantisation step, and the time of both (README.md, "NNLite"; doc/hardware_acceleration.md).
option(EDGEIST_BOARD_NNLITE_COMPARE
    "train_compare with an int8 case: compare the software kernels with NNLite, the NPU, on the evaluation samples and time both, instead of the comparison with the PC" OFF)
set(EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES 262144 CACHE STRING
    "NNLite comparison: workspace of the NPU in the SoCMEM, in bytes (the log says what the model needs)")
if(EDGEIST_BOARD_NNLITE_COMPARE)
    if(NOT EDGEIST_BOARD_APP STREQUAL "train_compare")
        message(FATAL_ERROR "EDGEIST_BOARD_NNLITE_COMPARE needs -DEDGEIST_BOARD_APP=train_compare and an int8 case in EDGEIST_BOARD_CASE_DIR "
            "(examples/train_compare/export_case.py --data-type int8)")
    endif()
    if(NOT EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES MATCHES "^[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES=${EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES}: expected a number of bytes")
    endif()
    get_target_property(_firmware_sources edgeist-psoc-edge-e84-ai SOURCES)
    list(FILTER _firmware_sources EXCLUDE REGEX "app_train_compare\\.cpp$")
    set_property(TARGET edgeist-psoc-edge-e84-ai PROPERTY SOURCES ${_firmware_sources} ${_board}/nnlite/app_nnlite_compare.cpp)
    set_source_files_properties(${_board}/nnlite/app_nnlite_compare.cpp PROPERTIES
        COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow"
        COMPILE_DEFINITIONS EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES=${EDGEIST_BOARD_NNLITE_WORKSPACE_BYTES})
    message(STATUS "Edgeist: the firmware compares the software kernels with NNLite on the case (EDGEIST_BOARD_NNLITE_COMPARE)")
endif()

# --- Starter: the secure Cortex-M33 image ---------------------------------------------------------
# A project of its own (starter/CMakeLists.txt), because it is built for the Cortex-M33. It writes
# starter/edgeist-psoc-edge-starter.hex: the image with the MCUboot header the boot firmware expects.
include(ExternalProject)
ExternalProject_Add(psoc_edge_e84_ai_starter
    SOURCE_DIR ${_board}/starter
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/starter
    CMAKE_ARGS
        -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
        "-DEDGEIST_TARGET_CPU_FLAGS=-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -mcmse"
        -DCMAKE_BUILD_TYPE=Release
        -DEDGEIST_STARTER_VERSION=${EDGEIST_FIRMWARE_VERSION}
    BUILD_ALWAYS ON
    INSTALL_COMMAND ""
)
add_dependencies(edgeist-psoc-edge-e84-ai psoc_edge_e84_ai_starter)
