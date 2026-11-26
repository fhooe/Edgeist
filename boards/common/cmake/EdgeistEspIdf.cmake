# Shared build logic of the board firmware on Espressif's SDKs (boards/<name>/main/CMakeLists.txt):
# ESP-IDF for the ESP32 family, the ESP8266 RTOS SDK (v3.4, the predecessor of ESP-IDF with the
# same build system) for the ESP8266.
#
# Such a board is an SDK project of its own (boards/<name>/CMakeLists.txt, built with idf.py, or
# with boards/common/tools/esp8266_sdk.sh on the ESP8266) with two components:
#   board/  the hardware: board_init(), LEDs, clock, storage partition (edgeist_board.h) and
#           the network interfaces (edgeist_netif_espidf.h; edgeist_netif_wlan.h on the
#           ESP8266), on the SDK's drivers; no Edgeist code;
#   main/   calls edgeist_espidf_firmware() below, which adds what is the same on every such
#           board: app_main(), the Edgeist application (default, train_compare or sensors), the
#           network layer (boards/common/network/sockets and espressif with the backend of the
#           SDK, espidf/ or esp8266/), the Edgeist libraries, the posix_tcp transport and the
#           platform drivers of the chip.
#
# The EDGEIST_BOARD_* settings are those of the bare-metal boards (EdgeistFirmware.cmake), with
# two more for the WLAN the board joins:
#   EDGEIST_BOARD_WLAN_SSID, EDGEIST_BOARD_WLAN_PASSWORD
# They are read from boards/<name>/wlan_credentials.cmake when that file exists, else from
# boards/common/wlan_credentials.cmake (one file for all ESP-IDF boards in the same WLAN); a file
# wins over -D, and changing it reconfigures the build. Without a file they come from the cache
# (-D on the command line). The files are not part of the sources (.gitignore; see
# boards/common/wlan_credentials.cmake.example); the values end up only in the generated
# edgeist_wlan_config.h of the build directory.
#
# See boards/README.md and doc/networking.md.

include_guard(GLOBAL)
include(${CMAKE_CURRENT_LIST_DIR}/EdgeistFirmware.cmake)

# edgeist_espidf_firmware(
#     PLATFORM <directory under platform/, e.g. esp32 or esp8266>
#     BOARD_COMPONENT <component of the board's hardware, e.g. board>
#     BOARD_DIR <boards/<name>: wlan_credentials.cmake and the edgeist/ directory with board_platform.hpp>
#     [ARENA_BYTES <default arena of the default application>]
#     [MODEL <model.hex> TRAINABLE <model_trainable.hex>]   default model of the default application
#     [APP_STACK_BYTES <stack of the application task; default 32768>])
#
# A macro: it runs in the scope of the main component, where idf_component_register() and the
# variables of edgeist_firmware_options() belong.
macro(edgeist_espidf_firmware)
    cmake_parse_arguments(_EEF "" "PLATFORM;BOARD_COMPONENT;BOARD_DIR;ARENA_BYTES;APP_STACK_BYTES;MODEL;TRAINABLE" "" ${ARGN})
    foreach(_required PLATFORM BOARD_COMPONENT BOARD_DIR)
        if(NOT _EEF_${_required})
            message(FATAL_ERROR "edgeist_espidf_firmware needs ${_required}")
        endif()
    endforeach()
    set(_common ${EDGEIST_BOARDS_COMMON_DIR})
    set(_root ${EDGEIST_ROOT_DIR})

    # --- Which SDK: ESP-IDF or the ESP8266 RTOS SDK ---------------------------------------------
    # Both have lwIP with its socket API (boards/common/network/sockets) and the same WLAN API
    # (boards/common/network/espressif); the interfaces of the IP stack come from esp_netif or
    # from tcpip_adapter (the backend). The target is a build property: it is known also in the
    # early pass that only collects the requirements of the components, before the sdkconfig is
    # read.
    idf_build_get_property(_target IDF_TARGET)
    if(_target STREQUAL "esp8266")
        set(_network esp8266)
        # The SDK's own build parts too: with COMPONENTS main only what main requires is built, and
        # the SDK does not declare all its dependencies (the partition table needs esptool_py for its
        # flash arguments, the start-up code and lwIP need pthread).
        set(_network_requires esp8266 esp_event freertos heap lwip nvs_flash pthread tcpip_adapter bootloader esptool_py partition_table)
        set(_libc idf::newlib)
    else()
        set(_network espidf)
        set(_network_requires esp_eth esp_event esp_netif esp_timer esp_wifi freertos lwip nvs_flash)
        set(_libc idf::esp_libc)
    endif()

    # --- EDGEIST_BOARD_* settings and edgeist_board_config.h, as on the bare-metal boards -------
    set(_options NETWORK ${_network})
    if(_EEF_ARENA_BYTES)
        list(APPEND _options ARENA_BYTES ${_EEF_ARENA_BYTES})
    endif()
    if(_EEF_MODEL AND _EEF_TRAINABLE)
        list(APPEND _options MODEL ${_EEF_MODEL} TRAINABLE ${_EEF_TRAINABLE})
    endif()
    edgeist_firmware_options(${_options})

    # --- The WLAN the board joins: edgeist_wlan_config.h (EdgeistFirmware.cmake) ------------------
    edgeist_wlan_config(${_EEF_BOARD_DIR})

    # --- The component: app_main(), application, network layer, assets --------------------------
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        set(_app_sources ${_common}/app/app_train_compare.cpp)
    elseif(EDGEIST_BOARD_APP STREQUAL "sensors")
        set(_app_sources ${_common}/app/app_sensors.cpp ${_common}/app/app_common.cpp ${_common}/app/retraining.cpp)
    elseif(EDGEIST_BOARD_APP STREQUAL "camera")
        message(FATAL_ERROR "EDGEIST_BOARD_APP=camera needs a board with a camera; no board on Espressif's SDKs has one (boards/README.md)")
    elseif(EDGEIST_BOARD_APP STREQUAL "custom")
        set(_app_sources ${EDGEIST_BOARD_APP_SOURCE_FILES}) # an application of your own (edgeist_firmware_options)
    else()
        set(_app_sources ${_common}/app/app_default.cpp ${_common}/app/app_common.cpp ${_common}/app/inference.cpp ${_common}/app/retraining.cpp)
    endif()
    idf_component_register(
        SRCS
            ${_common}/firmware/main_espidf.c
            ${_common}/firmware/board_status.c
            ${_common}/firmware/edgeist_results.c
            ${_common}/network/sockets/edgeist_net_services.c
            ${_common}/network/sockets/edgeist_net_stream.c
            ${_common}/network/sockets/edgeist_net_cluster.cpp
            ${_common}/network/espressif/edgeist_net_wlan.c
            ${_common}/network/espressif/edgeist_net_os_freertos.c
            ${_common}/network/${_network}/edgeist_net_${_network}.c
            ${_app_sources}
            ${_common}/app/assets.S
        INCLUDE_DIRS
            ${_common}/include
        PRIV_INCLUDE_DIRS
            ${_common}/app
            ${_common}/network/sockets
            ${_common}/network/espressif
            ${EDGEIST_FIRMWARE_GENERATED_DIR}
            ${_EEF_BOARD_DIR}/edgeist # board_platform.hpp
            ${_root}/examples/common/include # default_partitions.hpp
        PRIV_REQUIRES
            ${_EEF_BOARD_COMPONENT}
            ${_network_requires}
    )
    # The cores of the kernels on a chip with two (ESP32): 2 shares the loops of the runtime's
    # kernels with a helper task on the other core (platform/esp32/second_core.hpp), 1 keeps them
    # on the application's core. The results are the same bits either way. A chip with one core
    # (ESP32-C6, ESP8266) has no helper.
    set(EDGEIST_BOARD_KERNEL_CORES 2 CACHE STRING "Cores the kernels use on a chip with two (1 or 2)")
    if(NOT EDGEIST_BOARD_KERNEL_CORES MATCHES "^[12]$")
        message(FATAL_ERROR "EDGEIST_BOARD_KERNEL_CORES=${EDGEIST_BOARD_KERNEL_CORES}: expected 1 or 2")
    endif()
    set(_main_definitions "EDGEIST_KERNEL_CORES=${EDGEIST_BOARD_KERNEL_CORES}")
    if(_EEF_APP_STACK_BYTES)
        list(APPEND _main_definitions "EDGEIST_APP_TASK_STACK_BYTES=${_EEF_APP_STACK_BYTES}U")
    endif()
    set_source_files_properties(${_common}/firmware/main_espidf.c PROPERTIES COMPILE_DEFINITIONS "${_main_definitions}")

    # --- The Edgeist libraries, built as plain CMake targets with the ESP-IDF toolchain ----------
    # The settings of a firmware build (as in the board presets of CMakePresets.json).
    set(EDGEIST_ENABLE_TRAINING ON CACHE BOOL "Compile training runtime support")
    set(EDGEIST_DETERMINISTIC_MATH ON CACHE BOOL "Favor deterministic math settings over fastest math")
    set(EDGEIST_ENABLE_EXCEPTIONS OFF)
    set(EDGEIST_ENABLE_RTTI OFF)
    set(EDGEIST_ENABLE_ASAN OFF)
    set(EDGEIST_ENABLE_UBSAN OFF)
    set(EDGEIST_HOST_BUILD OFF)
    set(EDGEIST_BUILD_W5500_TRANSPORT OFF) # its ioLibrary defines socket(), connect(), ... as lwIP does
    # option() keeps these variables only under policy CMP0077, which a project of the ESP8266
    # RTOS SDK (cmake_minimum_required 3.5) does not set.
    if(POLICY CMP0077)
        cmake_policy(SET CMP0077 NEW)
    endif()
    list(APPEND CMAKE_MODULE_PATH ${_root}/cmake)
    include(EdgeistCompilerOptions)
    add_subdirectory(${_root}/runtime ${CMAKE_CURRENT_BINARY_DIR}/edgeist_runtime)
    add_subdirectory(${_root}/distributed ${CMAKE_CURRENT_BINARY_DIR}/edgeist_distributed)
    edgeist_add_posix_tcp_transport(edgeist_transport_socket idf::lwip ${_libc})
    if(_target STREQUAL "esp8266")
        # The transport waits with poll(), which the SDK's newlib declares but does not have:
        # boards/common/network/esp8266/edgeist_poll.c builds it on select(). A library of its own,
        # linked after the transport (the main component's library comes before it on the
        # linker's command line), compiled like the SDK's own C code.
        add_library(edgeist_esp8266_poll STATIC ${_common}/network/esp8266/edgeist_poll.c)
        target_link_libraries(edgeist_esp8266_poll PRIVATE idf::newlib idf::lwip)
        target_link_libraries(edgeist_transport_socket PRIVATE edgeist_esp8266_poll)
    endif()
    add_subdirectory(${_root}/platform/${_EEF_PLATFORM} ${CMAKE_CURRENT_BINARY_DIR}/platform_${_EEF_PLATFORM})
    set(_edgeist_targets edgeist_runtime edgeist_distributed edgeist_transport_socket edgeist_platform_${_EEF_PLATFORM})
    set(_app_libraries "")
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        add_subdirectory(${_root}/examples/train_compare/device ${CMAKE_CURRENT_BINARY_DIR}/train_compare_device)
        set(_app_libraries edgeist::train_compare_device)
    endif()
    # These targets inherit the compile options of the component's directory (-Wall -Werror
    # -std=gnu++26 ...), but not ESP-IDF's optimization level, which goes to its components only.
    # They get the level of the sdkconfig, and their warnings stay warnings, as in every other
    # Edgeist build. ESP-IDF's headers are not system headers here and use GCC extensions:
    # targets that include them do without -Wpedantic.
    if(CONFIG_COMPILER_OPTIMIZATION_SIZE)
        set(_optimization -Os)
    elseif(CONFIG_COMPILER_OPTIMIZATION_DEBUG)
        set(_optimization -Og)
    elseif(CONFIG_COMPILER_OPTIMIZATION_NONE)
        set(_optimization -O0)
    else()
        set(_optimization -O2)
    endif()
    if(TARGET edgeist_train_compare_device)
        list(APPEND _edgeist_targets edgeist_train_compare_device)
    endif()
    foreach(_edgeist_target ${_edgeist_targets})
        target_compile_options(${_edgeist_target} PRIVATE ${_optimization} -ffunction-sections -fdata-sections -Wno-error)
    endforeach()
    if(_target STREQUAL "esp8266")
        # The ESP8266 RTOS SDK compiles C++ as gnu++11 (a directory option, which comes after the
        # standard of cxx_std_20). Edgeist needs C++20 as far as the SDK's GCC 8 has it: gnu++2a,
        # last, for these targets and for the application of the main component.
        # Without thread-safe statics: libstdc++ guards the first use of a function-local static
        # with a mutex that it sets up through pthread_once(), and the SDK's pthread_once() does not
        # call its routine (v3.4), so the guard throws and the firmware aborts. The statics of
        # Edgeist are first used by the application task alone.
        foreach(_edgeist_target ${_edgeist_targets} ${COMPONENT_LIB})
            target_compile_options(${_edgeist_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++2a -fno-threadsafe-statics>)
        endforeach()
    endif()
    target_compile_options(edgeist_transport_socket PRIVATE -Wno-pedantic)
    target_link_libraries(${COMPONENT_LIB} PRIVATE ${_app_libraries} edgeist::platform_${_EEF_PLATFORM} edgeist_transport_socket edgeist::distributed edgeist::runtime)

    # --- Assets: model, factory weights, samples (and the recipe of a train_compare case, the class
    # names of the sensor application) ----------------------------------------------------------------
    set(_asset_definitions
        "EDGEIST_MODEL_FILE=\"${EDGEIST_BOARD_MODEL}\""
        "EDGEIST_TRAINABLE_FILE=\"${EDGEIST_BOARD_TRAINABLE}\""
        "EDGEIST_SAMPLES_FILE=\"${EDGEIST_BOARD_SAMPLES}\"")
    set(_asset_files "${EDGEIST_BOARD_MODEL}" "${EDGEIST_BOARD_TRAINABLE}" "${EDGEIST_BOARD_SAMPLES}")
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        list(APPEND _asset_definitions "EDGEIST_RECIPE_FILE=\"${_recipe_file}\"")
        list(APPEND _asset_files "${_recipe_file}")
    elseif(EDGEIST_BOARD_APP MATCHES "^(camera|sensors)$")
        list(APPEND _asset_definitions "EDGEIST_LABELS_FILE=\"${_labels_file}\"")
        list(APPEND _asset_files "${_labels_file}")
    endif()
    set_source_files_properties(${_common}/app/assets.S PROPERTIES
        COMPILE_DEFINITIONS "${_asset_definitions}"
        OBJECT_DEPENDS "${_asset_files}")
    set_source_files_properties(${_app_sources} PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow")
endmacro()
