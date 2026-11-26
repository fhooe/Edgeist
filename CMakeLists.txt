cmake_minimum_required(VERSION 3.21)

project(edgeist_V2 VERSION 2.1.0 LANGUAGES CXX DESCRIPTION "Robust embedded neural-network runtime and tooling")

# Build output, with the generated headers of a firmware (one of them holds a WLAN password),
# never goes into the source directory.
if(CMAKE_BINARY_DIR STREQUAL CMAKE_SOURCE_DIR)
    message(FATAL_ERROR "Edgeist is not built inside its source directory: use a preset (cmake --preset host-debug) or -B build/<name>")
endif()

option(EDGEIST_BUILD_TESTS "Build Edgeist unit and validation tests" ON)
option(EDGEIST_BUILD_EXAMPLES "Build desktop and embedded examples" ON)
option(EDGEIST_ENABLE_TRAINING "Compile training runtime support" ON)
option(EDGEIST_ENABLE_EXCEPTIONS "Enable C++ exceptions in examples/tools" ON)
option(EDGEIST_ENABLE_RTTI "Enable C++ run-time type information (the libraries do not need it)" ON)
set(EDGEIST_BOARD "" CACHE STRING "Board firmware to build, a directory under boards/ (nucleo-h563zi, nucleo-f767zi, frdm-mcxn947, nucleo-n657x0-q, psoc-edge-e84-ai, mcbstm32f200, sipeed-m0s-dock: cross builds; raspberry-pi-zero-w: a Linux board, cross or on the board)")
option(EDGEIST_ENABLE_ASAN "Enable AddressSanitizer for host builds" OFF)
option(EDGEIST_ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer for host builds" OFF)
option(EDGEIST_DETERMINISTIC_MATH "Favor deterministic math settings over fastest math" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(EdgeistCompilerOptions)
include(EdgeistLwip)

# Edgeist itself is C++. C (and assembly, for the board firmware) is only needed for
# third-party code: lwIP in the host test of the lwip_tcp transport, HAL and lwIP on boards.
include(CheckLanguage)
check_language(C)
if(CMAKE_C_COMPILER)
    enable_language(C)
endif()
if(CMAKE_CROSSCOMPILING OR EDGEIST_BOARD)
    enable_language(ASM) # the assets of a board firmware (boards/common/app/assets.S)
endif()

# A build for an operating system is a host build: the host transports, examples and tests, on the
# PC, and also for a Linux board (raspberry-pi-zero-w), natively on the board or cross-compiled
# (cmake/toolchains/raspberry-pi-zero-w.cmake; the tests then run on the board). A cross build for
# a microcontroller (CMAKE_SYSTEM_NAME "Generic", see cmake/toolchains) gets the chip-independent
# libraries and the board firmware.
if(CMAKE_SYSTEM_NAME STREQUAL "Generic")
    set(EDGEIST_HOST_BUILD OFF)
else()
    set(EDGEIST_HOST_BUILD ON)
endif()

add_subdirectory(runtime)
add_subdirectory(distributed)
if(EDGEIST_HOST_BUILD AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_subdirectory(platform/linux) # the drivers of a Linux board, tested on every Linux host
endif()

if(EDGEIST_BUILD_EXAMPLES)
    add_subdirectory(examples/desktop)
    add_subdirectory(examples/camera)
    if(TARGET edgeist::transport_posix_tcp)
        add_subdirectory(examples/distributed_host)
    endif()
    add_subdirectory(examples/embedded)
    add_subdirectory(examples/mnist_training)
    add_subdirectory(examples/own_model) # a model of your own, from PyTorch to the device, by hand
    add_subdirectory(examples/train_compare)
endif()

# Board firmware: everything board-specific lives in boards/<EDGEIST_BOARD>/ (see boards/README.md).
# A microcontroller board refuses a host build itself (its CMakeLists.txt); a Linux board builds
# on the PC as well, for its tests.
if(EDGEIST_BOARD)
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/boards/${EDGEIST_BOARD}/CMakeLists.txt)
        message(FATAL_ERROR "EDGEIST_BOARD=${EDGEIST_BOARD}: no such board in boards/")
    endif()
    add_subdirectory(boards/${EDGEIST_BOARD})
endif()

if(EDGEIST_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
