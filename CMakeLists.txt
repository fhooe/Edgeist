cmake_minimum_required(VERSION 3.21)

project(edgeist_V2 VERSION 2.0.0 LANGUAGES CXX DESCRIPTION "Robust embedded neural-network runtime and tooling")

option(EDGEIST_BUILD_TESTS "Build Edgeist unit and validation tests" ON)
option(EDGEIST_BUILD_EXAMPLES "Build desktop and embedded examples" ON)
option(EDGEIST_ENABLE_TRAINING "Compile training runtime support" ON)
option(EDGEIST_ENABLE_EXCEPTIONS "Enable C++ exceptions in examples/tools" ON)
option(EDGEIST_ENABLE_RTTI "Enable C++ run-time type information (the libraries do not need it)" ON)
set(EDGEIST_BOARD "" CACHE STRING "Cross builds: board firmware to build (stm32h563zi)")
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
if(CMAKE_CROSSCOMPILING)
    enable_language(ASM)
endif()

# Host builds get the host transports, examples and tests; a cross build (CMAKE_SYSTEM_NAME
# "Generic", see cmake/toolchains) gets the chip-independent libraries and the board firmware.
if(CMAKE_CROSSCOMPILING)
    set(EDGEIST_HOST_BUILD OFF)
else()
    set(EDGEIST_HOST_BUILD ON)
endif()

add_subdirectory(runtime)
add_subdirectory(distributed)

if(EDGEIST_BUILD_EXAMPLES)
    add_subdirectory(examples/desktop)
    if(TARGET edgeist::transport_posix_tcp)
        add_subdirectory(examples/distributed_host)
    endif()
    add_subdirectory(examples/embedded)
    add_subdirectory(examples/mnist_training)
endif()

if(CMAKE_CROSSCOMPILING AND EDGEIST_BOARD STREQUAL "stm32h563zi")
    add_subdirectory(examples/stm32-h563zi)
elseif(EDGEIST_BOARD)
    message(FATAL_ERROR "EDGEIST_BOARD=${EDGEIST_BOARD}: unknown board, or not a cross build (use a stm32h563zi-* preset)")
endif()

if(EDGEIST_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
