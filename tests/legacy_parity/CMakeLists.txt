# Builds tests/legacy_parity_probe.cpp against the runtime library of another checkout of
# this repository (any commit from c31c625 on), with that checkout's own compiler options.
# Used by tools/record_legacy_parity.sh to record tests/legacy_parity_digests.txt; the main
# build does not include this directory (it builds the probe against the current runtime in
# tests/CMakeLists.txt). See doc/testing.md.
#
#   cmake -S tests/legacy_parity -B <build dir> -G Ninja -DEDGEIST_ROOT=<checkout> -DCMAKE_BUILD_TYPE=Release
#   cmake --build <build dir>
cmake_minimum_required(VERSION 3.21)
project(edgeist_legacy_parity LANGUAGES CXX)

set(EDGEIST_ROOT "" CACHE PATH "Checkout of the repository whose runtime the probe is linked against")
if(NOT EXISTS "${EDGEIST_ROOT}/runtime/CMakeLists.txt")
    message(FATAL_ERROR "EDGEIST_ROOT=${EDGEIST_ROOT} is not a checkout of the repository")
endif()

# The options of the root CMakeLists.txt that the runtime library and its compiler options read.
option(EDGEIST_ENABLE_TRAINING "Compile training runtime support" ON)
option(EDGEIST_ENABLE_EXCEPTIONS "Enable C++ exceptions" ON)
option(EDGEIST_ENABLE_RTTI "Enable C++ run-time type information" ON)
option(EDGEIST_ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(EDGEIST_ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)
option(EDGEIST_DETERMINISTIC_MATH "Favor deterministic math settings over fastest math" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${EDGEIST_ROOT}/cmake")
include(EdgeistCompilerOptions)
add_subdirectory("${EDGEIST_ROOT}/runtime" runtime)

add_executable(legacy_parity_probe "${CMAKE_CURRENT_SOURCE_DIR}/../legacy_parity_probe.cpp")
target_link_libraries(legacy_parity_probe PRIVATE edgeist::runtime)
edgeist_apply_common_options(legacy_parity_probe)
