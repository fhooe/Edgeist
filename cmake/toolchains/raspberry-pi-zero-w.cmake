# Cross toolchain for the Raspberry Pi Zero W (and every Raspberry Pi with Raspberry Pi OS 32-bit):
# clang and lld of the PC, with the headers and libraries of the board's Raspberry Pi OS as sysroot.
#
#   cmake --preset raspberry-pi-zero-w-release     (uses this file)
#
# Needs clang and lld (Debian: apt install clang lld) and the sysroot, by default
# build/raspberry-pi-zero-w-sysroot: boards/raspberry-pi-zero-w/tools/sysroot.sh copies it from the
# board or from its SD card image; EDGEIST_RPI_SYSROOT names another one. The code is for the
# ARM1176JZF-S of the BCM2835: ARMv6 with VFPv2 and hard float (the ABI of Raspberry Pi OS 32-bit), in
# ARM state, with unaligned word access, no NEON; programs built so run on every Raspberry Pi with the
# 32-bit system. They link against the C and C++ libraries of the sysroot, which are those of the board.
#
# The programs of the build that CTest runs (the tests) run on the board: run_on_pi.sh copies each
# one over SSH (EDGEIST_RPI_HOST, see boards/raspberry-pi-zero-w/README.md) and runs it there.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR armv6l)

set(_edgeist_rpi_triple arm-linux-gnueabihf)
if(NOT EDGEIST_RPI_SYSROOT)
    get_filename_component(EDGEIST_RPI_SYSROOT "${CMAKE_CURRENT_LIST_DIR}/../../build/raspberry-pi-zero-w-sysroot" ABSOLUTE)
endif()
if(NOT EXISTS "${EDGEIST_RPI_SYSROOT}/usr/include/${_edgeist_rpi_triple}")
    message(FATAL_ERROR "No sysroot of the Raspberry Pi at ${EDGEIST_RPI_SYSROOT}: copy it with boards/raspberry-pi-zero-w/tools/sysroot.sh "
        "(or give one with -DEDGEIST_RPI_SYSROOT=<dir>)")
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES EDGEIST_RPI_SYSROOT)
set(CMAKE_SYSROOT "${EDGEIST_RPI_SYSROOT}")

find_program(EDGEIST_CLANG NAMES clang clang-19 REQUIRED)
find_program(EDGEIST_CLANGXX NAMES clang++ clang++-19 REQUIRED)
set(CMAKE_C_COMPILER "${EDGEIST_CLANG}")
set(CMAKE_ASM_COMPILER "${EDGEIST_CLANG}")
set(CMAKE_CXX_COMPILER "${EDGEIST_CLANGXX}")
set(CMAKE_C_COMPILER_TARGET ${_edgeist_rpi_triple})
set(CMAKE_ASM_COMPILER_TARGET ${_edgeist_rpi_triple})
set(CMAKE_CXX_COMPILER_TARGET ${_edgeist_rpi_triple})

# The binutils of the PC know no Arm objects: the LLVM ones (next to clang) do.
get_filename_component(_edgeist_clang_dir "${EDGEIST_CLANG}" REALPATH)
get_filename_component(_edgeist_clang_dir "${_edgeist_clang_dir}" DIRECTORY)
find_program(CMAKE_AR NAMES llvm-ar HINTS "${_edgeist_clang_dir}" REQUIRED)
find_program(CMAKE_RANLIB NAMES llvm-ranlib HINTS "${_edgeist_clang_dir}" REQUIRED)
find_program(CMAKE_OBJCOPY NAMES llvm-objcopy HINTS "${_edgeist_clang_dir}")
find_program(CMAKE_STRIP NAMES llvm-strip HINTS "${_edgeist_clang_dir}")

# -munaligned-access: the ARM1176 loads a word from any address (Linux sets the U bit of the
# core, as for every ARMv6), and GCC of Raspberry Pi OS assumes it as well; clang would otherwise
# put together every float of unknown alignment from four byte loads (the elements of a parameter
# block in a model image), which made the 1x1 convolutions of MobileNetV3-Small 1.7 times slower.
set(_edgeist_rpi_cpu "-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -marm -munaligned-access")
set(CMAKE_C_FLAGS_INIT "${_edgeist_rpi_cpu}")
set(CMAKE_CXX_FLAGS_INIT "${_edgeist_rpi_cpu}")
set(CMAKE_ASM_FLAGS_INIT "${_edgeist_rpi_cpu}")
foreach(_kind EXE SHARED MODULE)
    set(CMAKE_${_kind}_LINKER_FLAGS_INIT "-fuse-ld=lld")
endforeach()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Programs of the build that CTest runs: on the board, with the paths of the sources and of this
# build directory turned into those of their copy there.
set(CMAKE_CROSSCOMPILING_EMULATOR "${CMAKE_CURRENT_LIST_DIR}/../../boards/raspberry-pi-zero-w/tools/run_on_pi.sh;--source;${CMAKE_SOURCE_DIR};--build;${CMAKE_BINARY_DIR};--")
