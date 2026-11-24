# Cross toolchain: the bare-metal RISC-V GCC riscv64-unknown-elf with Picolibc, as Bouffalo Lab
# distributes it for its SDK 2.3.38 and later (GCC 14.3.0, https://github.com/bouffalolab/toolchain,
# release "default"). Despite its name it builds 32-bit code: the multilib follows -march/-mabi.
#
#   cmake --preset sipeed-m0s-dock-release        (uses this file)
#
# The compiler is looked up in EDGEIST_RISCV_GCC_DIR (cache variable or environment variable: the
# bin/ directory of the toolchain), then on the PATH, then in ~/bouffalo/gcc-riscv-14.3.0/riscv64-unknown-elf/bin.
# EDGEIST_TARGET_CPU_FLAGS selects the core; the default is the T-Head E907 of the Bouffalo BL616
# (RV32IMAFC, single-precision float ABI ilp32f). The E907's own extensions (DSP, T-Head) are left
# out: the code runs on any RV32IMAFC core that loads and stores misaligned words in hardware.
#
# -mtune=thead-c906 -mno-strict-align: the E907 does that in the cached memory (mxstatus.MM, which
# the board's startup code sets before any C code runs), as fast as for aligned words. GCC 14 has no
# tuning for the E907; its default one (rocket) takes misaligned accesses for slow and copies a word
# of unknown alignment byte by byte, at -Os through a call of memcpy(): every float element the
# kernels read (runtime/src/layers/typed_access.hpp) cost a call, and Picolibc's memcpy() copies byte
# by byte. The tuning of T-Head's C906 differs from the default only in that and in the cost of a
# division (the same code for the runtime's kernels otherwise); with it the element is one load.
# In the uncached memory (the BL616's addresses 0x2xxxxxxx: peripherals, the WLAN's buffers) a
# misaligned access is a fault: the board compiles its own C code and the vendor's with
# -mstrict-align. The measurements are in boards/sipeed-m0s-dock/README.md, "Speed".
#
# C++ is built without exceptions and RTTI, as on the Arm boards. The C library is Picolibc, the
# default of this toolchain: its printf prints floating-point numbers, and errno lives in thread-local
# storage, so the board's startup code sets up a TLS block (and FreeRTOS one per task). The board
# supplies the startup code (-nostartfiles) and the console streams (stdin/stdout/stderr).
set(CMAKE_SYSTEM_NAME               Generic)
set(CMAKE_SYSTEM_PROCESSOR          riscv32)

set(TOOLCHAIN_PREFIX                riscv64-unknown-elf-)

if(NOT DEFINED EDGEIST_RISCV_GCC_DIR AND DEFINED ENV{EDGEIST_RISCV_GCC_DIR})
    set(EDGEIST_RISCV_GCC_DIR "$ENV{EDGEIST_RISCV_GCC_DIR}")
endif()
set(EDGEIST_RISCV_GCC_DIR "${EDGEIST_RISCV_GCC_DIR}" CACHE PATH
    "bin/ directory of the riscv64-unknown-elf GCC (empty: the PATH, then ~/bouffalo/gcc-riscv-14.3.0/riscv64-unknown-elf/bin)")
find_program(EDGEIST_RISCV_GCC ${TOOLCHAIN_PREFIX}gcc
    HINTS ${EDGEIST_RISCV_GCC_DIR}
    PATHS $ENV{HOME}/bouffalo/gcc-riscv-14.3.0/riscv64-unknown-elf/bin
    NO_CMAKE_FIND_ROOT_PATH)
if(NOT EDGEIST_RISCV_GCC)
    message(FATAL_ERROR "${TOOLCHAIN_PREFIX}gcc not found: set EDGEIST_RISCV_GCC_DIR to the bin/ directory of the RISC-V GCC "
        "(Bouffalo's GCC 14.3, https://github.com/bouffalolab/toolchain/releases/tag/default)")
endif()
get_filename_component(_edgeist_riscv_bin "${EDGEIST_RISCV_GCC}" DIRECTORY)

set(CMAKE_C_COMPILER                ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}gcc)
set(CMAKE_ASM_COMPILER              ${CMAKE_C_COMPILER})
set(CMAKE_CXX_COMPILER              ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}g++)
set(CMAKE_OBJCOPY                   ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}objcopy)
set(CMAKE_SIZE                      ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}size)
set(CMAKE_AR                        ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}gcc-ar)
set(CMAKE_RANLIB                    ${_edgeist_riscv_bin}/${TOOLCHAIN_PREFIX}gcc-ranlib)

set(CMAKE_EXECUTABLE_SUFFIX_ASM     ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_C       ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_CXX     ".elf")

# The compiler checks cannot link an executable without the board's linker script.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if(NOT DEFINED EDGEIST_TARGET_CPU_FLAGS)
    set(EDGEIST_TARGET_CPU_FLAGS "-march=rv32imafc_zicsr_zifencei -mabi=ilp32f -mtune=thead-c906 -mno-strict-align")
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES EDGEIST_TARGET_CPU_FLAGS EDGEIST_RISCV_GCC_DIR)

set(CMAKE_C_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} -fdata-sections -ffunction-sections")
set(CMAKE_ASM_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} -x assembler-with-cpp")
set(CMAKE_CXX_FLAGS "${CMAKE_C_FLAGS} -fno-rtti -fno-exceptions -fno-threadsafe-statics")

# Release for speed (-O2), as Bouffalo's SDK builds its code and the ESP-IDF boards build theirs
# (CONFIG_COMPILER_OPTIMIZATION_PERF): on the E907 the kernels run 13 to 23 % faster than with -Os,
# for about a fifth more code, with the same results (floating-point contraction stays off, see
# cmake/EdgeistCompilerOptions.cmake). The board compiles the vendor code with -fno-builtin, as the
# SDK does: -O2 would otherwise turn loops of its RAM code into calls of memset() in the flash.
set(CMAKE_C_FLAGS_DEBUG "-O0 -g3")
set(CMAKE_C_FLAGS_RELEASE "-O2 -g0")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3")
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -g0")

# Picolibc without its crt0: the board project supplies the reset code, the console streams and
# the system calls (startup/).
set(CMAKE_EXE_LINKER_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} -nostartfiles -Wl,--gc-sections")
set(TOOLCHAIN_LINK_LIBRARIES "m")

# Look for libraries and headers of the target only, for programs on the host only.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
