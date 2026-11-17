# Cross toolchain: GNU Arm Embedded (arm-none-eabi-gcc) with newlib-nano.
#
#   cmake --preset stm32h563zi-debug        (uses this file)
#
# arm-none-eabi-gcc must be on the PATH. The CPU flags default to the Cortex-M33 with
# single-precision FPU of the STM32H5; set EDGEIST_TARGET_CPU_FLAGS for another core.
# C++ is built without exceptions and RTTI, which is what the Edgeist libraries are
# written for on a microcontroller.
set(CMAKE_SYSTEM_NAME               Generic)
set(CMAKE_SYSTEM_PROCESSOR          arm)

set(TOOLCHAIN_PREFIX                arm-none-eabi-)

set(CMAKE_C_COMPILER                ${TOOLCHAIN_PREFIX}gcc)
set(CMAKE_ASM_COMPILER              ${CMAKE_C_COMPILER})
set(CMAKE_CXX_COMPILER              ${TOOLCHAIN_PREFIX}g++)
set(CMAKE_OBJCOPY                   ${TOOLCHAIN_PREFIX}objcopy)
set(CMAKE_SIZE                      ${TOOLCHAIN_PREFIX}size)

set(CMAKE_EXECUTABLE_SUFFIX_ASM     ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_C       ".elf")
set(CMAKE_EXECUTABLE_SUFFIX_CXX     ".elf")

# The compiler checks cannot link an executable without the board's linker script.
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if(NOT DEFINED EDGEIST_TARGET_CPU_FLAGS)
    set(EDGEIST_TARGET_CPU_FLAGS "-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard")
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES EDGEIST_TARGET_CPU_FLAGS)

set(CMAKE_C_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} -fdata-sections -ffunction-sections")
set(CMAKE_ASM_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} -x assembler-with-cpp")
set(CMAKE_CXX_FLAGS "${CMAKE_C_FLAGS} -fno-rtti -fno-exceptions -fno-threadsafe-statics")

set(CMAKE_C_FLAGS_DEBUG "-O0 -g3")
set(CMAKE_C_FLAGS_RELEASE "-Os -g0")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3")
set(CMAKE_CXX_FLAGS_RELEASE "-Os -g0")

# newlib-nano; the board project supplies the system calls (syscalls.c, sysmem.c).
set(CMAKE_EXE_LINKER_FLAGS "${EDGEIST_TARGET_CPU_FLAGS} --specs=nano.specs -Wl,--gc-sections")
set(TOOLCHAIN_LINK_LIBRARIES "m")

# Look for libraries and headers of the target only, for programs on the host only.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
