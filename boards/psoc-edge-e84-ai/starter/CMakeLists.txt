# The starter of the PSOC Edge E84 AI Kit: the secure Cortex-M33 image that the boot firmware runs
# first (see main.c). A project of its own, because it is built for the Cortex-M33 while the
# firmware of the board is built for the Cortex-M55:
#
#   cmake -S boards/psoc-edge-e84-ai/starter -B build/psoc-edge-e84-ai-starter -G Ninja \
#       -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/arm-none-eabi-gcc.cmake \
#       "-DEDGEIST_TARGET_CPU_FLAGS=-mcpu=cortex-m33 -mfpu=fpv5-sp-d16 -mfloat-abi=hard -mcmse"
#   cmake --build build/psoc-edge-e84-ai-starter
cmake_minimum_required(VERSION 3.20)
project(edgeist_psoc_edge_starter C ASM)

set(_board ${CMAKE_CURRENT_LIST_DIR}/..)
set(EDGEIST_STARTER_VERSION "dev" CACHE STRING "Version the starter prints (the board firmware's build passes Edgeist's)")
set(_drivers ${_board}/drivers)
set(_bsp ${_drivers}/TARGET_KIT_PSE84_AI)
set(_pdl ${_drivers}/mtb-dsl-pse8xxgp/pdl)

# Only the drivers of the starter, not the whole PDL.
set(_pdl_sources)
foreach(_name
        cy_gpio cy_ipc_drv cy_ipc_sema cy_mpc cy_ms_ctl cy_ppc cy_rram cy_scb_common cy_scb_uart
        cy_sysclk_v2 cy_sysint_v2 cy_syslib cy_syspm_pdcm cy_syspm_ppu cy_syspm_v4 ppu_v1)
    list(APPEND _pdl_sources ${_pdl}/drivers/source/${_name}.c)
endforeach()
list(APPEND _pdl_sources ${_pdl}/drivers/source/TOOLCHAIN_GCC_ARM/cy_syslib_ext.S)
add_executable(edgeist-psoc-edge-starter
    main.c
    clocks.c
    protection.c
    syscalls.c
    ${_bsp}/system_edge.c # power of the application domain and the SoCMEM, start of the Cortex-M55
    ${_bsp}/COMPONENT_CM33/COMPONENT_SECURE_DEVICE/s_start_pse84.c
    ${_bsp}/COMPONENT_CM33/COMPONENT_SECURE_DEVICE/s_system_pse84.c
    ${_pdl}/devices/source/cy_device.c
    ${_pdl_sources}
)
target_include_directories(edgeist-psoc-edge-starter PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${_board}/board # board_layout.h, cycfg_system.h
    ${_bsp}
    ${_bsp}/COMPONENT_CM33/COMPONENT_SECURE_DEVICE
    ${_pdl}/drivers/include
    ${_pdl}/devices/include
    ${_pdl}/devices/include/ip
    ${_drivers}/core-lib/include
    ${_drivers}/mtb-srf/include
    ${_drivers}/CMSIS/Include
)
target_compile_definitions(edgeist-psoc-edge-starter PRIVATE
    COMPONENT_CM33 COMPONENT_SECURE_DEVICE CORE_NAME_CM33_0=1
    # No Secure Request Framework: the starter gives the peripherals to the non-secure side
    # instead (cy_pdl_srf.h and the generated cycfg_ppc.h are then not needed).
    CY_SRF_DISABLE
    STARTER_VERSION="${EDGEIST_STARTER_VERSION}"
)
target_compile_options(edgeist-psoc-edge-starter PRIVATE -Os -g)
set_source_files_properties(main.c clocks.c protection.c syscalls.c PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra")
target_link_options(edgeist-psoc-edge-starter PRIVATE
    -T${_bsp}/COMPONENT_CM33/TOOLCHAIN_GCC_ARM/pse84_s_cm33.ld
    -L${CMAKE_CURRENT_LIST_DIR}
    -Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/edgeist-psoc-edge-starter.map
)
# The image the boot firmware accepts: a MCUboot header in front (image.sh, with Infineon's
# edgeprotecttools from the Edge Protect Security Suite).
set(EDGEPROTECTTOOLS "/opt/Tools/ModusToolbox-Edge-Protect-Security-Suite-2.0.0/tools/edgeprotecttools/bin/edgeprotecttools"
    CACHE FILEPATH "edgeprotecttools of Infineon's Edge Protect Security Suite (adds the MCUboot header)")
set(_bin ${CMAKE_CURRENT_BINARY_DIR}/edgeist-psoc-edge-starter.bin)
set(_hex ${CMAKE_CURRENT_BINARY_DIR}/edgeist-psoc-edge-starter.hex)
add_custom_command(TARGET edgeist-psoc-edge-starter POST_BUILD
    COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:edgeist-psoc-edge-starter> ${_bin}
    COMMAND ${CMAKE_SIZE} $<TARGET_FILE:edgeist-psoc-edge-starter>
    VERBATIM)
if(EXISTS "${EDGEPROTECTTOOLS}")
    add_custom_command(TARGET edgeist-psoc-edge-starter POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E env EDGEPROTECTTOOLS=${EDGEPROTECTTOOLS} sh ${CMAKE_CURRENT_LIST_DIR}/image.sh ${_bin} ${_hex}
        VERBATIM)
else()
    message(WARNING "EDGEPROTECTTOOLS=${EDGEPROTECTTOOLS} does not exist: the starter's .hex (with the MCUboot header) is not written")
endif()
