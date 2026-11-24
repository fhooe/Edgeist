# edgeist::platform_psoc_edge: checkpoints in the external QSPI NOR flash (QspiNorFlashDriver over
# psoc_edge_port.h) and the cycle timer for Infineon PSOC Edge devices (Cortex-M55).
# Needs the PDL of the board: the firmware build (boards/common/cmake/EdgeistFirmware.cmake)
# passes its interface target (include paths and device defines) in EDGEIST_PLATFORM_HAL_TARGET.
if(NOT EDGEIST_PLATFORM_HAL_TARGET)
    message(FATAL_ERROR "platform/psoc_edge needs EDGEIST_PLATFORM_HAL_TARGET (the board's PDL interface target)")
endif()

add_library(edgeist_platform_psoc_edge STATIC
    src/cycle_timer.cpp
    src/qspi_nor_flash_driver.cpp
)
add_library(edgeist::platform_psoc_edge ALIAS edgeist_platform_psoc_edge)
target_include_directories(edgeist_platform_psoc_edge PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_psoc_edge PUBLIC edgeist::runtime PRIVATE ${EDGEIST_PLATFORM_HAL_TARGET})
edgeist_apply_common_options(edgeist_platform_psoc_edge)
# The PDL headers are C code with their own style: keep our warning set for our code only.
target_compile_options(edgeist_platform_psoc_edge PRIVATE -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
