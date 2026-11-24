# edgeist::platform_stm32n6: checkpoints in the external NOR flash (XspiNorFlashDriver over nor_port.h) and cycle timer for STM32N6 devices.
# Needs the ST HAL of the board: the firmware build (boards/common/cmake/EdgeistFirmware.cmake)
# passes its interface target (include paths and device defines) in EDGEIST_PLATFORM_HAL_TARGET.
if(NOT EDGEIST_PLATFORM_HAL_TARGET)
    message(FATAL_ERROR "platform/stm32n6 needs EDGEIST_PLATFORM_HAL_TARGET (the board's HAL interface target)")
endif()

add_library(edgeist_platform_stm32n6 STATIC
    src/cycle_timer.cpp
    src/xspi_nor_flash_driver.cpp
)
add_library(edgeist::platform_stm32n6 ALIAS edgeist_platform_stm32n6)
target_include_directories(edgeist_platform_stm32n6 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_stm32n6 PUBLIC edgeist::runtime PRIVATE ${EDGEIST_PLATFORM_HAL_TARGET})
edgeist_apply_common_options(edgeist_platform_stm32n6)
# The HAL headers are C code with their own style: keep our warning set for our code only.
target_compile_options(edgeist_platform_stm32n6 PRIVATE -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
