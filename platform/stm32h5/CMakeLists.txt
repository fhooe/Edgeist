# edgeist::platform_stm32h5: flash driver and cycle timer for STM32H5 devices.
# Needs the ST HAL of the board project: pass its interface target (include paths and
# device defines) in EDGEIST_STM32H5_HAL_TARGET before adding this directory.
if(NOT EDGEIST_STM32H5_HAL_TARGET)
    message(FATAL_ERROR "platform/stm32h5 needs EDGEIST_STM32H5_HAL_TARGET (the board's HAL interface target)")
endif()

add_library(edgeist_platform_stm32h5 STATIC
    src/cycle_timer.cpp
    src/flash_driver.cpp
)
add_library(edgeist::platform_stm32h5 ALIAS edgeist_platform_stm32h5)
target_include_directories(edgeist_platform_stm32h5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_stm32h5 PUBLIC edgeist::runtime PRIVATE ${EDGEIST_STM32H5_HAL_TARGET})
edgeist_apply_common_options(edgeist_platform_stm32h5)
# The HAL headers are C code with their own style: keep our warning set for our code only.
target_compile_options(edgeist_platform_stm32h5 PRIVATE -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
