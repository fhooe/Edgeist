# edgeist::platform_esp32: flash driver, cycle timer and the helper on the second core for the
# chips of the ESP32 family on ESP-IDF, Xtensa (ESP32) and RISC-V (ESP32-C6) alike. Built inside
# the ESP-IDF build of a board (boards/common/cmake/EdgeistEspIdf.cmake): it uses the components
# spi_flash (esp_flash, cache mapping), esp_timer, esp_hw_support (the cycle counter and the
# number of the core) and freertos (the helper task).
if(NOT ESP_PLATFORM)
    message(FATAL_ERROR "platform/esp32 is built by ESP-IDF: see boards/common/cmake/EdgeistEspIdf.cmake")
endif()

add_library(edgeist_platform_esp32 STATIC
    src/cycle_timer.cpp
    src/flash_driver.cpp
    src/second_core.cpp
)
add_library(edgeist::platform_esp32 ALIAS edgeist_platform_esp32)
target_include_directories(edgeist_platform_esp32 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_esp32 PUBLIC edgeist::runtime PRIVATE idf::spi_flash idf::esp_timer idf::esp_hw_support idf::esp_rom idf::freertos)
edgeist_apply_common_options(edgeist_platform_esp32)
# The ESP-IDF headers are C code with their own style: keep our warning set for our code only.
target_compile_options(edgeist_platform_esp32 PRIVATE -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
