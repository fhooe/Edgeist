# edgeist::platform_esp8266: flash driver and cycle timer for the ESP8266 (Xtensa L106) on the
# ESP8266 RTOS SDK. Built inside the SDK build of a board (boards/common/cmake/EdgeistEspIdf.cmake):
# it uses the components spi_flash (flash access, cache mapping) and esp8266 (esp_timer, the clock).
if(NOT ESP_PLATFORM)
    message(FATAL_ERROR "platform/esp8266 is built by the ESP8266 RTOS SDK: see boards/common/cmake/EdgeistEspIdf.cmake")
endif()

add_library(edgeist_platform_esp8266 STATIC
    src/cycle_timer.cpp
    src/flash_driver.cpp
)
add_library(edgeist::platform_esp8266 ALIAS edgeist_platform_esp8266)
target_include_directories(edgeist_platform_esp8266 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_esp8266 PUBLIC edgeist::runtime PRIVATE idf::spi_flash idf::esp8266)
edgeist_apply_common_options(edgeist_platform_esp8266)
# The SDK headers are C code with their own style: keep our warning set for our code only.
target_compile_options(edgeist_platform_esp8266 PRIVATE -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
