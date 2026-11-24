# edgeist::platform_linux: flash driver and cycle timer of a Linux board (boards/raspberry-pi-zero-w):
# the checkpoint slots in a file that the board maps into the address space (board_storage_region()
# of edgeist_board.h), and an interval timer on the monotonic clock. Plain POSIX: built by the
# firmware of a Linux board and, in every host build on Linux, for its tests (tests/test_linux_flash.cpp).
if(TARGET edgeist_platform_linux)
    return()
endif()

add_library(edgeist_platform_linux STATIC
    src/cycle_timer.cpp
    src/flash_driver.cpp
)
add_library(edgeist::platform_linux ALIAS edgeist_platform_linux)
target_include_directories(edgeist_platform_linux PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edgeist_platform_linux PUBLIC edgeist::runtime)
edgeist_apply_common_options(edgeist_platform_linux)
