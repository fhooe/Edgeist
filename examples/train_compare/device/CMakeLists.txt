# The device program of examples/train_compare as a library. It is built for the host
# (the executable in ../host) and for the NUCLEO-H563ZI firmware, which adds this directory
# when it is configured with EDGEIST_BOARD_APP=train_compare.
add_library(edgeist_train_compare_device STATIC
    src/case_files.cpp
    src/runner.cpp
    src/text.cpp
)
add_library(edgeist::train_compare_device ALIAS edgeist_train_compare_device)
target_include_directories(edgeist_train_compare_device PUBLIC include)
target_link_libraries(edgeist_train_compare_device PUBLIC edgeist::distributed edgeist::runtime)
edgeist_apply_common_options(edgeist_train_compare_device)
