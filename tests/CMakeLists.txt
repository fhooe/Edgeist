find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Adds a test executable that links the runtime and knows where the Python golden model lives.
# Extra libraries can be passed after the LIBS keyword.
function(edgeist_add_test name)
    cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
    add_executable(${name} ${ARG_UNPARSED_ARGUMENTS})
    target_link_libraries(${name} PRIVATE edgeist::runtime ${ARG_LIBS})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(${name} PRIVATE
        EDGEIST_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
        EDGEIST_PYTHON_GOLDEN_MODEL="${PROJECT_SOURCE_DIR}/tools/python_golden_model.py"
    )
    edgeist_apply_common_options(${name})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

# The original runtime test binary exercises training entry points unconditionally,
# so it is only built when training is compiled in (as before: the inference-only
# preset never built it).
if(EDGEIST_ENABLE_TRAINING)
    add_executable(edgeist_runtime_tests
        test_runtime.cpp
    )

    target_link_libraries(edgeist_runtime_tests PRIVATE edgeist::runtime)
    target_include_directories(edgeist_runtime_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(edgeist_runtime_tests PRIVATE
        EDGEIST_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
        EDGEIST_PYTHON_GOLDEN_MODEL="${PROJECT_SOURCE_DIR}/tools/python_golden_model.py"
    )
    edgeist_apply_common_options(edgeist_runtime_tests)

    add_test(NAME edgeist_runtime_tests COMMAND edgeist_runtime_tests)
endif()
add_test(NAME edgeist_python_golden_model COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/python_golden_model.py --case all)

# Tests below compile in both configurations; training cases are guarded with
# EDGEIST_ENABLE_TRAINING inside the sources.
edgeist_add_test(edgeist_loss_tests test_losses.cpp)
edgeist_add_test(edgeist_checkpoint_tests test_checkpoint.cpp)
edgeist_add_test(edgeist_partition_tests test_partition.cpp)
edgeist_add_test(edgeist_distributed_tests test_distributed.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
if(TARGET edgeist::transport_posix_tcp)
    find_package(Threads REQUIRED)
    edgeist_add_test(edgeist_posix_tcp_tests test_posix_tcp.cpp LIBS edgeist::transport_posix_tcp Threads::Threads)
endif()

# lwip_tcp against the vendored lwIP with a loopback interface (needs a C compiler for lwIP).
if(CMAKE_C_COMPILER_LOADED AND NOT MSVC)
    edgeist_add_lwip(edgeist_test_lwip PORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/lwip_host)
    edgeist_add_lwip_tcp_transport(edgeist_transport_lwip_tcp_host edgeist_test_lwip)
    edgeist_add_test(edgeist_lwip_tcp_tests test_lwip_tcp.cpp LIBS edgeist_transport_lwip_tcp_host edgeist_test_lwip)
endif()

# Host-testable part of the STM32H5 flash driver (header only; the driver itself needs the HAL).
edgeist_add_test(edgeist_stm32h5_flash_layout_tests test_stm32h5_flash_layout.cpp)
target_include_directories(edgeist_stm32h5_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/stm32h5/include)
