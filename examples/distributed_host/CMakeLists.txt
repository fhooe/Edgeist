# One process per node over TCP (POSIX hosts). See README.md.
add_executable(edgeist-distributed-host src/main.cpp)
target_link_libraries(edgeist-distributed-host PRIVATE edgeist::transport_posix_tcp edgeist_example_mnist)
# default_partitions.hpp, shared with the NUCLEO-H563ZI firmware
target_include_directories(edgeist-distributed-host PRIVATE ${PROJECT_SOURCE_DIR}/examples/common/include)
edgeist_apply_common_options(edgeist-distributed-host)

# Writes a small MLP in NMCF form, so the demo has more than two layers to split.
add_executable(edgeist-make-mlp-model src/make_mlp_model.cpp)
target_link_libraries(edgeist-make-mlp-model PRIVATE edgeist::runtime)
edgeist_apply_common_options(edgeist-make-mlp-model)

if(EDGEIST_BUILD_TESTS)
    enable_testing()
    # The default partition table: even for a chain, on valid cuts for a model with skip connections.
    add_executable(edgeist_default_partitions_tests tests/test_default_partitions.cpp)
    target_link_libraries(edgeist_default_partitions_tests PRIVATE edgeist::runtime)
    target_include_directories(edgeist_default_partitions_tests PRIVATE
        ${PROJECT_SOURCE_DIR}/examples/common/include
        ${PROJECT_SOURCE_DIR}/tests) # test_support.hpp
    edgeist_apply_common_options(edgeist_default_partitions_tests)
    add_test(NAME edgeist_default_partitions_tests COMMAND edgeist_default_partitions_tests)

    # Three processes on 127.0.0.1; node 0 repeats the run on one runtime and requires
    # bit-identical outputs, losses and parameters. Without training support the same
    # script checks distributed inference only.
    # A cross build leaves the demos out: the script starts the node programs on the PC.
    if(CMAKE_CROSSCOMPILING)
        message(STATUS "Edgeist: cross build, the demos of examples/distributed_host are not registered (run_local.sh starts the programs on the PC)")
    else()
        if(EDGEIST_ENABLE_TRAINING)
            set(_demo_mode train)
        else()
            set(_demo_mode inference)
        endif()
        add_test(NAME edgeist_distributed_host_demo
            COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/run_local.sh ${CMAKE_BINARY_DIR} 3 ${_demo_mode})
        set_tests_properties(edgeist_distributed_host_demo PROPERTIES
            PASS_REGULAR_EXPRESSION "Single-process check: inference outputs identical [^\n]*training losses identical [^\n]*parameters identical"
            ENVIRONMENT "EDGEIST_DEMO_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/demo"
            TIMEOUT 120)

        # The same demo with a model that has a skip connection, written by the exporter (needs
        # numpy). The default split has to avoid the skip: the nodes get the layers [0, 1),
        # [1, 5) and [5, 7) instead of the even [0, 2), [2, 4), [4, 7).
        find_package(Python3 COMPONENTS Interpreter)
        set(_numpy_missing 1)
        if(Python3_Interpreter_FOUND)
            execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                RESULT_VARIABLE _numpy_missing OUTPUT_QUIET ERROR_QUIET)
        endif()
        if(NOT _numpy_missing)
            set(_residual_dir ${CMAKE_CURRENT_BINARY_DIR}/residual_model)
            add_test(NAME edgeist_distributed_host_residual_model
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/make_residual_model.py ${_residual_dir})
            set_tests_properties(edgeist_distributed_host_residual_model PROPERTIES FIXTURES_SETUP edgeist_distributed_residual_model)
            add_test(NAME edgeist_distributed_host_residual_demo
                COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/run_local.sh ${CMAKE_BINARY_DIR} 3 ${_demo_mode})
            set_tests_properties(edgeist_distributed_host_residual_demo PROPERTIES
                FIXTURES_REQUIRED edgeist_distributed_residual_model
                PASS_REGULAR_EXPRESSION "layers \\[0, 1\\) of 7.*Single-process check: inference outputs identical [^\n]*training losses identical [^\n]*parameters identical.*layers \\[1, 5\\) of 7.*layers \\[5, 7\\) of 7"
                ENVIRONMENT "EDGEIST_DEMO_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/residual_demo;EDGEIST_DEMO_BASE_PORT=47330;EDGEIST_DEMO_MODEL=${_residual_dir}/model.hex;EDGEIST_DEMO_TRAINABLE=${_residual_dir}/model_trainable.hex"
                TIMEOUT 120)
        endif()
    endif()
endif()
