# One process per node over TCP (POSIX hosts). See README.md.
add_executable(edgeist-distributed-host src/main.cpp)
target_link_libraries(edgeist-distributed-host PRIVATE edgeist::transport_posix_tcp edgeist_example_mnist)
edgeist_apply_common_options(edgeist-distributed-host)

# Writes a small MLP in NMCF form, so the demo has more than two layers to split.
add_executable(edgeist-make-mlp-model src/make_mlp_model.cpp)
target_link_libraries(edgeist-make-mlp-model PRIVATE edgeist::runtime)
edgeist_apply_common_options(edgeist-make-mlp-model)

if(EDGEIST_BUILD_TESTS)
    enable_testing()
    # Three processes on 127.0.0.1; node 0 repeats the run on one runtime and requires
    # bit-identical outputs, losses and parameters. Without training support the same
    # script checks distributed inference only.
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
endif()
