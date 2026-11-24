# Reader for the packed MNIST record format; also used by examples/distributed_host.
add_library(edgeist_example_mnist STATIC src/mnist_dataset.cpp)
target_include_directories(edgeist_example_mnist PUBLIC include)
target_link_libraries(edgeist_example_mnist PUBLIC edgeist::runtime)
edgeist_apply_common_options(edgeist_example_mnist)

add_executable(edgeist-desktop src/main.cpp)
target_link_libraries(edgeist-desktop PRIVATE edgeist_example_mnist)
target_compile_definitions(edgeist-desktop PRIVATE EDGEIST_DESKTOP_VERSION="${PROJECT_VERSION}")
edgeist_apply_common_options(edgeist-desktop)

if(EDGEIST_BUILD_TESTS)
    enable_testing()
    set(_fixture_dir ${PROJECT_SOURCE_DIR}/examples/mnist_training)
    set(_fixture_args
        --model ${_fixture_dir}/model.hex
        --trainable ${_fixture_dir}/model_trainable.hex
    )
    set(_fixture_data ${_fixture_dir}/mnist_train_all_random.bin)

    add_test(NAME edgeist_desktop_version COMMAND edgeist-desktop --version)
    set_tests_properties(edgeist_desktop_version PROPERTIES PASS_REGULAR_EXPRESSION "version ${PROJECT_VERSION}")

    # Today's behaviour: no dataset arguments means validate + memory report.
    add_test(NAME edgeist_desktop_validate_only COMMAND edgeist-desktop ${_fixture_args})
    set_tests_properties(edgeist_desktop_validate_only PROPERTIES
        PASS_REGULAR_EXPRESSION "Model validated successfully.*\"total_peak_sram_bytes\"")

    # Evaluation needs no training support, so it also runs in the inference-only preset.
    add_test(NAME edgeist_desktop_evaluate_smoke COMMAND edgeist-desktop ${_fixture_args} --test-images ${_fixture_data})
    set_tests_properties(edgeist_desktop_evaluate_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "Test records: 5.*Accuracy before training: [0-9.]+%")

    # A file that is not a whole number of 3137-byte records must be rejected, not shortened.
    add_test(NAME edgeist_desktop_rejects_truncated_dataset COMMAND edgeist-desktop ${_fixture_args} --test-images ${_fixture_dir}/model.hex)
    set_tests_properties(edgeist_desktop_rejects_truncated_dataset PROPERTIES PASS_REGULAR_EXPRESSION "truncated record")

    # (Not in a cross build: the CMake script runs the program itself, on the PC.)
    if(EDGEIST_ENABLE_TRAINING AND NOT CMAKE_CROSSCOMPILING)
        # Train on the 5-record fixture, check that the loss falls and the checkpoint round-trips.
        add_test(NAME edgeist_desktop_mnist_smoke
            COMMAND ${CMAKE_COMMAND}
                -DDESKTOP=$<TARGET_FILE:edgeist-desktop>
                -DMODEL=${_fixture_dir}/model.hex
                -DTRAINABLE=${_fixture_dir}/model_trainable.hex
                -DDATA=${_fixture_data}
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/smoke
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/mnist_smoke.cmake)

        # Full MNIST run: only when the packed files are available.
        #   cmake --preset host-release -DEDGEIST_MNIST_DIR=/path/to/packed   (or export EDGEIST_MNIST_DIR)
        #   ctest --preset host-release -L mnist_full
        if(NOT EDGEIST_MNIST_DIR AND DEFINED ENV{EDGEIST_MNIST_DIR})
            set(EDGEIST_MNIST_DIR "$ENV{EDGEIST_MNIST_DIR}")
        endif()
        if(EDGEIST_MNIST_DIR)
            add_test(NAME edgeist_desktop_mnist_full
                COMMAND edgeist-desktop ${_fixture_args}
                    --train-images ${EDGEIST_MNIST_DIR}/mnist_train_all_random.bin
                    --test-images ${EDGEIST_MNIST_DIR}/mnist_test_all_random.bin
                    --epochs 1 --batch-size 64 --learning-rate 0.001 --optimizer sgd
                    --min-accuracy 75)   # measured: 78.87 % with tools/pack_mnist_idx.py --seed 0
            set_tests_properties(edgeist_desktop_mnist_full PROPERTIES LABELS mnist_full TIMEOUT 1800)
        endif()
    endif()
endif()
