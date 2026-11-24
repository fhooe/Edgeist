# Train on the PC and on the device, then compare. See README.md.
#
#   device/   the device program as a library (also built into the NUCLEO-H563ZI firmware)
#   host/     edgeist-train-compare: the device program on the host
#   *.py      export of a case, PC training, comparison (numpy; PyTorch optional)
add_subdirectory(device)

add_executable(edgeist-train-compare host/main.cpp)
target_link_libraries(edgeist-train-compare PRIVATE edgeist::train_compare_device edgeist::transport_host_loopback)
target_include_directories(edgeist-train-compare PRIVATE ${PROJECT_SOURCE_DIR}/examples/common/include) # default_partitions.hpp
target_compile_definitions(edgeist-train-compare PRIVATE EDGEIST_TRAIN_COMPARE_VERSION="${PROJECT_VERSION}")
edgeist_apply_common_options(edgeist-train-compare)

if(EDGEIST_BUILD_TESTS)
    enable_testing()

    # The device module without the Python side: text log, file readers, error paths.
    add_executable(edgeist_train_compare_device_tests tests/test_device_module.cpp)
    target_link_libraries(edgeist_train_compare_device_tests PRIVATE edgeist::train_compare_device)
    target_include_directories(edgeist_train_compare_device_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests) # test_support.hpp
    edgeist_apply_common_options(edgeist_train_compare_device_tests)
    add_test(NAME edgeist_train_compare_device_tests COMMAND edgeist_train_compare_device_tests)

    # The workflow itself needs numpy (as the exporter tests in tests/CMakeLists.txt do).
    find_package(Python3 COMPONENTS Interpreter)
    set(_numpy_missing 1)
    if(Python3_Interpreter_FOUND)
        execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
            RESULT_VARIABLE _numpy_missing OUTPUT_QUIET ERROR_QUIET)
    endif()
    if(_numpy_missing)
        message(STATUS "Edgeist: numpy not found; the tests of examples/train_compare are not registered")
    elseif(CMAKE_CROSSCOMPILING)
        # The workflow runs the device program from Python on the PC (export_case.py --planner,
        # run_flow.py): a program of a cross build runs on the board only (the emulator of CTest
        # starts test programs, not what a script starts). The device module's own test above runs.
        message(STATUS "Edgeist: cross build, the workflow tests of examples/train_compare are not registered")
    else()
        # Unit tests of the Python side; the PyTorch tests skip themselves without PyTorch.
        add_test(NAME edgeist_train_compare_python_tests
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py")

        # edgeist_train_compare_flow(<name> <arch> <options of run_flow.py>... -- <options of export_case.py>...)
        # One small case through the whole workflow: export, host device program with exactly
        # the arena the planner asked for, PC training (numpy) and comparison; the two sides
        # must agree within the default tolerances.
        function(edgeist_train_compare_flow name arch)
            set(_arguments --device $<TARGET_FILE:edgeist-train-compare> --work-dir ${CMAKE_CURRENT_BINARY_DIR}/flow/${name} --arch ${arch})
            if(NOT EDGEIST_ENABLE_TRAINING)
                # The device program then evaluates only; the comparison covers the inference.
                list(APPEND _arguments --inference-only)
            endif()
            add_test(NAME edgeist_train_compare_flow_${name}
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_flow.py ${_arguments} ${ARGN})
        endfunction()

        # MobileNetV1 and V2, head training with every optimizer and loss.
        set(_tiny_mobilenet --width 0.125 --input-size 16 --classes 4 --train-samples 32 --eval-samples 16 --steps 12)
        edgeist_train_compare_flow(mobilenet_v1 mobilenet -- ${_tiny_mobilenet})
        edgeist_train_compare_flow(mobilenet_v2 mobilenet -- ${_tiny_mobilenet} --variant v2 --sample-order shuffled)
        # MobileNetV3-Small (squeeze-and-excitation with Mul layers, HardSwish); it halves the image five times.
        set(_tiny_mobilenet_v3 --variant v3 --width 0.125 --input-size 32 --classes 4 --train-samples 32 --eval-samples 16 --steps 12)
        edgeist_train_compare_flow(mobilenet_v3 mobilenet -- ${_tiny_mobilenet_v3})
        # Distributed over an in-process cluster of five nodes, as on the five boards of the lab.
        if(EDGEIST_ENABLE_TRAINING)
            edgeist_train_compare_flow(mobilenet_v1_5nodes mobilenet --nodes 5 -- ${_tiny_mobilenet})
            edgeist_train_compare_flow(mobilenet_v2_5nodes mobilenet --nodes 5 -- ${_tiny_mobilenet} --variant v2)
            edgeist_train_compare_flow(mobilenet_v3_5nodes mobilenet --nodes 5 -- ${_tiny_mobilenet_v3})
            foreach(_arch lstm gru)
                edgeist_train_compare_flow(${_arch}_stack_5nodes ${_arch} --nodes 5 -- --hidden-size 5 --seq-len 6 --features 3 --classes 3
                    --num-layers 3 --dense-layers 1 --bptt-window 6 --optimizer adam --learning-rate 0.02 --train-samples 32 --eval-samples 16 --steps 12)
            endforeach()
        endif()
        edgeist_train_compare_flow(mobilenet_momentum mobilenet -- ${_tiny_mobilenet}
            --optimizer momentum --learning-rate 0.1 --micro-batch-size 4 --loss mse)
        edgeist_train_compare_flow(mobilenet_adam mobilenet -- ${_tiny_mobilenet}
            --optimizer adam --learning-rate 0.03 --loss sigmoid_bce)

        # The same MobileNets in int8: quantised by the exporter with scales in the model,
        # evaluated with inference_u8 and trained with train_sample_u8 on the 8-bit samples.
        # The PC side is the numpy simulation of that arithmetic; int8 weights must be identical.
        edgeist_train_compare_flow(mobilenet_int8 mobilenet -- ${_tiny_mobilenet} --data-type int8)
        edgeist_train_compare_flow(mobilenet_int8_v2 mobilenet -- ${_tiny_mobilenet} --data-type int8 --variant v2 --sample-order shuffled)
        edgeist_train_compare_flow(mobilenet_int8_momentum mobilenet -- ${_tiny_mobilenet} --data-type int8
            --optimizer momentum --learning-rate 0.1 --micro-batch-size 4 --loss mse)
        edgeist_train_compare_flow(mobilenet_int8_adam mobilenet -- ${_tiny_mobilenet} --data-type int8
            --optimizer adam --learning-rate 0.03 --loss sigmoid_bce)
        edgeist_train_compare_flow(mobilenet_int8_clipped mobilenet --require-clipping -- ${_tiny_mobilenet} --data-type int8
            --gradient-clip-norm 0.5)

        # LSTM and GRU: backpropagation through the whole sequence, through a window of it, and
        # head training. The gradient norms of these small cases lie between 0.1 and 0.7, so the
        # clip values below act in a part of the steps only; --require-clipping checks that.
        set(_tiny_recurrent --hidden-size 8 --seq-len 8 --features 3 --classes 3 --train-samples 48 --eval-samples 24 --steps 20)
        foreach(_arch lstm gru)
            edgeist_train_compare_flow(${_arch} ${_arch} --require-clipping -- ${_tiny_recurrent} --gradient-clip-norm 0.25)
            edgeist_train_compare_flow(${_arch}_unclipped ${_arch} -- ${_tiny_recurrent} --gradient-clip-norm 0)
            edgeist_train_compare_flow(${_arch}_head ${_arch} --require-clipping -- ${_tiny_recurrent}
                --mode last_layer --bptt-window 0 --gradient-clip-norm 0.25)
            edgeist_train_compare_flow(${_arch}_truncated_clipped ${_arch} --require-clipping -- ${_tiny_recurrent}
                --bptt-window 4 --gradient-clip-norm 0.2 --optimizer adam --learning-rate 0.02)
        endforeach()
        edgeist_train_compare_flow(lstm_truncated_momentum lstm -- ${_tiny_recurrent}
            --bptt-window 3 --gradient-clip-norm 0 --optimizer momentum --learning-rate 0.05)
        edgeist_train_compare_flow(gru_last_step gru --require-clipping -- ${_tiny_recurrent}
            --bptt-window 1 --gradient-clip-norm 0.25 --loss mse --learning-rate 1.0)
    endif()
endif()
