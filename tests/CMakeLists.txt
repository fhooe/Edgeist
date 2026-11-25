find_package(Python3 COMPONENTS Interpreter REQUIRED)

# Paths that the test programs open while they run. A cross build for a Linux board runs them on the
# board (CMAKE_CROSSCOMPILING_EMULATOR, boards/raspberry-pi-zero-w/tools/run_on_pi.sh), which keeps
# a copy of the sources and links it as edgeist-source into the working directory of every test:
# there the paths are relative to that link, and Python is the board's.
if(CMAKE_CROSSCOMPILING)
    set(EDGEIST_TEST_PYTHON "python3")
    set(EDGEIST_TEST_SOURCE_DIR "edgeist-source")
    set(EDGEIST_TEST_PYTHON_TIMEOUT "900s") # the golden model takes a minute on a Raspberry Pi Zero W
else()
    set(EDGEIST_TEST_PYTHON "${Python3_EXECUTABLE}")
    set(EDGEIST_TEST_SOURCE_DIR "${PROJECT_SOURCE_DIR}")
    set(EDGEIST_TEST_PYTHON_TIMEOUT "120s")
endif()

# Adds a test executable that links the runtime and knows where the Python golden model lives.
# Extra libraries can be passed after the LIBS keyword.
function(edgeist_add_test name)
    cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
    add_executable(${name} ${ARG_UNPARSED_ARGUMENTS})
    target_link_libraries(${name} PRIVATE edgeist::runtime ${ARG_LIBS})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(${name} PRIVATE
        EDGEIST_PYTHON_EXECUTABLE="${EDGEIST_TEST_PYTHON}"
        EDGEIST_PYTHON_TIMEOUT="${EDGEIST_TEST_PYTHON_TIMEOUT}"
        EDGEIST_PYTHON_GOLDEN_MODEL="${EDGEIST_TEST_SOURCE_DIR}/tools/python_golden_model.py"
        EDGEIST_TOOLS_DIR="${EDGEIST_TEST_SOURCE_DIR}/tools"
    )
    edgeist_apply_common_options(${name})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

# parallel_for() (edgeist/runtime/parallel.hpp): a board with two cores shares the loops of the
# kernels, of Conv2d's forward pass and of the optimizers out to both. A test program of those
# gets tests/test_executor.cpp and runs twice more, with the chunks of every loop in reverse order
# and with a second thread (EDGEIST_TEST_EXECUTOR); it compares with the same fixed references,
# so the split must not change a bit.
find_package(Threads REQUIRED)
function(edgeist_add_parallel_runs name)
    target_sources(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test_executor.cpp)
    target_link_libraries(${name} PRIVATE Threads::Threads)
    foreach(_executor reversed threads)
        add_test(NAME ${name}_parallel_${_executor} COMMAND ${name})
        set_tests_properties(${name}_parallel_${_executor} PROPERTIES ENVIRONMENT EDGEIST_TEST_EXECUTOR=${_executor})
    endforeach()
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
        EDGEIST_PYTHON_EXECUTABLE="${EDGEIST_TEST_PYTHON}"
        EDGEIST_PYTHON_TIMEOUT="${EDGEIST_TEST_PYTHON_TIMEOUT}"
        EDGEIST_PYTHON_GOLDEN_MODEL="${EDGEIST_TEST_SOURCE_DIR}/tools/python_golden_model.py"
    )
    edgeist_apply_common_options(edgeist_runtime_tests)

    add_test(NAME edgeist_runtime_tests COMMAND edgeist_runtime_tests)
    edgeist_add_parallel_runs(edgeist_runtime_tests)
endif()
add_test(NAME edgeist_python_golden_model COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/python_golden_model.py --case all)

# Tests below compile in both configurations; training cases are guarded with
# EDGEIST_ENABLE_TRAINING inside the sources.
edgeist_add_test(edgeist_loss_tests test_losses.cpp)
edgeist_add_test(edgeist_activation_tests test_activations.cpp)
edgeist_add_test(edgeist_math_tests test_math.cpp)
# Every float32 argument of the elementary functions against float64 (doc/testing.md, section 7).
# Not a test, a minute or two on eight cores: cmake --build <dir> --target edgeist_math_exhaustive
add_executable(edgeist_math_exhaustive EXCLUDE_FROM_ALL math_exhaustive.cpp)
target_link_libraries(edgeist_math_exhaustive PRIVATE edgeist::runtime Threads::Threads)
edgeist_apply_common_options(edgeist_math_exhaustive)
edgeist_add_test(edgeist_model_format_tests test_model_format.cpp)
edgeist_add_test(edgeist_fused_activation_tests test_fused_activation.cpp)
edgeist_add_parallel_runs(edgeist_fused_activation_tests)
edgeist_add_test(edgeist_conv_groups_tests test_conv_groups.cpp)
edgeist_add_parallel_runs(edgeist_conv_groups_tests)
edgeist_add_test(edgeist_matrix_kernel_tests test_matrix_kernels.cpp)
edgeist_add_parallel_runs(edgeist_matrix_kernel_tests)
# parallel_for() itself, its executors, and the same bits with and without them.
edgeist_add_test(edgeist_parallel_tests test_parallel.cpp LIBS Threads::Threads)
# The input of a camera model (edgeist/runtime/image.hpp): crop and scaling, the bytes of the Python
# reference of examples/camera/make_models.py.
edgeist_add_test(edgeist_image_tests test_image.cpp)
# The flash driver of a Linux board (platform/linux): a storage file as NOR flash, checkpoints across a restart.
if(TARGET edgeist::platform_linux)
    edgeist_add_test(edgeist_linux_flash_tests test_linux_flash.cpp LIBS edgeist::platform_linux)
endif()
# The camera driver of the Raspberry Pi boards (boards/common/drivers/rpicam) with a stand-in for
# rpicam-vid; needs numpy for that, so not in a cross build (the board has rpicam-vid itself).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING AND CMAKE_C_COMPILER_LOADED)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE _no_numpy_for_rpicam OUTPUT_QUIET ERROR_QUIET)
    if(NOT _no_numpy_for_rpicam)
        edgeist_add_test(edgeist_rpicam_tests test_rpicam.cpp ${PROJECT_SOURCE_DIR}/boards/common/drivers/rpicam/camera_rpicam.c LIBS Threads::Threads)
        target_include_directories(edgeist_rpicam_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/include)
        target_compile_definitions(edgeist_rpicam_tests PRIVATE EDGEIST_FAKE_RPICAM="${PROJECT_SOURCE_DIR}/boards/common/drivers/rpicam/fake_rpicam_vid.py")
    endif()
endif()

# The stream of the board firmware (boards/common/network/sockets/edgeist_net_stream.c) with the POSIX
# seam of the Linux boards, over the loopback interface, and boards/common/tools/camera_stream.py as
# a client; also in a cross build (on the board).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_LOADED)
    edgeist_add_test(edgeist_net_stream_tests test_net_stream.cpp ${PROJECT_SOURCE_DIR}/boards/common/network/sockets/edgeist_net_stream.c
        ${PROJECT_SOURCE_DIR}/boards/common/network/linux/edgeist_net_os_posix.c LIBS Threads::Threads)
    target_include_directories(edgeist_net_stream_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/include
        ${PROJECT_SOURCE_DIR}/boards/common/network/sockets)
    target_compile_definitions(edgeist_net_stream_tests PRIVATE EDGEIST_BOARD_TOOLS_DIR="${EDGEIST_TEST_SOURCE_DIR}/boards/common/tools")
endif()

# Host benchmark of the Conv2d and Linear kernels against the loops they replaced
# (tests/reference_layers.hpp). Built with the tests, not run by CTest; see doc/convolution.md.
add_executable(edgeist_conv_bench bench/bench_conv.cpp)
target_link_libraries(edgeist_conv_bench PRIVATE edgeist::runtime)
target_include_directories(edgeist_conv_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
edgeist_apply_common_options(edgeist_conv_bench)

edgeist_add_test(edgeist_checkpoint_tests test_checkpoint.cpp)

# Aligned float access (runtime/src/layers/typed_access.hpp): on the Xtensa targets (ESP32,
# ESP8266) the codecs load and store an aligned float32 with one word access instead of a copy;
# the host takes the copy. A second build of the runtime with EDGEIST_ALIGNED_FLOAT_ACCESS=1 runs
# the kernel tests through that code here, which must give the same values.
if(NOT MSVC)
    get_target_property(_edgeist_runtime_sources edgeist_runtime SOURCES)
    get_target_property(_edgeist_runtime_dir edgeist_runtime SOURCE_DIR)
    list(TRANSFORM _edgeist_runtime_sources PREPEND "${_edgeist_runtime_dir}/")
    add_library(edgeist_runtime_aligned_floats STATIC ${_edgeist_runtime_sources})
    target_include_directories(edgeist_runtime_aligned_floats PUBLIC ${_edgeist_runtime_dir}/include)
    target_compile_definitions(edgeist_runtime_aligned_floats PUBLIC
        EDGEIST_ENABLE_TRAINING=$<BOOL:${EDGEIST_ENABLE_TRAINING}>
        EDGEIST_DETERMINISTIC_MATH=$<BOOL:${EDGEIST_DETERMINISTIC_MATH}>
        EDGEIST_ALIGNED_FLOAT_ACCESS=1
    )
    edgeist_apply_common_options(edgeist_runtime_aligned_floats)

    function(edgeist_add_aligned_float_test name)
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE edgeist_runtime_aligned_floats)
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(${name} PRIVATE
            EDGEIST_PYTHON_EXECUTABLE="${EDGEIST_TEST_PYTHON}"
            EDGEIST_PYTHON_TIMEOUT="${EDGEIST_TEST_PYTHON_TIMEOUT}"
            EDGEIST_PYTHON_GOLDEN_MODEL="${EDGEIST_TEST_SOURCE_DIR}/tools/python_golden_model.py"
            EDGEIST_TOOLS_DIR="${EDGEIST_TEST_SOURCE_DIR}/tools"
        )
        edgeist_apply_common_options(${name})
        add_test(NAME ${name} COMMAND ${name})
    endfunction()
    edgeist_add_aligned_float_test(edgeist_matrix_kernel_tests_aligned_floats test_matrix_kernels.cpp)
    edgeist_add_aligned_float_test(edgeist_conv_groups_tests_aligned_floats test_conv_groups.cpp)
    edgeist_add_aligned_float_test(edgeist_fused_activation_tests_aligned_floats test_fused_activation.cpp)
    if(EDGEIST_ENABLE_TRAINING)
        edgeist_add_aligned_float_test(edgeist_runtime_tests_aligned_floats test_runtime.cpp)
    endif()
endif()
edgeist_add_test(edgeist_partition_tests test_partition.cpp)
edgeist_add_test(edgeist_distributed_tests test_distributed.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
# Graph execution (Add, skip connections); one case runs a residual model over the loopback cluster.
edgeist_add_test(edgeist_graph_tests test_graph.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
# Recurrent layers (LSTM, GRU), truncated BPTT and gradient clipping; some cases run over the loopback cluster.
edgeist_add_test(edgeist_recurrent_tests test_recurrent.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
edgeist_add_parallel_runs(edgeist_recurrent_tests)
# The optimizer step count (Adam's time step) with micro batches of unequal size, over
# partitions, the loopback cluster, re-initialisation and checkpoints (tests/cluster_support.hpp).
edgeist_add_test(edgeist_optimizer_step_tests test_optimizer_steps.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
edgeist_add_parallel_runs(edgeist_optimizer_step_tests)
if(TARGET edgeist::transport_posix_tcp)
    find_package(Threads REQUIRED)
    edgeist_add_test(edgeist_posix_tcp_tests test_posix_tcp.cpp LIBS edgeist::transport_posix_tcp Threads::Threads)
endif()

# lwip_tcp against the vendored lwIP with a loopback interface (needs a C compiler for lwIP).
if(CMAKE_C_COMPILER_LOADED AND NOT MSVC)
    edgeist_add_lwip(edgeist_test_lwip PORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/lwip_host)
    edgeist_add_lwip_tcp_transport(edgeist_transport_lwip_tcp_host edgeist_test_lwip)
    edgeist_add_test(edgeist_lwip_tcp_tests test_lwip_tcp.cpp LIBS edgeist_transport_lwip_tcp_host edgeist_test_lwip)
    # The echo service of the board firmware (boards/common/network/lwip/edgeist_net_echo.c).
    edgeist_add_test(edgeist_net_echo_tests test_net_echo.cpp ${PROJECT_SOURCE_DIR}/boards/common/network/lwip/edgeist_net_echo.c
        LIBS edgeist_test_lwip)
    target_include_directories(edgeist_net_echo_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/network/lwip)
endif()

# Partition images (doc/file_format.md, section 3.3): every node of a cluster holds the parameters
# of its own layers only; cutting, reading, the runtime and a cluster over the loopback transport.
edgeist_add_test(edgeist_partition_image_tests test_partition_images.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)

# Quantisation from the model, inference_u8 and frozen parameter blocks (doc/quantisation.md).
# One case of the second binary runs such models over the loopback cluster.
edgeist_add_test(edgeist_quantisation_tests test_quantisation.cpp)
edgeist_add_parallel_runs(edgeist_quantisation_tests)
edgeist_add_test(edgeist_frozen_block_tests test_frozen_blocks.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
# Memory of partial training: what a runtime keeps for the backward pass follows the pass
# (training_plan.hpp, doc/on_device_training.md).
edgeist_add_test(edgeist_training_plan_tests test_training_plan.cpp)
# Hardware acceleration of inference (inference_accelerator.hpp, doc/hardware_acceleration.md): the
# three policies, the fallback and the counters, with an accelerator that calls the software kernel.
edgeist_add_test(edgeist_accelerator_tests test_accelerator.cpp)
edgeist_add_parallel_runs(edgeist_accelerator_tests)

# End-to-end tests (doc/testing.md): MobileNetV1 and MobileNetV2 style networks in fp32 and in
# int8 with scales from the model, LSTM and GRU networks; one runtime against
# tools/golden_end_to_end.py, then partitions, the loopback cluster, a reboot from a checkpoint
# and, where the posix_tcp transport is built, the cluster over TCP sockets.
if(TARGET edgeist::transport_posix_tcp)
    find_package(Threads REQUIRED)
    edgeist_add_test(edgeist_end_to_end_tests test_end_to_end.cpp
        LIBS edgeist::distributed edgeist::transport_host_loopback edgeist::transport_posix_tcp Threads::Threads)
else()
    edgeist_add_test(edgeist_end_to_end_tests test_end_to_end.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
endif()
# The self-checks of the golden module of these tests (gradients against finite differences,
# the networks are not degenerate); kept out of the cases that every test binary computes.
add_test(NAME edgeist_golden_end_to_end_check COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/golden_end_to_end.py)

# The board budget: every number of doc/memory_budget.md against the memory planner, for the
# reference models on the NUCLEO-H563ZI.
edgeist_add_test(edgeist_board_budget_tests test_board_budget.cpp)
target_compile_definitions(edgeist_board_budget_tests PRIVATE EDGEIST_SOURCE_DIR="${EDGEIST_TEST_SOURCE_DIR}")

# The sensor application's model input and teaching (boards/common/app/sensor_window.hpp): three
# movements taught one after the other, with the models of examples/gestures and examples/sensors,
# on samples the test makes itself.
edgeist_add_test(edgeist_sensor_teaching_tests test_sensor_teaching.cpp)
target_include_directories(edgeist_sensor_teaching_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/app)
target_compile_definitions(edgeist_sensor_teaching_tests PRIVATE EDGEIST_SOURCE_DIR="${EDGEIST_TEST_SOURCE_DIR}")
# Where the samples of the sensor application come from (boards/common/app/sensor_streams.hpp): the
# datagram of a sample, the queue between a sensor node and the board that processes its samples.
edgeist_add_test(edgeist_sensor_streams_tests test_sensor_streams.cpp)
target_include_directories(edgeist_sensor_streams_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/app)
# What the displays of the network show (boards/common/firmware/edgeist_results.c): the line of a
# result, the table of the newest result of every stream and its rows; and the text in double size
# of the OLED driver that shows them (boards/common/drivers/ssd1306).
if(CMAKE_C_COMPILER_LOADED)
    edgeist_add_test(edgeist_display_results_tests test_display_results.cpp ${PROJECT_SOURCE_DIR}/boards/common/firmware/edgeist_results.c
        ${PROJECT_SOURCE_DIR}/boards/common/drivers/ssd1306/ssd1306.c ${PROJECT_SOURCE_DIR}/boards/common/drivers/ssd1306/font5x8.c)
    target_include_directories(edgeist_display_results_tests PRIVATE ${PROJECT_SOURCE_DIR}/boards/common/include
        ${PROJECT_SOURCE_DIR}/boards/common/drivers/ssd1306 ${PROJECT_SOURCE_DIR}/boards/common/drivers/sensor_i2c)
endif()
# The session of the gesture showcase (examples/gestures/run.py) against a stand-in board on the
# loopback interface. On the PC only: a cross build runs test programs on its board, not scripts.
if(NOT CMAKE_CROSSCOMPILING)
    add_test(NAME edgeist_gestures_python_tests
        COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${PROJECT_SOURCE_DIR}/examples/gestures/tests -p "test_*.py")
endif()

# Legacy parity (doc/testing.md): layout-2 models, written by tools/make_legacy_models.py, are
# executed by the probe; tests/legacy_parity_digests.txt holds what the runtime of commit
# c31c625 computed for them, and tests/legacy_parity_changes.txt the results that differ on
# purpose. Exit status 77: the data model differs from the recording's (32-bit size_t), so the
# results of damaged files were not compared. The floating-point digests are compared on every
# platform: the runtime's exp, log, tanh and pow are its own (edgeist/runtime/math.hpp).
add_executable(edgeist_legacy_parity_probe legacy_parity_probe.cpp)
target_link_libraries(edgeist_legacy_parity_probe PRIVATE edgeist::runtime)
edgeist_apply_common_options(edgeist_legacy_parity_probe)
set(EDGEIST_LEGACY_PARITY_DIR ${CMAKE_CURRENT_BINARY_DIR}/legacy_parity)
add_test(NAME edgeist_legacy_parity_models
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/make_legacy_models.py --out ${EDGEIST_LEGACY_PARITY_DIR})
set_tests_properties(edgeist_legacy_parity_models PROPERTIES FIXTURES_SETUP edgeist_legacy_models)
add_test(NAME edgeist_legacy_parity
    COMMAND edgeist_legacy_parity_probe --models ${EDGEIST_LEGACY_PARITY_DIR} --mnist ${PROJECT_SOURCE_DIR}/examples/mnist_training
        --expect ${CMAKE_CURRENT_SOURCE_DIR}/legacy_parity_digests.txt --changes ${CMAKE_CURRENT_SOURCE_DIR}/legacy_parity_changes.txt)
set_tests_properties(edgeist_legacy_parity PROPERTIES FIXTURES_REQUIRED edgeist_legacy_models SKIP_RETURN_CODE 77)

# Host-testable part of the STM32H5 flash driver (header only; the driver itself needs the HAL).
edgeist_add_test(edgeist_stm32h5_flash_layout_tests test_stm32h5_flash_layout.cpp)
target_include_directories(edgeist_stm32h5_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/stm32h5/include)
edgeist_add_test(edgeist_stm32f7_flash_layout_tests test_stm32f7_flash_layout.cpp)
target_include_directories(edgeist_stm32f7_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/stm32f7/include)
edgeist_add_test(edgeist_mcxn_flash_layout_tests test_mcxn_flash_layout.cpp)
target_include_directories(edgeist_mcxn_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/mcxn/include)
edgeist_add_test(edgeist_stm32f2_flash_layout_tests test_stm32f2_flash_layout.cpp)
target_include_directories(edgeist_stm32f2_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/stm32f2/include)
edgeist_add_test(edgeist_bl616_flash_layout_tests test_bl616_flash_layout.cpp)
target_include_directories(edgeist_bl616_flash_layout_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/bl616/include)
# Host-testable half of the NNLite backend of the PSOC Edge (platform/psoc_edge, nnlite_plan: what the
# NPU is given for a layer; the half on Infineon's PDL needs the chip). doc/hardware_acceleration.md.
edgeist_add_test(edgeist_psoc_nnlite_tests test_psoc_nnlite.cpp ${PROJECT_SOURCE_DIR}/platform/psoc_edge/src/nnlite_plan.cpp)
target_include_directories(edgeist_psoc_nnlite_tests PRIVATE ${PROJECT_SOURCE_DIR}/platform/psoc_edge/include)

# >>> Exporter (nmcm, work package 5) >>> ---------------------------------------------------
# Python tests of the exporter (nmcm/tests, numpy only; the PyTorch front-end tests skip
# themselves without PyTorch) and the cross-check of the exporter's binary writer against the
# C++ reader and runtime. Without numpy both are left out and a message says so.
#
# Layout of the cross-check models (doc/file_format.md): 3, or 2 for the layout before it.
set(EDGEIST_EXPORTER_CROSSCHECK_LAYOUT 3)
# One line per feature of layout 3 (cases: nmcm/tests/make_crosscheck_cases.py):
#   run       the C++ reader validates the models, every parsed header field is compared with
#             what the exporter wrote, the runtime executes them and every layer output is
#             compared with the exporter's numpy executor;
#   validate  for what the runtime does not execute yet: reader validation and the comparison
#             of every parsed header field, of the weight scales and of the parameter blocks;
#   off       no models of this feature.
# To execute a feature once the runtime can, change its line from validate to run.
set(EDGEIST_EXPORTER_CROSSCHECK_ACTIVATIONS run)       # standalone ReLU6 ... HardSwish (ids 12 to 16)
set(EDGEIST_EXPORTER_CROSSCHECK_FUSED run)             # fused activations, folded BatchNorm
set(EDGEIST_EXPORTER_CROSSCHECK_GROUPS16 run)          # more than 255 convolution groups
set(EDGEIST_EXPORTER_CROSSCHECK_ADD run)               # Add layers, graphs with skip connections
set(EDGEIST_EXPORTER_CROSSCHECK_RECURRENT run)         # LSTM and GRU
set(EDGEIST_EXPORTER_CROSSCHECK_INT8 run)              # int8 models with scales from the model
set(EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8 run)      # int8 model for 8-bit pixels (ModelRuntime::inference_u8)

execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
    RESULT_VARIABLE EDGEIST_EXPORTER_NUMPY_MISSING OUTPUT_QUIET ERROR_QUIET)
if(EDGEIST_EXPORTER_NUMPY_MISSING)
    message(STATUS "Edgeist: numpy not found for ${Python3_EXECUTABLE}; the exporter tests (nmcm) are not registered")
else()
    add_test(NAME nmcm_exporter_python_tests
        COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${PROJECT_SOURCE_DIR}/nmcm/tests -p "test_*.py")
    set_tests_properties(nmcm_exporter_python_tests PROPERTIES
        ENVIRONMENT "NMCM_TEST_CXX=${CMAKE_CXX_COMPILER}")

    set(EDGEIST_EXPORTER_CROSSCHECK_FEATURES "")
    foreach(feature ACTIVATIONS FUSED GROUPS16 ADD RECURRENT INT8 INFERENCE_U8)
        string(TOLOWER ${feature} feature_name)
        string(APPEND EDGEIST_EXPORTER_CROSSCHECK_FEATURES "${feature_name}=${EDGEIST_EXPORTER_CROSSCHECK_${feature}},")
    endforeach()

    set(EDGEIST_EXPORTER_CASE_DIR ${CMAKE_CURRENT_BINARY_DIR}/exporter_crosscheck)
    add_test(NAME edgeist_exporter_crosscheck_generate
        COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/nmcm/tests/make_crosscheck_cases.py
            --out ${EDGEIST_EXPORTER_CASE_DIR}
            --layout ${EDGEIST_EXPORTER_CROSSCHECK_LAYOUT}
            --features "${EDGEIST_EXPORTER_CROSSCHECK_FEATURES}")
    set_tests_properties(edgeist_exporter_crosscheck_generate PROPERTIES FIXTURES_SETUP edgeist_exporter_cases)

    edgeist_add_test(edgeist_exporter_crosscheck_tests test_exporter_crosscheck.cpp)
    target_compile_definitions(edgeist_exporter_crosscheck_tests PRIVATE
        EDGEIST_EXPORTER_CASE_DIR="${EDGEIST_EXPORTER_CASE_DIR}")
    if(EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8 STREQUAL "run" AND EDGEIST_EXPORTER_CROSSCHECK_LAYOUT EQUAL 3)
        # The test then calls ModelRuntime::inference_u8.
        target_compile_definitions(edgeist_exporter_crosscheck_tests PRIVATE EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8=1)
    endif()
    # The directory also as an EDGEIST_ variable: the emulator of a cross build copies it to the board.
    set_tests_properties(edgeist_exporter_crosscheck_tests PROPERTIES FIXTURES_REQUIRED edgeist_exporter_cases
        ENVIRONMENT "EDGEIST_EXPORTER_CASE_DIR=${EDGEIST_EXPORTER_CASE_DIR}")
endif()
# <<< Exporter (nmcm, work package 5) <<< ---------------------------------------------------
