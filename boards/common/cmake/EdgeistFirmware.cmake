# Shared build logic of the board firmware (boards/<name>/CMakeLists.txt).
#
# A board's CMakeLists.txt
#   1. calls edgeist_firmware_options() once: the EDGEIST_BOARD_* cache variables and the
#      generated header edgeist_board_config.h (application, assets, network, cluster);
#   2. builds its vendor HAL as an OBJECT library with an INTERFACE target for its include
#      paths and defines (hardware abstraction, nothing of Edgeist);
#   3. calls edgeist_firmware() with its startup, board and network sources.
#
# edgeist_firmware() adds what is the same on every board: main(), the Edgeist application
# (inference, retraining, checkpoints, cluster) or train_compare, the assets, the generic
# network layer with lwIP, the Edgeist libraries and the platform drivers of the chip.
#
# A Linux board (boards/raspberry-pi-zero-w) calls edgeist_linux_firmware() instead: the same
# main() and application as a program of the operating system, with the network layer on the
# kernel's sockets (NETWORK linux) and the drivers of platform/linux; no vendor HAL, no startup
# code, no linker script.
#
# See boards/README.md.

include_guard(GLOBAL)

set(EDGEIST_BOARDS_COMMON_DIR ${CMAKE_CURRENT_LIST_DIR}/..)
# The Edgeist source tree. For the bare-metal boards that is the project of the repository root
# (PROJECT_SOURCE_DIR); an ESP-IDF board is a project of its own (boards/<name>, see
# EdgeistEspIdf.cmake), so the path is taken from where this file is.
get_filename_component(EDGEIST_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
# The version written into edgeist_board_config.h: the one of the root project.
if(NOT DEFINED EDGEIST_FIRMWARE_VERSION)
    file(STRINGS "${EDGEIST_ROOT_DIR}/CMakeLists.txt" _edgeist_project_line REGEX "^project\\(edgeist")
    if(_edgeist_project_line MATCHES "VERSION ([0-9.]+)")
        set(EDGEIST_FIRMWARE_VERSION "${CMAKE_MATCH_1}")
    else()
        set(EDGEIST_FIRMWARE_VERSION "unknown")
    endif()
endif()

function(_edgeist_octets address prefix)
    if(NOT address MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+$")
        message(FATAL_ERROR "'${address}' is not an IPv4 address")
    endif()
    string(REPLACE "." ";" _parts "${address}")
    foreach(i RANGE 3)
        list(GET _parts ${i} _value)
        if(_value GREATER 255)
            message(FATAL_ERROR "'${address}' is not an IPv4 address")
        endif()
        set(${prefix}_${i} ${_value} PARENT_SCOPE)
    endforeach()
endfunction()

# edgeist_firmware_options(NETWORK <lwip|espidf|esp8266|bouffalo|linux|none> [LINKER_SCRIPT <default .ld>] [ARENA_BYTES <n>]
#                          [MODEL <model.hex> TRAINABLE <model_trainable.hex>])
#
# A macro: the variables it sets (paths of the assets, the arena, the generated directory)
# are used by edgeist_firmware() (or, on Espressif's SDKs, edgeist_espidf_firmware()) in the same
# directory scope. NETWORK is the implementation of the abstract network layer
# (boards/common/network): lwip (bare metal, Ethernet), espidf (ESP-IDF: WLAN and/or Ethernet),
# esp8266 (ESP8266 RTOS SDK: WLAN), bouffalo (bare metal with FreeRTOS and Bouffalo Lab's WLAN on
# lwIP's sockets, the BL616), linux (a Linux board: the interfaces of the operating system)
# or none. LINKER_SCRIPT is needed by the bare-metal boards; the SDKs and Linux link with their own.
# ARENA_BYTES is the default arena of the default application on this board (262144 if not
# given); a board with little RAM gives a smaller one, and with MODEL and TRAINABLE a smaller
# default model than the MNIST classifier of examples/mnist_training (one that takes the same
# samples, e.g. examples/mnist_tiny). SENSOR_MODEL and SENSOR_TRAINABLE are the default model of
# the sensor application on a board whose channels differ from those of examples/sensors (the
# model takes channels x steps inputs); CAMERA_MODEL and CAMERA_TRAINABLE that of the camera
# application on a board whose RAM does not hold the default one.
macro(edgeist_firmware_options)
    cmake_parse_arguments(_EFO "" "LINKER_SCRIPT;NETWORK;ARENA_BYTES;MODEL;TRAINABLE;SENSOR_MODEL;SENSOR_TRAINABLE;CAMERA_MODEL;CAMERA_TRAINABLE" "" ${ARGN})
    if(NOT _EFO_NETWORK)
        message(FATAL_ERROR "edgeist_firmware_options needs NETWORK")
    endif()
    if(NOT _EFO_NETWORK MATCHES "^(lwip|espidf|esp8266|bouffalo|linux|none)$")
        message(FATAL_ERROR "edgeist_firmware_options: NETWORK ${_EFO_NETWORK}: expected lwip, espidf, esp8266, bouffalo, linux or none")
    endif()
    if(NOT _EFO_LINKER_SCRIPT AND NOT _EFO_NETWORK MATCHES "^(espidf|esp8266|linux)$")
        message(FATAL_ERROR "edgeist_firmware_options needs LINKER_SCRIPT")
    endif()
    set(EDGEIST_FIRMWARE_NETWORK ${_EFO_NETWORK})

    # --- Which application -----------------------------------------------------------------
    set(EDGEIST_BOARD_APP "default" CACHE STRING
        "Application: 'default' (inference, retraining and a checkpoint on the embedded samples), 'train_compare' (the device side of examples/train_compare), 'sensors' (the board's sensors as data source: inference and training with labels over the network), 'camera' (the board's camera as data source: classification of its frames, training with labels over the network) or 'custom' (an application of your own: EDGEIST_BOARD_APP_SOURCES)")
    set_property(CACHE EDGEIST_BOARD_APP PROPERTY STRINGS default train_compare sensors camera custom)
    set(EDGEIST_BOARD_APP_SOURCES "" CACHE STRING
        "custom: the source files of the application, separated by semicolons (paths from the repository root, or absolute). One of them defines edgeist_app_run() (boards/common/include/edgeist_app.h); EDGEIST_BOARD_MODEL, EDGEIST_BOARD_TRAINABLE and EDGEIST_BOARD_SAMPLES are linked in as for the default application")
    set(EDGEIST_BOARD_CASE_DIR "" CACHE PATH
        "train_compare: case directory written by examples/train_compare/export_case.py (model.hex, model_trainable.hex, dataset.bin, recipe.bin)")
    set(EDGEIST_BOARD_NODE_IMAGES "" CACHE PATH
        "train_compare, node of a cluster: directory of the partition images written by examples/train_compare/split_case.py; empty: <case>/nodes if it exists. A node then embeds the partition image of its own layers only")
    if(NOT EDGEIST_BOARD_APP MATCHES "^(default|train_compare|sensors|camera|custom)$")
        message(FATAL_ERROR "EDGEIST_BOARD_APP=${EDGEIST_BOARD_APP}: expected 'default', 'train_compare', 'sensors', 'camera' or 'custom'")
    endif()
    # An application of your own: its sources, as absolute paths (EDGEIST_BOARD_APP_SOURCE_FILES).
    set(EDGEIST_BOARD_APP_SOURCE_FILES "")
    if(EDGEIST_BOARD_APP STREQUAL "custom")
        if(NOT EDGEIST_BOARD_APP_SOURCES)
            message(FATAL_ERROR "EDGEIST_BOARD_APP=custom needs EDGEIST_BOARD_APP_SOURCES: the source files of the application, one of which defines edgeist_app_run()")
        endif()
        foreach(_source ${EDGEIST_BOARD_APP_SOURCES})
            get_filename_component(_source "${_source}" ABSOLUTE BASE_DIR "${EDGEIST_ROOT_DIR}")
            if(NOT EXISTS "${_source}")
                message(FATAL_ERROR "EDGEIST_BOARD_APP_SOURCES: ${_source} does not exist")
            endif()
            list(APPEND EDGEIST_BOARD_APP_SOURCE_FILES "${_source}")
        endforeach()
    endif()
    set(EDGEIST_BOARD_SENSOR_RATE_HZ 25 CACHE STRING "sensors: samples per second of every sensor channel")
    set(EDGEIST_BOARD_SENSOR_INPUT "samples" CACHE STRING
        "sensors: what the model gets of a window: 'samples' (every value, steps x channels inputs) or 'statistics' (mean and standard deviation of every channel, 2 x channels inputs)")
    set_property(CACHE EDGEIST_BOARD_SENSOR_INPUT PROPERTY STRINGS samples statistics)
    set(EDGEIST_BOARD_SENSOR_WINDOW 25 CACHE STRING "sensors with EDGEIST_BOARD_SENSOR_INPUT=statistics: samples per window (with 'samples' the model's input size gives it)")
    set(EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES 32768 CACHE STRING
        "sensors: RAM for the windows kept of every taught class, which are trained along while another class is taught (at most 32 per class); 0 turns rehearsal off")
    if(NOT EDGEIST_BOARD_SENSOR_INPUT MATCHES "^(samples|statistics)$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_INPUT=${EDGEIST_BOARD_SENSOR_INPUT}: expected 'samples' or 'statistics'")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_WINDOW MATCHES "^[0-9]+$" OR EDGEIST_BOARD_SENSOR_WINDOW LESS 2 OR EDGEIST_BOARD_SENSOR_WINDOW GREATER 256)
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_WINDOW=${EDGEIST_BOARD_SENSOR_WINDOW}: expected 2 to 256 samples")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES MATCHES "^[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES=${EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES}: expected a number of bytes (0: no rehearsal)")
    endif()
    if(EDGEIST_BOARD_SENSOR_INPUT STREQUAL "statistics")
        set(_sensor_statistics 1)
    else()
        set(_sensor_statistics 0)
    endif()
    # Where the samples come from and where the model runs (boards/common/app/sensor_streams.hpp).
    set(EDGEIST_BOARD_SENSOR_ROLE "node" CACHE STRING
        "sensors: 'node' (the board runs the model, or with EDGEIST_BOARD_PEERS its layers of it) or 'source' (the board only reads its sensors and sends every sample to EDGEIST_BOARD_SENSOR_TARGET)")
    set_property(CACHE EDGEIST_BOARD_SENSOR_ROLE PROPERTY STRINGS node source)
    set(EDGEIST_BOARD_SENSOR_NAME "" CACHE STRING
        "sensors: the name of this board's sensors, up to 8 letters, digits, '-' or '_': a source sends its samples under it, a node with separate sources names its own sensors so in status lines (empty: 'local')")
    set(EDGEIST_BOARD_SENSOR_TARGET "" CACHE STRING
        "sensors, source: IPv4 address of the board that processes its samples (they go to its UDP port EDGEIST_BOARD_SAMPLE_PORT)")
    set(EDGEIST_BOARD_SENSOR_CHANNELS "" CACHE STRING
        "sensors: the channels of this board that are used, by their names and separated by ',' (empty: all of them)")
    set(EDGEIST_BOARD_SENSOR_SOURCES "local" CACHE STRING
        "sensors, node: where its samples come from, separated by ',' and in the order their channels have in the model input: 'local' (the sensors of this board) and '<name>:<channels>' (a source that sends its samples under that name)")
    set(EDGEIST_BOARD_SENSOR_FUSION "fused" CACHE STRING
        "sensors, node with several sources: 'fused' (their channels side by side are one window, with one class) or 'separate' (one window per source, each classified by the same model)")
    set_property(CACHE EDGEIST_BOARD_SENSOR_FUSION PROPERTY STRINGS fused separate)
    if(NOT EDGEIST_BOARD_SENSOR_ROLE MATCHES "^(node|source)$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_ROLE=${EDGEIST_BOARD_SENSOR_ROLE}: expected 'node' or 'source'")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_FUSION MATCHES "^(fused|separate)$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_FUSION=${EDGEIST_BOARD_SENSOR_FUSION}: expected 'fused' or 'separate'")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_NAME MATCHES "^[A-Za-z0-9_-]*$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_NAME=${EDGEIST_BOARD_SENSOR_NAME}: expected letters, digits, '-' and '_'")
    endif()
    string(LENGTH "${EDGEIST_BOARD_SENSOR_NAME}" _sensor_name_length)
    if(_sensor_name_length GREATER 8)
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_NAME=${EDGEIST_BOARD_SENSOR_NAME}: at most 8 characters")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_CHANNELS MATCHES "^[A-Za-z0-9_, -]*$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_CHANNELS=${EDGEIST_BOARD_SENSOR_CHANNELS}: expected channel names separated by ','")
    endif()
    if(NOT EDGEIST_BOARD_SENSOR_SOURCES MATCHES "^(local|[A-Za-z0-9_-]+:[0-9]+)( *, *(local|[A-Za-z0-9_-]+:[0-9]+))*$")
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_SOURCES=${EDGEIST_BOARD_SENSOR_SOURCES}: expected 'local' and '<name>:<channels>' entries separated by ','")
    endif()
    # How many sources a node has, and how many of them send their samples over the network: the
    # application keeps a queue for each of those and room for their datagrams.
    string(REPLACE "," ";" _sensor_source_list "${EDGEIST_BOARD_SENSOR_SOURCES}")
    list(LENGTH _sensor_source_list _sensor_source_count)
    set(_sensor_remote_count 0)
    foreach(_sensor_source IN LISTS _sensor_source_list)
        if(NOT _sensor_source MATCHES "^ *local *$")
            math(EXPR _sensor_remote_count "${_sensor_remote_count} + 1")
        endif()
    endforeach()
    if(_sensor_source_count GREATER 4)
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_SOURCES=${EDGEIST_BOARD_SENSOR_SOURCES}: at most 4 sources")
    endif()
    set(_sensor_source_only 0)
    set(_sensor_target_0 0)
    set(_sensor_target_1 0)
    set(_sensor_target_2 0)
    set(_sensor_target_3 0)
    if(EDGEIST_BOARD_APP STREQUAL "sensors" AND EDGEIST_BOARD_SENSOR_ROLE STREQUAL "source")
        set(_sensor_source_only 1)
        if(NOT EDGEIST_BOARD_SENSOR_TARGET)
            message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_ROLE=source needs EDGEIST_BOARD_SENSOR_TARGET, the address of the board that processes the samples")
        endif()
        if(NOT EDGEIST_BOARD_SENSOR_NAME)
            message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_ROLE=source needs EDGEIST_BOARD_SENSOR_NAME, the name its samples carry")
        endif()
        _edgeist_octets("${EDGEIST_BOARD_SENSOR_TARGET}" _sensor_target)
    endif()
    if(EDGEIST_BOARD_SENSOR_FUSION STREQUAL "separate")
        set(_sensor_separate 1)
    else()
        set(_sensor_separate 0)
    endif()
    set(EDGEIST_BOARD_CAMERA_SIZE "384x288" CACHE STRING "camera: size of the camera's frames, <width>x<height> (the model's input is cut from their middle and scaled)")
    set(EDGEIST_BOARD_CAMERA_FPS 5 CACHE STRING "camera: frames per second of the camera (the application classifies the newest one whenever it is ready)")
    set(EDGEIST_BOARD_LABELS "" CACHE FILEPATH "camera, sensors: text file with the name of every class of the model, one per line (empty: the labels.txt next to EDGEIST_BOARD_MODEL, if there is one)")

    # --- What goes into flash ----------------------------------------------------------------
    if(_EFO_MODEL AND _EFO_TRAINABLE)
        set(_model_default "${_EFO_MODEL}")
        set(_trainable_default "${_EFO_TRAINABLE}")
    else()
        set(_model_default "${EDGEIST_ROOT_DIR}/examples/mnist_training/model.hex")
        set(_trainable_default "${EDGEIST_ROOT_DIR}/examples/mnist_training/model_trainable.hex")
    endif()
    set(EDGEIST_BOARD_MODEL "${_model_default}" CACHE FILEPATH "NMCF model stored in flash")
    set(EDGEIST_BOARD_TRAINABLE "${_trainable_default}" CACHE FILEPATH "Factory trainable image stored in flash")
    set(EDGEIST_BOARD_SAMPLES "${EDGEIST_ROOT_DIR}/examples/mnist_training/mnist_train_all_random.bin" CACHE FILEPATH
        "Packed sample records (784 float32 + 1 label byte each) for the on-board inference and retraining")
    if(_EFO_LINKER_SCRIPT)
        set(EDGEIST_BOARD_LINKER_SCRIPT "${_EFO_LINKER_SCRIPT}" CACHE FILEPATH "Linker script of the board")
    endif()
    if(EDGEIST_BOARD_APP STREQUAL "sensors")
        # The model of the sensor application takes a window of the board's samples, which the
        # MNIST model of the default application does not. Unless another model is given, the one
        # of examples/sensors is used (8 channels x 25 samples, 3 classes: the CodeCell C6). The
        # data come from the sensors: no embedded samples. (These variables hide the cache entries
        # for the rest of this directory.)
        if(EDGEIST_BOARD_MODEL STREQUAL "${_model_default}")
            if(_EFO_SENSOR_MODEL AND _EFO_SENSOR_TRAINABLE)
                set(EDGEIST_BOARD_MODEL "${_EFO_SENSOR_MODEL}")
                set(EDGEIST_BOARD_TRAINABLE "${_EFO_SENSOR_TRAINABLE}")
            else()
                set(EDGEIST_BOARD_MODEL "${EDGEIST_ROOT_DIR}/examples/sensors/model.hex")
                set(EDGEIST_BOARD_TRAINABLE "${EDGEIST_ROOT_DIR}/examples/sensors/model_trainable.hex")
            endif()
        endif()
        set(EDGEIST_BOARD_SAMPLES "${CMAKE_CURRENT_BINARY_DIR}/sensors_no_samples.bin")
        file(WRITE "${EDGEIST_BOARD_SAMPLES}" "")
        # The names of the classes, as in the camera application: the status line of a change of
        # class carries the name. Without a file the classes are numbers.
        set(_labels_file "${EDGEIST_BOARD_LABELS}")
        if(NOT _labels_file)
            get_filename_component(_model_dir "${EDGEIST_BOARD_MODEL}" DIRECTORY)
            set(_labels_file "${_model_dir}/labels.txt")
            if(NOT EXISTS "${_labels_file}")
                set(_labels_file "${CMAKE_CURRENT_BINARY_DIR}/sensors_no_labels.txt")
                file(WRITE "${_labels_file}" "")
            endif()
        elseif(NOT EXISTS "${_labels_file}")
            message(FATAL_ERROR "EDGEIST_BOARD_LABELS: ${_labels_file} does not exist")
        endif()
    endif()
    if(EDGEIST_BOARD_APP STREQUAL "camera")
        # The camera application classifies the frames of the board's camera: a model for images
        # (3 x H x W, written by examples/camera/make_models.py into build/camera/<name>/), its
        # factory weights and the names of its classes. Unless another model is given, the
        # MobileNetV3-Small of that script (1.3 s per frame on the Raspberry Pi Zero W, MobileNetV2
        # 7.6 s). The data come from the camera: no embedded samples.
        if(EDGEIST_BOARD_MODEL STREQUAL "${_model_default}")
            if(_EFO_CAMERA_MODEL AND _EFO_CAMERA_TRAINABLE)
                set(EDGEIST_BOARD_MODEL "${_EFO_CAMERA_MODEL}")
                set(EDGEIST_BOARD_TRAINABLE "${_EFO_CAMERA_TRAINABLE}")
            else()
                set(EDGEIST_BOARD_MODEL "${EDGEIST_ROOT_DIR}/build/camera/mobilenet_v3_small/model.hex")
                set(EDGEIST_BOARD_TRAINABLE "${EDGEIST_ROOT_DIR}/build/camera/mobilenet_v3_small/model_trainable.hex")
            endif()
        endif()
        if(NOT EXISTS "${EDGEIST_BOARD_MODEL}")
            message(FATAL_ERROR "EDGEIST_BOARD_APP=camera: ${EDGEIST_BOARD_MODEL} does not exist. Write the models with "
                "examples/camera/make_models.py (README there), or give one with -DEDGEIST_BOARD_MODEL=<model.hex> -DEDGEIST_BOARD_TRAINABLE=<model_trainable.hex>")
        endif()
        set(EDGEIST_BOARD_SAMPLES "${CMAKE_CURRENT_BINARY_DIR}/camera_no_samples.bin")
        file(WRITE "${EDGEIST_BOARD_SAMPLES}" "")
        set(_labels_file "${EDGEIST_BOARD_LABELS}")
        if(NOT _labels_file)
            get_filename_component(_model_dir "${EDGEIST_BOARD_MODEL}" DIRECTORY)
            set(_labels_file "${_model_dir}/labels.txt")
            if(NOT EXISTS "${_labels_file}")
                set(_labels_file "${CMAKE_CURRENT_BINARY_DIR}/camera_no_labels.txt")
                file(WRITE "${_labels_file}" "")
            endif()
        endif()
        if(NOT EDGEIST_BOARD_CAMERA_SIZE MATCHES "^([0-9]+)x([0-9]+)$")
            message(FATAL_ERROR "EDGEIST_BOARD_CAMERA_SIZE=${EDGEIST_BOARD_CAMERA_SIZE}: expected <width>x<height>")
        endif()
        set(_camera_width ${CMAKE_MATCH_1})
        set(_camera_height ${CMAKE_MATCH_2})
    else()
        set(_camera_width 0)
        set(_camera_height 0)
    endif()

    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        # The four files of the case replace the three files above (these variables hide the
        # cache entries for the rest of this directory); the recipe is the fourth.
        if(NOT EDGEIST_BOARD_CASE_DIR)
            message(FATAL_ERROR "EDGEIST_BOARD_APP=train_compare needs EDGEIST_BOARD_CASE_DIR, a directory written by examples/train_compare/export_case.py")
        endif()
        get_filename_component(_case_dir "${EDGEIST_BOARD_CASE_DIR}" ABSOLUTE BASE_DIR "${EDGEIST_ROOT_DIR}")
        set(EDGEIST_BOARD_MODEL "${_case_dir}/model.hex")
        set(EDGEIST_BOARD_TRAINABLE "${_case_dir}/model_trainable.hex")
        set(EDGEIST_BOARD_SAMPLES "${_case_dir}/dataset.bin")
        set(_recipe_file "${_case_dir}/recipe.bin")
        if(NOT EXISTS "${_recipe_file}")
            message(FATAL_ERROR "EDGEIST_BOARD_CASE_DIR: ${_recipe_file} does not exist")
        endif()
    endif()

    # --- Application ---------------------------------------------------------------------------
    set(EDGEIST_BOARD_TRAIN_EPOCHS 3 CACHE STRING "Epochs of the on-board retraining over the embedded samples; 0 disables retraining")
    set(EDGEIST_BOARD_BATCH_SIZE 5 CACHE STRING "Micro-batch size of the retraining")
    set(EDGEIST_BOARD_LEARNING_RATE 0.01 CACHE STRING "Learning rate of the retraining (SGD)")
    # Default application: 0 trains every layer with a trainable block (FullTraining); N trains only
    # the layers from N on (FrozenLayerTraining), so that a node of a cluster whose layers all lie
    # in front of layer N runs no backward pass. All nodes of a cluster need the same value.
    set(EDGEIST_BOARD_FROZEN_PREFIX 0 CACHE STRING "Default application: train only the layers from this one on (0: every layer)")
    if(NOT EDGEIST_BOARD_FROZEN_PREFIX MATCHES "^[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_FROZEN_PREFIX=${EDGEIST_BOARD_FROZEN_PREFIX}: expected a layer index (0: train every layer)")
    endif()
    # Sensor application: how its training on the board runs (all nodes of a cluster need the same values).
    set(EDGEIST_BOARD_OPTIMIZER "sgd" CACHE STRING "sensors: optimizer of the training on the board: 'sgd', 'momentum' or 'adam'")
    set_property(CACHE EDGEIST_BOARD_OPTIMIZER PROPERTY STRINGS sgd momentum adam)
    set(EDGEIST_BOARD_BPTT_WINDOW 0 CACHE STRING
        "sensors: time steps the backward pass covers in LSTM and GRU layers (0: a model with such layers cannot be trained)")
    set(EDGEIST_BOARD_CLIP_NORM "0.0" CACHE STRING "sensors: largest L2 norm of the gradient of a micro batch, as a number with a decimal point (0.0: not limited)")
    if(EDGEIST_BOARD_OPTIMIZER STREQUAL "sgd")
        set(_optimizer_kind 0)
    elseif(EDGEIST_BOARD_OPTIMIZER STREQUAL "momentum")
        set(_optimizer_kind 1)
    elseif(EDGEIST_BOARD_OPTIMIZER STREQUAL "adam")
        set(_optimizer_kind 2)
    else()
        message(FATAL_ERROR "EDGEIST_BOARD_OPTIMIZER=${EDGEIST_BOARD_OPTIMIZER}: expected 'sgd', 'momentum' or 'adam'")
    endif()
    if(NOT EDGEIST_BOARD_BPTT_WINDOW MATCHES "^[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_BPTT_WINDOW=${EDGEIST_BOARD_BPTT_WINDOW}: expected a number of time steps (0: none)")
    endif()
    if(NOT EDGEIST_BOARD_CLIP_NORM MATCHES "^[0-9]+\\.[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_CLIP_NORM=${EDGEIST_BOARD_CLIP_NORM}: expected a number with a decimal point, such as 1.0 (0.0: not limited)")
    endif()
    # The default application has a fixed arena. The train_compare application sizes its arena
    # for the case ('case'): the manifest of the case says what it needs.
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        set(_arena_default "case")
    elseif(_EFO_ARENA_BYTES)
        set(_arena_default ${_EFO_ARENA_BYTES})
    else()
        set(_arena_default 262144)
    endif()
    set(EDGEIST_BOARD_ARENA_BYTES ${_arena_default} CACHE STRING
        "Static arena for activations, gradients and optimizer state, in bytes (default application: 262144). train_compare: 'case' (its default) takes what the manifest of the case asks for")

    # --- Network ---------------------------------------------------------------------------------
    option(EDGEIST_BOARD_USE_DHCP "Stand-alone board: get the address by DHCP, link-local (169.254.x.x) until a server answers; OFF: EDGEIST_BOARD_STATIC_IP" ON)
    set(EDGEIST_BOARD_STATIC_IP "192.168.31.250" CACHE STRING "Static IPv4 address of a stand-alone board with EDGEIST_BOARD_USE_DHCP OFF")
    set(EDGEIST_BOARD_NETMASK "255.255.255.0" CACHE STRING "IPv4 netmask")
    set(EDGEIST_BOARD_GATEWAY "192.168.31.1" CACHE STRING "IPv4 gateway")
    set(EDGEIST_BOARD_ECHO_PORT 7 CACHE STRING "UDP and TCP port of the echo service (sends back what it receives); 0 turns it off")
    set(EDGEIST_BOARD_ANNOUNCE_PORT 7007 CACHE STRING
        "UDP port the board broadcasts its address to (boards/common/tools/net_discover.py listens there); 0 turns it off")
    set(EDGEIST_BOARD_COMMAND_PORT 7012 CACHE STRING
        "UDP port of the commands to the application (edgeist_net_command(), boards/common/tools/sensor_teach.py); 0 turns it off")
    set(EDGEIST_BOARD_STATUS_PORT 7010 CACHE STRING
        "UDP port of the test status lines (edgeist_net_status(), boards/common/tools/net_status.py; the MCBSTM32F200 shows them on its display); 0 turns it off")
    set(EDGEIST_BOARD_SAMPLE_PORT 7014 CACHE STRING
        "UDP port of the samples a source of the sensor application sends to the board that processes them (edgeist_net_datagram_*())")
    set(EDGEIST_BOARD_STREAM_PORT 7013 CACHE STRING
        "TCP port of the stream (edgeist_net_stream_*(): the camera application sends every classified frame to the clients there, boards/common/tools/camera_stream.py); 0 turns it off")

    # --- Cluster (several boards, one model) -------------------------------------------------------
    set(EDGEIST_BOARD_PEERS "" CACHE STRING
        "Cluster: ';'-separated <ipv4>:<port> of node 0, 1, ... (the same list for every board); empty builds a stand-alone board")
    set(EDGEIST_BOARD_NODE_INDEX 0 CACHE STRING "Cluster: index of the board this firmware is for")
    set(EDGEIST_BOARD_SPLIT "" CACHE STRING
        "Cluster: first layer of node 1, 2, ... (';'-separated); empty divides the layers evenly, on the valid cuts of a model with skip connections")

    list(LENGTH EDGEIST_BOARD_PEERS _peer_count)
    if(_peer_count GREATER 1 AND EDGEIST_BOARD_APP STREQUAL "camera")
        message(FATAL_ERROR "EDGEIST_BOARD_APP=${EDGEIST_BOARD_APP} runs on one board: leave EDGEIST_BOARD_PEERS empty")
    endif()
    if(_peer_count GREATER 1 AND _sensor_source_only)
        message(FATAL_ERROR "EDGEIST_BOARD_SENSOR_ROLE=source runs no model: leave EDGEIST_BOARD_PEERS empty (the nodes that process its samples are a cluster of their own)")
    endif()
    if(_peer_count GREATER 1 AND EDGEIST_BOARD_APP STREQUAL "train_compare" AND NOT EDGEIST_BOARD_NODE_INDEX EQUAL 0)
        # A worker of a distributed train_compare run computes its layers; the samples stay on
        # node 0, so the data set is not embedded (it would not fit into every board).
        set(EDGEIST_BOARD_SAMPLES "${CMAKE_CURRENT_BINARY_DIR}/train_compare_no_dataset.bin")
        file(WRITE "${EDGEIST_BOARD_SAMPLES}" "")
    endif()
    if(_peer_count GREATER 1 AND EDGEIST_FIRMWARE_NETWORK STREQUAL "none")
        message(FATAL_ERROR "EDGEIST_BOARD_PEERS: this board has no network (NETWORK ${EDGEIST_FIRMWARE_NETWORK}), it cannot be a cluster node")
    endif()
    if(_peer_count GREATER 1)
        # A node of a cluster uses its entry of the peer list as static address.
        if(EDGEIST_BOARD_NODE_INDEX GREATER_EQUAL _peer_count)
            message(FATAL_ERROR "EDGEIST_BOARD_NODE_INDEX=${EDGEIST_BOARD_NODE_INDEX} is not in EDGEIST_BOARD_PEERS (${_peer_count} nodes)")
        endif()
        set(_node_count ${_peer_count})
        set(_peer_table "")
        set(_index 0)
        foreach(_peer IN LISTS EDGEIST_BOARD_PEERS)
            if(NOT _peer MATCHES "^([0-9.]+):([0-9]+)$")
                message(FATAL_ERROR "EDGEIST_BOARD_PEERS entry '${_peer}' is not <ipv4>:<port>")
            endif()
            _edgeist_octets("${CMAKE_MATCH_1}" _check)
            if(_index EQUAL EDGEIST_BOARD_NODE_INDEX)
                set(_own_address "${CMAKE_MATCH_1}")
            endif()
            string(APPEND _peer_table "${_index} ${_peer}\\n")
            math(EXPR _index "${_index} + 1")
        endforeach()
        set(EDGEIST_BOARD_USE_DHCP_VALUE 0)
    else()
        set(_node_count 1)
        set(_own_address "${EDGEIST_BOARD_STATIC_IP}")
        set(_peer_table "0 ${EDGEIST_BOARD_STATIC_IP}:47000\\n")
        if(NOT EDGEIST_BOARD_NODE_INDEX EQUAL 0)
            message(FATAL_ERROR "EDGEIST_BOARD_NODE_INDEX needs EDGEIST_BOARD_PEERS")
        endif()
        if(EDGEIST_BOARD_USE_DHCP)
            set(EDGEIST_BOARD_USE_DHCP_VALUE 1)
        else()
            set(EDGEIST_BOARD_USE_DHCP_VALUE 0)
        endif()
    endif()
    _edgeist_octets("${_own_address}" _ip)
    _edgeist_octets("${EDGEIST_BOARD_NETMASK}" _mask)
    _edgeist_octets("${EDGEIST_BOARD_GATEWAY}" _gw)

    if(_peer_count GREATER 1 AND EDGEIST_BOARD_APP STREQUAL "train_compare")
        # A node of a distributed train_compare run embeds the partition image of its own layers
        # (doc/file_format.md, section 3.3) when the case has them: the model can then be larger
        # than the flash of any one board. The split is the one of the images.
        set(_node_images "${EDGEIST_BOARD_NODE_IMAGES}")
        if(NOT _node_images AND EXISTS "${_case_dir}/nodes/partitions.json")
            set(_node_images "${_case_dir}/nodes")
        endif()
        if(_node_images)
            get_filename_component(_node_images "${_node_images}" ABSOLUTE BASE_DIR "${EDGEIST_ROOT_DIR}")
            if(NOT EXISTS "${_node_images}/partitions.json")
                message(FATAL_ERROR "EDGEIST_BOARD_NODE_IMAGES: ${_node_images}/partitions.json does not exist (write the images with split_case.py)")
            endif()
            file(READ "${_node_images}/partitions.json" _partitions)
            string(JSON _images_format GET "${_partitions}" format)
            string(JSON _images_nodes GET "${_partitions}" nodes)
            if(NOT _images_format STREQUAL "edgeist-train-compare-node-images")
                message(FATAL_ERROR "${_node_images}/partitions.json is not a description of node images")
            endif()
            if(NOT _images_nodes EQUAL _peer_count)
                message(FATAL_ERROR "${_node_images} holds the partition images of ${_images_nodes} nodes, EDGEIST_BOARD_PEERS names ${_peer_count}: "
                    "write the images for this cluster with split_case.py")
            endif()
            # The images belong to this case: the CRC-32 of the complete model image they were cut from.
            if(EXISTS "${_case_dir}/manifest.json")
                file(READ "${_case_dir}/manifest.json" _case_manifest)
                string(JSON _case_model_crc GET "${_case_manifest}" files "model.hex" crc32)
                string(JSON _images_model_crc GET "${_partitions}" model crc32)
                if(NOT _case_model_crc STREQUAL _images_model_crc)
                    message(FATAL_ERROR "${_node_images} holds the partition images of another model than ${_case_dir}: write them again with split_case.py")
                endif()
            endif()
            string(JSON _images_split_length LENGTH "${_partitions}" split)
            set(_images_split "")
            if(_images_split_length GREATER 0)
                math(EXPR _images_split_last "${_images_split_length} - 1")
                foreach(_i RANGE ${_images_split_last})
                    string(JSON _value GET "${_partitions}" split ${_i})
                    list(APPEND _images_split ${_value})
                endforeach()
            endif()
            if(EDGEIST_BOARD_SPLIT AND NOT "${EDGEIST_BOARD_SPLIT}" STREQUAL "${_images_split}")
                message(FATAL_ERROR "EDGEIST_BOARD_SPLIT=${EDGEIST_BOARD_SPLIT} differs from the split of the partition images in ${_node_images} (${_images_split})")
            endif()
            # These variables hide the cache entries for the rest of this directory.
            set(EDGEIST_BOARD_SPLIT "${_images_split}")
            set(EDGEIST_BOARD_MODEL "${_node_images}/node${EDGEIST_BOARD_NODE_INDEX}/model.hex")
            set(EDGEIST_BOARD_TRAINABLE "${_node_images}/node${EDGEIST_BOARD_NODE_INDEX}/model_trainable.hex")
            string(JSON _own_first GET "${_partitions}" node_images ${EDGEIST_BOARD_NODE_INDEX} first)
            string(JSON _own_last GET "${_partitions}" node_images ${EDGEIST_BOARD_NODE_INDEX} last)
            string(JSON _own_bytes GET "${_partitions}" node_images ${EDGEIST_BOARD_NODE_INDEX} model_bytes)
            string(JSON _complete_bytes GET "${_partitions}" model bytes)
            message(STATUS "Edgeist: node ${EDGEIST_BOARD_NODE_INDEX} embeds the partition image of layers [${_own_first}, ${_own_last}): "
                "${_own_bytes} of the ${_complete_bytes} bytes of the complete model image")
        else()
            message(STATUS "Edgeist: every node embeds the complete model image; examples/train_compare/split_case.py writes the partition images "
                "with which every node embeds the parameters of its own layers only")
        endif()
    endif()

    list(LENGTH EDGEIST_BOARD_SPLIT _split_count)
    if(_split_count GREATER 0)
        math(EXPR _expected_split "${_node_count} - 1")
        if(NOT _split_count EQUAL _expected_split)
            message(FATAL_ERROR "EDGEIST_BOARD_SPLIT needs one layer index for every node except node 0")
        endif()
        list(JOIN EDGEIST_BOARD_SPLIT "U, " _split_list)
        string(APPEND _split_list "U")
    else()
        set(_split_list "")
    endif()

    foreach(_file EDGEIST_BOARD_MODEL EDGEIST_BOARD_TRAINABLE EDGEIST_BOARD_SAMPLES)
        if(NOT EXISTS "${${_file}}")
            message(FATAL_ERROR "${_file}: ${${_file}} does not exist")
        endif()
    endforeach()
    file(SIZE "${EDGEIST_BOARD_TRAINABLE}" _trainable_bytes)

    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        # The arena the case needs is in its manifest when the case was exported with --planner.
        set(_arena_needed "")
        if(EXISTS "${_case_dir}/manifest.json")
            file(READ "${_case_dir}/manifest.json" _manifest)
            string(JSON _arena_needed ERROR_VARIABLE _no_plan GET "${_manifest}" board arena_needed_bytes)
            if(_no_plan)
                set(_arena_needed "")
            endif()
        endif()
        if(_peer_count GREATER 1)
            # A node of a distributed run needs the arena of its own layers plus the frame buffers
            # of the protocol; edgeist-train-compare --nodes <n> --split <...> measures it per node.
            if(NOT EDGEIST_BOARD_ARENA_BYTES MATCHES "^[0-9]+$")
                message(FATAL_ERROR "A node of a distributed train_compare run needs -DEDGEIST_BOARD_ARENA_BYTES=<bytes>: "
                    "run edgeist-train-compare --case <dir> --nodes <n> --split <...> on the host, it prints the arena peak of every node")
            endif()
            message(STATUS "Edgeist: train_compare case ${_case_dir}, node ${EDGEIST_BOARD_NODE_INDEX} of ${_peer_count}: "
                "arena ${EDGEIST_BOARD_ARENA_BYTES} bytes, trained parameters ${_trainable_bytes} bytes in SRAM")
        elseif(EDGEIST_BOARD_ARENA_BYTES STREQUAL "case")
            # The arena of the case, rounded up to a kilobyte. (This variable hides the cache
            # entry for the rest of this directory.)
            if(_arena_needed STREQUAL "")
                message(FATAL_ERROR "The train_compare case ${_case_dir} has no memory plan in its manifest. "
                    "Export it with --planner <path of edgeist-train-compare>, or give the arena with -DEDGEIST_BOARD_ARENA_BYTES=<bytes>.")
            endif()
            math(EXPR EDGEIST_BOARD_ARENA_BYTES "(${_arena_needed} + 1023) / 1024 * 1024")
            message(STATUS "Edgeist: train_compare case ${_case_dir}: arena ${EDGEIST_BOARD_ARENA_BYTES} bytes (the case needs ${_arena_needed}), "
                "trained parameters ${_trainable_bytes} bytes in SRAM")
        elseif(NOT EDGEIST_BOARD_ARENA_BYTES MATCHES "^[0-9]+$")
            message(FATAL_ERROR "EDGEIST_BOARD_ARENA_BYTES=${EDGEIST_BOARD_ARENA_BYTES}: expected a number of bytes, or 'case'")
        elseif(_arena_needed STREQUAL "")
            message(STATUS "Edgeist: train_compare case ${_case_dir} has no memory plan (export_case.py --planner): "
                "whether it fits into the arena of ${EDGEIST_BOARD_ARENA_BYTES} bytes shows on the board")
        elseif(_arena_needed GREATER EDGEIST_BOARD_ARENA_BYTES)
            message(FATAL_ERROR "The train_compare case ${_case_dir} needs an arena of ${_arena_needed} bytes; "
                "EDGEIST_BOARD_ARENA_BYTES is ${EDGEIST_BOARD_ARENA_BYTES}. Configure with -DEDGEIST_BOARD_ARENA_BYTES=case (the size the case needs) "
                "or with a larger number, or export a smaller case.")
        else()
            message(STATUS "Edgeist: train_compare case ${_case_dir}: arena ${EDGEIST_BOARD_ARENA_BYTES} bytes (the case needs ${_arena_needed}), "
                "trained parameters ${_trainable_bytes} bytes in SRAM")
        endif()
    elseif(NOT EDGEIST_BOARD_ARENA_BYTES MATCHES "^[0-9]+$")
        message(FATAL_ERROR "EDGEIST_BOARD_ARENA_BYTES=${EDGEIST_BOARD_ARENA_BYTES}: expected a number of bytes "
            "('case' belongs to EDGEIST_BOARD_APP=train_compare; the default of this application is 262144)")
    endif()

    # The generated headers belong into the build directory. Espressif's SDKs first read a component's
    # CMakeLists.txt in script mode, to learn what it requires. There is no build directory in that
    # pass: CMAKE_CURRENT_BINARY_DIR is the directory cmake was started in, and a header written
    # then lands there (found on 2026-11-24: generated/edgeist_wlan_config.h with a WLAN password in
    # the source root). Nothing reads the headers in that pass, so it writes none
    # (EDGEIST_FIRMWARE_WRITES_HEADERS, also for edgeist_wlan_config()).
    set(EDGEIST_FIRMWARE_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
    if(CMAKE_SCRIPT_MODE_FILE)
        set(EDGEIST_FIRMWARE_WRITES_HEADERS OFF)
    else()
        set(EDGEIST_FIRMWARE_WRITES_HEADERS ON)
        configure_file(${EDGEIST_BOARDS_COMMON_DIR}/app/edgeist_board_config.h.in ${EDGEIST_FIRMWARE_GENERATED_DIR}/edgeist_board_config.h @ONLY)
    endif()
endmacro()

# Escapes a CMake string for a C string literal.
function(_edgeist_c_string out value)
    string(REPLACE "\\" "\\\\" value "${value}")
    string(REPLACE "\"" "\\\"" value "${value}")
    set(${out} "${value}" PARENT_SCOPE)
endfunction()

# edgeist_wlan_config(<board directory>)
#
# The WLAN a board with a radio joins: EDGEIST_BOARD_WLAN_SSID and EDGEIST_BOARD_WLAN_PASSWORD, read
# from <board directory>/wlan_credentials.cmake when that file exists, else from
# boards/common/wlan_credentials.cmake (one file for all boards in the same WLAN); a file wins over
# -D, and changing it reconfigures the build. Without a file they come from the cache (-D on the
# command line). The files are not part of the sources (.gitignore; see
# boards/common/wlan_credentials.cmake.example); the values end up only in the generated
# edgeist_wlan_config.h of the build directory (EDGEIST_FIRMWARE_GENERATED_DIR).
macro(edgeist_wlan_config _ewc_board_dir)
    set(EDGEIST_BOARD_WLAN_SSID "" CACHE STRING "WLAN the board joins (SSID); empty leaves the radio off")
    set(EDGEIST_BOARD_WLAN_PASSWORD "" CACHE STRING "Password of that WLAN; empty for an open network")
    set(_wlan_ssid "${EDGEIST_BOARD_WLAN_SSID}")
    set(_wlan_password "${EDGEIST_BOARD_WLAN_PASSWORD}")
    set(_credentials ${_ewc_board_dir}/wlan_credentials.cmake)
    if(NOT EXISTS ${_credentials})
        set(_credentials ${EDGEIST_BOARDS_COMMON_DIR}/wlan_credentials.cmake)
    endif()
    if(EXISTS ${_credentials})
        # Sets EDGEIST_BOARD_WLAN_SSID / _PASSWORD as normal variables. An included file is a
        # configure dependency: changing it reconfigures the build.
        include(${_credentials})
        set(_wlan_ssid "${EDGEIST_BOARD_WLAN_SSID}")
        set(_wlan_password "${EDGEIST_BOARD_WLAN_PASSWORD}")
    endif()
    _edgeist_c_string(_ssid "${_wlan_ssid}")
    _edgeist_c_string(_password "${_wlan_password}")
    if(EDGEIST_FIRMWARE_WRITES_HEADERS) # not in the script-mode pass of Espressif's SDKs, see edgeist_firmware_options()
        file(CONFIGURE OUTPUT ${EDGEIST_FIRMWARE_GENERATED_DIR}/edgeist_wlan_config.h CONTENT
"/* Generated by boards/common/cmake/EdgeistFirmware.cmake (edgeist_wlan_config()) from
   EDGEIST_BOARD_WLAN_SSID and EDGEIST_BOARD_WLAN_PASSWORD (or the board's wlan_credentials.cmake).
   Do not edit, do not share. */
#ifndef EDGEIST_WLAN_CONFIG_H
#define EDGEIST_WLAN_CONFIG_H
#define EDGEIST_WLAN_SSID \"@_ssid@\"
#define EDGEIST_WLAN_PASSWORD \"@_password@\"
#endif
" @ONLY)
    endif()
    if(_wlan_ssid STREQUAL "")
        message(STATUS "Edgeist: no WLAN configured (EDGEIST_BOARD_WLAN_SSID): the radio stays off")
    else()
        message(STATUS "Edgeist: the board joins the WLAN \"${_wlan_ssid}\"")
    endif()
endmacro()

# The part of a firmware that is the same on every kind of board (edgeist_firmware(),
# edgeist_linux_firmware()): the application EDGEIST_BOARD_APP selects, the defaults of the optional
# functions of edgeist_board.h, the sensors and the camera (the board's, or none), the assets, and the
# Edgeist libraries with the platform drivers and the cluster transport.
function(_edgeist_firmware_application target)
    cmake_parse_arguments(ARG "" "PLATFORM;TRANSPORT" "SENSOR_SOURCES;CAMERA_SOURCES" ${ARGN})
    set(_common ${EDGEIST_BOARDS_COMMON_DIR})
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        add_subdirectory(${EDGEIST_ROOT_DIR}/examples/train_compare/device ${CMAKE_CURRENT_BINARY_DIR}/train_compare_device)
        set(_app_sources ${_common}/app/app_train_compare.cpp)
        set(_app_libraries edgeist::train_compare_device)
    elseif(EDGEIST_BOARD_APP STREQUAL "sensors")
        set(_app_sources ${_common}/app/app_sensors.cpp ${_common}/app/app_common.cpp ${_common}/app/retraining.cpp)
        set(_app_libraries "")
    elseif(EDGEIST_BOARD_APP STREQUAL "camera")
        if(NOT ARG_CAMERA_SOURCES)
            message(FATAL_ERROR "EDGEIST_BOARD_APP=camera needs a board with a camera (CAMERA_SOURCES of its firmware)")
        endif()
        set(_app_sources ${_common}/app/app_camera.cpp ${_common}/app/app_common.cpp ${_common}/app/retraining.cpp)
        set(_app_libraries "")
    elseif(EDGEIST_BOARD_APP STREQUAL "custom")
        set(_app_sources ${EDGEIST_BOARD_APP_SOURCE_FILES}) # an application of your own (edgeist_firmware_options)
        set(_app_libraries "")
    else()
        set(_app_sources ${_common}/app/app_default.cpp ${_common}/app/app_common.cpp ${_common}/app/inference.cpp ${_common}/app/retraining.cpp)
        set(_app_libraries "")
    endif()
    # A board with sensors or a camera gives their implementation (edgeist_sensors.h,
    # edgeist_camera.h); every other board has none.
    if(ARG_SENSOR_SOURCES)
        set(_sensor_sources ${ARG_SENSOR_SOURCES})
    else()
        set(_sensor_sources ${_common}/firmware/sensors_none.c)
    endif()
    if(ARG_CAMERA_SOURCES)
        set(_camera_sources ${ARG_CAMERA_SOURCES})
    else()
        set(_camera_sources ${_common}/firmware/camera_none.c)
    endif()
    target_sources(${target} PRIVATE ${_common}/firmware/board_status.c ${_common}/firmware/edgeist_results.c ${_sensor_sources} ${_camera_sources}
        ${_app_sources} ${_common}/app/assets.S)
    target_include_directories(${target} PRIVATE
        ${_common}/app
        ${EDGEIST_ROOT_DIR}/examples/common/include # default_partitions.hpp, shared with examples/distributed_host
    )
    set_source_files_properties(${_app_sources} PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow")
    target_link_libraries(${target} PRIVATE
        ${_app_libraries}
        edgeist::platform_${ARG_PLATFORM}
        ${ARG_TRANSPORT}
        edgeist::distributed
        edgeist::runtime
    )

    # --- Assets: model, factory weights, samples (and the recipe of a train_compare case, the class
    # names of the camera and the sensor application) -------------------------------------------------
    set(_asset_definitions
        "EDGEIST_MODEL_FILE=\"${EDGEIST_BOARD_MODEL}\""
        "EDGEIST_TRAINABLE_FILE=\"${EDGEIST_BOARD_TRAINABLE}\""
        "EDGEIST_SAMPLES_FILE=\"${EDGEIST_BOARD_SAMPLES}\"")
    set(_asset_files "${EDGEIST_BOARD_MODEL}" "${EDGEIST_BOARD_TRAINABLE}" "${EDGEIST_BOARD_SAMPLES}")
    if(EDGEIST_BOARD_APP STREQUAL "train_compare")
        list(APPEND _asset_definitions "EDGEIST_RECIPE_FILE=\"${_recipe_file}\"")
        list(APPEND _asset_files "${_recipe_file}")
    elseif(EDGEIST_BOARD_APP MATCHES "^(camera|sensors)$")
        list(APPEND _asset_definitions "EDGEIST_LABELS_FILE=\"${_labels_file}\"")
        list(APPEND _asset_files "${_labels_file}")
    endif()
    set_source_files_properties(${_common}/app/assets.S PROPERTIES
        COMPILE_DEFINITIONS "${_asset_definitions}"
        OBJECT_DEPENDS "${_asset_files}")
endfunction()

# edgeist_firmware(
#     TARGET <executable name>
#     HAL_INTERFACE <INTERFACE target: include paths and defines of the vendor HAL>
#     HAL_OBJECTS <OBJECT library: the vendor HAL, BSP and PHY driver sources>
#     PLATFORM <directory under platform/, e.g. stm32h5>
#     STARTUP_SOURCES <startup .s, system_*.c, newlib stubs>
#     BOARD_SOURCES <board_init and exception handlers>
#     NETWORK_SOURCES <network interface driver (edgeist_netif.h); empty for NETWORK none>
#     BOARD_INCLUDES <directories with board_hal.h, board_platform.hpp, ...>
#     [SENSOR_SOURCES <the board's edgeist_sensors.h; default: none (boards/common/firmware/sensors_none.c)>]
#     [CAMERA_SOURCES <the board's edgeist_camera.h; default: none (boards/common/firmware/camera_none.c)>]
#     [LWIP_DEFINITIONS <NAME=value ...>])  lwIP options this board sets instead of the shared
#                                          defaults of lwipopts.h, e.g. MEM_SIZE=8192 on a board
#                                          with little RAM
function(edgeist_firmware)
    cmake_parse_arguments(ARG "" "TARGET;HAL_INTERFACE;HAL_OBJECTS;PLATFORM"
        "STARTUP_SOURCES;BOARD_SOURCES;NETWORK_SOURCES;SENSOR_SOURCES;CAMERA_SOURCES;BOARD_INCLUDES;LWIP_DEFINITIONS" ${ARGN})
    foreach(_required TARGET HAL_INTERFACE HAL_OBJECTS PLATFORM STARTUP_SOURCES BOARD_SOURCES BOARD_INCLUDES)
        if(NOT ARG_${_required})
            message(FATAL_ERROR "edgeist_firmware needs ${_required}")
        endif()
    endforeach()
    set(_common ${EDGEIST_BOARDS_COMMON_DIR})
    set(_target ${ARG_TARGET})

    add_executable(${_target})

    # --- Hardware: startup, board, network driver, vendor HAL (no Edgeist code) ---------------
    target_sources(${_target} PRIVATE ${ARG_STARTUP_SOURCES} ${ARG_BOARD_SOURCES} ${ARG_NETWORK_SOURCES} $<TARGET_OBJECTS:${ARG_HAL_OBJECTS}>)
    target_include_directories(${_target} PRIVATE ${ARG_BOARD_INCLUDES} ${_common}/include ${EDGEIST_FIRMWARE_GENERATED_DIR})
    target_link_libraries(${_target} PRIVATE ${ARG_HAL_INTERFACE})

    # --- Network: generic layer (edgeist_net.h) ---------------------------------------------------
    if(EDGEIST_FIRMWARE_NETWORK STREQUAL "lwip")
        # lwIP 2.1.2 from third_party/, configured by the shared port (lwipopts.h, arch/).
        edgeist_add_lwip(${_target}_lwip PORT_DIRS ${_common}/network/lwip/port)
        if(ARG_LWIP_DEFINITIONS)
            # PUBLIC: the network layer and the cluster transport see the same values as lwIP.
            target_compile_definitions(${_target}_lwip PUBLIC ${ARG_LWIP_DEFINITIONS})
        endif()
        # A node of a cluster holds a TCP connection to every other node, a peer that restarted
        # one more until its new stream replaces the old one, and the echo service one: the 10
        # connections of lwipopts.h serve clusters of up to seven nodes. Above that, nodes + 3
        # (about 200 bytes each; found with the twelve boards of lab_mixed.json, 2026-11-23).
        list(LENGTH EDGEIST_BOARD_PEERS _edgeist_cluster_nodes)
        math(EXPR _edgeist_tcp_pcbs "${_edgeist_cluster_nodes} + 3")
        if(_edgeist_tcp_pcbs GREATER 10 AND NOT "${ARG_LWIP_DEFINITIONS}" MATCHES "MEMP_NUM_TCP_PCB=")
            target_compile_definitions(${_target}_lwip PUBLIC MEMP_NUM_TCP_PCB=${_edgeist_tcp_pcbs})
        endif()
        target_sources(${_target} PRIVATE ${_common}/network/lwip/edgeist_net_lwip.c ${_common}/network/lwip/edgeist_net_echo.c
            ${_common}/network/lwip/edgeist_net_status.c ${_common}/network/lwip/edgeist_net_command.c ${_common}/network/lwip/edgeist_net_cluster.cpp)
        target_link_libraries(${_target} PRIVATE ${_target}_lwip)
        edgeist_add_lwip_tcp_transport(${_target}_transport ${_target}_lwip)
        set(_transport ${_target}_transport)
        option(EDGEIST_BOARD_TRANSPORT_TRACE "Print what the cluster transport does with its connections on the console (for finding faults)" OFF)
        if(EDGEIST_BOARD_TRANSPORT_TRACE)
            target_compile_definitions(${_target}_transport PRIVATE EDGEIST_LWIP_TCP_TRACE=1)
        endif()
    elseif(EDGEIST_FIRMWARE_NETWORK STREQUAL "bouffalo")
        # Bouffalo Lab's WLAN (BL616) on FreeRTOS: lwIP in its own thread with the socket API, like the
        # ESP32 and Linux boards, so the services and the cluster transport are those of
        # boards/common/network/sockets (posix_tcp); the WLAN station is boards/common/network/bouffalo.
        # Bouffalo's lwIP and WLAN driver come with the board's HAL interface; bouffalo/posix holds the
        # POSIX headers Picolibc lacks (sockets, netinet, poll), on lwIP's socket API, and
        # edgeist_net_posix.c the POSIX functions Picolibc leaves to the system. Picolibc declares
        # POSIX and BSD functions (clock_gettime(), usleep()) only on request: _DEFAULT_SOURCE (GCC
        # for a bare-metal target sets no _GNU_SOURCE, and -std=c++20 is strict).
        set(_bouffalo ${_common}/network/bouffalo)
        set(_network_sources ${_common}/network/sockets/edgeist_net_services.c ${_common}/network/sockets/edgeist_net_stream.c
            ${_bouffalo}/edgeist_net_bouffalo.c ${_bouffalo}/edgeist_net_os_freertos.c ${_bouffalo}/edgeist_net_posix.c)
        target_sources(${_target} PRIVATE ${_network_sources} ${_common}/network/sockets/edgeist_net_cluster.cpp)
        target_include_directories(${_target} PRIVATE ${_common}/network/sockets ${_bouffalo}/posix)
        set_source_files_properties(${_network_sources} PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-fshort-enums"
            COMPILE_DEFINITIONS _DEFAULT_SOURCE)
        edgeist_add_posix_tcp_transport(${_target}_transport ${ARG_HAL_INTERFACE})
        target_include_directories(${_target}_transport BEFORE PRIVATE ${_bouffalo}/posix)
        target_compile_definitions(${_target}_transport PRIVATE _DEFAULT_SOURCE)
        # Bouffalo's headers are C with their own style (and short enums: those of its libraries).
        target_compile_options(${_target}_transport PRIVATE -fshort-enums -Wno-old-style-cast -Wno-conversion -Wno-pedantic)
        set(_transport ${_target}_transport)
    elseif(EDGEIST_FIRMWARE_NETWORK STREQUAL "none")
        if(ARG_NETWORK_SOURCES)
            message(FATAL_ERROR "edgeist_firmware: NETWORK none takes no NETWORK_SOURCES")
        endif()
        target_sources(${_target} PRIVATE ${_common}/network/none/edgeist_net_none.c)
        set(_transport "")
    else()
        message(FATAL_ERROR "EDGEIST_FIRMWARE_NETWORK=${EDGEIST_FIRMWARE_NETWORK}: edgeist_firmware() builds lwip, bouffalo or none (espidf, esp8266: EdgeistEspIdf.cmake)")
    endif()

    # --- Edgeist drivers of the chip (platform/<family>) --------------------------------------------
    set(EDGEIST_PLATFORM_HAL_TARGET ${ARG_HAL_INTERFACE})
    add_subdirectory(${EDGEIST_ROOT_DIR}/platform/${ARG_PLATFORM} ${CMAKE_CURRENT_BINARY_DIR}/platform_${ARG_PLATFORM})

    # --- The Edgeist application: main(), inference, retraining, checkpoints, cluster -------------------
    target_sources(${_target} PRIVATE ${_common}/firmware/main.c ${_common}/firmware/storage_region.c)
    _edgeist_firmware_application(${_target} PLATFORM ${ARG_PLATFORM} TRANSPORT "${_transport}" SENSOR_SOURCES ${ARG_SENSOR_SOURCES}
        CAMERA_SOURCES ${ARG_CAMERA_SOURCES})

    # --- Link -------------------------------------------------------------------------------------------
    set(_map ${CMAKE_CURRENT_BINARY_DIR}/${_target}.map)
    target_link_options(${_target} PRIVATE
        -T${EDGEIST_BOARD_LINKER_SCRIPT}
        -Wl,-Map=${_map}
        -Wl,--print-memory-usage
    )
    target_link_libraries(${_target} PRIVATE ${TOOLCHAIN_LINK_LIBRARIES})
    set_target_properties(${_target} PROPERTIES
        LINK_DEPENDS ${EDGEIST_BOARD_LINKER_SCRIPT}
        ADDITIONAL_CLEAN_FILES ${_map})

    # Raw and Intel-hex images next to the .elf, and the section sizes in the build log.
    add_custom_command(TARGET ${_target} POST_BUILD
        COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:${_target}> ${CMAKE_CURRENT_BINARY_DIR}/${_target}.bin
        COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:${_target}> ${CMAKE_CURRENT_BINARY_DIR}/${_target}.hex
        COMMAND ${CMAKE_SIZE} $<TARGET_FILE:${_target}>
        VERBATIM)
endfunction()

# edgeist_linux_firmware(
#     TARGET <executable name>
#     PLATFORM <directory under platform/: linux>
#     BOARD_SOURCES <board.c: the board's part of edgeist_board.h (name, LEDs)>
#     NETWORK_SOURCES <the board's edgeist_netif_linux.h; empty for NETWORK none>
#     BOARD_INCLUDES <directories with board_platform.hpp, ...>
#     [SENSOR_SOURCES <the board's edgeist_sensors.h; default: none>]
#     [CAMERA_SOURCES <the board's edgeist_camera.h; default: none>])
#
# The firmware of a Linux board: a program of the operating system with the same main() and
# application as on every board. What every Linux board shares comes with it: the board functions of
# boards/common/drivers/linux_board, the network layer on the kernel's sockets (NETWORK linux:
# boards/common/network/sockets and linux) with the posix_tcp transport, and the drivers of
# platform/<PLATFORM>. Built natively on the board or with a cross toolchain whose CMAKE_SYSTEM_NAME
# is Linux (cmake/toolchains/raspberry-pi-zero-w.cmake).
function(edgeist_linux_firmware)
    cmake_parse_arguments(ARG "" "TARGET;PLATFORM" "BOARD_SOURCES;NETWORK_SOURCES;SENSOR_SOURCES;CAMERA_SOURCES;BOARD_INCLUDES" ${ARGN})
    foreach(_required TARGET PLATFORM BOARD_SOURCES BOARD_INCLUDES)
        if(NOT ARG_${_required})
            message(FATAL_ERROR "edgeist_linux_firmware needs ${_required}")
        endif()
    endforeach()
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "edgeist_linux_firmware builds a program for Linux; this build is for ${CMAKE_SYSTEM_NAME}")
    endif()
    set(_common ${EDGEIST_BOARDS_COMMON_DIR})
    set(_target ${ARG_TARGET})
    find_package(Threads REQUIRED)

    add_executable(${_target})

    # --- Hardware: the board's part, what every Linux board shares (no Edgeist code) ------------------
    set(_hardware_sources ${ARG_BOARD_SOURCES} ${ARG_NETWORK_SOURCES} ${_common}/drivers/linux_board/edgeist_board_linux.c)
    target_sources(${_target} PRIVATE ${_common}/firmware/main.c ${_hardware_sources})
    list(APPEND _hardware_sources ${ARG_SENSOR_SOURCES} ${ARG_CAMERA_SOURCES}) # added with the application below
    target_include_directories(${_target} PRIVATE ${ARG_BOARD_INCLUDES} ${_common}/include ${_common}/drivers/linux_board ${EDGEIST_FIRMWARE_GENERATED_DIR})

    # --- Network: generic layer (edgeist_net.h) on the kernel's sockets ----------------------------------
    if(EDGEIST_FIRMWARE_NETWORK STREQUAL "linux")
        set(_network_sources ${_common}/network/sockets/edgeist_net_services.c ${_common}/network/sockets/edgeist_net_stream.c
            ${_common}/network/linux/edgeist_net_linux.c ${_common}/network/linux/edgeist_net_os_posix.c)
        target_sources(${_target} PRIVATE ${_network_sources} ${_common}/network/sockets/edgeist_net_cluster.cpp)
        target_include_directories(${_target} PRIVATE ${_common}/network/sockets)
        if(TARGET edgeist::transport_posix_tcp)
            set(_transport edgeist::transport_posix_tcp)
        else()
            edgeist_add_posix_tcp_transport(${_target}_transport)
            set(_transport ${_target}_transport)
        endif()
    elseif(EDGEIST_FIRMWARE_NETWORK STREQUAL "none")
        if(ARG_NETWORK_SOURCES)
            message(FATAL_ERROR "edgeist_linux_firmware: NETWORK none takes no NETWORK_SOURCES")
        endif()
        set(_network_sources ${_common}/network/none/edgeist_net_none.c)
        target_sources(${_target} PRIVATE ${_network_sources})
        set(_transport "")
    else()
        message(FATAL_ERROR "EDGEIST_FIRMWARE_NETWORK=${EDGEIST_FIRMWARE_NETWORK}: edgeist_linux_firmware() builds linux or none")
    endif()
    # Our warning set for the C code of the board and of the network layer.
    set_source_files_properties(${_hardware_sources} ${_network_sources} PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra")

    # --- Edgeist drivers of the operating system (platform/<PLATFORM>) -------------------------------------
    if(NOT TARGET edgeist::platform_${ARG_PLATFORM})
        add_subdirectory(${EDGEIST_ROOT_DIR}/platform/${ARG_PLATFORM} ${CMAKE_CURRENT_BINARY_DIR}/platform_${ARG_PLATFORM})
    endif()

    # --- The Edgeist application -------------------------------------------------------------------------
    _edgeist_firmware_application(${_target} PLATFORM ${ARG_PLATFORM} TRANSPORT "${_transport}"
        SENSOR_SOURCES ${ARG_SENSOR_SOURCES} CAMERA_SOURCES ${ARG_CAMERA_SOURCES})
    target_link_libraries(${_target} PRIVATE Threads::Threads)
endfunction()
