# Firmware for the NUCLEO-H563ZI (STM32H563ZI, Cortex-M33). Built from the repository root:
#
#   cmake --preset stm32h563zi-debug
#   cmake --build --preset stm32h563zi-debug
#
# See doc/stm32h563zi.md for flashing, the console output and the cluster options.
if(NOT CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR "examples/stm32-h563zi is firmware: configure with one of the stm32h563zi-* presets")
endif()

# --- What goes into flash ----------------------------------------------------------------------
set(EDGEIST_BOARD_MODEL "${PROJECT_SOURCE_DIR}/examples/mnist_training/model.hex" CACHE FILEPATH "NMCF model stored in flash")
set(EDGEIST_BOARD_TRAINABLE "${PROJECT_SOURCE_DIR}/examples/mnist_training/model_trainable.hex" CACHE FILEPATH "Factory trainable image stored in flash")
set(EDGEIST_BOARD_SAMPLES "${PROJECT_SOURCE_DIR}/examples/mnist_training/mnist_train_all_random.bin" CACHE FILEPATH
    "Packed sample records (784 float32 + 1 label byte each) for the on-board inference and training round")

set(EDGEIST_BOARD_LINKER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/STM32H563xx_FLASH.ld" CACHE FILEPATH
    "Linker script: STM32H563xx_FLASH.ld (default), or STM32H563xx_RAM.ld to load the firmware into RAM with a debugger")

# --- Application ------------------------------------------------------------------------------
set(EDGEIST_BOARD_TRAIN_EPOCHS 3 CACHE STRING "Epochs of the on-board training round over the embedded samples; 0 disables training")
set(EDGEIST_BOARD_BATCH_SIZE 5 CACHE STRING "Micro-batch size of the training round")
set(EDGEIST_BOARD_LEARNING_RATE 0.01 CACHE STRING "Learning rate of the training round (SGD)")
set(EDGEIST_BOARD_ARENA_BYTES 262144 CACHE STRING "Static arena for activations, gradients and optimizer state")

# --- Network ------------------------------------------------------------------------------------
option(EDGEIST_BOARD_USE_DHCP "Stand-alone board: get the address by DHCP, with the static address as fall-back" ON)
set(EDGEIST_BOARD_STATIC_IP "192.168.31.250" CACHE STRING "Static IPv4 address of a stand-alone board")
set(EDGEIST_BOARD_NETMASK "255.255.255.0" CACHE STRING "IPv4 netmask")
set(EDGEIST_BOARD_GATEWAY "192.168.31.1" CACHE STRING "IPv4 gateway")

# --- Cluster (several boards, one model) -----------------------------------------------------------
set(EDGEIST_BOARD_PEERS "" CACHE STRING
    "Cluster: ';'-separated <ipv4>:<port> of node 0, 1, ... (the same list for every board); empty builds a stand-alone board")
set(EDGEIST_BOARD_NODE_INDEX 0 CACHE STRING "Cluster: index of the board this firmware is for")
set(EDGEIST_BOARD_SPLIT "" CACHE STRING "Cluster: first layer of node 1, 2, ... (';'-separated); empty divides the layers evenly")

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

list(LENGTH EDGEIST_BOARD_PEERS _peer_count)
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

set(_generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
configure_file(App/edgeist_board_config.h.in ${_generated}/edgeist_board_config.h @ONLY)

# --- Firmware image -----------------------------------------------------------------------------
# The CubeMX-generated list below adds its sources to the target named ${CMAKE_PROJECT_NAME}.
set(CMAKE_PROJECT_NAME edgeist-stm32h563zi)
add_executable(${CMAKE_PROJECT_NAME})

# HAL, CMSIS, startup code and the Core/ sources, as generated by STM32CubeMX (third-party
# and generated code: compiled with its own flags, not with the Edgeist warning set).
add_subdirectory(cmake/stm32cubemx)

# lwIP 2.1.2 from third_party/, configured by Core/Inc/lwipopts.h and ST's port headers.
edgeist_add_lwip(edgeist_board_lwip PORT_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/Core/Inc ${CMAKE_CURRENT_SOURCE_DIR}/Third_Party/LwIP/system)

# Edgeist pieces that depend on this board's HAL and lwIP configuration.
set(EDGEIST_STM32H5_HAL_TARGET stm32cubemx)
add_subdirectory(${PROJECT_SOURCE_DIR}/platform/stm32h5 ${CMAKE_CURRENT_BINARY_DIR}/platform_stm32h5)
edgeist_add_lwip_tcp_transport(edgeist_transport_lwip_tcp edgeist_board_lwip)

target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    App/app_main.cpp
    App/assets.S
    App/board_support.c
    Core/Src/ethernetif.c
    Core/Src/lwip.c
    Drivers/BSP/STM32H5xx_Nucleo/stm32h5xx_nucleo.c
    Drivers/BSP/lan8742/src/lan8742.c
)
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
    App
    ${_generated}
    Drivers/BSP
    Drivers/BSP/STM32H5xx_Nucleo
)
target_link_libraries(${CMAKE_PROJECT_NAME}
    edgeist::platform_stm32h5
    edgeist_transport_lwip_tcp
    edgeist::distributed
    edgeist::runtime
    edgeist_board_lwip
)
set_source_files_properties(App/app_main.cpp PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wshadow")
set_source_files_properties(App/assets.S PROPERTIES
    COMPILE_DEFINITIONS "EDGEIST_MODEL_FILE=\"${EDGEIST_BOARD_MODEL}\";EDGEIST_TRAINABLE_FILE=\"${EDGEIST_BOARD_TRAINABLE}\";EDGEIST_SAMPLES_FILE=\"${EDGEIST_BOARD_SAMPLES}\""
    OBJECT_DEPENDS "${EDGEIST_BOARD_MODEL};${EDGEIST_BOARD_TRAINABLE};${EDGEIST_BOARD_SAMPLES}")

set(_map ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_PROJECT_NAME}.map)
target_link_options(${CMAKE_PROJECT_NAME} PRIVATE
    -T${EDGEIST_BOARD_LINKER_SCRIPT}
    -Wl,-Map=${_map}
    -Wl,--print-memory-usage
)
set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES
    LINK_DEPENDS ${EDGEIST_BOARD_LINKER_SCRIPT}
    ADDITIONAL_CLEAN_FILES ${_map})

# Raw and Intel-hex images next to the .elf, and the section sizes in the build log.
add_custom_command(TARGET ${CMAKE_PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_OBJCOPY} -O binary $<TARGET_FILE:${CMAKE_PROJECT_NAME}> ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_PROJECT_NAME}.bin
    COMMAND ${CMAKE_OBJCOPY} -O ihex $<TARGET_FILE:${CMAKE_PROJECT_NAME}> ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_PROJECT_NAME}.hex
    COMMAND ${CMAKE_SIZE} $<TARGET_FILE:${CMAKE_PROJECT_NAME}>
    VERBATIM)
