# A model of your own, from a file to a program: the device program of this example, once for
# each of its four models (README.md).
#
# The build step that matters is the one that puts the model into the program: embed.S copies
# model.hex, model_trainable.hex and samples.bin into the object file, and the linker places
# them in read-only memory. The three paths reach the assembler as definitions.
enable_language(ASM) # embed.S goes through the C preprocessor and the assembler of the compiler

# own_model_program(<name> <directory with model.hex, model_trainable.hex and samples.bin>)
function(own_model_program name directory)
    set(_files ${directory}/model.hex ${directory}/model_trainable.hex ${directory}/samples.bin)
    foreach(_file ${_files})
        if(NOT EXISTS ${_file})
            message(FATAL_ERROR "${_file} does not exist: write it with examples/own_model/${name}.py --out ${directory}")
        endif()
    endforeach()
    set(_target edgeist-own-model-${name})
    add_executable(${_target} device/main_host.cpp device/run_model.cpp device/embed.S)
    target_link_libraries(${_target} PRIVATE edgeist::runtime) # the runtime library: all of Edgeist that a device needs
    edgeist_apply_common_options(${_target})
    target_compile_definitions(${_target} PRIVATE
        "OWN_MODEL_FILE=\"${directory}/model.hex\""
        "OWN_WEIGHTS_FILE=\"${directory}/model_trainable.hex\""
        "OWN_SAMPLES_FILE=\"${directory}/samples.bin\"")
    # The object of embed.S is made again when one of the files changes.
    set_property(SOURCE device/embed.S APPEND PROPERTY OBJECT_DEPENDS ${_files})
    if(EDGEIST_BUILD_TESTS AND EDGEIST_ENABLE_TRAINING)
        # The device computes what the PC computed, the retraining makes the model better, and a
        # second start, as after a reset, finds the retrained weights in the checkpoint.
        add_test(NAME edgeist_own_model_${name} COMMAND ${_target} --expect-improvement --restart)
    endif()
endfunction()

if(EDGEIST_BUILD_TESTS)
    enable_testing()
endif()

# The files in the four directories are those the scripts wrote (README.md, "The files of this
# directory"), so that the programs build without Python.
foreach(_name vision timeseries regression clustering)
    own_model_program(${_name} ${CMAKE_CURRENT_SOURCE_DIR}/${_name})
endforeach()
