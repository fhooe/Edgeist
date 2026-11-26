# The settings of a board firmware that runs a model of your own with the device program of this
# example, as a script for cmake -C (it fills the cache before the project is read):
#
#   cmake --preset nucleo-h563zi-release -B build/own-model-h563 \
#       -DOWN_MODEL=examples/own_model/vision -C examples/own_model/firmware.cmake
#   cmake --build build/own-model-h563
#
# OWN_MODEL is a directory with model.hex, model_trainable.hex and samples.bin (one of the four of
# this example, or what a script wrote into build/own_model/<name>); it has to stand in front of
# -C. Written out, these are the settings of every Edgeist firmware (doc/stm32h563zi.md,
# "Configuration"); give them yourself for an application of your own.
if(NOT DEFINED OWN_MODEL)
    message(FATAL_ERROR "give the directory of the model in front of -C: -DOWN_MODEL=examples/own_model/vision")
endif()
get_filename_component(_own_model_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
get_filename_component(_own_model "${OWN_MODEL}" ABSOLUTE BASE_DIR "${_own_model_root}")
foreach(_file model.hex model_trainable.hex samples.bin)
    if(NOT EXISTS "${_own_model}/${_file}")
        message(FATAL_ERROR "${_own_model}/${_file} does not exist")
    endif()
endforeach()

# The application: this example's device program instead of the default one.
set(EDGEIST_BOARD_APP "custom" CACHE STRING "" FORCE)
set(EDGEIST_BOARD_APP_SOURCES "examples/own_model/device/firmware_app.cpp;examples/own_model/device/run_model.cpp" CACHE STRING "" FORCE)
# The files that are linked into the firmware (boards/common/app/assets.S).
set(EDGEIST_BOARD_MODEL "${_own_model}/model.hex" CACHE FILEPATH "" FORCE)
set(EDGEIST_BOARD_TRAINABLE "${_own_model}/model_trainable.hex" CACHE FILEPATH "" FORCE)
set(EDGEIST_BOARD_SAMPLES "${_own_model}/samples.bin" CACHE FILEPATH "" FORCE)
# The working memory of the runtime. The four models of this example need 0.1 to 16 KiB
# (README.md); the program on the PC prints what a model needs.
set(EDGEIST_BOARD_ARENA_BYTES "32768" CACHE STRING "" FORCE)
