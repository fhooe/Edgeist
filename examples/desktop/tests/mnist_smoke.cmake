# CTest driver for edgeist_desktop_mnist_smoke.
#
# 1. Train two epochs on the 5-record fixture with a checkpoint directory.
# 2. Run again: the second run must start from the committed checkpoint.
# 3. The saved trainable image must differ from the factory image and evaluate
#    to the accuracy/loss the first run printed after its last epoch.
foreach(var DESKTOP MODEL TRAINABLE DATA WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()

file(REMOVE_RECURSE ${WORK_DIR})
file(MAKE_DIRECTORY ${WORK_DIR})

function(run_desktop out_var)
    execute_process(COMMAND ${DESKTOP} --model ${MODEL} ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "edgeist-desktop failed (${result}):\n${output}\n${error}")
    endif()
    message("${output}")
    set(${out_var} "${output}" PARENT_SCOPE)
endfunction()

set(common --train-images ${DATA} --test-images ${DATA} --epochs 2 --batch-size 2 --learning-rate 0.01
    --checkpoint-dir ${WORK_DIR}/ckpt)

run_desktop(first --trainable ${TRAINABLE} ${common} --save-trainable ${WORK_DIR}/trained.bin)
foreach(expected
        "Training records: 5" "Test records: 5"
        "Checkpoint: started from factory image, sequence 0"
        "Accuracy before training: " "Loss before training: "
        "Epoch 1 finished in " "Accuracy after epoch 1: " "Epoch 2 finished in " "Accuracy after epoch 2: "
        "Training time: " "Checkpoint: committed sequence 1 to slot A" "Trainable image written to ")
    string(FIND "${first}" "${expected}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "first run output lacks '${expected}'")
    endif()
endforeach()

string(REGEX MATCH "Loss before training: ([0-9.eE+-]+)" _ "${first}")
set(loss_before ${CMAKE_MATCH_1})
string(REGEX MATCH "Loss after epoch 2: ([0-9.eE+-]+)" _ "${first}")
set(loss_after ${CMAKE_MATCH_1})
string(REGEX MATCH "Accuracy after epoch 2: ([0-9.eE+-]+)" _ "${first}")
set(accuracy_after ${CMAKE_MATCH_1})
if(NOT loss_after LESS loss_before)
    message(FATAL_ERROR "training did not reduce the loss: ${loss_before} -> ${loss_after}")
endif()

file(SHA256 ${TRAINABLE} factory_hash)
file(SHA256 ${WORK_DIR}/trained.bin trained_hash)
if(factory_hash STREQUAL trained_hash)
    message(FATAL_ERROR "saved trainable image equals the factory image")
endif()

# The saved image evaluates to what the training run reported.
run_desktop(saved --trainable ${WORK_DIR}/trained.bin --test-images ${DATA})
string(FIND "${saved}" "Accuracy before training: ${accuracy_after}%" found_accuracy)
string(FIND "${saved}" "Loss before training: ${loss_after}" found_loss)
if(found_accuracy EQUAL -1 OR found_loss EQUAL -1)
    message(FATAL_ERROR "saved trainable image does not reproduce accuracy ${accuracy_after} / loss ${loss_after}")
endif()

# Second run with the factory file: the checkpoint from the first run takes precedence.
run_desktop(second --trainable ${TRAINABLE} ${common})
foreach(expected
        "Checkpoint: started from slot A, sequence 1"
        "Loss before training: ${loss_after}"
        "Checkpoint: committed sequence 2 to slot B")
    string(FIND "${second}" "${expected}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "second run output lacks '${expected}'")
    endif()
endforeach()

# --restore-factory ignores the stored checkpoints.
run_desktop(restored --trainable ${TRAINABLE} --test-images ${DATA} --checkpoint-dir ${WORK_DIR}/ckpt --restore-factory)
string(FIND "${restored}" "Loss before training: ${loss_before}" found)
if(found EQUAL -1)
    message(FATAL_ERROR "--restore-factory did not start from the factory weights")
endif()
