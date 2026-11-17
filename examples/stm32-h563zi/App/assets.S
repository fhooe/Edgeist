/* Model, factory weights and sample records, linked into read-only flash.
   The file names (quoted strings) come from the build: EDGEIST_BOARD_MODEL,
   EDGEIST_BOARD_TRAINABLE and EDGEIST_BOARD_SAMPLES. */
    .syntax unified

    .section .rodata.edgeist_model, "a", %progbits
    .balign 16
    .global edgeist_model_start
    .global edgeist_model_end
edgeist_model_start:
    .incbin EDGEIST_MODEL_FILE
edgeist_model_end:

    .section .rodata.edgeist_trainable, "a", %progbits
    .balign 16
    .global edgeist_trainable_start
    .global edgeist_trainable_end
edgeist_trainable_start:
    .incbin EDGEIST_TRAINABLE_FILE
edgeist_trainable_end:

    .section .rodata.edgeist_samples, "a", %progbits
    .balign 16
    .global edgeist_samples_start
    .global edgeist_samples_end
edgeist_samples_start:
    .incbin EDGEIST_SAMPLES_FILE
edgeist_samples_end:
    .balign 4
