/* Model, factory weights and sample records, linked into read-only flash.
   The file names (quoted strings) come from the build: EDGEIST_BOARD_MODEL,
   EDGEIST_BOARD_TRAINABLE and EDGEIST_BOARD_SAMPLES. The train_compare application
   (EDGEIST_BOARD_APP) takes the three from its case directory, the samples being the
   data set of the case, and adds the packed recipe; the camera application adds the names of
   the classes. The same file serves the Arm boards, the ESP32 (Xtensa) and the Linux boards: the
   .rodata.* sections end up in flash, or in the read-only part of the program. */
#if defined(__arm__) || defined(__thumb__)
    .syntax unified
#endif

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

#ifdef EDGEIST_LABELS_FILE
    .section .rodata.edgeist_labels, "a", %progbits
    .balign 16
    .global edgeist_labels_start
    .global edgeist_labels_end
edgeist_labels_start:
    .incbin EDGEIST_LABELS_FILE
edgeist_labels_end:
    .balign 4
#endif

#ifdef EDGEIST_RECIPE_FILE
    .section .rodata.edgeist_recipe, "a", %progbits
    .balign 16
    .global edgeist_recipe_start
    .global edgeist_recipe_end
edgeist_recipe_start:
    .incbin EDGEIST_RECIPE_FILE
edgeist_recipe_end:
    .balign 4
#endif

#if defined(__linux__)
    /* A program of Linux: these data need no executable stack. */
    .section .note.GNU-stack, "", %progbits
#endif
