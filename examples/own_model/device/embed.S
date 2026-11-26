/* The files of a model as read-only data of the program: the assembler copies them, byte for
   byte, into the object file (.incbin), and the linker puts them into .rodata, which is flash
   on a microcontroller. C++ reaches them through the symbols at their start and end:

       extern "C" const unsigned char own_model_start[], own_model_end[];

   OWN_MODEL_FILE, OWN_WEIGHTS_FILE and OWN_SAMPLES_FILE are the paths of the files, as quoted
   strings from the build (CMakeLists.txt: target_compile_definitions). The same file serves a
   PC, an Arm microcontroller, a RISC-V one and an ESP32. */
#if defined(__arm__) || defined(__thumb__)
    .syntax unified
#endif

    .section .rodata.own_model, "a", %progbits
    .balign 16
    .global own_model_start
    .global own_model_end
own_model_start:
    .incbin OWN_MODEL_FILE
own_model_end:

    .section .rodata.own_weights, "a", %progbits
    .balign 16
    .global own_weights_start
    .global own_weights_end
own_weights_start:
    .incbin OWN_WEIGHTS_FILE
own_weights_end:

    .section .rodata.own_samples, "a", %progbits
    .balign 16
    .global own_samples_start
    .global own_samples_end
own_samples_start:
    .incbin OWN_SAMPLES_FILE
own_samples_end:
    .balign 4

#if defined(__linux__)
    /* A program of Linux: these data need no executable stack. */
    .section .note.GNU-stack, "", %progbits
#endif
