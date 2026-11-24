/* The parts of the starter (main.c, protection.c, cm55.c). */
#ifndef STARTER_H
#define STARTER_H

#include <stdint.h>

void starter_console_write(const char* text, int length);
void starter_print(const char* format, ...) __attribute__((format(printf, 1, 2)));

/* clocks.c: path 0 to 400 MHz, the Cortex-M55 (CLK_HF1) undivided; 0 on success */
int starter_clocks_to_maximum(void);

/* protection.c */
int starter_open_memories(void);
int starter_open_hyperram(void); /* SMIF1 clocked, the MPCs of the HyperRAM open; 0 on success */
int starter_open_cm55_tcm(void);
int starter_open_peripherals(void);
void starter_configure_masters(void);
int starter_open_npu(void); /* the two bus masters of NNLite reach the SoCMEM (their protection context); 0 if so */
void starter_release_pins(void);
void starter_enable_sau(void);

#endif /* STARTER_H */
