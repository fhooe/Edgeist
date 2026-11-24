/* PSOC Edge E84 AI Kit: the HyperRAM (board/hyperram.c). Hardware abstraction, no Edgeist code. */
#ifndef BOARD_HYPERRAM_H
#define BOARD_HYPERRAM_H

#ifdef __cplusplus
extern "C" {
#endif

/* Brings SMIF1 and the HyperRAM up, chooses the read delay, tests the whole memory and, if all of
 * that passes, lets the heap go on there (board_heap_extend()). Says on the console what it found.
 * 0 if the HyperRAM is in use. Called once, by board_init(). */
int board_hyperram_init(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HYPERRAM_H */
