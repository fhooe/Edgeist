/* board_storage_region() of the bare-metal boards: the flash region their linker script
 * (boards/<name>/startup/*.ld) reserves for the checkpoint slots. */
#include "edgeist_board.h"

extern const uint8_t __edgeist_checkpoint_start[];
extern const uint8_t __edgeist_checkpoint_end[];

void board_storage_region(const uint8_t** start, size_t* size)
{
    *start = __edgeist_checkpoint_start;
    *size = (size_t)(__edgeist_checkpoint_end - __edgeist_checkpoint_start);
}
