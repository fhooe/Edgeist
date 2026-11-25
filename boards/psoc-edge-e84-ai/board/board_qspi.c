/* PSOC Edge E84 AI Kit: the QSPI flash for platform/psoc_edge (psoc_edge_port.h), on the PDL's
 * SMIF driver. Written by hand from the data sheet of the flash.
 *
 * The flash is an Infineon S25HS512T (64 MiB, 1.8 V) on SMIF0, slave select 1. The boot firmware of
 * the chip has set the SMIF up for XIP (memory mode: quad reads, mapped at 0x60000000) and the
 * firmware leaves that as it is: for an erase or a program it switches the SMIF to command mode
 * (MMIO), sends the commands in single-bit SPI with 4-byte addresses, waits until the flash is
 * done, and switches back to XIP. While the SMIF is in command mode nothing may read the mapped
 * flash. That holds: the firmware runs from the SoCMEM (startup/psoc_edge_e84_ai.ld), the starter
 * sleeps in SRAM, and the data to program are copied out of the flash by the caller
 * (QspiNorFlashDriver). Afterwards the SMIF's caches and the Cortex-M55's data cache forget what
 * they held of the changed range.
 *
 * The SMIF must have finished a transfer before the next one starts and before its mode changes
 * (cy_smif.h: Cy_SMIF_BusyCheck() ends every transaction; Cy_SMIF_SetMode(): no XIP access during
 * an MMIO transaction). A blocking transfer returns when its last byte has left or filled the FIFO,
 * which is a little earlier: wait_idle() closes the gap. Without it the firmware stopped for good
 * in 10 of 12 commits that followed a training in the sensor application, after the header of the
 * slot was written (found 2026-11-24; prints between the steps of the commit hid it, and commits
 * of untrained weights went through, 3 of 3, for a reason that is not known). With it: 10 of 10.
 *
 * Commands (S25HS512T, SPI 1-1-1): 06h write enable, 05h read status register 1 (bit 0: busy),
 * DCh erase a 256 KiB sector (4-byte address), 12h program a 256-byte page (4-byte address). */
#include <string.h>

#include "board_hal.h"
#include "board_layout.h"
#include "cy_smif.h"
#include "edgeist/platform/psoc_edge/psoc_edge_port.h"
#include "edgeist_board.h"

#define QSPI SMIF0_CORE
#define QSPI_SELECT CY_SMIF_SLAVE_SELECT_1

#define CMD_WRITE_ENABLE 0x06U
#define CMD_READ_STATUS 0x05U
#define CMD_ERASE_SECTOR 0xDCU
#define CMD_PROGRAM_PAGE 0x12U
#define STATUS_BUSY 0x01U

#define PAGE_BYTES 256U
#define ERASE_TIMEOUT_MS 10000U /* data sheet: at most 5.8 s for a 256 KiB sector */
#define PROGRAM_TIMEOUT_MS 20U /* data sheet: at most 1.7 ms for a page */
#define IDLE_TIMEOUT_MS 100U /* the SMIF finishing a transfer of a few bytes: microseconds */
#define LAST 1U
#define NOT_LAST 0U

static cy_stc_smif_context_t g_context;
static int g_ready;

uint32_t board_tick_ms(void)
{
    return board_millis();
}

int board_qspi_init(void)
{
    if (!g_ready) {
        memset(&g_context, 0, sizeof(g_context));
        g_context.timeout = 100000UL; /* microseconds the driver waits for room in its FIFOs */
        g_ready = 1;
    }
    return 0;
}

/* Waits until the SMIF has finished its transfer (the select line is released). 0, or -1 when it
 * stays busy for IDLE_TIMEOUT_MS. */
static int wait_idle(void)
{
    const uint32_t start = board_millis();
    while (Cy_SMIF_BusyCheck(QSPI)) {
        if (board_millis() - start > IDLE_TIMEOUT_MS) {
            return -1;
        }
    }
    return 0;
}

/* Sends a command; `last`: nothing follows it in this transaction, which is then over on return. */
static int send_command(uint8_t command, uint32_t offset, int with_address, uint32_t last)
{
    const uint8_t address[4] = { (uint8_t)(offset >> 24U), (uint8_t)(offset >> 16U), (uint8_t)(offset >> 8U), (uint8_t)offset };
    if (Cy_SMIF_TransmitCommand(QSPI, command, CY_SMIF_WIDTH_SINGLE, with_address ? address : NULL, with_address ? 4UL : 0UL, CY_SMIF_WIDTH_SINGLE,
            QSPI_SELECT, last, &g_context)
        != CY_SMIF_SUCCESS) {
        return -1;
    }
    return last == LAST ? wait_idle() : 0;
}

static int wait_ready(uint32_t timeout_ms)
{
    const uint32_t start = board_millis();
    for (;;) {
        uint8_t status = 0xFFU;
        if (send_command(CMD_READ_STATUS, 0U, 0, NOT_LAST) != 0
            || Cy_SMIF_ReceiveDataBlocking(QSPI, &status, 1UL, CY_SMIF_WIDTH_SINGLE, &g_context) != CY_SMIF_SUCCESS || wait_idle() != 0) {
            return -1;
        }
        if ((status & STATUS_BUSY) == 0U) {
            return 0;
        }
        if (board_millis() - start > timeout_ms) {
            return -1;
        }
        Cy_SysLib_DelayUs(20U);
    }
}

static void command_mode(void)
{
    (void)wait_idle(); /* a read of the mapped flash may still be on its way */
    Cy_SMIF_SetMode(QSPI, CY_SMIF_NORMAL);
}

static void memory_mode(uint32_t offset, uint32_t size)
{
    (void)wait_idle();
    Cy_SMIF_SetMode(QSPI, CY_SMIF_MEMORY);
    (void)Cy_SMIF_CacheInvalidate(QSPI, CY_SMIF_CACHE_BOTH);
    const uint32_t start = (BOARD_QSPI_BASE + offset) & ~31UL; /* whole cache lines of 32 bytes */
    const uint32_t end = (BOARD_QSPI_BASE + offset + size + 31UL) & ~31UL;
    SCB_InvalidateDCache_by_Addr((void*)start, (int32_t)(end - start));
}

int board_qspi_erase_sector(uint32_t offset)
{
    if (offset % BOARD_QSPI_SECTOR_BYTES != 0U || offset >= BOARD_QSPI_BYTES) {
        return -1;
    }
    command_mode();
    int result = send_command(CMD_WRITE_ENABLE, 0U, 0, LAST);
    if (result == 0) {
        result = send_command(CMD_ERASE_SECTOR, offset, 1, LAST);
    }
    if (result == 0) {
        result = wait_ready(ERASE_TIMEOUT_MS);
    }
    memory_mode(offset, BOARD_QSPI_SECTOR_BYTES);
    return result;
}

int board_qspi_program(uint32_t offset, const uint8_t* data, uint32_t size)
{
    if (offset >= BOARD_QSPI_BYTES || size > BOARD_QSPI_BYTES - offset) {
        return -1;
    }
    int result = 0;
    command_mode();
    for (uint32_t done = 0; result == 0 && done < size;) {
        /* Up to the end of the page: a page program wraps around inside its page. */
        const uint32_t at = offset + done;
        uint32_t length = PAGE_BYTES - at % PAGE_BYTES;
        if (length > size - done) {
            length = size - done;
        }
        result = send_command(CMD_WRITE_ENABLE, 0U, 0, LAST);
        if (result == 0) {
            result = send_command(CMD_PROGRAM_PAGE, at, 1, NOT_LAST);
        }
        if (result == 0
            && (Cy_SMIF_TransmitDataBlocking(QSPI, data + done, length, CY_SMIF_WIDTH_SINGLE, &g_context) != CY_SMIF_SUCCESS || wait_idle() != 0)) {
            result = -1;
        }
        if (result == 0) {
            result = wait_ready(PROGRAM_TIMEOUT_MS);
        }
        done += length;
    }
    memory_mode(offset, size);
    return result;
}
