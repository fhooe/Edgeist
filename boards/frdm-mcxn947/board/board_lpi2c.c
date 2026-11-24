/* FRDM-MCXN947: LPI2C controller (board_lpi2c.h). Written by hand on the register definitions of the
 * SDK device header.
 *
 * Clock: the 12 MHz FRO, no prescaler. SCL period = (CLKLO + 1) + (CLKHI + 1) + latency
 * (2 + FILTSCL cycles) = 60 + 56 + 3 = 119 cycles: 100.8 kHz; set-up and hold of START/STOP 41
 * cycles (3.4 us), data valid 21 cycles (1.75 us) after SCL falls: standard mode.
 *
 * A message is a list of commands in the transmit FIFO (START with address, data bytes, receive
 * n bytes, STOP); the controller sends them while this code keeps the FIFO filled. A NACK or a lost
 * arbitration ends the message with a STOP. Every wait is at most TIMEOUT_MS. */
#include "board_lpi2c.h"

#include "edgeist_board.h"
#include "fsl_lpflexcomm.h"

#define TIMEOUT_MS 10U
#define CMD_TRANSMIT 0U
#define CMD_RECEIVE 1U
#define CMD_STOP 2U
#define CMD_START 4U
#define TX_FIFO_DEPTH ((uint32_t)FSL_FEATURE_LPI2C_FIFO_SIZEn(0)) /* 8 commands */
#define ERROR_FLAGS (LPI2C_MSR_NDF_MASK | LPI2C_MSR_ALF_MASK | LPI2C_MSR_FEF_MASK | LPI2C_MSR_PLTF_MASK)
#define ALL_FLAGS (ERROR_FLAGS | LPI2C_MSR_EPF_MASK | LPI2C_MSR_SDF_MASK | LPI2C_MSR_DMF_MASK | LPI2C_MSR_STF_MASK)

int board_lpi2c_init(uint32_t instance, LPI2C_Type* bus)
{
    if (instance != 7U) {
        return -1; /* only the camera's LP_FLEXCOMM7 has its clock set up here */
    }
    CLOCK_SetClkDiv(kCLOCK_DivFlexcom7Clk, 1U);
    CLOCK_AttachClk(kFRO12M_to_FLEXCOMM7);
    if (LP_FLEXCOMM_Init(instance, LP_FLEXCOMM_PERIPH_LPI2C) != kStatus_Success) {
        return -1;
    }
    bus->MCR = LPI2C_MCR_RST_MASK;
    bus->MCR = 0U;
    bus->MCFGR1 = LPI2C_MCFGR1_PRESCALE(0U);
    bus->MCFGR2 = LPI2C_MCFGR2_FILTSCL(1U) | LPI2C_MCFGR2_FILTSDA(1U) | LPI2C_MCFGR2_BUSIDLE(0U);
    bus->MCCR0 = LPI2C_MCCR0_CLKLO(59U) | LPI2C_MCCR0_CLKHI(55U) | LPI2C_MCCR0_SETHOLD(40U) | LPI2C_MCCR0_DATAVD(20U);
    bus->MFCR = LPI2C_MFCR_TXWATER(0U) | LPI2C_MFCR_RXWATER(0U);
    bus->MSR = ALL_FLAGS;
    bus->MCR = LPI2C_MCR_MEN_MASK;
    return 0;
}

/* --- One message ---------------------------------------------------------------------------------- */
static int failed(LPI2C_Type* bus)
{
    return (bus->MSR & ERROR_FLAGS) != 0U;
}

/* Queues one command; waits for room in the transmit FIFO. 0, or -1 on an error or timeout. */
static int command(LPI2C_Type* bus, uint32_t cmd, uint32_t data)
{
    const uint32_t start = board_millis();
    while (((bus->MFSR & LPI2C_MFSR_TXCOUNT_MASK) >> LPI2C_MFSR_TXCOUNT_SHIFT) >= TX_FIFO_DEPTH) {
        if (failed(bus) || board_millis() - start > TIMEOUT_MS) {
            return -1;
        }
    }
    if (failed(bus)) {
        return -1;
    }
    bus->MTDR = LPI2C_MTDR_CMD(cmd) | LPI2C_MTDR_DATA(data);
    return 0;
}

static int receive(LPI2C_Type* bus, uint8_t* data, size_t size)
{
    const uint32_t start = board_millis();
    size_t received = 0;
    while (received < size) {
        const uint32_t word = bus->MRDR;
        if ((word & LPI2C_MRDR_RXEMPTY_MASK) == 0U) {
            data[received++] = (uint8_t)(word & LPI2C_MRDR_DATA_MASK);
        } else if (failed(bus) || board_millis() - start > TIMEOUT_MS) {
            return -1;
        }
    }
    return 0;
}

/* Waits until the queued STOP is on the bus; after an error, drops what is queued and sends one. */
static int finish(LPI2C_Type* bus, int result)
{
    if (result != 0) {
        bus->MCR |= LPI2C_MCR_RTF_MASK | LPI2C_MCR_RRF_MASK;
        if ((bus->MSR & LPI2C_MSR_MBF_MASK) != 0U) {
            bus->MTDR = LPI2C_MTDR_CMD(CMD_STOP);
        }
    }
    const uint32_t start = board_millis();
    while ((bus->MSR & LPI2C_MSR_MBF_MASK) != 0U && board_millis() - start <= TIMEOUT_MS) {
    }
    if (failed(bus) || (bus->MSR & LPI2C_MSR_MBF_MASK) != 0U) {
        result = -1;
    }
    bus->MCR |= LPI2C_MCR_RTF_MASK | LPI2C_MCR_RRF_MASK;
    bus->MSR = ALL_FLAGS;
    return result;
}

/* START, `out` (if any), (repeated) START and `in` (if any), STOP. The STOP is queued behind the
 * receive command, so that the controller answers the last byte with a NACK. */
static int transfer(const board_lpi2c_device_t* device, const uint8_t* out, size_t out_size, uint8_t* in, size_t in_size)
{
    LPI2C_Type* bus = device->bus;
    if (in_size > 256U) {
        return -1;
    }
    bus->MSR = ALL_FLAGS;
    int result = 0;
    if (out_size > 0U) {
        result = command(bus, CMD_START, (uint32_t)device->address << 1U);
        for (size_t i = 0; i < out_size && result == 0; ++i) {
            result = command(bus, CMD_TRANSMIT, out[i]);
        }
    }
    if (result == 0 && in_size > 0U) {
        result = command(bus, CMD_START, ((uint32_t)device->address << 1U) | 1U);
        if (result == 0) {
            result = command(bus, CMD_RECEIVE, (uint32_t)(in_size - 1U));
        }
        if (result == 0) {
            result = command(bus, CMD_STOP, 0U);
        }
        if (result == 0) {
            result = receive(bus, in, in_size);
        }
    } else if (result == 0) {
        result = command(bus, CMD_STOP, 0U);
    }
    return finish(bus, result);
}

/* --- sensor_i2c_t ---------------------------------------------------------------------------------- */
static int bus_write(void* context, const uint8_t* data, size_t size)
{
    return size > 0U ? transfer((const board_lpi2c_device_t*)context, data, size, NULL, 0U) : -1;
}

static int bus_write_read(void* context, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size)
{
    return write_size > 0U && read_size > 0U ? transfer((const board_lpi2c_device_t*)context, data, write_size, read, read_size) : -1;
}

static int bus_read(void* context, uint8_t* data, size_t size)
{
    return size > 0U ? transfer((const board_lpi2c_device_t*)context, NULL, 0U, data, size) : -1;
}

void board_lpi2c_device(sensor_i2c_t* i2c, board_lpi2c_device_t* device)
{
    i2c->write = bus_write;
    i2c->write_read = bus_write_read;
    i2c->read = bus_read;
    i2c->context = device;
}
