/* FRDM-MCXN947: I3C1 as the I2C bus of the temperature sensor (board_i3c.h). Written by hand on
 * the register definitions of the SDK device header; the order of the steps follows NXP's
 * fsl_i3c.c (I3C_MasterStart, I3C_MasterSend, I3C_MasterReceive, I3C_MasterEmitStop).
 *
 * Clock: PLL0 150 MHz / 6 = 25 MHz functional clock (FCLK), the 1 MHz clock as slow clock, as in
 * NXP's P3T1755 example and Zephyr's board file. Timing (MCONFIG): push-pull period 1 FCLK
 * (PPBAUD 0), open-drain low period 25 FCLK = 1 us (ODBAUD 24), I2C half period
 * (I2CBAUD / 2 + 1) x 1 us = 5 us (I2CBAUD 8): 100 kHz, by NXP's formula in I3C_MasterSetBaudRate.
 *
 * Pull-ups: SDA and SCL have the pins' pull-ups (as in Zephyr's pin configuration); SDA also has
 * the 1 kOhm R53 to P1_11. P1_11 is a GPIO output, high: an I2C message is open-drain from start
 * to stop, and a fixed pull-up does not depend on when the controller would drive its I3C1_PUR
 * output. With the solder jumper SJ26 in its default position P1_11 also sees the RXD output of
 * the CAN transceiver, which is high while no CAN bus drives it; with SJ26 on the camera side it is
 * the D7 output of a camera module, so the camera is put into power down first (PWDN, P1_18, high:
 * its outputs off).
 *
 * Every step waits at most TIMEOUT_MS; on a NACK or another error the message is ended with a STOP. */
#include "board_i3c.h"

#include "board_hal.h"
#include "edgeist_board.h"

#define I3C_BUS I3C1
#define I3C_FCLK_DIVIDER 6U /* PLL0 150 MHz / 6 = 25 MHz */
#define PULL_UP_PIN 11U /* P1_11 */
#define CAMERA_PWDN_PIN 18U /* P1_18, J9 pin 6 */
#define TIMEOUT_MS 10U

/* MCONFIG for 100 kHz I2C at FCLK 25 MHz (see above). */
#define MCONFIG_VALUE                                                                                                         \
    (I3C_MCONFIG_MSTENA(1U) | I3C_MCONFIG_ODSTOP(1U) | I3C_MCONFIG_ODHPP(1U) | I3C_MCONFIG_PPBAUD(0U) | I3C_MCONFIG_PPLOW(0U) \
        | I3C_MCONFIG_ODBAUD(24U) | I3C_MCONFIG_I2CBAUD(8U))

#define REQUEST_EMIT_START 1U
#define REQUEST_EMIT_STOP 2U
#define TYPE_I2C 1U
#define STATE_IDLE 0U

#define MSTATUS_CLEAR (I3C_MSTATUS_SLVSTART_MASK | I3C_MSTATUS_MCTRLDONE_MASK | I3C_MSTATUS_COMPLETE_MASK | I3C_MSTATUS_IBIWON_MASK)
#define MERRWARN_ALL                                                                                                         \
    (I3C_MERRWARN_NACK_MASK | I3C_MERRWARN_WRABT_MASK | I3C_MERRWARN_HPAR_MASK | I3C_MERRWARN_HCRC_MASK | I3C_MERRWARN_OREAD_MASK \
        | I3C_MERRWARN_OWRITE_MASK | I3C_MERRWARN_MSGERR_MASK | I3C_MERRWARN_INVREQ_MASK | I3C_MERRWARN_TIMEOUT_MASK)

static int g_ready;

static void pin_config(PORT_Type* port, uint32_t pin, uint32_t mux, int pull_up)
{
    port->PCR[pin] = PORT_PCR_MUX(mux) | PORT_PCR_IBE_MASK | PORT_PCR_SRE(0U) | (pull_up ? (PORT_PCR_PE_MASK | PORT_PCR_PS_MASK) : 0U);
}

int board_i3c_init(void)
{
    if (g_ready) {
        return 0;
    }
    SYSCON->CLOCK_CTRL |= SYSCON_CLOCK_CTRL_FRO1MHZ_ENA_MASK;
    CLOCK_SetClkDiv(kCLOCK_DivI3c1FClk, I3C_FCLK_DIVIDER);
    CLOCK_AttachClk(kPLL0_to_I3C1FCLK);
    CLOCK_SetClkDiv(kCLOCK_DivI3c1FClkS, 1U);
    CLOCK_AttachClk(kCLK_1M_to_I3C1FCLKS);
    CLOCK_EnableClock(kCLOCK_I3c1);
    RESET_PeripheralReset(kI3C1_RST_SHIFT_RSTn);

    /* P1_16 I3C1_SDA, P1_17 I3C1_SCL (ALT10); camera PWDN (P1_18) high; P1_11 GPIO high: the
       pull-up of SDA. */
    CLOCK_EnableClock(kCLOCK_Port1);
    CLOCK_EnableClock(kCLOCK_Gpio1);
    pin_config(PORT1, 16U, 10U, 1);
    pin_config(PORT1, 17U, 10U, 1);
    const gpio_pin_config_t high = { kGPIO_DigitalOutput, 1U };
    GPIO_PinInit(GPIO1, CAMERA_PWDN_PIN, &high);
    pin_config(PORT1, CAMERA_PWDN_PIN, 0U, 0);
    GPIO_PinInit(GPIO1, PULL_UP_PIN, &high);
    pin_config(PORT1, PULL_UP_PIN, 0U, 0);

    I3C_BUS->MCONFIG = MCONFIG_VALUE;
    I3C_BUS->MDATACTRL = I3C_MDATACTRL_FLUSHTB_MASK | I3C_MDATACTRL_FLUSHFB_MASK | I3C_MDATACTRL_UNLOCK_MASK
        | I3C_MDATACTRL_TXTRIG(3U) | I3C_MDATACTRL_RXTRIG(0U);
    if ((I3C_BUS->MCONFIG & I3C_MCONFIG_MSTENA_MASK) != I3C_MCONFIG_MSTENA(1U)) {
        return -1;
    }
    g_ready = 1;
    return 0;
}

/* --- One message ---------------------------------------------------------------------------------- */
static int error_seen(void)
{
    if ((I3C_BUS->MSTATUS & I3C_MSTATUS_ERRWARN_MASK) == 0U) {
        return 0;
    }
    I3C_BUS->MERRWARN = MERRWARN_ALL;
    I3C_BUS->MDATACTRL |= I3C_MDATACTRL_FLUSHTB_MASK | I3C_MDATACTRL_FLUSHFB_MASK;
    return 1;
}

/* Waits for a flag of MSTATUS and clears it. 0, or -1 on an error or after TIMEOUT_MS. */
static int wait_status(uint32_t flag)
{
    const uint32_t start = board_millis();
    for (;;) {
        if (error_seen()) {
            return -1;
        }
        if ((I3C_BUS->MSTATUS & flag) != 0U) {
            I3C_BUS->MSTATUS = flag;
            return 0;
        }
        if (board_millis() - start > TIMEOUT_MS) {
            return -1;
        }
    }
}

static void emit_stop(void)
{
    const uint32_t state = I3C_BUS->MSTATUS & I3C_MSTATUS_STATE_MASK;
    if (state != STATE_IDLE) {
        I3C_BUS->MCTRL = (I3C_BUS->MCTRL & ~(I3C_MCTRL_REQUEST_MASK | I3C_MCTRL_DIR_MASK | I3C_MCTRL_RDTERM_MASK))
            | I3C_MCTRL_REQUEST(REQUEST_EMIT_STOP);
    }
    const uint32_t start = board_millis();
    while ((I3C_BUS->MSTATUS & I3C_MSTATUS_STATE_MASK) != STATE_IDLE && board_millis() - start <= TIMEOUT_MS) {
    }
    I3C_BUS->MSTATUS = MSTATUS_CLEAR;
    (void)error_seen();
}

/* START (or repeated START) with the address; for a read, `count` bytes then a NACK. */
static int emit_start(uint8_t address, int read, size_t count)
{
    I3C_BUS->MSTATUS = MSTATUS_CLEAR;
    (void)error_seen();
    I3C_BUS->MCTRL = I3C_MCTRL_REQUEST(REQUEST_EMIT_START) | I3C_MCTRL_TYPE(TYPE_I2C) | I3C_MCTRL_DIR(read ? 1U : 0U)
        | I3C_MCTRL_ADDR(address) | I3C_MCTRL_RDTERM(read ? (uint32_t)count : 0U);
    return wait_status(I3C_MSTATUS_MCTRLDONE_MASK);
}

static int send(const uint8_t* data, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        const uint32_t start = board_millis();
        while ((I3C_BUS->MSTATUS & I3C_MSTATUS_TXNOTFULL_MASK) == 0U) {
            if (error_seen() || board_millis() - start > TIMEOUT_MS) {
                return -1;
            }
        }
        if (i + 1U < size) {
            I3C_BUS->MWDATAB = data[i];
        } else {
            I3C_BUS->MWDATABE = data[i]; /* the last byte of the message */
        }
    }
    return wait_status(I3C_MSTATUS_COMPLETE_MASK);
}

static int receive(uint8_t* data, size_t size)
{
    const uint32_t start = board_millis();
    size_t received = 0;
    while (received < size) {
        if (error_seen() || board_millis() - start > TIMEOUT_MS) {
            return -1;
        }
        if ((I3C_BUS->MDATACTRL & I3C_MDATACTRL_RXCOUNT_MASK) != 0U) {
            data[received++] = (uint8_t)(I3C_BUS->MRDATAB & 0xFFU);
        }
    }
    return wait_status(I3C_MSTATUS_COMPLETE_MASK);
}

/* --- sensor_i2c_t ---------------------------------------------------------------------------------- */
static uint8_t address_of(void* context)
{
    return (uint8_t)(uintptr_t)context;
}

static int bus_write(void* context, const uint8_t* data, size_t size)
{
    int result = size > 0U && emit_start(address_of(context), 0, 0U) == 0 && send(data, size) == 0 ? 0 : -1;
    emit_stop();
    return result;
}

static int bus_write_read(void* context, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size)
{
    const uint8_t address = address_of(context);
    int result = write_size > 0U && read_size > 0U && read_size <= 255U && emit_start(address, 0, 0U) == 0 && send(data, write_size) == 0
            && emit_start(address, 1, read_size) == 0 && receive(read, read_size) == 0
        ? 0
        : -1;
    emit_stop();
    return result;
}

static int bus_read(void* context, uint8_t* data, size_t size)
{
    int result = size > 0U && size <= 255U && emit_start(address_of(context), 1, size) == 0 && receive(data, size) == 0 ? 0 : -1;
    emit_stop();
    return result;
}

void board_i3c_device(sensor_i2c_t* device, uint8_t address)
{
    device->write = bus_write;
    device->write_read = bus_write_read;
    device->read = bus_read;
    device->context = (void*)(uintptr_t)address;
}
