/* PSOC Edge E84 AI Kit: the I2C buses of the sensors and of the camera (board_i2c.h). Written by
 * hand on the PDL.
 *
 * BOARD_I2C_SENSORS: SCB0 as I2C master at 400 kHz on P8.0 (SCL) and P8.1 (SDA), with the kit's
 * pull-ups. Its clock: 16-bit divider 2 of peripheral clock group 1 (CLK_HF10, 100 MHz; the console
 * has divider 1) divided to at most 10 MHz, the range the SCB needs for 400 kHz.
 * BOARD_I2C_CAMERA: SCB5 as I2C master at 100 kHz on P17.0 (SCL) and P17.1 (SDA); its clock 8-bit
 * divider 0 of the same group, at most 3.2 MHz (3.125 MHz), the range for 100 kHz.
 * Both use the PDL's blocking master functions, with the acknowledge of every byte set by software
 * (no RX FIFO: no byte too many).
 *
 * BOARD_I2C_I3C: P3.0 (SCL) and P3.1 (SDA) as GPIOs with resistive pull-ups, switched by software:
 * a pin is released (pulled up) for 1 and driven low for 0. A half clock period is 2.5 us. The
 * devices on this bus do not stretch the clock, so SCL is not read back. */
#include "board_i2c.h"

#include "cy_gpio.h"
#include "cy_scb_i2c.h"
#include "cy_sysclk.h"
#include "cy_syslib.h"

#define I2C_TIMEOUT_MS 10UL
#define CLOCK_GROUP ((1UL << PERI_PCLK_GR_NUM_Pos) | (0UL << PERI_PCLK_INST_NUM_Pos)) /* PERI0, group 1 */

#define SOFT_PORT GPIO_PRT3
#define SOFT_SCL_PIN 0U
#define SOFT_SDA_PIN 1U
#define SOFT_HALF_US 2U

#define BUS_COUNT 3U

/* An SCB as I2C master. */
typedef struct {
    CySCB_Type* scb;
    GPIO_PRT_Type* port;
    uint32_t scl_pin;
    uint32_t sda_pin;
    en_hsiom_sel_t scl_function;
    en_hsiom_sel_t sda_function;
    uint32_t peri;
    uint32_t group;
    uint32_t slave;
    uint32_t clock_root;
    en_clk_dst_t clock;
    cy_en_divider_types_t divider_type;
    uint32_t divider;
    uint32_t hz;
    uint32_t clock_max_hz; /* the SCB clock for this rate: at most this (the PDL's limits) */
    cy_stc_scb_i2c_context_t context;
} scb_bus_t;

static scb_bus_t g_sensors = {
    .scb = SCB0,
    .port = GPIO_PRT8,
    .scl_pin = 0U,
    .sda_pin = 1U,
    .scl_function = P8_0_SCB0_I2C_SCL,
    .sda_function = P8_1_SCB0_I2C_SDA,
    .peri = CY_MMIO_SCB0_PERI_NR,
    .group = CY_MMIO_SCB0_GROUP_NR,
    .slave = CY_MMIO_SCB0_SLAVE_NR,
    .clock_root = CY_MMIO_SCB0_CLK_HF_NR,
    .clock = PCLK_SCB0_CLOCK_SCB_EN,
    .divider_type = CY_SYSCLK_DIV_16_BIT,
    .divider = 2U,
    .hz = 400000UL,
    .clock_max_hz = CY_SCB_I2C_MASTER_FST_CLK_MAX,
};

static scb_bus_t g_camera = {
    .scb = SCB5,
    .port = GPIO_PRT17,
    .scl_pin = 0U,
    .sda_pin = 1U,
    .scl_function = P17_0_SCB5_I2C_SCL,
    .sda_function = P17_1_SCB5_I2C_SDA,
    .peri = CY_MMIO_SCB5_PERI_NR,
    .group = CY_MMIO_SCB5_GROUP_NR,
    .slave = CY_MMIO_SCB5_SLAVE_NR,
    .clock_root = CY_MMIO_SCB5_CLK_HF_NR,
    .clock = PCLK_SCB5_CLOCK_SCB_EN,
    .divider_type = CY_SYSCLK_DIV_8_BIT,
    .divider = 0U,
    .hz = 100000UL,
    .clock_max_hz = CY_SCB_I2C_MASTER_STD_CLK_MAX,
};

static int g_ready[BUS_COUNT];

static scb_bus_t* scb_of(board_i2c_bus_t bus)
{
    return bus == BOARD_I2C_CAMERA ? &g_camera : &g_sensors;
}

/* --- Pins ------------------------------------------------------------------------------------------ */

/* A device that was reset in the middle of a read may hold SDA low: nine clocks and a stop let it
   finish its byte and free the bus (pins as GPIOs, open drain). */
static void free_bus(GPIO_PRT_Type* port, uint32_t scl, uint32_t sda, uint32_t drive_mode)
{
    Cy_GPIO_Pin_FastInit(port, scl, drive_mode, 1U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(port, sda, drive_mode, 1U, HSIOM_SEL_GPIO);
    Cy_SysLib_DelayUs(10U);
    for (int i = 0; i < 9 && Cy_GPIO_Read(port, sda) == 0U; ++i) {
        Cy_GPIO_Write(port, scl, 0U);
        Cy_SysLib_DelayUs(5U);
        Cy_GPIO_Write(port, scl, 1U);
        Cy_SysLib_DelayUs(5U);
    }
    Cy_GPIO_Write(port, sda, 0U); /* stop: SDA rises while SCL is high */
    Cy_SysLib_DelayUs(5U);
    Cy_GPIO_Write(port, sda, 1U);
    Cy_SysLib_DelayUs(5U);
}

/* --- SCB0, SCB5 ------------------------------------------------------------------------------------- */
static int scb_init(scb_bus_t* bus)
{
    free_bus(bus->port, bus->scl_pin, bus->sda_pin, CY_GPIO_DM_OD_DRIVESLOW);
    Cy_GPIO_Pin_FastInit(bus->port, bus->scl_pin, CY_GPIO_DM_OD_DRIVESLOW, 1U, bus->scl_function);
    Cy_GPIO_Pin_FastInit(bus->port, bus->sda_pin, CY_GPIO_DM_OD_DRIVESLOW, 1U, bus->sda_function);

    Cy_SysClk_PeriGroupSlaveInit(bus->peri, bus->group, bus->slave, bus->clock_root);
    const uint32_t source_hz = Cy_SysClk_ClkHfGetFrequency(bus->clock_root);
    const uint32_t divide = (source_hz + bus->clock_max_hz - 1UL) / bus->clock_max_hz;
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)CLOCK_GROUP, bus->divider_type, bus->divider);
    Cy_SysClk_PeriPclkSetDivider((en_clk_dst_t)CLOCK_GROUP, bus->divider_type, bus->divider, divide - 1UL);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)CLOCK_GROUP, bus->divider_type, bus->divider);
    Cy_SysClk_PeriPclkAssignDivider(bus->clock, bus->divider_type, bus->divider);

    static const cy_stc_scb_i2c_config_t config = {
        .i2cMode = CY_SCB_I2C_MASTER,
        .useRxFifo = false,
        .useTxFifo = true,
    };
    if (Cy_SCB_I2C_Init(bus->scb, &config, &bus->context) != CY_SCB_I2C_SUCCESS
        || Cy_SCB_I2C_SetDataRate(bus->scb, bus->hz, source_hz / divide) == 0UL) {
        return -1;
    }
    Cy_SCB_I2C_Enable(bus->scb);
    return 0;
}

/* Start (or repeated start) with the address; on a NAK the bus is freed again with a stop. */
static int scb_start(scb_bus_t* bus, uint8_t address, cy_en_scb_i2c_direction_t direction, int repeated)
{
    const cy_en_scb_i2c_status_t status = repeated
        ? Cy_SCB_I2C_MasterSendReStart(bus->scb, address, direction, I2C_TIMEOUT_MS, &bus->context)
        : Cy_SCB_I2C_MasterSendStart(bus->scb, address, direction, I2C_TIMEOUT_MS, &bus->context);
    if (status != CY_SCB_I2C_SUCCESS) {
        (void)Cy_SCB_I2C_MasterSendStop(bus->scb, I2C_TIMEOUT_MS, &bus->context);
        return -1;
    }
    return 0;
}

static int scb_send(scb_bus_t* bus, const uint8_t* data, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        if (Cy_SCB_I2C_MasterWriteByte(bus->scb, data[i], I2C_TIMEOUT_MS, &bus->context) != CY_SCB_I2C_SUCCESS) {
            (void)Cy_SCB_I2C_MasterSendStop(bus->scb, I2C_TIMEOUT_MS, &bus->context);
            return -1;
        }
    }
    return 0;
}

/* Reads `size` bytes (at least one), acknowledging all but the last; the stop sends its NAK. */
static int scb_receive(scb_bus_t* bus, uint8_t* data, size_t size)
{
    int result = 0;
    for (size_t i = 0; i < size && result == 0; ++i) {
        const cy_en_scb_i2c_command_t ack = i + 1U < size ? CY_SCB_I2C_ACK : CY_SCB_I2C_NAK;
        if (Cy_SCB_I2C_MasterReadByte(bus->scb, ack, &data[i], I2C_TIMEOUT_MS, &bus->context) != CY_SCB_I2C_SUCCESS) {
            result = -1;
        }
    }
    if (Cy_SCB_I2C_MasterSendStop(bus->scb, I2C_TIMEOUT_MS, &bus->context) != CY_SCB_I2C_SUCCESS) {
        result = -1;
    }
    return result;
}

static int scb_stop(scb_bus_t* bus)
{
    return Cy_SCB_I2C_MasterSendStop(bus->scb, I2C_TIMEOUT_MS, &bus->context) == CY_SCB_I2C_SUCCESS ? 0 : -1;
}

/* --- Software master on P3.0 / P3.1 ------------------------------------------------------------------ */
static void soft_scl(uint32_t level)
{
    Cy_GPIO_Write(SOFT_PORT, SOFT_SCL_PIN, level);
    Cy_SysLib_DelayUs(SOFT_HALF_US);
}

static void soft_sda(uint32_t level)
{
    Cy_GPIO_Write(SOFT_PORT, SOFT_SDA_PIN, level);
    Cy_SysLib_DelayUs(SOFT_HALF_US);
}

static int soft_init(void)
{
    free_bus(SOFT_PORT, SOFT_SCL_PIN, SOFT_SDA_PIN, CY_GPIO_DM_PULLUP);
    return Cy_GPIO_Read(SOFT_PORT, SOFT_SDA_PIN) == 1U && Cy_GPIO_Read(SOFT_PORT, SOFT_SCL_PIN) == 1U ? 0 : -1;
}

/* Start, or repeated start (SCL low before). */
static void soft_begin(void)
{
    soft_sda(1U);
    soft_scl(1U);
    soft_sda(0U);
    soft_scl(0U);
}

static void soft_end(void)
{
    soft_sda(0U);
    soft_scl(1U);
    soft_sda(1U);
}

/* One byte out; 0 if the device acknowledged it. */
static int soft_put(uint8_t byte)
{
    for (int bit = 7; bit >= 0; --bit) {
        soft_sda(((uint32_t)byte >> (uint32_t)bit) & 1U);
        soft_scl(1U);
        soft_scl(0U);
    }
    soft_sda(1U);
    soft_scl(1U);
    const int acknowledged = Cy_GPIO_Read(SOFT_PORT, SOFT_SDA_PIN) == 0U;
    soft_scl(0U);
    return acknowledged ? 0 : -1;
}

static uint8_t soft_get(int acknowledge)
{
    uint32_t byte = 0;
    soft_sda(1U);
    for (int bit = 0; bit < 8; ++bit) {
        soft_scl(1U);
        byte = (byte << 1U) | Cy_GPIO_Read(SOFT_PORT, SOFT_SDA_PIN);
        soft_scl(0U);
    }
    soft_sda(acknowledge ? 0U : 1U);
    soft_scl(1U);
    soft_scl(0U);
    soft_sda(1U);
    return (uint8_t)byte;
}

/* A whole transfer: write `write_size` bytes (if any), then read `read_size` bytes (if any). */
static int soft_transfer(uint8_t address, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size)
{
    int result = 0;
    soft_begin();
    if (write_size > 0U || read_size == 0U) {
        result = soft_put((uint8_t)(address << 1U));
        for (size_t i = 0; i < write_size && result == 0; ++i) {
            result = soft_put(data[i]);
        }
        if (result == 0 && read_size > 0U) {
            soft_begin(); /* repeated start */
        }
    }
    if (result == 0 && read_size > 0U) {
        result = soft_put((uint8_t)((address << 1U) | 1U));
        for (size_t i = 0; i < read_size && result == 0; ++i) {
            read[i] = soft_get(i + 1U < read_size);
        }
    }
    soft_end();
    return result;
}

/* --- board_i2c.h ------------------------------------------------------------------------------------- */
int board_i2c_init(board_i2c_bus_t bus)
{
    const unsigned index = (unsigned)bus % BUS_COUNT;
    if (!g_ready[index]) {
        g_ready[index] = (bus == BOARD_I2C_I3C ? soft_init() : scb_init(scb_of(bus))) == 0;
    }
    return g_ready[index] ? 0 : -1;
}

/* The context of a device: the bus in bits 8 and 9, the address below. */
static board_i2c_bus_t context_bus(void* context)
{
    return (board_i2c_bus_t)(((uintptr_t)context >> 8U) & 3U);
}

static uint8_t context_address(void* context)
{
    return (uint8_t)((uintptr_t)context & 0x7FU);
}

int board_i2c_probe(board_i2c_bus_t bus, uint8_t address)
{
    if (!g_ready[(unsigned)bus % BUS_COUNT]) {
        return 0;
    }
    if (bus == BOARD_I2C_I3C) {
        return soft_transfer(address, NULL, 0U, NULL, 0U) == 0;
    }
    scb_bus_t* const scb = scb_of(bus);
    return scb_start(scb, address, CY_SCB_I2C_WRITE_XFER, 0) == 0 && scb_stop(scb) == 0;
}

static int bus_write(void* context, const uint8_t* data, size_t size)
{
    const uint8_t address = context_address(context);
    const board_i2c_bus_t bus = context_bus(context);
    if (bus == BOARD_I2C_I3C) {
        return soft_transfer(address, data, size, NULL, 0U);
    }
    scb_bus_t* const scb = scb_of(bus);
    if (scb_start(scb, address, CY_SCB_I2C_WRITE_XFER, 0) != 0 || scb_send(scb, data, size) != 0) {
        return -1;
    }
    return scb_stop(scb);
}

static int bus_write_read(void* context, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size)
{
    const uint8_t address = context_address(context);
    const board_i2c_bus_t bus = context_bus(context);
    if (read_size == 0U) {
        return -1;
    }
    if (bus == BOARD_I2C_I3C) {
        return soft_transfer(address, data, write_size, read, read_size);
    }
    scb_bus_t* const scb = scb_of(bus);
    if (scb_start(scb, address, CY_SCB_I2C_WRITE_XFER, 0) != 0 || scb_send(scb, data, write_size) != 0
        || scb_start(scb, address, CY_SCB_I2C_READ_XFER, 1) != 0) {
        return -1;
    }
    return scb_receive(scb, read, read_size);
}

static int bus_read(void* context, uint8_t* data, size_t size)
{
    const uint8_t address = context_address(context);
    const board_i2c_bus_t bus = context_bus(context);
    if (size == 0U) {
        return -1;
    }
    if (bus == BOARD_I2C_I3C) {
        return soft_transfer(address, NULL, 0U, data, size);
    }
    scb_bus_t* const scb = scb_of(bus);
    if (scb_start(scb, address, CY_SCB_I2C_READ_XFER, 0) != 0) {
        return -1;
    }
    return scb_receive(scb, data, size);
}

void board_i2c_device(sensor_i2c_t* device, board_i2c_bus_t bus, uint8_t address)
{
    device->write = bus_write;
    device->write_read = bus_write_read;
    device->read = bus_read;
    device->context = (void*)(uintptr_t)((((uintptr_t)bus & 3U) << 8U) | (address & 0x7FU));
}
