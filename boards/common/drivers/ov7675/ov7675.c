/* OmniVision OV7675 (ov7675.h). Written by hand. The register addresses are those of the OV7670
 * family, which the OV7675 shares; the values and their order are those of Infineon's driver
 * camera-dvp-ov7675 (github.com/Infineon/camera-dvp-ov7675, Apache-2.0), with which Infineon runs
 * this camera on the PSOC Edge E84 AI Kit. Changed: the picture is not mirrored.
 *
 * COM10 = 0x30 as in Infineon's driver: bit 5 stops PCLK during the horizontal blanking; bit 4 is
 * "reverse HREF" there, "PCLK reverse" in the OV7670's register list (data change on the rising edge
 * of PCLK). Infineon's capture starts each line's DMA on the falling edge of HREF, which therefore
 * marks the end of a line, as with HREF not reversed. */
#include "ov7675.h"

#include <stddef.h>

#define REG_VREF 0x03U
#define REG_PID 0x0AU
#define REG_VER 0x0BU
#define REG_CLKRC 0x11U
#define REG_COM7 0x12U
#define REG_COM10 0x15U
#define REG_HSTART 0x17U
#define REG_HSTOP 0x18U
#define REG_VSTART 0x19U
#define REG_VSTOP 0x1AU
#define REG_HREF 0x32U
#define REG_TSLB 0x3AU
#define REG_COM15 0x40U
#define REG_DBLV 0x6BU

#define COM7_RESET 0x80U
#define COM7_QVGA 0x10U
#define COM7_FORMAT 0x05U /* bits 2 and 0: the output format */
#define COM7_RGB 0x04U
#define COM10_DVP 0x30U /* see above */
#define COM10_BIT4 0x10U /* ov7675_set_pclk_reverse() */
#define COM15_FORMAT 0x30U /* bits 5 and 4: the RGB format */
#define COM15_RGB565_FULL 0xD0U /* RGB565, output range 0x00 to 0xFF */
#define TSLB_AUTO_WINDOW 0x01U
#define DBLV_PLL_X4 0x4AU /* the PLL multiplies XCLK by 4 */
#define RESET_DELAY_US 2000U
#define CLOCK_DELAY_US 2000U

static int write_register(const sensor_i2c_t* device, uint8_t reg, uint8_t value)
{
    const uint8_t data[2] = { reg, value };
    return device->write(device->context, data, sizeof(data));
}

static int read_register(const sensor_i2c_t* device, uint8_t reg, uint8_t* value)
{
    if (device->write(device->context, &reg, 1U) != 0) {
        return -1;
    }
    return device->read(device->context, value, 1U);
}

static int modify_register(const sensor_i2c_t* device, uint8_t reg, uint8_t clear, uint8_t set)
{
    uint8_t value = 0;
    if (read_register(device, reg, &value) != 0) {
        return -1;
    }
    return write_register(device, reg, (uint8_t)((value & (uint8_t)~clear) | set));
}

int ov7675_identify(const sensor_i2c_t* device, uint16_t* id)
{
    uint8_t pid = 0;
    uint8_t ver = 0;
    if (read_register(device, REG_PID, &pid) != 0 || read_register(device, REG_VER, &ver) != 0) {
        return -1;
    }
    *id = (uint16_t)((pid << 8U) | ver);
    return 0;
}

int ov7675_init(const sensor_i2c_t* device, ov7675_size_t size, unsigned clock_divider, void (*delay_us)(uint32_t))
{
    /* The output window of each size: HREF, HSTART, HSTOP, VREF, VSTART, VSTOP. */
    static const uint8_t k_window_registers[6] = { REG_HREF, REG_HSTART, REG_HSTOP, REG_VREF, REG_VSTART, REG_VSTOP };
    static const uint8_t k_windows[2][6] = {
        { 0x80U, 0x15U, 0x03U, 0x00U, 0x03U, 0x7BU }, /* QVGA */
        { 0x36U, 0x13U, 0x01U, 0x0AU, 0x02U, 0x7AU }, /* VGA */
    };
    (void)write_register(device, REG_COM7, COM7_RESET); /* every register to its default */
    delay_us(RESET_DELAY_US);
    uint16_t id = 0;
    if (ov7675_identify(device, &id) != 0 || (id >> 8U) != (OV7675_PRODUCT_ID >> 8U)) {
        return -1;
    }
    int failed = write_register(device, REG_COM10, COM10_DVP);
    failed |= modify_register(device, REG_COM7, COM7_FORMAT, COM7_RGB);
    failed |= modify_register(device, REG_COM15, COM15_FORMAT, COM15_RGB565_FULL);
    failed |= modify_register(device, REG_COM7, COM7_QVGA, size == OV7675_QVGA ? COM7_QVGA : 0U);
    /* As Infineon's driver: the automatic window once (after the size changed), then the window
       of the size. */
    failed |= modify_register(device, REG_TSLB, TSLB_AUTO_WINDOW, TSLB_AUTO_WINDOW);
    failed |= modify_register(device, REG_TSLB, TSLB_AUTO_WINDOW, 0U);
    for (unsigned i = 0; i < sizeof(k_window_registers); ++i) {
        failed |= write_register(device, k_window_registers[i], k_windows[size == OV7675_QVGA ? 0 : 1][i]);
    }
    failed |= write_register(device, REG_CLKRC, (uint8_t)(clock_divider & 0x3FU));
    delay_us(CLOCK_DELAY_US);
    failed |= write_register(device, REG_DBLV, DBLV_PLL_X4);
    delay_us(CLOCK_DELAY_US);
    return failed == 0 ? 0 : -1;
}

int ov7675_set_pclk_reverse(const sensor_i2c_t* device, int reverse)
{
    return modify_register(device, REG_COM10, COM10_BIT4, reverse ? COM10_BIT4 : 0U);
}
