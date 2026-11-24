/* Infineon XENSIV DPS368: see dps368.h. Written from the datasheet (DPS368, revision 1.1):
 * registers, calibration coefficients and the compensation formulas of its sections 4.9 and 8. */
#include "dps368.h"

#define REG_PSR_B2 0x00U /* pressure B2 B1 B0, then temperature B2 B1 B0 */
#define REG_PRS_CFG 0x06U
#define REG_TMP_CFG 0x07U
#define REG_MEAS_CFG 0x08U
#define REG_CFG_REG 0x09U
#define REG_PRODUCT_ID 0x0DU
#define REG_COEF 0x10U /* 18 bytes */
#define REG_COEF_SRCE 0x28U

#define PRODUCT_ID 0x10U /* revision 1, product 0 */
#define MEAS_COEF_RDY 0x80U
#define MEAS_SENSOR_RDY 0x40U
#define MEAS_CONTINUOUS_BOTH 0x07U
#define RATE_8_PER_S 0x30U
#define PRC_16 0x04U
#define PRC_1 0x00U
#define TMP_EXT 0x80U /* the temperature sensor of the MEMS element */
#define CFG_P_SHIFT 0x04U /* needed above 8-fold oversampling */
#define MEAS_STANDBY 0x00U

#define K_P_16 253952.0F /* scale factor of 16-fold oversampling */
#define K_T_1 524288.0F /* scale factor of single sampling */

typedef struct {
    float c0, c1, c00, c10, c01, c11, c20, c21, c30;
} coefficients_t;

static coefficients_t g_c;

static int write_register(const sensor_i2c_t* device, uint8_t reg, uint8_t value)
{
    const uint8_t data[2] = { reg, value };
    return device->write(device->context, data, sizeof(data));
}

static int read_registers(const sensor_i2c_t* device, uint8_t reg, uint8_t* data, size_t size)
{
    return device->write_read(device->context, &reg, 1U, data, size);
}

/* Two's complement of `bits` bits. */
static float signed_value(uint32_t value, unsigned bits)
{
    const uint32_t sign = 1UL << (bits - 1U);
    return (float)((int32_t)(value ^ sign) - (int32_t)sign);
}

int dps368_init(const sensor_i2c_t* device)
{
    uint8_t id = 0;
    if (read_registers(device, REG_PRODUCT_ID, &id, 1U) != 0 || id != PRODUCT_ID) {
        return -1;
    }
    /* Standby (it may still measure from before a reset of the board). Coefficients and sensor are
       ready 40 ms after power-up: asked over the bus until then (one read takes about 0.1 ms). */
    if (write_register(device, REG_MEAS_CFG, MEAS_STANDBY) != 0) {
        return -1;
    }
    uint8_t status = 0;
    int ready = 0;
    for (int attempt = 0; attempt < 2000 && !ready; ++attempt) {
        ready = read_registers(device, REG_MEAS_CFG, &status, 1U) == 0
            && (status & (MEAS_COEF_RDY | MEAS_SENSOR_RDY)) == (MEAS_COEF_RDY | MEAS_SENSOR_RDY);
    }
    uint8_t c[18] = { 0 };
    uint8_t source = 0;
    if (!ready || read_registers(device, REG_COEF, c, sizeof(c)) != 0 || read_registers(device, REG_COEF_SRCE, &source, 1U) != 0) {
        return -1;
    }
    g_c.c0 = signed_value(((uint32_t)c[0] << 4U) | ((uint32_t)c[1] >> 4U), 12U);
    g_c.c1 = signed_value((((uint32_t)c[1] & 0x0FU) << 8U) | c[2], 12U);
    g_c.c00 = signed_value(((uint32_t)c[3] << 12U) | ((uint32_t)c[4] << 4U) | ((uint32_t)c[5] >> 4U), 20U);
    g_c.c10 = signed_value((((uint32_t)c[5] & 0x0FU) << 16U) | ((uint32_t)c[6] << 8U) | c[7], 20U);
    g_c.c01 = signed_value(((uint32_t)c[8] << 8U) | c[9], 16U);
    g_c.c11 = signed_value(((uint32_t)c[10] << 8U) | c[11], 16U);
    g_c.c20 = signed_value(((uint32_t)c[12] << 8U) | c[13], 16U);
    g_c.c21 = signed_value(((uint32_t)c[14] << 8U) | c[15], 16U);
    g_c.c30 = signed_value(((uint32_t)c[16] << 8U) | c[17], 16U);

    /* The correction of the temperature measurement that Infineon's own driver (sensor-xensiv-dps3xx)
       writes to every DPS3xx: without it some chips measure their temperature wrong, and with it
       the pressure. */
    static const uint8_t k_correction[5][2] = { { 0x0EU, 0xA5U }, { 0x0FU, 0x96U }, { 0x62U, 0x02U }, { 0x0EU, 0x00U }, { 0x0FU, 0x00U } };
    for (unsigned i = 0; i < 5U; ++i) {
        if (write_register(device, k_correction[i][0], k_correction[i][1]) != 0) {
            return -1;
        }
    }
    /* The temperature sensor the coefficients were calibrated with (COEF_SRCE bit 7). */
    const uint8_t temperature_sensor = (source & 0x80U) != 0U ? TMP_EXT : 0U;
    if (write_register(device, REG_PRS_CFG, RATE_8_PER_S | PRC_16) != 0
        || write_register(device, REG_TMP_CFG, temperature_sensor | RATE_8_PER_S | PRC_1) != 0
        || write_register(device, REG_CFG_REG, CFG_P_SHIFT) != 0
        || write_register(device, REG_MEAS_CFG, MEAS_CONTINUOUS_BOTH) != 0) {
        return -1;
    }
    return 0;
}

int dps368_read(const sensor_i2c_t* device, float* pressure_pa, float* temperature_c)
{
    uint8_t raw[6] = { 0 };
    if (read_registers(device, REG_PSR_B2, raw, sizeof(raw)) != 0) {
        return -1;
    }
    const float p = signed_value(((uint32_t)raw[0] << 16U) | ((uint32_t)raw[1] << 8U) | raw[2], 24U) / K_P_16;
    const float t = signed_value(((uint32_t)raw[3] << 16U) | ((uint32_t)raw[4] << 8U) | raw[5], 24U) / K_T_1;
    *temperature_c = g_c.c0 * 0.5F + g_c.c1 * t;
    *pressure_pa = g_c.c00 + p * (g_c.c10 + p * (g_c.c20 + p * g_c.c30)) + t * g_c.c01 + t * p * (g_c.c11 + p * g_c.c21);
    return 0;
}
