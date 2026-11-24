/* OmniVision OV7675 (VGA, 0.3 MP) on its control bus (SCCB: an I2C device at 0x21): reset,
 * identification and the settings for RGB565 frames on its parallel (DVP) interface. Hardware
 * abstraction, no Edgeist code; any board with a DVP capture can use it.
 *
 * The camera answers only while its clock (XCLK) runs. A read is two transfers, the register
 * address and then the value, each ended by a stop: SCCB has no repeated start. */
#ifndef OV7675_H
#define OV7675_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OV7675_ADDRESS 0x21U
#define OV7675_PRODUCT_ID 0x7673U /* PID (0x76), VER (0x73) */

typedef enum {
    OV7675_QVGA = 0, /* 320 x 240 */
    OV7675_VGA = 1, /* 640 x 480 */
} ov7675_size_t;

/* The product ID (PID << 8 | VER) into *id: 0, or -1 if the camera does not answer. */
int ov7675_identify(const sensor_i2c_t* device, uint16_t* id);

/* Resets the camera and sets it up: RGB565 (two bytes per pixel, the first with red and the upper
 * green bits), `size`, PCLK only while a line's pixels come out (it stands still in the horizontal
 * blanking, so every PCLK edge is one byte), HREF high during a line's pixels and VSYNC a high pulse
 * before each frame (their defaults), the internal clock XCLK x 4 / (clock_divider + 1). 0, or -1 if
 * the camera does not answer or is no OV7675. */
int ov7675_init(const sensor_i2c_t* device, ov7675_size_t size, unsigned clock_divider, void (*delay_us)(uint32_t));

/* After ov7675_init(): bit 4 of COM10 set (`reverse` 1, what ov7675_init() writes: COM10 0x30, as in
 * Infineon's driver) or clear (0: COM10 0x20, PCLK still only during a line's pixels). Bit 4 is
 * "PCLK reverse" in the OV7670's register list (data change on the rising edge of PCLK), "reverse
 * HREF" in Infineon's driver; Zephyr's ov767x driver keeps it clear for the OV7670 and the OV7675,
 * and NXP's SmartDMA camera firmware captures with that on the FRDM-MCXN947. 0, or -1 if the camera
 * does not answer. */
int ov7675_set_pclk_reverse(const sensor_i2c_t* device, int reverse);

#ifdef __cplusplus
}
#endif

#endif /* OV7675_H */
