/* Pins of the Microbots CodeCell C6 (Microbots' CodeCell library, src/CodeCell.h and .cpp). */
#ifndef BOARD_PINS_H
#define BOARD_PINS_H

#include "driver/gpio.h"

#define RGB_LED_GPIO GPIO_NUM_19 /* data of the addressable RGB LED */
#define RGB_POWER_GPIO GPIO_NUM_20 /* transistor that powers it, high: on */
#define SENSOR_POWER_GPIO GPIO_NUM_18 /* enable of the sensors' regulator, high: on */
#define SENSOR_SDA_GPIO GPIO_NUM_8 /* I2C of the VCNL4040 (0x60) and the BNO085 (0x4A) */
#define SENSOR_SCL_GPIO GPIO_NUM_9

#endif /* BOARD_PINS_H */
