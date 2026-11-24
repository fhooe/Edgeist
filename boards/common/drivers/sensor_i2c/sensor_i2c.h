/* One device on an I2C bus, as the drivers of boards/common/drivers see it (the sensors, the
 * SSD1306 display): three transfers that the board implements with its I2C driver (ESP-IDF's
 * i2c_master on the ESP32 boards, the I2C driver of the ESP8266 RTOS SDK on the ESP8266). The
 * drivers know the protocol of their chip, nothing about the bus underneath, so a board with
 * another I2C driver uses them unchanged. A driver that only writes leaves the other two unused.
 * Hardware abstraction, no Edgeist code. */
#ifndef SENSOR_I2C_H
#define SENSOR_I2C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* Writes `size` bytes. 0, or -1 if the device does not acknowledge or the bus fails. */
    int (*write)(void* context, const uint8_t* data, size_t size);
    /* Writes `write_size` bytes, then reads `read_size` bytes after a repeated start. */
    int (*write_read)(void* context, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size);
    /* Reads `size` bytes. */
    int (*read)(void* context, uint8_t* data, size_t size);
    void* context; /* the board's handle of the device */
} sensor_i2c_t;

#ifdef __cplusplus
}
#endif

#endif /* SENSOR_I2C_H */
