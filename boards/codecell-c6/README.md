# Microbots CodeCell C6

The second ESP-IDF board and the first with a RISC-V core: one core at 160 MHz without FPU,
WLAN 6, a USB-C connector on the chip's own USB-Serial/JTAG unit. It runs the same Edgeist
application, network layer and transport as the SparkFun Thing Plus ESP32
([`../esp32-thing-plus/README.md`](../esp32-thing-plus/README.md)) and joins clusters with it, with
PCs and with the Ethernet boards ([`doc/networking.md`](../../doc/networking.md)).

| | |
| --- | --- |
| Chip | ESP32-C6FH8 (revision 0.2): one RISC-V core (RV32IMAC) at 160 MHz, **no FPU**, a low-power core, 512 KiB SRAM, 8 MiB flash in the package |
| Radio | WLAN 802.11ax (WLAN 6), 2.4 GHz; Bluetooth LE 5; IEEE 802.15.4 (Thread, Zigbee) |
| USB | USB-C to the USB-Serial/JTAG unit of the chip: console and flash download on `/dev/ttyACM0` (`303a:1001`), no driver needed |
| LED | one addressable RGB LED (WS2812 protocol) on GPIO 19, powered through GPIO 20: red = error, blue = no network, green = done |
| Sensors | motion BNO085 (I2C 0x4A: accelerometer, gyroscope), light and proximity VCNL4040 (I2C 0x60) on SDA GPIO 8 / SCL GPIO 9, behind a regulator on GPIO 18: 8 channels for the sensor application ([`examples/sensors/README.md`](../../examples/sensors/README.md)); the other applications leave them off |
| Other pins | GPIO 0 USB power present, GPIO 4 battery voltage (half, ADC); GPIO 1, 2, 3, 21, 22, 23 free |
| Toolchain | ESP-IDF v6.1.1 with its `riscv32-esp-elf-gcc` 15.2 |

The pins come from Microbots' CodeCell library (`src/CodeCell.h`, `src/CodeCell.cpp` on GitHub).

## Layout

As every `boards/<name>`, and as the Thing Plus ESP32: hardware here, the rest shared.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the ESP-IDF project (two components, sdkconfig in the build directory) | no |
| `sdkconfig.defaults`, `partitions.csv` | ESP-IDF settings (ESP32-C6, 160 MHz, console on USB-Serial/JTAG, task watchdog, sockets) and the flash layout with the `edgeist` checkpoint partition | no |
| `board/` | component `board`: `board.c` (LED and its power, name), `sensors.c` (`edgeist_sensors.h`: sensor power, I2C bus, channels), `board_pins.h`; with `boards/common/drivers/espidf_board` (clock, ID, storage partition, status lines), `ws2812_rmt` (the LED), `bno085` and `vcnl4040` (the sensors) | no |
| `network/network.c` | `edgeist_netif_espidf.h`: WLAN station, no Ethernet, transmit power at most 13 dBm (see "Brownout") | no |
| `edgeist/board_platform.hpp` | `platform/esp32`, which serves the RISC-V chip as it serves the Xtensa ESP32 | only the selection |
| `main/CMakeLists.txt` | `edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake` | the shared firmware |
| `tools/idf.sh`, `tools/console.py` | wrappers of `boards/common/tools/esp_idf.sh` and `esp_console.py` with this board's name and port | no |

## Setup (once)

ESP-IDF v6.1.1 as for the Thing Plus, and its RISC-V compiler (394 MB):

```bash
~/.espressif/python_env/idf6.1_py3.13_env/bin/python ~/esp/esp-idf-v6.1.1/tools/idf_tools.py install riscv32-esp-elf
```

`install.sh esp32c6` does the same plus the RISC-V debugger (43 MB); without the debugger,
ESP-IDF's `export.sh` leaves the compiler off the `PATH`, and `tools/idf.sh` adds it. The WLAN
comes from `boards/common/wlan_credentials.cmake` (shared by all ESP-IDF boards; copy
`boards/common/wlan_credentials.cmake.example`), or from this board's own
`boards/codecell-c6/wlan_credentials.cmake`.

## Build, flash, console

```bash
boards/codecell-c6/tools/idf.sh build                     # build/codecell-c6
boards/codecell-c6/tools/idf.sh -p /dev/ttyACM0 flash      # esptool over USB-Serial/JTAG
boards/codecell-c6/tools/console.py --reset --until "Network: address"
```

The settings are those of every board (`-D EDGEIST_BOARD_...` to `idf.sh`; `EDGEIST_ESP_BUILD_DIR`
for another build directory). The console resets the chip through the USB-Serial/JTAG unit (RTS,
as esptool does); the chip starts its firmware and the port stays.

```text
Board: CODECELL-C6, started after reset over USB
Network: WLAN started, joining "<SSID>"
Network: WLAN transmit power limited to 13 dBm (board supply)
Edgeist 2.1.0 on CODECELL-C6, node 0 of 1, training enabled, core clock 160000000 Hz
Weights: loaded from slot B, checkpoint generation 2 (flash ECC errors seen: 0)
Inference before training: 5 of 5 correct, mean loss 2.283, 5395 us per sample (worst 5714 us)
Training epoch 1 of 3: mean loss 2.283, 18124 us per sample
...
Checkpoint: generation 3 committed to slot A in 141 ms
Edgeist: done
Heap: 187140 bytes free, at least 180004 free since start, largest block 163840 bytes
Network: WLAN joined "<SSID>", channel 11
Network: address 192.168.178.96 on wlan0 (dhcp, wlan)
```

## One core

The application task and the network share the one core: the WLAN driver and the network stack
have the higher priorities and preempt the application, so the board answers on the network while
it trains. The idle task runs only when the application waits; the task watchdog therefore does not
watch it (`CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU0=n`), otherwise it would complain during every
training run. `app_main()` puts the application on core 0 on a chip with one core.

## Brownout

At full WLAN transmit power (about 20 dBm) the current peaks of the radio pulled the board's supply
down on the laptop's USB port: once the brownout detector reset the chip during the first attempt
to join the WLAN (`E BOD: Brownout detector was triggered`), once the firmware crashed right after
its run in ESP-IDF's heap walk, on a heap block whose size had been corrupted (`Load access fault`,
`tlsf_walk_pool`). With the transmit power limited to 13 dBm (`board_wlan_max_tx_power_dbm()` in
`network/network.c`) 14 starts in a row joined the WLAN without either (before: one brownout and one
crash in eight starts). Every ESP-IDF firmware
prints why the chip started (`Board: CODECELL-C6, started after ...`), so a brownout shows. A LiPo
battery on the board, a shorter cable or a powered USB hub should allow more power; then raise the
limit or return 0.

## Memory and speed

* **SRAM:** 244 of 452 KiB taken by code and static data (arena 64 KiB, the SRAM copy of the
  trainable image), 187 KiB of heap left after the WLAN started. The ESP32-C6 has no 176-KiB
  static segment as the ESP32 has: a larger arena or model fits.
* **Flash** (`partitions.csv`, 8 MiB): application 3 MiB, checkpoint partition `edgeist` 1 MiB at
  0x310000, 4 MiB free. `python -m esptool --port /dev/ttyACM0 erase-region 0x310000 0x100000`
  erases the checkpoints.
* **No FPU:** every float operation is a call into libgcc (`__mulsf3`, `__addsf3`), as on the
  MCBSTM32F200. Inference of the default model 5.4 ms, training 18.1 ms per sample: slower than the
  ESP32 (4.2 and 11.3 ms) and faster than the MCBSTM32F200 (6.1 and 22.8 ms). The RISC-V compiler
  reads the floats of the runtime without the `memcpy` calls that slow the Xtensa ESP32 down.
* **Checkpoint commit** 68 to 141 ms (ESP32: 400 ms).

## Tested on 2026-11-20

Over its USB connection and the WLAN of the home router (2.4 GHz, WPA2, channel 11), with the laptop
in the same WLAN:

* **Stand-alone:** model check, inference, training, A/B checkpoints across resets (generations 1 to
  6); 14 starts with the limited transmit power without a brownout or crash.
* **WLAN:** DHCP address, announcement (`link=wlan rssi=-43`), ping 20 of 20, `net_echo.py`: UDP
  100 of 100 (21 ms per round trip), TCP 256 KiB echoed at 277 KiB/s; status lines from the laptop
  (broadcast and direct) printed as `Status: ...`.
* **Cluster with the PC, C6 as worker:** the 784-32-10 MLP, nodes 0 and 2 on the PC, node 1 on the
  C6 with layers [1, 3): 5 epochs, checkpoint generation 1 on all three nodes, and the coordinator's
  repetition in one process gives **identical** inference outputs (100 values), training losses (25)
  and parameters (101800 bytes). libgcc's software floating point rounds as IEEE 754 requires, as
  the PC's SSE does.
* **Cluster with the PC, C6 as coordinator:** the default model and the embedded samples, the
  `Softmax` on the PC: losses 2.303, 2.299, 2.296 and 2.293 after training, 1 then 5 of 5 correct,
  as computed by the PC alone; checkpoint on both nodes in 0.95 s.

* **Sensors as a data source** (`EDGEIST_BOARD_APP=sensors`, [`examples/sensors/README.md`](../../examples/sensors/README.md)):
  both sensors found, all 8 channels read in 1.0 ms at 25.0 Hz, plausible values (gravity on z,
  rotation 0, room light 25.7 lux); a window through the model in 3.5 ms; a class taught over the
  network from the live data, saved, and loaded again after a reset.
* **The gesture showcase** ([`examples/gestures/README.md`](../../examples/gestures/README.md),
  2026-11-24, in the WLAN of the lab bridge): the sensor application with the statistics of a
  window as model input, three named classes and rehearsal. A window through its model in 0.9 to
  1.0 ms; a class taught for 8 s, saved and loaded after a reset; its status lines
  (`Sensoren: Kippen 82 %`) arrive in the network. The movements themselves were not done by a
  hand that day.

Not tested: a cluster with the Thing Plus ESP32 or the Ethernet boards (not connected), Bluetooth
and 802.15.4.

## Sensors

```bash
EDGEIST_ESP_BUILD_DIR=$PWD/build/codecell-c6-sensors boards/codecell-c6/tools/idf.sh -D EDGEIST_BOARD_APP=sensors -p /dev/ttyACM0 flash
python3 boards/common/tools/sensor_teach.py 192.168.178.96 watch --time 10
python3 examples/gestures/prepare.py c6      # or: the firmware of the gesture showcase, built and flashed
```

`board_sensors_start()` (`board/sensors.c`) switches the sensors' regulator on (GPIO 18), sets up
the I2C bus with ESP-IDF's i2c_master driver (400 kHz, clock stretching allowed: the BNO085 holds the
clock) and starts the sensors that answer: the BNO085 with accelerometer and calibrated gyroscope
at twice the sample rate, the VCNL4040 with ambient light (80 ms) and proximity. Channels:
`accel_x/y/z` (m/s², gravity included), `gyro_x/y/z` (rad/s), `light` (lux), `proximity` (counts).
The drivers in `boards/common/drivers` know only their chip and an I2C device of three functions
(`sensor_i2c.h`), so other boards can use them.

## Cluster node

As on the Thing Plus (its README has the full example):

```bash
EDGEIST_ESP_BUILD_DIR=$PWD/build/codecell-c6-node1 boards/codecell-c6/tools/idf.sh \
    -D EDGEIST_BOARD_MODEL=$PWD/build/c6_wlan_cluster/mlp.hex \
    -D EDGEIST_BOARD_TRAINABLE=$PWD/build/c6_wlan_cluster/mlp_trainable.hex \
    -D "EDGEIST_BOARD_PEERS=192.168.178.23:47000;192.168.178.96:47000;192.168.178.23:47002" \
    -D EDGEIST_BOARD_NODE_INDEX=1 -D "EDGEIST_BOARD_SPLIT=1;3" -D EDGEIST_BOARD_LEARNING_RATE=0.05 \
    -D EDGEIST_BOARD_ARENA_BYTES=16384 -D EDGEIST_BOARD_GATEWAY=192.168.178.1 -p /dev/ttyACM0 flash
```
