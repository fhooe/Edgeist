# FRDM-MCXN947

Edgeist firmware for the NXP FRDM-MCXN947 (MCXN947: two Cortex-M33, core 0 used, 150 MHz,
2 MiB flash, 416 KiB SRAM used, Ethernet with LAN8741A PHY, MCU-Link debug probe with virtual
COM port). Same application and settings as the NUCLEO boards; see [`../README.md`](../README.md).
Sensors (temperature, touch pad) for the sensor application; a camera driver (OV7675 through the
SmartDMA) that is written but not tested on the board yet.

**Status (2026-11-19, on the board; sensors and camera 2026-11-23):**

| Test | Result |
| --- | --- |
| Default application | 150 MHz; inference 1505 us per sample, retraining 6500 us per sample, 1 → 5 of 5 correct; same losses as on the NUCLEO-H563ZI and NUCLEO-F767ZI |
| Checkpoints | commit in about 295 ms (8 sectors of 8 KiB erased); slots A → B → A across resets |
| Reset during a commit (50, 150, 250, 270, 290 ms after its start) | always the previous generation loaded, the next commit succeeds; a half-programmed slot is detected through the flash ECC (`flash ECC errors seen: 1`) instead of faulting |
| `train_compare` (MobileNetV1, fp32) | `compare.py`: PASS; 49 of 64 correct after training on both, largest loss difference 7e-7; 42.3 ms per sample |
| Ethernet | DHCP, address announcement, ping 0.20 ms, UDP echo 0.52 ms, 2 MB TCP echo at 4.0 MB/s (the driver copies frames); node of the clusters of five and six boards (`examples/train_compare/README.md`, section 14). No jumper change was needed for Ethernet on this board (UM12018 Rev. 2.0; the JP13 of NXP's SDK readmes does not exist on it) |
| Sensor application (2026-11-23) | 2 channels: `temperature` of the P3T1755DP (25.3 to 25.8 C on the desk, steps of 0.0625 C) and `touch` of the touch pad (0 counts untouched, 32 with a finger, no noise between scans); reading both 952 us, sampled at 25.0 Hz (150 samples in 5.96 s); the default sensor model (200 inputs) takes windows of 100 samples (4 s), a prediction every 2 s, 350 us per window; `sensor_teach.py` `info`, `record`, `watch` answered over Ethernet |
| Camera (2026-11-23) | **not tested on the board**: the camera's data lines D0-D3 share pins with the Ethernet (see "Camera" below), and the user chose to leave the board unmodified for now. Driver written for NXP's wiring that keeps the Ethernet; it builds, and the camera application links (with a small test model). Run without a camera, the application stops at once with `Camera: no OV7675 on the camera's control bus ...` |
| Default application after these changes (2026-11-23) | the same numbers as the firmware built before them: inference 682 us, training 2687 to 2690 us per sample, 5 of 5 correct, commit 291 to 292 ms, arena peak 47120 bytes (the firmware is 248 bytes larger: the SmartDMA interrupt) |
| An application of one's own (2026-11-26) | the device program of [`examples/own_model`](../../examples/own_model/README.md) as the firmware's application (`EDGEIST_BOARD_APP=custom`), with each of its four models, flashed, run, reset and run again: one inference 8.71 ms (the small convolutional network, 12 x 12 pixels), 3.18 ms (the GRU over 24 steps), 0.30 ms (the regression) and 0.18 ms (the clustering layer); the retraining on the board ends with the losses of the PC to the last digit shown (5.4325 to 0.0810 for the vision model); after the reset the weights come from checkpoint generation 1 and the model is right at once; every line of the console equal to the program on the PC, apart from the times. Afterwards the default firmware again |
| Debugger | On 2026-11-19 and 2026-11-20 the MCU-Link got no SWD answer (no ACK; on 2026-11-19 for a while also WAIT on every access port), also in ISP mode and after replugging; J22 (SWD clock) was closed and J19 open as the manual requires. Cause of the no ACK (found 2026-11-20): after power-on the debug port of the MCXN947 is in JTAG mode and answers SWD only after the SWJ switch sequence (line reset, JTAG-to-SWD, line reset). The raw probe connection of `tools/mcxn_flash.py` sent none, so it worked only while an earlier pyOCD session had left the port in SWD mode. It now sends the sequence and then reads DPIDR first (required by ADIv5 after a line reset): DPIDR 0x6ba02477 |

## Build and flash

```bash
cmake --preset frdm-mcxn947-release
cmake --build --preset frdm-mcxn947-release
~/.local/share/pipx/venvs/pyocd/bin/python boards/frdm-mcxn947/tools/mcxn_flash.py flash build/frdm-mcxn947-release/boards/frdm-mcxn947/edgeist-frdm-mcxn947.elf
```

Needs pyOCD with the pack `NXP.MCXN947_DFP` (`pyocd pack install mcxn947vdf`). Use
`tools/mcxn_flash.py` instead of `pyocd flash`: on this board debug access is closed after a
normal boot until the boot ROM is asked for a debug session through the debug mailbox, and
the pack's reset sequence fails, so plain `pyocd flash` does not program. The script opens the
session, programs without a reset and then pulses nRESET (`reset` and `unlock` do only that).
If firmware faults right after reset and the chip cannot be reached at all: USB off, hold ISP
(SW3), USB on, release, then `flash` again.

Console: MCU-Link virtual COM port, 115200 8N1. RGB LED (active low): green = done, blue = no
network link, red = stopped with an error (blue + red shows as magenta).

## Sensors

`edgeist_sensors.h` (`board/sensors.c`) has two channels, for the sensor application
([`../../examples/sensors/README.md`](../../examples/sensors/README.md)):

| Channel | Sensor | How |
| --- | --- | --- |
| `temperature` (C, typical magnitude 25) | P3T1755DP at 0x48 (on the board, I3C1: SDA P1_16, SCL P1_17) | `board/board_i3c.c`: the I3C1 controller sends legacy I2C messages at 100 kHz (the sensor answers them at its static address until it gets a dynamic one); its newest conversion, register 0, 12 bits, 0.0625 C per step |
| `touch` (counts, typical magnitude 30) | the touch pad (E1, P1_3), TSI0 channel 3 in self-capacitance mode | `board/touch.c`: one scan per sample with the defaults of NXP's TSI driver; the channel is how far the counter is below its untouched baseline (measured at start, then following drift of up to 8 counts by 1/256 per sample). Untouched 1232 counts, a finger takes 22 to 32 off |

```bash
cmake --preset frdm-mcxn947-release -B build/frdm-mcxn947-sensors -DEDGEIST_BOARD_APP=sensors
cmake --build build/frdm-mcxn947-sensors
~/.local/share/pipx/venvs/pyocd/bin/python boards/frdm-mcxn947/tools/mcxn_flash.py flash build/frdm-mcxn947-sensors/boards/frdm-mcxn947/edgeist-frdm-mcxn947.elf
python3 boards/common/tools/sensor_teach.py <address> info     # address: console or net_discover.py
python3 boards/common/tools/sensor_teach.py <address> record --time 10 --out touch.csv
```

The model is the default one of the sensor application (`examples/sensors/model.hex`, 200 inputs):
with 2 channels a window is 100 samples, 4 s at 25 Hz. The SDA line of the sensor has its pull-up
(1 kOhm, R53) at P1_11, which the firmware drives high as a GPIO; with the solder jumper SJ26 on
the camera side P1_11 is also the camera's D7, so the sensor code powers a camera down first (PWDN,
P1_18, high).

## Camera (OV7675 through the SmartDMA, not tested on the board)

`edgeist_camera.h` (`board/camera.c`, `board/dvp.c`) for an OV7675 module (Arducam 0.3 MP, the one
in the box of the PSOC Edge E84 AI Kit; an OV7670 module has the same pins). The MCXN947 has no
camera interface; its SmartDMA, a small processor that reads eight pins in one cycle, runs NXP's
camera firmware (2540 bytes at the start of SRAMX) and stores QVGA RGB565 frames in 16 parts of
15 lines, one interrupt per part. The interrupt places the parts into two frame buffers (2 x
150 KiB from the heap), so a frame is complete when all 16 parts came in order;
`board_camera_frame()` converts the newest one to RGB, cut from the middle and scaled to the
requested size, as on the PSOC Edge E84 AI Kit. The camera is set up by
`boards/common/drivers/ov7675` (QVGA RGB565, XCLK 12.5 MHz from CLKOUT, internal clock 6.25 MHz:
the PCLK of Zephyr's settings for this camera on this board, COM10 0x20 as Zephyr's driver).

**Why not tested**: the camera header J9 is a 2 x 16 header whose pins 5-22 take the 18 pins of the
module (module 3V3/GND at J9 21/22). Its D0-D3 (J9 pins 8, 7, 10, 9) are P1_4-P1_7, the RMII
transmit lines of the Ethernet PHY (TX_CLK through solder jumper SJ27, TXEN/TXD0/TXD1 through the
zero-ohm R160-R162), and its D6/D7 reach P1_10/P1_11 only with SJ16/SJ26 moved from the CAN
transceiver (UM12018 Rev. 2.0, table 24). NXP's standard setup moves SJ16, SJ26 and SJ27, which
turns the Ethernet off. The driver is written for the wiring of NXP's knowledge-base article
"MCX N947: Simultaneous Implementation of Ethernet and Camera Functions" instead, which keeps the
Ethernet; it needs this change on the board (not done):

| Module pin | Signal | Board | MCU pin |
| --- | --- | --- | --- |
| 1, 2 | 3V3, GND | J9 21, 22 | |
| 3 | SCL (SIOC) | test pad TP18 (wire) | P3_7, LP_FLEXCOMM7 P1 (ALT3) |
| 4 | SDA (SIOD) | test pad TP16 (wire) | P3_8, LP_FLEXCOMM7 P0 (ALT3) |
| 5, 6, 7 | VSYNC, HREF, PCLK | J9 17, 18, 15 | P0_4, P0_11, P0_5 (GPIO, INPUTMUX to the SmartDMA) |
| 8 | XCLK | J9 16 | P2_2, CLKOUT (ALT1) |
| 9, 10 | D7, D6 | J9 13, 14 (SJ26, SJ16 moved to the camera side) | P1_11, P1_10 (SmartDMA PIO7, PIO6, ALT7) |
| 11, 12 | D5, D4 | J9 11, 12 | P3_5, P3_4 (PIO5, PIO4) |
| 13, 14 | D3, D2 | J9 19, 20 (in NXP's standard setup the I2C pins) | P3_3, P3_2 (PIO3, PIO2) |
| 15, 16 | D1, D0 | test pads TP31, TP12 (wires) | P3_1, P3_0 (PIO1, PIO0) |
| 17, 18 | RESET, PWDN | J9 5, 6 | P1_19, P1_18 (GPIO) |

The module is then wired with jumper cables, not plugged into J9: J9 pins 7-10 must stay free.
P2_2 reaches J9 pin 16 through the zero-ohm R168 (shared with the unpopulated SD card slot).

**Memory**: the two frame buffers take 300 KiB of the 416 KiB RAM, so the camera application
needs a small model (the MobileNets of `examples/camera` do not fit: neither their 6 MB in the
flash nor their activations). Its frames are 64 x 48 by default (`EDGEIST_BOARD_CAMERA_SIZE`). A link
test with a model of two small convolutions on 3 x 24 x 32 pixels: 72 KiB of static RAM, 230 KiB of
flash. SRAMX (96 KiB, of which the firmware uses 2.5 KiB) could take four of the frames' sixteen
30-line chunks (75 KiB): the interrupt gives the firmware the address of every chunk anyway.

```bash
cmake --preset frdm-mcxn947-release -B build/frdm-mcxn947-camera -DEDGEIST_BOARD_APP=camera \
    -DEDGEIST_BOARD_MODEL=<model.hex> -DEDGEIST_BOARD_TRAINABLE=<model_trainable.hex>
cmake --build build/frdm-mcxn947-camera
```

What is not verified (no camera connected): the part order and buffer switching of NXP's firmware
(taken from Zephyr's `video_mcux_smartdma.c`: the firmware takes the address for the next 30 lines
after the first part's interrupt), the PCLK edge, the frame rate, and the I2C wiring over the test
pads. Without a camera, `board_camera_start()` reports `Camera: no OV7675 on the camera's control
bus ...` and returns -1 (tested).

## What is configured where (no MCUXpresso Config Tools)

| What | Where | Setting |
| --- | --- | --- |
| Clock | `board/board.c` | DCDC and core LDO 1.2 V (overdrive), 3 flash wait states, SRAM at 1.2 V, FRO HF 48 MHz → PLL0 (N 8, M 50, P 1) = 150 MHz main clock |
| SRAM | `board/board.c` (`SystemInitHook`) | clocks of all SRAM banks on before `.data`/`.bss` are written |
| Tick | `board/board.c` | SysTick 1 ms (`board_millis()`; also the time base of the cycle timer) |
| Console | `board/board.c` | LP_FLEXCOMM4 as LPUART, P1_8 RX / P1_9 TX (ALT2), FRO 12 MHz |
| LEDs | `board/board.c` | green P0_27, blue P1_2, red P0_10 (GPIO, active low) |
| Device UID | `board/board.c` | 128-bit UUID from the flash FFR (ROM API: `FLASH_Init`, `FFR_Init`, `FFR_GetUUID`; the same 16 bytes as at 0x01100000), folded into three words for the MAC address: `02:ed:00:00:94:03` on this board, in every firmware |
| Ethernet | `network/ethernetif.c` | ENET0 RMII, ALT9 on P1_4/5/6/7/13/14/15/20/21, 50 MHz reference from the PHY; copy mode, polled; checksums inserted by the MAC |
| PHY | `boards/common/drivers/lan8742` | the LAN8742 driver of the ST boards; the LAN8741A has the same registers |
| Startup | `startup/` | `startup_MCXN947_cm33_core0.S` and `system_MCXN947_cm33_core0.c` of the SDK (built with `__STARTUP_CLEAR_BSS`, `__ATOLLIC__`) |
| Memory | `startup/MCXN947_flash.ld` | stack 16 KiB at 0x20000000 (RAMA), RAM 400 KiB above it; firmware 1920 KiB; checkpoints 128 KiB at 0x001E0000 (flash block 1) |
| Edgeist drivers | `edgeist/board_platform.hpp` | `platform/mcxn`: `McxnFlashDriver`, `CycleTimer` |
| Temperature sensor | `board/board_i3c.c`, `board/sensors.c` | I3C1 (PLL0 / 6 = 25 MHz, 1 MHz slow clock) as I2C controller at 100 kHz: SDA P1_16, SCL P1_17 (ALT10, pull-ups), P1_11 GPIO high (pull-up of SDA through R53) |
| Touch pad | `board/touch.c` | TSI0 channel 3 on P1_3 (analog, ALT0), 12 MHz FRO as TSI clock, self-capacitance with the defaults of NXP's TSI driver, software-triggered scans |
| Camera | `board/camera.c`, `board/dvp.c`, `board/board_lpi2c.c` | see "Camera": SmartDMA with NXP's firmware in SRAMX, INPUTMUX, LP_FLEXCOMM7 as I2C at 100 kHz (12 MHz FRO), CLKOUT = main clock / 12 on P2_2 |

## What the bring-up found (all fixed)

1. **Stack in an unclocked SRAM bank.** With the stack at the top of the RAM (0x20068000, bank
   RAMH) the first push of the startup code, before `SystemInitHook()` turns the bank clocks on,
   ended in a bus fault (CFSR 0x9200, BFAR 0x20067FF8) and the chip became unreachable. The
   stack now lives in RAMA at the start of the RAM.
2. **ROM `FLASH_Program()` takes only 128-byte pages.** Writes that do not start on a page
   boundary return `kStatus_FLASH_AlignmentError` (status 101); CheckpointManager writes 16-byte
   phrases. The driver programs phrases with the FMU command directly (from RAM, interrupts off).
3. **ECC errors are bus faults, also inside the ROM.** After a reset during a commit, reading
   the half-programmed slot faulted, in the ROM's `FLASH_Read()` as well (PC in ROM, BFAR in the
   slot). The driver switches the bus fault off for the copy (SYSCON NVM_CTRL
   DIS_MBECC_ERR_DATA) and checks the FMU's DFDIF flag instead.
4. **Debug access** (see "Build and flash").
5. **The MAC address changed with the firmware** (found 2026-11-23). `board_unique_id()` called
   `FFR_GetUUID()` after `FLASH_Init()` alone. That leaves the FFR fields of the flash config at 0,
   and the ROM (bootloader K3.2.0, flash driver F1.2.0) then returns the first 16 bytes of the
   flash, which hold the vector table of the running firmware, and still reports
   `kStatus_Success`. So the MAC address followed the address of `HardFault_Handler`:
   `02:ed:00:00:94:01` with the default firmware, `02:ed:00:00:94:02` with a `train_compare` node,
   and another one after each rebuild that moved the handler. `FFR_Init()` now comes in between,
   and every status is checked (on an error the UID is 0 and the console says so). Tested on the
   board: the default, sensor and `train_compare` node firmware all announce `02:ed:00:00:94:03`.

## Third-party code

| Component | Location | Licence |
| --- | --- | --- |
| MCUXpresso SDK device files for the MCXN947: headers, `fsl_clock`, `fsl_reset`, ROM flash API, startup, system (github.com/nxp-mcuxpresso/mcux-devices-mcx, branch release/26.09.00, commit `7c0e68e`) | `drivers/MCXN947`, `startup/` | BSD-3-Clause, `drivers/MCXN947/LICENSE` |
| MCUXpresso SDK drivers: common, gpio, port, lpflexcomm/lpuart, mcx_spc, mcx_enet (github.com/nxp-mcuxpresso/mcuxsdk-core, release/26.09.00, commit `c6f4223`) | `drivers/mcuxsdk` | BSD-3-Clause, `drivers/mcuxsdk/COPYING-BSD-3` |
| NXP's SmartDMA firmware for the MCXN: `fsl_smartdma_fw.c` (camera and display programs) and `fsl_smartdma_fw.h` (github.com/nxp-mcuxpresso/mcuxsdk-core, drivers/smartdma/mcxn, commit `c6f4223`; downloaded 2026-11-23). Unchanged; `board/stand-in/fsl_smartdma.h` (ours) stands in for the SDK's driver header it includes | `drivers/mcuxsdk/smartdma` | BSD-3-Clause (SPDX header of both files), `drivers/mcuxsdk/COPYING-BSD-3` |
| CMSIS core headers (same copy as the NUCLEO boards) | `drivers/CMSIS/Include` | Apache-2.0, `drivers/CMSIS/LICENSE.txt` |
| LAN8742 PHY driver (STMicroelectronics) | `../common/drivers/lan8742` | file headers |
