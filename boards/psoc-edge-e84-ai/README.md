# PSOC Edge E84 AI Kit (KIT_PSE84_AI)

Edgeist firmware for Infineon's PSOC Edge E84 AI Kit: PSE846GPS2DBZC4A with a Cortex-M55 (Helium,
400 MHz; the Ethos-U55 NPU is not used) and a Cortex-M33 (200 MHz, TrustZone), 5 MiB SoCMEM,
16 MiB Octal xSPI HYPERRAM, 64 MiB QSPI NOR flash (S25HS512T), WLAN and Bluetooth module Murata 2FY (CYW55513), the kit's
sensors (motion, magnetic field, pressure, humidity, two digital microphones, 60 GHz radar), the
OV7675 camera module of its box for the DVP camera connector, and a KitProg3 with USB-UART. Same application and settings as the other boards; see
[`../README.md`](../README.md).

Edgeist runs non-secure on the Cortex-M55, from the SoCMEM. The chip's boot firmware starts the
**starter** first (`starter/`, secure, on the Cortex-M33): it sets the clocks, hands memories,
peripherals and pins to the non-secure side and starts the Cortex-M55. The network is the WLAN,
through the shared lwIP layer of the Ethernet boards (`network/`). The **HyperRAM** is tested at
every start and extends the heap when the SoCMEM is full (see "The HyperRAM" below): the camera
application keeps the 4.1 MB trainable copy of its MobileNetV3-Small and its 6.3 MB arena there.
**NNLite**, the small neural processing unit of the chip, can compute the int8 `Linear` and
`Conv2d` layers of an inference (see "NNLite" below); it is off unless an application asks for it.

```bash
python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py   # once after cloning, see "Third-party code"
cmake --preset psoc-edge-e84-ai-release
cmake --build --preset psoc-edge-e84-ai-release
boards/psoc-edge-e84-ai/tools/flash.sh \
    build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/starter/edgeist-psoc-edge-starter.hex \
    build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/edgeist-psoc-edge-e84-ai.hex
```

`flash.sh` uses OpenOCD of Infineon's ModusToolbox Programming Tools (`MTB_PROGTOOLS`, default
`/opt/Tools/ModusToolboxProgtools-1.9`) over the KitProg3 (the USB-C connector of the KitProg3,
not the one of the chip). The console is the KitProg3's UART, 115200 8N1 (`/dev/ttyACM0`). The
starter needs flashing only when it changed; the firmware alone is the second file. The camera
firmware (MobileNet in flash, 10.8 MB) takes about 90 s to flash.

The WLAN is the one of `boards/common/wlan_credentials.cmake` (see
[`../README.md`](../README.md), "Network"). LEDs: the RGB LED, green = done, blue = no network
link, red = error; LED1 shows that the starter ran.

**Status (2026-11-22; HyperRAM and camera application with the full model 2026-11-23; NNLite 2026-11-24; on a KIT_PSE84_AI):**

| Test | Result |
| --- | --- |
| Default application | Cortex-M55 at 400 MHz (from the kit's 24 MHz oscillator): inference 315 us per sample, retraining 1240 us per sample, 5 of 5 correct |
| HyperRAM (16 MiB, SMIF1) | memory clock 200 MHz; every word tested at every start (its own address, then the inverse) in 0.83 s; 80 MB/s write, 81 MB/s read (sequential 32-bit accesses of the Cortex-M55 through its cache); all 16 read delays read correctly; with it the default application as before (inference 310 us, retraining 1236 us per sample, commit 1.08 s) |
| Checkpoints (QSPI NOR flash) | commit in 1.0 to 1.2 s (sectors of 256 KiB); slots A → B → A across resets |
| Reset during a commit (100, 400 and 700 ms after its start) | the previous generation is loaded, the next commit succeeds |
| `train_compare` (MobileNetV1, fp32) | `compare.py`: PASS, 17.3 ms per sample; 49 of 64 correct after training, as on the PC |
| `train_compare` (MobileNetV1, int8) | `compare.py`: PASS, 19.4 ms per sample; 50 of 64 correct after training, as on the PC |
| NNLite (inference of the int8 MobileNetV1 of `train_compare`) | 8.0 ms per sample with the NPU, 19.2 ms in software; all 12 `Linear` and `Conv2d` layers in the NPU; per layer on the same input 0.11 % of the output elements differ from the software, each by one quantisation step; the same class for 64 of 64 samples; 6000 random layers computed exactly as the model of the NPU's arithmetic (see "NNLite") |
| WLAN (CYW55513, 2.4 GHz) | radio up in 1.4 s; join 3.5 s, after a reset of the board about 10 s (see below); DHCP, address announcement with RSSI, ping, UDP echo 10 to 12 ms, TCP echo 370 to 480 KiB/s |
| Sensor application | 16 channels at 25 Hz (reading them takes up to 8 ms of the 40 ms); a class taught over the network in 10 s, saved, loaded again after a reset, `forget` back to the factory weights; one window through the model 250 us |
| Cluster node over WLAN | node 1 of three with the PC (784-32-10 MLP, layers [1, 3)): checkpoint generation 1 on all nodes, the PC's single-process check identical (inference outputs, losses, parameters), 25 training samples in 0.67 s |
| Camera application, DVP camera (OV7675) | driver written (`board/dvp.c`, `board/camera.c`, `../common/drivers/ov7675`), builds; **capture not tested yet**: on 2026-11-22 and 2026-11-23 no module was plugged in ("no OV7675 at the camera connector"), and the firmware went on to the USB camera |
| Camera application, USB camera | builds and starts; **the camera does not enumerate yet**: it is detected and negotiates high speed, but does not answer its first control transfers (see below) |
| Camera application, full MobileNetV3-Small (test pattern, `EDGEIST_BOARD_CAMERA_TEST_PATTERN`) | the classifier of 1000 classes trainable: trainable copy (4.1 MB) and arena (6.3 MB) in the HyperRAM: 7.8 s per frame, also with frames of 640 x 480 (`EDGEIST_BOARD_CAMERA_SIZE=640x480`, 921,600 bytes per RGB frame); `teach3` (3 classes, arena 2.2 MB in the SoCMEM): 4.4 s per frame (the frozen weights come from the QSPI flash in both). Trained over the network (WLAN of a phone's hotspot): `sensor_teach.py <ip> label 0` taught class 0 in 2 micro batches in 110 s, `save` committed the 4.1 MB image as generation 1 in 34.0 s, after a reset the application loaded it again. Probabilities and losses on the console and in the replies (`pred 446:binder=0.125 ...`, `loss=11.327 frames=5 updates=1`) |
| Analog microphones | not supported yet (see below) |

## Applications

* `default`: as on every board (inference, retraining, checkpoint).
* `train_compare`: `-DEDGEIST_BOARD_APP=train_compare -DEDGEIST_BOARD_CASE_DIR=<case>`
  ([`../../examples/train_compare/README.md`](../../examples/train_compare/README.md)). With
  `-DEDGEIST_BOARD_NNLITE_COMPARE=ON` and an int8 case the firmware compares the software kernels
  with NNLite instead of training (see "NNLite").
* `sensors` (`-DEDGEIST_BOARD_APP=sensors`): the kit's sensors as data source
  ([`../../examples/sensors/README.md`](../../examples/sensors/README.md)); the default model is
  the one of `examples/sensors/psoc_edge_e84_ai` (16 channels x 25 samples, 3 classes).
* `camera` (`-DEDGEIST_BOARD_APP=camera`): frames of the OV7675 at the camera connector (320 x 240,
  RGB565), or of a USB camera (320 x 240, YUY2) when no OV7675 answers; the default model is the
  one of every board, `build/camera/mobilenet_v3_small` of `examples/camera/make_models.py`: its
  trainable image, the classifier of 1000 classes (4.1 MB), and the arena (6.3 MB: activations
  and the classifier's gradients) do not fit into the SoCMEM and go to the HyperRAM.
  `build/camera/mobilenet_v3_small_teach3` (3 classes, arena 2.2 MB) still fits into the SoCMEM
  and is faster (see the status table). With `-DEDGEIST_BOARD_CAMERA_TEST_PATTERN=ON` a kit with
  neither camera gets a moving test pattern instead (colour bars, 5 frames per second), so that the
  application can be tested without a camera.

## The sensors

`board/sensors.c` lists the channels of every sensor that answers; the drivers are in
`boards/common/drivers` (hardware only, usable by other boards):

| Sensor | Bus | Channels |
| --- | --- | --- |
| Bosch BMI270 (0x68) | I2C, SCB0 on P8.0/P8.1 (1.8 V, 400 kHz) | `accel_x/y/z` (m/s², 100 Hz, ±8 g), `gyro_x/y/z` (rad/s, 200 Hz, ±2000 °/s) |
| Bosch BMM350 (0x15) | the I3C bus P3.0/P3.1, as an I2C device; a software master (the pins have no SCB) | `mag_x/y/z` (µT) |
| Infineon DPS368 (0x77) | I2C (SCB0) | `pressure` (hPa, 8 per second, 16-fold oversampling) |
| Sensirion SHT4x (0x44) | I2C (SCB0) | `temperature` (°C), `humidity` (%) |
| two PDM microphones | PDM receivers 2 and 3 on P8.5 (clock) / P8.6 (data) | `sound_1`, `sound_2`: level of each since the last sample (dBFS, 16.3 kHz) |
| Infineon BGT60TR13C radar | SPI, SCB3 on P21.4 to P21.7, reset P20.7 | `radar_distance` (m): the strongest reflection; `radar_motion` (dB): the change of the range profile since the last frame |

Also on the sensor bus: an audio codec (TI TLV320AIC3xxx family, 0x18), not used. Measured on
the desk: gravity 9.89 m/s², rotation 0 ± 0.01 rad/s, pressure 910.4 hPa (±0.4 Pa), three
temperatures within 3 °C of each other (47 to 50 °C next to the warm chip), sound −52 dBFS in a
quiet room, radar 2.19 m to the nearest wall. The magnetic field reads about 245 µT, five times
the earth's field: probably a magnet near the sensor on the kit (not calibrated; turning the
board shows whether it rotates with it).

The sensor application ([`examples/sensors/README.md`](../../examples/sensors/README.md)) turns the
channels into the inputs of a model; [`examples/gestures`](../../examples/gestures/README.md) is a
showcase with it (`prepare.py psoc`: the statistics of the 16 channels as 32 inputs, three classes
taught one after the other; on the kit, reading all channels takes 8.0 ms and 8 s of teaching bring
the loss of a class from 1.61 to 0.05).

The radar's register list is computed in `board/radar.c` from the chirp (61.02 to 61.48 GHz,
128 samples at 2.35 MHz, 16 chirps per frame, one frame per sample) with the formulas of
Infineon's Arduino library for the chip (MIT); the settings of the analog front end that no
public document describes are the constants of Infineon's "presence" configuration of this kit.

## The cameras

`board/camera.c` implements `edgeist_camera.h` with two cameras. It first asks for an OV7675 on
the control bus of the camera connector. If one answers, the firmware uses it; otherwise it
waits for a USB camera at the USB-C port.

**OV7675 at the camera connector (DVP).** The kit comes with this module (Arducam's 0.3 MP
OV7675 with a 20-pin DVP connector). The chip has no camera interface, so the capture is built
from general parts, as in the kit's BSP and Infineon's `camera-dvp-ov7675` library:

| Signal | Pin | Use |
| --- | --- | --- |
| D0 to D7 | P16.0 to P16.7 | one byte of a pixel, read from the input register of port 16 |
| PCLK | P11.1 | a trigger input: each pulse makes DataWire 0 (channel 0) copy one byte into the frame |
| HREF | P17.3 | falling edge, the end of a line: its interrupt arms the DMA for the next line |
| VSYNC | P17.2 | falling edge, before a frame: its interrupt closes the frame and swaps the two buffers |
| XCLK | P17.4 | 12.03 MHz from counter 4 of TCPWM0 |
| RESET, PWDN | P17.5, P17.7 | outputs |
| SCL, SDA | P17.0, P17.1 | SCB5 at 100 kHz (`BOARD_I2C_CAMERA`), the camera at 0x21 |

The camera sends QVGA (320 x 240) RGB565, and PCLK runs only during the pixels, so every pulse is
one byte. The register values are those of Infineon's driver (Apache-2.0): CLKRC 4, about 5
frames per second. The picture is not mirrored. `board_camera_frame()` converts the newest frame
to RGB, cut to the requested aspect ratio and scaled. At start the console names the camera and
the measured frame rate. If no frame comes, the console shows how many frames began and how many
lines the last one had, and the DMA status. Not tested yet: no module was connected on
2026-11-22. Two points are open: whether DataWire 0 reaches the SoCMEM with the bus master
settings the boot firmware gave it (see below), and the byte order of RGB565 (red first is
assumed).

**USB camera (UVC).** `usb/camera_uvc.c` on emUSB-Host; it does not enumerate yet (see below).

## Clock, memory, protection (no ModusToolbox configurator)

| Where | What |
| --- | --- |
| `starter/clocks.c` | clock path 0 from the kit's 24 MHz oscillator (EXT_CLK, P7.4) through DPLL_LP0 to 400 MHz (the internal oscillator is not accurate enough for USB high speed): CLK_HF0 200 MHz (Cortex-M33), CLK_HF1 400 MHz (Cortex-M55), CLK_HF3 100 MHz (QSPI), CLK_HF5 200 MHz (SDHC), CLK_HF7 50 MHz (PDM), CLK_HF8 24 MHz straight from the oscillator through path 4 (USB PHY), CLK_HF10 100 MHz (peripherals) and the other roots |
| `starter/protection.c` | MPCs: QSPI from the firmware slot on, the SoCMEM and the HyperRAM (SMIF1, clocked and enabled for it) non-secure for PC 2, 5, 6, 7; SMIF1's own pads non-secure; PPCs: every region non-secure except those that guard the chip's security (the registers of NNLite among the open ones); SAU; the DMA bus masters of the Cortex-M55's side (USB, SDHC, AXI DMA) non-secure with PC 6; the two bus masters of NNLite checked (the boot firmware leaves them in PC 5) |
| `starter/main.c` | power domain and SoCMEM on, start of the Cortex-M55, the handoff record (version, clock, chip ID, whether the HyperRAM is open, whether NNLite is handed over) at the end of the SoCMEM |
| `startup/` | the Cortex-M55's linker script (code and data copied to the SoCMEM, stack in the DTCM, assets in the QSPI flash, `.hyperram` and the heap's second region in the HyperRAM), reset handler (caches, FPU, Helium), SystemInit, newlib stubs (the heap over SoCMEM and HyperRAM) |
| `board/` | console (SCB2), LEDs, the HyperRAM (`hyperram.c`), QSPI flash driver (checkpoints), FreeRTOS, I2C buses, sensors, microphones, radar, the camera connector (`dvp.c`) and the choice of camera (`camera.c`) |
| `network/` | WLAN: Infineon's WHD 5.3.1 on a HAL of its own (`wlan_hal.c`: SDIO through the PDL's SD host driver, 4 bits, 25 MHz; the host-wake line) and the lwIP interface (`wlan.c`) |
| `usb/` | USB host (emUSB-Host) and the USB camera (UVC) |

Memory: QSPI flash 0x60100000 starter, 0x60400000 firmware (44 MiB), 0x63000000 checkpoints
(16 MiB); SoCMEM 0x26000000 code, data, heap (5 MiB minus 4 KiB for the handoff record); DTCM
the stack of the main task (64 KiB) and the vector table; HyperRAM 0x64000000 (16 MiB): buffers
placed in `.hyperram` (none so far), the rest the heap's second region.

## The HyperRAM

The kit's 128-Mbit Octal xSPI HYPERRAM sits on SMIF1, slave select 2: chip select P0.1, DQ0 to
DQ7 P4.0 to P4.7 (pads of SMIF1 itself), clock and RWDS on SMIF1's own pads; RESET# (P0.0) is not
driven. The BSP's design names the pins but configures no memory for SMIF1; `board/hyperram.c`
sets it up by hand on the PDL's SMIF driver with the commands Infineon's QSPI Configurator gives
the S70KS1283 (Octal xSPI HYPERRAM, 128 Mbit) on the PSOC Edge E84 Evaluation Kit, which has it at
the same place: 8D-8D-8D, read EEh, write DEh, 4 address bytes, 15 cycles of latency, memory-mapped
at 0x64000000. The memory runs at 200 MHz (CLK_HF4 400 MHz / 2; at 100 MHz if it failed the test
at 200 MHz).

At every start `board_init()` sets SMIF1 and the memory up, lets every setting of the read delay
line read a test pattern (on the kit all 16 do; the middle one is kept), writes every word of the
16 MiB with its own address and reads it back, then the same with the inverse, and measures the
throughput on the way (0.83 s):

```text
HyperRAM: 16 MiB on SMIF1, memory clock 200 MHz, read delay 7 (delays that read correctly: 0xffff); test of every word passed in 828 ms: write 80 MB/s, read 81 MB/s; 16384 KiB of heap there
```

Only then does the heap go on in the HyperRAM: newlib-nano's malloc gets its memory from
`_sbrk()` (`startup/syscalls.c`), which serves a request from the rest of the SoCMEM while it
fits there and from the HyperRAM otherwise. Large buffers that no longer fit beside the rest end up
in the HyperRAM, everything else stays in the faster SoCMEM, and a firmware that never fills the
SoCMEM (the default application) uses the heap as before. If the test fails, or the starter on the
board is older than the HyperRAM, the console says so and the heap stays in the SoCMEM. The
throughput is that of sequential 32-bit accesses of the Cortex-M55 through its data cache: every
cache line is one transfer of the SMIF (command, address, 15 cycles of latency, 32 bytes), so the
HyperRAM is about a quarter as fast as its pins (400 MB/s) and much slower than the SoCMEM for
data that do not fit into the cache.

## NNLite

NNLite (MXNNLITE 2.0) is the neural processing unit on the Cortex-M33's side of the chip: it
multiplies and accumulates 8-bit tensors that it fetches itself as a bus master.
`platform/psoc_edge` has a backend for it (`NnliteAccelerator`, on the PDL's `cy_nnlite.c`), which
an inference uses for its int8 `Linear` and `Conv2d` layers when the application sets it
([`../../doc/hardware_acceleration.md`](../../doc/hardware_acceleration.md)):

```cpp
alignas(32) static std::byte workspace[64 * 1024];   // static data lies in the SoCMEM, which NNLite reaches
edgeist::board::InferenceAccelerator npu({ edgeist::ByteSpan(workspace) });
if (npu.init().ok()) {
    config.acceleration_policy = edgeist::AccelerationPolicy::PreferHardware;
    config.inference_accelerator = &npu;
}
```

**Results with NNLite are not the bits of the PC.** A layer's output is at most one quantisation
step away from the software's for the same input; `train_compare` and the single-process check of
a cluster require identical bits and therefore run without it, as before. None of the shared
applications sets an accelerator.

The firmware that measures it replaces the `train_compare` application
(`nnlite/app_nnlite_compare.cpp`):

```bash
python3 examples/train_compare/export_case.py --arch mobilenet --data-type int8 --out build/nnlite/mobilenet_int8 \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
cmake --preset psoc-edge-e84-ai-release -B build/psoc-edge-e84-ai-nnlite -DEDGEIST_BOARD_APP=train_compare \
    -DEDGEIST_BOARD_CASE_DIR=build/nnlite/mobilenet_int8 -DEDGEIST_BOARD_NNLITE_COMPARE=ON
cmake --build build/psoc-edge-e84-ai-nnlite
```

It runs the evaluation samples of the case in software and with NNLite, then every layer by the
NPU and by the software kernel from the same input, then 6000 random layers by the NPU, by the
software kernel and by a model of the NPU's arithmetic; the lines that start with `@nnlite` are the
result, the last one PASS or FAIL (2026-11-24):

```text
Model: 14 layers, 12 of them Linear or Conv2d; 64 evaluation samples of 3072 values; NNLite workspace 6784 of 262144 bytes
@nnlite software samples=64 us_per_sample=19237 correct=9
@nnlite hardware samples=64 us_per_sample=7999 correct=9 layers_in_npu_per_sample=12 fallbacks_per_sample=0 errors=0 scaling_saturations=0 last_causes=0x001
@nnlite outputs elements=640 different=45 largest_steps=1 same_class=64 of=64
@nnlite layer 0 conv2d 3x3 channels=3->8 positions=256 elements=131072 different=39 largest_steps=1 npu_us=1130 software_us=2988 npu_crc=8e56cf85
...
@nnlite layers compared=12 elements=1213056 different=1331 largest_steps=1
@nnlite random linear=1534 conv2d=3026 depthwise=1440 refused=0 failed=0 elements=796734 different=463 largest_steps=1 differ_from_model=0 ms=13284
@nnlite result PASS
```

(9 of 64 correct: the case's weights before training.) The times per layer and what the
comparison means are in `doc/hardware_acceleration.md`, section 4.

What the chip needs for it:

* The NPU reads and writes memory as a bus master and does not reach the DTCM: the backend copies
  the tensors of a layer into a workspace in the SoCMEM, which the application provides.
* The starter opens the registers of the NPU with the other peripheral regions; the firmware
  switches its clock on (peripheral group 4 of PERI0, on CLK_HF0, 200 MHz). The NPU's two bus
  masters stay as the chip's boot firmware leaves them, in protection context 5, for which the
  starter opens the SoCMEM as for the Cortex-M55; the starter checks that and sets
  `BOARD_FEATURE_NNLITE` in the handoff record. A firmware on an older starter gets an error from
  `init()` and runs in software.
* The firmware compiles the PDL's driver `cy_nnlite.c`. Infineon's own kernels for NNLite in the
  same library (`drivers/mtb-dsl-pse8xxgp/nnkernel`) are not compiled; they were the reference for
  the sequence of register writes.

## What the bring-up found

* The secure boot leaves every pin non-secure but the GPIO PPC regions secure: the starter
  reaches its console only through `Cy_GPIO_Pin_SecFastInit`, and gives the pins back before
  the Cortex-M55 starts.
* `Cy_SysEnableCM55` clears the ITCM through its non-secure alias: the PPC regions of the TCMs
  must be open before; the chip ID lies in the non-secure SFLASH, readable only after the SAU.
* The SDHC's clock group runs on CLK_HF5, which the boot leaves off; the host-wake line of the
  WLAN chip is a level, so an edge interrupt alone misses it.
* The CLM blob of the Murata 2FY knows GERMANY, UNITED_STATES and JAPAN, not AUSTRIA, the EU's E0
  or the worldwide XX: `EDGEIST_BOARD_WLAN_COUNTRY` is GERMANY (the EU rules, as in Austria).
* The WPA2 key is computed at build time (PBKDF2 in CMake): the radio would need longer for it
  than the WHD waits.
* **The first join after a reset of the board fails:** the router still holds the board's
  previous association, protected by management frame protection (802.11w), and ignores the
  new authentication; a clean leave before the reset makes the first join succeed (tested). The
  WLAN task therefore waits 7 s instead of 13 s for a join and tries again at once: about 10 s
  from reset to network.
* **GCC 14.2 miscompiles loops for the Cortex-M55** (`-mcpu=cortex-m55`): with low-overhead loops
  (`dls`/`le`), code after a loop tested the loop's flags instead of its condition (lwIP's
  checksum added the last byte always). `cmake/toolchains/arm-none-eabi-gcc.cmake` adds
  `-fno-branch-count-reg` for every Cortex-M55 build, also the NUCLEO-N657X0-Q's.
* The WLAN chip computes no checksums for lwIP: `EDGEIST_LWIP_SOFTWARE_CHECKSUMS`.
* The BMI270 needs a few milliseconds after its soft reset before it acknowledges; the DPS368
  gets Infineon's temperature correction; the PDM FIFO words carry a flag in bit 19 above the
  16-bit sample.
* USB host: with the internal oscillator as reference of path 0 the USB controller's DMA hung;
  with the 24 MHz oscillator it does not. The camera is detected, its port controller takes the
  host role and switches VBUS, the port negotiates high speed, but the first control transfers
  are not answered (`USBH_STATUS_NOTRESPONDING`, later `HC_ERROR`). Ruled out: bus master
  protection, D-cache, task priorities and stacks, power-on time. Infineon's only USB host
  example for the chip runs on the Cortex-M33 of the evaluation kit; the BSP calls the AI kit's
  USB-C connector a device port. Infineon's vision example (CE242145) runs USB cameras on this
  kit. Since its version 2.2.0 ("Enabled 24 MHz EXT_CLK to reduce USB camera transaction errors")
  it feeds CLK_HF8 straight from the oscillator. The starter does the same now (24 MHz, the stack
  told so), but the errors stay as they were. Open.
* **HyperRAM**: the MPCs of SMIF1 initialise themselves only while the SMIF core is enabled; with
  the block merely clocked, their INIT_IN_PROGRESS stayed set (100 ms tried). The starter enables
  SMIF1 before it sets them; they keep their settings when the firmware disables and enables the
  core to set it up. The memory then answered at once (its data appeared after the 15 cycles of
  latency in reads by hand), but took no writes until it got a Write Enable (06h 06h; once is
  enough). Sampled with the SMIF's own clock (the configurator's "normal SPI" capture), the two
  bytes of every clock cycle came back out of order at every delay setting; sampled with RWDS (the
  capture mode for HyperBus, xSPI and octal DDR memories) every delay setting reads correctly, at
  200 and at 100 MHz. Merging consecutive transfers made the test fail at 0x64800000, the start of
  the memory's second 8-MiB die (a burst cannot run on into the other die), and was not faster:
  transfers are not merged, as in Infineon's configuration.
* Camera connector: writing DataWire 0's bus master settings (`Cy_Ms_Ctl_ConfigBusMaster`, the
  register set of the system side) in the starter stops the starter before the handoff, so the
  starter leaves them alone. SCB5 at 100 kHz needs an SCB clock of at most 3.2 MHz (10 MHz is
  only right for 400 kHz).
* The analog microphones are amplified by the chip's own opamps (CTB) with parts on the board;
  their reference pins (P14.6/P14.7) and gains are only in the kit's schematic. Not done yet.
* **NNLite, protection**: the control registers of its two bus masters (`MS_CTL`, masters 6 and 9)
  lie in regions that admit protection context 0 only: the starter, in context 2, gets a bus error
  there (the PDL's `Cy_Ms_Ctl_ConfigBusMaster()` stopped it in its fault handler), and
  `Cy_Ms_Ctl_GetActivePC()` reads through an alias that is closed until the peripheral regions are
  opened. Nothing has to be written: the boot firmware leaves the masters in context 5, and a write
  of 6 to their context registers is accepted and changes nothing.
* **NNLite, where its buffers lie**: with the bias values behind the weights in memory, 95 of 6000
  random layers had an output channel of garbage; the bias word of that channel lay one to three
  128-bit words behind the end of the weights, as if the NPU read on past the weights and took
  that for the bias. With bias and multipliers in front of the weights none of the 6000 was wrong.
  The NPU rounds an exact half upwards (-1.5 to -1), not away from zero like the software
  (`doc/hardware_acceleration.md`, section 3.5).
* **QSPI flash, wait until the SMIF is idle** (found 2026-11-24 with the sensor application of
  `examples/gestures`): a blocking transfer of the PDL returns when its last byte has left or
  filled the FIFO, a little before the SMIF has finished the transfer. `board/board_qspi.c` then
  switched back to memory mode at once. `save` after teaching stopped the firmware for good in 10
  of 12 tries: no line on the console, no answer in the network, and after the reset the slot had
  its header but no valid content. Prints between the steps of the commit hid it; a commit of
  weights that had not been trained went through in 3 of 3 tries (why, is not known), and the
  default application had not run into it. The PDL asks for `Cy_SMIF_BusyCheck()` at the end of
  every transaction; with that wait after every transfer and before every change of mode, 10 of 10
  commits after teaching went through. The Cortex-M55 cannot be examined through the probe, so
  the place was found by sequences of commands with a reset between them.

## Third-party code

The libraries under an open-source licence are part of the repository. Three are under
Infineon's end user licence agreement, which allows distributing them as firmware on Infineon's
chips but not as files of a public repository; and the firmware of the WLAN chip, part of the
otherwise open wifi-host-driver, is a binary without source, which the repository does not
redistribute either. They are fetched from Infineon's own repositories, at the releases below,
each file checked against `drivers/fetched.sha256`:

```bash
python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py           # once after cloning
python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py --check   # what is missing
```

Without them CMake stops and names the script. Infineon's generated HTML documentation of its
libraries (`drivers/*/docs`) is not in the repository either; no build needs it.

| Code | Where | License |
| --- | --- | --- |
| Infineon BSP TARGET_KIT_PSE84_AI 1.5.0 (github.com/Infineon/TARGET_KIT_PSE84_AI) | `drivers/TARGET_KIT_PSE84_AI` | Apache-2.0, `LICENSE` there |
| Infineon mtb-dsl-pse8xxgp 1.8.0: PDL and device headers | `drivers/mtb-dsl-pse8xxgp` | Apache-2.0, `LICENSE` and `EULA` there; `pdl/drivers/source/cy_tdm.c` names the EULA and is left out (the firmware does not use it) |
| Infineon core-lib 1.8.0 | `drivers/core-lib` | Apache-2.0, `LICENSE` there |
| Infineon mtb-srf 1.2.1 (its headers are included by the PDL) | `drivers/mtb-srf`, **fetched** | Infineon EULA, `LICENSE` there |
| Arm CMSIS core | `drivers/CMSIS` | Apache-2.0, `LICENSE.txt` there |
| FreeRTOS 10.6.2 (Infineon's freertos 10.6.203; port COMPONENT_CM55, heap_3) | `drivers/freertos` | MIT, `LICENSE` there |
| Infineon abstraction-rtos 1.13.0 (FreeRTOS part) | `drivers/abstraction-rtos` | Apache-2.0, `LICENSE` there |
| Infineon wifi-host-driver 5.3.1 (the driver; the stand-in `cy_result.h` removed) | `drivers/wifi-host-driver` | Apache-2.0, `LICENSE.txt` there |
| The firmware of the CYW55513 from wifi-host-driver 5.3.1 (`55500A1.trxcse`, a binary) | `drivers/wifi-host-driver/WHD/COMPONENT_WIFI6/resources/firmware`, **fetched** | Infineon's permissive binary licence, `WHD/COMPONENT_WIFI6/resources/LICENSE-permissive-binary-license-1.0.txt` there |
| Infineon wifi-resources 3.0.6 (NVRAM and CLM blob of the Murata 2FY) | `drivers/wifi-resources`, **fetched** | Cypress EULA, `LICENSE.txt` there |
| SEGGER emUSB-Host 2.3.1 as distributed by Infineon (library for the Cortex-M55, headers, RTOS layer) | `drivers/emusb-host`, **fetched** | Infineon EULA (only on Infineon chips, distribution as firmware only), `LICENSE` there |
| Bosch BMI270 configuration file (from BMI270_SensorAPI v2.113.0) | `../common/drivers/bmi270/bmi270_config.c` | BSD-3-Clause, `LICENSE` there |
| Bosch BMM350_SensorAPI 1.10.0 | `../common/drivers/bmm350/bosch` | BSD-3-Clause, `LICENSE` there |
| Infineon sensor-xensiv-bgt60trxx 2.0.0 (core) | `../common/drivers/bgt60trxx/infineon` | Apache-2.0, `LICENSE` there |

The register values of `../common/drivers/ov7675/ov7675.c` are those of Infineon's
`camera-dvp-ov7675` library (github.com/Infineon/camera-dvp-ov7675, Apache-2.0); the code is
written by hand.

Reference only, not part of the repository: the BSP's generated configuration, Infineon's radar
"presence" register list, its Arduino library for the radar, its USB host example, emUSB-Host's
configuration template, the `camera-dvp-ov7675` library and Infineon's vision example
`mtb-example-psoc-edge-ml-deepcraft-deploy-vision` (read on GitHub, not downloaded), and the
memory slot of the S70KS1283 that Infineon's QSPI Configurator generates for the PSOC Edge E84
Evaluation Kit (`cycfg_qspi_memslot.c` of that kit's BSP, read on GitHub in the copy of the
RT-Thread project `sdk-bsp-psoc_e84-edgi-talk`; its command codes, address bytes and latency are
used in `board/hyperram.c`).
