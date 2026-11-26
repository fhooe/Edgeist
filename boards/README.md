# Board firmware

Everything that depends on a board lives in `boards/<name>/`, separated from the Edgeist
implementation (`runtime/`, `distributed/`) and from the Edgeist drivers of a chip family or an
operating system (`platform/<family>/`). The shared firmware in `boards/common/` uses the boards only
through small C interfaces: `edgeist_board.h` for the board, `edgeist_sensors.h` for its sensors,
`edgeist_camera.h` for its camera, an abstract network layer (`edgeist_net.h`,
[`doc/networking.md`](../doc/networking.md)) with the hardware of the interfaces behind
`edgeist_netif.h` (bare metal), `edgeist_netif_espidf.h` (ESP-IDF), `edgeist_netif_wlan.h` (the WLAN
radio of an Espressif chip, also on the ESP8266, or of a Bouffalo chip) or `edgeist_netif_linux.h` (a Linux board: the names
of its interfaces), and `board_platform.hpp` for the Edgeist drivers of the chip.

| Board | Chip | Core | Status |
| --- | --- | --- | --- |
| [`nucleo-h563zi`](nucleo-h563zi) | STM32H563ZI | Cortex-M33, 250 MHz | built and run on the board: inference, retraining, A/B checkpoints across a reset, `train_compare`; Ethernet: DHCP, address announcement, ping, UDP and TCP echo |
| [`frdm-mcxn947`](frdm-mcxn947/README.md) | NXP MCXN947 | Cortex-M33 (core 0), 150 MHz | run on the board: inference, retraining, A/B checkpoints across resets and resets during a commit (ECC-safe), `train_compare` (PASS); Ethernet: DHCP, address announcement, ping, UDP and TCP echo. **Sensors** (P3T1755DP temperature on I3C1, touch pad on TSI0: 2 channels) as data source of the sensor application. OV7675 DVP camera through the SmartDMA and NXP's camera firmware: driver written, not tested (the camera header shares four data pins with the Ethernet; the board needs NXP's rework first). Flash with `tools/mcxn_flash.py` |
| [`nucleo-n657x0-q`](nucleo-n657x0-q/README.md) | STM32N657X0 | Cortex-M55, 800 MHz | run on the board: inference, retraining, `train_compare` (PASS at 800 MHz); checkpoints in the external NOR flash across resets, resets during a commit and a power cycle; boot from flash through a signed boot loader (`loader/`, `tools/n6_flash.sh`); Ethernet: DHCP, address announcement, ping, UDP and TCP echo |
| [`psoc-edge-e84-ai`](psoc-edge-e84-ai/README.md) | Infineon PSE846GPS2DBZC4A (PSOC Edge E84 AI Kit) | Cortex-M55 with Helium, 400 MHz (and a Cortex-M33 as secure starter) | run on the board: inference, retraining, A/B checkpoints in the QSPI flash across resets and resets during a commit, `train_compare` (PASS); **WLAN** (CYW55513 through Infineon's WHD and lwIP): DHCP, address announcement, ping, UDP and TCP echo. **Sensors** (motion, magnetic field, pressure, humidity, two PDM microphones, 60 GHz radar: 16 channels) as data source of the sensor application. **NNLite**, the chip's small NPU, for the int8 `Linear` and `Conv2d` layers of an inference (off by default, results not bit-identical): 8.0 ms instead of 19.2 ms per sample for the int8 MobileNetV1 of `train_compare`. OV7675 DVP camera (the kit's module): driver written, capture not tested yet; USB camera: driver written, the camera does not enumerate yet; analog microphones not supported. Cluster node over WLAN with the PC: bit-identical |
| [`nucleo-f767zi`](nucleo-f767zi/README.md) | STM32F767ZI | Cortex-M7, 216 MHz | run on the board: inference, retraining, A/B checkpoints across resets and a reset during a commit, `train_compare` (PASS against the PC); Ethernet: DHCP, address announcement, ping, UDP and TCP echo |
| [`mcbstm32f200`](mcbstm32f200/README.md) | STM32F207IG | Cortex-M3 without FPU, 120 MHz | run on the board: inference, retraining, A/B checkpoints across resets and resets during a commit, `train_compare` with a GRU (PASS); Ethernet: DHCP, address announcement, ping, UDP and TCP echo. 128 KiB RAM, console through the debugger (RTT) |
| [`esp32-thing-plus`](esp32-thing-plus/README.md) | ESP32-D0WD-V3 (SparkFun Thing Plus, ESP32-WROOM-32E) | 2 × Xtensa LX6, 240 MHz | ESP-IDF v6.1 instead of a bare-metal HAL. Run on the board: inference, retraining, A/B checkpoints in a flash partition across resets; **WLAN**: DHCP, address announcement, ping, UDP and TCP echo, status lines; cluster with PCs over WLAN as worker and as coordinator (bit-identical to the PC alone). Console and flash over USB (CH340C) |
| [`codecell-c6`](codecell-c6/README.md) | ESP32-C6FH8 (Microbots CodeCell C6) | RISC-V, one core, 160 MHz, no FPU | ESP-IDF v6.1. Run on the board: inference, retraining, A/B checkpoints across resets; **WLAN 6**: DHCP, address announcement, ping, UDP and TCP echo, status lines; cluster with PCs over WLAN as worker and as coordinator (bit-identical to the PC alone, software floating point). Console and flash over the chip's USB-Serial/JTAG unit. WLAN transmit power limited to 13 dBm against brownouts. **Sensors** (motion, light, proximity) as data source of the sensor application: inference on windows of live samples, classes taught over the network, saved as checkpoint |
| [`wemos-lolin32`](wemos-lolin32/README.md) | ESP32-D0WDQ6 rev. v1.0 (Wemos LOLIN32, ESP32-WROOM-32) | 2 × Xtensa LX6, 240 MHz | ESP-IDF v6.1, 4 MiB flash. Run on the board: inference, retraining, A/B checkpoints across resets; **WLAN**: DHCP, address announcement, ping, UDP and TCP echo, status lines; cluster with PCs over WLAN as worker and as coordinator (bit-identical to the PC alone). Measured the faster float access of the kernels on Xtensa: MNIST inference 1.56 instead of 4.21 ms. One LED with patterns; console and flash over USB (CP2104) |
| [`d1-mini-esp32`](d1-mini-esp32/README.md) | ESP32-D0WDQ6 rev. v1.0 (D1 Mini ESP32, ESP32-WROOM-32) | 2 × Xtensa LX6, 240 MHz | ESP-IDF v6.1, 4 MiB flash, D1 Mini size. Run on the board: inference, retraining, A/B checkpoints across resets; **WLAN**: DHCP, address announcement, ping, UDP and TCP echo, status lines; cluster with PCs over WLAN as worker (bit-identical to the PC alone) and as coordinator. The kernels on **both cores** (a helper task on the network's core, as on every ESP32 with two cores): MNIST inference 0.98 ms on one core, 0.70 ms on two, before both changes 1.53 ms. One LED with patterns; console and flash over USB (CP2104) |
| [`raspberry-pi-zero-w`](raspberry-pi-zero-w/README.md) | BCM2835 (Raspberry Pi Zero W v1.1) | ARM1176JZF-S (ARMv6, VFPv2), 1 GHz, 512 MiB | **Linux** (Raspberry Pi OS Lite 32-bit): the firmware is a program of the system, cross-compiled with clang and the board's libraries; the tests run on the board (CTest over SSH). Run on the board: inference, retraining, A/B checkpoints in a file; **WLAN** through the system: DHCP, announcement, UDP and TCP echo, status lines. **Camera** (OV5647) as data source: torchvision's MobileNetV3-Small (1.3 s per frame) and MobileNetV2 (7.6 s), bit-identical to the PC, classes learnt over the network (the last layer). LED through the kernel |
| [`heltec-wifi-kit-8`](heltec-wifi-kit-8/README.md) | ESP8266EX (Heltec WiFi Kit 8, HTIT-W8266) | Xtensa L106, 160 MHz, no FPU | ESP8266 RTOS SDK v3.4 (GCC 8.4), 80 KiB of data RAM. Run on the board: inference, retraining and A/B checkpoints across resets with the small model of `examples/mnist_tiny`; **WLAN**: DHCP, address announcement, ping, UDP and TCP echo, status lines; cluster with PCs over WLAN as worker (bit-identical to the PC alone). Its **OLED** shows, like the MCBSTM32F200's display, the class a model in the network recognises. Console and flash over USB (CP2104) |
| [`sipeed-m0s-dock`](sipeed-m0s-dock/README.md) | Bouffalo Lab BL616 (Sipeed M0S Dock) | RISC-V (T-Head E907) with FPU, 320 MHz | Bare metal with FreeRTOS and **Bouffalo's WLAN stack** (SDK 2.3.39, lwIP with sockets: the services and the cluster transport of the ESP32 and Linux boards), Bouffalo's GCC 14.3. Run on the board: inference, retraining, A/B checkpoints across resets, a power cycle and flashing; `train_compare` (PASS); **WLAN 6** with WPA3 or WPA2: DHCP, address announcement, ping, TCP echo; UDP echo correct but with the losses of the phone hotspot. Console and flashing over the chip's own USB, without a key |
| [`esp32-poe-iso`](esp32-poe-iso/README.md) | ESP32-D0WD (Olimex ESP32-POE-ISO Rev. D, ESP32-WROOM-32D), LAN8710A | 2 × Xtensa LX6, 240 MHz | **Not an Edgeist node: the lab's bridge between the Ethernet and the WLAN.** An ESP-IDF project of its own: a WLAN access point (`edgeist-lab`) and the Ethernet port as one layer-2 network (lwIP's bridge); WLAN boards that join it get addresses of the lab network. Run on the board: 0 % loss and 411 KiB/s TCP echo to a WLAN board through it, with the Ethernet at 10 Mbit/s against the ESP32's unstable RMII clock (erratum CLK-3.22). Stand-in for a WLAN router |

## Layers

```text
 runtime/, distributed/           Edgeist: inference, training, checkpoints, cluster protocol
        ▲                         (chip-independent, tested on the host)
        │
 boards/common/app/               the application on every board: model check, checkpoints,
        │                         inference.cpp, retraining.cpp, cluster; or train_compare
        │  uses only
        ├── edgeist_board.h ──────► boards/<name>/board/      clock, caches, MPU, console, LEDs, UID,
        │                                                     storage region of the checkpoints
        ├── edgeist_sensors.h ────► boards/<name>/board/      sensor channels (CodeCell C6, PSOC Edge, FRDM-MCXN947), or none
        ├── edgeist_camera.h ─────► common/drivers/rpicam/    camera frames (Raspberry Pi; boards/<name>/board/ on the
        │                                                     PSOC Edge and the FRDM-MCXN947), or none
        ├── edgeist_net.h ────────► boards/common/network/    abstract network layer: interfaces,
        │   edgeist_net_cluster.hpp                           addresses, services, cluster transport
        │                               ├ lwip/   ── edgeist_netif.h ─────────► boards/<name>/network/  MAC, PHY, pins, DMA
        │                               ├ espidf/ ── edgeist_netif_espidf.h ──► boards/<name>/network/  WLAN, Ethernet
        │                               ├ esp8266/ ─ edgeist_netif_wlan.h ────► boards/<name>/network/  WLAN
        │                               │   (both on espressif/: WLAN station)
        │                               ├ linux/  ── edgeist_netif_linux.h ───► boards/<name>/network/  interface names
        │                               │   (espidf, esp8266, linux on sockets/: services, posix_tcp)
        │                               └ none/
        └── board_platform.hpp ───► boards/<name>/edgeist/ ─► platform/<family>/  checkpoint flash, cycle counter
```

* **Hardware abstraction** (`board/`, `network/`, `drivers/` of a board) knows nothing
  about Edgeist. It implements `edgeist_board.h` and, with Ethernet, `edgeist_netif.h`.
* **Abstract network layer** (`common/network/`, [`doc/networking.md`](../doc/networking.md))
  turns the board's interfaces into `edgeist_net.h` (`edgeist_net_init()`,
  `edgeist_net_poll()`, `edgeist_net_ready()`, `edgeist_net_interface()`, ...) and gives the
  application its cluster transport (`edgeist_net_cluster.hpp`), whatever the medium.
  `lwip/` runs lwIP 2.1.2 without an RTOS on the board's Ethernet driver (DHCP with a
  link-local fall-back, link handling, MAC address from the device UID, an echo service and the
  announcement of the address to the laptop, see "Network" below) with the `lwip_tcp`
  transport on the same lwIP instance. `espidf/` runs on ESP-IDF's lwIP and `esp_netif`: a
  WLAN station and/or Ethernet. `esp8266/` runs on the ESP8266 RTOS SDK's lwIP and
  `tcpip_adapter`: the WLAN station. Both share `espressif/`: the WLAN station (the same esp_wifi
  API), the same services from a task of their own, and the `posix_tcp` transport on the sockets.
  `linux/` reads the interfaces of the operating system (NetworkManager owns them) and runs the
  same services, shared in `sockets/`, in a POSIX thread. `none/` is for a board without network. The
  transports are wire-compatible: nodes on Ethernet and on WLAN form one cluster.
* **Edgeist on the board** (`edgeist/board_platform.hpp`) names the drivers of the chip
  family that Edgeist needs: `edgeist::board::FlashDriver` (A/B checkpoints) and
  `edgeist::board::CycleTimer`. They live in `platform/<family>/` and implement
  `edgeist::FlashDriver` of the runtime.
* **The application** (`common/app/`) is the same on every board. `main()`
  (`common/firmware/main.c`; on a Linux board the `main()` of a program) calls `board_init()`,
  `edgeist_net_init()` and `edgeist_app_run()`, then keeps polling the network. On Espressif's SDKs, `app_main()`
  (`common/firmware/main_espidf.c`) does the same and runs the application in a task of its own,
  on the second core where there is one. There the kernels use the first core as well: a helper
  task below the network's priorities (`platform/esp32/second_core.hpp`) takes part in their loops
  (`parallel_for()`, `runtime/include/edgeist/runtime/parallel.hpp`) with the same results;
  `-D EDGEIST_BOARD_KERNEL_CORES=1` leaves it out.
* **An application of your own** takes the place of the shared one: with
  `-DEDGEIST_BOARD_APP=custom` and `-DEDGEIST_BOARD_APP_SOURCES=<files>` the firmware of any board
  is built with your sources, one of which defines `void edgeist_app_run(void)`
  (`common/include/edgeist_app.h`). It has the board through the same interfaces as the shared
  application (`edgeist_board.h`, `edgeist_sensors.h`, `board_platform.hpp`, the network layer),
  and the model, the weights and the samples of the build as `edgeist_model_start` ...
  (`common/app/assets.S`). [`examples/own_model`](../examples/own_model/README.md), step 8, is
  one: a model of any shape, inference, retraining and a checkpoint. On 2026-11-26 it ran on the
  FRDM-MCXN947 with four models ([its README](frdm-mcxn947/README.md)) and was built for eleven
  of the thirteen boards, every chip family among them.

## Layout of a board directory

Every board has the same directories:

| Directory | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | vendor HAL as an OBJECT library, then `edgeist_firmware(...)` | no |
| `startup/` | vector table and reset handler, `SystemInit`, newlib stubs, linker scripts with the `CHECKPOINT` region | no (the linker script reserves the region) |
| `board/` | `board.c` (`board_init()` and the rest of `edgeist_board.h`), exception handlers, HAL MSP and configuration | no |
| `network/` | `ethernetif.c`: the network interface driver (`edgeist_netif.h`) | no |
| `edgeist/` | `board_platform.hpp`: which `platform/<family>` this chip uses | yes, only the selection |
| `drivers/` | vendor code: HAL or SDK, CMSIS, BSP | no |
| `tools/` | optional: board-specific flash, load and console scripts (FRDM-MCXN947, NUCLEO-N657X0-Q, MCBSTM32F200, ESP32, ESP8266, M0S Dock) | no |

A Linux board (`raspberry-pi-zero-w`) has no `startup/`, no `drivers/` and no linker script: the
operating system starts the program and owns the hardware. `CMakeLists.txt` calls
`edgeist_linux_firmware()`, `board/board.c` gives the name and the LEDs (the rest of
`edgeist_board.h` is `common/drivers/linux_board`: clock, device ID, the storage file of the
checkpoints, status lines), `network/network.c` names the interfaces, `edgeist/board_platform.hpp`
selects `platform/linux`; `tools/` reach the board over SSH ([`raspberry-pi-zero-w/README.md`](raspberry-pi-zero-w/README.md)).

An ESP-IDF board (`esp32-thing-plus`, `codecell-c6`, `wemos-lolin32`, `d1-mini-esp32`) differs in three places: `CMakeLists.txt` is
an ESP-IDF project with the components `board/` (hardware) and `main/` (calls
`edgeist_espidf_firmware()`), the flash layout is `partitions.csv` instead of a linker script, and
ESP-IDF's start-up code replaces `startup/` and `drivers/`. What is the same on every ESP-IDF board
is shared: `common/drivers/espidf_board` (clock, device ID, storage partition, status lines),
`common/drivers/ws2812_rmt` (the addressable RGB LED of the Thing Plus and the CodeCell C6), `common/tools/esp_idf.sh` and
`esp_console.py` (each board's `tools/` has two wrappers with its name and port), and the local WLAN
settings `common/wlan_credentials.cmake` ([`esp32-thing-plus/README.md`](esp32-thing-plus/README.md),
[`codecell-c6/README.md`](codecell-c6/README.md)).

An ESP8266 board (`heltec-wifi-kit-8`) is built the same way on the ESP8266 RTOS SDK v3.4, whose
build system is that of ESP-IDF v4.0: the same `edgeist_espidf_firmware()` notices the SDK and
takes the network backend `esp8266/`, `platform/esp8266` and `common/drivers/esp8266_board` (clock,
device ID, storage partition in the flash window of the cache). `common/tools/esp8266_sdk.sh`
builds and flashes it instead of the SDK's `idf.py` ([`heltec-wifi-kit-8/README.md`](heltec-wifi-kit-8/README.md)).

A board with a Bouffalo Lab chip (`sipeed-m0s-dock`, BL616) has the bare-metal layout and calls
`edgeist_firmware()` with `NETWORK bouffalo`: FreeRTOS, Bouffalo's WLAN stack (its closed MAC software
and WLAN manager, lwIP with its socket API, wpa_supplicant, mbedTLS) from `drivers/bouffalo_sdk`, built
by the board's CMake without Bouffalo's build system. The network layer is that of the ESP32 and
Linux boards on sockets (`common/network/sockets`) with the WLAN station `common/network/bouffalo`; its
`posix/` gives the POSIX networking headers Picolibc lacks. `tools/` flash through the boot ROM over
the chip's own USB and read the firmware's own USB serial port ([`sipeed-m0s-dock/README.md`](sipeed-m0s-dock/README.md)).

`boards/common/`:

| Directory | Content |
| --- | --- |
| `include/` | `edgeist_board.h`, `edgeist_net.h`, `edgeist_net_cluster.hpp`, `edgeist_netif.h`, `edgeist_netif_espidf.h`, `edgeist_netif_wlan.h`, `edgeist_netif_linux.h`, `edgeist_sensors.h`, `edgeist_camera.h`, `edgeist_app.h` |
| `firmware/` | `main.c` (`main()` of every bare-metal board and of a Linux board's program), `main_espidf.c` (`app_main()` of every board on Espressif's SDKs), `storage_region.c` (the checkpoint region of the linker scripts), `board_status.c` (the defaults of the optional `board_status_line()` and `board_display_rows()`), `edgeist_results.c` (the classes the models of the network recognise, as the rows a display shows), `sensors_none.c`, `camera_none.c` (a board without sensors, without a camera) |
| `app/` | `app_default.cpp` (sequence, checkpoints, cluster), `inference.cpp`, `retraining.cpp`, `app_common.cpp`, `app_train_compare.cpp`, `app_sensors.cpp` with `sensor_window.hpp` and `sensor_streams.hpp` (the sensors as data source: the model input of a window, the kept windows of the taught classes; a board as a source of samples for another one, as a node of a cluster that shares the model, or alone; [`examples/sensors/README.md`](../examples/sensors/README.md), the showcase [`examples/gestures/README.md`](../examples/gestures/README.md)), `app_camera.cpp` (the camera as data source, [`examples/camera/README.md`](../examples/camera/README.md)), `assets.S`, the template of `edgeist_board_config.h` |
| `network/lwip/` | `edgeist_net_lwip.c`, the echo and status services, `edgeist_net_cluster.cpp` (lwip_tcp) and the lwIP port (`port/lwipopts.h`, `port/arch/`) |
| `network/sockets/` | shared by `espidf/`, `esp8266/` and `linux/`: `edgeist_net_services.c` (service task: announcements, echo, status lines, commands), `edgeist_net_stream.c` (the stream: one TCP port, the application's messages to up to four clients), `edgeist_net_cluster.cpp` (posix_tcp), `edgeist_net_sockets.h` (the seam: interface table, backend functions, the operating-system calls of the services) |
| `network/espressif/` | shared by `espidf/` and `esp8266/`: `edgeist_net_wlan.c` (WLAN station), `edgeist_net_os_freertos.c` (the services' task, mutex and queue on FreeRTOS), `edgeist_net_espressif.h` (the seam to the backends) |
| `network/linux/` | `edgeist_net_linux.c`: the interfaces of the operating system (link from the kernel's operstate, address by netlink, signal strength); `edgeist_net_os_posix.c` (the services on POSIX threads) |
| `network/espidf/` | `edgeist_net_espidf.c`: the interfaces on ESP-IDF's `esp_netif` (WLAN station and/or Ethernet), addresses |
| `network/esp8266/` | `edgeist_net_esp8266.c`: the WLAN station on the ESP8266 RTOS SDK's `tcpip_adapter`; `edgeist_poll.c` (`poll()` on `select()`, which the SDK lacks) |
| `network/none/` | `edgeist_net_none.c` |
| `drivers/lan8742/` | LAN8742 PHY driver (STMicroelectronics), used by the NUCLEO boards and the FRDM-MCXN947 (LAN8741A); `lan8742_guard.c` (ours) restores a PHY that lost its configuration |
| `drivers/espidf_board/`, `drivers/ws2812_rmt/` | the parts of `edgeist_board.h` that every ESP-IDF board shares; the WS2812 RGB LED on the RMT of an ESP32 chip |
| `drivers/esp8266_board/` | the parts of `edgeist_board.h` that every ESP8266 board shares |
| `drivers/linux_board/` | the parts of `edgeist_board.h` that every Linux board shares: clock, device ID, status lines, the storage file of the checkpoints (mapped read-only) |
| `drivers/rpicam/` | `edgeist_camera.h` on Raspberry Pi OS: `rpicam-vid` as a child process, YUV 4:2:0 to RGB in the colour space of the stream; `fake_rpicam_vid.py` stands in for it in tests on the PC |
| `drivers/sensor_i2c/`, `drivers/bno085/`, `drivers/vcnl4040/` | drivers on an I2C device of three functions (any board): BNO085 motion sensor (minimal SH-2 client: accelerometer, gyroscope), VCNL4040 light and proximity sensor |
| `drivers/ssd1306/` | the SSD1306 OLED controller (128 x 32 or 128 x 64) on such an I2C device, as rows of text in a 5x8 font with the Latin-1 characters (`make_font5x8.py`) |
| `firmware/sensors_none.c` | `edgeist_sensors.h` of a board without sensors |
| `tools/esp_idf.sh`, `tools/esp_console.py` | `idf.py` for an ESP-IDF board (ESP-IDF set up, the board's project and build directory); its console over USB with reset and log |
| `tools/esp8266_sdk.sh` | build, flash, size of an ESP8266 board: CMake and Ninja with the SDK, flashed with ESP-IDF's esptool |
| `tools/net_discover.py`, `tools/net_echo.py`, `tools/net_status.py` | the boards on the network (announcements), their echo, status lines into the network and a class for the displays |
| `tools/net_addresses.py` | who answers on an address (the board, another device, nobody: ping and the kernel's ARP, no root rights), the fixed addresses of a lab file checked, free addresses found, the MAC address in the output of `esptool read-mac`; `cluster_test.py` and the showcase run it before they flash |
| `tools/lab_file.py` | a lab file as every tool reads it: with `lab.local.json` beside it laid over it, the file (ignored by Git) in which a lab keeps the serial numbers of its probes, its serial ports and the MAC addresses of its boards; the lab files of the repository carry placeholders there |
| `tools/vendor_files.py` | the fetch behind `boards/<board>/tools/fetch_drivers.py`: files of a vendor that the repository does not carry, from the vendor's repository at one release, each checked against the board's `drivers/fetched.sha256` |
| `tools/sensor_teach.py`, `tools/camera_stream.py`, `tools/camera_vlc.py` | commands to the sensor and camera applications; the camera's classified frames as PNG files or in a window (TCP 7013), or as a video for VLC with the predictions in the picture |
| `tools/distribute_model.py` | one model over every node that is there now (this PC, the ESP boards on USB, the Raspberry Pi over SSH): plan, run on the PC, build and flash, train, compare with one process, default firmware back |
| `cmake/EdgeistFirmware.cmake` | `edgeist_firmware_options()` (all `EDGEIST_BOARD_*` settings), `edgeist_firmware()` and `edgeist_linux_firmware()` |
| `cmake/EdgeistEspIdf.cmake` | `edgeist_espidf_firmware()`: the same for a board on ESP-IDF or on the ESP8266 RTOS SDK, with the WLAN settings |

## Build

```bash
cmake --preset nucleo-h563zi-release && cmake --build --preset nucleo-h563zi-release
cmake --preset nucleo-f767zi-release && cmake --build --preset nucleo-f767zi-release
cmake --preset frdm-mcxn947-release && cmake --build --preset frdm-mcxn947-release
cmake --preset nucleo-n657x0-q-release && cmake --build --preset nucleo-n657x0-q-release
cmake --preset mcbstm32f200-release && cmake --build --preset mcbstm32f200-release
boards/esp32-thing-plus/tools/idf.sh build          # ESP-IDF v6.1, see its README
boards/codecell-c6/tools/idf.sh build                # the same for the ESP32-C6
boards/wemos-lolin32/tools/idf.sh build              # and for the Wemos LOLIN32 (ESP32)
boards/d1-mini-esp32/tools/idf.sh build              # and for the D1 Mini ESP32
boards/heltec-wifi-kit-8/tools/sdk.sh build          # ESP8266 RTOS SDK v3.4, see its README
cmake --preset raspberry-pi-zero-w-release && cmake --build --preset raspberry-pi-zero-w-release   # Linux, see its README
cmake --preset sipeed-m0s-dock-release && cmake --build --preset sipeed-m0s-dock-release           # BL616, Bouffalo's GCC, see its README
cmake --preset psoc-edge-e84-ai-release && cmake --build --preset psoc-edge-e84-ai-release         # PSOC Edge E84 AI Kit, see its README
```

Two boards need files of their vendor that the repository does not carry, because they are under
an end user licence or are binaries without source: three libraries of Infineon and the firmware
of the WLAN chip for the PSOC Edge E84 AI Kit, the four WLAN libraries of Bouffalo for the Sipeed
M0S Dock. Once after cloning, `python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py` and
`python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py` fetch them from the vendor's repository,
at the release the board was written for, and check every file against the board's
`drivers/fetched.sha256` (`common/tools/vendor_files.py`). Without them CMake stops and names the
script.

The firmware is `build/<preset>/boards/<name>/edgeist-<name>.elf` (plus `.bin`, `.hex`,
`.map`); a firmware on Espressif's SDKs is `build/<name>/edgeist-<name>.bin`; the program of a Linux
board is `build/<preset>/boards/<name>/edgeist-<name>`. The
settings (`EDGEIST_BOARD_APP`, `EDGEIST_BOARD_ARENA_BYTES`, network, cluster, ...) are the same
for every board; [`doc/stm32h563zi.md`](../doc/stm32h563zi.md) lists them. `EDGEIST_BOARD_APP`
chooses the application: `default`, `train_compare`, `sensors`, `camera`, or `custom` for one of
your own (`EDGEIST_BOARD_APP_SOURCES`, "Layers" above). A board on Espressif's
SDKs or with Bouffalo's WLAN adds `EDGEIST_BOARD_WLAN_SSID` and `EDGEIST_BOARD_WLAN_PASSWORD`.

## Adding a board

1. `boards/<name>/` with the directories above. Copy the closest existing board.
2. `board/board.c`: `board_init()` (clock at its maximum, MPU regions *before* the caches
   are enabled, millisecond tick, console UART with `setvbuf(stdout, NULL, _IONBF, 0)`,
   LEDs) and the other functions of `edgeist_board.h`.
3. `network/`: the three functions of `edgeist_netif.h`, or `NETWORK none` in
   `edgeist_firmware_options()`.
4. `startup/*.ld`: `FLASH`, `CHECKPOINT` (an even number of equal sectors), the symbols
   `__edgeist_checkpoint_start`, `__edgeist_checkpoint_end`, `__edgeist_flash_sector_size`
   and the `ASSERT`s of the existing scripts; heap and stack at least 16 KiB each.
5. `platform/<family>/` if the chip family is new: a `FlashDriver` (program unit at most
   64 bytes) with `ecc_errors()`, and a `CycleTimer`; a host test of its sector arithmetic.
6. `edgeist/board_platform.hpp` and two presets `<name>-debug`, `<name>-release` in
   `CMakePresets.json` (with `EDGEIST_TARGET_CPU_FLAGS` if the core is not a Cortex-M33).
7. Bring it up in stages: LED and console, then inference only
   (`-DEDGEIST_ENABLE_TRAINING=OFF`), `train_compare` against the PC, checkpoints across a
   reset, network. `doc/de/edgeist_boards_portierung.pdf` has the checklist and the
   debugging steps.
8. Make the board known to the tools, each of which has a table of its own today
   ([`doc/roadmap.md`](../doc/roadmap.md), section 3, proposes one description file per
   board instead): the name in the help text of `EDGEIST_BOARD` (`CMakeLists.txt`); for a
   cluster the budgets `CASE_BUDGETS`, `RAM_BUDGETS`, `PEER_RAM_BYTES` and, if it holds
   fewer than 16 connections, `MAX_NODES` in `examples/train_compare/cluster_test.py`,
   measured with a node firmware on the board, with a flash method of that script and an
   entry in a lab file (`examples/train_compare/lab_mixed.json`); for the control dashboard
   the board, its linker script and its link in
   `common/tools/control_dashboard/resources.py` and `timing.py`; a name under which it
   announces itself, if that differs from its directory, in `ANNOUNCED_NAMES` of
   `common/tools/net_addresses.py`.
9. Describe it: a `README.md` in its directory with what was measured on the board, a row
   in the table at the top of this page and in the lab table below, the lists of boards in
   the top-level `README.md`, and the German handbook (`doc/de/handbuch/10_setup_knoten.tex`).

A board on ESP-IDF (another ESP32 module or chip): copy `esp32-thing-plus/`, `wemos-lolin32/` or
`d1-mini-esp32/` (one plain LED) or `codecell-c6/`,
adapt `board/board.c` (LEDs, name), `network/network.c` (which interfaces, Ethernet MAC and PHY,
the WLAN transmit power the supply allows), `sdkconfig.defaults` (target, flash size, console;
on a chip with one core the task watchdog of the idle task off) and `partitions.csv` (a data
partition named `edgeist` for the checkpoints), and `tools/` (the two wrappers). `platform/esp32`
serves the Xtensa and the RISC-V chips alike; ESP-IDF needs the compiler of the chip
(`idf_tools.py install riscv32-esp-elf` for the RISC-V ones).

Another Linux board (a Raspberry Pi with more cores, another single-board computer): copy
`raspberry-pi-zero-w/`, adapt `board/board.c` (name, LED path), `network/network.c` (interface names)
and, for another processor, the CPU flags of a toolchain file in `cmake/toolchains/` with the sysroot
of its system. A board with a camera on Raspberry Pi OS takes `common/drivers/rpicam`.

Another ESP8266 board: copy `heltec-wifi-kit-8/`; `network/network.c` implements
`edgeist_netif_wlan.h` only. Mind the data RAM (its README): the arena, the stacks and a small
default model (`MODEL`/`TRAINABLE` of `edgeist_espidf_firmware()`) decide how much is left for the
packet buffers of TCP. A board with a display defines `board_display_rows()` (what it shows: the
classes the models of the network recognise) and, for its console, `board_status_line()`.

## Network

Every board with Ethernet does the same, from the main loop (`edgeist_net_poll()`); the ESP32
and ESP8266 boards do it on their WLAN from a task of their own
([`doc/networking.md`](../doc/networking.md)):

* **Address:** DHCP for as long as the link is up. Without an answer after three tries the
  board takes a link-local address (169.254.x.x, checked by ARP) and keeps asking; a DHCP
  address replaces it. A cluster node (`EDGEIST_BOARD_PEERS`) uses its static address, which
  must be free: when another device answers on it too, frames to it get lost and a session
  stops with a timeout (`tools/net_addresses.py check <address>` shows who answers).
  A lost link keeps the address: when the link is back, the board asks the DHCP server to
  confirm it, so TCP connections survive a short loss (a cable pulled and put back).
* **Link:** the driver checks the PHY every 100 ms. The MAC follows every change of speed or
  duplex mode, and a PHY that lost its configuration (auto-negotiation off after a reset of
  the PHY alone, seen on the NUCLEO-F767ZI) is set up again (`Network: PHY lost its
  configuration ..., autonegotiation restarted`). In half duplex the MAC repeats a frame
  after a collision.
* **Telling the laptop:** each new address is printed on the console (`Network: address
  10.42.1.7 (dhcp)`), and the board broadcasts one line to UDP port 7007 every 5 s:
  `edgeist board=NUCLEO-F767ZI ip=10.42.1.7 mac=02:ed:00:00:f7:67 via=dhcp link=ethernet echo=7 uptime=42`
  (a WLAN interface adds its signal, `link=wlan rssi=-52`).
* **Echo:** UDP and TCP port 7 send back what they receive (RFC 862).
* **Commands:** UDP port 7012 takes command lines for the application (`edgeist_net_command()`),
  which answers the sender (`edgeist_net_reply()`); the sensor and camera applications use it
  (`boards/common/tools/sensor_teach.py`).
* **Datagrams between boards:** an application sends up to 160 bytes to a UDP port of another
  board (`edgeist_net_datagram_send()`) and reads what arrives on a port of its own
  (`edgeist_net_datagram_open()`, `edgeist_net_datagram_receive()`); the sensor application sends
  the samples of a board that only collects to the board that processes them (UDP port 7014,
  [`../examples/sensors/README.md`](../examples/sensors/README.md)).
* **Stream:** on the socket stacks (ESP-IDF, ESP8266, Linux) an application can open a TCP port
  (`edgeist_net_stream_open()`, `EDGEIST_BOARD_STREAM_PORT` 7013) whose clients, up to four, all get
  its messages, a slow client skipping and holding up nobody; the announcement then says
  `stream=<name>:<port>`. The camera application sends every classified frame
  (`boards/common/tools/camera_stream.py`, [`../examples/camera/README.md`](../examples/camera/README.md)).
* **Status lines and results:** every board listens on UDP port 7010. A *status line* (UTF-8, at
  most 120 bytes) says what a test or an application is doing: it goes to `board_status_line()`,
  which prints it on the console of the ESP32 boards and of the boards with a display; the other
  boards ignore it. `edgeist_net_status(text)` sends one from the firmware (local hook and
  broadcast), `boards/common/tools/net_status.py "text"` from the PC, and the dashboards list
  them. A *result* is the class a model recognised (`edgeist_net_result(stream, label, per_cent)`,
  the line `class<TAB>stream<TAB>label<TAB>per cent`): the MCBSTM32F200 and the Heltec WiFi Kit 8
  show the newest result of every stream on their displays, in large letters, and **nothing
  else** (`boards/common/include/edgeist_results.h`, `boards/mcbstm32f200/README.md`, "Display").
  Until 2026-11-25 both displays logged every status line; that log is gone, with its code.

```bash
python3 boards/common/tools/net_discover.py           # table of the boards on the network
python3 boards/common/tools/net_discover.py --echo    # and the echo test of each
python3 boards/common/tools/net_echo.py 10.42.1.7 --tcp-bytes 2000000
```

The ports are `EDGEIST_BOARD_ECHO_PORT` (7), `EDGEIST_BOARD_ANNOUNCE_PORT` (7007) and
`EDGEIST_BOARD_STATUS_PORT` (7010); 0 turns each off. A laptop firewall must let UDP 7007 in. The network is served whenever the
application polls it; during the retraining and a checkpoint commit answers are late.

Measured on 2026-11-19 (laptop and boards on one switch, DHCP from the network):

| Board | Ping | UDP echo, 1024 bytes | TCP echo, 2 MB |
| --- | --- | --- | --- |
| NUCLEO-H563ZI | 0.15 ms | 0.50 ms per round trip | 6.8 MB/s |
| NUCLEO-F767ZI | 0.37 ms | 0.46 ms per round trip | 6.6 MB/s |
| NUCLEO-N657X0-Q | 0.15 ms | 0.45 ms per round trip | 7.3 MB/s |
| FRDM-MCXN947 | 0.20 ms | 0.52 ms per round trip | 4.0 MB/s (copy-mode driver) |
| MCBSTM32F200 | 0.15 ms | 0.48 ms per round trip | 4.0 MB/s (copy-mode driver) |

The ESP32 on a home router's WLAN (2.4 GHz, 2026-11-20): ping 2 to 180 ms (average 33 ms),
UDP echo 26 ms per round trip (100 of 100), TCP echo 143 KiB/s; the CodeCell C6 in the same WLAN:
UDP echo 21 ms (100 of 100), TCP echo 277 KiB/s; the Wemos LOLIN32: UDP echo 9.4 ms (100 of 100),
TCP echo 181 KiB/s; the D1 Mini ESP32: UDP echo 4.1 ms (100 of 100), TCP echo 282 KiB/s; the
Heltec WiFi Kit 8 (ESP8266): UDP echo 21 to
67 ms (100 of 100), TCP echo 165 KiB/s with its TCP window of two segments. The laptop's own WLAN
round trips to the router spread as widely (its power saving).

Losing the PHY configuration in the middle of a 20 to 30 MB TCP echo (BCR written to 0 through
the debugger) was tested on the NUCLEO-F767ZI, the NUCLEO-H563ZI and the MCBSTM32F200: the
link is back after about 3 s with the same address, and the transfer completes.

## Cluster over Ethernet

A cluster may also mix Ethernet boards, WLAN boards and PCs; what the network then needs is
in [`doc/networking.md`](../doc/networking.md), a PC and ESP32 cluster over WLAN in
[`esp32-thing-plus/README.md`](esp32-thing-plus/README.md).

Tested on 2026-11-19 with all five boards on one switch. Build one image per board from the
same peer list (static addresses; here the addresses DHCP had given the boards) and the same
split. A DHCP server can give such an address to another device later: by 2026-11-23 three of
these five answered with the MAC addresses of other devices, and a cluster on them lost its
frames. Check the addresses before you flash (`python3 boards/common/tools/net_addresses.py
check <address>...`, free ones with `net_addresses.py free 10.42.1`); the lab file now uses
10.42.1.240 to .244.

```bash
build/host-debug/examples/distributed_host/edgeist-make-mlp-model --layers 784,16,16,10 --seed 7 \
    --model build/cluster/mlp.hex --trainable build/cluster/mlp_trainable.hex
P="10.42.1.37:47000;10.42.1.40:47000;10.42.1.34:47000;10.42.1.38:47000;10.42.1.39:47000"
M=$PWD/build/cluster/mlp.hex; T=$PWD/build/cluster/mlp_trainable.hex
cmake --preset nucleo-h563zi-release -B build/cluster5/node0 "-DEDGEIST_BOARD_PEERS=$P" -DEDGEIST_BOARD_NODE_INDEX=0 \
    "-DEDGEIST_BOARD_SPLIT=1;2;3;4" -DEDGEIST_BOARD_MODEL=$M -DEDGEIST_BOARD_TRAINABLE=$T -DEDGEIST_BOARD_GATEWAY=10.42.1.254
# the same for nucleo-f767zi (index 1), nucleo-n657x0-q (2), frdm-mcxn947 (3, with
# -DEDGEIST_BOARD_ARENA_BYTES=131072) and mcbstm32f200 (4, with -DEDGEIST_BOARD_ARENA_BYTES=8192)
```

| Node | Board | Layers | Per session |
| --- | --- | --- | --- |
| 0 (coordinator) | NUCLEO-H563ZI | [0, 1) `Linear` 784→16 | owns the samples, prints the report, 889 frames sent |
| 1 | NUCLEO-F767ZI | [1, 2) ReLU | 266 frames, arena peak 772 bytes |
| 2 | NUCLEO-N657X0-Q (development boot) | [2, 3) `Linear` 16→16 | 266 frames, arena peak 1860 bytes |
| 3 | FRDM-MCXN947 | [3, 4) ReLU | 266 frames, arena peak 772 bytes |
| 4 | MCBSTM32F200 | [4, 6) `Linear` 16→10, `Softmax` | 241 frames, arena peak 1468 bytes |

* **Memory of a node.** Every node keeps the whole trainable image in SRAM (52008 bytes here)
  and one TCP receive window per peer (`(nodes - 1) * TCP_WND`, 23.4 KiB with five nodes). A
  worker's arena needs only 1 to 2 KiB, so the workers with little RAM are built with a
  smaller arena: the FRDM-MCXN947 overflows its 400 KiB by 2.7 KiB with the default 256 KiB
  arena, and the MCBSTM32F200 (128 KiB) uses 8 KiB and, in cluster builds only, a TCP window
  of two segments (`TCP_WND=2920` through `LWIP_DEFINITIONS`): 124264 of 131072 bytes.
* **Same result as one board.** From the factory weights the five boards and the same model
  on a single NUCLEO-F767ZI give the same losses (2.314 → 2.310 → 2.307, after training
  2.303) and the same predictions; so did the four-board cluster before.
* **Checkpoint on all boards:** two-phase commit in 1.7 to 1.8 s; after a reset every board
  loads the same generation (generations 1 to 4). Inference 2.4 to 2.7 ms and training 8.2 to
  8.7 ms per sample over the five boards (four boards: 1.7 and 6.8 ms).
* **Restarts:** a reset of the coordinator starts a new session in 5 to 7 s (the workers
  notice within seconds through TCP keepalive and reconnect); a worker at the end of the
  chain (MCBSTM32F200) and one in the middle (NUCLEO-F767ZI, coordinator reset 2 s later)
  were reset between sessions and joined the next one.
* **Found and fixed with five boards:** the first session stopped with `session handshake
  failed: Timeout` (the four-board test had seen it once): the MCBSTM32F200, reset once after
  it had connected, never finished connecting. A worker that was reset while it was connected
  stayed out for good: the lwip_tcp
  transport of the other nodes refused its new streams as a duplicate, because the old stream
  still counted as up on their side, and on the restarted node a stream that had been up for
  a moment and then broke was never tried again. Both are fixed
  (`distributed/transports/lwip_tcp/lwip_tcp.cpp`, host test `test_restart_during_connect`),
  and the coordinator now waits up to 30 s for each worker's answer to the session start
  (`NodeConfig::session_timeout_ms`, before 2 s): a worker answers only once its streams to
  all other nodes are up.
* **Tracing the transport:** `-DEDGEIST_BOARD_TRANSPORT_TRACE=ON` (off by default) makes the
  lwip_tcp transport print on the console what it does: connections made and accepted with
  their ports, links up and replaced, errors, drops and closes by the peer, and the first 30
  frames sent and received. On 2026-11-23 it showed the FRDM-MCXN947's connections to the
  NUCLEO-H563ZI aborted and reset again and again (`link error -13`, `-14`): another device
  answered on the H563's address.

## The lab at a glance: tools for the connected boards

What runs on the boards of the lab, and how, from this PC (2026-11-23: the five Ethernet boards
and the ESP32-POE-ISO bridge on the lab switch; the WLAN boards in the bridge's WLAN
`edgeist-lab`, the network of `common/wlan_credentials.cmake`):

| Board | Link | Flash | Console | Lab file name |
| --- | --- | --- | --- | --- |
| NUCLEO-H563ZI | Ethernet | ST's OpenOCD, `stlink-dap` | ST-LINK serial port, 115200 | `h563` |
| NUCLEO-F767ZI | Ethernet | ST's OpenOCD, `stlink` | ST-LINK serial port | `f767` |
| NUCLEO-N657X0-Q | Ethernet | into RAM in development boot (`nucleo-n657x0-q/tools/n6_load.sh`; stopped again with `openocd -f n6_ram.cfg -c n6_stop`), into flash with `n6_flash.sh` | ST-LINK serial port | `n657` |
| FRDM-MCXN947 | Ethernet | `frdm-mcxn947/tools/mcxn_flash.py` (pyOCD) | MCU-Link serial port | `mcxn` |
| MCBSTM32F200 | Ethernet, display | `mcbstm32f200/tools/flash.sh` (ULINK-ME) | RTT: `mcbstm32f200/tools/console.py` | `mcb` |
| PSOC Edge E84 AI Kit | WLAN | `psoc-edge-e84-ai/tools/flash.sh` (KitProg3) | KitProg3 serial port | `psoc` |
| ESP32 boards, CodeCell C6 | WLAN | `<board>/tools/idf.sh -p <port> flash` | `<board>/tools/console.py` | `thingplus`, `lolin32`, `d1mini`, `c6` |
| Heltec WiFi Kit 8 | WLAN, display | `heltec-wifi-kit-8/tools/sdk.sh -p <port> flash` | `tools/console.py` | `heltec` |
| Raspberry Pi Zero W | WLAN | over SSH: `raspberry-pi-zero-w/tools/pi.sh` | SSH | `pi` |
| Sipeed M0S Dock | WLAN | `sipeed-m0s-dock/tools/flash.py` (boot ROM over USB, no key) | `sipeed-m0s-dock/tools/console.py` (the firmware's USB serial port) | `m0s` (`cluster_test.py` flashes it with `"flash": "bouffalo"`; not as the coordinator) |
| Olimex ESP32-POE-ISO (bridge, not a node) | Ethernet and the WLAN access point `edgeist-lab` | `esp32-poe-iso/tools/idf.sh -p <port> flash` (CH340T; the Thing Plus has a CH340 too: check `read-mac`) | `common/tools/esp_console.py --port <port>` | none |

| To | Run |
| --- | --- |
| see which boards are in the network | `python3 boards/common/tools/net_discover.py` |
| check that nobody else answers on the cluster's fixed addresses | `python3 boards/common/tools/net_addresses.py check --lab examples/train_compare/lab_5boards.json` (free ones: `net_addresses.py free 10.42.1`) |
| watch the lab in the browser: nodes (Ethernet, WLAN, USB), the model, who infers and who retrains, the training | `python3 boards/common/tools/edgeist_dashboard.py`, then `http://127.0.0.1:8090` |
| configure a test in the browser (a model, the boards that run it, the layers of each), see whether every node fits its board, build the test and run it on the boards | `python3 boards/common/tools/control_dashboard/control_dashboard.py`, then `http://127.0.0.1:8091` ([README](common/tools/control_dashboard/README.md)) |
| put a demonstration together (which boards read sensors, which run the model, which show the result), flash it and teach it from the browser | `python3 boards/common/tools/demo_dashboard/demo_dashboard.py`, then `http://127.0.0.1:8092` ([README](common/tools/demo_dashboard/README.md)) |
| send a status line into the network (the dashboards list it), or a class to try a display | `python3 boards/common/tools/net_status.py "text"`, `python3 boards/common/tools/net_status.py --result 93 Kippen` |
| train on the PC, split the network, retrain only the head on a board | [`examples/showcase`](../examples/showcase/README.md) |
| one model over all boards and the PC, compared bit for bit with one process | `python3 boards/common/tools/distribute_model.py` (PC, ESP boards, Pi) |
| a model of `examples/train_compare` distributed over the boards and compared with the PC | `python3 examples/train_compare/cluster_test.py --lab examples/train_compare/lab_5boards.json --skip mcb` |

The lab files `examples/train_compare/lab_5boards.json` (the Ethernet boards, 10.42.1.x) and
`lab_mixed.json` (every board) name the probes, serial ports and addresses; the dashboard reads
them to find the boards on USB. The serial numbers of the probes and the MAC addresses in them are
placeholders: a lab keeps its own in `examples/train_compare/lab.local.json`, which Git ignores and
every tool lays over the lab files (`common/tools/lab_file.py`; `lab.local.json.example` is a
start). The cluster firmware takes the fixed addresses of the lab file
(10.42.1.240 to .244: nobody else answered on them on 2026-11-23, while other devices had taken
.37, .39 and .40 of the earlier ones); `cluster_test.py` and the showcase check them before
they flash and stop on a conflict. After a test every board gets its default firmware back; the
NUCLEO-N657X0-Q ran in RAM, so its own firmware starts again only in flash boot (BOOT1 back to
1-2, then RESET).

**Ethernet and WLAN in one network.** The Olimex ESP32-POE-ISO on the lab switch opens the WLAN
`edgeist-lab` and bridges it to the Ethernet ([`esp32-poe-iso`](esp32-poe-iso/README.md)): a WLAN
board that joins it gets an address of the lab network (10.42.1.x) and is in the network of the
Ethernet boards and the PC, as `lab_mixed.json` needs (its fixed addresses: 10.42.1.240 to .251).
Since 2026-11-23 `common/wlan_credentials.cmake` names its SSID and password (from
`esp32-poe-iso/bridge_credentials.cmake`), and a WLAN board joins it when it is built and flashed
again: so far the SparkFun Thing Plus, the LOLIN32, the PSOC Edge E84 AI Kit and the Sipeed M0S
Dock (the Raspberry Pi takes it from a new SD card image, `raspberry-pi-zero-w/tools/sd_image.py`,
or with `nmcli` over SSH). The phone hotspot's SSID and password are kept in
`common/wlan_credentials.hotspot.cmake`: copied over `wlan_credentials.cmake`, the next build goes
back to the hotspot. The first cluster of Ethernet and WLAN boards ran through it on 2026-11-23:
three boards on each side, MobileNetV1 and an LSTM PASS against the PC
([`examples/train_compare`](../examples/train_compare/README.md)). A WLAN router in
access-point mode with the same SSID will replace the bridge.
