# Sipeed M0S Dock (Bouffalo Lab BL616)

Edgeist firmware for the Sipeed M0S Dock: the M0S module with Bouffalo Lab's BL616 on a small
carrier with a USB-C connector, two LEDs and a BOOT key. The first board with a Bouffalo chip and
the second with a RISC-V core; unlike the ESP32-C6 of the CodeCell C6 the core has an FPU. Same
application and settings as the other boards; see [`../README.md`](../README.md).

| | |
| --- | --- |
| Chip | BL616 (QFN32 in the M0S module): one T-Head E907 core (RV32IMAFC, **single-precision FPU**, caches) at **320 MHz**, 320 KiB OCRAM + 160 KiB WRAM, 4 MiB SPI NOR flash in the module, 40 MHz crystal |
| Radio | WLAN 802.11ax (WLAN 6), 2.4 GHz; Bluetooth LE 5; IEEE 802.15.4 (Thread, Zigbee); antenna on the module |
| USB | USB-C to the chip's own USB 2.0 controller (high speed). The firmware is a USB serial device of its own (`1209:0001`, "Edgeist M0S Dock", `/dev/ttyACM*`); the boot ROM's download mode is another one (`349b:6160`, "Bouffalo CDC"). The board has no USB-UART chip and no debug probe |
| LEDs | two red LEDs, lit when low: GPIO 27 (`BOARD_LED_OK`: done) and GPIO 28 (`BOARD_LED_NETWORK`: no network; `BOARD_LED_ERROR` blinks it at 4 Hz) |
| Keys | BOOT (GPIO 2, high while pressed: the boot ROM's download mode when held at power-on); no reset key: unplugging restarts |
| UART0 | GPIO 21 TX, GPIO 22 RX (beside the USB connector), 115200 8N1: the console before the USB device runs, and fault reports |
| Toolchain | Bouffalo Lab's `riscv64-unknown-elf-gcc` 14.3.0 with Picolibc (builds 32-bit code; Release with `-O2`, see "Speed"), CMake, Ninja; `bflb-mcu-tool` 1.10.0 for flashing |

Edgeist runs on FreeRTOS 10.6.2 (Bouffalo's RISC-V port, CLIC vectors), from the XIP flash through
the cache, with data and stacks in the OCRAM. The network is the WLAN of the chip as a station,
with Bouffalo's WLAN stack (lwIP 2.1.2 with its socket API, the closed MAC software, the WLAN
manager fhost, wpa_supplicant 2.10, mbedTLS 3.6.5): the network layer and the cluster transport
are those of the ESP32 and Linux boards (`boards/common/network/sockets`, `posix_tcp`), the station
is `boards/common/network/bouffalo`.

```bash
python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py   # once after cloning, see "Third-party code"
cmake --preset sipeed-m0s-dock-release
cmake --build --preset sipeed-m0s-dock-release
python3 boards/sipeed-m0s-dock/tools/flash.py build/sipeed-m0s-dock-release/boards/sipeed-m0s-dock/edgeist-sipeed-m0s-dock.flash.bin
python3 boards/sipeed-m0s-dock/tools/console.py --reset --until "Network: address"
```

**Status (2026-11-23, on an M0S Dock in the WLAN of a phone hotspot):**

| Test | Result |
| --- | --- |
| Default application | core 320 MHz, flash 80 MHz: inference 0.71 to 0.74 ms, retraining 2.6 to 2.7 ms per sample (MNIST, 5 of 5 correct); with the WLAN joining beside it 0.68 to 0.72 ms and 2.7 to 3.1 ms. Before the speed-ups of 2026-11-23 2.5 and 6.6 ms (see "Speed") |
| Checkpoints (SPI NOR flash, 4 KiB sectors) | commit in 94 to 129 ms; slots A and B in turn across resets, power cycles and every flashing (generations 2 to 11; with the flash at 80 MHz generations 27 to 41, two power cycles among them) |
| Flashing | 1.08 MB in 12.4 s through the boot ROM, without a key (`flash.py`); after a power cycle as well |
| `train_compare` (MobileNetV1, fp32) | `compare.py`: **PASS**, 8 and 49 of 64 correct before and after training, as on the PC; 18.2 ms per sample (19.7 with the flash at 40 MHz, 79 before the speed-up; with the same output and parameter bits; firmware without WLAN, see "Applications") |
| WLAN (2.4 GHz, channel 1, WPA2/WPA3 transition mode) | joins with WPA3 (SAE) and with WPA2; DHCP; address announcement (`net_discover.py`, RSSI −39 to −78 dBm); ping 99 of 100 (1 KiB, as from the laptop to the hotspot itself); `net_echo.py`: TCP 256 KiB at 103 to 219 KiB/s **PASS**, UDP 0 wrong but 1 to 4 of 100 lost over the hotspot (FAIL by the tool's count, see "Tested on 2026-11-23") |

## Layout

As every `boards/<name>`: hardware here, the rest shared. Everything is written by hand; no
Bouffalo tool (Dev Cube, the SDK's Kconfig and make files, its devicetree) is used.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the vendor libraries and `edgeist_firmware()` of `boards/common/cmake/EdgeistFirmware.cmake`; `EDGEIST_BOARD_WLAN` (default ON) | no |
| `startup/sipeed_m0s_dock.ld` | memory layout: boot header, firmware in the XIP flash, checkpoints, OCRAM, WRAM (see "Memory"); the list of C++ constructors under Picolibc's names | no |
| `startup/start.S`, `system.c`, `interrupt.c` | reset code (stack, `.data`, `.bss`, FPU, TLS of Picolibc, C++ constructors), CLIC set-up, exceptions and interrupts to FreeRTOS's trap handler | no |
| `startup/fw_header.c` | the boot header the boot ROM reads (flash and clock configuration of the ROM); `tools/fw_image.py` completes it | no |
| `startup/syscalls.c` | what Picolibc needs: console streams, `__errno()` for Bouffalo's code, the C library's lock, the environment of `getenv()` (libstdc++'s emergency pool off, see 13 under "What the bring-up found") | no |
| `startup/libc_string.c` | `memcpy()`, `memmove()`, `memset()` in words, in place of Picolibc's byte loops (see "Speed") | no |
| `board/board.c` | the flash first (`board_flash_init()`), clocks (crystal, WLAN PLL, core 320 MHz), LEDs, UART0, the WLAN blocks, fault reports kept across the restart, restart (`board_reset()`) and why the chip started (`Reset:`, see "Restarts and fault reports"), the board's `edgeist_board.h` | no |
| `board/board_rtos.c`, `FreeRTOSConfig.h` | FreeRTOS: the main task, the hooks | no |
| `board/board_flash.c` | the flash: Bouffalo's flash driver (quad I/O), the measurement of the read timing and 80 MHz (from RAM, see "Speed"), the operations for the checkpoints (interrupts off while it writes) | no |
| `board/board_heap.c` | Bouffalo's heap interface (`kmalloc()`) on Picolibc's `malloc()` | no |
| `board/usb_console.c`, `usb_config.h` | the console as a USB serial device (CherryUSB, CDC ACM); 1200 and 2400 baud as requests to restart | no |
| `network/network.c`, `rf_params.c` | `edgeist_netif_wlan.h`; the RF parameters of the board (written by hand, see there) | no |
| `edgeist/board_platform.hpp` | `platform/bl616`: `FlashDriver`, `CycleTimer` | only the selection |
| `drivers/bouffalo_sdk/` | the parts of Bouffalo SDK 2.3.39 the firmware compiles (see "Third-party code") | no |
| `drivers/bouffalo_config.h`, `bouffalo_wlan.cmake`, `bouffalo_compat/` | the SDK's configuration options set by hand (instead of its Kconfig), the WLAN stack's build, three stand-ins (see "WLAN") | no |
| `tools/fw_image.py`, `flash.py`, `console.py` | the flash image, flashing through the boot ROM, the console | no |

The Edgeist side: `platform/bl616` (flash driver on the board's flash functions, the core's cycle
counter) and `boards/common/network/bouffalo` (WLAN station `edgeist_net_bouffalo.c`, the POSIX
functions Picolibc leaves to the system `edgeist_net_posix.c`, the POSIX networking headers on lwIP
`posix/`, the operating-system primitives of the socket services `edgeist_net_os_freertos.c`).

## Applications

* `default`: as on every board (inference, retraining, checkpoint), with the WLAN.
* `train_compare`: `-DEDGEIST_BOARD_APP=train_compare -DEDGEIST_BOARD_CASE_DIR=<case>`
  ([`../../examples/train_compare/README.md`](../../examples/train_compare/README.md)). As a single
  device best with `-DEDGEIST_BOARD_WLAN=OFF`: the console then keeps 64 KiB in the WRAM, the whole
  log of a run (37 KiB with the MobileNet case, 16 KiB of it within the first evaluation), so that
  `capture_log.py` may open the port after the board has started. The run starts after every
  flashing and every restart:

  ```bash
  cmake --preset sipeed-m0s-dock-release -B build/sipeed-m0s-dock-train-compare \
        -DEDGEIST_BOARD_APP=train_compare -DEDGEIST_BOARD_CASE_DIR=build/train_compare/mobilenet -DEDGEIST_BOARD_WLAN=OFF
  cmake --build build/sipeed-m0s-dock-train-compare
  python3 boards/sipeed-m0s-dock/tools/flash.py build/sipeed-m0s-dock-train-compare/boards/sipeed-m0s-dock/edgeist-sipeed-m0s-dock.flash.bin
  python3 examples/train_compare/capture_log.py --port /dev/serial/by-id/usb-Edgeist_Edgeist_M0S_Dock_*-if00 --out board.log
  ```

## Setup (once)

1. **Toolchain:** Bouffalo Lab's GCC 14.3.0, release `default` of
   https://github.com/bouffalolab/toolchain (Linux x86-64, `riscv64-unknown-elf`), unpacked to
   `~/bouffalo/gcc-riscv-14.3.0` (or `EDGEIST_RISCV_GCC_DIR` = its `bin/`; see
   `cmake/toolchains/riscv64-unknown-elf-gcc.cmake`).
2. **Flash tool:** `bflb-mcu-tool` 1.10.0 from PyPI in a virtual environment of its own:

   ```bash
   python3 -m venv ~/bouffalo/venv-bflb
   ~/bouffalo/venv-bflb/bin/pip install bflb-mcu-tool==1.10.0
   ```

   With Python 3.13 its `bflb_eflash_loader` imports `telnetlib`, which Python 3.13 removed; an
   empty module `~/bouffalo/venv-bflb/lib/python3.13/site-packages/telnetlib.py` is enough (the
   tool uses it only for flashing over the network). `flash.py` finds the tool there
   (`BFLB_MCU_TOOL_PYTHON` for another Python).
3. **Serial ports:** your user in the group of `/dev/ttyACM*` (`dialout`). ModemManager, if it
   runs, must leave the board alone (it probes new serial ports).
4. **WLAN:** `boards/common/wlan_credentials.cmake` (see [`../README.md`](../README.md),
   "Network"), or `-DEDGEIST_BOARD_WLAN_SSID=... -DEDGEIST_BOARD_WLAN_PASSWORD=...`.

## Flashing and the console

The firmware image (`edgeist-sipeed-m0s-dock.flash.bin`, made by `tools/fw_image.py` after every
build) is the 4 KiB boot header followed by the firmware, for flash offset 0. The boot ROM checks
the header (CRC-32s, the SHA-256 of the image) and maps the flash from offset 0x1000 at
0xA0000000.

`tools/flash.py <image>` writes it through the boot ROM's download mode over USB and needs no key
while an Edgeist firmware runs: it opens and closes the firmware's serial port at 1200 baud, the
firmware erases its boot header and restarts, the boot ROM finds no image and waits in its download
mode, the script writes the image (and the header with it), checks it and the chip starts the new
firmware. With another firmware on the chip (the factory one): hold BOOT, plug the cable in, release
BOOT; the script waits for the ROM. `flash.py --backup <file>` reads the whole 4 MiB first (the
factory firmware of the lab's board: `build/sipeed-m0s-dock-factory-flash.bin`).

`tools/console.py` prints what the firmware writes; `--reset` restarts the chip first (the port
opened and closed at 2400 baud), `--until <regex>` stops at a line, `--log <file>` keeps it.
The firmware keeps what it writes while no host has the port open: 16 KiB, 64 KiB without WLAN.
Any serial terminal works as well (115200 8N1; the speed means nothing to a USB serial port, but
1200 and 2400 do, see above).

Only the closing of the port at 1200 or 2400 baud counts. Linux keeps the last speed of a port
number and opens the port with it again, also when another device comes back under that number;
a program that opens the port and closes it without setting a speed of its own (`cat`, a probe)
right after a 1200-baud touch would otherwise send the board into the download mode.

## Restarts and fault reports

After the banner the firmware says why the chip started and, if its last run ended in a fault,
gives the report of that fault:

```
Sipeed M0S Dock (BL616): core 320 MHz, crystal 40 MHz, flash JEDEC 1660c8, console USB serial port
Reset: software (after a fault, its report below) [reset recorder 0x00, HBN events 0x00]
Last run ended with:
*** Exception: load access fault (mcause 0x38000005) at pc 0xa00038a8, address 0x00000000, ra 0x00000000
Flash: quad I/O at 80 MHz (read timing: ...)
```

| How the chip started | `Reset:` | reset recorder | HBN events |
| --- | --- | --- | --- |
| cable plugged in (power cycle) | `power-on` | 0x7d | 0x1a |
| `tools/console.py --reset` (2400 baud) | `software (USB 2400 baud: tools/console.py --reset)` | 0x00 | 0x00 |
| `tools/flash.py` (1200 baud; the boot ROM restarts the chip after writing) | `software (USB 1200 baud: flashed through the boot ROM, tools/flash.py)` | 0x30 | 0x00 |
| after a fault (exception, FreeRTOS assertion, stack overflow, `exit()`) | `software (after a fault, its report below)` | 0x00 | 0x00 |
| the watchdog (the firmware does not use it; seen with a test firmware) | `watchdog` | 0x08 | 0x01 |

All measured on the lab's board (2026-11-23). The chip records a reset in two registers that keep
their bits until they are cleared: the reset recorder of the GLB (`reset_sts0` bits 0 to 6:
`ana_powb`, `ext_rst_n`, `pds_reset`, `wdt_rst_n`, `cpu_porst_n`, `sys_reset_n`,
`cpu_sys_rstreq_n`; `GLB_Get_Reset_Reason()`) and the reset events of the HBN domain (`HBN_GLB`
bits 7 to 11: watchdog, power-on, software, chip enable pin, brown-out; `HBN_Get_Reset_Event()`).
`board_init()` reads both before anything else and clears them. The firmware restarts the chip
with the software power-on reset (`GLB_SW_POR_Reset()`, as Bouffalo's `bl_sys_reset_por()`), which
leaves no bit in either. So `board_reset()` leaves a note of why (2400 baud, 1200 baud, a fault) in
the last 16 bytes of the HBN domain's RAM (0x20010FF0, uncached, aligned words only), which keeps
them through every reset but a power cycle, the boot ROM's download mode and flashing included (the
WLAN driver keeps its RF parameters in the same RAM, at 0x20010600). The next `board_init()` takes
the note and clears it. A valid note names the start; without one the bits do, power-on first (a
power cycle sets the watchdog's and the brown-out's bits as well). Not seen on the board: a
brown-out (`brown-out (the supply fell below 2.4 V)`: the HBN event without power-on) and the chip
enable pin (`chip enable pin`; the M0S Dock has no key for it). `system reset (no note: ...)` would
be the boot ROM after flashing from a firmware without the note, `software (no note from this
firmware: ...)` a software reset by other code. The first start after a firmware that never cleared
the bits shows those of every reset since the power cycle (on the lab's board 0x7d and 0x1a:
`power-on`).

A fault report goes to UART0 at once (polling, interrupts off) and into `.noinit`, a RAM section the
start-up code does not clear; after 2 s of the blinking error LED the chip restarts, and the next
`board_init()` prints the report on the USB console, once. The data cache writes back, and the
reset drops what it has not written to the RAM yet: `board_console_panic()` writes the report back
at once (`csi_dcache_clean_range()`), `board_reset()` the whole cache before the reset (see 14
under "What the bring-up found").

Open (to do): the report of an exception in a task shows `ra 0x00000000`. FreeRTOS's trap handler
(`portASM.S` of Bouffalo's port) gives `exception_entry()` only `mcause`; the task's registers are in
the frame it saved on the task's stack (`portcontextSAVE_CONTEXT_INTERNAL`, `ra` two words above its
start), from which `startup/interrupt.c` could take `ra`. An exception before the scheduler
(`early_exception()`) reports its `ra` already.

## WLAN

`edgeist_net_init()` starts Bouffalo's WLAN stack with the steps of the SDK's own start-up records
(which this firmware does not run: it has no SYSINIT task): the driver's event loop (run in
FreeRTOS's timer task), the RF calibration (the board's `rf_params.c` and the chip's eFuses), the
MAC software's task, lwIP's thread, fhost and the WLAN manager; it waits for the two to report.
The station then joins the WLAN of the build (WPA2 or WPA3, PMF capable); after a loss the WLAN
manager joins again by itself, and the service task asks it again when it has been silent for
30 s. `board_init()` powers the WLAN blocks and gives their interrupt to the MAC software.

Three stand-ins in `drivers/bouffalo_compat/`: `sysinit.h` (the SDK's start-up records, here
empty), `mbedtls_exp_mod.c` (mbedTLS's modular exponentiation for wpa_supplicant's WPA3: the SDK's
port takes it from its hardware accelerator, which this build leaves out; the port's software
implementation instead) and `fhost_printf.c` (see below). mbedTLS runs in software; its entropy is the
random generator of the chip's security block (`CONFIG_MBEDTLS_ENTROPY_POLL`).

What the WLAN stack needs besides its sources (`drivers/bouffalo_wlan.cmake`, `bouffalo_config.h`,
the linker script), each found on the board (see "What the bring-up found"):

* the MAC software's link-time switches `__macsw_conf_plat_dma_enable = 1` and
  `__macsw_conf_bl_wifi_ps_enable = 0`, as in Bouffalo's linker script;
* lwIP's heap and pools in the WRAM (lwIP's `SHAREDRAM` section), and `LWIP_TCPIP_FORCE_TX_COPY`:
  the driver sends only data that lie in the WRAM;
* the WRAM wholly for the WLAN (`__LD_CONFIG_EM_SEL = 0`: no exchange memory for Bluetooth).

**The password stays off the console.** Bouffalo's WLAN manager (libfhost, a binary) prints every
command it gives to wpa_supplicant, the network's password among them. The firmware links a copy
of the library in which `printf()` is `bouffalo_fhost_printf()` (made by `objcopy --redefine-sym` in
the build directory); that function prints such a line up to the name of the setting
(`Exec psk <hidden>`). The credentials come from the local `boards/common/wlan_credentials.cmake`
and end up in the generated header of the build directory and in the firmware image, as on every
WLAN board.

**How the laptop reaches the board.** Since the afternoon of 2026-11-23 the lab's WLAN boards join
`edgeist-lab`, the access point of the lab bridge (`boards/esp32-poe-iso`, an ESP32 on the lab switch;
WPA2 only), which joins the WLAN and the lab's Ethernet on layer 2: the board gets its address by
DHCP from the lab's router (10.42.1.57 on 2026-11-23), and the laptop reaches it over its Ethernet
(`enp2s0f0`), as it reaches the Ethernet boards; the announcements cross the bridge as well. Measured
there: ping 20 of 20 (5.8 ms on average, at most 12.1 ms), `net_echo.py` UDP 50 of 50 datagrams of
1 KiB (9.1 ms per round trip). The measurements of this README were made before, in a phone's hotspot
(WPA2/WPA3, DHCP 10.106.159.x), which the laptop joined with its own WLAN (`wlp3s0`);
such a hotspot switches itself off after a while without clients (the board then reports
`network not found`). Its credentials are kept in the local `boards/common/wlan_credentials.hotspot.cmake`:
copied over `wlan_credentials.cmake`, a new build joins the hotspot again.

## Memory

| Region | Size | Use |
| --- | --- | --- |
| Flash 0x000000 | 4 KiB | boot header |
| Flash 0x001000 (XIP 0xA0000000) | 3 MiB − 4 KiB | firmware |
| Flash 0x300000 (XIP 0xA02FF000) | 1 MiB | checkpoints (A/B slots, `CHECKPOINT` of the linker script) |
| OCRAM 0x62FC0400 (cached) | 319 KiB | code that must not run from the flash, data, stacks, FreeRTOS, lwIP, the heap |
| WRAM 0x23010000 (uncached) | 160 KiB | the WLAN: the MAC's buffers, lwIP's heap (64 KiB) and pools (151 KiB in all); without WLAN the console's 64 KiB buffer |

**As a node of a cluster** (built and sized on 2026-11-23, not yet run in a cluster): the WLAN, lwIP,
mbedTLS and the services took at most 54,588 bytes of the OCRAM heap (the highest break of `sbrk()`
after a WPA3 join and 1 MB of TCP echo; measured on the board). A `train_compare` node with WLAN
(MobileNetV1, node 1 of 2, arena 49,152 bytes; `build/sipeed-m0s-dock-node-measure`, built with
`-O2` on 2026-11-23) leaves a heap region of 158,432 bytes: for arena, trainable image and the
runtime's tables 158,432 + 49,152 + 2,600 − 54,588 − 4,096 (margin) = **151,500 bytes** (152,252
with `-Os`). lwIP's buffers lie in the WRAM: its heap (64 KiB) holds what is sent, the WLAN
driver's receive buffers what arrives (window 17,520 bytes per connection); in the OCRAM another node
costs only its socket's mailbox and semaphore (about 430 bytes, from the code). The cluster can have up
to **8 nodes**: lwIP has 16 sockets, the services take up to 8, the cluster's listener one and a peer
that restarts one more. lwIP's TCP connections are sized as on the lwIP boards: 10, nodes + 3 above
seven nodes (Bouffalo's lwipopts.h keeps lwIP's 5). Flash for a case: 3,141,632 bytes of firmware
region minus 1,163,272 bytes of code of a node (its image of 1,212,416 bytes without the 4 KiB boot
header and the 45,048 bytes of case files) minus 16 KiB = **1,961,976 bytes** (2,080,392 with `-Os`).
The flash at 80 MHz (see "Speed") costs that node 1,232 bytes of heap (its set-up runs from the RAM:
heap region 157,200 bytes) and 1,904 bytes of code (image 1,214,320 bytes): by the same sums
150,268 bytes of RAM and 1,960,072 bytes of flash. Since the C++ constructors run (13 under "What
the bring-up found"), the same node takes no more heap (heap region 157,200 bytes, nothing allocated
before `main()`) and 80 bytes more flash (image 1,214,400 bytes): by the same sums 150,268 bytes of
RAM and 1,959,992 bytes of flash. The reason of every start (see "Restarts and fault reports")
takes 48 bytes of heap (two of Bouffalo's ROM wrappers in the RAM and 6 bytes of data, rounded up:
heap region 157,152 bytes) and 976 bytes of flash (image 1,215,376 bytes): by the same sums
**150,220 bytes** of RAM and **1,959,016 bytes** of flash, the budgets the cluster tools use
(`examples/train_compare/cluster_test.py`).

## Speed

Measured on 2026-11-23 with the core's cycle counter, in a benchmark built into the default
application for a few runs (`kernels::matvec` 10 × 784 in fp32, 20 calls; the string functions on
4 KiB, 10 calls), and with the times the applications print. The results are the same bits before and
after: the benchmark's outputs, every output and parameter line of `train_compare` (all but the
time lines of its log equal those of the run before the change). The last column: the same in the
afternoon, after the flash went from 40 to 80 MHz (see "The flash at 80 MHz" below).

| | before | after | flash at 80 MHz |
| --- | --- | --- | --- |
| `matvec`, weights in the OCRAM | 85.9 cycles per multiply-add | **20.3** | 20.5 |
| `matvec`, weights in the XIP flash | 163.9 | 97.2 | **57.2** |
| `memcpy()` | 6.0 cycles per byte | 0.72 (2.3 from another offset in a word) | |
| `memset()` | 4.0 cycles per byte | 0.40 | |
| Default application without WLAN: inference, retraining per sample | 2.5 ms, 6.7 ms | 0.77 to 0.83 ms, 2.9 to 3.0 ms | **0.71 to 0.74 ms, 2.6 to 2.7 ms** |
| `train_compare` MobileNetV1: inference, training per sample | 78.7 ms, 79.5 ms | 19.7 ms, 20.3 ms | **18.2 ms, 18.4 ms** |

Three causes, three changes:

* **A call per element.** The kernels read every float element through the codecs of
  `runtime/src/layers/typed_access.hpp`, which copy its four bytes with `__builtin_memcpy` from a
  `std::byte` pointer of unknown alignment. GCC 14 has no tuning for the E907; its default one
  (rocket) takes misaligned accesses for slow, and at `-Os` it copied the element with a call of
  `memcpy()`: two calls per multiply-add. The E907 loads and stores misaligned words in the cached
  memory in hardware (`mxstatus.MM`, `startup/system.c`), as fast as aligned ones (4,000 `flw` at
  the offsets 0, 1 and 2 of a word: 4.0 to 4.2 cycles each). `-mtune=thead-c906 -mno-strict-align`
  (the presets' `EDGEIST_TARGET_CPU_FLAGS`, and the default of
  `cmake/toolchains/riscv64-unknown-elf-gcc.cmake`) says so: the element is one load. The tuning of
  T-Head's C906 differs from the default only there and in the cost of a division; the runtime's
  kernels compile to the same code otherwise.
* **Picolibc built for size.** Bouffalo's toolchain builds Picolibc 1.8.10 for size in every variant
  (`__PREFER_SIZE_OVER_SPEED`): its `memcpy()`, `memmove()` and `memset()` move a byte per pass of a
  loop. `startup/libc_string.c` moves words (Bouffalo's SDK replaces them too, with NuttX's).
* **`-O2`.** Release builds are `-O2` instead of `-Os`, as Bouffalo's SDK builds its code and as the
  ESP-IDF boards build theirs: 13 % faster on MNIST, 23 % on MobileNetV1 (25.5 ms per sample with
  `-Os` and the two changes above), for 118 KB more code and 752 bytes less heap (see "Memory"). The
  vendor code is compiled with `-fno-builtin`, as in the SDK: `-O2` would otherwise turn the loop of
  Bouffalo's `arch_memset()`, which runs from the RAM while the flash is busy, into a call of
  `memset()` in the flash (checked: no code in the RAM calls a function in the flash that it did not
  call before).

**Misaligned only in the cached memory.** In the uncached memory (every address `0x2xxxxxxx`: the
peripherals, the WRAM with the WLAN's buffers, the uncached view of the OCRAM) a misaligned access is
a fault: a test that loads an aligned word through `0x22FC....` goes on, one with a misaligned word
raises an exception (`load address misaligned`), and the firmware restarts after its report (see
"Restarts and fault reports"). With `-mno-strict-align` for all code the firmware restarted at the
WLAN's first scan, when the vendor code read the access points' frames in the WRAM. So only the
Edgeist code is compiled for misaligned accesses (its tensors lie in the cached OCRAM and in the
flash); the vendor code and the board's own C code keep `-mstrict-align` (`CMakeLists.txt`), and
`libc_string.c` accesses aligned words only: a source at another offset in a word than the
destination is read in aligned words and shifted into place.

What stays: the FPU of the E907 is hardly pipelined (a chain of dependent `fadd.s` takes 4.5 cycles
each, two chains side by side 3.7), and the kernels add in a fixed order, one sum per output and
without fused multiply-add: that keeps the results the same bits on every board. A dot product with
both operands loaded by `flw` takes 18.2 cycles per multiply-add here; the kernels take 20.3 (GCC
loads the elements as integers and moves them, `lw` and `fmv.w.x`).

**The flash at 80 MHz.** The boot ROM reads the flash as the boot header says: two data lines (dual
output, command 0x3B) at 40 MHz from the crystal. Bouffalo's flash driver (`bflb_flash_init()`)
switches it to four lines (quad I/O, command 0xEB with continuous read, from its table of flashes
by JEDEC ID) when the firmware starts; until 2026-11-23 the firmware stopped there and read the
flash with four lines at 40 MHz (this README said two lines: that was the ROM; registers read on the
board). Weights that the kernels read from the XIP flash cost 97 cycles per multiply-add instead of
20 (the 31 KB of the default model's trainable image are more than the data cache holds), and with
its 40 KB model copied into the OCRAM `train_compare` took 17.2 instead of 19.7 ms per sample.

`board_flash_init()` (`board/board_flash.c`, the first thing `board_init()` does) now continues as
Bouffalo's SDK does after the start (`board_set_flash_80m()` in `bsp/board/bl616dk/board_flash_psram.c`):
it measures the read timing and sets the flash clock to 80 MHz, the WLAN PLL's 80 MHz output. The
measurement raises the flash clock in 29 steps from 27.8 to 125 MHz (three outputs of the PLL with
their dividers, and the PLL's fractional divider moved between the steps) and reads the boot header
with four lines at each step; the period of the first step at which its CRC-32 no longer matches
tells how late the flash's data arrive. From it the controller samples the data 1 or 1.5 clocks
after the edge at 80 MHz, or the data lines get a delay (up to 3 steps, then the clock line as well)
until a new measurement says 1.5 clocks; if nothing fits, the flash stays at 40 MHz. On the lab's
board the first failure comes at 22 to 23 ns, with two delay steps at 25 ns: 1.5 clocks, the same
after every reset, flashing and power cycle. The console says so after the banner:

```
Flash: quad I/O at 80 MHz (read timing: first failure at a period of 23.0 ns, 25.0 ns with 2 delay steps; data sampled 1.5 clocks after the edge)
```

It all runs from the RAM (`.tcm_code`, the table of steps in `.tcm_const`) with the interrupts off,
before `clock_init()` sets the PLL and the core to their final clocks (Bouffalo's board code too
calls it before its `system_clock_init()`); meanwhile the core runs from the RC oscillator while the
PLL's divider moves and from the PLL's 240 MHz output otherwise. `board_flash.c` is compiled without
jump tables, switch tables and the compiler's own calls of `memset()` and `memcpy()`: all of them
would lie in the flash (checked in the disassembly: no code in the RAM reaches into the flash that did
not before). The boot header stays as it was: the ROM's part needs no measurement and works with any
flash. A cache line of 32 bytes from the XIP flash now takes about 370 instead of 700 cycles:
weights in the flash cost 57 instead of 97 cycles per multiply-add, MobileNetV1 in `train_compare`
18.2 instead of 19.7 ms per sample (17.2 with the model in the OCRAM), MNIST 0.71 to 0.74 instead
of 0.77 to 0.83 ms, as the code runs from the flash too; the results are the same bits.

## What is configured where (no Bouffalo tools)

| What | Where | Setting |
| --- | --- | --- |
| Boot | `startup/fw_header.c`, `tools/fw_image.py` | boot header: the ROM reads the flash in dual-output read at 40 MHz (the crystal), image at offset 0x1000, clock configuration of the ROM (WLAN PLL, core 320 MHz) |
| Clocks | `board/board.c` | 40 MHz crystal, WLAN PLL (960 MHz VCO), core and bus 320 MHz, peripheral bus 80 MHz, machine timer 1 MHz (FreeRTOS tick, `board_millis()`), UART0 from the crystal, USB from the WLAN PLL |
| Interrupts | `startup/system.c`, `interrupt.c` | CLIC vectored mode, FreeRTOS's trap handler, Bouffalo's interrupt table (`bflb_irq_attach()`) |
| Console | `board/usb_console.c`, `board/board.c` | CDC ACM on the USB controller (high speed, 512-byte packets); UART0 115200 8N1 |
| Restarts | `board/board.c`, `board/usb_console.c` | 1200 and 2400 baud as requests; `board_reset()`: the note of why in the HBN RAM (0x20010FF0), the data cache written back, the software power-on reset; `board_init()` reads and clears the reset recorder and the HBN events (see "Restarts and fault reports") |
| Flash | `board/board_flash.c`, `platform/bl616` | Bouffalo's flash driver (JEDEC ID, the module's flash: quad I/O with continuous read), the measured read timing and 80 MHz from the WLAN PLL (`board_flash_init()`, see "Speed"), 4 KiB sectors |
| WLAN | `board/board.c`, `network/`, `drivers/bouffalo_config.h` | clocks and interrupt of the WLAN blocks, RF parameters, the SDK options of its WLAN station build |
| Memory | `startup/sipeed_m0s_dock.ld` | see "Memory" |
| Compiler | `cmake/toolchains/riscv64-unknown-elf-gcc.cmake`, the presets, `CMakeLists.txt` | Release `-O2`; `-mtune=thead-c906 -mno-strict-align` for the Edgeist code, `-mstrict-align` for the vendor code (with `-fno-builtin`) and the board's C code; `startup/libc_string.c` (see "Speed") |

## What the bring-up found (all fixed)

1. **The boot ROM's download mode came back after flashing.** Bouffalo's way into the download
   mode by software (`HBN_Set_User_Boot_Config()`) survives every reset but a power cycle, and the
   ROM does not clear it. The firmware erases its boot header instead and restarts; the ROM, finding
   no image, waits in its download mode; flashing writes the header again. `board_init()` clears
   the flag of the HBN domain anyway.
2. **USB after a software reset.** The software power-on reset does not reset the USB block: back
   to the device role first (`PDS_USB_CTL`, as Bouffalo's `bl_sys_reset_por()`), or the ROM's USB
   device does not come up.
3. **Doubled line ends** in some terminals: the host sets its terminal options after opening the
   port; the firmware waits 100 ms after DTR before it sends.
4. **The WLAN stack without the SDK's start-up**: SDK 2.3 starts the WLAN through its SYSINIT
   records; this firmware does the same steps in `edgeist_net_init()` (see "WLAN"). The driver's
   events arrive with the scheduler suspended; the handler only queues them.
5. **lwIP's socket macros and C++.** lwIP maps `send()`, `close()`, `connect()` with function-like
   macros, which also take the members of that name of the cluster transport.
   `boards/common/network/bouffalo/posix/` replaces them with functions, and `fcntl()` translates
   Picolibc's `O_NONBLOCK` (0x4000) to lwIP's (1).
6. **The WLAN password on the console.** libfhost printed `Exec psk "<the password>"` at every join;
   see "WLAN" for the copy of the library that hides it.
7. **WPA3 timed out, WPA2 worked.** Without Bouffalo's option for the hardware's entropy mbedTLS had
   no entropy source at all (`MBEDTLS_NO_DEFAULT_ENTROPY_SOURCES`): wpa_supplicant could not draw the
   random numbers of SAE, and the authentication timed out (`ASSOC-REJECT ... timeout`) with every
   WPA2/WPA3 network that offers SAE. `CONFIG_MBEDTLS_ENTROPY_POLL` takes the chip's random generator.
8. **Frames got lost on their way out.** The MAC software reads two link-time switches as the
   address of weak symbols; the linker script did not set them, so the platform DMA of its frames was
   off (ping 1 of 10, ARP failing). Bouffalo's linker script sets them; now this one does too.
9. **UDP answers never arrived** (TCP, ping and DHCP did). With `HIGH_PERFORMANCE_PBUF` lwIP's
   `sendto()` refers to the caller's buffer in the OCRAM (`PBUF_REF`), and the driver drops frames
   whose data lie outside the WRAM. `LWIP_TCPIP_FORCE_TX_COPY`, Bouffalo's option for this, copies them.
10. **The board's name in the announcements.** `board=` takes one word; the name is `SIPEED-M0S-DOCK`.
11. **A 1200-baud touch that comes back.** Linux opens a serial port with the last speed of its
    number. The firmware first restarted as soon as the speed was set to 1200 baud, so an opening at
    a stale 1200 baud would have sent it into the download mode; now only closing at that speed counts.
12. **Restarts at the first WLAN scan** (with the speed-up, before its final form): built with
    `-mno-strict-align`, the vendor code read the frames in the WRAM with misaligned loads, which the
    core does not do in the uncached memory (see "Speed"). The vendor code keeps `-mstrict-align`. In
    such a loop of restarts the firmware never took the 1200-baud touch: BOOT and plugging the cable
    in again brought the boot ROM back. No fault report appeared after these restarts
    (`Last run ended with:`): a misaligned load from the WRAM is an exception (`load address
    misaligned`, tested since), whose report the data cache lost (14).
13. **No C++ constructor ran** (until the evening of 2026-11-23). `start.S` calls Picolibc's
    `__libc_init_array()`, which in Picolibc 1.8 walks one list, from `__bothinit_array_start` to
    `__bothinit_array_end`: weak symbols that Picolibc's own `picolibc.ld` puts around
    `.preinit_array` and `.init_array`. The linker script had only newlib's names
    (`__init_array_start`, ...), so both were 0 and the loop ended before its first entry
    (`li s0,0; li a5,0` in the disassembly). In the default firmware the list holds libstdc++'s
    constructors only: guard variables of locale facets, `__cxa_atexit()` for the destructors of the
    error categories and the exception globals (Picolibc's fixed table of 32, no heap), the emergency
    pool for exceptions. In a cluster node it also holds the transport object (`PosixTcpTransport` of
    `edgeist_net_cluster.cpp`), whose sockets would have been 0 instead of −1 and whose pointer to its
    virtual table 0: the cluster had not run on this board yet. The linker script now defines both
    symbols as `picolibc.ld` does. One constructor was then costly: libstdc++'s emergency pool
    (`eh_alloc.cc` of GCC 14) took 64 objects of 200 bytes from the heap before `main()` (measured:
    the heap's break 12,828 bytes up, 12,816 in use, more than the 4 KiB margin of the RAM budget in
    "Memory"). The firmware has no exceptions (a throw ends in `std::terminate()`, pool or not), so
    `syscalls.c` gives `getenv()` the environment `GLIBCXX_TUNABLES=glibcxx.eh_pool.obj_count=0`,
    libstdc++'s switch for no pool (GCC 13 on): the heap is untouched when `main()` starts, as
    before. The constructors run before `board_init()` (no console, the boot ROM's clocks, no
    scheduler) and took 146,325 cycles of the core (0.46 ms at 320 MHz) in the test firmware below.
14. **Fault reports did not survive the restart.** `board_console_panic()` kept the report in
    `.noinit` through the data cache, which writes back (write-back with write-allocate,
    `csi_dcache_enable()`), and the software power-on reset drops what the cache has not written to
    the RAM yet. A test firmware wrote one word three ways just before the reset: the one still in
    the cache read 0 after it, the one written back (`csi_dcache_clean()`) and the one written
    through the uncached alias (`0x22FC....`) held their values, through restarts and through the
    boot ROM's download mode and flashing as well (the OCRAM keeps its content). The report is now
    written back at once and `board_reset()` writes the whole cache back before the reset. A
    deliberate exception (a load from address 0 in a task) and a misaligned load from the WRAM
    (0x23010001) arrived as `Last run ended with:`, and not again after the next restart.
15. **The reset events of the HBN domain were cleared only once.** Bouffalo's
    `HBN_Clr_Reset_Event()` sets bit 13 of `HBN_GLB` and leaves it set, but the events are cleared on
    the rising edge of that bit only: with the bit left set, a watchdog reset was recorded (event
    0x01), setting the bit again did not clear it, and the next restart through the console said
    `watchdog`. `board_init()` writes the bit 0, calls the function and writes 0 again.

## Tested on 2026-11-23

On the lab's M0S Dock (MAC b4:0e:cf:00:00:16, flash JEDEC 1660c8, no RF calibration in its eFuses:
the values of `rf_params.c` apply), on the laptop's USB port, in the phone hotspot (see "WLAN"):

* **Bring-up without WLAN:** banner, inference, retraining, checkpoint commit; after a power cycle
  the firmware started from the flash and loaded generation 2 from slot B.
* **Flashing:** nine times through the 1200-baud touch without a key, 11 to 13 s each; every
  flashing kept the checkpoints (generations 3 to 11 across flashing, resets and the WLAN builds).
* **`train_compare`:** MobileNetV1 (width 0.25, 32 × 32, 10 classes), last layer, SGD: `compare.py`
  PASS (outputs within 6.6e-6, parameters within 1.5e-6 of the PC), 64 samples evaluated in 1.16 s,
  512 trained in 9.40 s (with the flash at 80 MHz; at 40 MHz the evaluation took 1.26 s and the
  training 10.38 s, before the speed-up 5.0 s and 40.7 s; the same output and parameter bits in all
  three: every `@tc` line of the logs but the times).
* **Speed** (see "Speed"): the benchmark, the default application with and without WLAN, and
  `train_compare` before and after each of the three changes. The final WLAN firmware scanned for
  60 s without a restart while the hotspot was off, then joined it with WPA3 (DHCP
  10.106.159.121, RSSI −39 dBm); `ping -s 1024` 30 of 30, 11 to 343 ms; `net_echo.py --timeout 6`:
  TCP 256 KiB echoed correctly at 219 KiB/s (PASS), UDP 100 × 1 KiB 0 wrong, 1 lost.
* **WLAN:** join with WPA3 (`SAE-COMMITTED`, `SAE-CONFIRMED`, `SAE-ACCEPTED`) and, for a test, with
  WPA2 only; DHCP 10.106.159.121; `net_discover.py` lists `SIPEED-M0S-DOCK` with its RSSI.
  `ping -s 1024`: 99 of 100, 10 to 890 ms (from the laptop to the hotspot itself 99 of 100, 5 to
  250 ms; to the hotspot without load up to 1.9 s). `net_echo.py --timeout 6`: TCP 256 KiB echoed
  correctly at 164 KiB/s (PASS); UDP 100 × 1 KiB: 0 wrong, 2 lost (FAIL: the tool wants none lost;
  with its 2 s default a late answer is counted lost and every later one wrong). An echo check
  with sequence numbers: 30 of 30 correct, 13 to 2108 ms.

In `edgeist-lab` (see "WLAN", WPA2 only): joined, DHCP 10.42.1.57, announced (−49 dBm), ping 20 of 20
and UDP echo 50 of 50 (measured by the session that moved the boards there), ping 10 of 10 again
(9.4 ms on average).

**The flash at 80 MHz** (the same afternoon, see "Speed"): the measurement chose 1.5 clocks with
two delay steps at every start (first failure at 22 or 23 ns, 25 ns with the delay), after flashing
and after resets. Registers read before and after `board_init()`: the ROM leaves the flash in
dual-output read at 40 MHz, Bouffalo's driver switches it to quad I/O, `board_flash_init()` to
80 MHz. `flash.py` took the 1200-baud touch of the 80-MHz firmware five times in a row (first
attempt each); checkpoints went on across flashing and resets (generations 27 to 36). The default
application in the phone hotspot again (WPA3, DHCP 10.106.159.121): ping 10 of 10;
`net_echo.py --timeout 6`: TCP 256 KiB at 103 and 163 KiB/s (PASS), UDP 100 of 100 (PASS).
`train_compare` PASS with the bits of the run at 40 MHz (above). From a cold start, with the
default firmware in `edgeist-lab`: the cable pulled and plugged in again twice within a minute
(16:07 and 16:08). Both starts measured the same (first failure at 22.0 ns, 25.0 ns with two delay
steps, 1.5 clocks), loaded the newest checkpoint (generations 39 and 40, from slots A and B),
committed the next one (40 and 41) and joined `edgeist-lab` (DHCP 10.42.1.57); after the second
the board answered over the lab's Ethernet: `net_echo.py --timeout 6` UDP 100 of 100, TCP 256 KiB
at 769 KiB/s (PASS), ping 5 of 5 a few minutes later.

**The C++ constructors** (the same evening, see 13 under "What the bring-up found"): two test
firmwares (a scratch copy of `main.c` with probes and 8 s before the network starts, the cycle
counter read around `__libc_init_array()`). All four probes ran, in the order `.preinit_array`,
priority 101, a C constructor, a static C++ object, and the object, whose constructor reads a
volatile, held its value (before the fix it stayed 0). Without the environment entry the heap's
break stood 12,828 bytes up when `main()` started and `__libc_init_array()` took 167,309 cycles;
with it 0 bytes and 146,325 cycles. Both went on with the default application (checkpoint
generations 42 and 43) and joined `edgeist-lab`. Then the default firmware with the fix: the flash
at 80 MHz (25.0 ns with two delay steps, 1.5 clocks), generation 43 loaded from slot A and 44
committed, DHCP 10.42.1.57; ping 10 of 10, `net_echo.py --timeout 6` UDP 100 of 100 and TCP
256 KiB at 600 KiB/s (PASS); after a restart through the console generation 45, the WLAN joined
again, ping 5 of 5.

**Restarts and fault reports** (the same evening, see "Restarts and fault reports" and 14, 15 under
"What the bring-up found"): test firmwares without WLAN (scratch copies of `board.c`,
`usb_console.c` and `main.c`, 8 s before the network starts; closing the port at 4800 baud raised a
load access fault in the console task, at 9600 baud the watchdog reset the chip after 100 ms, at
19200 baud the same with bit 13 of `HBN_GLB` set before, at 38400 baud a misaligned load from
0x23010001), which printed the registers and the three test words of 14 at every start. Five test
firmwares and twice the default firmware went on through the 1200-baud touch, each at the first
attempt. The default firmware said `software (USB 1200 baud: ...)` after flashing (recorder 0x30)
and `software (USB 2400 baud: ...)` after `console.py --reset`. The cable pulled and plugged in
again by the user at 16:42: `power-on`, recorder 0x7d, events 0x1a; generation 61 loaded from slot
A, 62 committed, DHCP 10.42.1.57, ping 3 of 3, `net_echo.py --timeout 6` UDP 100 of 100 and TCP
256 KiB at 763 KiB/s (PASS). After the last flashing one `net_echo.py` right after the address lost
its TCP connection (reset by the board); the next passed (842 KiB/s), as did one right after a
restart through the console (709 KiB/s), and it did not happen again.

Not tested: a cluster with this board, a static address, the BOOT key path into the download mode
(not needed after the first flashing), a reset by brown-out or by the chip enable pin.

## Third-party code

All from Bouffalo SDK **2.3.39** (https://github.com/bouffalolab/bouffalo_sdk, tag `v2.3.39`,
commit `872f8e89071bdcd1e85a6cc1519aeb0599b185c2`), downloaded 2026-11-23 with the user's
permission, in `drivers/bouffalo_sdk/` with the SDK's directory layout: only the files this
firmware compiles or includes. Unchanged; the SDK's `LICENSE` (Apache-2.0) and `VERSION` are there.

The four libraries of the WLAN that Bouffalo Lab publishes as binaries only (the rows marked
**fetched**) are not in the repository, which does not redistribute a vendor's binaries. They are
fetched from that tag of Bouffalo's repository, each file checked against `drivers/fetched.sha256`:

```bash
python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py           # once after cloning
python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py --check   # what is missing
```

Without them CMake stops and names the script.

| Component | Location in `drivers/bouffalo_sdk/` | Licence |
| --- | --- | --- |
| LHAL (Bouffalo's peripheral drivers: GPIO, UART, flash, USB, interrupts, timers, ...) | `drivers/lhal` | Apache-2.0 (SDK `LICENSE`) |
| BL616 standard drivers (GLB, HBN, PDS, clock; most run from the chip's ROM through `bl616_romapi_e907.c`) and register headers | `drivers/soc/bl616/std` | Apache-2.0 (SDK `LICENSE`) |
| System helpers of the WLAN (reset, memory split, low-power hooks) | `drivers/sys` | Apache-2.0 (SDK `LICENSE`) |
| RF parameter driver | `drivers/rfparam` | Apache-2.0 (SDK `LICENSE`) |
| BL616 PHY/RF driver, **binary only** (`libbl616_phyrf.a`) | `drivers/soc/bl616/phyrf`, **fetched** | Bouffalo Lab, distributed with the SDK (SDK `LICENSE`) |
| FreeRTOS kernel V10.6.2 with Bouffalo's RISC-V port | `components/os/freertos` | MIT (file headers) |
| Bouffalo's memory manager headers (`mm.h`, for `kmalloc()`) | `components/mm` | Apache-2.0 (SDK `LICENSE`) |
| CherryUSB v1.6.1 (device core, CDC ACM, the BL616 port) | `components/usb/cherryusb` | Apache-2.0 (SPDX headers) |
| lwIP 2.1.2 with Bouffalo's FreeRTOS port | `components/net/lwip/lwip` | BSD-3-Clause, `COPYING` |
| WLAN 6 host side: fhost's lwIP adapter, the MAC software's OS adapter, the regulatory tables; wpa_supplicant 2.10 (Bouffalo's port) | `components/wireless/wifi6` | Apache-2.0 (SDK `LICENSE`); wpa_supplicant BSD-3-Clause, `wifi6/wpa_supplicant/COPYING` |
| MAC software and WLAN manager, **binary only** (`libmacsw_bl616.a`, `libmacsw_config_bl616_default.a`, `libfhost_bl616_default.a`) | `components/wireless/macsw`, `components/wireless/wifi6/fhost`, **fetched** | Bouffalo Lab, distributed with the SDK (SDK `LICENSE`) |
| mbedTLS 3.6.5 with Bouffalo's port | `components/crypto/mbedtls` | Apache-2.0, `mbedtls_v3/LICENSE` |
| The WLAN driver's event loop (`async_event`), log macros | `components/utils` | Apache-2.0 (SDK `LICENSE`) |
| Files of the BL616 reference board the WLAN links: regulatory tables (`wireless_regdb.c`), spur table (`wireless_spur.c`), RF hooks (`board_rf.c`) | `bsp/board/bl616dk` | Apache-2.0 (SDK `LICENSE`) |

The RF parameters (`network/rf_params.c`) are the values of the SDK's devicetree for the BL616
reference design, written out as a table (see the file).
