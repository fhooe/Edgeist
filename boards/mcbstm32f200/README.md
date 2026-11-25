# Keil MCBSTM32F200

Edgeist firmware for the Keil MCBSTM32F200 evaluation board (STM32F207IGH6: Cortex-M3
**without FPU**, 120 MHz, 1 MiB flash, 128 KiB SRAM, Ethernet MAC with an RMII PHY on the
board). Same application and settings as the other boards; see [`../README.md`](../README.md)
for the structure.

**Status (2026-11-19, on an MCBSTM32F200 version 1.2 with a Keil ULINK-ME):** clock
(120 MHz), console over the debugger (RTT), flash driver, the application and Ethernet run on
the board.

| Test | Result |
| --- | --- |
| Default application | inference 6.1 ms per sample, retraining 22.8 ms per sample (soft-float); same losses as on the other boards; arena peak 47120 of 47616 bytes |
| Checkpoints | commit in 1.2 to 1.3 s (one 128 KiB sector erased); after resets generations 1 to 6, slot A and B in turn |
| Reset during a commit | reset 0.3 s and 0.9 s into a commit: the previous generation is loaded, the next commit succeeds |
| `train_compare` (GRU 4 → 16 over 16 steps, `Linear` 16 → 4, fp32) | `compare.py`: PASS; 32 → 127 of 128 correct after 150 steps; inference 27.2 ms, training 57.8 ms per sample. The MobileNetV1 case does not fit: weights, gradients and arena need more than the 128 KiB SRAM, and its data set alone is 576 KiB of flash |
| Ethernet | DHCP, address announcement, ping 0.15 ms, UDP echo 0.48 ms, 2 MB TCP echo at 4.0 MB/s; a PHY that loses its configuration during a TCP stream is restored, the stream continues |
| Cluster | node 4 of a five-board cluster (layers [4, 6) of the 784-16-16-10 MLP): same losses as one board, checkpoints on all boards, rejoins after its own reset; see `../README.md`, "Cluster over Ethernet" |
| Distributed `train_compare` | node 4 of the five boards for MobileNetV1, V2 and V3-Small (the trained classifier and the layers in front of it), for the stacked LSTM and GRU and for the largest MobileNetV3-Small it can hold (width 0.285, 552 KB image, 97 % of its flash): PASS against the PC (`examples/train_compare/README.md`, section 14). Too small for width 0.35 (811 KB image): it then runs its default firmware and shows the status |
| Display | the 2.4" TFT (HX8347-D over the FSMC) shows the class the models of the network recognise, in large letters, and nothing else (it comes on UDP port 7010), see below |
| Memory | default firmware: 129688 of 131072 bytes of RAM (heap 4 KiB since the display); measured high-water marks: stack 2.1 of 6 KiB, heap about 1 KiB |

## Build, flash, console

```bash
cmake --preset mcbstm32f200-release
cmake --build --preset mcbstm32f200-release
boards/mcbstm32f200/tools/flash.sh build/mcbstm32f200-release/boards/mcbstm32f200/edgeist-mcbstm32f200.elf
python3 boards/mcbstm32f200/tools/console.py --reset --until "Edgeist: done"
```

* **Debugger:** Keil ULINK-ME or ULINK2 on the 10-pin Cortex debug connector. Both have
  CMSIS-DAP firmware (USB `c251:2722` or `c251:2723`), so the OpenOCD of the distribution
  works (0.12 tested; ST's build too): `tools/mcbstm32f200.cfg` picks the Keil adapter by its
  USB ID even when other CMSIS-DAP probes are connected, and `MCB_PROBE=<serial>` chooses
  between several Keil adapters. `OPENOCD` selects the executable. Programming takes about 15 s.
* **Console:** the board's serial ports are not used. `printf` writes into an RTT buffer in
  RAM (`board/rtt_console.c`, a control block in SEGGER's RTT layout, no SEGGER code), and
  `tools/console.py` reads it through OpenOCD (`rtt` commands, TCP port 19021). `--reset`
  shows a run from its start, `--out` also writes a file, `--until` and `--timeout` end it.
  While nobody reads, the firmware keeps the first 1.5 KiB and drops the rest; if a debugger
  is attached at start, it waits up to 3 s once for the reader, and while a reader is active it
  waits up to 200 ms for space, so a console run loses nothing.
* **Only one OpenOCD at a time** per adapter: close the console before flashing.

## What is configured where (no STM32CubeMX)

| What | Where | Setting |
| --- | --- | --- |
| Clock | `board/board.c` | HSE 25 MHz crystal, PLL M=25 N=240 P=2 Q=5: 120 MHz (USB 48 MHz); AHB 120 MHz, APB1 30 MHz, APB2 60 MHz; 3 wait states; ART accelerator on |
| Console | `board/rtt_console.c` | RTT: 1 up channel of 1536 bytes, 1 down channel of 16 bytes |
| LEDs | `board/board.c` | active high, jumper J18 (LED_EN) installed: PG6 = OK, PG7 = no network link, PG8 = error |
| Ethernet | `network/ethernetif.c` | RMII, AF11: PA1 REF_CLK, PA2 MDIO, PA7 CRS_DV, PC1 MDC, PC4 RXD0, PC5 RXD1, PG11 TX_EN, PG13 TXD0, PG14 TXD1; register-level driver, see below |
| Startup | `startup/` | `startup_stm32f207xx.s` and `system_stm32f2xx.c` from CMSIS device F2 2.2.6; newlib stubs as on the NUCLEO-F767ZI |
| Memory | `startup/STM32F207IG_FLASH.ld` | firmware 768 KiB, checkpoints 256 KiB at `0x080C0000` (sectors 10 and 11, 128 KiB each), RAM 128 KiB (SRAM1 and SRAM2), heap 4 KiB, stack 6 KiB. The 2 MiB external SRAM of the board (FSMC) is not used |
| HAL modules | `board/stm32f2xx_hal_conf.h` | from the HAL template: cortex, dma, exti, flash, gpio, pwr, rcc; `HSE_VALUE` 25 MHz |
| RAM budget | `CMakeLists.txt` | `ARENA_BYTES 47616`; lwIP `MEM_SIZE=6144`, `PBUF_POOL_SIZE=8` (`LWIP_DEFINITIONS`); in a cluster build also `TCP_WND=2920` (one receive window per peer). Build a cluster node with `-DEDGEIST_BOARD_ARENA_BYTES=8192`: 124264 of 131072 bytes with five nodes |
| Edgeist drivers | `edgeist/board_platform.hpp` | `platform/stm32f2`: `Stm32F2FlashDriver`, `CycleTimer` |
| Display | `board/display.c`, `board/font8x13.c` | HX8347-D on FSMC bank 1, NE4 (`0x6C000000` index, `0x6C000002` data: A0 is RS), 16 bit; AF12 on PD0, PD1, PD4, PD5, PD8 to PD10, PD14, PD15, PE7 to PE15, PF0, PG12; backlight PC7 high. Timing slow for the ID read, then address setup 3 and data phase 10 HCLK |

## Display

The TFT of the board shows **the class the models of the network recognise, and nothing else**:
no status lines, no addresses, no progress of a test. Below a header line (`Edgeist: erkannte
Klasse`) it shows the rows the firmware hands to the board hook `board_display_rows()`:

```text
 Kippen            one stream: the class and its probability,
 93 %              three times the size of the font (13 columns)

 c6: Kippen 93 %   several streams (two sensor nodes classified on their own): a row each,
 psoc: Ruhe 99 %   twice the size of the font (20 columns)
```

Where the rows come from: a board that runs a model sends the class of every stream into the
network as a **result** (`edgeist_net_result()` of `edgeist_net.h`; a UDP broadcast to port 7010,
the line `class<TAB>stream<TAB>label<TAB>per cent`), when the class changes and again every two
seconds. Every board keeps the newest result of up to four streams
(`boards/common/firmware/edgeist_results.c`) and passes the rows to the hook; a result that was
not heard of for ten seconds leaves the display, so it does not keep a class nobody recognises
any more. Rows of up to 13 characters are drawn three times as large (up to five of them), rows
of up to 20 twice as large, longer ones in the size of the font. The font is the public-domain
X11 `8x13` (`tools/make_font.py` generates `board/font8x13.c` from it, Latin-1), in landscape
(`R16h = 0x68`). To try the display without a model:

```bash
python3 boards/common/tools/net_status.py --result 93 --keep 20 Kippen
```

Status lines (`board_status_line()`: the board's address, the progress of a test, what a
script on the PC sends) go to the console (RTT, `tools/console.py`) as `Status: ...`.

Until 2026-11-25 the display was a log of these status lines (40 columns, 17 lines, `PASS` in
green and `FAIL` in red), fed by the tests of the lab; that log and its code are gone, and the
status lines of a test are listed by the dashboards.

Without the display (another board) the hooks are empty weak functions
(`boards/common/firmware/board_status.c`). The class display was written on 2026-11-25 without
the board in the lab: it builds without a warning, the rows it gets are tested on the PC
(`tests/test_display_results.cpp`). Later that day the board was flashed with it from the demo
dashboard: its display controller answered and the default application ran. Once its Ethernet
cable was plugged in it got its address by DHCP, and the display showed the class a CodeCell C6
sent, `Kippen` and `48 %`, three times the size of the font: read from the board's RAM through
the probe (the table of results and the rows the driver drew) and confirmed by a look at the
display. Several streams were tried the same afternoon, with two results sent from the PC
beside the one of the C6 (`net_status.py --result 93 --stream pc1 --keep 300 Kippen`, and `pc2`
with `Schütteln`): the display showed three rows, `Ruhe 45 %`, `pc1: Kippen 93 %` and
`pc2: Schütteln 71 %`, twice the size of the font (read from the RAM again, confirmed by a look).
15 s after the last of the two the RAM held the class of the C6 alone again, three times the size
of the font: a result that is not repeated leaves the display. With no board sending a class
(the C6 without power) the display went to its state without one, the header alone (tried by its
user later that day). Not looked at: rows in the size of the font (longer than 20 characters).

## Ethernet driver

`network/ethernetif.c` drives the MAC and its DMA on the registers (RM0033 chapter 29), not
through the HAL: the Ethernet HAL of the STM32F2 (the old API) resets the PHY and waits for a
link inside `HAL_ETH_Init()`, and it reads speed and duplex from a vendor register of one
particular PHY. The board exists with two PHYs (version 1.1: ST802RT1A, version 1.2: Micrel
KSZ8081RNA, identifier `0022:1560`), so the driver uses only the IEEE 802.3 registers: it finds
the PHY by scanning the 32 addresses (`Network: PHY 0022:1560 at address 0` on the console),
restarts auto-negotiation and takes speed and duplex from what both sides advertise.

* RMII is selected while the MAC is held in reset; the DMA software reset only completes with
  the 50 MHz reference clock on PA1 (the console says so if it does not).
* Copy mode: 4 receive and 2 transmit descriptors of 1536 bytes (a whole frame each);
  received frames go into pbufs of lwIP's pool. The STM32F2 has no data cache.
* Every link check (every 100 ms) also makes sure the PHY still auto-negotiates and
  advertises all four modes, and restores that if not (a PHY reset on its own, see
  `../common/drivers/lan8742/inc/lan8742_guard.h`); the MAC follows every change of speed or
  duplex mode, also one without a lost link in between.

## Differences to the other boards that matter

* **No FPU.** The presets build with `-mcpu=cortex-m3 -mfloat-abi=soft`; float arithmetic is
  emulated: with the lower clock, inference is about 9 and training about 7 times slower than
  on the NUCLEO-F767ZI (6.1 against 0.69 ms, 22.8 against 3.2 ms per sample).
* **128 KiB of RAM.** The default arena (256 KiB) does not fit: `ARENA_BYTES` sets 47616 bytes,
  enough for the default MNIST model (peak 47120). lwIP's heap and pbuf pool are smaller than
  on the other boards. Larger models need the external SRAM or a smaller arena per model.
* **Flash sectors** 16, 16, 16, 16, 64 KiB, then 128 KiB. One checkpoint slot is one 128 KiB
  sector; program unit 4 bytes (voltage range 2.7 to 3.6 V); no ECC. After erasing and
  programming, the flash driver resets the ART data cache so that reads see the new contents
  (`platform/stm32f2`, host test `tests/test_stm32f2_flash_layout.cpp`).
* **No serial console**, see above.

## Bring-up checklist

1. `tools/console.py --reset`: banner `Edgeist 2.1.0 on MCBSTM32F200 ... core clock 120000000 Hz`.
2. Inference with timings; then retraining and `Checkpoint: generation 1 committed to slot A`.
3. Reset: `Weights: loaded from slot A, checkpoint generation 1`.
4. With a cable: `Network: PHY ... at address ...`, then `Network: address ... (dhcp)` (PG7 off);
   `boards/common/tools/net_discover.py --echo` finds and tests the board.
5. `-DEDGEIST_BOARD_APP=train_compare` with a case that fits (GRU or LSTM,
   `examples/train_compare`): compare with the PC.

If it stops early, halt the core and read PC and the fault registers through OpenOCD
(`doc/de/edgeist_boards_portierung.pdf`, section "Debugging"). Do not run `verify_image` or
other OpenOCD commands that load code into the target while the firmware runs: OpenOCD's work
area is at `0x20000000` without a backup and overwrites the firmware's data there.

## Third-party code

| Component | Location | Licence |
| --- | --- | --- |
| STM32F2 HAL driver 1.2.9 (github.com/STMicroelectronics/stm32f2xx-hal-driver, commit `62db99b`) | `drivers/STM32F2xx_HAL_Driver` | BSD-3-Clause, `LICENSE.md` there |
| CMSIS device F2 2.2.6 (github.com/STMicroelectronics/cmsis-device-f2, commit `49321f1`): `stm32f2xx.h`, `stm32f207xx.h`, `system_stm32f2xx.h`, startup and system templates | `drivers/CMSIS/Device/ST/STM32F2xx`, `startup/` | Apache-2.0, `LICENSE.md` there |
| CMSIS core headers (same copy as the NUCLEO-F767ZI) | `drivers/CMSIS/Include` | Apache-2.0, `drivers/CMSIS/LICENSE.txt` |

The board documentation of Keil (`mcb_docs.zip`: user's guide and schematics) was used as a
reference for pins, clock and PHY; nothing from it is in the repository.
