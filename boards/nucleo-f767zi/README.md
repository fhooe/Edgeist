# NUCLEO-F767ZI

Edgeist firmware for the ST NUCLEO-F767ZI (STM32F767ZI: Cortex-M7 with double-precision
FPU and L1 caches, 216 MHz, 2 MiB flash, 512 KiB SRAM, Ethernet with LAN8742A PHY). Same
application and settings as the NUCLEO-H563ZI; see [`../README.md`](../README.md) for the
structure.

**Status (2026-11-19, on a NUCLEO-F767ZI):** clock (216 MHz), console, caches, flash
driver and the application run on the board.

| Test | Result |
| --- | --- |
| Default application | inference 692 us per sample, retraining 3152 us per sample, 1 → 5 of 5 correct; same losses as on the NUCLEO-H563ZI |
| Checkpoints | generation 1 to slot A in 1077 ms (one 256 KiB sector erased); after resets slot A → B → A, generations 2 and 3 |
| Reset during a commit | the interrupted slot is ignored, the previous generation is loaded, the next commit succeeds |
| `train_compare` (MobileNetV1, fp32) | `compare.py`: PASS; 49 of 64 correct after training on both, largest loss difference 7e-7; 18.3 ms per sample |
| Ethernet | DHCP, address announcement, ping 0.37 ms, UDP echo 0.46 ms, 2 MB TCP echo at 6.6 MB/s; cluster over four boards. Found: frames over 1000 bytes were split across two receive descriptors and arrived late (TCP stalled for 2 s at a time); the receive buffers now hold a whole frame (1536 bytes, 9 of them in SRAM2) |
| PHY that lost its configuration | found and fixed, see below; tested by writing 0 to the PHY's control register during a 30 MB TCP echo: link back after 3 s, same address, transfer complete |

Bring-up note: with the jumpers between the ST-LINK and the target in the wrong place the
ST-LINK reports 3.2 V but cannot enter SWD mode (`st-info --probe`: chip id 0); see the
board's user manual for the default jumper set-up.

**The LAN8742A can lose its configuration on its own.** On 2026-11-19 the board answered
pings and small UDP datagrams, but TCP stalled: the PHY had been reset without the
microcontroller (with a debugger attached and traffic on the link; the exact trigger was not
found) and had taken MODE 000 from its strap pins, i.e. 10 Mbit/s half duplex without
auto-negotiation. The firmware had set the MAC to that link, with the HAL's default of no
retry after a collision, so every collision cost a frame. The PHY kept MODE 000 over resets of
the board (NRST does not restore it; a power cycle does), so every start came up the same way.
Since then the link check restores such a PHY (`../common/drivers/lan8742/src/lan8742_guard.c`:
advertisement, auto-negotiation and MODE 111), the MAC follows every change of speed or
duplex mode, and half duplex retries after a collision. The console shows it once:
`Network: PHY lost its configuration (control 0000, advertised 01a1), autonegotiation restarted`.

**Do not run `verify_image` while the firmware runs.** OpenOCD loads its CRC routine into the
work area at `0x20000000` (`-work-area-backup 0` in `target/stm32f7x.cfg`) and overwrites the
firmware's data there (`_impure_ptr` of newlib): the next `printf` ends in a HardFault
(UNALIGNED usage fault). `program ... verify reset exit` is fine, it resets afterwards.

## Build and flash

```bash
cmake --preset nucleo-f767zi-release
cmake --build --preset nucleo-f767zi-release
openocd -f interface/stlink.cfg -f target/stm32f7x.cfg -c "program build/nucleo-f767zi-release/boards/nucleo-f767zi/edgeist-nucleo-f767zi.elf verify reset exit"
```

The board has an ST-LINK/V2-1, so the standard OpenOCD scripts work (no ST fork needed).
Console: ST-LINK virtual COM port, 115200 8N1.

## What is configured where (no STM32CubeMX)

| What | Where | Setting |
| --- | --- | --- |
| Clock | `board/board.c` | HSE 8 MHz bypass (ST-LINK MCO), PLL M=4 N=216 P=2 Q=9: 216 MHz, over-drive, 7 wait states; APB1 54 MHz, APB2 108 MHz |
| Caches, MPU | `board/board.c` | I- and D-cache on; SRAM2 (16 KiB at `0x2007C000`) non-cacheable for the Ethernet DMA |
| Console | `board/board.c`, `board/stm32f7xx_hal_msp.c` | USART3, PD8 TX / PD9 RX, AF7; `printf` through `__io_putchar` |
| LEDs | `board/board.c` | LD1 green PB0 = OK, LD2 blue PB7 = no network link, LD3 red PB14 = error |
| Ethernet | `network/ethernetif.c` | RMII, AF11: PA1, PA2, PA7, PC1, PC4, PC5, PG11, PG13, PB13 |
| Startup | `startup/` | `startup_stm32f767xx.s` and `system_stm32f7xx.c` from CMSIS device F7 1.2.9 |
| Memory | `startup/STM32F767ZI_FLASH.ld` | firmware 1536 KiB, checkpoints 512 KiB at `0x08180000` (sectors 10 and 11), RAM 496 KiB (DTCM + SRAM1), DMA RAM 16 KiB (SRAM2) |
| HAL modules | `board/stm32f7xx_hal_conf.h` | from the HAL template: cortex, rcc, gpio, dma, flash, pwr, uart, eth, exti; `HSE_VALUE` 8 MHz |
| Edgeist drivers | `edgeist/board_platform.hpp` | `platform/stm32f7`: `Stm32F7FlashDriver`, `CycleTimer` |

## Differences to the NUCLEO-H563ZI that matter

* **Large flash sectors.** One checkpoint slot is a 256 KiB sector. Erasing it takes
  seconds and stalls the CPU (single bank); a commit is slow but correct. With the option
  bit nDBANK cleared the same addresses are four 128 KiB sectors of bank 2; the driver
  reads the organisation from the chip (`platform/stm32f7/flash_layout.hpp`, host test
  `tests/test_stm32f7_flash_layout.cpp`).
* **Program unit** 4 bytes (`FLASH_TYPEPROGRAM_WORD`).
* **No flash ECC**: no NMI hook; an interrupted commit is caught by the CRC.
* **Data cache.** The flash driver invalidates the D-cache over the region after erase
  and program. The Ethernet descriptors and receive buffers are in non-cacheable SRAM2;
  frames to send are cleaned from the cache before the DMA reads them.
* **DWT** must be unlocked (`DWT->LAR`) before the cycle counter runs.

## Bring-up checklist

1. Console banner `Edgeist 2.1.0 on NUCLEO-F767ZI ... core clock 216000000 Hz`.
2. Inference with timings; then retraining and `Checkpoint: generation 1 committed to slot A`.
3. Reset: `Weights: loaded from slot A, checkpoint generation 1`.
4. With a cable: `Network: address ... (dhcp)` (blue LED off); `boards/common/tools/net_discover.py --echo` finds and tests the board.
5. `-DEDGEIST_BOARD_APP=train_compare`: compare with the PC (`examples/train_compare`).

If it stops early, halt the core and read PC and the fault registers
(`doc/de/edgeist_boards_portierung.pdf`, section "Debugging").

## Third-party code

| Component | Location | Licence |
| --- | --- | --- |
| STM32F7 HAL driver 1.3.3 (github.com/STMicroelectronics/stm32f7xx-hal-driver, commit `e1446fa`) | `drivers/STM32F7xx_HAL_Driver` | BSD-3-Clause, `LICENSE.md` there |
| CMSIS device F7 1.2.9 (github.com/STMicroelectronics/cmsis-device-f7, commit `b01bc43`): `stm32f7xx.h`, `stm32f767xx.h`, `system_stm32f7xx.h`, startup and system templates | `drivers/CMSIS/Device/ST/STM32F7xx`, `startup/` | Apache-2.0, `LICENSE.md` there |
| CMSIS core headers (same copy as the NUCLEO-H563ZI) | `drivers/CMSIS/Include` | Apache-2.0, `drivers/CMSIS/LICENSE.txt` |
| LAN8742 PHY driver | `../common/drivers/lan8742` | file headers |
