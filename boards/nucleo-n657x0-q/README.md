# NUCLEO-N657X0-Q

Edgeist firmware for the ST NUCLEO-N657X0-Q (STM32N657X0: Cortex-M55 with Helium, 800 MHz,
no internal flash, 4.2 MiB AXI SRAM, 64 MiB octal NOR flash on XSPI2, Ethernet with LAN8742
PHY, STLINK-V3 with virtual COM port). Same application and settings as the other boards;
see [`../README.md`](../README.md).

The firmware always runs from the AXI SRAM (it is linked for 0x34000000). It gets there in
one of two ways:

* **Development boot** (BOOT1 on 2-3): the debugger loads it (`tools/n6_load.sh`).
* **Boot from flash** (BOOT0 1-2, BOOT1 1-2): the boot ROM starts the signed boot loader
  (`loader/`), which copies the firmware from the external flash into the SRAM and starts it.

Checkpoints are in the external NOR flash in both cases.

**Status (2026-11-19, on the board):**

| Test | Result |
| --- | --- |
| Default application | 800 MHz; inference 317 us per sample, retraining 1295 us per sample (at 600 MHz: 410 and 1690 us); same losses as on the other boards |
| Checkpoints (NOR flash) | commit in about 230 ms (16 blocks of 4 KiB erased); slots A → B → A across resets |
| Reset during a commit (20 and 120 ms after its start) | the previous generation is loaded, the next commit succeeds |
| Boot from flash | the loader copies and starts the firmware; it continues from the checkpoint of the debug sessions |
| Power cycle | after USB off and on the firmware starts by itself and keeps its checkpoints |
| `train_compare` (MobileNetV1, fp32, development boot) | `compare.py`: PASS at 800 MHz, 8.35 ms per sample (at 600 MHz: PASS, 10.9 ms; 49 of 64 correct after training, as on the PC) |
| Ethernet (also in boot from flash) | DHCP, address announcement, ping 0.15 ms, UDP echo 0.45 ms, 2 MB TCP echo at 7.3 MB/s; node of the clusters of four and five boards, from RAM in development boot (`examples/train_compare/README.md`, section 14) |

## Development boot

```bash
cmake --preset nucleo-n657x0-q-release
cmake --build --preset nucleo-n657x0-q-release
OPENOCD=~/.local/openocd-st/bin/openocd boards/nucleo-n657x0-q/tools/n6_load.sh build/nucleo-n657x0-q-release/boards/nucleo-n657x0-q/edgeist-nucleo-n657x0-q.elf
```

BOOT1 on 2-3 (BOOT0 does not matter), press the black RESET button once. The USER button is
not used. `tools/n6_load.sh` needs STMicroelectronics' OpenOCD (STLINK-V3 in DAP direct mode);
OpenOCD has no STM32N6 target file, `tools/n6_ram.cfg` reaches the Cortex-M55 as a generic
Cortex-M on access port 1. Before loading it resets the system and waits until the boot ROM
lets the debugger in again, so it can load over a running (or crashed) firmware.

## Boot from flash

```bash
# 1. development boot: BOOT1 on 2-3, press RESET
OPENOCD=~/.local/openocd-st/bin/openocd boards/nucleo-n657x0-q/tools/n6_flash.sh build/nucleo-n657x0-q-release/boards/nucleo-n657x0-q
# 2. boot from flash: BOOT0 1-2, BOOT1 1-2, then unplug USB and plug it in again
```

After programming, start with a power cycle, not with RESET: the flash chip is not reset by
NRST and keeps the mode STM32CubeProgrammer's external loader left, which the boot loader
cannot read (it blinks red; found on the board). Every later RESET is fine. With several
STLINKs connected, `N6_PROBE=<serial>` selects this board's for both scripts.

`tools/n6_flash.sh` needs STM32CubeProgrammer (`CUBEPROG`, default
`~/STMicroelectronics/STM32Cube/STM32CubeProgrammer`). It signs the loader with
`STM32_SigningTool_CLI` (FSBL header v2.3), packs the firmware with `tools/n6_image.py`
(header: magic, size, CRC-32, load address), resets the chip into the boot ROM and writes and
verifies both with `STM32_Programmer_CLI` and ST's external loader for this board. The flash can only be
written in development boot.

External flash layout:

| Offset | Content |
| --- | --- |
| `0x00000000` | boot loader with the header of the signing tool (about 9 KiB) |
| `0x00100000` | firmware image: 16-byte header + binary of the CODE region (up to 1 MiB) |
| `0x03FE0000` | checkpoint slots A and B (128 KiB, 32 blocks of 4 KiB) |

The loader runs on the clock the boot ROM leaves, with the caches off; a bad image (magic,
size, CRC) makes it stop with the red LED.

Console: STLINK-V3 virtual COM port, 115200 8N1. LEDs (active low): green = done, blue = no
network link, red = stopped with an error.

## What is configured where (no STM32CubeMX)

| What | Where | Setting |
| --- | --- | --- |
| Clock | `board/board.c` | HSI 64 MHz → PLL1 (M 4, N 100) 1600 MHz → CPU 800 MHz (IC1 /2), system bus 400 MHz (IC2 /4), IC6 and IC11 400 MHz, AHB 200 MHz; voltage scale 0 and the external SMPS in overdrive (PB12 high, board revision C01 or later) |
| Caches, MPU | `board/board.c` | I- and D-cache on; DMA_RAM (0x341F0000, 64 KiB) non-cacheable |
| FPU | `startup/system_stm32n6xx_fsbl.c` | CP10/CP11 enabled at the start of `SystemInit()` (added: in development boot no earlier stage does it, and the code is hard-float) |
| Console | `board/board.c`, `board/stm32n6xx_hal_msp.c` | USART1, PE5 TX / PE6 RX, AF7, clock PCLK2 |
| LEDs | `board/board.c` | green PG0, blue PG8, red PG10 |
| External flash | `board/board_nor.c` | MX25UM51245G through ST's BSP, single-line SPI, kernel clock HCLK, at most 50 MHz |
| Ethernet | `network/ethernetif.c` | ETH1 RMII, AF11: PF4/5/7/10/11/12/13/14/15, PG11 (MDC); DMA channel 0; RIF: ETH1 secure privileged master and slave |
| Memory | `startup/STM32N657X0_RAM.ld` | code 1 MiB in AXISRAM1 at 0x34000000; RAM 896 KiB and DMA_RAM 64 KiB in AXISRAM2 (secure aliases); checkpoint symbols at 0x73FE0000 (flash, memory-mapped address) |
| Boot loader | `loader/` | FSBL linked for 0x34180400 (`loader_fsbl.ld`), built with the firmware (`edgeist-nucleo-n657x0-q-loader`) |
| Build | `CMakePresets.json` | `-mcpu=cortex-m55 -mfloat-abi=hard -mcmse` (the ST system file uses the secure-state API) |
| Edgeist drivers | `edgeist/board_platform.hpp` | `platform/stm32n6`: `XspiNorFlashDriver` (over `nor_port.h`), `CycleTimer` |

## What the bring-up found

1. **FPU off in development boot.** ST's FSBL `SystemInit()` does not enable the FPU; the boot
   ROM does that only on a real boot. Added to `SystemInit()`.
2. **Reloading over a running firmware** ended in a lockup: OpenOCD's verify algorithm runs in
   a work area the firmware had made non-executable (MPU), and a core halted after a fault
   keeps the fault active. `n6_ram.cfg` resets to the boot ROM and turns the MPU off first.
3. **RAM is not kept across a reset**, so checkpoints need the NOR flash (stage 1 kept them in
   RAM).
4. **NOR flash too fast.** ST's BSP ends its init with the XSPI prescaler at 0, i.e. the full
   kernel clock (200 MHz here); the flash then reads as zeros (JEDEC ID 00 00 00) and every
   erase times out. In boot from flash the boot ROM also leaves XSPI2 on its own clock.
   `board_nor.c` sets the kernel clock to HCLK and computes a prescaler for at most 50 MHz, and
   checks the manufacturer ID (0xC2).
5. **800 MHz** needs more than the PLL: voltage scale 0 and the overdrive voltage of the
   board's external SMPS, which PB12 selects (`BSP_SMPS_Init()` in ST's BSP). Stable under
   `train_compare`.
6. **After programming, power-cycle.** A RESET right after STM32CubeProgrammer has written the
   flash leaves the boot loader unable to talk to the flash (its first command stays BUSY);
   a power cycle clears it. Resetting XSPI2 and XSPIM first (`board_nor.c`) does not help;
   the flash chip keeps the mode of the programmer's external loader.
7. **The flash can only be written in development boot** (the external loader of
   STM32CubeProgrammer fails to erase when a firmware or the boot loader has set up XSPI2).

## Third-party code

| Component | Location | Licence |
| --- | --- | --- |
| STM32N6 HAL driver 1.4.0 (github.com/STMicroelectronics/stm32n6xx-hal-driver, commit `d88071e`) | `drivers/STM32N6xx_HAL_Driver` | BSD-3-Clause, `LICENSE.md` there |
| CMSIS device N6 1.4.0 (github.com/STMicroelectronics/cmsis-device-n6, commit `81fe2fe`): headers, FSBL startup and system file (FPU enable added), FSBL linker script (loader) | `drivers/CMSIS/Device/ST/STM32N6xx`, `startup/`, `loader/loader_fsbl.ld` | Apache-2.0, `LICENSE.md` there |
| NUCLEO-N657X0-Q BSP, XSPI part (github.com/STMicroelectronics/stm32n6xx-nucleo-bsp) | `drivers/BSP/STM32N6xx_Nucleo` | BSD-3-Clause, `LICENSE.md` there |
| MX25UM51245G component driver (github.com/STMicroelectronics/stm32-mx25um51245g, commit `2fdc96a`) | `drivers/BSP/Components/mx25um51245g` | BSD-3-Clause, `LICENSE.md` there |
| CMSIS core headers (same copy as the other boards) | `drivers/CMSIS/Include` | Apache-2.0 |
| HAL and BSP configuration after ST's templates | `board/stm32n6xx_hal_conf.h`, `board/stm32n6xx_nucleo_conf.h`, `board/mx25um51245g_conf.h` | BSD-3-Clause |
| LAN8742 PHY driver | `../common/drivers/lan8742` | file headers |
