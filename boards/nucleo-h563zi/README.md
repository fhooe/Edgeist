# NUCLEO-H563ZI

Edgeist firmware for the ST NUCLEO-H563ZI (STM32H563ZI: Cortex-M33, 250 MHz, 2 MiB flash,
640 KiB RAM, Ethernet with LAN8742 PHY). Run on the board on 2026-11-19: inference,
retraining, A/B checkpoints across a reset, `train_compare`.

```bash
cmake --preset nucleo-h563zi-release
cmake --build --preset nucleo-h563zi-release
# -> build/nucleo-h563zi-release/boards/nucleo-h563zi/edgeist-nucleo-h563zi.{elf,bin,hex,map}
```

Flashing, console, configuration and cluster set-up: [`doc/stm32h563zi.md`](../../doc/stm32h563zi.md).
Structure of this directory and the interfaces to the shared firmware: [`../README.md`](../README.md).

| Directory | Content |
| --- | --- |
| `startup/` | `startup_stm32h563xx.s`, `system_stm32h5xx.c`, newlib stubs, `STM32H563xx_FLASH.ld`, `STM32H563xx_RAM.ld` |
| `board/` | `board.c` (`board_init()`: 250 MHz, MPU, ICACHE, console through the BSP, LEDs), exception handlers with the flash ECC hook, HAL and BSP configuration |
| `network/` | `ethernetif.c`: Ethernet MAC, RMII pins, LAN8742 PHY (`edgeist_netif.h`) |
| `edgeist/` | `board_platform.hpp`: `platform/stm32h5` |
| `drivers/` | STM32H5 HAL 1.5.0, CMSIS, NUCLEO BSP (STMicroelectronics) |
| `reference/` | the former STM32CubeMX project, for reference only (not used by the build) |
| `.vscode/` | build, OpenOCD and Cortex-Debug set-up |
