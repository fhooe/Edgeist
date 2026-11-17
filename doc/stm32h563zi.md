# NUCLEO-H563ZI firmware

`examples/stm32-h563zi` is the Edgeist firmware for the ST NUCLEO-H563ZI board
(STM32H563ZI: Cortex-M33 with FPU, 2 MiB flash, 640 KiB RAM, Ethernet). It is
bare metal: no RTOS, lwIP polled from the main loop, C++ built with
`-fno-exceptions -fno-rtti`.

What it does after reset:

1. brings up the clock (250 MHz), the ST-LINK virtual COM port and Ethernet;
2. validates the NMCF model stored in flash;
3. scans the two checkpoint slots and loads the newest valid one into SRAM
   (the factory weights on first boot, or if both slots are damaged);
4. creates a `ModelRuntime` on a static arena and prints the memory plan;
5. runs inference on the sample records stored in flash, with the time per
   sample;
6. runs a training round over the same samples (if training is compiled in),
   runs inference again and commits the trained weights as a new checkpoint;
7. prints the arena peak and keeps serving the network.

After the next reset step 3 reports the committed generation, so the effect of
on-device training survives a power cycle.

Built as a **cluster node** (see below), the same firmware runs one layer range
of the model and talks to the other boards with the protocol of
`doc/distributed_protocol.md`.

## Verification status

| Part | How it is checked |
| --- | --- |
| Edgeist runtime, checkpoint manager, protocol, coordinator and worker | host tests, all presets |
| `lwip_tcp` transport | host test against the same lwIP 2.1.2 sources over a loopback interface (`tests/test_lwip_tcp.cpp`) |
| flash sector arithmetic | host test with the STM32H563 values (`tests/test_stm32h5_flash_layout.cpp`) |
| firmware builds for Cortex-M33 with `arm-none-eabi-gcc`, in both presets, as cluster node and without training | CI job `firmware` |
| HAL flash calls, ECC/NMI handling, Ethernet, timing, the console | **only on a board** |

The firmware has not been run on hardware since it was moved onto the v2
libraries. Treat the items in the last row as untested until it has been.

## Requirements

* `arm-none-eabi-gcc` with newlib and the C++ library. On Debian/Ubuntu:
  `gcc-arm-none-eabi libnewlib-arm-none-eabi libstdc++-arm-none-eabi-newlib`.
  The sources are C++20; CI uses the GCC 13 packaged with Ubuntu 24.04. The
  devcontainer of this repository installs the three packages.
* CMake 3.25 or newer (preset file version 6) and Ninja.
* For flashing and debugging: OpenOCD with STM32H5 support and
  `gdb-multiarch` (both in the devcontainer), or any ST-LINK tool that takes
  an `.elf`, `.hex` or `.bin`.

## Build

```sh
cmake --preset stm32h563zi-debug      # -O0 -g3
cmake --build --preset stm32h563zi-debug

cmake --preset stm32h563zi-release    # -Os
cmake --build --preset stm32h563zi-release
```

Outputs in `build/<preset>/examples/stm32-h563zi/`:
`edgeist-stm32h563zi.elf`, `.bin` (loaded at `0x08000000`), `.hex`, `.map`.
The build ends with the linker's memory usage table and `arm-none-eabi-size`.

The toolchain file is `cmake/toolchains/arm-none-eabi-gcc.cmake`.
`cmake/toolchains/starm-clang.cmake` is the equivalent for ST's clang
distribution; it is not built in CI.

## Flash and debug

Command line, with the board connected by its ST-LINK USB port:

```sh
openocd -f interface/stlink-dap.cfg -c "transport select dapdirect_swd" \
        -f target/stm32h5x.cfg -c "adapter speed 200" \
        -c "program build/stm32h563zi-debug/examples/stm32-h563zi/edgeist-stm32h563zi.elf verify reset exit"
```

VS Code: open the folder `examples/stm32-h563zi`. `.vscode/` contains

* a build task (`cmake --preset stm32h563zi-debug` + build, run from the
  repository root),
* an `openocd` task that programs the `.elf` and stays connected, and
* the launch configuration **STM32H563ZI Debug** (Cortex-Debug extension,
  `gdb-multiarch`), which stops at `main`.

The OpenOCD executable is the setting `edgeist.openocd` in
`.vscode/settings.json`. Its default, `/usr/local/bin/sudoopenocd`, is the
wrapper the devcontainer provides; set it to `openocd` elsewhere.

## Console

ST-LINK virtual COM port (USART3 on PD8/PD9), **115200 baud, 8N1**. The lines
below show the format; `<...>` are values measured on the board.

```
Edgeist 2.0.0 on NUCLEO-H563ZI, node 0 of 1, training enabled, core clock 250000000 Hz
Model: 2 layers, 109 bytes, trainable image 31400 bytes, 784 inputs, 10 outputs
Weights: loaded from factory image, checkpoint generation 0 (flash ECC errors seen: 0)
Memory plan: model in flash 109, trainable image 31400 (SRAM copy 31400), persistent SRAM <n>, activations <n>, gradients <n>, optimizer state <n>, temporaries <n>, peak arena <n> bytes
Layers [0, 2) run on this board
  sample 0: label <l>, predicted <p>, <t> us
  ...
Inference before training: <c> of 5 correct, mean loss <x.xxx>, <t> us per sample (worst <t> us)
Training epoch 1 of 3: mean loss <x.xxx>, <t> us per sample
Training epoch 2 of 3: mean loss <x.xxx>, <t> us per sample
Training epoch 3 of 3: mean loss <x.xxx>, <t> us per sample
Inference after training: <c> of 5 correct, mean loss <x.xxx>, <t> us per sample (worst <t> us)
Checkpoint: generation 1 committed to slot A in <t> ms
Arena: peak <n> of 262144 bytes
Edgeist: done
Network: DHCP address <a.b.c.d>
```

After a reset the third line reads `loaded from slot A, checkpoint generation
1`, and the next commit goes to slot B.

LEDs: green on when the run completed (on a worker: while it serves a
session), yellow while there is no Ethernet link, red when the application
stopped with an error. The error is printed as
`<what>: <ErrorCode>: <message>` followed by `Edgeist: stopped`.

Times are measured with `CycleTimer` (`platform/stm32h5`): the Cortex-M33
cycle counter `DWT->CYCCNT`, extended by the HAL millisecond tick so that
intervals longer than one 32-bit wrap (about 17 s at 250 MHz) stay exact.

## Memory layout

Flash, from `STM32H563xx_FLASH.ld` (2 banks of 1 MiB, 8 KiB sectors):

| Address | Size | Content |
| --- | ---: | --- |
| `0x08000000` | 1856 KiB | firmware, including `.rodata.edgeist_model`, `.rodata.edgeist_trainable` (factory weights) and `.rodata.edgeist_samples` |
| `0x081D0000` | 128 KiB | checkpoint region: slot A and slot B, 8 sectors each (bank 2, sectors 104 to 119) |
| `0x081F0000` | 64 KiB | not used (bank 2, sectors 120 to 127), see below |

The model, the factory weights and the samples are included with `.incbin`
(`App/assets.S`) and are never written. The checkpoint region is described to
the firmware by linker symbols:

```
__edgeist_checkpoint_start   first byte of the region
__edgeist_checkpoint_end     one past its last byte
__edgeist_flash_sector_size  0x2000
```

The linker script fails the build (`ASSERT`) if the region does not start on
a sector boundary, does not hold an even number of sectors, overlaps the
firmware or runs past the end of the flash. To resize it, change the lengths
of `FLASH` and `CHECKPOINT` in the `MEMORY` block; a slot must hold the
trainable image plus 80 bytes of header and commit marker, rounded up to the
16-byte program unit.

The last 64 KiB are left free because ST's application note AN4894 describes
sectors 120 to 127 as the ones the STM32H563 can turn into its high-cycle
data area; keeping checkpoints out of them leaves that option open.

RAM (640 KiB): the static arena (`EDGEIST_BOARD_ARENA_BYTES`, default
256 KiB), the SRAM copy of the weights (size of the trainable image), lwIP's
heap and pools, 16 KiB heap and 16 KiB minimum stack. The heap is used once,
at start-up: `ModelInfo` and `ModelRuntime` keep their per-layer tables in
`std::vector`. Nothing is allocated during inference or training. The linker
prints the totals at the end of every build; the default configuration uses
about 390 KiB.

`STM32H563xx_RAM.ld` (selected with `EDGEIST_BOARD_LINKER_SCRIPT`) loads the
firmware into RAM for debugging; the checkpoint region stays in flash.

## Flash driver

`Stm32H5FlashDriver` (`platform/stm32h5`) implements `edgeist::FlashDriver`
on the ST HAL. Sector size, sectors per bank and bank size are the HAL's
`FLASH_SECTOR_SIZE`, `FLASH_SECTOR_NB` and `FLASH_BANK_SIZE`; the program unit
is the 128-bit quad-word of `HAL_FLASH_Program(FLASH_TYPEPROGRAM_QUADWORD)`.
`doc/checkpointing.md` describes erase, programming, cache invalidation and
the handling of ECC errors.

`Core/Src/stm32h5xx_it.c` calls `stm32h5_flash_nmi_handler()` at the start of
`NMI_Handler()`. This is required: on the STM32H5 a double ECC error on a
flash read is delivered as an NMI, and a slot whose programming was
interrupted by a power loss can produce one. With the hook, the read returns,
the slot fails its CRC check and the other slot (or the factory image) is
used. The number of such events is printed in the `Weights:` line.

## Configuration

All settings are CMake cache variables; pass them with `-D` when configuring
a preset. `App/edgeist_board_config.h.in` turns them into the header the
firmware includes. No address is fixed in the sources.

| Variable | Default | Meaning |
| --- | --- | --- |
| `EDGEIST_BOARD_MODEL` | `examples/mnist_training/model.hex` | NMCF model |
| `EDGEIST_BOARD_TRAINABLE` | `examples/mnist_training/model_trainable.hex` | factory trainable image |
| `EDGEIST_BOARD_SAMPLES` | `examples/mnist_training/mnist_train_all_random.bin` | sample records (784 float32 + 1 label byte each) |
| `EDGEIST_BOARD_TRAIN_EPOCHS` | `3` | epochs of the training round; `0` skips training and the commit |
| `EDGEIST_BOARD_BATCH_SIZE` | `5` | micro-batch size |
| `EDGEIST_BOARD_LEARNING_RATE` | `0.01` | learning rate (SGD, cross-entropy) |
| `EDGEIST_BOARD_ARENA_BYTES` | `262144` | static arena |
| `EDGEIST_BOARD_USE_DHCP` | `ON` | stand-alone board: DHCP, static address as fall-back |
| `EDGEIST_BOARD_STATIC_IP` / `_NETMASK` / `_GATEWAY` | `192.168.31.250` / `255.255.255.0` / `192.168.31.1` | static address of a stand-alone board |
| `EDGEIST_BOARD_PEERS` | empty | cluster: `;`-separated `<ipv4>:<port>` of node 0, 1, … |
| `EDGEIST_BOARD_NODE_INDEX` | `0` | cluster: which node this image is for |
| `EDGEIST_BOARD_SPLIT` | empty | cluster: first layer of node 1, 2, …; empty divides the layers evenly |
| `EDGEIST_BOARD_LINKER_SCRIPT` | `STM32H563xx_FLASH.ld` | linker script |
| `EDGEIST_ENABLE_TRAINING` | `ON` | `OFF` builds an inference-only firmware |

The firmware checks at start-up that model, weights and samples fit the build
(input size 784, at most 64 outputs, trainable image of the size it was built
for) and stops with a message otherwise.

## Network

lwIP 2.1.2 (`third_party/lwip`) with `NO_SYS = 1`, configured by
`Core/Inc/lwipopts.h`. `edgeist_network_poll()` in `Core/Src/lwip.c` is one
pass of the stack: received frames, lwIP timers, link state, DHCP. The
application calls it while it waits, and `main()` calls it forever once the
application has finished, so the board keeps answering ping.

* **Stand-alone:** DHCP. If no server answers, the static address is used.
  With `EDGEIST_BOARD_USE_DHCP=OFF` the static address is used from the start.
* **Cluster node:** always static; the address is the board's own entry in
  `EDGEIST_BOARD_PEERS`.
* **MAC address:** `02:ED:xx:xx:xx:xx`, locally administered, with the last
  four bytes derived from the 96-bit device UID, so boards on one network do
  not collide.

## Several boards, one model

Build one image per board from the same peer list:

```sh
cmake --preset stm32h563zi-release -B build/h563-node0 \
      "-DEDGEIST_BOARD_PEERS=192.168.31.250:47000;192.168.31.251:47000" -DEDGEIST_BOARD_NODE_INDEX=0
cmake --build build/h563-node0

cmake --preset stm32h563zi-release -B build/h563-node1 \
      "-DEDGEIST_BOARD_PEERS=192.168.31.250:47000;192.168.31.251:47000" -DEDGEIST_BOARD_NODE_INDEX=1
cmake --build build/h563-node1
```

Flash each image to its board and connect the boards to one switch (or to
each other). The order of power-up does not matter: the board with the lower
index listens, the other one connects and retries.

* Node 0 is the coordinator. It owns the samples and prints the same report
  as a stand-alone board, with `Cluster:` lines for the connection, the
  session and the two-phase checkpoint commit on all boards.
* Every other node is a worker. It prints
  `Worker: session ended, <n> frames received, ...` after each session and
  waits for the next one; reset node 0 to start another run.
* All boards must be built with the same model, weights, learning rate,
  training switch and split. The session handshake compares them and refuses
  a board that differs.

The model in the default build has two layers (`Linear`, `Softmax`), so it can
be split across two boards: node 0 runs the linear layer, node 1 the softmax
and the loss. For more boards use a model with more layers, for example one
written by `edgeist-make-mlp-model` (`examples/distributed_host`), together
with `EDGEIST_BOARD_SPLIT`.

The transport is `edgeist::distributed::LwipTcpTransport`; the host program
`edgeist-distributed-host` speaks the same protocol, so a PC can take the
place of a board during bring-up.

This set-up has been compiled but not run on two boards.

## Regenerating code with STM32CubeMX

`stm32-h563zi.ioc` is the CubeMX project. Regenerating rewrites the files
under `Core/`, `Drivers/` and `cmake/stm32cubemx/`. Edits inside
`USER CODE BEGIN/END` blocks survive; these do not and have to be repeated:

| File | What Edgeist needs |
| --- | --- |
| `Core/Inc/stm32h5xx_hal_conf.h` | `#define HAL_UART_MODULE_ENABLED` (console) |
| `Core/Inc/stm32h5xx_nucleo_conf.h` | `USE_BSP_COM_FEATURE` and `USE_COM_LOG` set to `1U` |
| `cmake/stm32cubemx/CMakeLists.txt` | `stm32h5xx_hal_uart.c` and `stm32h5xx_hal_uart_ex.c` in `STM32_Drivers_Src` |
| `STM32H563xx_FLASH.ld`, `STM32H563xx_RAM.ld` | the `CHECKPOINT` region, its symbols and checks; heap and stack sizes |

`Core/Src/lwip.c`, `Core/Src/ethernetif.c`, `Core/Inc/lwip.h` and
`Core/Inc/lwipopts.h` are not generated and are left alone. The generated
top-level `CMakeLists.txt` and toolchain files are not used: the board is
built from the repository root with `examples/stm32-h563zi/CMakeLists.txt`.

## Third-party code

| Component | Location | Licence file |
| --- | --- | --- |
| STM32H5 HAL driver 1.5.0 | `examples/stm32-h563zi/Drivers/STM32H5xx_HAL_Driver` | `LICENSE.md`, `LICENSE.txt` there |
| CMSIS core and STM32H5 device headers | `examples/stm32-h563zi/Drivers/CMSIS` | `LICENSE.txt` there |
| NUCLEO BSP, LAN8742 PHY driver | `examples/stm32-h563zi/Drivers/BSP` | `LICENSE.md`, `LICENSE.txt` in `STM32H5xx_Nucleo`; file headers |
| lwIP 2.1.2 | `third_party/lwip` | `COPYING` |

The HAL UART module (`stm32h5xx_hal_uart*.{c,h}`) was added from the same HAL
release; the other files are those of the pre-v2 example. Third-party sources
are compiled without the Edgeist warning flags and are not covered by the
project's lint configuration.
