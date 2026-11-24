# D1 Mini ESP32

An ESP32 board of the size of a Wemos D1 Mini (34 x 39 mm, the D1 Mini's pins in the inner rows),
the fourth on ESP-IDF after the SparkFun Thing Plus ESP32
([`../esp32-thing-plus/README.md`](../esp32-thing-plus/README.md)), the CodeCell C6
([`../codecell-c6/README.md`](../codecell-c6/README.md)) and the Wemos LOLIN32
([`../wemos-lolin32/README.md`](../wemos-lolin32/README.md)): the same Edgeist application, network
layer and transport. Bringing it up gave Edgeist two things that every ESP32 board has from now on:
the kernels use **both cores** of the chip, and the input of a model and the optimizer step no
longer check their tensor for every element ("Speed" below).

| | |
| --- | --- |
| Chip | ESP32-D0WDQ6 of revision **v1.0**: two Xtensa LX6 cores at 240 MHz with FPU, 520 KiB SRAM, 40 MHz crystal |
| Flash | 4 MiB (Zbit ZB25VQ32, ID `5e 4016`) in an ESP32-WROOM-32 module, dual I/O at 80 MHz |
| Radio | WLAN 802.11 b/g/n (2.4 GHz), Bluetooth |
| USB | micro-USB to a CP2104 USB-UART bridge (`10c4:ea60`, Linux driver `cp210x` in the kernel): console (115200 8N1) and flash download on `/dev/ttyUSB0`, with the usual auto-reset circuit |
| LED | one blue LED on GPIO 2, lit when the pin is high |
| Toolchain | ESP-IDF v6.1.1 with its `xtensa-esp-elf-gcc` 15.2 (the same as for the Thing Plus) |

## Layout

As every `boards/<name>`, and as the LOLIN32: hardware here, the rest shared.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the ESP-IDF project (two components, sdkconfig in the build directory) | no |
| `sdkconfig.defaults`, `partitions.csv` | ESP-IDF settings (ESP32, 240 MHz, 4 MiB flash at 80 MHz, task watchdog, sockets) and the flash layout with the `edgeist` checkpoint partition (as on the LOLIN32) | no |
| `board/` | component `board`: `board.c` (the LED and its patterns, name); with `boards/common/drivers/espidf_board` (clock, ID, storage partition, status lines) | no |
| `network/network.c` | `edgeist_netif_espidf.h`: WLAN station, no Ethernet, full transmit power | no |
| `edgeist/board_platform.hpp` | `platform/esp32`, as on the LOLIN32 | only the selection |
| `main/CMakeLists.txt` | `edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake`, arena 64 KiB | the shared firmware |
| `tools/idf.sh`, `tools/console.py` | wrappers of `boards/common/tools/esp_idf.sh` and `esp_console.py` with this board's name and port | no |

## Setup, build, flash, console

ESP-IDF v6.1.1 as for the Thing Plus (its README); the WLAN from
`boards/common/wlan_credentials.cmake` (shared by all ESP-IDF boards) or from this board's own
`boards/d1-mini-esp32/wlan_credentials.cmake`.

```bash
boards/d1-mini-esp32/tools/idf.sh build                     # build/d1-mini-esp32
boards/d1-mini-esp32/tools/idf.sh -p /dev/ttyUSB0 flash
boards/d1-mini-esp32/tools/console.py --reset --until "Network: address"
```

```text
Board: D1-MINI-ESP32, started after power-on
Heap: 79580 bytes free when the application starts
Kernels: on 2 cores
Edgeist 2.1.0 on D1-MINI-ESP32, node 0 of 1, training enabled, core clock 240000000 Hz
Inference before training: 1 of 5 correct, mean loss 2.303, 698 us per sample (worst 1143 us)
Training epoch 1 of 3: mean loss 2.303, 2001 us per sample
Checkpoint: generation 1 committed to slot A in 322 ms
Network: address 192.168.178.112 on wlan0 (dhcp, wlan)
```

`Kernels: on 2 cores` says that the helper task of the kernels runs on the first core
(`-D EDGEIST_BOARD_KERNEL_CORES=1` at configure time leaves it out: `Kernels: on 1 core`).

**The LED** shows the most important state by a pattern, as on the LOLIN32: fast blinking (4 Hz)
when the application stopped with an error, slow blinking (1 Hz) while there is no network link,
lit when the run is done or a worker serves a session, dark otherwise. GPIO 2 is also a strapping
pin of the ROM loader, which must not be high when the chip starts for a download; the LED towards
ground keeps it low.

## Speed: two cores, and no check per element

Measured on this board with the default model (MNIST, `Linear(784 -> 10)`), each run from the
factory weights, with the same losses (2.303, 2.299, 2.296; 2.293 after training) in all three:

| | before | one core | two cores |
| --- | --- | --- | --- |
| Inference per sample | 1.53 ms | 0.98 ms | 0.70 ms |
| Training per sample | 5.5 ms | 2.94 ms | 2.0 ms |

*Before* is the firmware as it was on the LOLIN32 (on this board, the same chip). Two changes made
the difference:

* **No check per element.** `encode_float_span()` (the input of a model), `decode_to_float_span()`
  and the optimizer step of `ModelRuntime` (`apply_typed_optimizer()`) went through
  `write_typed_value()` / `read_typed_value()` for every element, and each of those checked the
  whole tensor view again: on an ESP32 that cost more than the matrix product of the layer. They now
  check the view once and then copy (float32) or convert (fp16, int8) every element as those
  functions do, which cannot fail for a valid view; the optimizer reads and writes through the
  codecs of the kernels (`runtime/src/layers/typed_access.hpp`). Every board has this; on the PC the
  training step of this model went from 297 to 23 us.
* **Two cores.** The firmware runs the application on the second core and the WLAN driver and the
  network on the first, which waits for packets most of the time. A helper task on the first core
  (`platform/esp32/second_core.hpp`, priority below every network task) now takes part in the loops
  of the kernels: `parallel_for()` (`runtime/include/edgeist/runtime/parallel.hpp`) hands the rows of
  the matrix kernels (Linear, LSTM, GRU, forward and backward), the output channels of the Conv2d
  forward pass and the parameters of the optimizer step to both cores in chunks. Each row, channel or
  parameter is computed by one core in the order of the loop, so the results are the same bits on one
  core and on two (the host tests run every kernel and training test once more with the chunks in
  reverse order and with a second thread; the cluster runs below are bit-identical to the PC).

The matrix product alone and the hand-over, from a benchmark built into the application for one
run (`kernels::matvec`, 10 x 784 in fp32, 200 calls; the hand-over 1 000 times):

| | cycles | time |
| --- | --- | --- |
| `matvec` 10 x 784 on one core | 166 531 | 694 us, 21 cycles per multiply-add |
| the same on two cores | 86 802 | 362 us |
| waking the helper until it has taken its item and is done | 5 513 on average (once 234 212, while the WLAN was joining) | 23 us |
| a run the caller finishes before the helper wakes up | 1 107 | 4.6 us |

The matrix product runs 1.92 times as fast; the rest of an inference (about 0.3 ms: the Softmax,
the bookkeeping of the runtime, the copy of the input) stays on one core. A split pays from about
500 multiply-adds on; `platform/esp32` splits loops from 2 048 on, in chunks of 256.

A small convolutional network (`examples/mnist_tiny/make_model.py --conv`: two 3 x 3 convolutions
with 8 and 16 channels, 70 560 multiply-adds per sample) shows what the split does to Conv2d:

| | one core | two cores |
| --- | --- | --- |
| Inference per sample | 10.8 ms | 6.4 ms |
| Training per sample | 27.2 ms | 22.7 ms |

The backward pass of Conv2d stays on one core: the input gradients of all output channels add up in
the same elements, in an order a split by channel would change (`doc/convolution.md`, section 3).

## Tested on 2026-11-20 (laptop on the router's Ethernet, board in its WLAN)

* **Chip and flash:** ESP32-D0WDQ6 v1.0, 4 MiB flash, MAC c8:c9:a3:00:00:d1; ESP-IDF v6.1's default
  minimum revision (v0.0) takes it. Unlike the LOLIN32 of the same revision it starts at once after
  every reset.
* **Default application, one and two cores:** inference, three epochs of retraining from the factory
  weights, checkpoint in 0.31 to 0.35 s, loaded again after a reset. Arena peak 47 120 of 65 536
  bytes, stack 3 184 of 32 768 bytes, 79.6 KB of heap at the start. The LED blinks slowly until the
  WLAN is joined, then stays lit.
* **WLAN:** DHCP (192.168.178.112), announcement (`link=wlan rssi=-69`), ping 20 of 20 (1.3 to 52 ms),
  UDP echo 100 of 100 at 4.1 ms per round trip, TCP echo of 256 KiB at 282 KiB/s, status lines from
  the laptop (with umlauts) printed as `Status: ...`.
* **Cluster with the PC, D1 Mini as worker, kernels on two cores:** the 784-32-10 MLP, nodes 0 and 2
  on the PC, node 1 on the D1 Mini with layers [1, 3): 5 epochs, checkpoint on all three nodes, and
  the coordinator's repetition in one process gives **identical** inference outputs (100 values),
  training losses (25) and parameters (101 800 bytes). 483 frames each way, arena peak 2 580 bytes.
* **Cluster with the PC, D1 Mini as coordinator:** the default model and the embedded samples, the
  `Softmax` on the PC: losses 2.303, 2.299, 2.296 and 2.293 after training, 1 then 5 of 5 correct,
  as computed by the PC alone; 159 frames; checkpoint on both nodes in 1.65 and 1.76 s (kernels on
  two cores), 1.64 and 3.0 s (on one core).
* **Commit over this WLAN:** one coordinator run of six stopped at the commit with
  `checkpoint commit failed: Timeout: peer did not send the expected bytes in time`. The coordinator
  waits 2 s for each answer (`NodeConfig::io_timeout_ms`); during a commit the board writes its
  flash, which halts the first core and with it the WLAN for every erase, and this board's signal
  was weak (-69 dBm, the LOLIN32's -49 dBm). The commit takes as long with one core for the kernels:
  the helper has no part in it.
* **Again on 2026-11-21**, after the stream joined the shared network layer
  (`boards/common/network/sockets/edgeist_net_stream.c`; the default application opens none): the
  same default run (5 of 5 after training, checkpoint generation 6 to slot B in 297 ms), DHCP
  (192.168.178.112; the first association was refused once with reason 202, the next one worked), the
  announcement as before (`rssi=-60 echo=7`, no `stream=`), UDP echo 100 of 100, TCP echo of 256 KiB
  at 243 KiB/s, a status line from the laptop printed. The round trips were longer that day, 20 to
  25 ms for the echo: a ping took 34 ms on average to this board and 35 ms to the Raspberry Pi Zero W
  in the same WLAN, so the WLAN, not the board.
* **Cluster of three processors, 2026-11-21:** node 1 between the PC (coordinator) and the Raspberry
  Pi Zero W (`boards/common/tools/distribute_model.py`): an MLP 784-32-10, layer [1, 2) here, 10
  epochs, checkpoint on all three, identical to one process on the PC; 543 frames, arena peak 1 220
  bytes. The script built the node in its own build directory, flashed it and put the default
  firmware back afterwards.

Not tested: Bluetooth.

## Cluster node

As on the LOLIN32 (the Thing Plus README has the full example); the node's entry of the peer list is
its static address (here: PC 192.168.178.38 on the router's Ethernet, D1 Mini 192.168.178.112):

```bash
build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 784,32,10 --seed 1 \
    --model build/d1_cluster/mlp.hex --trainable build/d1_cluster/mlp_trainable.hex
EDGEIST_ESP_BUILD_DIR=$PWD/build/d1-mini-esp32-node1 boards/d1-mini-esp32/tools/idf.sh \
    -D EDGEIST_BOARD_MODEL=$PWD/build/d1_cluster/mlp.hex \
    -D EDGEIST_BOARD_TRAINABLE=$PWD/build/d1_cluster/mlp_trainable.hex \
    -D "EDGEIST_BOARD_PEERS=192.168.178.38:47000;192.168.178.112:47000;192.168.178.38:47002" \
    -D EDGEIST_BOARD_NODE_INDEX=1 -D "EDGEIST_BOARD_SPLIT=1;3" -D EDGEIST_BOARD_LEARNING_RATE=0.05 \
    -D EDGEIST_BOARD_ARENA_BYTES=16384 -D EDGEIST_BOARD_GATEWAY=192.168.178.1 -p /dev/ttyUSB0 flash
```

## Notes

* **The firmware the board came with** (Espressif's AT firmware 1.1.2 on ESP-IDF v3.0.3, with OTA
  partitions) was read before the first flash: `build/d1-mini-esp32-factory-flash.bin` (4 MiB, not in
  the sources). Back with
  `~/.espressif/python_env/idf6.1_py3.13_env/bin/python -m esptool -p /dev/ttyUSB0 write-flash 0 build/d1-mini-esp32-factory-flash.bin`.
* **Measuring from the factory weights:** `idf.py flash` starts the new firmware right away, which
  then trains and commits a checkpoint before a console is attached. Erase the checkpoint partition
  afterwards without starting the chip,
  `python -m esptool -p /dev/ttyUSB0 --after no-reset erase-region 0x300000 0x100000`, and start it
  with `tools/console.py --reset`.
* **The task watchdog** watches only the first core, as on the Thing Plus: the application computes
  on the second for seconds at a time. The helper of the kernels waits between two kernels, so the
  idle task of the first core gets its turn.
