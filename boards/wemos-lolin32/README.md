# Wemos LOLIN32

A classic ESP32 board, the third on ESP-IDF after the SparkFun Thing Plus ESP32
([`../esp32-thing-plus/README.md`](../esp32-thing-plus/README.md)) and the CodeCell C6
([`../codecell-c6/README.md`](../codecell-c6/README.md)): the same Edgeist application, network
layer and transport, with an early revision of the chip, 4 MiB of flash and one LED. Bringing it up
made Edgeist faster on the ESP32: the layer kernels now load and store their floats without a call
into the C library, and on Xtensa (ESP32, ESP8266) an aligned float with one 32-bit access ("Speed"
below).

| | |
| --- | --- |
| Chip | ESP32-D0WDQ6 of revision **v1.0**: two Xtensa LX6 cores at 240 MHz with FPU, 520 KiB SRAM, 40 MHz crystal |
| Flash | 4 MiB (GigaDevice GD25Q32, ID `c8 4016`) in an ESP32-WROOM-32 module, dual I/O at 80 MHz |
| Radio | WLAN 802.11 b/g/n (2.4 GHz), Bluetooth |
| USB | micro-USB to a CP2104 USB-UART bridge (`10c4:ea60`, Linux driver `cp210x` in the kernel): console (115200 8N1) and flash download on `/dev/ttyUSB0`, with the usual auto-reset circuit |
| LED | one blue LED on GPIO 5, lit when the pin is low |
| Battery | a charger for a LiPo cell (JST connector); the cell's voltage reaches no pin, so the firmware cannot measure it |
| Toolchain | ESP-IDF v6.1.1 with its `xtensa-esp-elf-gcc` 15.2 (the same as for the Thing Plus) |

## Layout

As every `boards/<name>`, and as the Thing Plus ESP32: hardware here, the rest shared.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the ESP-IDF project (two components, sdkconfig in the build directory) | no |
| `sdkconfig.defaults`, `partitions.csv` | ESP-IDF settings (ESP32, 240 MHz, 4 MiB flash at 80 MHz, task watchdog, sockets) and the flash layout with the `edgeist` checkpoint partition | no |
| `board/` | component `board`: `board.c` (the LED and its patterns, name); with `boards/common/drivers/espidf_board` (clock, ID, storage partition, status lines) | no |
| `network/network.c` | `edgeist_netif_espidf.h`: WLAN station, no Ethernet, full transmit power | no |
| `edgeist/board_platform.hpp` | `platform/esp32`, as on the Thing Plus | only the selection |
| `main/CMakeLists.txt` | `edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake`, arena 64 KiB | the shared firmware |
| `tools/idf.sh`, `tools/console.py` | wrappers of `boards/common/tools/esp_idf.sh` and `esp_console.py` with this board's name and port | no |

## Setup, build, flash, console

ESP-IDF v6.1.1 as for the Thing Plus (its README); the WLAN from
`boards/common/wlan_credentials.cmake` (shared by all ESP-IDF boards) or from this board's own
`boards/wemos-lolin32/wlan_credentials.cmake`.

```bash
boards/wemos-lolin32/tools/idf.sh build                     # build/wemos-lolin32
boards/wemos-lolin32/tools/idf.sh -p /dev/ttyUSB0 flash
boards/wemos-lolin32/tools/console.py --reset --until "Network: address"
```

```text
Board: WEMOS-LOLIN32, started after watchdog
Heap: 79268 bytes free when the application starts
Edgeist 2.1.0 on WEMOS-LOLIN32, node 0 of 1, training enabled, core clock 240000000 Hz
Inference before training: 5 of 5 correct, mean loss 2.283, 1561 us per sample (worst 1863 us)
Training epoch 1 of 3: mean loss 2.283, 5604 us per sample
Checkpoint: generation 3 committed to slot A in 367 ms
Network: address 192.168.178.102 on wlan0 (dhcp, wlan)
```

(A later start: the weights of the generations before, retrained once more.)

**The LED** shows the most important state by a pattern: fast blinking (4 Hz) when the application
stopped with an error, slow blinking (1 Hz) while there is no network link, lit when the run is done
or a worker serves a session, dark otherwise.

**Every reset starts twice.** After a reset by the EN line (the RST button, the console, esptool),
the ROM loader of this board fails to read the flash once (`flash read err, 1000`); its RTC
watchdog restarts the chip after about a second, and then it boots. The firmware therefore says
`started after watchdog`. The board did the same with the Arduino firmware it came with, at 40 and
at 80 MHz, and with esptool's reset: a property of this board and early chip revision, before any
code of the firmware runs.

## Speed: floats on Xtensa

ESP-IDF compiles with `-fno-builtin-memcpy`: every `memcpy` is a call into the C library, also the
four-byte copy with which the layer kernels load and store each float (the address of a parameter
in a model image need not be aligned, so the kernels copied). On the ESP32 each element of a matrix
product cost a call. Now (`runtime/src/layers/typed_access.hpp`, `numeric.cpp`, `layers/common.hpp`,
`float_bits.hpp`):

* the element copies use the compiler's own `__builtin_memcpy`, which it expands inline also under
  `-fno-builtin-memcpy` (a byte copy for an unknown address);
* on Xtensa (`EDGEIST_ALIGNED_FLOAT_ACCESS`, on for `__XTENSA__`) the float codec tests the address
  and loads or stores an aligned element with one 32-bit access, which is every element of an
  aligned tensor.

The ESP8266's RTOS SDK compiles without `-fno-builtin-memcpy`: there the copies were inline before,
and only the 32-bit access is new (not measured, the Heltec WiFi Kit 8 was not connected).

The bytes are the same either way: the cluster runs below are bit-identical to the PC, and the host
tests run the kernels once more through the aligned path (`*_aligned_floats` in
`tests/CMakeLists.txt`). Measured on this board with the default model (MNIST, `Linear(784 -> 10)`):

| | before | after |
| --- | --- | --- |
| Inference per sample | 4.21 ms | 1.56 ms |
| Training per sample | 11.3 ms | 5.6 ms |
| Calls of `memcpy` in the element loops of the kernels | one per float loaded or stored | none (the calls left copy whole 24-byte structures, once per call of a layer) |

Since the D1 Mini ESP32 (the same chip and revision) the input and the optimizer step no longer
check their tensor for every element, and the kernels use both cores (`Kernels: on 2 cores`): on
that board 0.98 and 2.94 ms on one core, 0.70 and 2.0 ms on two
([`../d1-mini-esp32/README.md`](../d1-mini-esp32/README.md), "Speed"); not measured again on this one.

## Tested on 2026-11-20 (laptop on the router's Ethernet, board in its WLAN)

* **Chip and flash:** ESP32-D0WDQ6 v1.0, 4 MiB flash, MAC 24:0a:c4:00:00:32; ESP-IDF v6.1's default
  minimum revision (v0.0) takes it.
* **Default application:** inference, three epochs of retraining from the factory weights (loss
  2.303, 2.299, 2.296; 1 then 5 of 5 correct), checkpoint in 0.21 to 0.37 s; after a reset loaded
  again (slot A, then slot B). Arena peak 47 120 of 65 536 bytes, stack 3 112 of 32 768 bytes,
  79 KB of heap at the start. The LED blinks slowly until the WLAN is joined, then stays lit.
* **WLAN:** DHCP (192.168.178.102), announcement (`link=wlan rssi=-49`), ping (1.5 to 78 ms, up to
  1 s in the first seconds after the start), UDP echo 100 of 100 at 9.4 ms per round trip, TCP echo
  of 256 KiB at 181 KiB/s, status lines from the laptop (with umlauts) printed as `Status: ...`.
* **Cluster with the PC, LOLIN32 as worker:** the 784-32-10 MLP, nodes 0 and 2 on the PC, node 1 on
  the LOLIN32 with layers [1, 3): 5 epochs, checkpoint on all three nodes, and the coordinator's
  repetition in one process gives **identical** inference outputs (100 values), training losses
  (25) and parameters (101 800 bytes), with the new float access.
* **Cluster with the PC, LOLIN32 as coordinator:** the default model and the embedded samples, the
  `Softmax` on the PC: losses 2.303, 2.299, 2.296 and 2.293 after training, 1 then 5 of 5 correct,
  as computed by the PC alone; checkpoint on both nodes in 0.67 s.

Not tested: battery operation, Bluetooth.

## Cluster node

As on the Thing Plus (its README has the full example); the node's entry of the peer list is its
static address (here: PC 192.168.178.38 on the router's Ethernet, LOLIN32 192.168.178.102):

```bash
build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 784,32,10 --seed 1 \
    --model build/lolin32_cluster/mlp.hex --trainable build/lolin32_cluster/mlp_trainable.hex
EDGEIST_ESP_BUILD_DIR=$PWD/build/wemos-lolin32-node1 boards/wemos-lolin32/tools/idf.sh \
    -D EDGEIST_BOARD_MODEL=$PWD/build/lolin32_cluster/mlp.hex \
    -D EDGEIST_BOARD_TRAINABLE=$PWD/build/lolin32_cluster/mlp_trainable.hex \
    -D "EDGEIST_BOARD_PEERS=192.168.178.38:47000;192.168.178.102:47000;192.168.178.38:47002" \
    -D EDGEIST_BOARD_NODE_INDEX=1 -D "EDGEIST_BOARD_SPLIT=1;3" -D EDGEIST_BOARD_LEARNING_RATE=0.05 \
    -D EDGEIST_BOARD_ARENA_BYTES=16384 -D EDGEIST_BOARD_GATEWAY=192.168.178.1 -p /dev/ttyUSB0 flash
```

## Notes

* **The firmware the board came with** (an Arduino sketch, and remains of Espressif's AT firmware)
  was read before the first flash: `build/wemos-lolin32-factory-flash.bin` (4 MiB, not in the
  sources). Back with
  `~/.espressif/python_env/idf6.1_py3.13_env/bin/python -m esptool -p /dev/ttyUSB0 write-flash 0 build/wemos-lolin32-factory-flash.bin`.
* **The ESP32 maps at most 4 MiB of flash data** at a time; on this board that is all of it, the
  application and the checkpoint partition together.
* **The task watchdog** watches only the first core, as on the Thing Plus: the application computes
  on the second for seconds at a time.
