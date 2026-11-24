# SparkFun Thing Plus - ESP32 WROOM (USB-C)

The first board with WLAN, and the first one on ESP-IDF instead of a vendor HAL without an
RTOS. It runs the same Edgeist application as the other boards, over the same abstract network
layer (`edgeist_net.h`), so it can be one node of a cluster with the Ethernet boards and with
PCs ([`doc/networking.md`](../../doc/networking.md)).

| | |
| --- | --- |
| Chip | ESP32-D0WD-V3 (revision 3.0): two Xtensa LX6 cores at 240 MHz, single-precision FPU, 520 KiB SRAM |
| Module | ESP32-WROOM-32E, 16 MiB flash (no PSRAM) |
| USB | CH340C USB-UART: console (UART0, 115200 8N1) and flash download; the Linux kernel driver `ch341` gives `/dev/ttyUSB0` |
| Network | WLAN 802.11 b/g/n, 2.4 GHz, as a station (WPA2/WPA3 or open); no Ethernet |
| LEDs | blue STAT LED on GPIO 13 (`BOARD_LED_OK`); WS2812 RGB LED on GPIO 2: red = error, blue = no network, green = done |
| Toolchain | ESP-IDF v6.1.1 with its `xtensa-esp32-elf-gcc` 15.2 |

## Layout

The board follows the separation of every `boards/<name>`: hardware here, Edgeist in
`boards/common` and the libraries.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the ESP-IDF project (two components, sdkconfig in the build directory) | no |
| `sdkconfig.defaults`, `partitions.csv` | ESP-IDF settings (240 MHz, 1 ms tick, `-O2`, sockets, TCP window) and the flash layout with the `edgeist` checkpoint partition | no |
| `board/` | component `board`: `board.c` (LEDs, name); with `boards/common/drivers/espidf_board` (clock, UID from the eFuse MAC, storage partition mapped with `esp_partition_mmap`, status lines) and `ws2812_rmt` (the RGB LED), shared with the CodeCell C6 | no |
| `network/network.c` | `edgeist_netif_espidf.h`: WLAN station present, no Ethernet, WLAN is the primary interface, full transmit power | no |
| `edgeist/board_platform.hpp` | the Edgeist drivers of the chip: `platform/esp32` (cycle counter, flash driver) | only the selection |
| `main/CMakeLists.txt` | `edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake`: `app_main()`, the application, the ESP-IDF network layer, the Edgeist libraries | the shared firmware |
| `tools/idf.sh`, `tools/console.py` | build and flash; the console over USB with a log (wrappers of `boards/common/tools/esp_idf.sh` and `esp_console.py`) | no |

## Setup (once)

ESP-IDF v6.1.1 and its tools for the ESP32 (about 2.5 GB under `~/esp` and `~/.espressif`):

```bash
mkdir -p ~/esp && cd ~/esp
git clone -b v6.1.1 --recursive --depth 1 --shallow-submodules https://github.com/espressif/esp-idf.git esp-idf-v6.1.1
~/esp/esp-idf-v6.1.1/install.sh esp32
```

No USB driver needs to be installed on Linux: the CH340C is served by the kernel (`ch341`).
The user must be in the group `dialout`. The WLAN goes into a local file that is not part of
the sources, one for all ESP-IDF boards (a `boards/esp32-thing-plus/wlan_credentials.cmake` would
be this board's own and win):

```bash
cp boards/common/wlan_credentials.cmake.example boards/common/wlan_credentials.cmake
# then set EDGEIST_BOARD_WLAN_SSID and EDGEIST_BOARD_WLAN_PASSWORD in it
```

The ESP32 joins 2.4 GHz networks only. Without the file (and without
`-D EDGEIST_BOARD_WLAN_SSID=...`) the radio stays off and the board runs stand-alone.

## Build, flash, console

```bash
boards/esp32-thing-plus/tools/idf.sh build                     # build/esp32-thing-plus
boards/esp32-thing-plus/tools/idf.sh -p /dev/ttyUSB0 flash      # esptool, 460800 Bd, resets into the firmware
boards/esp32-thing-plus/tools/console.py --reset --until "Network: address"
```

`tools/idf.sh` sources ESP-IDF's `export.sh` (`IDF_PATH`, default `~/esp/esp-idf-v6.1.1`)
and runs `idf.py` with this project and the build directory `build/esp32-thing-plus`
(`EDGEIST_ESP_BUILD_DIR` for another one, e.g. one per cluster node). The `EDGEIST_BOARD_*`
settings are those of the other boards (`boards/README.md`), given as `-D` to `idf.sh`; a
value stays in the build directory's cache until it is given again. `tools/console.py` resets
the board through the auto-reset circuit (RTS to EN), prints the console until a pattern or a
time, and writes a log (`--log`); `idf.py monitor` works as well in a terminal.

## What it prints

```text
Network: WLAN started, joining "<SSID>"
Edgeist 2.1.0 on ESP32-THING-PLUS, node 0 of 1, training enabled, core clock 240000000 Hz
Model: 2 layers, 109 bytes, trainable image 31400 bytes, 784 inputs, 10 outputs
Weights: loaded from slot B, checkpoint generation 2 (flash ECC errors seen: 0)
Inference before training: 5 of 5 correct, mean loss 2.293, 4197 us per sample (worst 4516 us)
Training epoch 1 of 3: mean loss 2.293, 11289 us per sample
...
Checkpoint: generation 3 committed to slot A in 404 ms
Edgeist: done
Heap: 85044 bytes free, at least 79216 free since start, largest block 77824 bytes
Network: WLAN joined "<SSID>", channel 11
Network: address 192.168.178.76 on wlan0 (dhcp, wlan)
Status: Adresse 192.168.178.76 (dhcp, wlan)
```

The application runs in its own task on the second core; the WLAN driver, the network stack
and the services of the network layer (announcement, echo, status lines, WLAN reconnection)
run on the first. The stand-alone application does not wait for the network, so its results
can come before the address. Status lines from the network are printed as `Status: ...`.

## Memory

* **Static SRAM** (`.bss` and `.data`) is limited to 176.5 KiB by the ESP32's memory map;
  the rest of the 520 KiB is heap (the WLAN driver and lwIP take theirs from there) or
  belongs to the ROM. The arena and the SRAM copy of the trainable image are static, so
  together they must stay below about 150 KiB. The default arena is 64 KiB (the default
  model needs 47 KiB), which leaves 85 KiB of heap. A cluster worker needs only a few KiB of
  arena: `-D EDGEIST_BOARD_ARENA_BYTES=16384` made room for the 101800-byte trainable image of
  the 784-32-10 MLP below.
* **Flash** (`partitions.csv`): application 3 MiB (model, weights and samples are in its
  read-only data; the ESP32 maps at most 4 MiB of data, application and checkpoint partition
  together), checkpoint partition `edgeist` 1 MiB at 0x310000. Erase it with
  `python -m esptool --port /dev/ttyUSB0 erase-region 0x310000 0x100000`.

## Tested on 2026-11-20

On the board, over its USB connection and the WLAN of a home router (2.4 GHz, WPA2, channel
11), with the laptop in the same WLAN:

* **Stand-alone:** model check, inference 4.2 ms and training 11.3 ms per sample (default
  model, `Linear` 784→10), A/B checkpoints in the flash partition across resets (generations
  1, 2, 3 in turn, commit in about 400 ms). Measured before the kernels loaded their floats
  without a call into the C library: on the Wemos LOLIN32, the same chip, that brought the times
  from 4.21 and 11.3 ms to 1.56 and 5.6 ms ([`../wemos-lolin32/README.md`](../wemos-lolin32/README.md),
  "Speed"). Since the D1 Mini ESP32 the input and the optimizer step no longer check their tensor
  for every element, and the kernels use both cores (`Kernels: on 2 cores`): on that board, the
  same chip, 0.70 and 2.0 ms ([`../d1-mini-esp32/README.md`](../d1-mini-esp32/README.md), "Speed").
  Neither measured again on this board.
* **WLAN:** DHCP address, printed on the console and announced
  (`net_discover.py`: `link=wlan`, `rssi=-51` to `-53`); ping; `net_echo.py`: UDP 100 of 100
  datagrams of 1024 bytes, TCP 256 KiB echoed at 143 KiB/s; status lines from the laptop
  (broadcast and direct) printed as `Status: ...`. The first attempt to join after a reset is
  refused by the access point now and then (reason 202) and the second one succeeds 2 s
  later: a board that is reset does not leave the WLAN, and the access point still holds the
  old association for a moment.
* **Cluster with the PC, ESP32 as worker:** 784-32-10 MLP, node 0 (coordinator) and node 2
  on the PC, node 1 on the ESP32 with layers [1, 3) (ReLU, `Linear` 32→10): 5 epochs of
  training, checkpoint generation 1 committed on all three nodes, and the coordinator's
  repetition in one process gives **identical** inference outputs (100 values), training
  losses (25) and parameters (101800 bytes). The ESP32 accepted one stream and opened
  another; 483 frames each way, arena peak 2580 bytes.
* **Cluster with the PC, ESP32 as coordinator:** the default model and the embedded samples,
  layer 0 on the ESP32, the `Softmax` on the PC: losses 2.303, 2.299, 2.296 and 2.293 after
  training, 1 then 5 of 5 correct, as computed by the PC alone (2.30259, 2.29934, 2.29609,
  2.29285); checkpoint committed on both in 3.3 s.

Over the WLAN a round trip takes 2 to 180 ms (ping average 33 ms) instead of a fraction of a
millisecond on the Ethernet of the lab: the distributed inference took 14 to 191 ms per sample
instead of 4.2 ms. The laptop's own WLAN showed the same spread to the router (1 to 147 ms,
NetworkManager's default power saving), the ESP32 runs without power saving. A
distributed run over WLAN is about correctness and reach, not speed.

A cluster in which this board and the Ethernet boards meet ran on 2026-11-23: three boards on
the switch, this board, the LOLIN32 and the PSOC Edge in the WLAN of the lab bridge, MobileNetV1
and an LSTM PASS against the PC (`examples/train_compare/README.md`, section 14.5;
[`../esp32-poe-iso/README.md`](../esp32-poe-iso/README.md)). `doc/networking.md` says what such a
network needs.

## Cluster node

As on the other boards: the same peer list for every node, the own index, the split, and the
node's entry of the peer list as its static address. Example of the test above (PC
192.168.178.23, ESP32 192.168.178.76, router 192.168.178.1):

```bash
build/host-release/examples/distributed_host/edgeist-make-mlp-model --layers 784,32,10 --seed 1 \
    --model build/esp32_wlan_cluster/mlp.hex --trainable build/esp32_wlan_cluster/mlp_trainable.hex
EDGEIST_ESP_BUILD_DIR=$PWD/build/esp32-thing-plus-node1 boards/esp32-thing-plus/tools/idf.sh \
    -D EDGEIST_BOARD_MODEL=$PWD/build/esp32_wlan_cluster/mlp.hex \
    -D EDGEIST_BOARD_TRAINABLE=$PWD/build/esp32_wlan_cluster/mlp_trainable.hex \
    -D "EDGEIST_BOARD_PEERS=192.168.178.23:47000;192.168.178.76:47000;192.168.178.23:47002" \
    -D EDGEIST_BOARD_NODE_INDEX=1 -D "EDGEIST_BOARD_SPLIT=1;3" -D EDGEIST_BOARD_LEARNING_RATE=0.05 \
    -D EDGEIST_BOARD_ARENA_BYTES=16384 -D EDGEIST_BOARD_GATEWAY=192.168.178.1 -p /dev/ttyUSB0 flash
# on the PC (peers.txt: the same three entries), node 2 and then the coordinator:
B=build/host-release/examples/distributed_host/edgeist-distributed-host
C="--peers peers.txt --model mlp.hex --trainable mlp_trainable.hex --learning-rate 0.05 --split 1,3 --connect-timeout-ms 120000 --checkpoint-dir ckpt"
$B --node 2 $C &
$B --node 0 $C --train-images mnist_train_all_random.bin --test-images mnist_train_all_random.bin --epochs 5 --batch-size 5 --verify
```

The learning rate, optimizer (SGD) and loss (cross entropy) are those of each node's own
build: they must be the same on all nodes. Pick a static address outside the DHCP range of the
router, or the one the router has given this board for good.

## Notes

* **Ethernet on an ESP32:** the ESP-IDF network layer runs Ethernet and WLAN side by side
  (`network/network.c` shows `board_ethernet_install()` for the ESP32's EMAC with an RMII
  PHY). This board cannot have it: the RMII pins are taken by the Qwiic I2C bus (GPIO 21,
  22) and the BOOT button (GPIO 0).
* **The task watchdog** watches only the first core: the application computes on the second
  for seconds at a time (`CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU1=n`).
* **Floating point:** the Edgeist libraries are built with `-ffp-contract=off` as everywhere:
  the Xtensa FPU computes products and sums bit for bit as the PC does (the cluster test
  above). Functions of the C library (`exp`, `log`, `tanh`) can differ in the last bit.
