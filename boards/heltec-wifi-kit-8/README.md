# Heltec WiFi Kit 8 (HTIT-W8266)

The smallest board of the lab and the first one without ESP-IDF: an ESP8266 with 80 KiB of data
RAM, WLAN and a small OLED. Edgeist runs on it with the ESP8266 RTOS SDK, Espressif's SDK of the
ESP8266 with the build system of ESP-IDF v4.0, and with the same application, network layer and
cluster transport as the ESP32 boards ([`../esp32-thing-plus/README.md`](../esp32-thing-plus/README.md),
[`../codecell-c6/README.md`](../codecell-c6/README.md)). Its display shows, like the one of the Keil
MCBSTM32F200 ([`../mcbstm32f200/README.md`](../mcbstm32f200/README.md)), **the class the models of the
network recognise**, and nothing else.

| | |
| --- | --- |
| Chip | ESP8266EX: one Xtensa L106 core at 160 MHz (26 MHz crystal), **no FPU** (software floating point, its basic operations in the chip's ROM); 96 KiB of data RAM, 48 KiB of instruction RAM |
| Flash | 4 MiB SPI flash (Winbond W25Q32, ID `ef 4016`), dual I/O at 80 MHz |
| Radio | WLAN 802.11 b/g/n, 2.4 GHz |
| USB | micro-USB to a CP2104 USB-UART bridge (`10c4:ea60`, Linux driver `cp210x` in the kernel): console (115200 8N1) and flash download on `/dev/ttyUSB0`, with the usual auto-reset circuit (DTR, RTS to EN and GPIO 0) |
| Display | 0.91" OLED, 128 x 32 pixels, SSD1306 at I2C address 0x3C on SDA GPIO 4 / SCL GPIO 5, reset GPIO 16 |
| Buttons | PRG (GPIO 0, also the ROM loader at reset), RST |
| LED | none for the firmware: the display shows an error of the application (`FEHLER`) |
| Toolchain | ESP8266 RTOS SDK v3.4 with its `xtensa-lx106-elf-gcc` 8.4.0 (esp-2020r3) |

## Layout

As every `boards/<name>`, and as the ESP32 boards: hardware here, the rest shared.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | the SDK project (two components, sdkconfig in the build directory) | no |
| `sdkconfig.defaults`, `partitions.csv` | SDK settings (160 MHz, flash at 80 MHz, console at 115200, stacks, sockets, TCP buffers) and the flash layout with the `edgeist` checkpoint partition | no |
| `board/` | component `board`: `board.c` (name, LEDs, what the display shows), `display.c` (the OLED), `board_pins.h`; with `boards/common/drivers/esp8266_board` (clock, ID, storage partition) and `ssd1306` (the OLED) | no |
| `network/network.c` | `edgeist_netif_wlan.h`: the WLAN station | no |
| `edgeist/board_platform.hpp` | `platform/esp8266` (cycle counter, checkpoint flash) | only the selection |
| `main/CMakeLists.txt` | `edgeist_espidf_firmware()` of `boards/common/cmake/EdgeistEspIdf.cmake`, with the small default model of [`examples/mnist_tiny`](../../examples/mnist_tiny/README.md) | the shared firmware |
| `tools/sdk.sh`, `tools/console.py` | wrappers of `boards/common/tools/esp8266_sdk.sh` and `esp_console.py` with this board's name and port | no |

## Setup (once)

The SDK and its compiler (Espressif's downloads, 158.7 MB and 88.9 MB), unpacked into `~/esp`:

```bash
cd ~/esp
curl -LO https://github.com/espressif/ESP8266_RTOS_SDK/releases/download/v3.4/ESP8266_RTOS_SDK-v3.4.zip
unzip -q ESP8266_RTOS_SDK-v3.4.zip && mv ESP8266_RTOS_SDK ESP8266_RTOS_SDK-v3.4
curl -LO https://dl.espressif.com/dl/xtensa-lx106-elf-gcc8_4_0-esp-2020r3-linux-amd64.tar.gz
mkdir xtensa-lx106-elf-gcc8_4_0-esp-2020r3
tar xzf xtensa-lx106-elf-gcc8_4_0-esp-2020r3-linux-amd64.tar.gz -C xtensa-lx106-elf-gcc8_4_0-esp-2020r3
```

No Python packages of their own: `tools/sdk.sh` takes the Python environment of ESP-IDF
(pyelftools, pyparsing, esptool 5, which still flashes the ESP8266). The SDK's own `idf.py` is not
used: it stops when the packages are newer than its `requirements.txt` of 2021 allows (pyparsing
below 2.4), although the build runs with them. The WLAN comes from
`boards/common/wlan_credentials.cmake`, as for the ESP32 boards, or from this board's own
`boards/heltec-wifi-kit-8/wlan_credentials.cmake`.

## Build, flash, console

```bash
boards/heltec-wifi-kit-8/tools/sdk.sh build                    # build/heltec-wifi-kit-8
boards/heltec-wifi-kit-8/tools/sdk.sh -p /dev/ttyUSB0 flash
boards/heltec-wifi-kit-8/tools/console.py --reset --until "Network: address"
```

`sdk.sh` takes the actions `build`, `flash`, `size`, `erase-flash` and `fullclean`, and `-D
EDGEIST_BOARD_...=...` as `idf.sh` does on the ESP32 boards (`EDGEIST_ESP_BUILD_DIR` for another
build directory). The sdkconfig lives in the build directory and keeps its values: after a change
of `sdkconfig.defaults`, build with `fullclean build`. The console resets the chip through the
bridge (EN low with GPIO 0 high); the ROM loader prints its own lines at 74880 baud first, which
show as noise at 115200.

## Display

Like the display of the MCBSTM32F200, at the size of this OLED: it shows **the class the models
of the network recognise, and nothing else**.

```text
 ┌─────────────────────────┐      ┌─────────────────────────┐      ┌─────────────────────────┐
 │ K i p p e n             │      │c6: Kippen 93 %          │      │ E d g e i s t           │
 │                         │      │psoc: Ruhe 99 %          │      │                         │
 │ 9 3   %                 │      │                         │      │                         │
 │                         │      │                         │      │                         │
 └─────────────────────────┘      └─────────────────────────┘      └─────────────────────────┘
  one stream: the class and        several streams: a row each,      nothing recognised: no
  its probability, twice the       in the 5x8 font (4 rows of 25     model reports a class
  size of the font (2 rows of      characters)
  12 characters)
```

* The rows are the newest result of every stream in the network: a board that runs a model
  (the sensor application of [`examples/gestures`](../../examples/gestures/README.md), the camera
  application) sends the class as a result when it changes and every two seconds
  (`edgeist_net_result()`, a UDP broadcast to port 7010). The firmware keeps the newest of up to
  four streams and passes their rows to `board_display_rows()` of `edgeist_board.h`
  (`boards/common/firmware/edgeist_results.c`); a result not heard of for ten seconds leaves the
  display. One or two rows of up to 12 characters are shown in double size, anything else in the
  5x8 font (the X11 font misc-fixed 5x8 with the Latin-1 characters, so German umlauts show). A
  class name of up to 12 characters keeps the letters large.
* Status lines (the board's address, the progress of a test, what `net_status.py "text"` sends)
  go to the console as `Status: ...`, not to the display. `FEHLER` / `gestoppt` is shown when the
  application of this board stops with an error.
* To try it without a model: `python3 boards/common/tools/net_status.py --result 93 --keep 20 Kippen`.
* Until 2026-11-25 the OLED was a status display: a header with the board's address and below it
  the three newest status lines of the network. That display and its code are gone; the address
  is on the console and in the dashboards.
* Hardware side: `board/display.c` on the common SSD1306 driver (`boards/common/drivers/ssd1306`:
  controller, display memory, text rows in the font's size and in double size; its font comes from
  `make_font5x8.py`). The I2C bus is the SDK's, driven in software with the interrupts off: the
  driver sends a page in pieces of 32 bytes so that the WLAN driver is not held off for long. A
  rotated panel: `OLED_ROTATE_180` in `board/board_pins.h`. When nothing answers on GPIO 4/5,
  `display.c` tries GPIO 14/12 as well (the console says which pair answered).
* The class display was written on 2026-11-25 without the board in the lab: it builds without a
  warning, the rows and the double-size text are tested on the PC
  (`tests/test_display_results.cpp`). Later that day the board was flashed with it from the demo
  dashboard: it found its OLED, joined the lab's WLAN (10.42.1.122), printed its address as a
  status line on the console only, and the OLED showed the class a CodeCell C6 in the same WLAN
  recognised (the board's user looked and confirmed it). Several streams were tried the same
  afternoon, with two results sent from the PC beside the one of the C6
  (`net_status.py --result 93 --stream pc1 --keep 300 Kippen`, and `pc2` with `Schütteln`): the
  OLED showed three rows in its small font, `Ruhe 45 %`, `pc1: Kippen 93 %` and
  `pc2: Schütteln 71 %` (confirmed by a look; three rows do not fit in double size). With no
  board sending a class (the C6 without power) it went to its idle screen (tried by its user
  later that day).

## Memory: the data RAM decides

The ESP8266 has 96 KiB of data RAM for everything, and part of its 48 KiB of instruction RAM serves
as heap that can only be read and written in 32-bit words. The network stack takes its packet
buffers, the tasks their stacks from the data RAM, and what it has left decides whether TCP works:

| | |
| --- | --- |
| Static data RAM | 38 KB: arena 18 KiB, input 3.1 KB, factory weights 2 KB, echo buffer 1.5 KB, display 0.5 KB; 12.7 KB the SDK's own and small ones |
| Free at the start of the application | 31.2 KB of heap, of it **11.9 KB of data RAM** (the rest in instruction RAM) |
| Stacks | application 6 KiB (3.1 KiB used), service task 3.5 KiB (2.6 KiB used at most, measured on 2026-11-22), the SDK's event task 3.5 KiB |
| TCP | window and send buffer of two segments (2920 bytes): a connection holds at most four packet buffers |

What went wrong without this (2026-11-20): with an arena of 20 KiB, a stack of 12 KiB and the SDK's
TCP window of four segments, 2.2 KB of data RAM were left. A TCP echo with more than about two
segments in flight then stalled for good: `send()` could not queue a single byte until its timeout,
while the received segments held the packet buffers.

The default application therefore runs the small MNIST model of
[`examples/mnist_tiny`](../../examples/mnist_tiny/README.md) (`AdaptiveAvgPool2d(7)`, `Linear(49 ->
10)`: 2 KB of parameters, the same samples) instead of the classifier of `examples/mnist_training`
(31 KB of parameters, which with their gradients alone would need 63 KB).

## What the SDK needed from Edgeist

* **C++ of GCC 8.4.** The runtime is C++20; GCC 8 has neither concepts nor `std::bit_cast`. The
  three places that used them are portable now: `Span` restricts its constructors by SFINAE,
  `model_format.cpp` detects optional header fields with traits, and `float_bits.hpp` gives the bit
  pattern of a float and the byte order of the target to `protocol.cpp` and `numeric.cpp`. The
  libraries are compiled as `gnu++2a` (the SDK's own `gnu++11` comes after the standard of the
  target and would win).
* **No thread-safe statics.** libstdc++ guards the first use of a function-local static with a
  mutex that it sets up through `pthread_once()`, and the SDK's `pthread_once()` does not call its
  routine: the guard threw and the firmware aborted at once. Edgeist is built with
  `-fno-threadsafe-statics` on the ESP8266; its statics are first used by the application task.
* **`poll()`**: declared by the SDK's newlib, missing in it. The cluster transport waits with it:
  `boards/common/network/esp8266/edgeist_poll.c` builds it on `select()`, as ESP-IDF does.
* **The network layer** has a backend for the SDK (`boards/common/network/esp8266`, on
  `tcpip_adapter`) next to the one of ESP-IDF (`espidf`, on `esp_netif`); the WLAN station, the
  services and the cluster transport are shared (`boards/common/network/espressif`,
  [`doc/networking.md`](../../doc/networking.md)).
* **The SDK's components** do not declare all their dependencies (`partition_table` needs
  `esptool_py`, the start-up code `pthread`), and its event task had 2 KiB of stack, too few for the
  WLAN handlers: both set in the shared CMake and in `sdkconfig.defaults`.

## Tested on 2026-11-20 (laptop on the router's Ethernet, board in its WLAN)

* **Chip and flash:** ESP8266EX, 26 MHz crystal, 4 MiB flash; flashed at 460800 baud.
* **Default application:** model validated, factory weights, inference and three epochs of
  retraining on the five embedded samples (loss 2.303 to 2.301, 1 then 2 of 5 correct),
  checkpoint committed in 44 ms; after a reset the board loaded it (slot A, then slot B: generation
  1, 2, ...). Arena peak 18 112 of 18 432 bytes, stack 3 080 of 6 144 bytes.
* **Speed:** 18 ms per inference, 22 ms per training sample (the same over three resets). One build
  of the same sources took 4.2 and 6.5 ms. The code runs from flash through a 16 KiB instruction
  cache; probably the build decides how often other code pushes the kernels out of it (not
  examined further). The flash clock matters as well: 25 ms at 40 MHz, 15 ms at 80 MHz in another
  build. All measured before the kernels loaded an aligned float with one 32-bit access (since the
  Wemos LOLIN32, [`../wemos-lolin32/README.md`](../wemos-lolin32/README.md), "Speed") and before
  the input and the optimizer step stopped checking their tensor for every element (since the D1
  Mini ESP32, [`../d1-mini-esp32/README.md`](../d1-mini-esp32/README.md), "Speed"); not measured
  again on this board. The ESP8266 has one core: no helper.
* **WLAN:** DHCP (192.168.178.101), address announcement (`net_discover.py`: link wlan, -33 to
  -50 dBm), ping, UDP echo 100 of 100 (21 to 67 ms per round trip), TCP echo of 256 KiB at 165 KiB/s.
* **Status display** (the display as it was until 2026-11-25; it shows the recognised class
  since, see "Display" above): status lines from the laptop (with umlauts)
  and from the CodeCell C6 (its class changes) shown, the address in the header; read off the
  display.
* **Cluster with the PC, Heltec as worker:** a 6-layer MLP of `examples/mnist_tiny/make_model.py
  --hidden 16`, nodes 0 and 2 on the PC, node 1 on the Heltec with layers [3, 5) over WLAN: 5 epochs
  in 0.5 to 0.7 s, checkpoint on all three nodes, and the coordinator's repetition in one process
  gives **identical** inference outputs (100 values), training losses (25) and parameters
  (3880 bytes). The software floating point of the ROM rounds as IEEE 754 requires.

**Again on 2026-11-22**, after the services moved into the network layer shared with the ESP32 boards
and Linux (`boards/common/network/sockets`, the operating-system calls in
`espressif/edgeist_net_os_freertos.c`) and the stream joined it (opened by no application here): the
same start (31 176 bytes of heap, 11 900 of them data RAM; checkpoint loaded and the next committed in
40 to 41 ms; arena peak 18 112, stack 3 088 of 6 144 bytes), DHCP 192.168.178.101 (the first
association refused once, reason 15, the next one joined), the announcement as before (`rssi=-45
echo=7`, no `stream=`), UDP echo 100 of 100, TCP echo of 256 KiB and of 1 MB (PASS; 109 and 78 KiB/s,
in a second run 41 and 43 KiB/s: that day's WLAN, a ping took 2 to 318 ms), status lines with
umlauts on the console and the display, no restart. The service task used at most **2 656 of its 3 584
bytes** of stack over all of it (a print of `uxTaskGetStackHighWaterMark()` built in for the
measurement and taken out again); the stack end has a hardware watchpoint
(`CONFIG_FREERTOS_WATCHPOINT_END_OF_STACK`), so an overflow would have stopped the board.

Not possible: the Heltec as **coordinator** of an MNIST model. The coordinator holds the 784 values of
an input in its frame buffers too (6.5 KB more than its runtime needs), which leaves too little data
RAM for TCP. Not tested: battery operation, the ADC.

## Cluster node

As on the other boards; the node's entry of the peer list is its static address (example of the test
above: PC 192.168.178.38 on the router's Ethernet, Heltec 192.168.178.101, router 192.168.178.1):

```bash
python3 examples/mnist_tiny/make_model.py --hidden 16 --seed 1 --out build/heltec_cluster
EDGEIST_ESP_BUILD_DIR=$PWD/build/heltec-wifi-kit-8-node1 boards/heltec-wifi-kit-8/tools/sdk.sh \
    -D EDGEIST_BOARD_MODEL=$PWD/build/heltec_cluster/model.hex \
    -D EDGEIST_BOARD_TRAINABLE=$PWD/build/heltec_cluster/model_trainable.hex \
    -D "EDGEIST_BOARD_PEERS=192.168.178.38:47000;192.168.178.101:47000;192.168.178.38:47002" \
    -D EDGEIST_BOARD_NODE_INDEX=1 -D "EDGEIST_BOARD_SPLIT=3;5" -D EDGEIST_BOARD_LEARNING_RATE=0.05 \
    -D EDGEIST_BOARD_ARENA_BYTES=8192 -D EDGEIST_BOARD_GATEWAY=192.168.178.1 -p /dev/ttyUSB0 flash
# on the PC, in build/heltec_cluster (peers.txt: the same three entries), node 2 and then node 0:
B=../host-release/examples/distributed_host/edgeist-distributed-host
C="--peers peers.txt --model model.hex --trainable model_trainable.hex --learning-rate 0.05 --split 3,5 --connect-timeout-ms 120000 --checkpoint-dir ckpt"
$B --node 2 $C &
$B --node 0 $C --train-images mnist_train_all_random.bin --test-images mnist_train_all_random.bin --epochs 5 --batch-size 5 --verify
```

The worker's own layers need an arena of 1.5 KB; it keeps the whole trainable image (3.9 KB), as
every node of the default application does.

## Notes

* **The factory firmware** of the board (Heltec's demo) was read before the first flash:
  `build/heltec-wifi-kit-8-factory-flash.bin` (4 MiB, not in the sources). Back with
  `~/.espressif/python_env/idf6.1_py3.13_env/bin/python -m esptool -p /dev/ttyUSB0 write-flash 0 build/heltec-wifi-kit-8-factory-flash.bin`.
* **Flash mode:** dual I/O at 80 MHz. Quad I/O would fetch code twice as fast, if the board wires
  the flash for it; not tried.
* **The watchdog** of the SDK is fed by the idle task, which runs only when the application waits:
  its longest timeout (26 s) in `sdkconfig.defaults`.
