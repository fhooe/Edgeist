# Raspberry Pi Zero W

The first **Linux board** of Edgeist: the firmware is a program of Raspberry Pi OS instead of an
image on bare metal or on an RTOS, with the same application, network services and cluster transport
as the microcontroller boards. Bringing it up gave Edgeist four things:

- a **Linux platform** for every Linux board: the board functions on the operating system
  (`boards/common/drivers/linux_board`), the checkpoints in a file that behaves like NOR flash
  (`platform/linux`), the network layer on the kernel's sockets (`boards/common/network/linux`, with
  the services shared with the ESP32 boards in `network/sockets`), a cross build with clang and the
  board's own libraries, and the tests run on the board by CTest;
- the **camera** as a data source: the camera application (`EDGEIST_BOARD_APP=camera`), which
  classifies what the camera sees, learns classes over the network and sends every classified frame
  to the programs on the network that ask for it (TCP port 7013, `boards/common/tools/camera_stream.py`)
  ([`../../examples/camera/README.md`](../../examples/camera/README.md));
- **MobileNets from torchvision without PyTorch**: MobileNetV2 and MobileNetV3-Small with their
  ImageNet weights, bit-identical on the PC and on the board;
- **faster 1x1 and depthwise convolutions** with the same bits: MobileNetV2 7.6 s instead of 21.6 s
  per image on this board ("Speed" below).

| | |
| --- | --- |
| Board | Raspberry Pi Zero W, revision 1.1 (65 x 30 mm) |
| Chip | Broadcom BCM2835: one ARM1176JZF-S core at 1 GHz (ARMv6, VFPv2 floating point, 32-bit SIMD, no NEON), 16 KiB data cache, VideoCore IV GPU with the camera's image processor |
| Memory | 512 MiB SDRAM shared with the GPU: 426 MiB for Linux, 327 MiB free at rest |
| Storage | micro-SD card (here a SanDisk 8 GB) with the system, and Edgeist's checkpoint file on it |
| Radio | CYW43438: WLAN 802.11 b/g/n (2.4 GHz), Bluetooth 4.1 |
| Camera | CSI connector; here a Camera Module v1 (OmniVision OV5647, 5 MP) |
| LED | the green ACT LED (GPIO 47, through the kernel's LED class) |
| System | Raspberry Pi OS Lite 32-bit of 2026-10-06 (Debian 13 "trixie"), kernel 6.18 (`rpi-v6`), libcamera 0.7.2, rpicam-apps 1.13 |
| Toolchain | clang 19 and lld 19 of the PC with the board's headers and libraries as sysroot (`cmake/toolchains/raspberry-pi-zero-w.cmake`), or the board's own GCC 14 |

## Layout

As every `boards/<name>`, with the parts that an operating system makes unnecessary left out: no
`startup/` (Linux starts the program), no `drivers/` (the kernel's drivers), no linker script.

| Path | Content | Edgeist code? |
| --- | --- | --- |
| `CMakeLists.txt` | `edgeist_firmware_options(NETWORK linux)`, `edgeist_linux_firmware()` with the board's sources and the camera; `EDGEIST_BOARD_STORAGE_BYTES` (16 MiB) | no |
| `board/board.c` | name and LED (patterns as on the ESP32 boards: 4 Hz error, 1 Hz no link, lit when done); the rest of `edgeist_board.h` is `boards/common/drivers/linux_board` | no |
| `network/network.c` | `edgeist_netif_linux.h`: the interfaces `wlan0` (and `usb0`, if a USB gadget is set up) | no |
| `edgeist/board_platform.hpp` | the Edgeist drivers: `platform/linux` (checkpoint file, monotonic clock) | yes, only the selection |
| `tools/` | `sd_image.py` (the SD card), `setup_pi.sh` (one-time set-up over SSH), `pi.sh` (SSH, deploy, run, service), `sysroot.sh`, `run_on_pi.sh` (CTest's emulator), `board_ssh.sh` (which board, user, key) | no |

Shared with every Linux board: `boards/common/drivers/linux_board` (clock, device ID from the serial
number of the device tree, the storage file mapped read-only, status lines on the console),
`boards/common/network/linux` (interfaces, addresses and link from the kernel, the services in a POSIX
thread), `boards/common/drivers/rpicam` (the camera on Raspberry Pi OS) and `platform/linux`.

## The SD card

`tools/sd_image.py` prepares a copy of Raspberry Pi OS Lite (32-bit) whose first start sets up user,
WLAN and SSH (cloud-init, which the image runs at its first boot). It asks for the password of the
user and stores it in the image as a SHA-512 crypt hash only; the WLAN is the one of
`boards/common/wlan_credentials.cmake`; nothing of it needs root.

```bash
python3 boards/raspberry-pi-zero-w/tools/sd_image.py --image 2026-10-06-raspios-trixie-armhf-lite.img.xz --out edgeist-pi0w.img
lsblk                                                       # which device is the card?
sudo dd if=edgeist-pi0w.img of=/dev/mmcblk0 bs=4M conv=fsync status=progress
```

It writes `user-data` (user `Edgeist` with sudo without a password, as Raspberry Pi OS gives its first
user; the key `~/.ssh/edgeist_pi_ed25519.pub`; password log-in over SSH; host name `edgeist-pi0w`; time
zone Europe/Vienna; German keyboard), `network-config` (the WLAN, regulatory domain AT) and `ssh` into
the boot partition. Writing the 2.8 GB took 11 minutes at 4.2 MB/s; the first start, with the root file
system grown to the card, cloud-init and the SSH host keys, about 5 minutes until the board was in the
WLAN and answered as `edgeist-pi0w.local` (mDNS). Then, once:

```bash
boards/raspberry-pi-zero-w/tools/setup_pi.sh      # LED rule (udev, group gpio), ~/edgeist; prints system, camera, network
```

`network-config` keeps the WLAN password in plain text on the boot partition, as the files of
Raspberry Pi Imager do; it is read at the first boot only.

## Build, run, service

```bash
cmake --preset raspberry-pi-zero-w-release && cmake --build --preset raspberry-pi-zero-w-release   # firmware, tests, examples
boards/raspberry-pi-zero-w/tools/pi.sh run                       # copies the firmware to ~/edgeist and runs it (Ctrl-C ends it)
boards/raspberry-pi-zero-w/tools/pi.sh service install           # as a systemd service that starts at boot
boards/raspberry-pi-zero-w/tools/pi.sh service log               # its console
cmake --preset raspberry-pi-zero-w-camera && cmake --build --preset raspberry-pi-zero-w-camera     # the camera application
boards/raspberry-pi-zero-w/tools/pi.sh run build/raspberry-pi-zero-w-camera
python3 boards/common/tools/camera_stream.py --show              # on the PC: the frames it classified, in a window
python3 boards/common/tools/camera_vlc.py --pi --vlc             # or all in one: camera application, video, VLC
```

The sysroot (`build/raspberry-pi-zero-w-sysroot`, 240 MB) comes from the board or from its image:
`tools/sysroot.sh` or `tools/sysroot.sh --from <mounted rootfs>`. The firmware is a dynamically
linked program of the board's C and C++ libraries (glibc 2.41, libstdc++ of GCC 14), compiled for the
ARM1176 with `-munaligned-access` (as the board's GCC does). `pi.sh deploy` gives it
`CAP_NET_BIND_SERVICE`: the echo service listens on port 7, below 1024. The checkpoints live in
`~/.local/state/edgeist/raspberry-pi-zero-w-checkpoints.bin` (`EDGEIST_STORAGE_FILE` names another
file), made on the first start with 16 MiB of 0xFF; every erase and write is on the card before it
returns (fdatasync). The firmware also builds on the PC (`cmake -DEDGEIST_BOARD=raspberry-pi-zero-w`):
the same program for the PC's Linux, without LED and camera.

```text
Storage: /home/Edgeist/.local/state/edgeist/raspberry-pi-zero-w-checkpoints.bin made, 16777216 bytes (erased)
Network: wlan0 (wlan, link up), address and association by the operating system
Edgeist 2.1.0 on RPI-ZERO-W, node 0 of 1, training enabled, core clock 1000000000 Hz
Inference after training: 5 of 5 correct, mean loss 2.293, 338 us per sample (worst 431 us)
Network: address 192.168.178.30 on wlan0 (dhcp, wlan)
Checkpoint: generation 1 committed to slot A in 64 ms
```

**The LED** needs write access to `/sys/class/leds/ACT` (the udev rule of `setup_pi.sh` gives it to the
group `gpio`); without, it keeps showing SD card activity and the firmware says so once. At the end
of the program (also on SIGINT and SIGTERM) the kernel's trigger comes back.

## Tests on the board

The cross build has the tests of the host build; CTest runs each test program on the board:

```bash
ctest --preset raspberry-pi-zero-w-release
```

`tools/run_on_pi.sh` is CTest's emulator (`CMAKE_CROSSCOMPILING_EMULATOR` of the toolchain file). It
keeps a copy of the sources (without `build/`, `.venv/`, `.git/` and the vendor drivers: about 20 MB,
brought up to date with rsync when a file changed) and of the files a test names in
`~/edgeist-ctest/`, turns the paths of the PC into those of the copy, forwards the `EDGEIST_*`
variables of the environment and runs the program in the copy of its working directory, with a link
`edgeist-source` to the sources (a cross build compiles the paths of the tests relative to it). The
Python tests run on the PC; the workflows that a Python or shell script drives on the PC (the flows of
`examples/train_compare`, the demos of `examples/distributed_host`, the desktop smoke test) are not
registered in a cross build: 68 tests, 63 of them programs on the board.

The board is the first 32-bit platform the tests run on, and three of them compared with numbers of
x86-64. Now they know the difference:

* **Arena use** (`edgeist_graph_tests`): the arena pads byte buffers to `alignof(std::max_align_t)`,
  16 on x86-64 and 8 here, so the chains with fp16 and int8 buffers use 16 bytes less (1268 instead of
  1284); the test has both numbers.
* **Comparison with version 2.0.0** (`edgeist_legacy_parity`): every floating-point result is the same
  bits as on x86-64 (the C libraries agree on `exp`, `log` and `pow`). What differs is the data
  model: the arena use, and some damaged model files are turned down earlier, because the element
  count of a tensor with a dimension of 0xFF000001 overflows a 32-bit `size_t` (`OutOfBounds` instead
  of `ShapeMismatch`, or instead of being accepted where layout 2 does not compare the header). The
  probe prints the data model (`platform.layout`, here `size_t=4,max_align=8`) and on another one than
  the recording's compares the other results without their arena use and leaves out those of damaged
  files: 727 equal, 567 listed changes confirmed, 125 not compared; CTest shows it as skipped (exit
  status 77).
* **Files written by a Python fixture** (`edgeist_exporter_crosscheck_tests`): the directory of the
  cases comes through the environment (`EDGEIST_EXPORTER_CASE_DIR`), so the emulator copies it to
  the board; before, the path compiled in was the PC's.

On 2026-11-21 all 62 tests of that day ran without a failure in 36 minutes (the six added since are
not part of that run): 61 passed, `edgeist_legacy_parity` skipped
itself (another data model, the results it compares all equal). The runtime tests take about a minute
each here, most of it for the Python golden model, which runs on the board.

## Speed

Measured with `edgeist-classify` (`examples/camera/classify.cpp`) on the 15 test photos, one inference
each, the model as `make_models.py` writes it:

| Model | PC (x86-64, 4 GHz) | Raspberry Pi Zero W | Same bits on both |
| --- | ---: | ---: | --- |
| MobileNetV2, float32 | 163 ms | 7 599 ms | yes, all 15 |
| MobileNetV3-Small, float32 | 32 ms | 1 316 ms | yes, all 15 |
| MobileNetV2, float16 parameters | 794 ms | 12 721 ms | yes, all 15 |
| MobileNetV3-Small, float16 parameters | 132 ms | 2 441 ms | yes, all 15 |
| MobileNetV2, int8 | 227 ms | 5 976 ms | yes, all 15 |

"Same bits" compares the FNV-1a hash of the output probabilities, the `Softmax` included. float16
decodes every parameter at every tap and is slower than float32 on both; int8 accumulates in integers
but rescales every output element in float32 (`doc/quantisation.md`). MNIST (the default application):
0.31 ms per inference once the core runs at 1 GHz (the governor `ondemand` starts lower: the first
samples took 0.5 to 11 ms), training 2 to 4 ms per sample.

**Where the time went, and what changed.** `edgeist-classify --layers` times every kind of layer
(`ModelRuntime::set_layer_observer()`); 92 % of MobileNetV2 was in the 1x1 convolutions. Three changes,
none of which changes a bit:

| MobileNetV2, one photo | before | tiles | + unaligned loads | + channel pairs |
| --- | ---: | ---: | ---: | ---: |
| all layers | 21 619 ms | – | – | 7 611 ms |
| 1x1 convolutions | 19 894 ms | – | – | 6 709 ms |
| depthwise 3x3 | 1 104 ms | – | – | 491 ms |

| MobileNetV3-Small, two photos | before | tiles | + unaligned loads | + channel pairs |
| --- | ---: | ---: | ---: | ---: |
| all layers | 2 942 ms | 2 425 ms | 1 514 ms | 1 315 ms |
| 1x1 convolutions | 2 234 ms | 1 779 ms | 1 081 ms | 873 ms |

MobileNetV2 was measured only before the first and after the last change (–: not measured).

- **Tiles:** the 1x1 and depthwise convolutions form eight neighbouring output elements of a row at
  once (`run_tile()` in `runtime/src/layers/conv2d_layer.cpp`), each with its own sum in the order of
  one element alone; the adder of the ARM1176 takes 8 cycles, and eight sums do not wait for each
  other.
- **Unaligned loads:** clang assumes for ARMv6 that a word may not be read from an unaligned address
  and put together every float of a parameter block (they sit at any offset of a model image) from
  four byte loads: 125 instructions per eight multiply-adds instead of 39. The ARM1176 reads unaligned
  words (Linux sets its U bit; the board's GCC assumes it too): `-munaligned-access` in the toolchain
  file.
- **Channel pairs:** the 1x1 convolution forms two output channels of a group together
  (`run_tile_pair()`): each input is read from memory once for both. A 1x1 layer reads its whole input
  once per output channel, far more than the 16 KiB data cache holds.

## Tested on 2026-11-21 (laptop on the router's Ethernet, board in its WLAN)

* **Set-up:** the SD card as above; first start about 5 minutes; user `Edgeist` in the groups adm,
  dialout, cdrom, sudo, audio, video, plugdev, games, users, netdev, gpio, i2c, spi, render, input;
  sudo without a password; SSH with the key; `edgeist-pi0w.local` by mDNS.
* **WLAN:** DHCP 192.168.178.30 (MAC b8:27:eb:00:00:01), -29 to -33 dBm, announcement
  (`board=RPI-ZERO-W ... via=dhcp link=wlan rssi=-33 echo=7`), UDP echo 100 of 100 at 4.3 ms per round
  trip, TCP echo of 256 KiB at 890 KiB/s, status lines from the laptop printed as `Status: ...`.
* **Default application:** inference, three epochs of retraining (5 of 5 afterwards), checkpoint in
  52 to 64 ms, the next start loads it.
* **Camera:** OV5647 (`rpicam-hello --list-cameras`); `rpicam-vid` gives 384 x 288 from the sensor mode
  640 x 480 (the whole field of view), YUV 4:2:0 in the colour space sYCC, 165 888 bytes per frame
  without padding. The camera application classified a frame every 1.43 s with MobileNetV3-Small
  (memory plan: arena 6.3 MB, the 1000-class classifier 4.1 MB); `info`, `watch`, `snapshot` answered.
  Pointed at the ceiling of the lab with a ceiling spot, MobileNetV3-Small gave flagpole 0.075,
  spotlight 0.056, beacon 0.051, and MobileNetV2 on the same frame spotlight 0.225; the snapshot showed
  the colours right. Both models computed the same bits for that frame on the PC and on the board.
* **Camera faults:** after the camera had been uncovered, libcamera reported `Camera frontend has
  timed out! Please check that your camera sensor connector is attached securely` for every frame,
  also after a reboot, while the sensor still answered on I2C; with the ribbon cable seated again it
  delivered frames. A camera program without frames never noticed that the firmware had ended and
  kept the camera: the driver now starts it with `PR_SET_PDEATHSIG`, so the kernel ends it with the
  firmware, also after a `kill -9`.
* **Tests:** `ctest --preset raspberry-pi-zero-w-release`: 62 tests in 36 minutes, 61 passed, 1
  skipped (above, "Tests on the board").
* **Frame stream:** `net_discover.py` showed `stream=camera:7013`, and `camera_stream.py` without an
  address found the board by it and received a frame of 150 528 bytes after every classification
  (every 1.45 s); the frame showed the ceiling and its spots in the right colours. Two receivers and
  a third client that read nothing at all: the two got each of 8 classifications in a row, at the
  usual pace, `info` counted 3 clients. Three receivers ended in the middle of a frame, and a client
  that closed with 150 KB unread, left the firmware running. While `label 2`
  trained, the frames said `"label":2`. A classification took 1.44 to 1.45 s with the stream, 1.43 s
  before.
* **Learning on the board:** MobileNetV3-Small with a new classifier of 3 classes (`--teach 3`,
  trainable image 12 300 bytes, arena 2.2 MB): `label 0` for 40 s, losses 1.099 (ln 3), 0.601, 0.383
  over three micro batches of 5 frames; `save` committed generation 1 in 19 ms; after a restart the
  application loaded generation 1 and gave class0 a probability of 0.75.

* **Cluster node:** node 2 of 3 with the PC (coordinator) and the D1 Mini ESP32
  (`boards/common/tools/distribute_model.py`): an MLP 784-32-10, layers [2, 4) here, 10 epochs over
  WLAN, checkpoint on all three nodes, results identical to one process on the PC (inference
  outputs, losses, the 101 800 bytes of parameters); 483 frames, arena peak 2 492 bytes. The script
  runs the node's program from `~/edgeist-cluster` with a checkpoint file of its own; the peer list
  names the board's DHCP address (the system's, not set by the firmware).

Not tested: Bluetooth, the USB gadget interface `usb0`.

## Notes

* **The system decides the address.** A static address of the build (`EDGEIST_BOARD_USE_DHCP OFF`,
  a cluster node's entry in `EDGEIST_BOARD_PEERS`) is not applied: give the board that address in
  NetworkManager (`nmcli`) or as a DHCP reservation in the router.
* **Two programs share one core.** `rpicam-vid` moves the frames through a pipe (5 frames per second of
  166 KB); the camera application converts only the frame it classifies.
* **pkill -f** on the board matches the shell of an SSH command line that contains the pattern; use
  `pkill -x edgeist-raspber` (the first 15 characters of the program's name).
* **One checkpoint file for every application.** The default and the camera application both keep
  their checkpoints in `raspberry-pi-zero-w-checkpoints.bin`. Each one ignores the other's (another
  model, another fingerprint), but a commit writes into the slot that does not hold its own newest
  checkpoint, which may be the other application's: after the camera application had saved its
  classes, the default application found none of its own checkpoints and started from its factory
  image (and the other way round). Classes you want to keep get a file of their own:
  `EDGEIST_STORAGE_FILE=~/.local/state/edgeist/camera.bin ./edgeist-raspberry-pi-zero-w`.
