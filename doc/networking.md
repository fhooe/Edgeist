# Networking: one layer for Ethernet and WLAN

The board firmware reaches the network through an abstract network layer. The Edgeist
application, the cluster protocol and the shared `main()` see neither the medium (Ethernet,
WLAN) nor the IP stack under it, so one cluster can hold nodes on Ethernet, nodes on WLAN and
PCs, and one board can have both kinds of interface at once.

Related pages: [`transports.md`](transports.md) (the transports between the nodes),
[`distributed_protocol.md`](distributed_protocol.md) (what they carry),
[`../boards/README.md`](../boards/README.md) (the board firmware),
[`../boards/esp32-thing-plus/README.md`](../boards/esp32-thing-plus/README.md),
[`../boards/codecell-c6/README.md`](../boards/codecell-c6/README.md) and
[`../boards/heltec-wifi-kit-8/README.md`](../boards/heltec-wifi-kit-8/README.md) (the WLAN boards:
ESP32 with Xtensa and RISC-V on ESP-IDF, ESP8266 on its RTOS SDK) and
[`../boards/raspberry-pi-zero-w/README.md`](../boards/raspberry-pi-zero-w/README.md) (a Linux
board: the kernel's IP stack).

## The layers

```text
 boards/common/app/                      the Edgeist application (default, train_compare)
        │ uses only
        ├── edgeist_net.h ─────────────► interfaces, address, readiness, status lines     (C)
        └── edgeist_net_cluster.hpp ───► the Transport of the cluster                     (C++)
                 │ implemented by one of
                 ├── network/lwip/     lwIP 2.1.2 without RTOS ── lwip_tcp
                 │        └ edgeist_netif.h ────────► boards/<name>/network/  Ethernet MAC + PHY, or a WLAN
                 │                                    radio with its own driver (PSOC Edge: Infineon's WHD)
                 ├── network/espidf/   ESP-IDF (FreeRTOS, lwIP, esp_netif) ─┐
                 │        └ edgeist_netif_espidf.h ─► boards/<name>/network/  WLAN station, Ethernet
                 ├── network/esp8266/  ESP8266 RTOS SDK (FreeRTOS, lwIP,  ─┤ network/espressif/: WLAN station
                 │                     tcpip_adapter)                      │
                 │        └ edgeist_netif_wlan.h ───► boards/<name>/network/  WLAN station
                 ├── network/bouffalo/ Bouffalo's SDK (FreeRTOS, lwIP with ─┤
                 │                     sockets, its WLAN manager)          │
                 │        └ edgeist_netif_wlan.h ───► boards/<name>/network/  WLAN station
                 ├── network/linux/    Linux (the kernel's stack;          ─┤ network/sockets/: services,
                 │                     NetworkManager owns the interfaces) ─┘ posix_tcp on the sockets
                 │        └ edgeist_netif_linux.h ──► boards/<name>/network/  which interfaces (wlan0, ...)
                 └── network/none/     no network
```

| Layer | What it is | Who provides it |
| --- | --- | --- |
| `edgeist_net.h` | `edgeist_net_init()`, `_poll()`, `_ready()`, `_address()`, `_mac_address()`, `_interface_count()`, `_interface()`, `_status()` | one implementation per IP stack in `boards/common/network/` |
| `edgeist_net_cluster.hpp` | `edgeist::net::cluster_transport(cluster, transport)`: the `Transport` of this stack, set up for the peer table | the same implementation |
| `edgeist_netif.h` / `edgeist_netif_espidf.h` / `edgeist_netif_wlan.h` / `edgeist_netif_linux.h` | the hardware of the interfaces: MAC, PHY, pins, radio; on Linux only their names | the board (`boards/<name>/network/`), without Edgeist code |
| `Transport` (`transport.hpp`) | reliable byte streams between all nodes, one wire protocol | `lwip_tcp`, `posix_tcp`, `w5500`, `host_loopback` |

**lwIP on a WLAN radio (PSOC Edge E84 AI Kit).** The lwIP layer without an operating system also
carries a WLAN: `boards/psoc-edge-e84-ai/network/wlan.c` implements `edgeist_netif.h` on Infineon's
WLAN driver (WHD), which runs in FreeRTOS tasks of its own and hands received frames to lwIP through
a queue; the WHD allocates its buffers as pbufs from its own thread, so the board sets
`SYS_LIGHTWEIGHT_PROT=1` and `MEM_LIBC_MALLOC=1`, and `EDGEIST_LWIP_SOFTWARE_CHECKSUMS=1` because the
radio computes no checksums (`LWIP_DEFINITIONS` of `edgeist_firmware()`). The optional
`board_netif_link()` and `board_netif_rssi()` of `edgeist_netif.h` put `link=wlan rssi=-23` into the
announcement, as on the WLAN boards of the socket stacks.

**Bouffalo's WLAN (Sipeed M0S Dock).** `network/bouffalo/` is a fourth backend of the socket
stacks: the WLAN station of a BL616 on Bouffalo's SDK, whose lwIP runs in a thread of its own
with the socket API. The services, the stream and the `posix_tcp` transport are those of
`network/sockets/`; `network/bouffalo/posix/` holds the POSIX networking headers that the
board's C library (Picolibc) lacks. Run on the board: DHCP, the announcement, ping and the
echo services; a static address and a cluster have not run on it yet
([`roadmap.md`](roadmap.md), D3).

A board selects the implementation in its build: `edgeist_firmware_options(NETWORK lwip|bouffalo|none)`
for the bare-metal boards (`EdgeistFirmware.cmake`); `edgeist_espidf_firmware()`
(`EdgeistEspIdf.cmake`) takes `NETWORK espidf` on ESP-IDF and `NETWORK esp8266` on the ESP8266
RTOS SDK, whichever SDK builds the board; a Linux board takes `NETWORK linux`
(`edgeist_linux_firmware()`).

**Socket stacks: Espressif's two SDKs and Linux.** ESP-IDF and the ESP8266 RTOS SDK both run
FreeRTOS and lwIP with its socket API in tasks of their own; Linux has the kernel's stack. What the
three share is in `network/sockets/`: the service task with the announcements, echo, status lines
and commands (`edgeist_net_services.c`), the stream (`edgeist_net_stream.c`, a task of its own) and
the cluster transport (`edgeist_net_cluster.cpp`); the
seam is `network/sockets/edgeist_net_sockets.h`, with the few operating-system calls of the
services (a task, a mutex, the command queue, sleeping) on FreeRTOS
(`espressif/edgeist_net_os_freertos.c`) or on POSIX threads (`linux/edgeist_net_os_posix.c`).
Espressif's SDKs also share the WLAN station (`espressif/edgeist_net_wlan.c`: joining, keeping the
association, transmit power, the same `esp_wifi` API); the backend of each SDK (`espidf/`,
`esp8266/`) makes the interfaces of its IP stack (`esp_netif`, `tcpip_adapter`), gives them their
addresses and implements `edgeist_net_init()`; the seam to them is
`network/espressif/edgeist_net_espressif.h`. The ESP8266 has no Ethernet and no `poll()` in its C
library (`esp8266/edgeist_poll.c` builds it on `select()` for `posix_tcp`).

**Linux.** The operating system owns the interfaces: its drivers bring them up, NetworkManager
associates the WLAN and gets the address. `network/linux/edgeist_net_linux.c` only reads their
state: the interfaces the board names (`edgeist_netif_linux.h`), the link from the kernel's
operstate, address, netmask and how it came from a netlink dump (`dhcp` for an address with a
lifetime, `static`, `link-local`), MAC and signal strength from sysfs and `/proc/net/wireless`. A
static address of the build is not applied (the board gets it in the operating system, a fixed
address in NetworkManager or a DHCP reservation). The echo port 7 lies below 1024: the program
needs `CAP_NET_BIND_SERVICE` for it (`boards/raspberry-pi-zero-w/tools/pi.sh deploy` gives it);
without, the announcement says `echo=0`. The firmware ignores `SIGPIPE` (`linux_board_init()`): a
peer that closes a TCP connection while the board sends on it makes that `send()` fail instead of
ending the program (the echo service sends without `MSG_NOSIGNAL`; the stream and `posix_tcp` use it).

## Interfaces

Every implementation reports its interfaces with `edgeist_net_interface()`: name, medium
(`EDGEIST_NET_LINK_ETHERNET`, `EDGEIST_NET_LINK_WLAN`), link, readiness, address, MAC, how the
address came (`dhcp`, `static`, `link-local`) and, on WLAN, the signal strength. Interface 0 is
the **primary interface**: it carries the node's address (`edgeist_net_config_t`, DHCP or the
static address of a cluster node), and `edgeist_net_ready()` and `edgeist_net_address()` refer to
it. Further interfaces ask DHCP.

| Implementation | Interfaces | Address | Services run from |
| --- | --- | --- | --- |
| `lwip` | `eth0` | DHCP with link-local fall-back, or static | `edgeist_net_poll()`, called by the application whenever it waits |
| `espidf` | `wlan0` and/or `eth0`, the primary one chosen by the board (`board_net_primary()`) | DHCP or static (no link-local) | a service task on the first core (the only one of an ESP32-C6); `edgeist_net_poll()` only yields one tick |
| `esp8266` | `wlan0` | DHCP or static (no link-local) | the same service task (the ESP8266 has one core) |
| `bouffalo` | `wlan0` | DHCP, or static (no link-local; the static address has not run on a board) | the same service task on FreeRTOS |
| `linux` | those of `board_linux_interfaces()` that the kernel has (`wlan0`) | the operating system's (NetworkManager) | the same services in a thread of their own; `edgeist_net_poll()` sleeps a millisecond |
| `none` | none | none | nothing |

The services are the same everywhere: the address is printed and announced to the laptop
(`edgeist board=... ip=... mac=... via=dhcp link=wlan rssi=-52 echo=7 uptime=42`, UDP broadcast
to port 7007 into the subnet of every ready interface, `boards/common/tools/net_discover.py`),
UDP and TCP echo on port 7, status lines and results on UDP port 7010. A WLAN station whose association
is lost is brought back by the layer (a new association every 2 s for as long as it takes); the
address is kept over a short loss on every stack, so TCP streams survive it. Every new address of
the primary interface also goes to `board_status_address()`, an optional function of
`edgeist_board.h` (the Heltec WiFi Kit 8 shows it in the header of its OLED when it is built as a
status display, `-DEDGEIST_BOARD_DISPLAY=status`).

**Status lines and results.** Port 7010 carries two kinds of lines of UTF-8 text, both as
broadcasts. A *status line* says what a test or an application is doing
(`edgeist_net_status(text)`, at most 120 bytes; `boards/common/tools/net_status.py "text"` from
the PC): every board passes it to `board_status_line()`, which prints it on the console of the
boards that have a use for it, and the dashboards list it. A *result* is the class a model
recognised (`edgeist_net_result(stream, label, per_cent)`): the line
`class<TAB>stream<TAB>label<TAB>per cent`, with a stream name of up to 11 bytes ("" for the only
stream of a board), a label of up to 27 bytes (cut between two characters of UTF-8) and 0 to 100.
A board sends it when the class of a stream changes and again every 2 s. Every board keeps the
newest result of up to four streams, told apart by sender and stream name
(`boards/common/firmware/edgeist_results.c`), and passes their rows to `board_display_rows()`: one
result of a stream without a name is two rows, the label and `93 %`; otherwise a row per result,
`c6: Kippen 93 %`. A result not heard of for 10 s leaves the table. The boards with a display
(MCBSTM32F200, Heltec WiFi Kit 8) show these rows, in large letters, and nothing else: status
lines do not reach a display unless the board is built with `-DEDGEIST_BOARD_DISPLAY=status`,
which shows the log of status lines the displays had until 2026-11-25, and no results.

**Commands to the application.** `edgeist_net_command()` hands the application the command lines
that arrive as UDP datagrams on `EDGEIST_BOARD_COMMAND_PORT` (7012; up to 4 wait), and
`edgeist_net_reply()` answers the sender of the last one, at its address and port. Both variants
have it (lwip: a UDP pcb served from `edgeist_net_poll()`; espidf, esp8266 and linux: a socket of
the service task and a queue); the sensor application and the camera application use it
(`examples/sensors/README.md`, `examples/camera/README.md`, `boards/common/tools/sensor_teach.py`).

**Datagrams between boards.** For data that one board sends to another as it comes: the sensor
application of a board that only collects sends every sample to the board that processes it
(`examples/sensors/README.md`, "Several boards"). `edgeist_net_datagram_send(address, port, data,
length)` sends up to `EDGEIST_NET_DATAGRAM_BYTES` (160) as one UDP datagram and needs no open port;
`edgeist_net_datagram_open(port, storage, bytes)` listens on one UDP port
(`EDGEIST_BOARD_SAMPLE_PORT`, 7014, for the samples) and `edgeist_net_datagram_receive()` hands
out the oldest datagram that waits, with its sender. On bare-metal lwIP the waiting datagrams are
kept in the storage the application gives (a slot of 168 bytes each; what arrives while all are
taken is dropped), served from `edgeist_net_poll()` like the commands; on the socket stacks they
wait in the socket buffer of the stack and the storage is not used. Nothing is acknowledged. The
lwIP configuration has seven UDP control blocks for it (DHCP, echo, announcement, status lines,
commands, datagrams, one spare): with five, a board on DHCP had none left for its datagrams.

**A stream to several clients.** For data that programs on the network follow as it comes, the
application opens a stream (`edgeist_net_stream_open(name, port)`) and hands it messages
(`edgeist_net_stream_send(head, body)`); the board listens on the TCP port
(`EDGEIST_BOARD_STREAM_PORT`, 7013) and sends every message to every client connected then, up to
`EDGEIST_NET_STREAM_CLIENTS` (4) at once; a fifth finds its connection closed. A task of its own
sends without ever waiting for a client (`select()`, `send()` of what the socket takes): a client
gets the newest message when it connects and then every new one, and a client that reads slowly
finishes the message it has begun and then gets the newest, skipping those in between, so it holds
up neither the other clients nor the application. The layer adds no framing; the application writes
its own header. The announcement names an open stream (`... echo=7 stream=camera:7013 uptime=42`;
`net_discover.py` then shows a column "stream"). The camera application sends every classified
frame, a line of JSON and the pixels (`examples/camera/README.md`, received by
`boards/common/tools/camera_stream.py`). The stream keeps the newest message and at most one per
client in memory, 150 KB each for the camera: it is there on the socket stacks (`espidf`,
`esp8266`, `linux`), not on bare-metal lwIP (`edgeist_net_stream_open()` returns -1 there).

The WLAN to join is not the board's business: SSID and password come from the build
(`EDGEIST_BOARD_WLAN_SSID`, `EDGEIST_BOARD_WLAN_PASSWORD`, best from the board's local
`wlan_credentials.cmake`) and land only in the generated `edgeist_wlan_config.h` of the build
directory. Power saving of the WLAN station is off: in its default mode an ESP32 answers a
frame only after the next beacon, up to 100 ms later, and the cluster protocol is request and
reply. A board may cap the transmit power (`board_wlan_max_tx_power_dbm()`): the CodeCell C6 does,
at 13 dBm, because at full power the current peaks of the radio tripped the brownout detector on
the laptop's USB port.

**Little RAM (ESP8266).** The packet buffers of lwIP come from the data RAM that the application
leaves free; on the ESP8266 that is what decides whether TCP works. With 2.2 KB left, a TCP stream
with more than two segments in flight stalled for good (`send()` could not queue a single byte
until its timeout); with 11.9 KB, a TCP window and send buffer of two segments
(`CONFIG_LWIP_TCP_WND_DEFAULT`, `CONFIG_LWIP_TCP_SND_BUF_DEFAULT` = 2920) and smaller stacks, the
echo and the cluster run ([`../boards/heltec-wifi-kit-8/README.md`](../boards/heltec-wifi-kit-8/README.md)).
The board prints at start how much of its heap is data RAM.

## Transports and mixing

The cluster transport depends on the stack, not on the medium: `lwip_tcp` on the bare-metal
lwIP, `posix_tcp` on the sockets of the lwIP of ESP-IDF and of the ESP8266 RTOS SDK (the same
transport as on a PC). All TCP
transports send the same hello and the same frames ([`transports.md`](transports.md)), so a
node does not know, and need not know, how its peers are attached. Tested on 2026-11-20: a PC
and the ESP32, and a PC and the ESP32-C6, over WLAN, each board once as worker in the middle of the
model and once as coordinator (the boards' READMEs); bit-identical results against the PC alone,
with the FPU of the ESP32 as with the software floating point of the ESP32-C6. The ESP8266 of the
Heltec WiFi Kit 8 as worker in the middle of a small model: bit-identical as well (software
floating point from its ROM). On 2026-11-22 the PSOC Edge E84 AI Kit as worker (lwIP on its WLAN
radio, `lwip_tcp`): bit-identical, 25 training samples in 0.67 s with the PC on the WLAN. Then **Ethernet and
WLAN mixed**: the PC on the router's Ethernet (two nodes), the ESP32-C6 on its WLAN, one subnet
through the bridge of the router; the same run, bit-identical, 25 training samples in 0.31 s
(1.8 to 4.0 s while the PC was on the WLAN too: the latency of the laptop's own WLAN is gone).

What a mixed cluster needs from the network is plain IP:

* **Every node reaches every node it has to.** For each pair the node with the lower index
  listens and the one with the higher index connects. A node that listens must be reachable
  under the address of its peer-table entry; a node that only connects (the highest index)
  need not be.
* **One subnet is simplest.** A WLAN router whose LAN ports and WLAN are one network (the
  usual home or lab router) puts Ethernet boards and WLAN boards into one subnet: everything
  works as on one switch, the announcements and status lines included. Without such a router
  the lab uses a bridge of its own: an Olimex ESP32-POE-ISO on the switch opens the WLAN
  `edgeist-lab` and passes frames between it and the Ethernet at layer 2
  ([`boards/esp32-poe-iso`](../boards/esp32-poe-iso/README.md); 0 % loss and 411 KiB/s TCP
  echo to a WLAN board through it). A WLAN station cannot do this (802.11 with three addresses
  carries only the station's own MAC address), so the bridge has to be the access point.
* **Two subnets** (for example the boards on a laptop's Ethernet, the WLAN boards on the
  router's WLAN) need routing in both directions between the subnets, or at least towards the
  listening nodes. Behind the NAT of a laptop that shares its connection (NetworkManager
  "shared"), the Ethernet boards can open connections into the WLAN but not the other way
  round: then give the WLAN nodes the *lower* indices, so that they listen and the Ethernet
  nodes connect to them. Broadcasts (announcements, status lines) stay in their subnet.
* **Static addresses.** A cluster node uses its peer-table entry as static address on its
  primary interface: take addresses outside the DHCP range of the network, or the ones the
  DHCP server has bound to the boards.

A WLAN is slower and less even than Ethernet: on the test WLAN a round trip took 2 to 180 ms
(Ethernet in the lab: 0.15 to 0.4 ms), and broadcasts are sent without acknowledgement, so one
can be lost (listen to two or three announcements). The cluster protocol does not depend on
the timing; it waits for every answer, and TCP keepalive (5 s idle, then a probe every 2 s, 4
probes) detects a node that is gone on every transport.

## Adding an interface type

* **Bare metal, another Ethernet MAC:** implement `edgeist_netif.h` in
  `boards/<name>/network/` (the five existing boards are the examples).
* **ESP-IDF, Ethernet:** return the handle of an installed `esp_eth` driver from
  `board_ethernet_install()` (`boards/esp32-thing-plus/network/network.c` shows the EMAC with
  an RMII PHY); the layer attaches it to `esp_netif`, gives it its address and runs the
  services on it, next to the WLAN.
* **Another Linux board:** name its interfaces in `boards/<name>/network/network.c`
  (`edgeist_netif_linux.h`); the rest is `network/linux/` and `network/sockets/`.
* **Another IP stack** (an RTOS with its own sockets): a directory in `boards/common/network/`
  with `edgeist_net.h` on it. With a BSD socket API, it takes `network/sockets/` (the services
  and the cluster transport `posix_tcp`) and implements the backend and operating-system
  functions of `edgeist_net_sockets.h`, as `espidf/` and `linux/` do.
