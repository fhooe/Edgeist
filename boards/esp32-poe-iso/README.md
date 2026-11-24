# Olimex ESP32-POE-ISO: the lab bridge between Ethernet and WLAN

**Not an Edgeist node.** This board joins the lab's Ethernet and a WLAN into one network: its
firmware opens a WLAN access point and bridges it at layer 2 to its Ethernet port. A WLAN board
that joins the access point is in the network of the Ethernet boards: the router of the lab
network gives it its address (DHCP), the PC on the Ethernet reaches it directly, and broadcasts
pass both ways (the boards' announcements on UDP 7007, DHCP). That is what a cluster of Ethernet
and WLAN boards needs (`examples/train_compare/lab_mixed.json`: "all nodes in one IP network, no
NAT in between"). The bridge is a stand-in: a WLAN router in access-point mode with the same SSID
will take its place.

```
  PC ── lab switch ── Ethernet boards              WLAN boards
            │                                     (ESP32, C6, PSOC, M0S, Pi ...)
            └── ESP32-POE-ISO: Ethernet ⇄ bridge ⇄ access point "edgeist-lab"  ))) (((
```

Why an access point and not a station in an existing WLAN: a WLAN station sends frames only with
its own MAC address (802.11 with three addresses), so it cannot pass on the frames of the devices
behind it. A bridge with a WLAN needs the WLAN's access point side, as every WLAN router has.

## The board

Olimex ESP32-POE-ISO, hardware revision D (schematic `ESP32-PoE-ISO_Rev_D` of
[OLIMEX/ESP32-POE-ISO](https://github.com/OLIMEX/ESP32-POE-ISO), `HARDWARE/`):

| Part | Rev. D |
| --- | --- |
| Module | ESP32-WROOM-32D, 4 MiB flash (ESP32-D0WD, 240 MHz, two cores) |
| Ethernet PHY | LAN8710A on the RMII of the ESP32: TXD0 GPIO19, TXD1 22, TX_EN 21, RXD0 25, RXD1 26, CRS_DV 27 (fixed by the chip) |
| PHY management | MDC GPIO23, MDIO GPIO18; the PHY address is not documented, the driver finds it |
| RMII clock | 50 MHz from the ESP32 on GPIO17 (`EMAC_CLK_OUT_180`); on boards with a WROVER module (from Rev. J on) GPIO0 |
| PHY power | GPIO12 high (also a strapping pin of the ESP32: low at reset, 3.3 V flash) |
| USB | micro-USB, CH340T, automatic reset into the boot loader (DTR, RTS) |
| Power | PoE (802.3af, isolated from the rest of the board) or USB; USB and PoE may be connected at the same time |

## Build and flash

ESP-IDF v6.1 (as for the ESP32 boards, `boards/esp32-thing-plus/README.md`). First the WLAN of the
access point: copy `bridge_credentials.cmake.example` to `bridge_credentials.cmake` and set the
SSID and a password (WPA2: 8 to 63 characters). The file stays on this machine (`.gitignore`);
the values end up only in `build/esp32-poe-iso/esp-idf/main/generated/bridge_wlan_config.h`.

```bash
boards/esp32-poe-iso/tools/idf.sh build
boards/esp32-poe-iso/tools/idf.sh -p /dev/ttyUSB1 flash          # the CH340 of this board
boards/common/tools/esp_console.py --port /dev/ttyUSB1 --reset --time 30
```

The other CH340 in the lab is the SparkFun Thing Plus: tell them apart with
`ls -l /dev/serial/by-id/` or `esptool --port <port> read-mac`.

Settings: `boards/esp32-poe-iso/tools/idf.sh menuconfig`, menu "Lab bridge": the WLAN channel (6),
the most stations at a time (10, the limit of the ESP32), the transmit power (the driver's,
about 20 dBm), Ethernet at 10 Mbit/s (on, see below), the GPIOs above, the host name for DHCP
(`edgeist-bridge`) and the announcement.

**Libraries.** The PHY driver is Espressif's `lan87xx` 1.1.0 from the ESP Component Registry
(Apache-2.0; since ESP-IDF 6.0 the drivers of particular PHYs are no longer part of ESP-IDF). It
is kept in `components/lan87xx` as it was downloaded (`espressif__lan87xx-v1.1.0.zip`, checksums
of its `CHECKSUMS.json` verified on 2026-11-23), so the build needs no network. Everything else
(EMAC driver, WLAN, lwIP with its bridge) is part of ESP-IDF.

## What the firmware does

1. GPIO12 high: the PHY gets power; the EMAC of the ESP32 with the LAN8710A (`esp_eth`, driver
   `esp_eth_phy_new_lan87xx`), its MAC address the Ethernet MAC address of the chip. The PHY
   advertises 10BASE-T only, so the link with the switch is 10 Mbit/s full duplex (below).
2. The access point: WPA2-PSK, the SSID and password of `bridge_credentials.cmake`, channel 6,
   at most 10 stations, no DHCP server and no address of its own. A station that disappears
   without leaving (a reset, new firmware) counts as gone after 60 s.
3. The bridge (`esp_netif_br_glue`, lwIP's IEEE 802.1D bridge) with both ports. The Ethernet port
   runs in promiscuous mode (it passes on frames for the WLAN stations' addresses); the bridge
   learns up to 128 addresses per port and sends frames to unknown ones to both ports.
4. The bridge itself is a DHCP client (host name `edgeist-bridge`): with its address it answers
   pings and announces itself every 5 s on UDP 7007, in the format of the boards:
   `edgeist board=ESP32-POE-ISO ip=10.42.1.x mac=... via=dhcp link=bridge wlan=edgeist-lab stations=3 uptime=120`.
   `boards/common/tools/net_discover.py` lists it, and the dashboard shows it in its own group
   ("Bridge between Ethernet and WLAN").
5. The console (115200 Bd) reports the link, the address, every station that joins or leaves,
   and every minute a status line.

## Using it in the lab

- Connect the board's Ethernet to the lab switch (with PoE, or USB for power).
- Since 2026-11-23 `boards/common/wlan_credentials.cmake` names the SSID and password of
  `bridge_credentials.cmake` (the phone hotspot's are kept in `wlan_credentials.hotspot.cmake`
  next to it): a WLAN board joins the bridge's WLAN when it is built and flashed again. The
  Raspberry Pi takes it from a new SD card image (`raspberry-pi-zero-w/tools/sd_image.py`) or
  with `nmcli` over SSH.
- The WLAN boards then get addresses of the lab network (10.42.1.x from its router); in a cluster
  of `examples/train_compare/lab_mixed.json` every board takes the fixed address of its entry
  (10.42.1.240 to .251), which `boards/common/tools/net_addresses.py` checks before the boards
  are flashed.

On 2026-11-23 four WLAN boards joined it with their default firmware. From the PC on the
Ethernet, 20 pings and 50 UDP datagrams of 1024 bytes (`boards/common/tools/net_echo.py`) each:

| Board | Pings answered, mean, max | UDP echo: back and correct, time per round trip |
| --- | --- | --- |
| SparkFun Thing Plus (ESP32) | 20 of 20, 14.1 ms, 38.4 ms | 50 of 50, 12.5 ms |
| LOLIN32 (ESP32) | 20 of 20, 9.8 ms, 19.4 ms | 50 of 50, 14.1 ms |
| PSOC Edge E84 AI Kit | 20 of 20, 5.3 ms, 16.9 ms | 50 of 50, 7.0 ms |
| Sipeed M0S Dock | 20 of 20, 5.8 ms, 12.1 ms | 50 of 50, 9.1 ms |

The first cluster of Ethernet and WLAN boards ran through the bridge the same afternoon
(`examples/train_compare/cluster_test.py --lab examples/train_compare/lab_mixed.json`): three
boards on the switch and three in `edgeist-lab`, MobileNetV1 and an LSTM PASS against the PC
(`examples/train_compare/README.md`). One side effect, fixed since: the bridge and the Thing
Plus both have a CH340 without a serial number, and their shared `/dev/serial/by-id` name led
to the bridge. The script's MAC check (`esptool read-mac`) reset the bridge before it found the
Thing Plus on the other port, and the WLAN boards were without network until the bridge was up
and they had joined it again. Now `lab_mixed.json` names the Thing Plus's USB socket
(`"usb_path"`, a `/dev/serial/by-path` name), which the script asks first: on the board only
the Thing Plus was reset, the bridge kept running. If one of the two moves to another socket,
the script searches as before (and may reset the bridge); powered by PoE or a USB charger
instead of the PC, the bridge is out of that search for good.

## Measured on 2026-11-23, and why the Ethernet runs at 10 Mbit/s

The board on the lab switch, the SparkFun Thing Plus (default firmware, built for `edgeist-lab`)
as WLAN station at -47 dBm, pings and `boards/common/tools/net_echo.py` from the PC on the
Ethernet:

| Ethernet link | Ping through the bridge (100 at 10/s) | Ping to the bridge itself, at the same time | UDP echo (1024 bytes) | TCP echo |
| --- | --- | --- | --- | --- |
| 100 Mbit/s | 38 % lost (22 % at 8 dBm transmit power) | 8 % lost (0 % while the WLAN is idle) | 11 of 50 lost | 200 kB: reset by the board, or 3 KiB/s |
| **10 Mbit/s** | **0 % lost**, 7-9 ms | **0 % lost**, 1.1 ms | 300 of 300, 9.9 ms | 5 MB: **411 KiB/s** |

Two minutes of load at 10 Mbit/s (1,200 pings each way plus the echo tests): no packet lost, no
link loss, heap steady. For comparison, an ESP32 board on a home router's WLAN reached 143 KiB/s
with the TCP echo (`boards/README.md`, Network).

The cause is a documented flaw of the ESP32: it cannot be the PHY's clock source while WLAN and
Ethernet are used at the same time, its APLL becomes unstable
([erratum CLK-3.22](https://docs.espressif.com/projects/esp-chip-errata/en/latest/esp32/03-errata-description/esp32/clock-rmii-clock-when-using-ethernet-and-wifi.html);
Espressif's remedies are an external oscillator or no WLAN). The ESP32-POE-ISO has no oscillator
for the PHY: its LAN8710A runs on the ESP32's 50 MHz from GPIO17. RMII always runs at 50 MHz, but
at 10 Mbit/s each symbol lasts ten clock cycles instead of one, and the lost frames are gone. Even
the bridge's own pings were lost at 100 Mbit/s while the WLAN carried traffic, so the Ethernet
side, not the WLAN, lost them. `CONFIG_BRIDGE_ETH_10MBIT` (on by default) writes the PHY's
advertisement register (10BASE-T half and full duplex only) before the link starts; the switch
negotiates 10 Mbit/s full duplex.

## Limits

- At most 10 WLAN stations (the ESP32's access point).
- 10 Mbit/s on the Ethernet (above): more than the WLAN side carries through the bridge.
- Without a DHCP server in the Ethernet network the bridge and the WLAN stations get no address;
  the bridge passes frames all the same (boards with fixed addresses work).
- A router in access-point mode with an oscillator for its PHY has none of these limits: it can
  take over the SSID and password of `bridge_credentials.cmake`, and the WLAN boards notice
  nothing.
