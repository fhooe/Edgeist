# Third-party code

Code in this directory is not part of Edgeist. Each component keeps its own
licence file and file headers, is compiled without the Edgeist warning flags
and is excluded from the project's formatting and lint configuration
(`.clang-format`, `.clang-tidy` here).

| Directory | Component | Version | Origin | Licence | Local changes |
| --- | --- | --- | --- | --- | --- |
| `lwip/` | lwIP TCP/IP stack | 2.1.2 (`STABLE-2_1_2_RELEASE`, commit `159e31b6`) | https://github.com/lwip-tcpip/lwip (mirror of the Savannah repository) | BSD 3-clause, `lwip/COPYING` | none: `src/` is identical to the release |
| `wiznet_iolibrary/` | WIZnet ioLibrary driver for the W5500 (`socket`, `w5500`, `wizchip_conf`) | the copy the pre-v2 firmware used (`examples/legacy/MC-Code/Allgemein/W5500/Ethernet` at `ee2dd89`) | https://github.com/Wiznet/ioLibrary_Driver | BSD 3-clause notice in every file; `wiznet_iolibrary/license.txt` is the licence file of the upstream repository | none compared with the pre-v2 copy; it was not re-synchronised with upstream, whose current files differ in version and formatting |

`lwip/` contains `src/`, `COPYING`, `README` and `CHANGELOG` of the release.
`cmake/EdgeistLwip.cmake` builds the part used without an operating system
(core, IPv4, Ethernet). Users: the board firmware with network
(`boards/common/network/lwip`) and the host test of the `lwip_tcp` transport
(`tests/test_lwip_tcp.cpp`).

`wiznet_iolibrary/` holds only the six files needed for a W5500 on SPI. The
board glue of the old firmware (`w5500_spi.c`, HAL calls) is replaced by the
`SpiBus` and `ChipSelect` interfaces of the `w5500` transport
(`distributed/transports/w5500`). The library defines C functions named
`socket()`, `connect()`, `close()` and so on: it must not be linked into a host
program that also uses the operating system's sockets, and nothing in this
repository does. It is compiled in every build so that it keeps building.

The vendor HAL, CMSIS and board support files of each board stay in that board's
directory (`boards/<name>/drivers`); the LAN8742 PHY driver used by both ST boards is in
`boards/common/drivers/lan8742`.
