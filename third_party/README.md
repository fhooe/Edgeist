# Third-party code

Code in this directory is not part of Edgeist. Each component keeps its own
licence file and file headers, is compiled without the Edgeist warning flags
and is excluded from the project's formatting and lint configuration
(`.clang-format`, `.clang-tidy` here).

| Directory | Component | Version | Origin | Licence | Local changes |
| --- | --- | --- | --- | --- | --- |
| `lwip/` | lwIP TCP/IP stack | 2.1.2 (`STABLE-2_1_2_RELEASE`, commit `159e31b6`) | https://github.com/lwip-tcpip/lwip (mirror of the Savannah repository) | BSD 3-clause, `lwip/COPYING` | none: `src/` is identical to the release |

`lwip/` contains `src/`, `COPYING`, `README` and `CHANGELOG` of the release.
`cmake/EdgeistLwip.cmake` builds the part used without an operating system
(core, IPv4, Ethernet). Users: the NUCLEO-H563ZI firmware
(`examples/stm32-h563zi`) and the host test of the `lwip_tcp` transport
(`tests/test_lwip_tcp.cpp`).

The ST HAL, CMSIS and board support files of the NUCLEO-H563ZI stay in the
board project (`examples/stm32-h563zi/Drivers`), where STM32CubeMX expects and
regenerates them.
