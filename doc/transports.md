# Transports

A transport gives each node of a cluster a reliable, ordered byte stream to
every other node (`distributed/include/edgeist/distributed/transport.hpp`).
The protocol of `doc/distributed_protocol.md` runs on top of any of them, and
the three TCP transports are wire-compatible: nodes on `posix_tcp`, `lwip_tcp`
and `w5500` can be mixed in one cluster.

| Transport | Target | Runs on | Buffers | Tested by |
| --- | --- | --- | --- | --- |
| `host_loopback` | `edgeist::transport_host_loopback` | host, nodes as threads of one process | queues in a `LoopbackHub` | `tests/test_distributed.cpp` (also injects corrupted and lost frames) |
| `posix_tcp` | `edgeist::transport_posix_tcp` | Linux, macOS; one process per node | kernel socket buffers | `tests/test_posix_tcp.cpp`, `edgeist_distributed_host_demo` |
| `lwip_tcp` | `edgeist_add_lwip_tcp_transport()` | bare metal with lwIP raw API (`NO_SYS = 1`) | caller storage, one `TCP_WND` per peer | `tests/test_lwip_tcp.cpp` on the host over lwIP's loopback interface; built into the NUCLEO-H563ZI firmware |
| `w5500` | `edgeist::transport_w5500` | bare metal with a WIZnet W5500 on SPI | the chip's 2 KiB per socket | compiled in every build; **not run on hardware** (see below) |

## Common rules

* **Peer table.** Every node gets the same `ClusterConfig`: one
  `<index> <ipv4>:<port>` entry per node, from a struct, from the text form of
  `peer_table.hpp`, or (firmware) from the `EDGEIST_BOARD_PEERS` build setting.
  No transport contains an address.
* **Connection roles.** For every pair of nodes the lower index listens and
  the higher index connects, retrying until `connect()`'s timeout. Start
  order does not matter and the rule cannot deadlock.
* **Hello.** After the TCP handshake the connecting node sends 8 bytes (magic
  `EGHI`, node index, node count, protocol version, zero) and the listener
  answers with its own. A node is identified by its hello, not by its source
  address. A peer with another node count, version or an unexpected index is
  refused with `ProtocolError`.
* **Small frames.** Nagle's algorithm is switched off on every TCP transport.
* **Failure.** A stream that breaks is reported once by `poll_any()` as
  `TransportError` with the lost peer, after pending data of other peers.
  `send()` and `recv()` to that peer keep failing. To recover, call `close()`
  and `connect()` again on the nodes involved, then start a new session.
* **No allocation** after `init()`, and no call blocks without a timeout.

## `lwip_tcp`

`LwipTcpTransport::init(cluster, hooks, rx_storage)` takes two hooks: `poll`
runs the network stack once (hand received frames to lwIP,
`sys_check_timeouts()`), `now_ms` is the millisecond clock. While a call
waits, it calls `poll` in a loop; nothing runs in interrupt context.
`rx_storage` is divided evenly between the peers and each share must be at
least `TCP_WND` bytes. lwIP needs one TCP control block per peer and one
listening block (`MEMP_NUM_TCP_PCB`, `MEMP_NUM_TCP_PCB_LISTEN`).

`start_connect()` and `connect_step()` are the non-blocking halves of
`connect()`, for programs that bring up several nodes from one loop, as the
host test does.

## `w5500`

The W5500 implements TCP/IP in hardware and offers eight sockets. The
transport uses one socket per peer, so a cluster on W5500 boards has at most
nine nodes. It is the socket layer of the pre-v2 firmware
(`Allgemein/W5500/Communication/Socket_setup.c`) behind the `Transport`
interface, on the WIZnet ioLibrary in `third_party/wiznet_iolibrary`.

The board supplies three things:

```cpp
// Example for the ST HAL. Configure the SPI peripheral as the W5500 data sheet requires.
class HalSpi final : public edgeist::distributed::SpiBus {
public:
    auto transfer(const std::byte* tx, std::byte* rx, std::size_t count) noexcept -> void override
    {
        auto* out = reinterpret_cast<std::uint8_t*>(const_cast<std::byte*>(tx));
        auto* in = reinterpret_cast<std::uint8_t*>(rx);
        const auto length = static_cast<std::uint16_t>(count);
        if (tx != nullptr && rx != nullptr) {
            HAL_SPI_TransmitReceive(&hspi1, out, in, length, 100);
        } else if (tx != nullptr) {
            HAL_SPI_Transmit(&hspi1, out, length, 100);
        } else {
            HAL_SPI_Receive(&hspi1, in, length, 100);
        }
    }
};

class CsPin final : public edgeist::distributed::ChipSelect {
public:
    auto select() noexcept -> void override { HAL_GPIO_WritePin(W5500_CS_GPIO_Port, W5500_CS_Pin, GPIO_PIN_RESET); }
    auto deselect() noexcept -> void override { HAL_GPIO_WritePin(W5500_CS_GPIO_Port, W5500_CS_Pin, GPIO_PIN_SET); }
};

W5500Network network;
network.mac = { 0x02, 0xED, 0x00, 0x00, 0x00, node_index }; // unique per board
network.netmask = { 255, 255, 255, 0 };
network.gateway = { 192, 168, 0, 1 };

W5500Transport transport;
status = transport.init(cluster, spi, chip_select, network, W5500Hooks { clock_ms, nullptr });
status = transport.connect(30000);
```

`init()` resets the chip, gives every socket 2 KiB of TX and RX buffer, writes
MAC, address (this node's entry of the peer table), netmask and gateway, and
fails with `TransportError` if the version register does not read `0x04` or the
configuration does not read back.

What changed from the old layer: no fixed gateway, netmask or MAC; the lower
index listens instead of a rule on index parity; all listening sockets use the
node's one port and the peer is identified by its hello (the old code used one
port per peer); every failure is a `Status` instead of `while(1);`.

### Hardware test (manual)

The W5500 transport has not been run on hardware in the v2 code base. Before
relying on it, run this on a board with a W5500:

1. **Chip.** Call `init()`. Expected: success. A failure means SPI wiring,
   SPI mode or chip select.
2. **Link.** Plug in the cable; `link_up()` becomes true. Ping the board's
   address from a PC: the W5500 answers by itself.
3. **Stream against a PC.** Put the board and a PC in one peer table. Run
   `edgeist-distributed-host` on the PC as the other node
   (`examples/distributed_host`), once with the board as node 0 and once as
   node 1, so that both the listening and the connecting path are used.
   Expected: `connect()` succeeds on both sides, a session starts, distributed
   inference returns the same output as the PC computes alone (`--verify` when
   the PC is node 0).
4. **Large transfers.** With a model whose trainable image is larger than the
   2 KiB socket buffers, run `commit()` or `sync_weights()`: weight chunks
   then need several buffer fills in both directions.
5. **Refusal.** Start the PC node with a peer file of a different length.
   Expected: `connect()` returns `ProtocolError` on both sides.
6. **Loss.** Pull the cable or stop the PC node during a session. Expected:
   the pending call returns `TransportError` or `Timeout`, `poll_any()`
   reports the lost peer once, and after `close()` + `connect()` on both sides
   a new session works.
7. **Two boards.** Repeat step 3 with two W5500 boards and no PC.

Record the SPI clock used: the ioLibrary reads back registers without checks,
so a clock that is too fast shows up as a failing `init()` or as corrupted
frames (`ChecksumMismatch` from the protocol layer).
