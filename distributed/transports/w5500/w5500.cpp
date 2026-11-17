#include "edgeist/distributed/w5500.hpp"

#include <algorithm>

// WIZnet ioLibrary (third_party/wiznet_iolibrary). Its headers carry their own extern "C".
#include "socket.h"
#include "wizchip_conf.h"

// socket.h turns connect() into a variadic macro that dispatches by argument count. It
// would rewrite Transport::connect() below; connect_W5x00() is called directly instead.
#undef connect

namespace edgeist::distributed {

namespace {

    // The WIZnet library calls back through plain function pointers: one chip, bound here.
    SpiBus* g_spi = nullptr;
    ChipSelect* g_chip_select = nullptr;

    void wiz_select(void)
    {
        g_chip_select->select();
    }

    void wiz_deselect(void)
    {
        g_chip_select->deselect();
    }

    uint8_t wiz_read_byte(void)
    {
        std::byte value {};
        g_spi->transfer(nullptr, &value, 1U);
        return static_cast<uint8_t>(value);
    }

    void wiz_write_byte(uint8_t value)
    {
        const auto byte = static_cast<std::byte>(value);
        g_spi->transfer(&byte, nullptr, 1U);
    }

    void wiz_read_burst(uint8_t* buffer, uint16_t length)
    {
        g_spi->transfer(nullptr, reinterpret_cast<std::byte*>(buffer), length);
    }

    void wiz_write_burst(uint8_t* buffer, uint16_t length)
    {
        g_spi->transfer(reinterpret_cast<const std::byte*>(buffer), nullptr, length);
    }

    constexpr std::uint8_t kSocketFlags = SF_IO_NONBLOCK | SF_TCP_NODELAY;
    constexpr std::uint32_t kHelloTimeoutMs = 2000;
    constexpr std::uint8_t kW5500Version = 0x04; // VERSIONR of every W5500

    [[nodiscard]] auto reached(std::uint32_t now, std::uint32_t deadline) noexcept -> bool
    {
        return static_cast<std::int32_t>(now - deadline) >= 0;
    }

} // namespace

W5500Transport::~W5500Transport()
{
    close();
}

auto W5500Transport::init(const ClusterConfig& cluster, SpiBus& spi, ChipSelect& chip_select, const W5500Network& network, const W5500Hooks& hooks,
    W5500Options options) noexcept -> Status
{
    initialized_ = false;
    count_ = 0;
    EDGEIST_RETURN_IF_ERROR(validate_cluster(cluster));
    if (cluster.peers.size() > kW5500MaxNodes) {
        return make_status(ErrorCode::InvalidArgument, "a W5500 has eight sockets: at most nine nodes");
    }
    if (hooks.now_ms == nullptr || options.send_timeout_ms == 0U) {
        return make_status(ErrorCode::InvalidArgument, "w5500 transport needs a clock and a non-zero send timeout");
    }
    for (std::size_t i = 0; i < cluster.peers.size(); ++i) {
        if (cluster.peers[i].endpoint.port == 0U) {
            return make_status(ErrorCode::InvalidArgument, "every node needs a TCP port");
        }
        endpoints_[i] = cluster.peers[i].endpoint;
    }
    hooks_ = hooks;
    options_ = options;
    self_ = cluster.self;
    socket_of_.fill(kNoSocket);
    state_.fill(SocketState::Closed);
    lost_unreported_.fill(false);
    wait_retry_.fill(false);

    g_spi = &spi;
    g_chip_select = &chip_select;
    g_chip_select->deselect();
    reg_wizchip_cs_cbfunc(wiz_select, wiz_deselect);
    reg_wizchip_spi_cbfunc(wiz_read_byte, wiz_write_byte);
    reg_wizchip_spiburst_cbfunc(wiz_read_burst, wiz_write_burst);

    // Software reset, then 2 KiB of TX and RX buffer for each of the eight sockets (as the old firmware did).
    std::array<std::array<uint8_t, kSockets>, 2> buffer_kib { { { 2, 2, 2, 2, 2, 2, 2, 2 }, { 2, 2, 2, 2, 2, 2, 2, 2 } } };
    if (ctlwizchip(CW_INIT_WIZCHIP, buffer_kib.data()) != 0 || getVERSIONR() != kW5500Version) {
        return make_status(ErrorCode::TransportError, "no W5500 answers on the SPI bus");
    }
    wiz_NetInfo info {};
    std::copy(network.mac.begin(), network.mac.end(), info.mac);
    std::copy(endpoints_[self_].ipv4.begin(), endpoints_[self_].ipv4.end(), info.ip);
    std::copy(network.netmask.begin(), network.netmask.end(), info.sn);
    std::copy(network.gateway.begin(), network.gateway.end(), info.gw);
    info.dhcp = NETINFO_STATIC;
    wizchip_setnetinfo(&info);
    wiz_NetInfo check {};
    wizchip_getnetinfo(&check);
    if (!std::equal(info.ip, info.ip + 4, check.ip) || !std::equal(info.mac, info.mac + 6, check.mac)) {
        return make_status(ErrorCode::TransportError, "W5500 did not keep its network configuration");
    }
    count_ = static_cast<NodeIndex>(cluster.peers.size());
    initialized_ = true;
    return Status::success();
}

auto W5500Transport::link_up() const noexcept -> bool
{
    std::uint8_t link = PHY_LINK_OFF;
    return initialized_ && ctlwizchip(CW_GET_PHYLINK, &link) == 0 && link == PHY_LINK_ON;
}

auto W5500Transport::shut(std::uint8_t sn) noexcept -> void
{
    if (state_[sn] == SocketState::Up || state_[sn] == SocketState::AwaitHello) {
        (void)::disconnect(sn); // sends FIN; non-blocking
    }
    (void)::close(sn);
    state_[sn] = SocketState::Closed;
    wait_retry_[sn] = false;
}

auto W5500Transport::lose(NodeIndex peer) noexcept -> void
{
    const auto sn = socket_of_[peer];
    if (sn != kNoSocket) {
        shut(sn);
        socket_of_[peer] = kNoSocket;
        lost_unreported_[peer] = true;
    }
}

auto W5500Transport::close() noexcept -> void
{
    if (!initialized_) {
        return;
    }
    for (std::uint8_t sn = 0; sn < kSockets; ++sn) {
        shut(sn);
    }
    socket_of_.fill(kNoSocket);
    lost_unreported_.fill(false);
}

auto W5500Transport::open_listener(std::uint8_t sn) noexcept -> Status
{
    // Several sockets may listen on the same port; each takes one incoming connection.
    if (::socket(sn, Sn_MR_TCP, endpoints_[self_].port, kSocketFlags) != static_cast<int8_t>(sn) || ::listen(sn) != SOCK_OK) {
        return make_status(ErrorCode::TransportError, "W5500 cannot open a listening socket");
    }
    state_[sn] = SocketState::Listening;
    return Status::success();
}

auto W5500Transport::open_outgoing(std::uint8_t sn, NodeIndex peer) noexcept -> Status
{
    // Local port 0: the library picks a free one.
    if (::socket(sn, Sn_MR_TCP, 0U, kSocketFlags) != static_cast<int8_t>(sn)) {
        return make_status(ErrorCode::TransportError, "W5500 cannot open a socket");
    }
    auto address = endpoints_[peer].ipv4;
    const auto result = connect_W5x00(sn, address.data(), endpoints_[peer].port);
    if (result != SOCK_BUSY && result != SOCK_OK) {
        return make_status(ErrorCode::TransportError, "W5500 refused the connect request (bad address?)");
    }
    state_[sn] = SocketState::Connecting;
    target_[sn] = peer;
    return Status::success();
}

auto W5500Transport::send_hello(std::uint8_t sn) noexcept -> bool
{
    std::array<std::byte, kHelloBytes> hello {};
    encode_hello(hello.data(), self_, count_);
    return ::send(sn, reinterpret_cast<uint8_t*>(hello.data()), static_cast<uint16_t>(hello.size())) == static_cast<int32_t>(hello.size());
}

auto W5500Transport::connect_step(bool& complete) noexcept -> Status
{
    complete = false;
    std::array<std::byte, kHelloBytes> hello {};
    for (std::uint8_t sn = 0; sn < kSockets; ++sn) {
        const auto status_register = getSn_SR(sn);
        switch (state_[sn]) {
        case SocketState::Closed:
            if (wait_retry_[sn] && reached(now(), retry_at_ms_[sn])) {
                wait_retry_[sn] = false;
                EDGEIST_RETURN_IF_ERROR(open_outgoing(sn, target_[sn]));
            }
            break;
        case SocketState::Connecting:
            if (status_register == SOCK_ESTABLISHED) {
                // Connected: introduce this node, then wait for the answer.
                if (send_hello(sn)) {
                    state_[sn] = SocketState::AwaitHello;
                    retry_at_ms_[sn] = now() + kHelloTimeoutMs;
                    break;
                }
            }
            if (status_register == SOCK_ESTABLISHED || status_register == SOCK_CLOSED || status_register == SOCK_CLOSE_WAIT) {
                // Refused, timed out or reset: the peer is not listening yet. Try again a little later.
                const auto peer = target_[sn];
                shut(sn);
                target_[sn] = peer;
                wait_retry_[sn] = true;
                retry_at_ms_[sn] = now() + options_.retry_interval_ms;
            }
            break;
        case SocketState::Listening:
            if (status_register == SOCK_ESTABLISHED) {
                state_[sn] = SocketState::AwaitHello;
                target_[sn] = kNoNode; // unknown until its hello arrives
                retry_at_ms_[sn] = now() + kHelloTimeoutMs;
            } else if (status_register == SOCK_CLOSED || status_register == SOCK_CLOSE_WAIT) {
                shut(sn);
                EDGEIST_RETURN_IF_ERROR(open_listener(sn));
            }
            break;
        case SocketState::AwaitHello: {
            const bool incoming = target_[sn] == kNoNode;
            if (getSn_RX_RSR(sn) >= kHelloBytes) {
                if (::recv(sn, reinterpret_cast<uint8_t*>(hello.data()), static_cast<uint16_t>(hello.size())) != static_cast<int32_t>(hello.size())) {
                    return make_status(ErrorCode::TransportError, "W5500 receive failed");
                }
                // An incoming peer is answered before it is judged, so that it learns why it is refused.
                const bool answered = !incoming || send_hello(sn);
                NodeIndex announced = kNoNode;
                auto status = decode_hello(hello.data(), count_, announced);
                if (status.ok() && !incoming && announced != target_[sn]) {
                    status = make_status(ErrorCode::ProtocolError, "the address in the peer table belongs to a different node");
                }
                if (status.ok() && incoming && (announced <= self_ || socket_of_[announced] != kNoSocket)) {
                    status = make_status(ErrorCode::ProtocolError, "unexpected node index in hello (duplicate, or a node that should listen instead)");
                }
                if (status.ok() && answered) {
                    socket_of_[announced] = sn;
                    lost_unreported_[announced] = false;
                    state_[sn] = SocketState::Up;
                    break;
                }
                if (!incoming && !status.ok()) {
                    close();
                    return status; // this node's peer table is wrong: no point in retrying
                }
                connect_error_ = status.ok() ? connect_error_ : status;
                shut(sn);
                EDGEIST_RETURN_IF_ERROR(open_listener(sn));
            } else if (status_register != SOCK_ESTABLISHED || reached(now(), retry_at_ms_[sn])) {
                // The connection went away, or the peer never introduced itself.
                const auto peer = target_[sn];
                shut(sn);
                if (incoming) {
                    EDGEIST_RETURN_IF_ERROR(open_listener(sn));
                } else {
                    target_[sn] = peer;
                    wait_retry_[sn] = true;
                    retry_at_ms_[sn] = now() + options_.retry_interval_ms;
                }
            }
            break;
        }
        case SocketState::Up:
            break;
        }
    }
    complete = true;
    for (NodeIndex peer = 0; peer < count_; ++peer) {
        complete = complete && (peer == self_ || socket_of_[peer] != kNoSocket);
    }
    return Status::success();
}

auto W5500Transport::connect(std::uint32_t timeout_ms) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "transport is not initialised: call init() first");
    }
    close();
    connect_error_ = Status::success();
    // The socket for peer p is p below this node's index and p - 1 above it (as in the old layer).
    for (NodeIndex peer = 0; peer < count_; ++peer) {
        if (peer == self_) {
            continue;
        }
        const auto sn = static_cast<std::uint8_t>(peer < self_ ? peer : peer - 1U);
        const auto status = peer < self_ ? open_outgoing(sn, peer) : open_listener(sn);
        if (!status.ok()) {
            close();
            return status;
        }
    }
    const std::uint32_t deadline = now() + timeout_ms;
    for (;;) {
        bool complete = false;
        const auto status = connect_step(complete);
        if (!status.ok()) {
            close();
            return status;
        }
        if (complete) {
            // Listening sockets that were not needed stay closed from here on.
            for (std::uint8_t sn = 0; sn < kSockets; ++sn) {
                if (state_[sn] != SocketState::Up) {
                    shut(sn);
                }
            }
            return Status::success();
        }
        if (timeout_ms != kWaitForever && reached(now(), deadline)) {
            const auto refused = connect_error_;
            close();
            return refused.ok() ? make_status(ErrorCode::Timeout, "not all peers connected in time") : refused;
        }
    }
}

auto W5500Transport::send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    const auto sn = socket_of_[peer];
    if (sn == kNoSocket) {
        return make_status(ErrorCode::TransportError, "no connection to this peer");
    }
    const std::uint32_t deadline = now() + options_.send_timeout_ms;
    std::size_t done = 0;
    while (done < bytes.size()) {
        const auto chunk = static_cast<uint16_t>(std::min<std::size_t>(bytes.size() - done, 0xFFFFU));
        // The library takes a non-const pointer but only reads from it.
        const auto sent = ::send(sn, const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(bytes.data() + done)), chunk);
        if (sent > 0) {
            done += static_cast<std::size_t>(sent);
            continue;
        }
        if (sent != SOCK_BUSY) {
            lose(peer);
            return make_status(ErrorCode::TransportError, "send failed: the connection is down");
        }
        if (reached(now(), deadline)) {
            lose(peer);
            return make_status(ErrorCode::TransportError, "peer does not acknowledge data: send timed out");
        }
    }
    return Status::success();
}

auto W5500Transport::recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    const std::uint32_t deadline = now() + timeout_ms;
    std::size_t done = 0;
    for (;;) {
        const auto sn = socket_of_[peer];
        if (sn == kNoSocket) {
            return make_status(ErrorCode::TransportError, "no connection to this peer");
        }
        const std::size_t available = getSn_RX_RSR(sn);
        if (available > 0U && done < bytes.size()) {
            const auto chunk = static_cast<uint16_t>(std::min<std::size_t>({ available, bytes.size() - done, 0xFFFFU }));
            const auto received = ::recv(sn, reinterpret_cast<uint8_t*>(bytes.data() + done), chunk);
            if (received < 0) {
                lose(peer);
                return make_status(ErrorCode::TransportError, "receive failed: the connection is down");
            }
            done += static_cast<std::size_t>(received);
        }
        if (done == bytes.size()) {
            return Status::success();
        }
        if (available == 0U && getSn_SR(sn) != SOCK_ESTABLISHED) {
            lose(peer); // closed by the peer and nothing left to read
            return make_status(ErrorCode::TransportError, "peer closed the connection");
        }
        if (timeout_ms != kWaitForever && reached(now(), deadline)) {
            return make_status(ErrorCode::Timeout, "peer did not send the expected bytes in time");
        }
    }
}

auto W5500Transport::poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status
{
    peer = kNoNode;
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "transport is not initialised: call init() first");
    }
    const std::uint32_t deadline = now() + timeout_ms;
    for (;;) {
        for (NodeIndex node = 0; node < count_; ++node) {
            const auto sn = socket_of_[node];
            if (sn == kNoSocket) {
                continue;
            }
            if (getSn_RX_RSR(sn) > 0U) {
                peer = node;
                return Status::success();
            }
            if (getSn_SR(sn) != SOCK_ESTABLISHED) {
                lose(node);
            }
        }
        // Lost streams are reported only when no other peer has data waiting.
        for (NodeIndex node = 0; node < count_; ++node) {
            if (lost_unreported_[node]) {
                lost_unreported_[node] = false;
                peer = node;
                return make_status(ErrorCode::TransportError, "connection to a peer was lost");
            }
        }
        if (timeout_ms != kWaitForever && reached(now(), deadline)) {
            return make_status(ErrorCode::Timeout, "no peer sent anything");
        }
    }
}

} // namespace edgeist::distributed
