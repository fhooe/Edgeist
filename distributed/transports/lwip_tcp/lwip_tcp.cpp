#include "edgeist/distributed/lwip_tcp.hpp"

#include <algorithm>
#include <cstring>

#include "lwip/ip_addr.h"
#include "lwip/pbuf.h"
#include "lwip/tcp.h"

// EDGEIST_LWIP_TCP_TRACE=1 (EDGEIST_BOARD_TRANSPORT_TRACE in a firmware build) prints what the
// transport does with its connections on the console: for finding faults between boards.
#if defined(EDGEIST_LWIP_TCP_TRACE) && EDGEIST_LWIP_TCP_TRACE
#include <cstdio>
#define EDGEIST_TCP_TRACE(...) std::printf("[tcp] " __VA_ARGS__)
#else
#define EDGEIST_TCP_TRACE(...) ((void)0)
#endif

namespace edgeist::distributed {

namespace {

#if defined(EDGEIST_LWIP_TCP_TRACE) && EDGEIST_LWIP_TCP_TRACE
    [[nodiscard]] auto local_port(const tcp_pcb* pcb) noexcept -> unsigned { return pcb != nullptr ? pcb->local_port : 0U; }
    [[nodiscard]] auto remote_port(const tcp_pcb* pcb) noexcept -> unsigned { return pcb != nullptr ? pcb->remote_port : 0U; }
    //: Frames traced after the connection phase (the first ones of a session are enough).
    unsigned g_traced_frames = 0;
#endif

// See LwipTcpOptions::keepalive_idle_ms.
void enable_keepalive(tcp_pcb* pcb, const LwipTcpOptions& options) noexcept
{
#if LWIP_TCP_KEEPALIVE
    if (pcb == nullptr || options.keepalive_idle_ms == 0U) {
        return;
    }
    ip_set_option(pcb, SOF_KEEPALIVE);
    pcb->keep_idle = options.keepalive_idle_ms;
    pcb->keep_intvl = options.keepalive_interval_ms;
    pcb->keep_cnt = options.keepalive_count;
#else
    (void)pcb;
    (void)options;
#endif
}

    using Link = LwipTcpTransport::Link;
    using Pending = LwipTcpTransport::Pending;
    using LinkState = LwipTcpTransport::LinkState;

    constexpr std::uint32_t kHelloTimeoutMs = 2000;

    // Wrap-safe "a is at or after b" for 32-bit millisecond clocks.
    [[nodiscard]] auto reached(std::uint32_t now, std::uint32_t deadline) noexcept -> bool
    {
        return static_cast<std::int32_t>(now - deadline) >= 0;
    }

    [[nodiscard]] auto to_ip(const Endpoint& endpoint) noexcept -> ip_addr_t
    {
        ip_addr_t address;
        IP_ADDR4(&address, endpoint.ipv4[0], endpoint.ipv4[1], endpoint.ipv4[2], endpoint.ipv4[3]);
        return address;
    }

    // Appends a pbuf chain to the ring. False if it does not fit.
    [[nodiscard]] auto store(Link& link, const pbuf* chain) noexcept -> bool
    {
        if (chain->tot_len > link.capacity - link.used) {
            return false;
        }
        for (const pbuf* part = chain; part != nullptr; part = part->next) {
            const auto* source = static_cast<const std::byte*>(part->payload);
            std::size_t left = part->len;
            while (left > 0U) {
                const std::size_t tail = (link.head + link.used) % link.capacity;
                const std::size_t run = std::min(left, link.capacity - tail);
                std::memcpy(link.ring + tail, source, run);
                source += run;
                left -= run;
                link.used += run;
            }
        }
        return true;
    }

    auto detach(tcp_pcb* pcb) noexcept -> void
    {
        tcp_arg(pcb, nullptr);
        tcp_recv(pcb, nullptr);
        tcp_err(pcb, nullptr);
        tcp_sent(pcb, nullptr);
    }

    // --- lwIP callbacks. They only record what happened; the transport acts on it later. ---

    err_t on_link_recv(void* arg, tcp_pcb* pcb, pbuf* data, err_t error)
    {
        auto* link = static_cast<Link*>(arg);
        if (link == nullptr) {
            if (data != nullptr) {
                pbuf_free(data);
            }
            return ERR_OK;
        }
        if (data == nullptr || error != ERR_OK) {
            // The peer closed the connection (or lwIP reports a receive error).
            if (data != nullptr) {
                pbuf_free(data);
            }
            EDGEIST_TCP_TRACE("closed by the peer: ports %u/%u, error %d\r\n", local_port(pcb), remote_port(pcb), static_cast<int>(error));
            link->failed = true;
            return ERR_OK;
        }
        if (!store(*link, data)) {
            return ERR_MEM; // lwIP keeps the data and offers it again; the window stays closed meanwhile
        }
        pbuf_free(data);
        LWIP_UNUSED_ARG(pcb);
        return ERR_OK;
    }

    void on_link_error(void* arg, err_t error)
    {
        // lwIP has already freed the pcb.
        auto* link = static_cast<Link*>(arg);
        EDGEIST_TCP_TRACE("link error %d (pcb %p freed by lwIP)\r\n", static_cast<int>(error), link != nullptr ? static_cast<void*>(link->pcb) : nullptr);
        if (link != nullptr) {
            link->pcb = nullptr;
            link->failed = true;
        }
        LWIP_UNUSED_ARG(error);
    }

    err_t on_connected(void* arg, tcp_pcb* pcb, err_t error)
    {
        auto* link = static_cast<Link*>(arg);
        if (link != nullptr && error == ERR_OK && link->state == LinkState::Connecting) {
            link->state = LinkState::AwaitHello;
        }
        LWIP_UNUSED_ARG(pcb);
        return ERR_OK;
    }

    err_t on_pending_recv(void* arg, tcp_pcb* pcb, pbuf* data, err_t error)
    {
        auto* pending = static_cast<Pending*>(arg);
        if (pending == nullptr || data == nullptr || error != ERR_OK) {
            if (data != nullptr) {
                pbuf_free(data);
            }
            if (pending != nullptr) {
                pending->failed = true;
            }
            return ERR_OK;
        }
        // A node sends nothing but its hello until it has seen ours.
        if (data->tot_len > pending->hello.size() - pending->received) {
            pbuf_free(data);
            pending->failed = true;
            return ERR_OK;
        }
        const auto length = data->tot_len;
        (void)pbuf_copy_partial(data, pending->hello.data() + pending->received, length, 0);
        pending->received += length;
        tcp_recved(pcb, length);
        pbuf_free(data);
        return ERR_OK;
    }

    void on_pending_error(void* arg, err_t error)
    {
        auto* pending = static_cast<Pending*>(arg);
        EDGEIST_TCP_TRACE("pending error %d\r\n", static_cast<int>(error));
        if (pending != nullptr) {
            pending->pcb = nullptr;
            pending->failed = true;
        }
        LWIP_UNUSED_ARG(error);
    }

} // namespace

// Gives the accept callback access to the pending table.
struct LwipTcpAccess {
    static err_t on_accept(void* arg, tcp_pcb* pcb, err_t error)
    {
        auto* transport = static_cast<LwipTcpTransport*>(arg);
        if (transport == nullptr || pcb == nullptr || error != ERR_OK) {
            return ERR_VAL;
        }
        for (auto& pending : transport->pending_) {
            if (pending.pcb == nullptr && !pending.failed) {
                pending.pcb = pcb;
                pending.received = 0;
                pending.deadline_ms = transport->now() + kHelloTimeoutMs;
                tcp_arg(pcb, &pending);
                tcp_recv(pcb, on_pending_recv);
                tcp_err(pcb, on_pending_error);
                tcp_nagle_disable(pcb);
                EDGEIST_TCP_TRACE("accepted ports %u/%u\r\n", local_port(pcb), remote_port(pcb));
                return ERR_OK;
            }
        }
        EDGEIST_TCP_TRACE("accept refused (pending table full): ports %u/%u\r\n", local_port(pcb), remote_port(pcb));
        tcp_abort(pcb); // more unidentified connections than nodes
        return ERR_ABRT;
    }
};

LwipTcpTransport::~LwipTcpTransport()
{
    close();
}

auto LwipTcpTransport::init(const ClusterConfig& cluster, const LwipTcpHooks& hooks, ByteSpan rx_storage, LwipTcpOptions options) noexcept -> Status
{
    close();
    count_ = 0;
    EDGEIST_RETURN_IF_ERROR(validate_cluster(cluster));
    if (hooks.poll == nullptr || hooks.now_ms == nullptr) {
        return make_status(ErrorCode::InvalidArgument, "lwip_tcp needs a poll hook and a clock");
    }
    if (options.send_timeout_ms == 0U) {
        return make_status(ErrorCode::InvalidArgument, "send timeout must be non-zero");
    }
    const std::size_t peers = cluster.peers.size() - 1U;
    const std::size_t share = peers == 0U ? 0U : rx_storage.size() / peers;
    if (peers > 0U && (rx_storage.data() == nullptr || share < TCP_WND)) {
        return make_status(ErrorCode::BufferTooSmall, "receive storage must hold one TCP window (TCP_WND) per peer");
    }
    std::size_t slot = 0;
    for (std::size_t i = 0; i < cluster.peers.size(); ++i) {
        if (cluster.peers[i].endpoint.port == 0U) {
            return make_status(ErrorCode::InvalidArgument, "every node needs a TCP port");
        }
        endpoints_[i] = cluster.peers[i].endpoint;
        links_[i] = Link {};
        if (i != cluster.self) {
            links_[i].ring = rx_storage.data() + slot * share;
            links_[i].capacity = share;
            ++slot;
        }
    }
    hooks_ = hooks;
    options_ = options;
    self_ = cluster.self;
    count_ = static_cast<NodeIndex>(cluster.peers.size());
    return Status::success();
}

auto LwipTcpTransport::drop(Link& link, bool report) noexcept -> void
{
    if (link.pcb != nullptr) {
        EDGEIST_TCP_TRACE("drop node %u: abort ports %u/%u (state %d)\r\n", static_cast<unsigned>(&link - links_.data()), local_port(link.pcb),
            remote_port(link.pcb), static_cast<int>(link.state));
        detach(link.pcb);
        tcp_abort(link.pcb); // frees the pcb and tells the peer at once
        link.pcb = nullptr;
    }
    link.lost_unreported = report && link.state == LinkState::Up;
    link.state = link.state == LinkState::Up || link.state == LinkState::Lost ? LinkState::Lost : LinkState::Idle;
    link.head = 0;
    link.used = 0;
    link.failed = false;
    link.hello_sent = false;
}

auto LwipTcpTransport::drop_pending(Pending& pending) noexcept -> void
{
    if (pending.pcb != nullptr) {
        EDGEIST_TCP_TRACE("drop pending ports %u/%u (%s)\r\n", local_port(pending.pcb), remote_port(pending.pcb), pending.failed ? "failed" : "timeout or refused");
        detach(pending.pcb);
        tcp_abort(pending.pcb);
    }
    pending = Pending {};
}

auto LwipTcpTransport::close() noexcept -> void
{
    for (NodeIndex node = 0; node < count_; ++node) {
        drop(links_[node], false);
        links_[node].state = LinkState::Idle;
        links_[node].lost_unreported = false;
        links_[node].wait_retry = false;
    }
    for (auto& pending : pending_) {
        drop_pending(pending);
    }
    if (listener_ != nullptr) {
        tcp_arg(listener_, nullptr);
        tcp_accept(listener_, nullptr);
        (void)tcp_close(listener_);
        listener_ = nullptr;
    }
    connecting_ = false;
}

auto LwipTcpTransport::take(Link& link, std::byte* destination, std::size_t count) noexcept -> void
{
    std::size_t left = count;
    while (left > 0U) {
        const std::size_t run = std::min(left, link.capacity - link.head);
        std::memcpy(destination, link.ring + link.head, run);
        destination += run;
        link.head = (link.head + run) % link.capacity;
        link.used -= run;
        left -= run;
    }
    if (link.pcb != nullptr) {
        // Re-open the receive window by what was consumed (tcp_recved takes at most 65535).
        for (std::size_t acked = 0; acked < count;) {
            const auto step = static_cast<u16_t>(std::min<std::size_t>(count - acked, 0xFFFFU));
            tcp_recved(link.pcb, step);
            acked += step;
        }
    }
}

auto LwipTcpTransport::write_all(::tcp_pcb* pcb, const std::byte* data, std::size_t size, bool wait) noexcept -> Status
{
    const std::uint32_t deadline = now() + options_.send_timeout_ms;
    std::size_t done = 0;
    while (done < size) {
        const std::size_t space = tcp_sndbuf(pcb);
        const auto chunk = static_cast<u16_t>(std::min<std::size_t>({ size - done, space, 0xFFFFU }));
        err_t error = ERR_MEM;
        if (chunk > 0U) {
            error = tcp_write(pcb, data + done, chunk, TCP_WRITE_FLAG_COPY);
        }
        if (error == ERR_OK) {
            done += chunk;
            (void)tcp_output(pcb);
            continue;
        }
        if (error != ERR_MEM || !wait) {
            return make_status(ErrorCode::TransportError, "tcp_write failed: the connection is down");
        }
        // Send buffer or segment queue full: let the stack transmit and collect ACKs.
        (void)tcp_output(pcb);
        run_stack();
        if (reached(now(), deadline)) {
            return make_status(ErrorCode::TransportError, "peer does not acknowledge data: send timed out");
        }
    }
    return Status::success();
}

auto LwipTcpTransport::start_outgoing(NodeIndex peer) noexcept -> Status
{
    auto& link = links_[peer];
    link.pcb = tcp_new();
    if (link.pcb == nullptr) {
        return make_status(ErrorCode::TransportError, "lwIP has no free TCP control block (MEMP_NUM_TCP_PCB)");
    }
    tcp_arg(link.pcb, &link);
    tcp_recv(link.pcb, on_link_recv);
    tcp_err(link.pcb, on_link_error);
    tcp_nagle_disable(link.pcb);
    enable_keepalive(link.pcb, options_);
    link.state = LinkState::Connecting;
    link.failed = false;
    link.hello_sent = false;
    const ip_addr_t address = to_ip(endpoints_[peer]);
    if (tcp_connect(link.pcb, &address, endpoints_[peer].port, on_connected) != ERR_OK) {
        drop(link, false);
        return make_status(ErrorCode::TransportError, "tcp_connect failed (no route to the peer?)");
    }
    EDGEIST_TCP_TRACE("connect to node %u from port %u\r\n", static_cast<unsigned>(peer), local_port(link.pcb));
    return Status::success();
}

auto LwipTcpTransport::start_connect() noexcept -> Status
{
    if (count_ == 0U) {
        return make_status(ErrorCode::NotInitialized, "transport has no peer table: call init() first");
    }
    close();
    connect_error_ = Status::success();
    // Listen before connecting, so that higher nodes can already queue up.
    if (self_ + 1U < count_) {
        tcp_pcb* pcb = tcp_new();
        if (pcb == nullptr) {
            return make_status(ErrorCode::TransportError, "lwIP has no free TCP control block (MEMP_NUM_TCP_PCB)");
        }
        if (tcp_bind(pcb, IP_ANY_TYPE, endpoints_[self_].port) != ERR_OK) {
            tcp_abort(pcb);
            return make_status(ErrorCode::TransportError, "cannot bind this node's TCP port");
        }
        listener_ = tcp_listen(pcb);
        if (listener_ == nullptr) {
            tcp_abort(pcb);
            return make_status(ErrorCode::TransportError, "cannot listen (MEMP_NUM_TCP_PCB_LISTEN)");
        }
        tcp_arg(listener_, this);
        tcp_accept(listener_, &LwipTcpAccess::on_accept);
    }
    for (NodeIndex peer = 0; peer < self_; ++peer) {
        const auto status = start_outgoing(peer);
        if (!status.ok()) {
            close();
            return status;
        }
    }
    connecting_ = true;
    return Status::success();
}

auto LwipTcpTransport::connect_step(bool& complete) noexcept -> Status
{
    complete = false;
    if (!connecting_) {
        return make_status(ErrorCode::NotInitialized, "call start_connect() first");
    }
    std::array<std::byte, kHelloBytes> hello {};

    // Outgoing connections: lower node indices.
    for (NodeIndex peer = 0; peer < self_; ++peer) {
        auto& link = links_[peer];
        // The answer is looked at first: a peer that refuses this node sends its hello and
        // then resets the connection, and the reason must not be lost with the connection.
        if (link.state == LinkState::AwaitHello && link.used >= kHelloBytes) {
            take(link, hello.data(), kHelloBytes);
            NodeIndex announced = kNoNode;
            auto status = decode_hello(hello.data(), count_, announced);
            if (status.ok() && announced != peer) {
                status = make_status(ErrorCode::ProtocolError, "the address in the peer table belongs to a different node");
            }
            if (!status.ok()) {
                close();
                return status;
            }
            if (!link.failed) {
                link.state = LinkState::Up;
                EDGEIST_TCP_TRACE("node %u up (outgoing, ports %u/%u)\r\n", static_cast<unsigned>(peer), local_port(link.pcb), remote_port(link.pcb));
            }
        }
        if (link.failed) {
            EDGEIST_TCP_TRACE("node %u: outgoing failed (state %d), again later\r\n", static_cast<unsigned>(peer), static_cast<int>(link.state));
            // Refused or reset: the peer is not listening yet, went away, or restarted after the
            // stream had been up for a moment. Try again a little later. The link goes back to
            // Idle even if it was up: drop() would leave it Lost, and a Lost link was never
            // tried again here (found with five boards: a worker waited forever).
            drop(link, false);
            link.state = LinkState::Idle;
            link.wait_retry = true;
            link.retry_at_ms = now() + options_.retry_interval_ms;
        }
        if (link.state == LinkState::Idle && (!link.wait_retry || reached(now(), link.retry_at_ms))) {
            link.wait_retry = false;
            const auto status = start_outgoing(peer);
            if (!status.ok()) {
                close();
                return status;
            }
        }
        if (link.state == LinkState::AwaitHello && !link.hello_sent) {
            // Connected: introduce this node once, then wait for the answer.
            encode_hello(hello.data(), self_, count_);
            if (!write_all(link.pcb, hello.data(), hello.size(), false).ok()) {
                link.failed = true;
                continue;
            }
            link.hello_sent = true;
        }
    }

    // Incoming connections: identify them by their hello.
    for (auto& pending : pending_) {
        if (pending.pcb == nullptr && !pending.failed) {
            continue;
        }
        if (pending.failed || reached(now(), pending.deadline_ms)) {
            drop_pending(pending);
            continue;
        }
        if (pending.received < kHelloBytes) {
            continue;
        }
        // Answer before judging, so that a peer with another table learns why it is refused.
        encode_hello(hello.data(), self_, count_);
        auto status = write_all(pending.pcb, hello.data(), hello.size(), false);
        NodeIndex announced = kNoNode;
        if (status.ok()) {
            status = decode_hello(pending.hello.data(), count_, announced);
        }
        // A node whose link is still up introduces itself again when it has restarted or lost
        // its stream; this node may not have noticed yet (a board that is reset sends no RST).
        // The new stream replaces the old one below. Refusing it instead kept a restarted node
        // out for good, because the old link never went down on this side.
        if (status.ok() && announced <= self_) {
            status = make_status(ErrorCode::ProtocolError, "unexpected node index in hello (a node that should listen instead)");
        }
        if (!status.ok()) {
            if (status.code == ErrorCode::ProtocolError) {
                connect_error_ = status;
            }
            (void)tcp_output(pending.pcb);
            drop_pending(pending);
            continue;
        }
        auto& link = links_[announced];
        EDGEIST_TCP_TRACE("node %u up (incoming, ports %u/%u)%s\r\n", static_cast<unsigned>(announced), local_port(pending.pcb), remote_port(pending.pcb),
            link.pcb != nullptr ? ", replaces the old stream" : "");
        drop(link, false);
        link.pcb = pending.pcb;
        link.state = LinkState::Up;
        link.lost_unreported = false;
        tcp_arg(link.pcb, &link);
        tcp_recv(link.pcb, on_link_recv);
        tcp_err(link.pcb, on_link_error);
        enable_keepalive(link.pcb, options_);
        pending = Pending {};
    }

    bool all_up = true;
    for (NodeIndex peer = 0; peer < count_; ++peer) {
        all_up = all_up && (peer == self_ || links_[peer].state == LinkState::Up);
    }
    if (all_up) {
        EDGEIST_TCP_TRACE("all %u links up, listener closed\r\n", static_cast<unsigned>(count_ - 1U));
        if (listener_ != nullptr) {
            tcp_arg(listener_, nullptr);
            tcp_accept(listener_, nullptr);
            (void)tcp_close(listener_);
            listener_ = nullptr;
        }
        connecting_ = false;
        complete = true;
    }
    return Status::success();
}

auto LwipTcpTransport::connect(std::uint32_t timeout_ms) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(start_connect());
    const std::uint32_t deadline = now() + timeout_ms;
    for (;;) {
        run_stack();
        bool complete = false;
        EDGEIST_RETURN_IF_ERROR(connect_step(complete));
        if (complete) {
            return Status::success();
        }
        if (timeout_ms != kWaitForever && reached(now(), deadline)) {
            const auto refused = connect_error_;
            close();
            return refused.ok() ? make_status(ErrorCode::Timeout, "not all peers connected in time") : refused;
        }
    }
}

auto LwipTcpTransport::send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    auto& link = links_[peer];
    if (link.failed) {
        drop(link, true);
    }
    if (link.state != LinkState::Up || link.pcb == nullptr) {
        return make_status(ErrorCode::TransportError, "no connection to this peer");
    }
    const auto status = write_all(link.pcb, bytes.data(), bytes.size(), true);
#if defined(EDGEIST_LWIP_TCP_TRACE) && EDGEIST_LWIP_TCP_TRACE
    if (g_traced_frames < 30U) {
        ++g_traced_frames;
        EDGEIST_TCP_TRACE("send %u bytes to node %u on ports %u/%u: %s%s\r\n", static_cast<unsigned>(bytes.size()), static_cast<unsigned>(peer),
            local_port(link.pcb), remote_port(link.pcb), status.ok() ? "ok" : "failed", link.failed ? ", link failed" : "");
    }
#endif
    if (!status.ok() || link.failed) {
        drop(link, true);
        return status.ok() ? make_status(ErrorCode::TransportError, "connection was reset while sending") : status;
    }
    return status;
}

auto LwipTcpTransport::recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    auto& link = links_[peer];
    const std::uint32_t deadline = now() + timeout_ms;
    std::size_t done = 0;
    for (;;) {
        if (link.state == LinkState::Up && link.used > 0U && done < bytes.size()) {
            const auto count = std::min(link.used, bytes.size() - done);
            take(link, bytes.data() + done, count);
            done += count;
        }
        if (done == bytes.size()) {
            return Status::success();
        }
        if (link.failed) {
            drop(link, true);
        }
        if (link.state != LinkState::Up) {
            return make_status(ErrorCode::TransportError, "no connection to this peer");
        }
        if (timeout_ms != kWaitForever && reached(now(), deadline)) {
            return make_status(ErrorCode::Timeout, "peer did not send the expected bytes in time");
        }
        run_stack();
    }
}

auto LwipTcpTransport::poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status
{
    peer = kNoNode;
    if (count_ == 0U) {
        return make_status(ErrorCode::NotInitialized, "transport has no peer table: call init() first");
    }
    const std::uint32_t deadline = now() + timeout_ms;
    for (;;) {
        run_stack();
        for (NodeIndex node = 0; node < count_; ++node) {
            auto& link = links_[node];
            if (link.state == LinkState::Up && link.used > 0U) {
                peer = node;
#if defined(EDGEIST_LWIP_TCP_TRACE) && EDGEIST_LWIP_TCP_TRACE
                if (g_traced_frames < 30U) {
                    ++g_traced_frames;
                    EDGEIST_TCP_TRACE("data from node %u: %u bytes on ports %u/%u\r\n", static_cast<unsigned>(node), static_cast<unsigned>(link.used),
                        local_port(link.pcb), remote_port(link.pcb));
                }
#endif
                return Status::success();
            }
        }
        // Lost streams are reported only when no other peer has data waiting.
        for (NodeIndex node = 0; node < count_; ++node) {
            auto& link = links_[node];
            if (link.failed) {
                drop(link, true);
            }
            if (link.lost_unreported) {
                link.lost_unreported = false;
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
