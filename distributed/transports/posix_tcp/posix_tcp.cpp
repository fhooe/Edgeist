#include "edgeist/distributed/posix_tcp.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#if __has_include(<poll.h>)
#include <poll.h>
#else
#include <sys/poll.h> // ESP-IDF
#endif

#include <cerrno>
#include <climits>
#include <ctime>

namespace edgeist::distributed {

namespace {

#if defined(MSG_NOSIGNAL)
    constexpr int kSendFlags = MSG_NOSIGNAL; // a closed peer must give EPIPE, not SIGPIPE
#else
    constexpr int kSendFlags = 0;
#endif

    constexpr int kRetryDelayMs = 50;

    [[nodiscard]] auto now_ms() noexcept -> std::uint64_t
    {
        timespec ts {};
        (void)::clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<std::uint64_t>(ts.tv_sec) * 1000U + static_cast<std::uint64_t>(ts.tv_nsec) / 1000000U;
    }

    // Milliseconds until the deadline as a poll(2) timeout: -1 waits forever, 0 only checks.
    [[nodiscard]] auto remaining_ms(std::uint64_t deadline_ms, bool forever) noexcept -> int
    {
        if (forever) {
            return -1;
        }
        const auto now = now_ms();
        if (now >= deadline_ms) {
            return 0;
        }
        const auto left = deadline_ms - now;
        return left > static_cast<std::uint64_t>(INT_MAX) ? INT_MAX : static_cast<int>(left);
    }

    // Waits for `events` on one socket. Success with the returned events, Timeout, or TransportError.
    [[nodiscard]] auto wait_socket(int fd, short events, int timeout_ms, short& revents) noexcept -> Status
    {
        for (;;) {
            pollfd entry { fd, events, 0 };
            const int ready = ::poll(&entry, 1, timeout_ms);
            if (ready > 0) {
                revents = entry.revents;
                return Status::success();
            }
            if (ready == 0) {
                return make_status(ErrorCode::Timeout, "socket did not become ready in time");
            }
            if (errno != EINTR) {
                return make_status(ErrorCode::TransportError, "poll() failed");
            }
        }
    }

    // Pause before the next connection attempt. (poll() with no sockets is no portable sleep:
    // ESP-IDF builds poll() on select().)
    auto sleep_ms(int milliseconds) noexcept -> void
    {
        (void)::usleep(static_cast<useconds_t>(milliseconds) * 1000U);
    }

    // Keepalive times of the stack are whole seconds.
    [[nodiscard]] auto whole_seconds(std::uint32_t milliseconds) noexcept -> int
    {
        return static_cast<int>((milliseconds + 999U) / 1000U);
    }

    auto configure_stream(int fd, const PosixTcpOptions& options) noexcept -> void
    {
        const int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) {
            (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
        const int one = 1;
        // Frames are small request/reply messages: do not wait to coalesce them.
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
        (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        if (options.keepalive_idle_ms == 0U) {
            return;
        }
        // Keepalive (PosixTcpOptions): a stack that cannot set one of the times keeps its default.
        (void)::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
        const int idle = whole_seconds(options.keepalive_idle_ms);
        const int interval = whole_seconds(options.keepalive_interval_ms);
        const int count = static_cast<int>(options.keepalive_count);
#if defined(TCP_KEEPIDLE) // Linux, lwIP
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#elif defined(TCP_KEEPALIVE) // macOS: the idle time, in seconds
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#endif
#if defined(TCP_KEEPINTVL)
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &interval, sizeof(interval));
#endif
#if defined(TCP_KEEPCNT)
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &count, sizeof(count));
#endif
        (void)idle;
        (void)interval;
        (void)count;
    }

    [[nodiscard]] auto to_sockaddr(const Endpoint& endpoint) noexcept -> sockaddr_in
    {
        sockaddr_in address {};
        address.sin_family = AF_INET;
        address.sin_port = htons(endpoint.port);
        const std::uint32_t host_order = (static_cast<std::uint32_t>(endpoint.ipv4[0]) << 24U) | (static_cast<std::uint32_t>(endpoint.ipv4[1]) << 16U)
            | (static_cast<std::uint32_t>(endpoint.ipv4[2]) << 8U) | static_cast<std::uint32_t>(endpoint.ipv4[3]);
        address.sin_addr.s_addr = htonl(host_order);
        return address;
    }

} // namespace

PosixTcpTransport::PosixTcpTransport() noexcept
{
    sockets_.fill(-1);
}

PosixTcpTransport::~PosixTcpTransport()
{
    close();
}

auto PosixTcpTransport::init(const ClusterConfig& cluster, PosixTcpOptions options) noexcept -> Status
{
    close();
    count_ = 0;
    EDGEIST_RETURN_IF_ERROR(validate_cluster(cluster));
    if (options.send_timeout_ms == 0U) {
        return make_status(ErrorCode::InvalidArgument, "send timeout must be non-zero");
    }
    if (options.keepalive_idle_ms != 0U && (options.keepalive_interval_ms == 0U || options.keepalive_count == 0U)) {
        return make_status(ErrorCode::InvalidArgument, "keepalive needs an interval and a probe count");
    }
    for (std::size_t i = 0; i < cluster.peers.size(); ++i) {
        if (cluster.peers[i].endpoint.port == 0U) {
            return make_status(ErrorCode::InvalidArgument, "every node needs a TCP port");
        }
        endpoints_[i] = cluster.peers[i].endpoint;
    }
    options_ = options;
    self_ = cluster.self;
    count_ = static_cast<NodeIndex>(cluster.peers.size());
    return Status::success();
}

auto PosixTcpTransport::close() noexcept -> void
{
    for (auto& fd : sockets_) {
        if (fd >= 0) {
            (void)::close(fd);
            fd = -1;
        }
    }
    lost_.fill(false);
    if (listener_ >= 0) {
        (void)::close(listener_);
        listener_ = -1;
    }
}

auto PosixTcpTransport::mark_lost(NodeIndex peer) noexcept -> void
{
    if (sockets_[peer] >= 0) {
        (void)::close(sockets_[peer]);
        sockets_[peer] = -1;
        lost_[peer] = true;
    }
}

auto PosixTcpTransport::open_listener() noexcept -> Status
{
    listener_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener_ < 0) {
        return make_status(ErrorCode::TransportError, "cannot create the listening socket");
    }
    const int one = 1;
    (void)::setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    const auto address = to_sockaddr(endpoints_[self_]);
    if (::bind(listener_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
        return make_status(ErrorCode::TransportError, "cannot bind this node's address (wrong address or port in use)");
    }
    if (::listen(listener_, kMaxNodes) != 0) {
        return make_status(ErrorCode::TransportError, "cannot listen on this node's port");
    }
    const int flags = ::fcntl(listener_, F_GETFL, 0);
    if (flags >= 0) {
        (void)::fcntl(listener_, F_SETFL, flags | O_NONBLOCK);
    }
    return Status::success();
}

auto PosixTcpTransport::send_all(int fd, const std::byte* data, std::size_t size, std::uint32_t timeout_ms) noexcept -> Status
{
    const auto deadline = now_ms() + timeout_ms;
    std::size_t done = 0;
    while (done < size) {
        const auto sent = ::send(fd, data + done, size - done, kSendFlags);
        if (sent > 0) {
            done += static_cast<std::size_t>(sent);
            continue;
        }
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            short revents = 0;
            const auto status = wait_socket(fd, POLLOUT, remaining_ms(deadline, false), revents);
            if (status.code == ErrorCode::Timeout) {
                return make_status(ErrorCode::TransportError, "peer does not read: send timed out");
            }
            EDGEIST_RETURN_IF_ERROR(status);
            continue;
        }
        return make_status(ErrorCode::TransportError, "send failed: the connection is down");
    }
    return Status::success();
}

auto PosixTcpTransport::recv_all(int fd, std::byte* data, std::size_t size, std::uint64_t deadline_ms, bool forever) noexcept -> Status
{
    std::size_t done = 0;
    while (done < size) {
        const auto received = ::recv(fd, data + done, size - done, 0);
        if (received > 0) {
            done += static_cast<std::size_t>(received);
            continue;
        }
        if (received == 0) {
            return make_status(ErrorCode::TransportError, "peer closed the connection");
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            return make_status(ErrorCode::TransportError, "receive failed: the connection is down");
        }
        short revents = 0;
        const auto status = wait_socket(fd, POLLIN, remaining_ms(deadline_ms, forever), revents);
        if (status.code == ErrorCode::Timeout) {
            return make_status(ErrorCode::Timeout, "peer did not send the expected bytes in time");
        }
        EDGEIST_RETURN_IF_ERROR(status);
    }
    return Status::success();
}

auto PosixTcpTransport::connect_to(NodeIndex peer, std::uint64_t deadline_ms, bool forever) noexcept -> Status
{
    const auto address = to_sockaddr(endpoints_[peer]);
    for (;;) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            return make_status(ErrorCode::TransportError, "cannot create a socket");
        }
        configure_stream(fd, options_);
        bool up = ::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0;
        if (!up && (errno == EINPROGRESS || errno == EINTR)) {
            short revents = 0;
            if (wait_socket(fd, POLLOUT, remaining_ms(deadline_ms, forever), revents).ok()) {
                int error = 0;
                socklen_t length = sizeof(error);
                up = ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) == 0 && error == 0;
            }
        }
        if (up) {
            // Identify this node, then check who answered.
            std::array<std::byte, kHelloBytes> hello {};
            encode_hello(hello.data(), self_, count_);
            auto status = send_all(fd, hello.data(), hello.size(), options_.send_timeout_ms);
            if (status.ok()) {
                status = recv_all(fd, hello.data(), hello.size(), deadline_ms, forever);
            }
            NodeIndex announced = kNoNode;
            if (status.ok()) {
                status = decode_hello(hello.data(), count_, announced);
            }
            if (status.ok() && announced != peer) {
                status = make_status(ErrorCode::ProtocolError, "the address in the peer table belongs to a different node");
            }
            if (status.ok()) {
                sockets_[peer] = fd;
                return status;
            }
            (void)::close(fd);
            if (status.code == ErrorCode::ProtocolError || status.code == ErrorCode::Timeout) {
                return status;
            }
            // The listener went away between accept and hello (a restarting peer): try again.
        } else {
            (void)::close(fd);
        }
        if (remaining_ms(deadline_ms, forever) == 0) {
            return make_status(ErrorCode::Timeout, "a peer with a lower node index is not reachable");
        }
        sleep_ms(kRetryDelayMs); // the peer is probably not listening yet
    }
}

auto PosixTcpTransport::accept_peers(std::uint64_t deadline_ms, bool forever) noexcept -> Status
{
    Status rejected = Status::success(); // why the last incoming connection was turned away
    for (;;) {
        bool complete = true;
        for (NodeIndex peer = static_cast<NodeIndex>(self_ + 1U); peer < count_; ++peer) {
            complete = complete && sockets_[peer] >= 0;
        }
        if (complete) {
            return Status::success();
        }
        short revents = 0;
        const auto waited = wait_socket(listener_, POLLIN, remaining_ms(deadline_ms, forever), revents);
        if (waited.code == ErrorCode::Timeout) {
            return rejected.ok() ? make_status(ErrorCode::Timeout, "a peer with a higher node index did not connect") : rejected;
        }
        EDGEIST_RETURN_IF_ERROR(waited);
        const int fd = ::accept(listener_, nullptr, nullptr);
        if (fd < 0) {
            continue; // the connection was reset before it was accepted
        }
        configure_stream(fd, options_);
        std::array<std::byte, kHelloBytes> hello {};
        // A connection that does not introduce itself within a second is not one of ours.
        const auto hello_deadline = now_ms() + 1000U;
        auto status = recv_all(fd, hello.data(), hello.size(), forever || hello_deadline < deadline_ms ? hello_deadline : deadline_ms, false);
        NodeIndex announced = kNoNode;
        if (status.ok()) {
            // Answer before judging, so that a peer with another table learns why it is refused.
            std::array<std::byte, kHelloBytes> answer {};
            encode_hello(answer.data(), self_, count_);
            status = send_all(fd, answer.data(), answer.size(), options_.send_timeout_ms);
        }
        if (status.ok()) {
            status = decode_hello(hello.data(), count_, announced);
        }
        if (status.ok() && announced <= self_) {
            status = make_status(ErrorCode::ProtocolError, "unexpected node index in hello (a node that should listen instead)");
        }
        if (status.ok() && sockets_[announced] >= 0) {
            // The node introduces itself again although its stream is still up here: it restarted
            // (a board that is reset sends no RST). The new stream replaces the old one, as in
            // lwip_tcp; refusing it as a duplicate kept the node out of the cluster for good.
            (void)::close(sockets_[announced]);
            sockets_[announced] = -1;
        }
        if (status.ok()) {
            sockets_[announced] = fd;
        } else {
            (void)::close(fd);
            rejected = status.code == ErrorCode::ProtocolError ? status : rejected;
        }
    }
}

auto PosixTcpTransport::connect(std::uint32_t timeout_ms) noexcept -> Status
{
    if (count_ == 0U) {
        return make_status(ErrorCode::NotInitialized, "transport has no peer table: call init() first");
    }
    close();
    const bool forever = timeout_ms == kWaitForever;
    const auto deadline = now_ms() + timeout_ms;
    Status status = Status::success();
    // Listen before connecting, so that higher nodes can already queue up.
    if (self_ + 1U < count_) {
        status = open_listener();
    }
    for (NodeIndex peer = 0; status.ok() && peer < self_; ++peer) {
        status = connect_to(peer, deadline, forever);
    }
    if (status.ok() && listener_ >= 0) {
        status = accept_peers(deadline, forever);
    }
    if (listener_ >= 0) {
        (void)::close(listener_);
        listener_ = -1;
    }
    if (!status.ok()) {
        close();
    }
    return status;
}

auto PosixTcpTransport::send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    if (sockets_[peer] < 0) {
        return make_status(ErrorCode::TransportError, "no connection to this peer");
    }
    const auto status = send_all(sockets_[peer], bytes.data(), bytes.size(), options_.send_timeout_ms);
    if (!status.ok()) {
        mark_lost(peer);
    }
    return status;
}

auto PosixTcpTransport::recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    if (peer >= count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "not a peer of this node");
    }
    if (sockets_[peer] < 0) {
        return make_status(ErrorCode::TransportError, "no connection to this peer");
    }
    const auto status = recv_all(sockets_[peer], bytes.data(), bytes.size(), now_ms() + timeout_ms, timeout_ms == kWaitForever);
    if (status.code == ErrorCode::TransportError) {
        mark_lost(peer);
    }
    return status;
}

auto PosixTcpTransport::poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status
{
    peer = kNoNode;
    if (count_ == 0U) {
        return make_status(ErrorCode::NotInitialized, "transport has no peer table: call init() first");
    }
    const bool forever = timeout_ms == kWaitForever;
    const auto deadline = now_ms() + timeout_ms;
    for (;;) {
        std::array<pollfd, kMaxNodes> entries {};
        std::array<NodeIndex, kMaxNodes> owners {};
        nfds_t used = 0;
        for (NodeIndex node = 0; node < count_; ++node) {
            if (sockets_[node] >= 0) {
                entries[used] = pollfd { sockets_[node], POLLIN, 0 };
                owners[used] = node;
                ++used;
            }
        }
        // Lost streams are reported only when no other peer has data waiting.
        bool lost_pending = false;
        for (NodeIndex node = 0; node < count_; ++node) {
            lost_pending = lost_pending || lost_[node];
        }
        const int ready = ::poll(entries.data(), used, lost_pending ? 0 : remaining_ms(deadline, forever));
        if (ready < 0 && errno != EINTR) {
            return make_status(ErrorCode::TransportError, "poll() failed");
        }
        for (nfds_t i = 0; ready > 0 && i < used; ++i) {
            if (entries[i].revents == 0) {
                continue;
            }
            std::byte probe {};
            const auto peeked = ::recv(entries[i].fd, &probe, 1, MSG_PEEK);
            if (peeked > 0) {
                if (peer == kNoNode) {
                    peer = owners[i];
                }
            } else if (peeked == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                mark_lost(owners[i]);
            }
        }
        if (peer != kNoNode) {
            return Status::success();
        }
        for (NodeIndex node = 0; node < count_; ++node) {
            if (lost_[node]) {
                lost_[node] = false;
                peer = node;
                return make_status(ErrorCode::TransportError, "connection to a peer was lost");
            }
        }
        if (ready == 0 && remaining_ms(deadline, forever) == 0) {
            return make_status(ErrorCode::Timeout, "no peer sent anything");
        }
    }
}

} // namespace edgeist::distributed
