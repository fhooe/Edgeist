#include "edgeist/distributed/peer_table.hpp"

namespace edgeist::distributed {

namespace {

    [[nodiscard]] auto is_space(char c) noexcept -> bool
    {
        return c == ' ' || c == '\t' || c == '\r';
    }

    // Reads a decimal number of at most `max_value`. Returns false if there is no digit or the value is too large.
    [[nodiscard]] auto read_number(ConstSpan<char> text, std::size_t& at, std::uint32_t max_value, std::uint32_t& value) noexcept -> bool
    {
        const auto start = at;
        std::uint32_t result = 0;
        while (at < text.size() && text[at] >= '0' && text[at] <= '9') {
            result = result * 10U + static_cast<std::uint32_t>(text[at] - '0');
            if (result > max_value) {
                return false;
            }
            ++at;
        }
        value = result;
        return at != start;
    }

} // namespace

auto parse_endpoint(ConstSpan<char> text, Endpoint& endpoint) noexcept -> Status
{
    std::size_t at = 0;
    Endpoint parsed;
    for (std::size_t octet = 0; octet < 4U; ++octet) {
        std::uint32_t value = 0;
        if (!read_number(text, at, 255U, value)) {
            return make_status(ErrorCode::InvalidArgument, "peer address must be a.b.c.d:port");
        }
        parsed.ipv4[octet] = static_cast<std::uint8_t>(value);
        const char separator = octet < 3U ? '.' : ':';
        if (at >= text.size() || text[at] != separator) {
            return make_status(ErrorCode::InvalidArgument, "peer address must be a.b.c.d:port");
        }
        ++at;
    }
    std::uint32_t port = 0;
    if (!read_number(text, at, 65535U, port) || port == 0U || at != text.size()) {
        return make_status(ErrorCode::InvalidArgument, "peer port must be 1..65535");
    }
    parsed.port = static_cast<std::uint16_t>(port);
    endpoint = parsed;
    return Status::success();
}

auto parse_peer_table(ConstSpan<char> text, Span<Peer> peers, std::size_t& count) noexcept -> Status
{
    count = 0;
    std::size_t at = 0;
    while (at < text.size()) {
        std::size_t end = at;
        while (end < text.size() && text[end] != '\n') {
            ++end;
        }
        // Strip the comment and surrounding blanks.
        std::size_t stop = at;
        while (stop < end && text[stop] != '#') {
            ++stop;
        }
        while (at < stop && is_space(text[at])) {
            ++at;
        }
        while (stop > at && is_space(text[stop - 1U])) {
            --stop;
        }
        if (at < stop) {
            std::uint32_t index = 0;
            if (!read_number(text, at, kMaxNodes, index) || at >= stop || !is_space(text[at])) {
                return make_status(ErrorCode::InvalidArgument, "peer table line must be: <node index> <a.b.c.d:port>");
            }
            if (index != count) {
                return make_status(ErrorCode::InvalidArgument, "peer table must list node indices 0, 1, 2, ... in order");
            }
            if (count >= peers.size() || count >= kMaxNodes) {
                return make_status(ErrorCode::InvalidArgument, "peer table lists more nodes than supported");
            }
            while (at < stop && is_space(text[at])) {
                ++at;
            }
            Endpoint endpoint;
            EDGEIST_RETURN_IF_ERROR(parse_endpoint(ConstSpan<char>(text.data() + at, stop - at), endpoint));
            peers[count] = Peer { static_cast<NodeIndex>(index), endpoint };
            ++count;
        }
        at = end + 1U;
    }
    if (count == 0U) {
        return make_status(ErrorCode::InvalidArgument, "peer table is empty");
    }
    return Status::success();
}

} // namespace edgeist::distributed
