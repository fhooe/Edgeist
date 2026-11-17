#pragma once

// Text form of the peer table, so that addresses come from a file (or any other
// text source) instead of being compiled in.
//
//   # node  ipv4:port
//   0  192.168.1.10:47000
//   1  192.168.1.11:47000
//   2  192.168.1.12:47000
//
// One node per line, node indices in ascending order starting at 0. '#' starts a
// comment; blank lines are ignored. The same file is given to every node.

#include <cstddef>

#include "edgeist/distributed/transport.hpp"

namespace edgeist::distributed {

// Parses `text` into `peers` and reports the number of nodes in `count`.
// InvalidArgument for a malformed line, an index that is out of order or more than
// peers.size() nodes. Does not allocate.
[[nodiscard]] auto parse_peer_table(ConstSpan<char> text, Span<Peer> peers, std::size_t& count) noexcept -> Status;

// "a.b.c.d:port" -> Endpoint. InvalidArgument if the text is anything else.
[[nodiscard]] auto parse_endpoint(ConstSpan<char> text, Endpoint& endpoint) noexcept -> Status;

} // namespace edgeist::distributed
