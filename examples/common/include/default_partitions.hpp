#pragma once

// Default partition table of the examples that split one model across several nodes
// (examples/distributed_host, the NUCLEO-H563ZI firmware): the layers divided evenly,
// with every boundary on a valid partition cut.
//
// In a plain chain every boundary is a valid cut and the result is the even division
// these examples always used: node k starts at layer k * layers / nodes. In a model with
// skip connections a boundary must not lie inside a skip (partition.hpp,
// doc/graph_execution.md section 6); each boundary is then moved to the valid cut closest
// to its even position.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::examples {

// Fills `partitions`, one entry per node, with consecutive layer ranges that cover the
// model. Boundary k (the first layer of node k, k >= 1) is the valid cut closest to
// k * layers / nodes that lies behind boundary k - 1 and leaves a valid cut for every
// node still to come; of two cuts at the same distance the earlier one is taken.
// InvalidArgument when the model has fewer valid cuts than nodes - 1. Uses no heap.
[[nodiscard]] inline auto default_partitions(const ModelInfo& info, Span<PartitionConfig> partitions) noexcept -> Status
{
    const std::size_t layers = info.layers.size();
    const std::size_t nodes = partitions.size();
    if (nodes == 0U || layers == 0U) {
        return make_status(ErrorCode::InvalidArgument, "a partition table needs at least one node and one layer");
    }
    std::size_t available = 0; // valid cuts strictly inside the model
    for (std::size_t boundary = 1; boundary < layers; ++boundary) {
        available += is_valid_partition_cut(info, boundary) ? 1U : 0U;
    }
    if (available + 1U < nodes) {
        return make_status(ErrorCode::InvalidArgument,
            "the model cannot be divided among this many nodes: every node needs at least one layer, and a skip connection cannot be cut");
    }
    std::size_t previous = 0; // first layer of the node before
    std::size_t used = 0; // valid cuts up to and including `previous`
    for (std::size_t node = 1; node < nodes; ++node) {
        const std::size_t even = node * layers / nodes;
        const std::size_t needed_behind = nodes - 1U - node;
        std::size_t best = 0;
        std::size_t best_distance = layers;
        std::size_t best_index = used;
        std::size_t index = used;
        for (std::size_t boundary = previous + 1U; boundary < layers; ++boundary) {
            if (!is_valid_partition_cut(info, boundary)) {
                continue;
            }
            ++index;
            if (available - index < needed_behind) {
                break; // this cut and all later ones leave too few for the remaining nodes
            }
            const std::size_t distance = boundary > even ? boundary - even : even - boundary;
            if (distance < best_distance) {
                best = boundary;
                best_distance = distance;
                best_index = index;
            } else if (boundary > even) {
                break; // further cuts are further away
            }
        }
        partitions[node - 1U] = PartitionConfig { static_cast<std::uint32_t>(previous), static_cast<std::uint32_t>(best) };
        previous = best;
        used = best_index;
    }
    partitions[nodes - 1U] = PartitionConfig { static_cast<std::uint32_t>(previous), static_cast<std::uint32_t>(layers) };
    return Status::success();
}

} // namespace edgeist::examples
