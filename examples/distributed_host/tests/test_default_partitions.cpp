// The default partition table of the distributed examples (examples/common/include/
// default_partitions.hpp): an even division of the layers for a chain, as before, and
// boundaries moved to valid cuts for a model with skip connections.

#include "test_support.hpp"

#include "default_partitions.hpp"

#include <vector>

namespace {

using edgeist::ErrorCode;
using edgeist::PartitionConfig;
using edgeist::Span;
using edgeist::examples::default_partitions;
using namespace testsupport;

auto info_of(const BuiltModel& built) -> edgeist::ModelInfo
{
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    return info;
}

// First layer of every node, or an empty vector when the table cannot be built.
auto starts(const edgeist::ModelInfo& info, std::size_t nodes) -> std::vector<std::uint32_t>
{
    std::vector<PartitionConfig> table(nodes);
    if (!default_partitions(info, Span<PartitionConfig>(table)).ok()) {
        return {};
    }
    std::vector<std::uint32_t> first;
    for (std::size_t node = 0; node < nodes; ++node) {
        first.push_back(table[node].first_layer);
        // Consecutive ranges that cover the model, each of them accepted by the runtime.
        EXPECT_EQ(table[node].last_layer, node + 1U < nodes ? table[node + 1U].first_layer : info.layers.size());
        edgeist::PartitionRange range;
        EXPECT_OK(edgeist::resolve_partition(info, table[node], range));
    }
    return first;
}

// Two residual blocks of Linear layers in a row ("res_double" of doc/graph_execution.md):
// the valid cuts are 1, 4, 7 and 8.
auto residual_blocks() -> BuiltModel
{
    return build_model({ linear(4, 8), linear(8, 8), linear(8, 8), add(8, 0, 2), linear(8, 8), linear(8, 8), add(8, 5, 3), linear(8, 3), softmax(3) });
}

// A skip from layer 1 to the Add in layer 7: the valid cuts are 1, 2 and 8.
auto long_skip() -> BuiltModel
{
    return build_model({ linear(4, 8), relu(8), linear(8, 8), relu(8), linear(8, 8), relu(8), linear(8, 8), add(8, 6, 1), linear(8, 3) });
}

void test_a_chain_is_divided_evenly_as_before()
{
    for (const std::size_t layers : { 1U, 2U, 3U, 4U, 5U, 7U, 12U }) {
        std::vector<LayerSpec> specs;
        for (std::size_t i = 0; i < layers; ++i) {
            specs.push_back(i % 2U == 0U ? linear(6, 6) : relu(6));
        }
        const auto info = info_of(build_model(specs));
        for (std::size_t nodes = 1; nodes <= 8U; ++nodes) {
            const auto first = starts(info, nodes);
            if (nodes > layers) {
                EXPECT_TRUE(first.empty()); // a node would be left without a layer
                continue;
            }
            EXPECT_EQ(first.size(), nodes);
            for (std::size_t node = 0; node < first.size(); ++node) {
                EXPECT_EQ(first[node], node * layers / nodes); // what the examples computed before
            }
        }
    }
}

void test_boundaries_move_to_valid_cuts()
{
    const auto info = info_of(residual_blocks());
    std::vector<std::uint32_t> cuts(info.layers.size());
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts), count));
    cuts.resize(count);
    EXPECT_TRUE((cuts == std::vector<std::uint32_t> { 1, 4, 7, 8 }));

    // The plain even division of 9 layers among 3 nodes, {0, 3, 6}, cuts both blocks.
    edgeist::PartitionRange range;
    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 0, 3 }, range), ErrorCode::InvalidArgument);
    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 3, 6 }, range), ErrorCode::InvalidArgument);

    EXPECT_TRUE((starts(info, 1) == std::vector<std::uint32_t> { 0 }));
    EXPECT_TRUE((starts(info, 2) == std::vector<std::uint32_t> { 0, 4 })); // 9 / 2 = 4 is a valid cut
    EXPECT_TRUE((starts(info, 3) == std::vector<std::uint32_t> { 0, 4, 7 })); // 3 -> 4, 6 -> 7
    EXPECT_TRUE((starts(info, 4) == std::vector<std::uint32_t> { 0, 1, 4, 7 })); // 2 -> 1, 4, 6 -> 7
    EXPECT_TRUE((starts(info, 5) == std::vector<std::uint32_t> { 0, 1, 4, 7, 8 })); // every cut is needed
    EXPECT_TRUE(starts(info, 6).empty()); // four cuts make five partitions at most

    std::vector<PartitionConfig> table(6);
    EXPECT_CODE(default_partitions(info, Span<PartitionConfig>(table)), ErrorCode::InvalidArgument);
    EXPECT_CODE(default_partitions(info, Span<PartitionConfig>()), ErrorCode::InvalidArgument);
}

void test_cuts_are_left_for_the_nodes_behind()
{
    const auto info = info_of(long_skip());
    std::vector<std::uint32_t> cuts(info.layers.size());
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts), count));
    cuts.resize(count);
    EXPECT_TRUE((cuts == std::vector<std::uint32_t> { 1, 2, 8 }));

    EXPECT_TRUE((starts(info, 2) == std::vector<std::uint32_t> { 0, 2 })); // 4 lies between 2 and 8; 2 is closer
    EXPECT_TRUE((starts(info, 3) == std::vector<std::uint32_t> { 0, 2, 8 })); // 3 -> 2, 6 -> 8
    // Four nodes need all three cuts: the first boundary takes 1 although 2 is the even position.
    EXPECT_TRUE((starts(info, 4) == std::vector<std::uint32_t> { 0, 1, 2, 8 }));
    EXPECT_TRUE(starts(info, 5).empty());
}

} // namespace

int main()
{
    RUN_TEST(test_a_chain_is_divided_evenly_as_before);
    RUN_TEST(test_boundaries_move_to_valid_cuts);
    RUN_TEST(test_cuts_are_left_for_the_nodes_behind);
    return testsupport::finish("default partitions");
}
