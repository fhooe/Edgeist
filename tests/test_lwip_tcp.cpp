// F4: the lwIP raw-API transport, run on the host against the real lwIP TCP stack over
// its loopback interface. Everything is single-threaded, as on a bare-metal target:
// while one node waits, its poll hook runs the stack and lets the other nodes work.
#include "test_support.hpp"

#include "edgeist/distributed/lwip_tcp.hpp"
#include "edgeist/distributed/node.hpp"

#include "lwip/init.h"
#include "lwip/netif.h"
#include "lwip/opt.h"
#include "lwip/timeouts.h"

#include <chrono>
#include <functional>
#include <initializer_list>
#include <memory>

extern "C" u32_t sys_now(void)
{
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<u32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
}

namespace {

using namespace testsupport;
using namespace edgeist::distributed;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::ErrorCode;
using edgeist::Span;

// What the other nodes do while one node waits. Empty: nothing.
std::function<void()> g_background;
int g_background_depth = 0;

void stack_poll(void*)
{
    netif_poll_all(); // deliver packets queued on the loopback interface
    sys_check_timeouts(); // TCP timers
    if (g_background && g_background_depth < 8) {
        ++g_background_depth;
        g_background();
        --g_background_depth;
    }
}

std::uint32_t clock_ms(void*)
{
    return sys_now();
}

std::uint16_t g_next_port = 47500;

struct Mesh {
    std::vector<Peer> peers;
    std::vector<std::vector<std::byte>> storage;
    std::vector<std::unique_ptr<LwipTcpTransport>> nodes;

    explicit Mesh(std::size_t count)
    {
        for (std::size_t i = 0; i < count; ++i) {
            peers.push_back(Peer { static_cast<NodeIndex>(i), Endpoint { { 127, 0, 0, 1 }, g_next_port++ } });
        }
        for (std::size_t i = 0; i < count; ++i) {
            storage.emplace_back((count - 1U) * TCP_WND);
            nodes.push_back(std::make_unique<LwipTcpTransport>());
            EXPECT_OK(nodes.back()->init(ClusterConfig { static_cast<NodeIndex>(i), ConstSpan<Peer>(peers.data(), peers.size()) },
                LwipTcpHooks { stack_poll, clock_ms, nullptr }, ByteSpan(storage.back().data(), storage.back().size())));
        }
    }

    // All nodes are brought up from one loop, highest index first so that it has to retry.
    auto connect_all(std::uint32_t timeout_ms = 5000) -> edgeist::Status
    {
        for (std::size_t i = nodes.size(); i-- > 0;) {
            EDGEIST_RETURN_IF_ERROR(nodes[i]->start_connect());
        }
        const auto deadline = sys_now() + timeout_ms;
        for (;;) {
            stack_poll(nullptr);
            bool all = true;
            for (auto& node : nodes) {
                bool complete = false;
                const auto status = node->connect_step(complete);
                if (status.code == ErrorCode::NotInitialized) {
                    continue; // this node finished in an earlier round
                }
                EDGEIST_RETURN_IF_ERROR(status);
                all = all && complete;
            }
            if (all) {
                return edgeist::Status::success();
            }
            if (static_cast<std::int32_t>(sys_now() - deadline) >= 0) {
                return edgeist::make_status(ErrorCode::Timeout, "mesh did not come up");
            }
        }
    }
};

void test_streams_between_three_nodes()
{
    g_background = nullptr;
    Mesh mesh(3);
    auto& a = *mesh.nodes[0];
    auto& b = *mesh.nodes[1];
    auto& c = *mesh.nodes[2];
    const std::array<std::byte, 4> hello { std::byte { 1 }, std::byte { 2 }, std::byte { 3 }, std::byte { 4 } };
    std::array<std::byte, 4> four {};
    NodeIndex peer = kNoNode;
    EXPECT_CODE(a.send(1, ConstByteSpan(hello)), ErrorCode::TransportError); // not connected yet
    EXPECT_OK(mesh.connect_all());

    for (NodeIndex from = 0; from < 3; ++from) {
        for (NodeIndex to = 0; to < 3; ++to) {
            if (from == to) {
                continue;
            }
            const std::array<std::byte, 3> out { std::byte { from }, std::byte { to }, std::byte { 0x5A } };
            std::array<std::byte, 3> in {};
            EXPECT_OK(mesh.nodes[from]->send(to, ConstByteSpan(out)));
            EXPECT_OK(mesh.nodes[to]->poll_any(1000, peer));
            EXPECT_EQ(peer, from);
            EXPECT_EQ(mesh.nodes[to]->available(from), 3U);
            EXPECT_OK(mesh.nodes[to]->recv(from, ByteSpan(in), 1000));
            EXPECT_TRUE(in == out);
        }
    }

    EXPECT_CODE(b.poll_any(20, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.poll_any(0, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.recv(0, ByteSpan(four), 20), ErrorCode::Timeout);
    EXPECT_CODE(a.send(0, ConstByteSpan(four)), ErrorCode::InvalidArgument);
    EXPECT_CODE(a.recv(7, ByteSpan(four), 0), ErrorCode::InvalidArgument);

    // Broadcast, and bytes written in pieces arriving as one ordered stream.
    EXPECT_OK(a.broadcast(ConstByteSpan(hello)));
    EXPECT_OK(a.send(1, ConstByteSpan(hello.data(), 2)));
    EXPECT_OK(a.send(1, ConstByteSpan(hello.data() + 2, 2)));
    std::array<std::byte, 8> eight {};
    EXPECT_OK(b.recv(0, ByteSpan(eight), 1000));
    EXPECT_TRUE(std::equal(hello.begin(), hello.end(), eight.begin()) && std::equal(hello.begin(), hello.end(), eight.begin() + 4));
    EXPECT_OK(c.recv(0, ByteSpan(four), 1000));
    EXPECT_TRUE(four == hello);

    // A message many times larger than the send buffer, the receive window and the receive
    // storage: the sender has to wait for the receiver, which drains from the poll hook.
    std::vector<std::byte> big(200U * 1024U);
    for (std::size_t i = 0; i < big.size(); ++i) {
        big[i] = static_cast<std::byte>((i * 31U + (i >> 8U)) & 0xFFU);
    }
    std::vector<std::byte> received(big.size());
    std::size_t got = 0;
    g_background = [&] {
        const auto ready = std::min(b.available(2), received.size() - got);
        if (ready > 0U) {
            EXPECT_OK(b.recv(2, ByteSpan(received.data() + got, ready), 0));
            got += ready;
        }
    };
    EXPECT_OK(c.send(1, ConstByteSpan(big.data(), big.size())));
    const auto deadline = sys_now() + 5000U;
    while (got < big.size() && static_cast<std::int32_t>(sys_now() - deadline) < 0) {
        stack_poll(nullptr);
    }
    g_background = nullptr;
    EXPECT_EQ(got, big.size());
    EXPECT_TRUE(received == big);

    // The same without a reader: send() gives up after the send timeout and the stream is down.
    Mesh slow(2);
    EXPECT_OK(slow.nodes[1]->init(ClusterConfig { 1, ConstSpan<Peer>(slow.peers.data(), slow.peers.size()) }, LwipTcpHooks { stack_poll, clock_ms, nullptr },
        ByteSpan(slow.storage[1].data(), slow.storage[1].size()), LwipTcpOptions { 300, 50 }));
    EXPECT_OK(slow.connect_all());
    EXPECT_CODE(slow.nodes[1]->send(0, ConstByteSpan(big.data(), big.size())), ErrorCode::TransportError);
    EXPECT_TRUE(!slow.nodes[1]->connected(0));

    // Node 2 goes away. Its peers are told once, with its index; other streams keep working.
    EXPECT_OK(a.send(1, ConstByteSpan(hello)));
    c.close();
    EXPECT_OK(b.poll_any(1000, peer)); // data from node 0 comes before the loss
    EXPECT_EQ(peer, 0U);
    EXPECT_OK(b.recv(0, ByteSpan(four), 1000));
    EXPECT_CODE(b.poll_any(1000, peer), ErrorCode::TransportError);
    EXPECT_EQ(peer, 2U);
    EXPECT_CODE(b.poll_any(20, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.send(2, ConstByteSpan(hello)), ErrorCode::TransportError);
    EXPECT_CODE(b.recv(2, ByteSpan(four), 20), ErrorCode::TransportError);
    EXPECT_TRUE(!b.connected(2));
    EXPECT_CODE(a.recv(2, ByteSpan(four), 1000), ErrorCode::TransportError);
    EXPECT_CODE(a.poll_any(100, peer), ErrorCode::TransportError);
    EXPECT_EQ(peer, 2U);
    EXPECT_OK(b.send(0, ConstByteSpan(hello)));
    EXPECT_OK(a.recv(1, ByteSpan(four), 1000));

    // After close() + connect on all nodes the mesh is back.
    EXPECT_OK(mesh.connect_all());
    EXPECT_OK(c.send(0, ConstByteSpan(hello)));
    EXPECT_OK(a.recv(2, ByteSpan(four), 1000));
    EXPECT_TRUE(four == hello);
}

void test_connect_failures()
{
    g_background = nullptr;
    NodeIndex peer = kNoNode;
    LwipTcpTransport unconfigured;
    EXPECT_CODE(unconfigured.connect(10), ErrorCode::NotInitialized);
    EXPECT_CODE(unconfigured.poll_any(0, peer), ErrorCode::NotInitialized);

    Mesh pair(2);
    std::vector<std::byte> storage(TCP_WND);
    const ClusterConfig cluster0 { 0, ConstSpan<Peer>(pair.peers.data(), pair.peers.size()) };
    LwipTcpTransport node;
    EXPECT_CODE(node.init(cluster0, LwipTcpHooks {}, ByteSpan(storage.data(), storage.size())), ErrorCode::InvalidArgument); // no hooks
    EXPECT_CODE(node.init(cluster0, LwipTcpHooks { stack_poll, clock_ms, nullptr }, ByteSpan(storage.data(), 100)), ErrorCode::BufferTooSmall);
    EXPECT_CODE(node.init(ClusterConfig { 2, ConstSpan<Peer>(pair.peers.data(), pair.peers.size()) }, LwipTcpHooks { stack_poll, clock_ms, nullptr },
                    ByteSpan(storage.data(), storage.size())),
        ErrorCode::InvalidArgument);

    // The other node never starts: the listener times out, the connecting node keeps retrying until its timeout.
    EXPECT_CODE(pair.nodes[0]->connect(150), ErrorCode::Timeout);
    EXPECT_CODE(pair.nodes[1]->connect(400), ErrorCode::Timeout);

    // A one-node cluster needs no connection and no receive storage.
    LwipTcpTransport single;
    EXPECT_OK(single.init(ClusterConfig { 0, ConstSpan<Peer>(pair.peers.data(), 1) }, LwipTcpHooks { stack_poll, clock_ms, nullptr }, ByteSpan()));
    EXPECT_OK(single.connect(10));
    EXPECT_CODE(single.poll_any(10, peer), ErrorCode::Timeout);

    // Two nodes with different ideas of the cluster size refuse each other.
    Mesh three(3);
    LwipTcpTransport small;
    LwipTcpTransport large;
    std::vector<std::byte> storage_small(TCP_WND);
    std::vector<std::byte> storage_large(2U * TCP_WND);
    EXPECT_OK(small.init(ClusterConfig { 0, ConstSpan<Peer>(three.peers.data(), 2) }, LwipTcpHooks { stack_poll, clock_ms, nullptr },
        ByteSpan(storage_small.data(), storage_small.size())));
    EXPECT_OK(large.init(ClusterConfig { 1, ConstSpan<Peer>(three.peers.data(), 3) }, LwipTcpHooks { stack_poll, clock_ms, nullptr },
        ByteSpan(storage_large.data(), storage_large.size())));
    EXPECT_OK(small.start_connect());
    edgeist::Status small_status = edgeist::Status::success();
    g_background = [&] {
        bool complete = false;
        const auto status = small.connect_step(complete);
        if (!status.ok() && status.code != ErrorCode::NotInitialized) {
            small_status = status;
        }
    };
    EXPECT_CODE(large.connect(1000), ErrorCode::ProtocolError); // sees node 0's hello with another node count
    g_background = nullptr;
    EXPECT_OK(small_status); // node 0 turns the stranger away and keeps listening
    EXPECT_TRUE(!small.connected(1));
    small.close();
}

// Runs connect_step() on the given nodes until all of them are connected or the time is up.
auto step_until_connected(Mesh& mesh, std::initializer_list<std::size_t> indices, std::uint32_t timeout_ms) -> edgeist::Status
{
    std::vector<bool> done(mesh.nodes.size(), false);
    const auto deadline = sys_now() + timeout_ms;
    for (;;) {
        stack_poll(nullptr);
        bool all = true;
        for (const auto index : indices) {
            if (done[index]) {
                continue;
            }
            bool complete = false;
            EDGEIST_RETURN_IF_ERROR(mesh.nodes[index]->connect_step(complete));
            done[index] = complete;
            all = all && complete;
        }
        if (all) {
            return edgeist::Status::success();
        }
        if (static_cast<std::int32_t>(sys_now() - deadline) >= 0) {
            return edgeist::make_status(ErrorCode::Timeout, "nodes did not connect");
        }
    }
}

// A node restarts while the others are still connecting (found with five boards, where the
// coordinator then stopped with "session handshake failed: Timeout"):
//   1. the node that listens still has the old stream up and must take the new one instead of
//      refusing it as a duplicate;
//   2. the node that connects had its stream up once, then lost it, and must try again.
void test_restart_during_connect()
{
    g_background = nullptr;
    const auto restart = [](Mesh& mesh, std::size_t index) {
        mesh.nodes[index] = std::make_unique<LwipTcpTransport>(); // the destructor aborts the old streams
        EXPECT_OK(mesh.nodes[index]->init(ClusterConfig { static_cast<NodeIndex>(index), ConstSpan<Peer>(mesh.peers.data(), mesh.peers.size()) },
            LwipTcpHooks { stack_poll, clock_ms, nullptr }, ByteSpan(mesh.storage[index].data(), mesh.storage[index].size())));
        EXPECT_OK(mesh.nodes[index]->start_connect());
    };
    const auto connected_pair = [](Mesh& mesh, std::size_t low, std::size_t high) {
        const auto deadline = sys_now() + 2000U;
        while (!(mesh.nodes[low]->connected(static_cast<NodeIndex>(high)) && mesh.nodes[high]->connected(static_cast<NodeIndex>(low)))
            && static_cast<std::int32_t>(sys_now() - deadline) < 0) {
            stack_poll(nullptr);
            bool complete = false;
            (void)mesh.nodes[low]->connect_step(complete);
            (void)mesh.nodes[high]->connect_step(complete);
        }
        return mesh.nodes[low]->connected(static_cast<NodeIndex>(high)) && mesh.nodes[high]->connected(static_cast<NodeIndex>(low));
    };

    // 1. Nodes 0 and 1 are up with each other and wait for node 2; node 1 restarts.
    {
        Mesh mesh(3);
        EXPECT_OK(mesh.nodes[0]->start_connect());
        EXPECT_OK(mesh.nodes[1]->start_connect());
        EXPECT_TRUE(connected_pair(mesh, 0, 1));
        restart(mesh, 1);
        EXPECT_OK(mesh.nodes[2]->start_connect());
        EXPECT_OK(step_until_connected(mesh, { 0, 1, 2 }, 5000));
        const std::array<std::byte, 2> out { std::byte { 7 }, std::byte { 9 } };
        std::array<std::byte, 2> in {};
        EXPECT_OK(mesh.nodes[0]->send(1, ConstByteSpan(out)));
        EXPECT_OK(mesh.nodes[1]->recv(0, ByteSpan(in), 1000)); // the new stream carries the data
        EXPECT_TRUE(in == out);
    }
    // 2. The same, but node 0 restarts: node 1 loses the stream it already had up.
    {
        Mesh mesh(3);
        EXPECT_OK(mesh.nodes[0]->start_connect());
        EXPECT_OK(mesh.nodes[1]->start_connect());
        EXPECT_TRUE(connected_pair(mesh, 0, 1));
        restart(mesh, 0);
        EXPECT_OK(mesh.nodes[2]->start_connect());
        EXPECT_OK(step_until_connected(mesh, { 0, 1, 2 }, 5000));
        const std::array<std::byte, 2> out { std::byte { 3 }, std::byte { 4 } };
        std::array<std::byte, 2> in {};
        EXPECT_OK(mesh.nodes[1]->send(0, ConstByteSpan(out)));
        EXPECT_OK(mesh.nodes[0]->recv(1, ByteSpan(in), 1000));
        EXPECT_TRUE(in == out);
    }
}

// The F5 protocol over lwIP: coordinator and two workers in one thread. While a node waits
// for a reply, the poll hook lets every worker that is not already busy serve one request.
void test_protocol_over_lwip_matches_single_device()
{
    const std::vector<LayerSpec> spec { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) };
    TrainSetup setup;
    setup.spec = spec;
    setup.optimizer = edgeist::OptimizerKind::Adam;
    setup.learning_rate = 0.01F;
    setup.batch = 2;
    setup.samples = 8;
    auto config = make_training_config(setup);
#if !EDGEIST_ENABLE_TRAINING
    config.mode = edgeist::RuntimeMode::InferenceOnly;
#endif
    const auto built = build_model(spec);
    const auto table = make_partitions({ 0, 2, 4 });
    NodeConfig node_config;
    node_config.partitions = ConstSpan<edgeist::PartitionConfig>(table.data(), table.size());

    g_background = nullptr;
    Mesh mesh(3);
    EXPECT_OK(mesh.connect_all());

    struct Device {
        std::vector<std::byte> sram;
        std::vector<std::byte> scratch;
        edgeist::ScratchArena arena;
        edgeist::SramStorage storage;
        edgeist::ModelRuntime runtime;
        explicit Device(const BuiltModel& model)
            : sram(model.trainable)
            , scratch(1U << 20U)
            , arena(ByteSpan(scratch.data(), scratch.size()))
            , storage(ByteSpan(sram.data(), sram.size()))
        {
        }
    };
    std::vector<std::unique_ptr<Device>> devices;
    Coordinator coordinator;
    std::array<Worker, 2> workers;
    for (std::size_t i = 0; i < 3; ++i) {
        devices.push_back(std::make_unique<Device>(built));
        auto& device = *devices.back();
        EXPECT_OK(device.runtime.init(edgeist::ModelView { ConstByteSpan(built.model.data(), built.model.size()),
                                          ConstByteSpan(built.trainable.data(), built.trainable.size()) },
            device.storage, device.arena, config, table[i]));
        const ByteSpan image(device.sram.data(), device.sram.size());
        if (i == 0) {
            EXPECT_OK(coordinator.init(*mesh.nodes[0], device.runtime, image, node_config, device.arena));
        } else {
            EXPECT_OK(workers[i - 1U].init(*mesh.nodes[i], device.runtime, image, node_config, device.arena));
        }
    }

    std::array<bool, 2> busy { false, false };
    std::array<std::uint32_t, 2> served { 0, 0 };
    g_background = [&] {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            if (!busy[i]) {
                busy[i] = true;
                if (workers[i].serve_once(0).ok()) {
                    ++served[i];
                }
                busy[i] = false;
            }
        }
    };

    EXPECT_OK(coordinator.start_session());
    const auto probe = exact_inputs(built.input_elements, 0);
    std::vector<float> output(built.output_elements, 0.0F);
#if EDGEIST_ENABLE_TRAINING
    const auto single = run_single_device_training(setup);
    std::vector<float> losses;
    for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
        EXPECT_OK(coordinator.begin_micro_batch());
        for (std::size_t s = start; s < start + setup.batch; ++s) {
            const auto input = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, setup.targets);
            float loss = 0.0F;
            EXPECT_OK(coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()), &loss));
            losses.push_back(loss);
        }
        EXPECT_OK(coordinator.apply_updates(static_cast<std::uint32_t>(setup.batch)));
    }
    EXPECT_OK(coordinator.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(output.data(), output.size())));
    EXPECT_OK(coordinator.sync_weights());
    expect_vectors_close(losses, single.losses, 0.0, "lwip losses vs single device");
    expect_vectors_close(output, single.final_output, 0.0, "lwip inference vs single device");
    for (std::size_t node = 0; node < 3; ++node) {
        expect_vectors_close(decode_trainable(devices[node]->sram, edgeist::DataEncodingId::Float32), single.final_trainable, 0.0,
            "lwip parameters of node " + std::to_string(node));
    }
#else
    LocalPartition single(built, config, edgeist::PartitionConfig {});
    std::vector<float> expected(built.output_elements, 0.0F);
    EXPECT_OK(single.runtime.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(expected.data(), expected.size())));
    EXPECT_OK(coordinator.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(output.data(), output.size())));
    expect_vectors_close(output, expected, 0.0, "lwip inference vs single device");
#endif
    EXPECT_OK(coordinator.end_session());
    g_background = nullptr;
    EXPECT_TRUE(served[0] > 0U && served[1] > 0U);
    EXPECT_TRUE(workers[0].session_ended() && workers[1].session_ended());
    EXPECT_EQ(workers[0].stats().errors_reported, 0U);
    EXPECT_EQ(workers[1].stats().errors_reported, 0U);
}

} // namespace

int main()
{
    lwip_init(); // adds the loopback interface 127.0.0.1
    RUN_TEST(test_streams_between_three_nodes);
    RUN_TEST(test_connect_failures);
    RUN_TEST(test_restart_during_connect);
    RUN_TEST(test_protocol_over_lwip_matches_single_device);
    return testsupport::finish("Edgeist lwip_tcp");
}
