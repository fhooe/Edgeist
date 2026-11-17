// F4: the POSIX TCP transport, with every node on its own thread and real sockets on
// 127.0.0.1. The last test runs the F5 protocol over it.
#include "test_support.hpp"

#include "edgeist/distributed/node.hpp"
#include "edgeist/distributed/posix_tcp.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <memory>
#include <thread>

namespace {

using namespace testsupport;
using namespace edgeist::distributed;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::ErrorCode;
using edgeist::Span;

// Ports the kernel reports as free right now. All probes stay open until every port is chosen.
auto free_ports(std::size_t count) -> std::vector<std::uint16_t>
{
    std::vector<int> probes;
    std::vector<std::uint16_t> ports;
    for (std::size_t i = 0; i < count; ++i) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address {};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t length = sizeof(address);
        EXPECT_TRUE(fd >= 0 && ::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
        EXPECT_TRUE(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) == 0);
        ports.push_back(ntohs(address.sin_port));
        probes.push_back(fd);
    }
    for (const int fd : probes) {
        (void)::close(fd);
    }
    return ports;
}

auto local_peers(std::size_t count) -> std::vector<Peer>
{
    const auto ports = free_ports(count);
    std::vector<Peer> peers;
    for (std::size_t i = 0; i < count; ++i) {
        peers.push_back(Peer { static_cast<NodeIndex>(i), Endpoint { { 127, 0, 0, 1 }, ports[i] } });
    }
    return peers;
}

// N transports, connected on N threads.
struct Mesh {
    std::vector<Peer> peers;
    std::vector<std::unique_ptr<PosixTcpTransport>> nodes;

    explicit Mesh(std::size_t count)
        : peers(local_peers(count))
    {
        for (std::size_t i = 0; i < count; ++i) {
            nodes.push_back(std::make_unique<PosixTcpTransport>());
            EXPECT_OK(nodes.back()->init(ClusterConfig { static_cast<NodeIndex>(i), ConstSpan<Peer>(peers.data(), peers.size()) }));
        }
    }

    void connect_all()
    {
        std::vector<edgeist::Status> results(nodes.size(), edgeist::Status::success());
        std::vector<std::thread> threads;
        // Highest index first: it has to retry until the lower nodes listen.
        for (std::size_t i = nodes.size(); i-- > 0;) {
            threads.emplace_back([this, i, &results] { results[i] = nodes[i]->connect(5000); });
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        for (auto& thread : threads) {
            thread.join();
        }
        for (const auto& result : results) {
            EXPECT_OK(result);
        }
    }
};

void test_streams_between_three_nodes()
{
    Mesh mesh(3);
    auto& a = *mesh.nodes[0];
    auto& b = *mesh.nodes[1];
    auto& c = *mesh.nodes[2];
    EXPECT_EQ(b.self(), 1U);
    EXPECT_EQ(b.node_count(), 3U);
    EXPECT_CODE(a.send(1, ConstByteSpan()), ErrorCode::TransportError); // not connected yet
    mesh.connect_all();
    for (NodeIndex i = 0; i < 3; ++i) {
        for (NodeIndex j = 0; j < 3; ++j) {
            EXPECT_EQ(mesh.nodes[i]->connected(j), i != j);
        }
    }

    // Every ordered pair has its own stream.
    for (NodeIndex from = 0; from < 3; ++from) {
        for (NodeIndex to = 0; to < 3; ++to) {
            if (from == to) {
                continue;
            }
            const std::array<std::byte, 3> out { std::byte { from }, std::byte { to }, std::byte { 0x5A } };
            std::array<std::byte, 3> in {};
            EXPECT_OK(mesh.nodes[from]->send(to, ConstByteSpan(out)));
            NodeIndex peer = kNoNode;
            EXPECT_OK(mesh.nodes[to]->poll_any(1000, peer));
            EXPECT_EQ(peer, from);
            EXPECT_OK(mesh.nodes[to]->recv(from, ByteSpan(in), 1000));
            EXPECT_TRUE(in == out);
        }
    }

    // Nothing pending: timeouts, and a zero timeout only checks.
    NodeIndex peer = kNoNode;
    std::array<std::byte, 4> four {};
    EXPECT_CODE(b.poll_any(30, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.poll_any(0, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.recv(0, ByteSpan(four), 30), ErrorCode::Timeout);
    EXPECT_CODE(a.send(0, ConstByteSpan(four)), ErrorCode::InvalidArgument);
    EXPECT_CODE(a.send(3, ConstByteSpan(four)), ErrorCode::InvalidArgument);
    EXPECT_CODE(a.recv(7, ByteSpan(four), 0), ErrorCode::InvalidArgument);

    // Broadcast reaches every peer; bytes written in pieces arrive as one ordered stream.
    const std::array<std::byte, 4> hello { std::byte { 1 }, std::byte { 2 }, std::byte { 3 }, std::byte { 4 } };
    EXPECT_OK(a.broadcast(ConstByteSpan(hello)));
    EXPECT_OK(a.send(1, ConstByteSpan(hello.data(), 2)));
    EXPECT_OK(a.send(1, ConstByteSpan(hello.data() + 2, 2)));
    std::array<std::byte, 8> eight {};
    EXPECT_OK(b.recv(0, ByteSpan(eight), 1000));
    EXPECT_TRUE(std::equal(hello.begin(), hello.end(), eight.begin()) && std::equal(hello.begin(), hello.end(), eight.begin() + 4));
    EXPECT_OK(c.recv(0, ByteSpan(four), 1000));
    EXPECT_TRUE(four == hello);

    // A message far larger than the socket buffers: the sender blocks until the receiver reads.
    std::vector<std::byte> big(3U * 1024U * 1024U);
    for (std::size_t i = 0; i < big.size(); ++i) {
        big[i] = static_cast<std::byte>((i * 31U + (i >> 8U)) & 0xFFU);
    }
    std::vector<std::byte> received(big.size());
    edgeist::Status send_status = edgeist::Status::success();
    std::thread sender([&] { send_status = c.send(1, ConstByteSpan(big.data(), big.size())); });
    EXPECT_OK(b.recv(2, ByteSpan(received.data(), received.size()), 5000));
    sender.join();
    EXPECT_OK(send_status);
    EXPECT_TRUE(received == big);

    // Node 2 goes away. Its peers are told once, with its index; other streams keep working.
    EXPECT_OK(a.send(1, ConstByteSpan(hello)));
    c.close();
    EXPECT_OK(b.poll_any(1000, peer)); // data from node 0 is delivered before the loss is reported
    EXPECT_EQ(peer, 0U);
    EXPECT_OK(b.recv(0, ByteSpan(four), 1000));
    EXPECT_CODE(b.poll_any(1000, peer), ErrorCode::TransportError);
    EXPECT_EQ(peer, 2U);
    EXPECT_CODE(b.poll_any(30, peer), ErrorCode::Timeout);
    EXPECT_CODE(b.send(2, ConstByteSpan(hello)), ErrorCode::TransportError);
    EXPECT_CODE(b.recv(2, ByteSpan(four), 30), ErrorCode::TransportError);
    EXPECT_TRUE(!b.connected(2));
    EXPECT_CODE(a.recv(2, ByteSpan(four), 1000), ErrorCode::TransportError); // noticed by a blocking read as well
    EXPECT_CODE(a.poll_any(100, peer), ErrorCode::TransportError);
    EXPECT_EQ(peer, 2U);
    EXPECT_OK(b.send(0, ConstByteSpan(hello)));
    EXPECT_OK(a.recv(1, ByteSpan(four), 1000));

    // After close() + connect() on all nodes the mesh is back.
    mesh.connect_all();
    EXPECT_OK(c.send(0, ConstByteSpan(hello)));
    EXPECT_OK(a.recv(2, ByteSpan(four), 1000));
    EXPECT_TRUE(four == hello);
}

void test_connect_failures()
{
    PosixTcpTransport unconfigured;
    NodeIndex peer = kNoNode;
    EXPECT_CODE(unconfigured.connect(10), ErrorCode::NotInitialized);
    EXPECT_CODE(unconfigured.poll_any(0, peer), ErrorCode::NotInitialized);

    auto peers = local_peers(2);
    PosixTcpTransport node;
    EXPECT_CODE(node.init(ClusterConfig { 2, ConstSpan<Peer>(peers.data(), peers.size()) }), ErrorCode::InvalidArgument);
    EXPECT_CODE(node.init(ClusterConfig { 0, ConstSpan<Peer>(peers.data(), peers.size()) }, PosixTcpOptions { 0 }), ErrorCode::InvalidArgument);
    auto no_port = peers;
    no_port[1].endpoint.port = 0;
    EXPECT_CODE(node.init(ClusterConfig { 0, ConstSpan<Peer>(no_port.data(), no_port.size()) }), ErrorCode::InvalidArgument);

    // The other node never starts.
    PosixTcpTransport alone0;
    PosixTcpTransport alone1;
    EXPECT_OK(alone0.init(ClusterConfig { 0, ConstSpan<Peer>(peers.data(), peers.size()) }));
    EXPECT_OK(alone1.init(ClusterConfig { 1, ConstSpan<Peer>(peers.data(), peers.size()) }));
    EXPECT_CODE(alone0.connect(150), ErrorCode::Timeout);
    EXPECT_CODE(alone1.connect(150), ErrorCode::Timeout);

    // A one-node cluster needs no connection at all.
    PosixTcpTransport single;
    EXPECT_OK(single.init(ClusterConfig { 0, ConstSpan<Peer>(peers.data(), 1) }));
    EXPECT_OK(single.connect(10));
    EXPECT_CODE(single.poll_any(10, peer), ErrorCode::Timeout);

    // Two nodes with different ideas of the cluster size refuse each other.
    auto three = local_peers(3);
    PosixTcpTransport small;
    PosixTcpTransport large;
    EXPECT_OK(small.init(ClusterConfig { 0, ConstSpan<Peer>(three.data(), 2) }));
    EXPECT_OK(large.init(ClusterConfig { 1, ConstSpan<Peer>(three.data(), 3) }));
    edgeist::Status small_status = edgeist::Status::success();
    std::thread listener([&] { small_status = small.connect(400); });
    EXPECT_CODE(large.connect(400), ErrorCode::ProtocolError);
    listener.join();
    EXPECT_CODE(small_status, ErrorCode::ProtocolError);

    // The address listed for node 0 is really node 1 of another pair.
    auto swapped = local_peers(3);
    const std::array<Peer, 3> wrong { Peer { 0, swapped[1].endpoint }, Peer { 1, swapped[2].endpoint }, Peer { 2, swapped[0].endpoint } };
    PosixTcpTransport real1;
    PosixTcpTransport confused;
    EXPECT_OK(real1.init(ClusterConfig { 1, ConstSpan<Peer>(swapped.data(), swapped.size()) }));
    EXPECT_OK(confused.init(ClusterConfig { 2, ConstSpan<Peer>(wrong) }));
    std::thread other([&] { (void)real1.connect(400); }); // waits for node 0, which never comes
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_CODE(confused.connect(300), ErrorCode::Timeout); // node 1 is not listening before it reached node 0
    other.join();
}

// The F5 protocol over real sockets: 3 processes' worth of nodes, one thread each.
void test_protocol_over_tcp_matches_single_device()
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

    Mesh mesh(3);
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

    std::array<edgeist::Status, 2> worker_results { edgeist::Status::success(), edgeist::Status::success() };
    std::vector<std::thread> threads;
    for (std::size_t i = 0; i < 2; ++i) {
        threads.emplace_back([&, i] {
            worker_results[i] = mesh.nodes[i + 1U]->connect(5000);
            if (worker_results[i].ok()) {
                worker_results[i] = workers[i].serve(5000);
            }
        });
    }
    EXPECT_OK(mesh.nodes[0]->connect(5000));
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
    expect_vectors_close(losses, single.losses, 0.0, "tcp losses vs single device");
    expect_vectors_close(output, single.final_output, 0.0, "tcp inference vs single device");
    for (std::size_t node = 0; node < 3; ++node) {
        expect_vectors_close(decode_trainable(devices[node]->sram, edgeist::DataEncodingId::Float32), single.final_trainable, 0.0,
            "tcp parameters of node " + std::to_string(node));
    }
#else
    LocalPartition single(built, config, edgeist::PartitionConfig {});
    std::vector<float> expected(built.output_elements, 0.0F);
    EXPECT_OK(single.runtime.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(expected.data(), expected.size())));
    EXPECT_OK(coordinator.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(output.data(), output.size())));
    expect_vectors_close(output, expected, 0.0, "tcp inference vs single device");
#endif
    EXPECT_OK(coordinator.end_session());
    for (auto& thread : threads) {
        thread.join();
    }
    EXPECT_OK(worker_results[0]);
    EXPECT_OK(worker_results[1]);
}

} // namespace

int main()
{
    RUN_TEST(test_streams_between_three_nodes);
    RUN_TEST(test_connect_failures);
    RUN_TEST(test_protocol_over_tcp_matches_single_device);
    return testsupport::finish("Edgeist posix_tcp");
}
