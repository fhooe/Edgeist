// F5: distributed training and inference over the wire protocol, using the
// in-process loopback transport. Every worker runs on its own thread.
#include "test_support.hpp"

#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/distributed/node.hpp"
#include "edgeist/distributed/peer_table.hpp"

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

const std::vector<LayerSpec> kMlp { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) };
const std::vector<LayerSpec> kConv { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };
const std::vector<LayerSpec> kDropoutMlp { linear(6, 8), relu(8), dropout(8, 0.25F), linear(8, 6), relu(6), dropout(6, 0.5F), linear(6, 4), softmax(4) };

constexpr std::byte kTypeOffsetValue(MessageType type) { return static_cast<std::byte>(type); }
constexpr std::size_t kTypeOffset = 5; // message type inside a frame header

// One device: its own copy of the model, SRAM image, flash, runtime and transport endpoint.
struct Device {
    std::vector<std::byte> factory;
    std::vector<std::byte> sram;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;
    LoopbackTransport transport;

    Device(const BuiltModel& built, LoopbackHub& hub, NodeIndex index)
        : factory(built.trainable)
        , sram(built.trainable)
        , scratch(1U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((built.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, ConstByteSpan(factory.data(), factory.size()),
              edgeist::model_fingerprint(ConstByteSpan(built.model.data(), built.model.size())))
        , transport(hub, index)
    {
    }
};

struct Cluster {
    BuiltModel built;
    std::vector<edgeist::PartitionConfig> partitions;
    NodeConfig node_config;
    LoopbackHub hub;
    std::vector<std::unique_ptr<Device>> devices;
    Coordinator coordinator;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::vector<edgeist::Status> worker_results;

    Cluster(const std::vector<LayerSpec>& spec, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts,
        bool with_checkpoints = true, edgeist::DataEncodingId encoding = edgeist::DataEncodingId::Float32)
        : built(build_model(spec, encoding))
        , partitions(make_partitions(starts))
        , hub(static_cast<NodeIndex>(starts.size()))
    {
        node_config.partitions = ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 1000;
        node_config.flash_timeout_ms = 1000;
        worker_results.assign(starts.size(), edgeist::Status::success());
        for (std::size_t i = 0; i < starts.size(); ++i) {
            devices.push_back(std::make_unique<Device>(built, hub, static_cast<NodeIndex>(i)));
            auto& device = *devices.back();
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(ByteSpan(device.sram.data(), device.sram.size())));
            EXPECT_OK(init_runtime(i, config));
            auto* checkpoints = with_checkpoints ? &device.checkpoints : nullptr;
            if (i == 0) {
                EXPECT_OK(coordinator.init(device.transport, device.runtime, ByteSpan(device.sram.data(), device.sram.size()), node_config,
                    device.arena, checkpoints));
            } else {
                workers.push_back(std::make_unique<Worker>());
                EXPECT_OK(workers.back()->init(device.transport, device.runtime, ByteSpan(device.sram.data(), device.sram.size()), node_config,
                    device.arena, checkpoints));
            }
        }
    }

    ~Cluster() { stop(); }

    auto init_runtime(std::size_t index, const edgeist::TrainingConfig& config) -> edgeist::Status
    {
        auto& device = *devices[index];
        return device.runtime.init(edgeist::ModelView { ConstByteSpan(built.model.data(), built.model.size()),
                                       ConstByteSpan(built.trainable.data(), built.trainable.size()) },
            device.storage, device.arena, config, partitions[index]);
    }

    void start()
    {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            threads.emplace_back([this, i] { worker_results[i + 1U] = workers[i]->serve(3000); });
        }
    }

    // Ends the session if it is still open and waits for the worker threads.
    void stop()
    {
        if (coordinator.session_active()) {
            (void)coordinator.end_session();
        }
        for (auto& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads.clear();
    }

    [[nodiscard]] auto sram_floats(std::size_t index, edgeist::DataEncodingId encoding = edgeist::DataEncodingId::Float32) const -> std::vector<float>
    {
        return decode_trainable(devices[index]->sram, encoding);
    }

    // What a freshly booted device would load from its flash.
    [[nodiscard]] auto committed_image(std::size_t index, edgeist::CheckpointInfo* info = nullptr) -> std::vector<std::byte>
    {
        auto& device = *devices[index];
        edgeist::CheckpointManager fresh(device.flash, ConstByteSpan(device.factory.data(), device.factory.size()),
            edgeist::model_fingerprint(ConstByteSpan(built.model.data(), built.model.size())));
        EXPECT_OK(fresh.init());
        std::vector<std::byte> image(device.factory.size());
        EXPECT_OK(fresh.load_latest(ByteSpan(image.data(), image.size()), info));
        return image;
    }
};

auto inference_config() -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    return config;
}

// ---------------------------------------------------------------------------------

void test_frame_encoding_and_validation()
{
    LoopbackHub hub(2);
    LoopbackTransport a(hub, 0);
    LoopbackTransport b(hub, 1);
    EXPECT_OK(a.connect(100));
    std::array<std::byte, 64> tx {};
    std::array<std::byte, 64> rx {};

    put_u32(tx.data() + kFrameHeaderBytes, 0xA1B2C3D4U);
    put_f32(tx.data() + kFrameHeaderBytes + 4, -1.5F);
    const FrameHeader sent { MessageType::Update, 0, 77U, 8U };
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), sent));
    // Little-endian on the wire, whatever the host is.
    EXPECT_TRUE(tx[0] == std::byte { 0x45 } && tx[1] == std::byte { 0x47 } && tx[2] == std::byte { 0x44 } && tx[3] == std::byte { 0x50 });
    EXPECT_TRUE(tx[4] == std::byte { kProtocolVersion });
    EXPECT_TRUE(tx[8] == std::byte { 77 } && tx[9] == std::byte { 0 });
    EXPECT_TRUE(tx[kFrameHeaderBytes] == std::byte { 0xD4 } && tx[kFrameHeaderBytes + 3] == std::byte { 0xA1 });

    FrameHeader received;
    EXPECT_OK(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 100, received));
    EXPECT_TRUE(received.type == MessageType::Update);
    EXPECT_EQ(received.sender, 0U);
    EXPECT_EQ(received.sequence, 77U);
    EXPECT_EQ(received.payload_bytes, 8U);
    EXPECT_EQ(get_u32(rx.data() + kFrameHeaderBytes), 0xA1B2C3D4U);
    EXPECT_NEAR(get_f32(rx.data() + kFrameHeaderBytes + 4), -1.5, 0.0);

    // Nothing pending: a clean timeout.
    EXPECT_CODE(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 20, received), ErrorCode::Timeout);
    NodeIndex peer = kNoNode;
    EXPECT_CODE(b.poll_any(20, peer), ErrorCode::Timeout);

    // Corrupted payload byte -> CRC failure, stream stays aligned for the next frame.
    hub.corrupt_next(0, 1, kTypeOffset, kTypeOffsetValue(MessageType::Update), kFrameHeaderBytes + 2U);
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), sent));
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), FrameHeader { MessageType::Ack, 0, 78U, 8U }));
    EXPECT_OK(b.poll_any(100, peer));
    EXPECT_EQ(peer, 0U);
    EXPECT_CODE(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 100, received), ErrorCode::ChecksumMismatch);
    EXPECT_OK(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 100, received));
    EXPECT_EQ(received.sequence, 78U);

    // Corrupted header fields.
    hub.corrupt_next(0, 1, kTypeOffset, kTypeOffsetValue(MessageType::Update), 0U); // magic
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), sent));
    EXPECT_CODE(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 100, received), ErrorCode::ProtocolError);
    hub.reconnect(1); // resynchronise the stream

    // A frame that claims to come from another node than the stream it arrived on.
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), FrameHeader { MessageType::Update, 1, 79U, 8U }));
    EXPECT_CODE(recv_frame(b, 0, ByteSpan(rx.data(), rx.size()), 100, received), ErrorCode::ProtocolError);

    // Payload larger than the receiver's buffer.
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), FrameHeader { MessageType::Update, 0, 80U, 40U }));
    EXPECT_CODE(recv_frame(b, 0, ByteSpan(rx.data(), 32), 100, received), ErrorCode::ProtocolError);
    EXPECT_CODE(finish_frame(ByteSpan(tx.data(), 24), FrameHeader { MessageType::Update, 0, 1U, 8U }), ErrorCode::BufferTooSmall);

    // A dropped message never arrives; a disconnected peer is reported as such.
    hub.reconnect(1);
    hub.drop_next(0, 1, kTypeOffset, kTypeOffsetValue(MessageType::Update));
    EXPECT_OK(send_frame(a, 1, ByteSpan(tx.data(), tx.size()), sent));
    EXPECT_CODE(b.poll_any(20, peer), ErrorCode::Timeout);
    hub.disconnect(0);
    EXPECT_CODE(b.poll_any(20, peer), ErrorCode::TransportError);
    EXPECT_EQ(peer, 0U);
    EXPECT_CODE(b.send(0, ConstByteSpan(tx.data(), 4)), ErrorCode::TransportError);

    // Hello and cluster table helpers used by the socket transports.
    std::array<std::byte, kHelloBytes> hello {};
    encode_hello(hello.data(), 2, 3);
    NodeIndex announced = kNoNode;
    EXPECT_OK(decode_hello(hello.data(), 3, announced));
    EXPECT_EQ(announced, 2U);
    EXPECT_CODE(decode_hello(hello.data(), 4, announced), ErrorCode::ProtocolError); // other node count
    hello[4] = std::byte { 7 };
    EXPECT_CODE(decode_hello(hello.data(), 3, announced), ErrorCode::ProtocolError); // index outside the cluster
    hello[0] = std::byte { 0 };
    EXPECT_CODE(decode_hello(hello.data(), 3, announced), ErrorCode::ProtocolError);

    const std::array<Peer, 3> peers { Peer { 0, { { 127, 0, 0, 1 }, 5000 } }, Peer { 1, { { 127, 0, 0, 1 }, 5001 } }, Peer { 2, { { 127, 0, 0, 1 }, 5002 } } };
    EXPECT_OK(validate_cluster(ClusterConfig { 1, ConstSpan<Peer>(peers) }));
    EXPECT_CODE(validate_cluster(ClusterConfig { 3, ConstSpan<Peer>(peers) }), ErrorCode::InvalidArgument);
    EXPECT_CODE(validate_cluster(ClusterConfig { 0, ConstSpan<Peer>() }), ErrorCode::InvalidArgument);
    const std::array<Peer, 2> unordered { Peer { 1, {} }, Peer { 0, {} } };
    EXPECT_CODE(validate_cluster(ClusterConfig { 0, ConstSpan<Peer>(unordered) }), ErrorCode::InvalidArgument);

    // Nodes only talk to each other when every field that affects the numbers agrees.
    edgeist::TrainingConfig config;
    const auto base = training_config_hash(config);
    EXPECT_EQ(training_config_hash(config), base);
    config.learning_rate = 0.002F;
    EXPECT_TRUE(training_config_hash(config) != base);
    config = {};
    config.loss = edgeist::LossKind::MeanSquaredError;
    EXPECT_TRUE(training_config_hash(config) != base);
    config = {};
    config.micro_batch_size = 16; // chosen by the coordinator per Update, not part of the agreement
    EXPECT_EQ(training_config_hash(config), base);
}

void test_peer_table_text()
{
    const std::string text = "# cluster of three\n"
                             "0 192.168.1.10:47000\r\n"
                             "\n"
                             "  1\t192.168.1.11:47001   # second board\n"
                             "2 10.0.0.255:65535";
    std::array<Peer, kMaxNodes> peers {};
    std::size_t count = 0;
    EXPECT_OK(parse_peer_table(ConstSpan<char>(text.data(), text.size()), Span<Peer>(peers), count));
    EXPECT_EQ(count, 3U);
    EXPECT_EQ(peers[0].node, 0U);
    EXPECT_TRUE((peers[0].endpoint.ipv4 == std::array<std::uint8_t, 4> { 192, 168, 1, 10 }));
    EXPECT_EQ(peers[0].endpoint.port, 47000U);
    EXPECT_EQ(peers[1].node, 1U);
    EXPECT_EQ(peers[1].endpoint.port, 47001U);
    EXPECT_TRUE((peers[2].endpoint.ipv4 == std::array<std::uint8_t, 4> { 10, 0, 0, 255 }));
    EXPECT_EQ(peers[2].endpoint.port, 65535U);
    EXPECT_OK(validate_cluster(ClusterConfig { 2, ConstSpan<Peer>(peers.data(), count) }));

    for (const std::string bad : {
             "", // no node at all
             "# only a comment\n",
             "1 127.0.0.1:5000\n", // must start at node 0
             "0 127.0.0.1:5000\n2 127.0.0.1:5002\n", // gap
             "0 127.0.0.1:5000\n0 127.0.0.1:5001\n", // duplicate
             "0 127.0.0.1\n", // no port
             "0 127.0.0.1:0\n", // port 0
             "0 127.0.0.1:70000\n", // port out of range
             "0 127.0.0.256:5000\n", // octet out of range
             "0 127.0.1:5000\n", // three octets
             "0 localhost:5000\n", // names are not resolved
             "0 127.0.0.1:5000 extra\n",
             "0127.0.0.1:5000\n",
             "x 127.0.0.1:5000\n" }) {
        EXPECT_CODE(parse_peer_table(ConstSpan<char>(bad.data(), bad.size()), Span<Peer>(peers), count), ErrorCode::InvalidArgument);
    }
    const std::string two = "0 127.0.0.1:5000\n1 127.0.0.1:5001\n";
    EXPECT_CODE(parse_peer_table(ConstSpan<char>(two.data(), two.size()), Span<Peer>(peers.data(), 1), count), ErrorCode::InvalidArgument);
    Endpoint endpoint;
    const std::string address = "127.0.0.1:47000";
    EXPECT_OK(parse_endpoint(ConstSpan<char>(address.data(), address.size()), endpoint));
    EXPECT_EQ(endpoint.port, 47000U);
}

void test_node_configuration_is_validated()
{
    const auto built = build_model(kMlp);
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(ConstByteSpan(built.model.data(), built.model.size()), ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));
    auto table = make_partitions({ 0, 2, 4 });
    EXPECT_OK(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(table.data(), table.size())));
    auto gap = table;
    gap[1].first_layer = 3; // layer 2 belongs to nobody
    EXPECT_CODE(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(gap.data(), gap.size())), ErrorCode::InvalidArgument);
    auto short_table = table;
    short_table[2].last_layer = 5; // last layer missing
    EXPECT_CODE(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(short_table.data(), short_table.size())), ErrorCode::InvalidArgument);
    auto late = table;
    late[0].first_layer = 1;
    EXPECT_CODE(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(late.data(), late.size())), ErrorCode::InvalidArgument);
    EXPECT_CODE(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>()), ErrorCode::InvalidArgument);

    std::size_t bytes = 0;
    EXPECT_OK(Node::arena_bytes(info, ConstSpan<edgeist::PartitionConfig>(table.data(), table.size()), 1, bytes));
    EXPECT_TRUE(bytes >= kFrameHeaderBytes + 256U);
    EXPECT_CODE(Node::arena_bytes(info, ConstSpan<edgeist::PartitionConfig>(table.data(), table.size()), 3, bytes), ErrorCode::InvalidArgument);

    LoopbackHub hub(3);
    Device device(built, hub, 1);
    NodeConfig config;
    config.partitions = ConstSpan<edgeist::PartitionConfig>(table.data(), table.size());
    Worker worker;
    const ByteSpan image(device.sram.data(), device.sram.size());
    EXPECT_CODE(worker.init(device.transport, device.runtime, image, config, device.arena), ErrorCode::NotInitialized); // runtime first
    EXPECT_CODE(worker.serve_once(0), ErrorCode::NotInitialized);

    const edgeist::ModelView view { ConstByteSpan(built.model.data(), built.model.size()), ConstByteSpan(built.trainable.data(), built.trainable.size()) };
    EXPECT_OK(device.runtime.init(view, device.storage, device.arena, inference_config(), table[2]));
    EXPECT_CODE(worker.init(device.transport, device.runtime, image, config, device.arena), ErrorCode::InvalidArgument); // node 1 with node 2's partition
    EXPECT_OK(device.runtime.init(view, device.storage, device.arena, inference_config(), table[1]));
    EXPECT_CODE(worker.init(device.transport, device.runtime, ByteSpan(device.sram.data(), 8), config, device.arena), ErrorCode::InvalidArgument);
    auto two = make_partitions({ 0, 2 });
    NodeConfig wrong_count = config;
    wrong_count.partitions = ConstSpan<edgeist::PartitionConfig>(two.data(), two.size());
    EXPECT_CODE(worker.init(device.transport, device.runtime, image, wrong_count, device.arena), ErrorCode::InvalidArgument);
    NodeConfig no_timeout = config;
    no_timeout.io_timeout_ms = 0;
    EXPECT_CODE(worker.init(device.transport, device.runtime, image, no_timeout, device.arena), ErrorCode::InvalidArgument);

    std::vector<std::byte> tiny(64);
    edgeist::ScratchArena tiny_arena { ByteSpan(tiny.data(), tiny.size()) };
    EXPECT_TRUE(!worker.init(device.transport, device.runtime, image, config, tiny_arena).ok()); // arena too small for the frame buffer
    const auto used_before = device.arena.used();
    EXPECT_OK(worker.init(device.transport, device.runtime, image, config, device.arena));
    EXPECT_TRUE(device.arena.used() - used_before <= bytes);
    EXPECT_CODE(worker.serve_once(0), ErrorCode::Timeout);

    Coordinator coordinator;
    EXPECT_CODE(coordinator.start_session(), ErrorCode::NotInitialized);
    std::array<float, 6> input {};
    std::array<float, 4> output {};
    EXPECT_CODE(coordinator.inference(ConstSpan<float>(input), Span<float>(output)), ErrorCode::NotInitialized);
}

void test_distributed_inference_matches_single_device()
{
    for (const auto encoding : { edgeist::DataEncodingId::Float32, edgeist::DataEncodingId::Float16, edgeist::DataEncodingId::Int8 }) {
        for (const auto* spec : { &kMlp, &kConv }) {
            TrainSetup setup;
            setup.spec = *spec;
            setup.encoding = encoding;
            auto config = make_training_config(setup);
            config.mode = edgeist::RuntimeMode::InferenceOnly;

            const auto built = build_model(*spec, encoding);
            LocalPartition single(built, config, edgeist::PartitionConfig {});
            for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0 }, { 0, 3 }, { 0, 2, 4 } }) {
                Cluster cluster(*spec, config, starts, false, encoding);
                cluster.start();
                EXPECT_OK(cluster.coordinator.start_session());
                for (std::size_t sample = 0; sample < 3; ++sample) {
                    const auto input = exact_inputs(built.input_elements, sample);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    std::vector<float> actual(built.output_elements, 0.0F);
                    EXPECT_OK(single.runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(expected.data(), expected.size())));
                    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(actual.data(), actual.size())));
                    expect_vectors_close(actual, expected, 0.0, "distributed inference over " + std::to_string(starts.size()) + " nodes");
                }
                std::vector<float> small(1);
                const auto input = exact_inputs(built.input_elements, 0);
                EXPECT_CODE(cluster.coordinator.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(small.data(), small.size())),
                    ErrorCode::BufferTooSmall);
                EXPECT_OK(cluster.coordinator.end_session());
                cluster.stop();
                for (std::size_t i = 1; i < starts.size(); ++i) {
                    EXPECT_OK(cluster.worker_results[i]);
                }
            }
        }
    }
}

void test_session_handshake_rejects_mismatched_nodes()
{
    {
        // A worker that was set up with another partition table.
        const auto built = build_model(kMlp);
        LoopbackHub hub(2);
        Device a(built, hub, 0);
        Device b(built, hub, 1);
        auto table_a = make_partitions({ 0, 3 });
        auto table_b = make_partitions({ 0, 2 });
        const edgeist::ModelView view { ConstByteSpan(built.model.data(), built.model.size()), ConstByteSpan(built.trainable.data(), built.trainable.size()) };
        EXPECT_OK(a.runtime.init(view, a.storage, a.arena, inference_config(), table_a[0]));
        EXPECT_OK(b.runtime.init(view, b.storage, b.arena, inference_config(), table_b[1]));
        NodeConfig config_a;
        config_a.partitions = ConstSpan<edgeist::PartitionConfig>(table_a.data(), table_a.size());
        config_a.io_timeout_ms = 1000;
        NodeConfig config_b = config_a;
        config_b.partitions = ConstSpan<edgeist::PartitionConfig>(table_b.data(), table_b.size());
        Coordinator coordinator;
        Worker worker;
        EXPECT_OK(coordinator.init(a.transport, a.runtime, ByteSpan(a.sram.data(), a.sram.size()), config_a, a.arena));
        EXPECT_OK(worker.init(b.transport, b.runtime, ByteSpan(b.sram.data(), b.sram.size()), config_b, b.arena));
        std::thread thread([&] { (void)worker.serve_once(2000); });
        EXPECT_CODE(coordinator.start_session(), ErrorCode::InvalidArgument);
        thread.join();
        EXPECT_TRUE(!coordinator.session_active());
        EXPECT_TRUE(!worker.session_active());
        EXPECT_EQ(coordinator.stats().last_error_origin, 1U);
        EXPECT_EQ(worker.stats().errors_reported, 1U);
        EXPECT_CODE(worker.stats().last_request_error, ErrorCode::InvalidArgument);
        EXPECT_TRUE(worker.stats().last_request_error.message.find("partition table") != std::string_view::npos);
    }
    {
        // A worker that holds another model.
        const auto built_a = build_model(kMlp);
        const auto built_b = build_model({ linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 5), softmax(5) });
        LoopbackHub hub(2);
        Device a(built_a, hub, 0);
        Device b(built_b, hub, 1);
        auto table = make_partitions({ 0, 3 });
        EXPECT_OK(a.runtime.init(edgeist::ModelView { ConstByteSpan(built_a.model.data(), built_a.model.size()), ConstByteSpan(built_a.trainable.data(), built_a.trainable.size()) },
            a.storage, a.arena, inference_config(), table[0]));
        EXPECT_OK(b.runtime.init(edgeist::ModelView { ConstByteSpan(built_b.model.data(), built_b.model.size()), ConstByteSpan(built_b.trainable.data(), built_b.trainable.size()) },
            b.storage, b.arena, inference_config(), table[1]));
        NodeConfig config;
        config.partitions = ConstSpan<edgeist::PartitionConfig>(table.data(), table.size());
        config.io_timeout_ms = 1000;
        Coordinator coordinator;
        Worker worker;
        EXPECT_OK(coordinator.init(a.transport, a.runtime, ByteSpan(a.sram.data(), a.sram.size()), config, a.arena));
        EXPECT_OK(worker.init(b.transport, b.runtime, ByteSpan(b.sram.data(), b.sram.size()), config, b.arena));
        std::thread thread([&] { (void)worker.serve_once(2000); });
        EXPECT_CODE(coordinator.start_session(), ErrorCode::InvalidModel);
        thread.join();
    }
#if EDGEIST_ENABLE_TRAINING
    {
        // Same model and table, but a different learning rate on the worker.
        TrainSetup setup;
        setup.spec = kMlp;
        Cluster cluster(kMlp, make_training_config(setup), { 0, 3 }, false);
        auto other = make_training_config(setup);
        other.learning_rate = 0.5F;
        auto& device = *cluster.devices[1];
        EXPECT_OK(cluster.init_runtime(1, other));
        EXPECT_OK(cluster.workers[0]->init(device.transport, device.runtime, ByteSpan(device.sram.data(), device.sram.size()), cluster.node_config, device.arena));
        std::thread thread([&] { (void)cluster.workers[0]->serve_once(2000); });
        EXPECT_CODE(cluster.coordinator.start_session(), ErrorCode::InvalidArgument);
        thread.join();
    }
#endif
}

void test_requests_outside_a_session_are_refused()
{
    Cluster cluster(kMlp, inference_config(), { 0, 3 }, false);
    auto& worker = *cluster.workers[0];
    auto& coordinator_transport = cluster.devices[0]->transport;
    std::array<std::byte, 64> frame {};
    put_u32(frame.data() + kFrameHeaderBytes, 1U);

    // An Update before any StartSession.
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::Update, 0, 5U, kUpdateBytes }));
    EXPECT_CODE(worker.serve_once(500), ErrorCode::NotInitialized);
    FrameHeader reply;
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    EXPECT_EQ(reply.sequence, 5U);
    EXPECT_EQ(get_u32(frame.data() + kFrameHeaderBytes), static_cast<std::uint32_t>(ErrorCode::NotInitialized));
    EXPECT_EQ(static_cast<unsigned>(frame[kFrameHeaderBytes + 4]), 1U); // origin: node 1

    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    // In a session: a request with an old sequence number (replayed frame) is refused.
    put_u32(frame.data() + kFrameHeaderBytes, 0U);
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::Abort, 0, 1U, kAbortBytes }));
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    EXPECT_EQ(get_u32(frame.data() + kFrameHeaderBytes), static_cast<std::uint32_t>(ErrorCode::ProtocolError));
    // A message type that is not a request.
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::SessionAck, 0, 1000U, kSessionAckBytes }));
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    // Out-of-range weight request.
    put_u32(frame.data() + kFrameHeaderBytes, 1U << 20U);
    put_u32(frame.data() + kFrameHeaderBytes + 4, 16U);
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::ReadTrainable, 0, 1001U, kTrainableFixedBytes }));
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    EXPECT_EQ(get_u32(frame.data() + kFrameHeaderBytes), static_cast<std::uint32_t>(ErrorCode::OutOfBounds));
    // Checkpoint requests on a node without a checkpoint manager.
    put_u32(frame.data() + kFrameHeaderBytes, 1U);
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::Prepare, 0, 1002U, kSequenceBytes }));
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    EXPECT_EQ(get_u32(frame.data() + kFrameHeaderBytes), static_cast<std::uint32_t>(ErrorCode::DisabledFeature));
    EXPECT_CODE(cluster.coordinator.commit(), ErrorCode::DisabledFeature);
#if !EDGEIST_ENABLE_TRAINING
    // Inference-only build: training requests are answered with DisabledFeature.
    std::array<float, 6> input {};
    std::array<float, 4> target {};
    EXPECT_CODE(cluster.coordinator.begin_micro_batch(), ErrorCode::DisabledFeature);
    EXPECT_CODE(cluster.coordinator.train_sample(ConstSpan<float>(input), ConstSpan<float>(target)), ErrorCode::DisabledFeature);
    EXPECT_CODE(cluster.coordinator.apply_updates(1), ErrorCode::DisabledFeature);
    put_u32(frame.data() + kFrameHeaderBytes, 1U);
    EXPECT_OK(send_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), FrameHeader { MessageType::Update, 0, 1003U, kUpdateBytes }));
    EXPECT_OK(recv_frame(coordinator_transport, 1, ByteSpan(frame.data(), frame.size()), 500, reply));
    EXPECT_TRUE(reply.type == MessageType::Error);
    EXPECT_EQ(get_u32(frame.data() + kFrameHeaderBytes), static_cast<std::uint32_t>(ErrorCode::DisabledFeature));
#endif
    // The worker is still healthy after all of that. The hand-made frames above used their own
    // sequence numbers, so a new session re-establishes the coordinator's numbering.
    EXPECT_OK(cluster.coordinator.start_session());
    const auto input_ok = exact_inputs(6, 0);
    std::array<float, 4> output {};
    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input_ok.data(), input_ok.size()), Span<float>(output)));
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
    EXPECT_OK(cluster.worker_results[1]);
}

#if EDGEIST_ENABLE_TRAINING
// The loop of run_single_device_training(), driven through the coordinator.
auto run_distributed_training(Cluster& cluster, const TrainSetup& setup, std::size_t first_sample = 0) -> TrainResult
{
    TrainResult result;
    for (std::size_t start = first_sample; start < setup.samples; start += setup.batch) {
        const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
        EXPECT_OK(cluster.coordinator.begin_micro_batch());
        for (std::size_t s = start; s < start + count; ++s) {
            const auto input = exact_inputs(cluster.built.input_elements, s);
            const auto target = exact_targets(cluster.built.output_elements, s, setup.targets);
            float loss = 0.0F;
            EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()), &loss));
            result.losses.push_back(loss);
        }
        EXPECT_OK(cluster.coordinator.apply_updates(static_cast<std::uint32_t>(count)));
    }
    return result;
}

auto setup_for(const std::vector<LayerSpec>& spec, edgeist::OptimizerKind optimizer, float learning_rate) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = spec;
    setup.optimizer = optimizer;
    setup.learning_rate = learning_rate;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

void expect_distributed_equals_single(const std::string& name, const TrainSetup& setup, const std::string& golden_case)
{
    const auto single = run_single_device_training(setup);
    const auto golden = run_python_case(golden_case);
    const std::size_t layers = setup.spec.size();
    for (const auto& starts : std::vector<std::vector<std::uint32_t>> {
             { 0, static_cast<std::uint32_t>(layers / 2U) },
             { 0, static_cast<std::uint32_t>(layers / 3U), static_cast<std::uint32_t>(2U * layers / 3U) } }) {
        const auto tag = name + " on " + std::to_string(starts.size()) + " nodes";
        Cluster cluster(setup.spec, make_training_config(setup), starts);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        EXPECT_EQ(cluster.coordinator.generation(), 0U);
        auto result = run_distributed_training(cluster, setup);

        // Inference through the chain with the trained weights.
        const auto probe = exact_inputs(cluster.built.input_elements, 0);
        result.final_output.assign(cluster.built.output_elements, 0.0F);
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(result.final_output.data(), result.final_output.size())));

        // Collect every partition's weights on the coordinator and persist them everywhere.
        EXPECT_OK(cluster.coordinator.commit());
        EXPECT_EQ(cluster.coordinator.generation(), 1U);
        result.final_trainable = cluster.sram_floats(0);

        expect_vectors_close(result.losses, single.losses, 0.0, tag + " losses vs single device");
        expect_vectors_close(result.final_trainable, single.final_trainable, 0.0, tag + " parameters vs single device");
        expect_vectors_close(result.final_output, single.final_output, 0.0, tag + " inference vs single device");
        expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, tag + " losses vs python");
        expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, tag + " parameters vs python");
        expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, tag + " inference vs python");

        // Every node holds, and has committed, the same complete model.
        for (std::size_t node = 0; node < starts.size(); ++node) {
            expect_vectors_close(cluster.sram_floats(node), single.final_trainable, 0.0, tag + " SRAM image of node " + std::to_string(node));
            edgeist::CheckpointInfo info;
            const auto committed = cluster.committed_image(node, &info);
            EXPECT_EQ(info.sequence, 1U);
            expect_vectors_close(floats_from_bytes(committed), single.final_trainable, 0.0, tag + " checkpoint of node " + std::to_string(node));
        }
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop();
        for (std::size_t i = 1; i < starts.size(); ++i) {
            EXPECT_OK(cluster.worker_results[i]);
            EXPECT_EQ(cluster.workers[i - 1U]->stats().errors_reported, 0U);
        }
    }
}

void test_distributed_training_matches_single_device_and_python()
{
    expect_distributed_equals_single("mlp sgd", setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F), "dist_mlp_sgd");
    expect_distributed_equals_single("mlp adam", setup_for(kMlp, edgeist::OptimizerKind::Adam, 0.01F), "dist_mlp_adam");
    expect_distributed_equals_single("conv sgd", setup_for(kConv, edgeist::OptimizerKind::Sgd, 0.05F), "dist_conv_sgd");
    expect_distributed_equals_single("conv adam", setup_for(kConv, edgeist::OptimizerKind::Adam, 0.01F), "dist_conv_adam");
    // Dropout layers on two different nodes: the mask generator state travels with the activations.
    expect_distributed_equals_single("dropout mlp sgd", setup_for(kDropoutMlp, edgeist::OptimizerKind::Sgd, 0.05F), "dist_dropout_sgd");
}

void test_single_node_cluster_and_partial_sync()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    const auto single = run_single_device_training(setup);
    {
        // One node: the coordinator alone behaves like a ModelRuntime.
        Cluster cluster(kMlp, make_training_config(setup), { 0 });
        EXPECT_OK(cluster.coordinator.start_session());
        const auto result = run_distributed_training(cluster, setup);
        expect_vectors_close(result.losses, single.losses, 0.0, "one-node losses");
        EXPECT_OK(cluster.coordinator.commit());
        expect_vectors_close(cluster.sram_floats(0), single.final_trainable, 0.0, "one-node parameters");
        EXPECT_OK(cluster.coordinator.end_session());
    }
    {
        // sync_full_image = false: the coordinator still assembles the whole model, a worker keeps only its own layers current.
        Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
        cluster.node_config.sync_full_image = false;
        auto& device = *cluster.devices[0];
        EXPECT_OK(cluster.init_runtime(0, make_training_config(setup)));
        EXPECT_OK(cluster.coordinator.init(device.transport, device.runtime, ByteSpan(device.sram.data(), device.sram.size()), cluster.node_config,
            device.arena, &device.checkpoints));
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        (void)run_distributed_training(cluster, setup);
        EXPECT_OK(cluster.coordinator.sync_weights());
        expect_vectors_close(cluster.sram_floats(0), single.final_trainable, 0.0, "coordinator image after partial sync");
        bool worker_is_partial = false;
        const auto worker_image = cluster.sram_floats(2);
        for (std::size_t i = 0; i < worker_image.size(); ++i) {
            worker_is_partial = worker_is_partial || worker_image[i] != single.final_trainable[i];
        }
        EXPECT_TRUE(worker_is_partial);
        EXPECT_OK(cluster.coordinator.end_session());
    }
}

void test_weights_from_outside_reach_every_node()
{
    // After a training the factory weights again, on every node and without a reset of a board:
    // what `forget` of the sensor application does in a cluster.
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    const auto single = run_single_device_training(setup);
    {
        Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
        const auto factory = cluster.sram_floats(0);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        (void)run_distributed_training(cluster, setup);
        EXPECT_OK(cluster.coordinator.sync_weights());
        for (std::size_t node = 0; node < 3; ++node) {
            expect_vectors_close(cluster.sram_floats(node), single.final_trainable, 0.0, "trained image of node " + std::to_string(node));
        }
        auto& device = *cluster.devices[0];
        std::memcpy(device.sram.data(), device.factory.data(), device.sram.size());
        EXPECT_OK(cluster.coordinator.push_trainable(0, device.sram.size()));
        for (std::size_t node = 0; node < 3; ++node) {
            expect_vectors_close(cluster.sram_floats(node), factory, 0.0, "factory image of node " + std::to_string(node));
        }
        // A commit keeps them: it collects from every worker the blocks that worker owns.
        EXPECT_OK(cluster.coordinator.commit());
        for (std::size_t node = 0; node < 3; ++node) {
            expect_vectors_close(floats_from_bytes(cluster.committed_image(node)), factory, 0.0, "factory checkpoint of node " + std::to_string(node));
        }
        // The model computes with them again: training from here gives what a fresh device gives.
        const auto again = run_distributed_training(cluster, setup);
        expect_vectors_close(again.losses, single.losses, 0.0, "losses after the factory weights came back");
        EXPECT_CODE(cluster.coordinator.push_trainable(1, device.sram.size()), edgeist::ErrorCode::OutOfBounds);
        EXPECT_CODE(cluster.coordinator.push_trainable(device.sram.size() + 1U, 0), edgeist::ErrorCode::OutOfBounds);
        EXPECT_OK(cluster.coordinator.push_trainable(device.sram.size(), 0));
        EXPECT_OK(cluster.coordinator.end_session());
    }
    {
        // Without sync_full_image a worker gets its own window only; what it holds of the other
        // nodes' parameters is not kept current and stays as it was.
        Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
        cluster.node_config.sync_full_image = false;
        auto& device = *cluster.devices[0];
        EXPECT_OK(cluster.init_runtime(0, make_training_config(setup)));
        EXPECT_OK(cluster.coordinator.init(device.transport, device.runtime, ByteSpan(device.sram.data(), device.sram.size()), cluster.node_config,
            device.arena, &device.checkpoints));
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        // Other weights in node 0's image: every value one more than the factory's.
        auto changed = cluster.sram_floats(0);
        for (auto& value : changed) {
            value += 1.0F;
        }
        std::memcpy(device.sram.data(), changed.data(), device.sram.size());
        EXPECT_OK(cluster.coordinator.push_trainable(0, device.sram.size()));
        const auto factory = floats_from_bytes(device.factory);
        for (std::size_t node = 1; node < 3; ++node) {
            const auto image = cluster.sram_floats(node);
            std::size_t written = 0;
            std::size_t kept = 0;
            for (std::size_t i = 0; i < image.size(); ++i) {
                written += image[i] == changed[i] ? 1U : 0U;
                kept += image[i] == factory[i] ? 1U : 0U;
            }
            EXPECT_TRUE(written > 0U); // its window
            EXPECT_TRUE(kept > 0U); // the windows of the others
            EXPECT_EQ(written + kept, image.size());
        }
        // Read back from the nodes that own them, the windows give the image that was written.
        EXPECT_OK(cluster.coordinator.sync_weights());
        expect_vectors_close(cluster.sram_floats(0), changed, 0.0, "the image collected from the windows");
        EXPECT_OK(cluster.coordinator.end_session());
    }
}

void test_weight_sync_between_nodes_with_different_buffer_sizes()
{
    // Node 0 owns a wide layer (large activations, 4816 bytes of parameters); node 1 only
    // handles a few values per message. Weight chunks must fit the smaller node's buffer.
    const std::vector<LayerSpec> wide_first { linear(300, 4), relu(4), linear(4, 3), softmax(3) };
    auto setup = setup_for(wide_first, edgeist::OptimizerKind::Sgd, 0.05F);
    setup.samples = 4;
    const auto single = run_single_device_training(setup);
    Cluster cluster(wide_first, make_training_config(setup), { 0, 1 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    const auto result = run_distributed_training(cluster, setup);
    expect_vectors_close(result.losses, single.losses, 0.0, "wide-first losses");
    EXPECT_OK(cluster.coordinator.commit());
    for (std::size_t node = 0; node < 2; ++node) {
        expect_vectors_close(cluster.sram_floats(node), single.final_trainable, 0.0, "wide-first SRAM image of node " + std::to_string(node));
        expect_vectors_close(floats_from_bytes(cluster.committed_image(node)), single.final_trainable, 0.0,
            "wide-first checkpoint of node " + std::to_string(node));
    }

    // A replaced worker gets the whole image through the same chunks.
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
    auto& device = *cluster.devices[1];
    EXPECT_OK(device.flash.erase(0, device.flash_sectors));
    EXPECT_OK(device.checkpoints.init());
    EXPECT_OK(device.checkpoints.load_latest(ByteSpan(device.sram.data(), device.sram.size())));
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    EXPECT_EQ(cluster.coordinator.generation(), 2U);
    expect_vectors_close(cluster.sram_floats(1), single.final_trainable, 0.0, "wide-first repaired worker");
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
    EXPECT_EQ(cluster.workers[0]->stats().errors_reported, 0U);
}

void test_corrupted_frame_aborts_the_batch_and_training_recovers()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    const auto single = run_single_device_training(setup);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());

    // First micro-batch runs normally and is committed: generation 1.
    TrainSetup first_batch = setup;
    first_batch.samples = 2;
    auto result = run_distributed_training(cluster, first_batch);
    EXPECT_OK(cluster.coordinator.commit());
    std::vector<std::vector<std::byte>> committed;
    std::vector<std::vector<std::byte>> sram_before;
    for (std::size_t node = 0; node < 3; ++node) {
        committed.push_back(cluster.committed_image(node));
        sram_before.push_back(cluster.devices[node]->sram);
    }

    // Second micro-batch: the second sample's activations are damaged between node 1 and node 2.
    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    const auto input2 = exact_inputs(6, 2);
    const auto target2 = exact_targets(4, 2, TargetMode::OneHot);
    float loss = 0.0F;
    EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input2.data(), input2.size()), ConstSpan<float>(target2.data(), target2.size()), &loss));
    cluster.hub.corrupt_next(1, 2, kTypeOffset, kTypeOffsetValue(MessageType::Train), kFrameHeaderBytes + kTrainFixedBytes + 5U);
    const auto input3 = exact_inputs(6, 3);
    const auto target3 = exact_targets(4, 3, TargetMode::OneHot);
    EXPECT_CODE(cluster.coordinator.train_sample(ConstSpan<float>(input3.data(), input3.size()), ConstSpan<float>(target3.data(), target3.size()), &loss),
        ErrorCode::ChecksumMismatch);
    EXPECT_EQ(cluster.coordinator.stats().last_error_origin, 2U); // detected by node 2, relayed by node 1
    EXPECT_TRUE(cluster.coordinator.needs_abort());

    // Until abort() nothing else is accepted, and no node's weights moved.
    EXPECT_CODE(cluster.coordinator.train_sample(ConstSpan<float>(input3.data(), input3.size()), ConstSpan<float>(target3.data(), target3.size())),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(cluster.coordinator.apply_updates(2), ErrorCode::InvalidArgument);
    EXPECT_CODE(cluster.coordinator.commit(), ErrorCode::InvalidArgument);
    for (std::size_t node = 0; node < 3; ++node) {
        EXPECT_TRUE(cluster.devices[node]->sram == sram_before[node]);
        EXPECT_TRUE(cluster.committed_image(node) == committed[node]);
    }
    EXPECT_OK(cluster.coordinator.abort());
    EXPECT_TRUE(!cluster.coordinator.needs_abort());

    // Replaying the batch from its first sample gives exactly the single-device run.
    const auto rest = run_distributed_training(cluster, setup, 2);
    result.losses.insert(result.losses.end(), rest.losses.begin(), rest.losses.end());
    expect_vectors_close(result.losses, single.losses, 0.0, "losses after an aborted batch");
    EXPECT_OK(cluster.coordinator.commit());
    EXPECT_EQ(cluster.coordinator.generation(), 2U);
    for (std::size_t node = 0; node < 3; ++node) {
        expect_vectors_close(floats_from_bytes(cluster.committed_image(node)), single.final_trainable, 0.0, "checkpoint after an aborted batch");
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
    EXPECT_EQ(cluster.workers[1]->stats().errors_reported, 1U);
}

void test_node_failure_mid_batch_keeps_committed_weights()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    TrainSetup first_batch = setup;
    first_batch.samples = 2;
    (void)run_distributed_training(cluster, first_batch);
    EXPECT_OK(cluster.coordinator.commit());
    std::vector<std::vector<std::byte>> committed;
    for (std::size_t node = 0; node < 3; ++node) {
        committed.push_back(cluster.committed_image(node));
    }

    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    const auto input = exact_inputs(6, 2);
    const auto target = exact_targets(4, 2, TargetMode::OneHot);
    EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size())));

    // Node 2 loses power in the middle of the batch.
    cluster.hub.disconnect(2);
    const auto status = cluster.coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()));
    EXPECT_CODE(status, ErrorCode::TransportError);
    EXPECT_EQ(cluster.coordinator.stats().last_error_origin, 1U); // node 1 noticed that its successor is gone
    EXPECT_TRUE(cluster.coordinator.needs_abort());
    EXPECT_CODE(cluster.coordinator.apply_updates(2), ErrorCode::InvalidArgument);
    // The abort cannot reach node 2, so the session stays unusable ...
    EXPECT_TRUE(!cluster.coordinator.abort().ok());
    EXPECT_TRUE(cluster.coordinator.needs_abort());
    // ... and every node, including the one that died, still has generation 1 on flash.
    for (std::size_t node = 0; node < 3; ++node) {
        edgeist::CheckpointInfo info;
        EXPECT_TRUE(cluster.committed_image(node, &info) == committed[node]);
        EXPECT_EQ(info.sequence, 1U);
    }
    cluster.hub.disconnect(0);
    cluster.hub.disconnect(1);
    cluster.stop();
}

void test_failed_update_forces_a_rollback()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    TrainSetup first_batch = setup;
    first_batch.samples = 2;
    (void)run_distributed_training(cluster, first_batch);
    EXPECT_OK(cluster.coordinator.commit());
    const auto committed = cluster.committed_image(0);

    // The Update for the second batch reaches node 1 but not node 2.
    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    const auto input = exact_inputs(6, 2);
    const auto target = exact_targets(4, 2, TargetMode::OneHot);
    EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size())));
    cluster.hub.drop_next(0, 2, kTypeOffset, kTypeOffsetValue(MessageType::Update));
    EXPECT_CODE(cluster.coordinator.apply_updates(1), ErrorCode::Timeout);
    EXPECT_TRUE(cluster.coordinator.needs_abort());
    EXPECT_TRUE(cluster.devices[1]->sram != committed); // node 1 applied the step, node 2 and the coordinator did not

    // abort() rolls every node back to the last committed generation, even when not asked to.
    EXPECT_OK(cluster.coordinator.abort());
    for (std::size_t node = 0; node < 3; ++node) {
        EXPECT_TRUE(cluster.devices[node]->sram == committed);
    }
    // Training continues from the committed weights.
    const auto replay = run_distributed_training(cluster, setup, 2);
    EXPECT_EQ(replay.losses.size(), 6U);
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
}

void test_two_phase_commit_is_all_or_nothing()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    TrainSetup first_batch = setup;
    first_batch.samples = 2;
    (void)run_distributed_training(cluster, first_batch);
    EXPECT_OK(cluster.coordinator.commit());
    std::vector<std::vector<std::byte>> generation1;
    for (std::size_t node = 0; node < 3; ++node) {
        generation1.push_back(cluster.committed_image(node));
    }
    (void)run_distributed_training(cluster, setup, 2);

    // Node 2's flash fails while it writes the new image (phase 1).
    cluster.devices[2]->flash.arm_power_loss(300);
    EXPECT_CODE(cluster.coordinator.commit(), ErrorCode::StorageError);
    EXPECT_EQ(cluster.coordinator.stats().last_error_origin, 2U);
    EXPECT_EQ(cluster.coordinator.generation(), 1U);
    cluster.devices[2]->flash.power_cycle();
    for (std::size_t node = 0; node < 3; ++node) {
        edgeist::CheckpointInfo info;
        EXPECT_TRUE(cluster.committed_image(node, &info) == generation1[node]); // nobody switched
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_EQ(cluster.devices[node]->checkpoints.prepared_sequence(), 0U);
    }
    // A failed commit does not disturb training; the retry succeeds on all nodes.
    EXPECT_TRUE(!cluster.coordinator.needs_abort());
    EXPECT_OK(cluster.coordinator.commit());
    const auto generation = cluster.coordinator.generation();
    EXPECT_TRUE(generation > 1U);
    for (std::size_t node = 0; node < 3; ++node) {
        edgeist::CheckpointInfo info;
        const auto image = cluster.committed_image(node, &info);
        EXPECT_EQ(info.sequence, generation);
        EXPECT_TRUE(image == cluster.devices[0]->sram);
        EXPECT_TRUE(image != generation1[node]);
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
}

void test_interrupted_commit_is_rolled_forward_on_the_next_session()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    (void)run_distributed_training(cluster, setup);

    // Phase 2: the Commit message to node 2 is lost after the coordinator passed its commit point.
    cluster.hub.drop_next(0, 2, kTypeOffset, kTypeOffsetValue(MessageType::Commit));
    EXPECT_CODE(cluster.coordinator.commit(), ErrorCode::Timeout);
    EXPECT_EQ(cluster.coordinator.generation(), 1U);
    edgeist::CheckpointInfo info;
    (void)cluster.committed_image(0, &info);
    EXPECT_EQ(info.sequence, 1U);
    (void)cluster.committed_image(1, &info);
    EXPECT_EQ(info.sequence, 1U);
    (void)cluster.committed_image(2, &info);
    EXPECT_EQ(info.sequence, 0U); // still the factory image, with generation 1 prepared
    const auto trained = cluster.devices[0]->sram;
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();

    // Node 2 reboots: it comes up with the weights of its last committed generation.
    auto& device = *cluster.devices[2];
    EXPECT_OK(device.checkpoints.init());
    EXPECT_EQ(device.checkpoints.prepared_sequence(), 1U);
    EXPECT_OK(device.checkpoints.load_latest(ByteSpan(device.sram.data(), device.sram.size())));
    EXPECT_TRUE(device.sram == device.factory);

    // The next session finds the half-finished commit and completes it.
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    EXPECT_EQ(cluster.coordinator.generation(), 1U);
    EXPECT_TRUE(cluster.committed_image(2, &info) == trained);
    EXPECT_EQ(info.sequence, 1U);
    EXPECT_TRUE(device.sram == trained); // and node 2 runs on the committed weights again
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
}

void test_diverged_generations_are_repaired()
{
    const auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    Cluster cluster(kMlp, make_training_config(setup), { 0, 2, 4 });
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    (void)run_distributed_training(cluster, setup);
    EXPECT_OK(cluster.coordinator.commit());
    const auto trained = cluster.devices[0]->sram;
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();

    // Node 1 is replaced by a board with empty flash; the coordinator lost its flash content as well.
    for (const std::size_t node : { std::size_t { 0 }, std::size_t { 1 } }) {
        auto& device = *cluster.devices[node];
        EXPECT_OK(device.flash.erase(0, device.flash_sectors));
        EXPECT_OK(device.checkpoints.init());
        EXPECT_OK(device.checkpoints.load_latest(ByteSpan(device.sram.data(), device.sram.size())));
        EXPECT_TRUE(device.sram == device.factory);
    }

    // Node 2 still has generation 1 with the complete model: it becomes the source of the repair.
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    EXPECT_EQ(cluster.coordinator.generation(), 2U);
    for (std::size_t node = 0; node < 3; ++node) {
        edgeist::CheckpointInfo info;
        EXPECT_TRUE(cluster.committed_image(node, &info) == trained);
        EXPECT_EQ(info.sequence, 2U);
        EXPECT_TRUE(cluster.devices[node]->sram == trained);
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
}
#endif // EDGEIST_ENABLE_TRAINING

} // namespace

int main()
{
    RUN_TEST(test_frame_encoding_and_validation);
    RUN_TEST(test_peer_table_text);
    RUN_TEST(test_node_configuration_is_validated);
    RUN_TEST(test_distributed_inference_matches_single_device);
    RUN_TEST(test_session_handshake_rejects_mismatched_nodes);
    RUN_TEST(test_requests_outside_a_session_are_refused);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_distributed_training_matches_single_device_and_python);
    RUN_TEST(test_single_node_cluster_and_partial_sync);
    RUN_TEST(test_weights_from_outside_reach_every_node);
    RUN_TEST(test_weight_sync_between_nodes_with_different_buffer_sizes);
    RUN_TEST(test_corrupted_frame_aborts_the_batch_and_training_recovers);
    RUN_TEST(test_node_failure_mid_batch_keeps_committed_weights);
    RUN_TEST(test_failed_update_forces_a_rollback);
    RUN_TEST(test_two_phase_commit_is_all_or_nothing);
    RUN_TEST(test_interrupted_commit_is_rolled_forward_on_the_next_session);
    RUN_TEST(test_diverged_generations_are_repaired);
#endif
    return testsupport::finish("Edgeist distributed");
}
