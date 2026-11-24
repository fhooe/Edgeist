// Shared cluster harness for tests that run one model over the distributed layer
// (tests/test_optimizer_steps.cpp, tests/test_end_to_end.cpp).
//
// TestCluster builds one device per node: its own SRAM image, simulated flash with a
// CheckpointManager, arena and ModelRuntime. Node 0 is the coordinator and runs on the
// calling thread; every worker serves on a thread of its own. The byte transports are
// given by the test, so the same harness runs over the in-process loopback transport
// (LoopbackLinks) and over TCP sockets on 127.0.0.1 (TcpLinks). Each of the two is
// available when the test links the transport library that it needs:
//
//   edgeist_add_test(name file.cpp LIBS edgeist::distributed edgeist::transport_host_loopback)
//   edgeist_add_test(name file.cpp LIBS edgeist::distributed edgeist::transport_posix_tcp Threads::Threads)
//
// The older test files (test_distributed.cpp, test_graph.cpp, test_recurrent.cpp,
// test_frozen_blocks.cpp, test_posix_tcp.cpp) keep their own, smaller harnesses.
#pragma once

#include "test_support.hpp"

#include "edgeist/distributed/node.hpp"
#include "edgeist/distributed/transport.hpp"

#include <chrono>
#include <memory>
#include <thread>

#if __has_include("edgeist/distributed/host_loopback.hpp")
#include "edgeist/distributed/host_loopback.hpp"
#define EDGEIST_TEST_HAS_LOOPBACK 1
#else
#define EDGEIST_TEST_HAS_LOOPBACK 0
#endif

#if __has_include("edgeist/distributed/posix_tcp.hpp")
#include "edgeist/distributed/posix_tcp.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#define EDGEIST_TEST_HAS_POSIX_TCP 1
#else
#define EDGEIST_TEST_HAS_POSIX_TCP 0
#endif

namespace testsupport {

// The transports of a cluster, one per node, in node order.
using TransportList = std::vector<edgeist::distributed::Transport*>;

#if EDGEIST_TEST_HAS_LOOPBACK
// In-process queues between the nodes; `hub` injects faults (LoopbackHub).
struct LoopbackLinks {
    edgeist::distributed::LoopbackHub hub;
    std::vector<std::unique_ptr<edgeist::distributed::LoopbackTransport>> nodes;

    explicit LoopbackLinks(std::size_t count)
        : hub(static_cast<edgeist::distributed::NodeIndex>(count))
    {
        for (std::size_t i = 0; i < count; ++i) {
            nodes.push_back(std::make_unique<edgeist::distributed::LoopbackTransport>(hub, static_cast<edgeist::distributed::NodeIndex>(i)));
        }
    }

    [[nodiscard]] auto transports() const -> TransportList
    {
        TransportList list;
        for (const auto& node : nodes) {
            list.push_back(node.get());
        }
        return list;
    }
};
#endif

#if EDGEIST_TEST_HAS_POSIX_TCP
// One PosixTcpTransport per node on ports of 127.0.0.1 that the kernel reports as free.
struct TcpLinks {
    std::vector<edgeist::distributed::Peer> peers;
    std::vector<std::unique_ptr<edgeist::distributed::PosixTcpTransport>> nodes;

    explicit TcpLinks(std::size_t count)
    {
        // All probes stay open until every port is chosen, so that no port is handed out twice.
        std::vector<int> probes;
        for (std::size_t i = 0; i < count; ++i) {
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in address {};
            address.sin_family = AF_INET;
            address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            socklen_t length = sizeof(address);
            EXPECT_TRUE(fd >= 0 && ::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
            EXPECT_TRUE(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) == 0);
            peers.push_back(edgeist::distributed::Peer { static_cast<edgeist::distributed::NodeIndex>(i),
                edgeist::distributed::Endpoint { { 127, 0, 0, 1 }, ntohs(address.sin_port) } });
            probes.push_back(fd);
        }
        for (const int fd : probes) {
            (void)::close(fd);
        }
        for (std::size_t i = 0; i < count; ++i) {
            nodes.push_back(std::make_unique<edgeist::distributed::PosixTcpTransport>());
            EXPECT_OK(nodes.back()->init(edgeist::distributed::ClusterConfig { static_cast<edgeist::distributed::NodeIndex>(i),
                edgeist::ConstSpan<edgeist::distributed::Peer>(peers.data(), peers.size()) }));
        }
    }

    [[nodiscard]] auto transports() const -> TransportList
    {
        TransportList list;
        for (const auto& node : nodes) {
            list.push_back(node.get());
        }
        return list;
    }
};
#endif

// One device of a cluster. The flash holds two checkpoint slots for the trainable image.
struct ClusterDevice {
    std::vector<std::byte> factory; // the trainable image the firmware would ship
    std::vector<std::byte> sram; // the working copy that the runtime trains
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;

    ClusterDevice(const BuiltModel& built, std::size_t scratch_bytes)
        : factory(built.trainable)
        , sram(built.trainable)
        , scratch(scratch_bytes)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((built.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(built)))
    {
    }
};

class TestCluster {
public:
    BuiltModel built;
    std::vector<edgeist::PartitionConfig> partitions;
    edgeist::distributed::NodeConfig node_config;
    std::vector<std::unique_ptr<ClusterDevice>> devices;
    edgeist::distributed::Coordinator coordinator;
    std::vector<std::unique_ptr<edgeist::distributed::Worker>> workers;
    std::vector<edgeist::Status> worker_results; // by node index; entry 0 is the coordinator's connect()

    // `starts`: the first layer of every partition, as for make_partitions(). `transports`
    // must outlive the cluster. Every device loads its newest checkpoint (the factory image
    // on a fresh flash) and initialises its runtime for its partition.
    TestCluster(BuiltModel model, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts, TransportList transports,
        std::size_t scratch_bytes = 1U << 20U)
        : built(std::move(model))
        , partitions(make_partitions(starts))
        , transports_(std::move(transports))
    {
        node_config.partitions = edgeist::ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 2000;
        node_config.flash_timeout_ms = 2000;
        worker_results.assign(starts.size(), edgeist::Status::success());
        if (transports_.size() != starts.size()) {
            fail("one transport per partition", __FILE__, __LINE__);
            return;
        }
        for (std::size_t i = 0; i < starts.size(); ++i) {
            devices.push_back(std::make_unique<ClusterDevice>(built, scratch_bytes));
            auto& device = *devices.back();
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(edgeist::ByteSpan(device.sram.data(), device.sram.size())));
            EXPECT_OK(init_runtime(i, config));
            const edgeist::ByteSpan image(device.sram.data(), device.sram.size());
            if (i == 0U) {
                EXPECT_OK(coordinator.init(*transports_[i], device.runtime, image, node_config, device.arena, &device.checkpoints));
            } else {
                workers.push_back(std::make_unique<edgeist::distributed::Worker>());
                EXPECT_OK(workers.back()->init(*transports_[i], device.runtime, image, node_config, device.arena, &device.checkpoints));
            }
        }
    }

    TestCluster(const TestCluster&) = delete;
    auto operator=(const TestCluster&) -> TestCluster& = delete;

    ~TestCluster() { stop(); }

    [[nodiscard]] auto init_runtime(std::size_t index, const edgeist::TrainingConfig& config) -> edgeist::Status
    {
        auto& device = *devices[index];
        return device.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, device.storage, device.arena, config,
            partitions[index]);
    }

    // Connects every node and lets the workers serve. The workers are started with the
    // highest index first: over TCP a node connects to the nodes below it and retries
    // until they listen.
    void start()
    {
        for (std::size_t i = workers.size(); i-- > 0;) {
            threads_.emplace_back([this, i] {
                auto status = transports_[i + 1U]->connect(5000);
                if (status.ok()) {
                    status = workers[i]->serve(5000);
                }
                worker_results[i + 1U] = status;
            });
        }
        worker_results[0] = transports_[0]->connect(5000);
        EXPECT_OK(worker_results[0]);
    }

    // Ends the session if it is still open and waits for the worker threads.
    void stop()
    {
        if (coordinator.session_active()) {
            (void)coordinator.end_session();
        }
        for (auto& thread : threads_) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads_.clear();
    }

    // stop(), and every worker has ended its session without having reported an error.
    void stop_and_expect_clean_workers()
    {
        stop();
        for (std::size_t i = 1; i < worker_results.size(); ++i) {
            EXPECT_OK(worker_results[i]);
            EXPECT_EQ(workers[i - 1U]->stats().errors_reported, 0U);
        }
    }

    // What a freshly booted device would load from its flash.
    [[nodiscard]] auto committed_image(std::size_t index, edgeist::CheckpointInfo* info = nullptr) -> std::vector<std::byte>
    {
        auto& device = *devices[index];
        edgeist::CheckpointManager fresh(device.flash, edgeist::ConstByteSpan(device.factory.data(), device.factory.size()),
            edgeist::model_fingerprint(model_span(built)));
        EXPECT_OK(fresh.init());
        std::vector<std::byte> image(device.factory.size());
        EXPECT_OK(fresh.load_latest(edgeist::ByteSpan(image.data(), image.size()), info));
        return image;
    }

private:
    TransportList transports_;
    std::vector<std::thread> threads_;
};

} // namespace testsupport
