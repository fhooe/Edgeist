// The stream of the board firmware (edgeist_net.h, boards/common/network/sockets/edgeist_net_stream.c)
// with the POSIX seam of the Linux boards, over the loopback interface: a client gets the newest
// message when it connects and then every new one, whole; a client that does not read holds up
// neither the sender nor another client, and afterwards gets the message it had begun and then the
// newest, skipping those in between; a fifth client finds its connection closed; the announcement
// names the stream; and boards/common/tools/camera_stream.py receives frames as the camera
// application sends them and writes the pixels unchanged into PNG files.
#include "test_support.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "edgeist_net.h"
#include "edgeist_net_sockets.h"

#ifndef EDGEIST_BOARD_TOOLS_DIR
#define EDGEIST_BOARD_TOOLS_DIR "boards/common/tools"
#endif

namespace {

using namespace testsupport;
using Clock = std::chrono::steady_clock;

std::uint16_t g_port = 0;

// A port that is free now: the one the kernel picks for port 0.
auto free_port() -> std::uint16_t
{
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(address);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0
        || ::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
        address.sin_port = htons(47913);
    }
    ::close(fd);
    return ntohs(address.sin_port);
}

auto connect_client() -> int
{
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in address {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(g_port);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

// Reads `size` bytes; false at the end of the connection or after `timeout_ms` without data.
auto read_exact(int fd, std::uint8_t* data, std::size_t size, int timeout_ms) -> bool
{
    std::size_t done = 0;
    while (done < size) {
        pollfd ready { fd, POLLIN, 0 };
        if (::poll(&ready, 1, timeout_ms) <= 0) {
            return false;
        }
        const ssize_t got = ::recv(fd, data + done, size - done, 0);
        if (got <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(got);
    }
    return true;
}

// A test message: its number and the length of its body (4 bytes each), then bytes that follow from
// the number.
auto pattern(std::uint32_t number, std::size_t i) -> std::uint8_t
{
    return static_cast<std::uint8_t>(number * 31U + i * 7U + (i >> 9U));
}

auto send_message(std::uint32_t number, std::size_t body_bytes) -> unsigned
{
    std::uint8_t head[8];
    const auto length = static_cast<std::uint32_t>(body_bytes);
    std::memcpy(head, &number, 4);
    std::memcpy(head + 4, &length, 4);
    std::vector<std::uint8_t> body(body_bytes);
    for (std::size_t i = 0; i < body_bytes; ++i) {
        body[i] = pattern(number, i);
    }
    return edgeist_net_stream_send(head, sizeof(head), body.data(), body.size());
}

// Reads one message into `number`; false if it did not come whole or a byte is wrong.
auto read_message(int fd, std::uint32_t* number, int timeout_ms = 10000) -> bool
{
    std::uint8_t head[8];
    if (!read_exact(fd, head, sizeof(head), timeout_ms)) {
        return false;
    }
    std::uint32_t length = 0;
    std::memcpy(number, head, 4);
    std::memcpy(&length, head + 4, 4);
    std::vector<std::uint8_t> body(length);
    if (!read_exact(fd, body.data(), body.size(), timeout_ms)) {
        return false;
    }
    for (std::size_t i = 0; i < body.size(); ++i) {
        if (body[i] != pattern(*number, i)) {
            return false;
        }
    }
    return true;
}

// The stream takes a client (and notices one that left) within its wait of 50 ms.
auto wait_for_clients(unsigned count) -> bool
{
    const auto end = Clock::now() + std::chrono::seconds(10);
    while (edgeist_net_stream_clients() != count && Clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return edgeist_net_stream_clients() == count;
}

void test_open()
{
    EXPECT_EQ(edgeist_net_stream_clients(), 0U);
    EXPECT_EQ(send_message(1, 16), 0U); // no stream: dropped
    char text[40] = "x";
    edgeist_net_stream_describe(text, sizeof(text));
    EXPECT_TRUE(std::string(text).empty());
    EXPECT_EQ(edgeist_net_stream_open("camera", 0), -1);
    g_port = free_port();
    EXPECT_EQ(edgeist_net_stream_open("my camera:1", g_port), 0); // letters, digits, '-' and '_' stay
    EXPECT_EQ(edgeist_net_stream_open("camera", g_port), 0); // open already
    EXPECT_EQ(edgeist_net_stream_open("camera", static_cast<std::uint16_t>(g_port ^ 1U)), -1); // another port
    edgeist_net_stream_describe(text, sizeof(text));
    EXPECT_TRUE(std::string(text) == " stream=mycamera1:" + std::to_string(g_port));
}

void test_newest_then_every_new_one()
{
    EXPECT_EQ(send_message(1, 1000), 0U); // nobody listens: kept as the newest
    const int client = connect_client();
    EXPECT_TRUE(client >= 0);
    EXPECT_TRUE(wait_for_clients(1));
    std::uint32_t number = 0;
    EXPECT_TRUE(read_message(client, &number));
    EXPECT_EQ(number, 1U); // the newest, at once
    for (std::uint32_t k = 2; k <= 5; ++k) {
        EXPECT_EQ(send_message(k, 70000), 1U);
        EXPECT_TRUE(read_message(client, &number));
        EXPECT_EQ(number, k);
    }
    ::close(client);
    EXPECT_TRUE(wait_for_clients(0));
}

void test_a_slow_client_skips()
{
    // Messages of 2 MiB: ten are far more than the buffers of a loopback connection hold, so a
    // client that does not read stops taking bytes after a few.
    constexpr std::size_t kBig = 2U << 20U;
    const int slow = connect_client();
    const int fast = connect_client();
    EXPECT_TRUE(slow >= 0 && fast >= 0);
    EXPECT_TRUE(wait_for_clients(2));
    std::uint32_t number = 0;
    EXPECT_TRUE(read_message(fast, &number));
    EXPECT_EQ(number, 5U); // the newest of the last test
    double longest_ms = 0.0;
    for (std::uint32_t k = 10; k < 20; ++k) {
        const auto start = Clock::now();
        EXPECT_EQ(send_message(k, kBig), 2U);
        longest_ms = std::max(longest_ms, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        EXPECT_TRUE(read_message(fast, &number));
        EXPECT_EQ(number, k); // the fast client gets each one: the slow one does not hold it up
    }
    std::printf("  longest send of a message to a slow and a fast client: %.1f ms\n", longest_ms);
    // Building and copying 2 MiB on a Raspberry Pi Zero; never waiting for the slow client.
    EXPECT_TRUE(longest_ms < 2000.0);
    // Now the slow client reads: the message it had begun first, then the newest; whole messages
    // in rising order, with those in between skipped.
    std::vector<std::uint32_t> got;
    while (read_message(slow, &number, 2000)) {
        got.push_back(number);
    }
    std::printf("  the slow client got:");
    for (const auto n : got) {
        std::printf(" %u", static_cast<unsigned>(n));
    }
    std::printf("\n");
    EXPECT_TRUE(!got.empty() && got.front() == 5U && got.back() == 19U);
    EXPECT_TRUE(got.size() < 11U);
    EXPECT_TRUE(std::is_sorted(got.begin(), got.end()) && std::adjacent_find(got.begin(), got.end()) == got.end());
    ::close(slow);
    ::close(fast);
    EXPECT_TRUE(wait_for_clients(0));
}

void test_four_clients_at_most()
{
    std::vector<int> clients;
    for (unsigned k = 0; k < EDGEIST_NET_STREAM_CLIENTS; ++k) {
        clients.push_back(connect_client());
    }
    EXPECT_TRUE(wait_for_clients(EDGEIST_NET_STREAM_CLIENTS));
    const int fifth = connect_client(); // the kernel takes the connection, the stream closes it
    EXPECT_TRUE(fifth >= 0);
    pollfd ready { fifth, POLLIN, 0 };
    std::uint8_t byte = 0;
    EXPECT_TRUE(::poll(&ready, 1, 5000) == 1 && ::recv(fifth, &byte, 1, 0) == 0);
    EXPECT_EQ(edgeist_net_stream_clients(), EDGEIST_NET_STREAM_CLIENTS);
    ::close(fifth);
    // These four close with the newest message (2 MiB) unread: the stream gets an error (reset)
    // when it sends on, which must not end the program (MSG_NOSIGNAL).
    for (const int fd : clients) {
        ::close(fd);
    }
    EXPECT_TRUE(wait_for_clients(0));
}

// A frame as boards/common/app/app_camera.cpp sends it: a line of JSON, then the pixels.
auto camera_pixel(std::uint32_t frame, std::size_t i) -> std::uint8_t
{
    return static_cast<std::uint8_t>(frame * 13U + i * 5U);
}

void send_camera_frame(std::uint32_t frame)
{
    constexpr unsigned kWidth = 8;
    constexpr unsigned kHeight = 6;
    std::vector<std::uint8_t> pixels(kWidth * kHeight * 3U);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = camera_pixel(frame, i);
    }
    char head[400];
    const int length = std::snprintf(head, sizeof(head),
        "{\"stream\":\"camera\",\"board\":\"TEST\",\"camera\":\"fake\",\"frame\":%u,\"classified\":%u,\"time_ms\":%u,"
        "\"inference_ms\":12,\"width\":%u,\"height\":%u,\"format\":\"rgb8\",\"bytes\":%u,"
        "\"top\":[{\"class\":285,\"name\":\"Egyptian cat\",\"p\":0.7470},{\"class\":281,\"name\":\"tabby, \\\"tabby cat\\\"\",\"p\":0.1000}],"
        "\"label\":-1,\"generation\":0}\n",
        static_cast<unsigned>(frame), static_cast<unsigned>(frame), static_cast<unsigned>(frame * 100U), kWidth, kHeight,
        static_cast<unsigned>(pixels.size()));
    (void)edgeist_net_stream_send(head, static_cast<std::size_t>(length), pixels.data(), pixels.size());
}

// Decodes every frame-<n>.png of a directory (PNG, zlib, filter 0) and compares its pixels with those
// sent for frame n; prints the frames it checked.
constexpr const char* kCheckPng = R"(import os, struct, sys, zlib
folder = sys.argv[1]
checked = []
for name in sorted(os.listdir(folder)):
    if not (name.startswith("frame-") and name.endswith(".png")):
        continue
    frame = int(name[6:-4])
    data = open(os.path.join(folder, name), "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", name
    position, idat = 8, b""
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position:position + 8])
        body = data[position + 8:position + 8 + length]
        if kind == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", body[:10])
            assert (depth, colour) == (8, 2), name
        elif kind == b"IDAT":
            idat += body
        position += 12 + length
    raw = zlib.decompress(idat)
    stride = 1 + width * 3
    assert len(raw) == height * stride and all(raw[y * stride] == 0 for y in range(height)), name
    pixels = b"".join(raw[y * stride + 1:(y + 1) * stride] for y in range(height))
    assert pixels == bytes((frame * 13 + i * 5) % 256 for i in range(width * height * 3)), name
    checked.append(frame)
print("png frames", checked)
sys.exit(0 if len(checked) == 2 and os.path.exists(os.path.join(folder, "latest.png")) else 1)
)";

void test_camera_stream_tool()
{
    const std::string folder = unique_temp_path("camera_stream", "");
    const std::string checker = unique_temp_path("check_png", ".py");
    std::FILE* file = std::fopen(checker.c_str(), "w");
    EXPECT_TRUE(file != nullptr);
    if (file == nullptr) {
        return;
    }
    std::fputs(kCheckPng, file);
    std::fclose(file);
    send_camera_frame(100); // the newest when the program connects, not a test message from before
    std::atomic<bool> done { false };
    std::thread camera([&done] {
        for (std::uint32_t frame = 101; !done; ++frame) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            send_camera_frame(frame);
        }
    });
    const std::string python = std::string("timeout " EDGEIST_PYTHON_TIMEOUT " \"") + EDGEIST_PYTHON_EXECUTABLE + "\" ";
    const std::string receive = python + "\"" EDGEIST_BOARD_TOOLS_DIR "/camera_stream.py\" 127.0.0.1 --port " + std::to_string(g_port)
        + " --count 2 --timeout 20 --out \"" + folder + "\"";
    const int received = std::system(receive.c_str());
    done = true;
    camera.join();
    EXPECT_EQ(received, 0);
    EXPECT_EQ(std::system((python + "\"" + checker + "\" \"" + folder + "\"").c_str()), 0);
    EXPECT_EQ(std::system(("rm -rf \"" + folder + "\" \"" + checker + "\"").c_str()), 0);
    EXPECT_TRUE(wait_for_clients(0));
}

} // namespace

int main()
{
    RUN_TEST(test_open);
    RUN_TEST(test_newest_then_every_new_one);
    RUN_TEST(test_a_slow_client_skips);
    RUN_TEST(test_four_clients_at_most);
    RUN_TEST(test_camera_stream_tool);
    return testsupport::finish("Edgeist stream of the network layer");
}
