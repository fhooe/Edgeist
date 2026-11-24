// The echo service of the board firmware (boards/common/network/lwip/edgeist_net_echo.c), run
// on the host against the real lwIP stack over its loopback interface: UDP datagrams and a TCP
// stream larger than every lwIP buffer must come back unchanged.
#include "test_support.hpp"

extern "C" {
#include "edgeist_net_echo.h"
}

#include "lwip/init.h"
#include "lwip/netif.h"
#include "lwip/tcp.h"
#include "lwip/timeouts.h"
#include "lwip/udp.h"

#include <chrono>
#include <cstdint>
#include <vector>

extern "C" u32_t sys_now(void)
{
    static const auto start = std::chrono::steady_clock::now();
    return static_cast<u32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
}

namespace {

constexpr std::uint16_t kPort = 47007;

void poll_stack()
{
    netif_poll_all();
    sys_check_timeouts();
}

template <typename Done>
auto poll_until(Done done, std::uint32_t timeout_ms = 5000) -> bool
{
    const auto start = sys_now();
    while (!done()) {
        poll_stack();
        if (sys_now() - start > timeout_ms) {
            return false;
        }
    }
    return true;
}

auto pattern(std::size_t size, std::uint32_t seed) -> std::vector<std::uint8_t>
{
    std::vector<std::uint8_t> data(size);
    for (auto& byte : data) {
        seed = seed * 1664525U + 1013904223U;
        byte = static_cast<std::uint8_t>(seed >> 24);
    }
    return data;
}

std::vector<std::uint8_t> g_udp_answer;

void udp_answer(void*, struct udp_pcb*, struct pbuf* p, const ip_addr_t*, u16_t)
{
    g_udp_answer.resize(p->tot_len);
    pbuf_copy_partial(p, g_udp_answer.data(), p->tot_len, 0);
    pbuf_free(p);
}

void test_udp_datagrams_come_back()
{
    struct udp_pcb* client = udp_new();
    EXPECT_TRUE(client != nullptr);
    udp_recv(client, udp_answer, nullptr);
    ip_addr_t server;
    IP4_ADDR(ip_2_ip4(&server), 127, 0, 0, 1);
    for (std::uint32_t i = 0; i < 20; ++i) {
        const auto payload = pattern(1 + i * 70, i);
        struct pbuf* p = pbuf_alloc(PBUF_TRANSPORT, static_cast<u16_t>(payload.size()), PBUF_RAM);
        pbuf_take(p, payload.data(), static_cast<u16_t>(payload.size()));
        g_udp_answer.clear();
        EXPECT_TRUE(udp_sendto(client, p, &server, kPort) == ERR_OK);
        pbuf_free(p);
        EXPECT_TRUE(poll_until([] { return !g_udp_answer.empty(); }));
        EXPECT_TRUE(g_udp_answer == payload);
    }
    udp_remove(client);
    std::uint32_t datagrams = 0;
    std::uint32_t bytes = 0;
    edgeist_net_echo_counters(&datagrams, &bytes);
    EXPECT_EQ(datagrams, 20U);
}

struct TcpClient {
    struct tcp_pcb* pcb = nullptr;
    bool connected = false;
    bool closed_by_server = false;
    std::vector<std::uint8_t> received;
};

err_t client_received(void* arg, struct tcp_pcb* pcb, struct pbuf* p, err_t)
{
    auto& client = *static_cast<TcpClient*>(arg);
    if (p == nullptr) {
        client.closed_by_server = true;
        return ERR_OK;
    }
    const auto old = client.received.size();
    client.received.resize(old + p->tot_len);
    pbuf_copy_partial(p, client.received.data() + old, p->tot_len, 0);
    tcp_recved(pcb, p->tot_len);
    pbuf_free(p);
    return ERR_OK;
}

err_t client_connected(void* arg, struct tcp_pcb*, err_t error)
{
    static_cast<TcpClient*>(arg)->connected = error == ERR_OK;
    return ERR_OK;
}

void test_tcp_stream_comes_back()
{
    // 300 KB: far more than TCP_WND and TCP_SND_BUF, so the server has to hold data back.
    const auto payload = pattern(300U * 1024U, 7U);
    for (int round = 0; round < 2; ++round) { // the second round reuses the freed connection slot
        TcpClient client;
        client.pcb = tcp_new();
        tcp_arg(client.pcb, &client);
        tcp_recv(client.pcb, client_received);
        ip_addr_t server;
        IP4_ADDR(ip_2_ip4(&server), 127, 0, 0, 1);
        EXPECT_TRUE(tcp_connect(client.pcb, &server, kPort, client_connected) == ERR_OK);
        EXPECT_TRUE(poll_until([&] { return client.connected; }));

        std::size_t sent = 0;
        EXPECT_TRUE(poll_until(
            [&] {
                while (sent < payload.size()) {
                    const std::size_t room = tcp_sndbuf(client.pcb);
                    const std::size_t length = std::min<std::size_t>({ room, payload.size() - sent, 1000U });
                    if (length == 0 || tcp_write(client.pcb, payload.data() + sent, static_cast<u16_t>(length), TCP_WRITE_FLAG_COPY) != ERR_OK) {
                        break;
                    }
                    sent += length;
                }
                tcp_output(client.pcb);
                return client.received.size() >= payload.size();
            },
            20000));
        EXPECT_TRUE(client.received == payload);

        // Closing our side makes the server close its side.
        EXPECT_TRUE(tcp_close(client.pcb) == ERR_OK);
        EXPECT_TRUE(poll_until([&] { return client.closed_by_server; }));
    }
    std::uint32_t datagrams = 0;
    std::uint32_t bytes = 0;
    edgeist_net_echo_counters(&datagrams, &bytes);
    EXPECT_EQ(bytes, static_cast<std::uint32_t>(2U * payload.size()));
}

} // namespace

int main()
{
    lwip_init(); // adds the loopback interface 127.0.0.1
    EXPECT_TRUE(edgeist_net_echo_start(kPort) == 0);
    RUN_TEST(test_udp_datagrams_come_back);
    RUN_TEST(test_tcp_stream_comes_back);
    return testsupport::finish("Edgeist network echo");
}
