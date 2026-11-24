/* lwIP configuration for the host test of the lwip_tcp transport: no OS, IPv4, TCP over
 * the loopback interface only. TCP sizes match the STM32H563ZI firmware. */
#ifndef EDGEIST_TEST_LWIPOPTS_H
#define EDGEIST_TEST_LWIPOPTS_H

#define NO_SYS 1
#define SYS_LIGHTWEIGHT_PROT 0
#define LWIP_NETCONN 0
#define LWIP_SOCKET 0

#define MEM_ALIGNMENT 8
#define MEM_SIZE (64 * 1024)
#define MEMP_NUM_TCP_PCB 16
#define MEMP_NUM_TCP_PCB_LISTEN 4
#define MEMP_NUM_TCP_SEG 64
#define PBUF_POOL_SIZE 64
#define PBUF_POOL_BUFSIZE 1536

#define LWIP_IPV4 1
#define LWIP_IPV6 0
#define LWIP_ARP 0
#define LWIP_ETHERNET 0
#define LWIP_ICMP 1
#define LWIP_DHCP 0
#define LWIP_UDP 1 /* the echo service test (test_net_echo.cpp) */
#define LWIP_RAW 0
#define LWIP_DNS 0
#define LWIP_STATS 0

#define LWIP_TCP 1
/* Keepalive probes on the cluster streams (lwip_tcp transport, LwipTcpOptions). */
#define LWIP_TCP_KEEPALIVE 1
#define TCP_MSS (1500 - 40)
#define TCP_SND_BUF (4 * TCP_MSS)
#define TCP_WND (4 * TCP_MSS)
#define TCP_SND_QUEUELEN 16

/* Loopback interface, delivered by netif_poll_all() from the test's poll hook. */
#define LWIP_HAVE_LOOPIF 1
#define LWIP_NETIF_LOOPBACK 1
#define LWIP_LOOPBACK_MAX_PBUFS 64

#endif
