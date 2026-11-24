/* NUCLEO-F767ZI: Ethernet MAC (RMII) and LAN8742A PHY as an lwIP network interface.
 *
 * Implements edgeist_netif.h. Hardware abstraction only: it knows nothing about Edgeist or
 * about addresses (boards/common/network/lwip does that).
 *
 * Derived from the ethernetif.c of STMicroelectronics' STM32Cube packages (Copyright (c)
 * STMicroelectronics, licensed under the terms in the LICENSE file of the HAL driver).
 *
 * Zero copy: receive buffers come from an lwIP memory pool and are handed to the ETH DMA;
 * frames are sent straight from the pbufs with HAL_ETH_Transmit() (blocking, so the pbufs
 * are free again when it returns).
 *
 * Data cache of the Cortex-M7: the DMA descriptors and the receive pool are in SRAM2, which
 * board_init() makes non-cacheable (BOARD_DMA_BUFFER). Frames to send live in lwIP's heap
 * in cacheable RAM: their cache lines are cleaned before the DMA reads them.
 *
 * RMII pins (AF11): PA1 REF_CLK, PA2 MDIO, PA7 CRS_DV, PC1 MDC, PC4 RXD0, PC5 RXD1,
 * PG11 TX_EN, PG13 TXD0, PB13 TXD1.
 */
#include <string.h>

#include "board_hal.h"
#include "edgeist_netif.h"
#include "lan8742.h"
#include "lan8742_guard.h"
#include "lwip/etharp.h"
#include "lwip/memp.h"
#include "lwip/pbuf.h"

#define IFNAME0 's'
#define IFNAME1 't'

#define ETH_DMA_TRANSMIT_TIMEOUT 20U
#define ETH_RX_BUFFER_SIZE 1536U /* one whole Ethernet frame per DMA descriptor */
#define ETH_RX_BUFFER_CNT 9U /* must be larger than ETH_RX_DESC_CNT; fits the 16 KiB SRAM2 */

typedef struct {
    struct pbuf_custom pbuf_custom;
    uint8_t buff[(ETH_RX_BUFFER_SIZE + 31U) & ~31U] __ALIGNED(32);
} RxBuff_t;

/* The pool memory goes to the non-cacheable SRAM2: declared with the section before
   LWIP_MEMPOOL_DECLARE defines it. */
extern u8_t memp_memory_RX_POOL_base[] BOARD_DMA_BUFFER;
LWIP_MEMPOOL_DECLARE(RX_POOL, ETH_RX_BUFFER_CNT, sizeof(RxBuff_t), "Zero-copy RX PBUF pool");

static ETH_DMADescTypeDef g_rx_descriptors[ETH_RX_DESC_CNT] BOARD_DMA_BUFFER;
static ETH_DMADescTypeDef g_tx_descriptors[ETH_TX_DESC_CNT] BOARD_DMA_BUFFER;
static ETH_HandleTypeDef g_eth;
static ETH_TxPacketConfigTypeDef g_tx_config;
static uint8_t g_mac[6];
static int g_rx_pool_exhausted;

static lan8742_Object_t g_phy;

/* --- Pins and clocks -------------------------------------------------------------------- */

void HAL_ETH_MspInit(ETH_HandleTypeDef* heth)
{
    if (heth->Instance != ETH) {
        return;
    }
    __HAL_RCC_ETH_CLK_ENABLE(); /* MAC, MACTX, MACRX */
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();

    GPIO_InitTypeDef pin = { 0 };
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    pin.Alternate = GPIO_AF11_ETH;

    pin.Pin = GPIO_PIN_1 | GPIO_PIN_4 | GPIO_PIN_5; /* MDC, RXD0, RXD1 */
    HAL_GPIO_Init(GPIOC, &pin);
    pin.Pin = GPIO_PIN_1 | GPIO_PIN_2 | GPIO_PIN_7; /* REF_CLK, MDIO, CRS_DV */
    HAL_GPIO_Init(GPIOA, &pin);
    pin.Pin = GPIO_PIN_13; /* TXD1 */
    HAL_GPIO_Init(GPIOB, &pin);
    pin.Pin = GPIO_PIN_11 | GPIO_PIN_13; /* TX_EN, TXD0 */
    HAL_GPIO_Init(GPIOG, &pin);
}

/* --- PHY bus ------------------------------------------------------------------------------ */

static int32_t phy_io_init(void)
{
    HAL_ETH_SetMDIOClockRange(&g_eth);
    return 0;
}

static int32_t phy_io_deinit(void)
{
    return 0;
}

static int32_t phy_io_read(uint32_t device, uint32_t reg, uint32_t* value)
{
    return HAL_ETH_ReadPHYRegister(&g_eth, device, reg, value) == HAL_OK ? 0 : -1;
}

static int32_t phy_io_write(uint32_t device, uint32_t reg, uint32_t value)
{
    return HAL_ETH_WritePHYRegister(&g_eth, device, reg, value) == HAL_OK ? 0 : -1;
}

static int32_t phy_io_tick(void)
{
    return (int32_t)HAL_GetTick();
}

static lan8742_IOCtx_t g_phy_io = { phy_io_init, phy_io_deinit, phy_io_write, phy_io_read, phy_io_tick };

/* --- Frames ------------------------------------------------------------------------------- */

static void pbuf_free_custom(struct pbuf* p)
{
    LWIP_MEMPOOL_FREE(RX_POOL, (struct pbuf_custom*)p);
    g_rx_pool_exhausted = 0;
}

void HAL_ETH_RxAllocateCallback(uint8_t** buff)
{
    struct pbuf_custom* p = LWIP_MEMPOOL_ALLOC(RX_POOL);
    if (p != NULL) {
        *buff = (uint8_t*)p + offsetof(RxBuff_t, buff);
        p->custom_free_function = pbuf_free_custom;
        pbuf_alloced_custom(PBUF_RAW, 0, PBUF_REF, p, *buff, ETH_RX_BUFFER_SIZE);
    } else {
        g_rx_pool_exhausted = 1;
        *buff = NULL;
    }
}

void HAL_ETH_RxLinkCallback(void** start, void** end, uint8_t* buff, uint16_t length)
{
    struct pbuf** first = (struct pbuf**)start;
    struct pbuf** last = (struct pbuf**)end;
    struct pbuf* p = (struct pbuf*)(buff - offsetof(RxBuff_t, buff));
    p->next = NULL;
    p->tot_len = 0;
    p->len = length;
    if (*first == NULL) {
        *first = p;
    } else {
        (*last)->next = p;
    }
    *last = p;
    for (p = *first; p != NULL; p = p->next) {
        p->tot_len += length;
    }
}

void HAL_ETH_TxFreeCallback(uint32_t* buff)
{
    (void)buff; /* HAL_ETH_Transmit() is blocking: lwIP still owns the pbuf */
}

static err_t low_level_output(struct netif* netif, struct pbuf* p)
{
    (void)netif;
    ETH_BufferTypeDef buffers[ETH_TX_DESC_CNT];
    memset(buffers, 0, sizeof(buffers));
    uint32_t i = 0;
    for (struct pbuf* q = p; q != NULL; q = q->next) {
        if (i >= ETH_TX_DESC_CNT) {
            return ERR_IF;
        }
        /* The DMA reads RAM, not the data cache: write the frame's cache lines back first. */
        const uint32_t first_line = (uint32_t)q->payload & ~31U;
        SCB_CleanDCache_by_Addr((uint32_t*)first_line, (int32_t)((uint32_t)q->payload + q->len - first_line));
        buffers[i].buffer = q->payload;
        buffers[i].len = q->len;
        if (i > 0U) {
            buffers[i - 1U].next = &buffers[i];
        }
        ++i;
    }
    g_tx_config.Length = p->tot_len;
    g_tx_config.TxBuffer = buffers;
    g_tx_config.pData = p;
    return HAL_ETH_Transmit(&g_eth, &g_tx_config, ETH_DMA_TRANSMIT_TIMEOUT) == HAL_OK ? ERR_OK : ERR_IF;
}

/* --- edgeist_netif.h ---------------------------------------------------------------------- */

err_t board_netif_init(struct netif* netif)
{
    memcpy(g_mac, netif->state, sizeof(g_mac));

    g_eth.Instance = ETH;
    g_eth.Init.MACAddr = g_mac;
    g_eth.Init.MediaInterface = HAL_ETH_RMII_MODE;
    g_eth.Init.TxDesc = g_tx_descriptors;
    g_eth.Init.RxDesc = g_rx_descriptors;
    g_eth.Init.RxBuffLen = ETH_RX_BUFFER_SIZE;
    if (HAL_ETH_Init(&g_eth) != HAL_OK) {
        return ERR_IF;
    }
    memset(&g_tx_config, 0, sizeof(g_tx_config));
    g_tx_config.Attributes = ETH_TX_PACKETS_FEATURES_CSUM | ETH_TX_PACKETS_FEATURES_CRCPAD;
    g_tx_config.ChecksumCtrl = ETH_CHECKSUM_IPHDR_PAYLOAD_INSERT_PHDR_CALC;
    g_tx_config.CRCPadCtrl = ETH_CRC_PAD_INSERT;

    netif->name[0] = IFNAME0;
    netif->name[1] = IFNAME1;
    netif->output = etharp_output;
    netif->linkoutput = low_level_output;
    netif->hwaddr_len = ETH_HWADDR_LEN;
    memcpy(netif->hwaddr, g_mac, sizeof(g_mac));
    netif->mtu = ETH_MAX_PAYLOAD;
    netif->flags |= NETIF_FLAG_BROADCAST | NETIF_FLAG_ETHARP;

    LWIP_MEMPOOL_INIT(RX_POOL);
    if (LAN8742_RegisterBusIO(&g_phy, &g_phy_io) != LAN8742_STATUS_OK || LAN8742_Init(&g_phy) != LAN8742_STATUS_OK) {
        return ERR_IF;
    }
    board_netif_link_check(netif);
    return ERR_OK;
}

void board_netif_input(struct netif* netif)
{
    struct pbuf* p = NULL;
    do {
        p = NULL;
        if (!g_rx_pool_exhausted) {
            (void)HAL_ETH_ReadData(&g_eth, (void**)&p);
        }
        if (p != NULL && netif->input(p, netif) != ERR_OK) {
            pbuf_free(p);
        }
    } while (p != NULL);
}

/* The link the MAC is set to (LAN8742_STATUS_*); LAN8742_STATUS_LINK_DOWN while it is stopped. */
static int32_t g_mac_link = LAN8742_STATUS_LINK_DOWN;

/* Follows the PHY: stops the MAC when the link is lost and also when the PHY reports another
 * speed or duplex mode without a lost link in between (it renegotiated between two checks), and
 * sets the MAC to every new link. lan8742_guarded_link_state() restores a PHY that lost its
 * configuration (lan8742_guard.h). */
void board_netif_link_check(struct netif* netif)
{
    const int32_t state = lan8742_guarded_link_state(&g_phy);
    if (state == g_mac_link || state == LAN8742_STATUS_AUTONEGO_NOTDONE) {
        return; /* nothing changed, or autonegotiation still running */
    }
    if (g_mac_link != LAN8742_STATUS_LINK_DOWN) {
        board_netif_input(netif); /* frames still in the receive ring; keeps it in step with the DMA */
        (void)HAL_ETH_Stop(&g_eth);
        netif_set_down(netif);
        netif_set_link_down(netif);
        g_mac_link = LAN8742_STATUS_LINK_DOWN;
    }
    uint32_t speed = 0;
    uint32_t duplex = 0;
    switch (state) {
    case LAN8742_STATUS_100MBITS_FULLDUPLEX:
        speed = ETH_SPEED_100M;
        duplex = ETH_FULLDUPLEX_MODE;
        break;
    case LAN8742_STATUS_100MBITS_HALFDUPLEX:
        speed = ETH_SPEED_100M;
        duplex = ETH_HALFDUPLEX_MODE;
        break;
    case LAN8742_STATUS_10MBITS_FULLDUPLEX:
        speed = ETH_SPEED_10M;
        duplex = ETH_FULLDUPLEX_MODE;
        break;
    case LAN8742_STATUS_10MBITS_HALFDUPLEX:
        speed = ETH_SPEED_10M;
        duplex = ETH_HALFDUPLEX_MODE;
        break;
    default:
        return; /* no link, or the PHY did not answer */
    }
    ETH_MACConfigTypeDef mac = { 0 };
    (void)HAL_ETH_GetMACConfig(&g_eth, &mac);
    mac.DuplexMode = duplex;
    mac.Speed = speed;
    /* Half duplex: send again after a collision. The HAL default drops the frame, which stalls
       TCP as soon as data flows both ways. */
    mac.RetryTransmission = ENABLE;
    (void)HAL_ETH_SetMACConfig(&g_eth, &mac);
    (void)HAL_ETH_Start(&g_eth);
    g_mac_link = state;
    netif_set_up(netif);
    netif_set_link_up(netif);
}
