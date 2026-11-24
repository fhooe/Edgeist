/* FRDM-MCXN947: ENET0 (RMII) and the LAN8741A PHY as an lwIP network interface.
 *
 * Implements edgeist_netif.h on the MCUXpresso SDK ENET driver (drivers/mcux_enet, a
 * Synopsys QoS MAC). Hardware abstraction only: no Edgeist code, no address management.
 *
 * Copy mode, polled, no interrupts: received frames are copied out of four static receive
 * buffers into pbufs; a frame to send is copied into one static transmit buffer and sent
 * with ENET_SendFrame(), then the descriptor is reclaimed before returning (like the
 * blocking transmit of the ST boards). IP, UDP, TCP and ICMP checksums are inserted by the
 * MAC (kENET_TxOffloadAll), as lwipopts.h expects. The MCXN947 has no data cache.
 *
 * The PHY is driven by the LAN8742 driver shared with the ST boards (boards/common/drivers):
 * the LAN8741A has the same registers for reset, auto-negotiation and link state.
 *
 * Pins (ALT9 on PORT1): P1_4 TX_CLK (50 MHz RMII reference from the PHY), P1_5 TXEN,
 * P1_6 TXD0, P1_7 TXD1, P1_13 RXDV, P1_14 RXD0, P1_15 RXD1, P1_20 MDC, P1_21 MDIO.
 * No jumper change is needed for Ethernet (tested on 2026-11-19; NXP's SDK readmes name a
 * JP13 that the board revision of UM12018 Rev. 2.0 does not have).
 */
#include <string.h>

#include "board_hal.h"
#include "edgeist_board.h"
#include "edgeist_netif.h"
#include "fsl_enet.h"
#include "lan8742.h"
#include "lan8742_guard.h"
#include "lwip/etharp.h"
#include "lwip/pbuf.h"

#define IFNAME0 'n'
#define IFNAME1 'x'

#define ENET_BASE ENET0
#define ENET_REF_CLOCK_HZ 50000000U /* RMII reference clock from the PHY */
#define RX_BD_COUNT 4U
#define TX_BD_COUNT 4U
#define BUFFER_BYTES 1536U /* ENET_FRAME_MAX_FRAMELEN (1518) rounded up */
#define TX_TIMEOUT_MS 20U

static enet_rx_bd_struct_t g_rx_descriptors[RX_BD_COUNT] __attribute__((aligned(ENET_BUFF_ALIGNMENT)));
static enet_tx_bd_struct_t g_tx_descriptors[TX_BD_COUNT] __attribute__((aligned(ENET_BUFF_ALIGNMENT)));
static uint8_t g_rx_buffers[RX_BD_COUNT][BUFFER_BYTES] __attribute__((aligned(ENET_BUFF_ALIGNMENT)));
static uint32_t g_rx_buffer_addresses[RX_BD_COUNT];
static uint8_t g_tx_buffer[BUFFER_BYTES] __attribute__((aligned(ENET_BUFF_ALIGNMENT)));
static enet_tx_reclaim_info_t g_tx_dirty[TX_BD_COUNT];
static enet_handle_t g_handle;
static enet_config_t g_config;
static uint8_t g_mac[6];
static lan8742_Object_t g_phy;
static int g_started;

/* --- Pins, clocks, PHY bus --------------------------------------------------------------- */

static void enet_hardware_init(void)
{
    CLOCK_EnableClock(kCLOCK_Port1);
    PORT_DisableEFTDetectInterrupts(PORT1, 0x30E0F0U); /* as the SDK examples: no fast-transient filter on the ENET pins */
    static const uint8_t pins[] = { 4U, 5U, 6U, 7U, 13U, 14U, 15U, 20U, 21U };
    for (unsigned i = 0; i < sizeof(pins); ++i) {
        board_pin_mux(PORT1, pins[i], 9U);
    }
    CLOCK_AttachClk(kNONE_to_ENETRMII); /* RMII: reference clock comes in on TX_CLK */
    CLOCK_EnableClock(kCLOCK_Enet);
    SYSCON0->PRESETCTRL2 = SYSCON_PRESETCTRL2_ENET_RST_MASK;
    SYSCON0->PRESETCTRL2 &= ~SYSCON_PRESETCTRL2_ENET_RST_MASK;
    ENET_SetSMI(ENET_BASE, CLOCK_GetCoreSysClkFreq());
}

static int32_t phy_io_init(void)
{
    return 0;
}

static int32_t phy_io_deinit(void)
{
    return 0;
}

static int32_t phy_io_read(uint32_t device, uint32_t reg, uint32_t* value)
{
    uint16_t data = 0;
    if (ENET_MDIORead(ENET_BASE, (uint8_t)device, (uint8_t)reg, &data) != kStatus_Success) {
        return -1;
    }
    *value = data;
    return 0;
}

static int32_t phy_io_write(uint32_t device, uint32_t reg, uint32_t value)
{
    return ENET_MDIOWrite(ENET_BASE, (uint8_t)device, (uint8_t)reg, (uint16_t)value) == kStatus_Success ? 0 : -1;
}

static int32_t phy_io_tick(void)
{
    return (int32_t)board_millis();
}

static lan8742_IOCtx_t g_phy_io = { phy_io_init, phy_io_deinit, phy_io_write, phy_io_read, phy_io_tick };

/* --- Frames ------------------------------------------------------------------------------- */

static void enet_callback(ENET_Type* base, enet_handle_t* handle, enet_event_t event, uint8_t channel, enet_tx_reclaim_info_t* info,
    void* param)
{
    (void)base;
    (void)handle;
    (void)event;
    (void)channel;
    (void)info;
    (void)param;
}

static err_t low_level_output(struct netif* netif, struct pbuf* p)
{
    (void)netif;
    if (p->tot_len > BUFFER_BYTES) {
        return ERR_BUF;
    }
    (void)pbuf_copy_partial(p, g_tx_buffer, p->tot_len, 0);
    enet_buffer_struct_t buffer = { g_tx_buffer, p->tot_len };
    enet_tx_frame_struct_t frame;
    memset(&frame, 0, sizeof(frame));
    frame.txBuffArray = &buffer;
    frame.txBuffNum = 1;
    frame.txConfig.txOffloadOps = kENET_TxOffloadAll;
    const uint32_t start = board_millis();
    status_t status = ENET_SendFrame(ENET_BASE, &g_handle, &frame, 0);
    while (status == kStatus_ENET_TxFrameBusy && board_millis() - start < TX_TIMEOUT_MS) {
        ENET_ReclaimTxDescriptor(ENET_BASE, &g_handle, 0);
        status = ENET_SendFrame(ENET_BASE, &g_handle, &frame, 0);
    }
    if (status != kStatus_Success) {
        return ERR_IF;
    }
    /* The one transmit buffer is reused by the next frame: wait until the DMA is done with it. */
    while (g_handle.txBdRing[0].txDescUsed > 0U && board_millis() - start < TX_TIMEOUT_MS) {
        ENET_ReclaimTxDescriptor(ENET_BASE, &g_handle, 0);
    }
    return ERR_OK;
}

/* --- edgeist_netif.h ---------------------------------------------------------------------- */

err_t board_netif_init(struct netif* netif)
{
    memcpy(g_mac, netif->state, sizeof(g_mac));
    enet_hardware_init();

    if (LAN8742_RegisterBusIO(&g_phy, &g_phy_io) != LAN8742_STATUS_OK || LAN8742_Init(&g_phy) != LAN8742_STATUS_OK) {
        return ERR_IF;
    }

    for (unsigned i = 0; i < RX_BD_COUNT; ++i) {
        g_rx_buffer_addresses[i] = (uint32_t)g_rx_buffers[i];
    }
    enet_buffer_config_t buffers = {
        RX_BD_COUNT,
        TX_BD_COUNT,
        &g_tx_descriptors[0],
        &g_tx_descriptors[0],
        &g_tx_dirty[0],
        &g_rx_descriptors[0],
        &g_rx_descriptors[RX_BD_COUNT],
        &g_rx_buffer_addresses[0],
        BUFFER_BYTES,
    };
    ENET_GetDefaultConfig(&g_config); /* RMII, 100 Mbit/s full duplex until the PHY says otherwise */
    ENET_Init(ENET_BASE, &g_config, g_mac, ENET_REF_CLOCK_HZ);
    if (ENET_DescriptorInit(ENET_BASE, &g_config, &buffers) != kStatus_Success) {
        return ERR_IF;
    }
    ENET_CreateHandler(ENET_BASE, &g_handle, &g_config, &buffers, enet_callback, NULL);

    netif->name[0] = IFNAME0;
    netif->name[1] = IFNAME1;
    netif->output = etharp_output;
    netif->linkoutput = low_level_output;
    netif->hwaddr_len = ETH_HWADDR_LEN;
    memcpy(netif->hwaddr, g_mac, sizeof(g_mac));
    netif->mtu = 1500;
    netif->flags |= NETIF_FLAG_BROADCAST | NETIF_FLAG_ETHARP;

    board_netif_link_check(netif);
    return ERR_OK;
}

void board_netif_input(struct netif* netif)
{
    for (;;) {
        uint32_t length = 0;
        const status_t status = ENET_GetRxFrameSize(ENET_BASE, &g_handle, &length, 0);
        if (status == kStatus_ENET_RxFrameEmpty) {
            return;
        }
        if (status != kStatus_Success || length == 0U) {
            (void)ENET_ReadFrame(ENET_BASE, &g_handle, NULL, 0, 0, NULL); /* drop a broken frame */
            continue;
        }
        struct pbuf* p = pbuf_alloc(PBUF_RAW, (u16_t)length, PBUF_RAM);
        if (p == NULL) {
            (void)ENET_ReadFrame(ENET_BASE, &g_handle, NULL, 0, 0, NULL); /* no memory: drop it */
            continue;
        }
        /* PBUF_RAM is one contiguous buffer. */
        if (ENET_ReadFrame(ENET_BASE, &g_handle, (uint8_t*)p->payload, length, 0, NULL) != kStatus_Success
            || netif->input(p, netif) != ERR_OK) {
            pbuf_free(p);
        }
    }
}

/* The link the MAC is set to (LAN8742_STATUS_*); LAN8742_STATUS_LINK_DOWN while there is none. */
static int32_t g_mac_link = LAN8742_STATUS_LINK_DOWN;

/* Follows the PHY: takes the interface down when the link is lost and also when the PHY reports
 * another speed or duplex mode without a lost link in between (it renegotiated between two
 * checks), and sets the MAC to every new link. lan8742_guarded_link_state() restores a PHY that
 * lost its configuration (lan8742_guard.h). */
void board_netif_link_check(struct netif* netif)
{
    const int32_t state = lan8742_guarded_link_state(&g_phy);
    if (state == g_mac_link || state == LAN8742_STATUS_AUTONEGO_NOTDONE) {
        return; /* nothing changed, or auto-negotiation still running */
    }
    if (g_mac_link != LAN8742_STATUS_LINK_DOWN) {
        netif_set_down(netif); /* the MAC keeps running; it gets the new speed below or on the next link */
        netif_set_link_down(netif);
        g_mac_link = LAN8742_STATUS_LINK_DOWN;
    }
    enet_mii_speed_t speed = kENET_MiiSpeed100M;
    enet_mii_duplex_t duplex = kENET_MiiFullDuplex;
    switch (state) {
    case LAN8742_STATUS_100MBITS_FULLDUPLEX:
        break;
    case LAN8742_STATUS_100MBITS_HALFDUPLEX:
        duplex = kENET_MiiHalfDuplex;
        break;
    case LAN8742_STATUS_10MBITS_FULLDUPLEX:
        speed = kENET_MiiSpeed10M;
        break;
    case LAN8742_STATUS_10MBITS_HALFDUPLEX:
        speed = kENET_MiiSpeed10M;
        duplex = kENET_MiiHalfDuplex;
        break;
    default:
        return; /* no link, or the PHY did not answer */
    }
    ENET_SetMII(ENET_BASE, speed, duplex);
    if (!g_started) {
        ENET_StartRxTx(ENET_BASE, 1, 1);
        g_started = 1;
    }
    g_mac_link = state;
    netif_set_up(netif);
    netif_set_link_up(netif);
}
