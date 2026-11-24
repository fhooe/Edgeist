/* Keil MCBSTM32F200: network interface driver (edgeist_netif.h) for the Ethernet MAC of the
 * STM32F207 and the PHY of the board. Hardware abstraction only, no Edgeist code.
 *
 * The MAC and its DMA are driven on the registers (RM0033 chapter 29), not through the HAL: the
 * Ethernet HAL of the STM32F2 (the old API) resets the PHY and then waits for a link inside
 * HAL_ETH_Init(), and it reads speed and duplex from a vendor register of one particular PHY.
 * The board exists with two PHYs (board version 1.1: ST802RT1A, version 1.2: Micrel
 * KSZ8081RNA), so this driver uses only the IEEE 802.3 registers every PHY has: it finds the PHY
 * by its address, restarts auto-negotiation and takes speed and duplex from what both link
 * partners advertise. Every link check also makes sure the PHY still auto-negotiates
 * (link_state()), and the MAC follows every change of speed or duplex mode.
 *
 * Wiring (the same on both board versions; RMII, AF11): PA1 REF_CLK (50 MHz from the PHY or its
 * oscillator), PA2 MDIO, PA7 CRS_DV, PC1 MDC, PC4 RXD0, PC5 RXD1, PG11 TX_EN, PG13 TXD0,
 * PG14 TXD1.
 *
 * Frames are copied: received frames into pbufs of lwIP's pool, frames to send into one of two
 * transmit buffers. The STM32F2 has no data cache, so the DMA and the CPU see the same memory.
 * The MAC inserts IP, UDP, TCP and ICMP checksums and drops received frames whose checksums are
 * wrong (lwipopts.h: CHECKSUM_BY_HARDWARE). */
#include <stdio.h>
#include <string.h>

#include "board_hal.h"
#include "edgeist_netif.h"
#include "lwip/etharp.h"
#include "lwip/pbuf.h"

#define IFNAME0 'e'
#define IFNAME1 't'

#define RX_DESCRIPTORS 4U
#define TX_DESCRIPTORS 2U
#define BUFFER_BYTES 1536U /* one whole frame (1518 bytes, 1522 with a VLAN tag) */

/* DMA descriptors, normal format, chained (RM0033 section 29.6.7 and 29.6.8). */
typedef struct {
    volatile uint32_t status; /* TDES0 / RDES0 */
    volatile uint32_t control; /* TDES1 / RDES1 */
    uint32_t buffer; /* TDES2 / RDES2 */
    uint32_t next; /* TDES3 / RDES3: next descriptor (chained mode) */
} dma_descriptor_t;

#define DESC_OWN (1UL << 31)
/* Transmit TDES0 */
#define TDES0_IC (1UL << 30)
#define TDES0_LS (1UL << 29)
#define TDES0_FS (1UL << 28)
#define TDES0_CIC_FULL (3UL << 22) /* IP header and payload checksum, pseudo header included */
#define TDES0_TCH (1UL << 20)
#define TDES1_TBS1_MASK 0x1FFFU
/* Receive RDES0 / RDES1 */
#define RDES0_FL_SHIFT 16U
#define RDES0_FL_MASK 0x3FFFU
#define RDES0_ES (1UL << 15)
#define RDES0_FS (1UL << 9)
#define RDES0_LS (1UL << 8)
#define RDES1_RCH (1UL << 14)

/* IEEE 802.3 clause 22 registers and bits. */
#define PHY_BMCR 0U
#define PHY_BMSR 1U
#define PHY_ID1 2U
#define PHY_ID2 3U
#define PHY_ANAR 4U
#define PHY_ANLPAR 5U
#define BMCR_RESET 0x8000U
#define BMCR_AN_ENABLE 0x1000U
#define BMCR_POWER_DOWN 0x0800U
#define BMCR_ISOLATE 0x0400U
#define BMCR_AN_RESTART 0x0200U
#define BMSR_AN_COMPLETE 0x0020U
#define BMSR_LINK 0x0004U
#define AN_100_FULL 0x0100U
#define AN_100_HALF 0x0080U
#define AN_10_FULL 0x0040U
#define AN_10_HALF 0x0020U
#define ANAR_ALL (AN_100_FULL | AN_100_HALF | AN_10_FULL | AN_10_HALF | 0x0001U) /* selector 1: IEEE 802.3 */
#define ANAR_CHECKED (AN_100_FULL | AN_100_HALF | AN_10_FULL | AN_10_HALF | 0x001FU)

/* The link the MAC runs with (0 while stopped). */
#define LINK_UP 1U
#define LINK_100 2U
#define LINK_FULL 4U

#define MDIO_TIMEOUT_MS 10U
#define RESET_TIMEOUT_MS 500U
#define TX_TIMEOUT_MS 20U

static dma_descriptor_t g_rx_descriptors[RX_DESCRIPTORS] __attribute__((aligned(4)));
static dma_descriptor_t g_tx_descriptors[TX_DESCRIPTORS] __attribute__((aligned(4)));
static uint8_t g_rx_buffers[RX_DESCRIPTORS][BUFFER_BYTES] __attribute__((aligned(4)));
static uint8_t g_tx_buffers[TX_DESCRIPTORS][BUFFER_BYTES] __attribute__((aligned(4)));
static uint32_t g_rx_index;
static uint32_t g_tx_index;
static uint32_t g_phy_address;
static uint32_t g_mac_link;

/* What the driver found, for a debugger: the PHY identifier (ID1 << 16 | ID2), its address and
   how often link_state() had to restore its configuration. */
volatile uint32_t board_phy_id;
volatile uint32_t board_phy_address;
volatile uint32_t board_phy_restores;

/* --- Pins and clocks ---------------------------------------------------------------------- */

static void pins_init(void)
{
    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    pin.Alternate = GPIO_AF11_ETH;
    pin.Pin = GPIO_PIN_1 | GPIO_PIN_2 | GPIO_PIN_7; /* REF_CLK, MDIO, CRS_DV */
    HAL_GPIO_Init(GPIOA, &pin);
    pin.Pin = GPIO_PIN_1 | GPIO_PIN_4 | GPIO_PIN_5; /* MDC, RXD0, RXD1 */
    HAL_GPIO_Init(GPIOC, &pin);
    pin.Pin = GPIO_PIN_11 | GPIO_PIN_13 | GPIO_PIN_14; /* TX_EN, TXD0, TXD1 */
    HAL_GPIO_Init(GPIOG, &pin);
}

/* Writes to MACCR, MACFFR and DMAOMR take effect after a few cycles of the MII clocks. */
static void mac_write_delay(void)
{
    const uint32_t start = HAL_GetTick();
    while (HAL_GetTick() - start < 1U) {
    }
}

/* --- PHY bus (MDIO) ----------------------------------------------------------------------- */

static int mdio_wait(void)
{
    const uint32_t start = HAL_GetTick();
    while ((ETH->MACMIIAR & ETH_MACMIIAR_MB) != 0U) {
        if (HAL_GetTick() - start > MDIO_TIMEOUT_MS) {
            return -1;
        }
    }
    return 0;
}

static int phy_read(uint32_t address, uint32_t reg, uint32_t* value)
{
    const uint32_t clock = ETH->MACMIIAR & ETH_MACMIIAR_CR;
    ETH->MACMIIAR = ((address << 11) & ETH_MACMIIAR_PA) | ((reg << 6) & ETH_MACMIIAR_MR) | clock | ETH_MACMIIAR_MB;
    if (mdio_wait() != 0) {
        return -1;
    }
    *value = ETH->MACMIIDR & 0xFFFFU;
    return 0;
}

static int phy_write(uint32_t address, uint32_t reg, uint32_t value)
{
    const uint32_t clock = ETH->MACMIIAR & ETH_MACMIIAR_CR;
    ETH->MACMIIDR = value & 0xFFFFU;
    ETH->MACMIIAR = ((address << 11) & ETH_MACMIIAR_PA) | ((reg << 6) & ETH_MACMIIAR_MR) | clock | ETH_MACMIIAR_MW | ETH_MACMIIAR_MB;
    return mdio_wait();
}

/* The first address that answers with an identifier; -1 if no PHY answers. */
static int phy_find(void)
{
    for (uint32_t address = 0; address < 32U; ++address) {
        uint32_t id1 = 0;
        uint32_t id2 = 0;
        if (phy_read(address, PHY_ID1, &id1) == 0 && phy_read(address, PHY_ID2, &id2) == 0 && id1 != 0xFFFFU && id1 != 0U) {
            g_phy_address = address;
            board_phy_address = address;
            board_phy_id = (id1 << 16) | id2;
            return 0;
        }
    }
    return -1;
}

static int phy_start(void)
{
    if (phy_write(g_phy_address, PHY_BMCR, BMCR_RESET) != 0) {
        return -1;
    }
    const uint32_t start = HAL_GetTick();
    uint32_t bmcr = BMCR_RESET;
    while ((bmcr & BMCR_RESET) != 0U) {
        if (HAL_GetTick() - start > RESET_TIMEOUT_MS || phy_read(g_phy_address, PHY_BMCR, &bmcr) != 0) {
            return -1;
        }
    }
    /* Advertise 10/100, half and full duplex, then negotiate. */
    if (phy_write(g_phy_address, PHY_ANAR, ANAR_ALL) != 0) {
        return -1;
    }
    return phy_write(g_phy_address, PHY_BMCR, BMCR_AN_ENABLE | BMCR_AN_RESTART);
}

/* --- MAC and DMA -------------------------------------------------------------------------- */

static void descriptors_init(void)
{
    for (uint32_t i = 0; i < RX_DESCRIPTORS; ++i) {
        g_rx_descriptors[i].control = RDES1_RCH | BUFFER_BYTES;
        g_rx_descriptors[i].buffer = (uint32_t)g_rx_buffers[i];
        g_rx_descriptors[i].next = (uint32_t)&g_rx_descriptors[(i + 1U) % RX_DESCRIPTORS];
        g_rx_descriptors[i].status = DESC_OWN;
    }
    for (uint32_t i = 0; i < TX_DESCRIPTORS; ++i) {
        g_tx_descriptors[i].control = 0U;
        g_tx_descriptors[i].buffer = (uint32_t)g_tx_buffers[i];
        g_tx_descriptors[i].next = (uint32_t)&g_tx_descriptors[(i + 1U) % TX_DESCRIPTORS];
        g_tx_descriptors[i].status = TDES0_TCH;
    }
    g_rx_index = 0U;
    g_tx_index = 0U;
    ETH->DMARDLAR = (uint32_t)g_rx_descriptors;
    ETH->DMATDLAR = (uint32_t)g_tx_descriptors;
}

static int mac_init(const uint8_t mac[6])
{
    /* RMII must be selected while the MAC is in reset, before its clocks run. */
    __HAL_RCC_SYSCFG_CLK_ENABLE();
    __HAL_RCC_ETHMAC_FORCE_RESET();
    SYSCFG->PMC |= SYSCFG_PMC_MII_RMII_SEL;
    __HAL_RCC_ETHMAC_CLK_ENABLE();
    __HAL_RCC_ETHMACTX_CLK_ENABLE();
    __HAL_RCC_ETHMACRX_CLK_ENABLE();
    __HAL_RCC_ETHMAC_RELEASE_RESET();

    /* The DMA software reset completes only with the 50 MHz reference clock on PA1. */
    ETH->DMABMR |= ETH_DMABMR_SR;
    const uint32_t start = HAL_GetTick();
    while ((ETH->DMABMR & ETH_DMABMR_SR) != 0U) {
        if (HAL_GetTick() - start > RESET_TIMEOUT_MS) {
            return -1;
        }
    }

    /* MDC: HCLK 100..120 MHz / 62 = at most 1.94 MHz. */
    ETH->MACMIIAR = ETH_MACMIIAR_CR_Div62;

    /* Checksum offload; speed and duplex are set when the link comes up. */
    ETH->MACCR = ETH_MACCR_IPCO;
    mac_write_delay();
    ETH->MACFFR = ETH_MACFFR_PAM; /* own address, broadcast and all multicast frames */
    mac_write_delay();
    ETH->MACFCR = 0U;
    ETH->MACA0HR = ((uint32_t)mac[5] << 8) | mac[4];
    ETH->MACA0LR = ((uint32_t)mac[3] << 24) | ((uint32_t)mac[2] << 16) | ((uint32_t)mac[1] << 8) | mac[0];

    /* DMA: fixed bursts of 32 beats, address-aligned; store and forward in both directions
       (needed for the checksum insertion). */
    ETH->DMABMR = ETH_DMABMR_AAB | ETH_DMABMR_FB | ETH_DMABMR_RTPR_1_1 | ETH_DMABMR_PBL_32Beat | ETH_DMABMR_RDP_32Beat | ETH_DMABMR_USP;
    ETH->DMAOMR = ETH_DMAOMR_RSF | ETH_DMAOMR_TSF | ETH_DMAOMR_OSF;
    mac_write_delay();
    ETH->DMAIER = 0U; /* polled */
    descriptors_init();
    return 0;
}

static void mac_start(int speed_100, int full_duplex)
{
    uint32_t maccr = ETH->MACCR & ~(ETH_MACCR_FES | ETH_MACCR_DM);
    if (speed_100) {
        maccr |= ETH_MACCR_FES;
    }
    if (full_duplex) {
        maccr |= ETH_MACCR_DM;
    }
    ETH->MACCR = maccr | ETH_MACCR_TE;
    mac_write_delay();
    ETH->DMAOMR |= ETH_DMAOMR_FTF; /* flush the transmit FIFO */
    const uint32_t start = HAL_GetTick();
    while ((ETH->DMAOMR & ETH_DMAOMR_FTF) != 0U && HAL_GetTick() - start < RESET_TIMEOUT_MS) {
    }
    ETH->MACCR |= ETH_MACCR_RE;
    mac_write_delay();
    ETH->DMASR = 0xFFFFFFFFU; /* clear all status bits (write 1 to clear) */
    ETH->DMAOMR |= ETH_DMAOMR_ST | ETH_DMAOMR_SR;
    ETH->DMARPDR = 0U;
}

static void mac_stop(void)
{
    ETH->DMAOMR &= ~(ETH_DMAOMR_ST | ETH_DMAOMR_SR);
    ETH->MACCR &= ~(ETH_MACCR_TE | ETH_MACCR_RE);
    mac_write_delay();
    /* Restart from the first descriptors on the next link. */
    descriptors_init();
}

/* --- Frames ------------------------------------------------------------------------------- */

static err_t low_level_output(struct netif* netif, struct pbuf* p)
{
    (void)netif;
    if (p->tot_len > BUFFER_BYTES) {
        return ERR_BUF;
    }
    dma_descriptor_t* descriptor = &g_tx_descriptors[g_tx_index];
    const uint32_t start = HAL_GetTick();
    while ((descriptor->status & DESC_OWN) != 0U) {
        if (HAL_GetTick() - start > TX_TIMEOUT_MS) {
            return ERR_IF;
        }
    }
    (void)pbuf_copy_partial(p, (void*)descriptor->buffer, p->tot_len, 0U);
    descriptor->control = p->tot_len & TDES1_TBS1_MASK;
    descriptor->status = DESC_OWN | TDES0_LS | TDES0_FS | TDES0_CIC_FULL | TDES0_TCH;
    __DSB();
    if ((ETH->DMASR & ETH_DMASR_TBUS) != 0U) {
        ETH->DMASR = ETH_DMASR_TBUS;
    }
    ETH->DMATPDR = 0U; /* the DMA looks at the descriptor again */
    g_tx_index = (g_tx_index + 1U) % TX_DESCRIPTORS;
    return ERR_OK;
}

void board_netif_input(struct netif* netif)
{
    for (;;) {
        dma_descriptor_t* descriptor = &g_rx_descriptors[g_rx_index];
        const uint32_t status = descriptor->status;
        if ((status & DESC_OWN) != 0U) {
            break;
        }
        if ((status & (RDES0_FS | RDES0_LS)) == (RDES0_FS | RDES0_LS) && (status & RDES0_ES) == 0U) {
            const uint32_t length = ((status >> RDES0_FL_SHIFT) & RDES0_FL_MASK) - 4U; /* without the CRC */
            struct pbuf* p = pbuf_alloc(PBUF_RAW, (u16_t)length, PBUF_POOL);
            if (p != NULL) {
                (void)pbuf_take(p, (const void*)descriptor->buffer, (u16_t)length);
                if (netif->input(p, netif) != ERR_OK) {
                    pbuf_free(p);
                }
            }
            /* Without a free pbuf the frame is dropped; TCP sends it again. */
        }
        descriptor->status = DESC_OWN; /* back to the DMA */
        g_rx_index = (g_rx_index + 1U) % RX_DESCRIPTORS;
        if ((ETH->DMASR & ETH_DMASR_RBUS) != 0U) {
            ETH->DMASR = ETH_DMASR_RBUS;
            ETH->DMARPDR = 0U; /* the DMA had run out of descriptors: resume */
        }
    }
}

/* --- edgeist_netif.h ---------------------------------------------------------------------- */

err_t board_netif_init(struct netif* netif)
{
    const uint8_t* mac = (const uint8_t*)netif->state;
    pins_init();
    if (mac_init(mac) != 0) {
        printf("Network: the Ethernet MAC does not start (no 50 MHz reference clock from the PHY on PA1?)\r\n");
        return ERR_IF;
    }
    if (phy_find() != 0) {
        printf("Network: no Ethernet PHY answers on MDIO\r\n");
        return ERR_IF;
    }
    printf("Network: PHY %04lx:%04lx at address %lu\r\n", (unsigned long)(board_phy_id >> 16), (unsigned long)(board_phy_id & 0xFFFFU),
        (unsigned long)board_phy_address);
    if (phy_start() != 0) {
        printf("Network: the Ethernet PHY does not reset\r\n");
        return ERR_IF;
    }

    netif->name[0] = IFNAME0;
    netif->name[1] = IFNAME1;
    netif->output = etharp_output;
    netif->linkoutput = low_level_output;
    netif->hwaddr_len = ETH_HWADDR_LEN;
    memcpy(netif->hwaddr, mac, ETH_HWADDR_LEN);
    netif->mtu = 1500U;
    netif->flags |= NETIF_FLAG_BROADCAST | NETIF_FLAG_ETHARP;
    board_netif_link_check(netif);
    return ERR_OK;
}

/* The current link: 0 for none, else LINK_UP with LINK_100 and LINK_FULL as negotiated.
 *
 * The PHY can be reset on its own while the microcontroller keeps running (seen on the
 * NUCLEO-F767ZI, boards/common/drivers/lan8742/inc/lan8742_guard.h); it then works from its
 * strap defaults, possibly without auto-negotiation. If auto-negotiation is off, the PHY is
 * powered down or isolated, or it does not advertise all four modes, this sets that again,
 * restarts auto-negotiation and reports no link until it is done. */
static uint32_t link_state(void)
{
    uint32_t control = 0;
    uint32_t advertised = 0;
    uint32_t status = 0;
    /* The link bit latches a loss until it is read: read BMSR twice for the current state. */
    if (phy_read(g_phy_address, PHY_BMCR, &control) != 0 || phy_read(g_phy_address, PHY_ANAR, &advertised) != 0
        || phy_read(g_phy_address, PHY_BMSR, &status) != 0 || phy_read(g_phy_address, PHY_BMSR, &status) != 0) {
        return 0U; /* the PHY does not answer */
    }
    if ((control & BMCR_RESET) != 0U) {
        return 0U; /* the PHY is resetting itself; look again next time */
    }
    if ((control & BMCR_AN_ENABLE) == 0U || (control & (BMCR_POWER_DOWN | BMCR_ISOLATE)) != 0U
        || (advertised & ANAR_CHECKED) != ANAR_ALL) {
        (void)phy_write(g_phy_address, PHY_ANAR, ANAR_ALL);
        (void)phy_write(g_phy_address, PHY_BMCR, BMCR_AN_ENABLE | BMCR_AN_RESTART);
        ++board_phy_restores;
        printf("Network: PHY lost its configuration (control %04lx, advertised %04lx), auto-negotiation restarted\r\n",
            (unsigned long)control, (unsigned long)advertised);
        return 0U;
    }
    uint32_t partner = 0;
    if ((status & BMSR_LINK) == 0U || (status & BMSR_AN_COMPLETE) == 0U || phy_read(g_phy_address, PHY_ANLPAR, &partner) != 0) {
        return 0U;
    }
    const uint32_t common = advertised & partner;
    if ((common & AN_100_FULL) != 0U) {
        return LINK_UP | LINK_100 | LINK_FULL;
    }
    if ((common & AN_100_HALF) != 0U) {
        return LINK_UP | LINK_100;
    }
    if ((common & AN_10_FULL) != 0U) {
        return LINK_UP | LINK_FULL;
    }
    if ((common & AN_10_HALF) != 0U) {
        return LINK_UP;
    }
    return LINK_UP | LINK_100; /* the partner did not negotiate (parallel detection): 100 Mbit/s, half duplex */
}

/* Follows the PHY: stops the MAC when the link is lost and also when the PHY reports another
 * speed or duplex mode without a lost link in between (it renegotiated between two checks), and
 * starts it with every new link. */
void board_netif_link_check(struct netif* netif)
{
    const uint32_t link = link_state();
    if (link == g_mac_link) {
        return;
    }
    if (g_mac_link != 0U) {
        board_netif_input(netif); /* frames still in the receive ring */
        mac_stop();
        netif_set_down(netif);
        netif_set_link_down(netif);
        g_mac_link = 0U;
    }
    if (link != 0U) {
        mac_start((link & LINK_100) != 0U, (link & LINK_FULL) != 0U);
        g_mac_link = link;
        netif_set_up(netif);
        netif_set_link_up(netif);
    }
}
