/* Link state of a LAN8742A/LAN8741A PHY with a check of the PHY's own configuration
 * (lan8742_guard.h). */
#include "lan8742_guard.h"

#include <stdio.h>

/* 100BASE-TX and 10BASE-T, full and half duplex; selector field 00001 (IEEE 802.3). */
#define ADVERTISE_ALL \
    (LAN8742_ANAR_100BASE_TX_FD | LAN8742_ANAR_100BASE_TX | LAN8742_ANAR_10BASE_T_FD | LAN8742_ANAR_10BASE_T | 0x0001U)
#define ADVERTISE_CHECKED (ADVERTISE_ALL | LAN8742_ANAR_SELECTOR_FIELD)

static uint32_t g_restores;

int32_t lan8742_guarded_link_state(lan8742_Object_t* phy)
{
    uint32_t control = 0;
    uint32_t advertised = 0;
    if (phy->IO.ReadReg(phy->DevAddr, LAN8742_BCR, &control) < 0
        || phy->IO.ReadReg(phy->DevAddr, LAN8742_ANAR, &advertised) < 0) {
        return LAN8742_STATUS_READ_ERROR;
    }
    if ((control & LAN8742_BCR_SOFT_RESET) != 0U) {
        return LAN8742_STATUS_LINK_DOWN; /* the PHY is resetting itself; look again next time */
    }
    const int configured = (control & LAN8742_BCR_AUTONEGO_EN) != 0U
        && (control & (LAN8742_BCR_POWER_DOWN | LAN8742_BCR_ISOLATE)) == 0U
        && (advertised & ADVERTISE_CHECKED) == ADVERTISE_ALL;
    if (configured) {
        return LAN8742_GetLinkState(phy);
    }
    /* MODE in the special modes register is what the PHY took from its strap pins; it sets the
       defaults of the next soft reset (LAN8742_Init() at the next start). Seen as 000 after the
       PHY was reset on its own, and kept over resets of the board: back to 111, all capable
       with autonegotiation. The PHY address in the same register stays. */
    uint32_t modes = 0;
    if (phy->IO.ReadReg(phy->DevAddr, LAN8742_SMR, &modes) >= 0 && (modes & LAN8742_SMR_MODE) != LAN8742_SMR_MODE) {
        (void)phy->IO.WriteReg(phy->DevAddr, LAN8742_SMR, modes | LAN8742_SMR_MODE);
    }
    if (phy->IO.WriteReg(phy->DevAddr, LAN8742_ANAR, ADVERTISE_ALL) < 0
        || phy->IO.WriteReg(phy->DevAddr, LAN8742_BCR, LAN8742_BCR_AUTONEGO_EN | LAN8742_BCR_RESTART_AUTONEGO) < 0) {
        return LAN8742_STATUS_WRITE_ERROR;
    }
    ++g_restores;
    printf("Network: PHY lost its configuration (control %04lx, advertised %04lx), autonegotiation restarted\r\n",
        (unsigned long)control, (unsigned long)advertised);
    return LAN8742_STATUS_LINK_DOWN;
}

uint32_t lan8742_guard_restores(void)
{
    return g_restores;
}
