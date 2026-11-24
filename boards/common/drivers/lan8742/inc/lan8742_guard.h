/* Link state of a LAN8742A/LAN8741A PHY with a check of the PHY's own configuration.
 *
 * Edgeist addition next to ST's LAN8742 component, shared by the boards with this PHY
 * (NUCLEO-F767ZI, NUCLEO-H563ZI, NUCLEO-N657X0-Q, FRDM-MCXN947).
 *
 * The PHY can be reset on its own while the microcontroller keeps running. On the NUCLEO-F767ZI
 * this happened with a debugger attached and traffic on the link: the PHY then took its defaults
 * from strap pins that read 0 (MODE 000 in the special modes register: 10 Mbit/s half duplex
 * without autonegotiation), the firmware set the MAC to that link, and TCP broke down. The PHY
 * kept MODE 000 over later resets of the board, so every start came up the same way.
 * lan8742_guarded_link_state() finds such a PHY by its control and advertisement registers,
 * advertises every speed and duplex mode again, restarts autonegotiation, sets MODE back to 111
 * (all capable) and reports the link as down until autonegotiation is done.
 */
#ifndef EDGEIST_LAN8742_GUARD_H
#define EDGEIST_LAN8742_GUARD_H

#include <stdint.h>

#include "lan8742.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Like LAN8742_GetLinkState() (a LAN8742_STATUS_* value). If autonegotiation is off, the PHY is
 * powered down or isolated, or it does not advertise all four modes, restores that first and
 * returns LAN8742_STATUS_LINK_DOWN. */
int32_t lan8742_guarded_link_state(lan8742_Object_t* phy);

/* How often lan8742_guarded_link_state() restored the PHY since start. */
uint32_t lan8742_guard_restores(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_LAN8742_GUARD_H */
