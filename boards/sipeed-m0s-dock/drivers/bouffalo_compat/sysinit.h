/* Stand-in for Bouffalo SDK 2.3.39's components/sysinit/sysinit.h, for its WLAN OS adapter
 * (components/wireless/wifi6/macsw_os_adapter/src/platform_bouffalo_sdk.c). Written by hand.
 *
 * In the SDK, SYSINIT() puts a start-up record into a linker section, and the SDK's start-up task
 * runs them in order: the WLAN adapter registers its bring-up that way (event loop, RF, MAC task,
 * lwIP, fhost, WLAN manager). This firmware has no such task: the network layer starts the WLAN
 * itself, with the same steps (boards/common/network/bouffalo/edgeist_net_bouffalo.c). Here SYSINIT()
 * records nothing. */
#ifndef BOUFFALO_COMPAT_SYSINIT_H
#define BOUFFALO_COMPAT_SYSINIT_H

#define SYSINIT(name, subsystem, order, function, argument)

#endif /* BOUFFALO_COMPAT_SYSINIT_H */
