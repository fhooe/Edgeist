# Sipeed M0S Dock: the WLAN stack of Bouffalo SDK 2.3.39, built for the firmware (included by
# boards/sipeed-m0s-dock/CMakeLists.txt when EDGEIST_BOARD_WLAN is on).
#
#   sipeed_m0s_dock_wlan_headers   include paths and defines of the stack (for the network layer too)
#   sipeed_m0s_dock_wlan           its sources: lwIP 2.1.2 on FreeRTOS (Bouffalo's copy and port),
#                                  the WLAN 6 host side (fhost's lwIP adapter, the OS adapter of the
#                                  MAC software, its buffers), wpa_supplicant (Bouffalo's port), the
#                                  parts of mbedTLS 3 that wpa_supplicant uses, the RF parameters'
#                                  reader, the system and low-power hooks the MAC software calls, the
#                                  regulatory tables of the SDK's BL616 board
#   _bouffalo_binary_libraries     the closed parts, as Bouffalo ships them: the MAC software
#                                  (libmacsw_bl616.a and its "default" configuration), fhost
#                                  (libfhost_bl616_default.a: the WLAN manager) and the PHY/RF driver
#                                  (libbl616_phyrf.a)
#
# Every source of these directories in drivers/bouffalo_sdk is compiled: the copy holds exactly the
# sources of the SDK's WLAN station build for the BL616 (examples/wifi/sta, see README.md). The
# defines are that build's (the same for every component of the SDK).
set(_wifi6 ${_sdk}/components/wireless/wifi6)
set(_wpa ${_wifi6}/wpa_supplicant)
set(_lwip ${_sdk}/components/net/lwip/lwip)
set(_mbedtls ${_sdk}/components/crypto/mbedtls)

# lwIP's TCP connections (its default, which Bouffalo's lwipopts.h keeps, is 5): a node of a cluster
# holds one to every other node, a peer that restarted one more until its new stream replaces the old
# one, and the echo service one or two. As EdgeistFirmware.cmake sizes them for lwIP: 10, and nodes + 3
# above seven nodes (a TCP connection of lwIP: about 200 bytes of WRAM). The sockets stay 16
# (MEMP_NUM_NETCONN): the services take up to eight, so clusters of up to eight nodes.
list(LENGTH EDGEIST_BOARD_PEERS _cluster_nodes)
math(EXPR _tcp_pcbs "${_cluster_nodes} + 3")
if(_tcp_pcbs LESS 10)
    set(_tcp_pcbs 10)
endif()

add_library(sipeed_m0s_dock_wlan_headers INTERFACE)
target_include_directories(sipeed_m0s_dock_wlan_headers SYSTEM INTERFACE
    ${_lwip}/src/include
    ${_lwip}/src/include/compat/posix # sys/socket.h for wpa_supplicant (the network layer has its own, first)
    ${_lwip}/src/apps/dhcpd # the DHCP server of the access-point mode, which fhost links
    ${_lwip}/lwip-port
    ${_wifi6}/wifi6_lwip_adapter/include # lwipopts.h
    ${_wifi6}/wifi6_lwip_adapter
    ${_sdk}/components/wireless/include
    ${_sdk}/components/wireless/macsw/inc
    ${_wifi6}/fhost/include
    ${_wifi6}/include
    ${_wifi6}/macsw_os_adapter/include
    ${_wpa}/wpa_supplicant
    ${_wpa}/src
    ${_wpa}/src/utils
    ${_wpa}/src/wpa_crypto
    ${_wpa}/src/l2_packet
    ${_wpa}/src/rsn_supp
    ${_wpa}/src/drivers
    ${_wpa}/src/eap_peer
    ${_wpa}/src/wps
    ${_wpa}/src/eapol_supp
    ${_mbedtls}/port
    ${_mbedtls}/port/hw_acc
    ${_mbedtls}
    ${_mbedtls}/mbedtls_v3/include
    ${_sdk}/components/utils/async_event
    ${_sdk}/components/utils/log # log.h: Bouffalo's LOG_x() macros on printf
    ${_sdk}/drivers/sys
    ${_sdk}/drivers/sys/bl616
    ${_sdk}/drivers/rfparam/Inc
    ${_sdk}/drivers/soc/bl616/phyrf/include
)
target_compile_definitions(sipeed_m0s_dock_wlan_headers INTERFACE
    CONFIG_MACSW_LWIP "CONFIG_MACSW_SELECT_INCLUDE=\"macsw_default_config.h\"" CONFIG_NO_STDOUT_DEBUG
    CONFIG_USE_MBEDTLS HIGH_PERFORMANCE_PBUF=1 "MBEDTLS_CONFIG_FILE=\"config-tls-generic.h\"" MBEDTLS_NET_C
    PLATFORM_PRIVDE_ERRNO
    CONFIG_LOG_LEVEL=2 CONFIG_LOG_NCOLOR=1 # the SDK's LOG_x(): warnings and errors, no colours (the SDK's example: 3, information)
    # The WLAN driver sends only frames whose data lie in the WRAM, where lwIP's heap and pools are
    # (net_al.c, net_buf_tx_all_shram()); HIGH_PERFORMANCE_PBUF lets sendto() refer to the caller's
    # buffer in the OCRAM instead (PBUF_REF), and such a datagram was dropped: no UDP answer arrived.
    # Bouffalo's option for this: sendto() copies into lwIP's memory (lwip/opt.h).
    LWIP_TCPIP_FORCE_TX_COPY=1
    MEMP_NUM_TCP_PCB=${_tcp_pcbs}
)
target_link_libraries(sipeed_m0s_dock_wlan_headers INTERFACE sipeed_m0s_dock_headers)

file(GLOB _wlan_sources
    ${_lwip}/src/api/*.c ${_lwip}/src/core/*.c ${_lwip}/src/core/ipv4/*.c ${_lwip}/src/core/ipv6/*.c ${_lwip}/src/netif/*.c
    ${_lwip}/src/apps/dhcpd/*.c
    ${_lwip}/lwip-port/FreeRTOS/sys_arch.c
    ${_wifi6}/wifi6_lwip_adapter/*.c ${_wifi6}/macsw_os_adapter/src/*.c ${_wifi6}/fhost_config/*.c
    ${_sdk}/components/wireless/macsw_plat.c
    ${_sdk}/components/utils/async_event/*.c
    ${_sdk}/drivers/rfparam/Src/*.c
    ${_sdk}/drivers/sys/*.c ${_sdk}/drivers/sys/bl616/*.c
    ${_sdk}/bsp/board/bl616dk/*.c
)
# Not built: the loader of the low-power firmware image (bl_lp_fw_image.c; low-power mode is not used).
list(REMOVE_ITEM _wlan_sources ${_sdk}/drivers/sys/bl_lp_fw_image.c)
file(GLOB_RECURSE _wpa_sources ${_wpa}/*.c)
list(REMOVE_ITEM _wpa_sources ${_wpa}/src/tls/libtommath.c) # included by src/tls/bignum.c, not compiled on its own
add_library(sipeed_m0s_dock_wlan STATIC ${_wlan_sources} ${_wpa_sources} ${_board}/drivers/bouffalo_compat/fhost_printf.c)
target_link_libraries(sipeed_m0s_dock_wlan PUBLIC sipeed_m0s_dock_wlan_headers)
target_compile_options(sipeed_m0s_dock_wlan PRIVATE $<$<COMPILE_LANGUAGE:C>:${_sdk_c_options}>)
target_compile_definitions(sipeed_m0s_dock_wlan PRIVATE ${_sdk_c_definitions} "__FILENAME__=__FILE__")
# sysinit.h of the OS adapter: a stand-in without the SDK's start-up records (bouffalo_compat/).
target_include_directories(sipeed_m0s_dock_wlan PRIVATE ${_board}/drivers/bouffalo_compat)
# The board has its own stack overflow hook (board/board_rtos.c: a fault report and a restart); the OS
# adapter's (it prints and stops) gets another name and is never called.
set_source_files_properties(${_wifi6}/macsw_os_adapter/src/rtos_al.c PROPERTIES
    COMPILE_DEFINITIONS vApplicationStackOverflowHook=bouffalo_rtos_al_stack_overflow_hook)

# mbedTLS (and Bouffalo's port of it) as the SDK builds it: its own library/ first on the include
# path, so that "common.h" is mbedTLS's, not wpa_supplicant's.
# In software: Bouffalo's hardware-accelerated SHA, AES, ECC and exponentiation (port/hw_acc) need the
# security engine's drivers; a join's few hashes and curve operations do not. The exponentiation of
# the port's software then comes in through bouffalo_compat/mbedtls_exp_mod.c.
file(GLOB _mbedtls_sources ${_mbedtls}/mbedtls_v3/library/*.c ${_mbedtls}/port/*.c)
add_library(sipeed_m0s_dock_mbedtls STATIC ${_mbedtls_sources} ${_board}/drivers/bouffalo_compat/mbedtls_exp_mod.c)
target_include_directories(sipeed_m0s_dock_mbedtls BEFORE PRIVATE ${_mbedtls}/mbedtls_v3/library)
target_link_libraries(sipeed_m0s_dock_mbedtls PUBLIC sipeed_m0s_dock_wlan_headers)
target_compile_options(sipeed_m0s_dock_mbedtls PRIVATE $<$<COMPILE_LANGUAGE:C>:${_sdk_c_options}>)
target_compile_definitions(sipeed_m0s_dock_mbedtls PRIVATE ${_sdk_c_definitions} "__FILENAME__=__FILE__")

# Bouffalo Lab publishes the MAC software, the WLAN manager and the PHY/RF driver as binaries only. The
# repository does not redistribute them (README.md of the board, "Third-party code"):
# tools/fetch_drivers.py gets them from Bouffalo's repository and checks them against drivers/fetched.sha256.
foreach(_fetched
        components/wireless/macsw/lib/libmacsw_bl616.a
        components/wireless/macsw/lib/libmacsw_config_bl616_default.a
        components/wireless/wifi6/fhost/lib/libfhost_bl616_default.a
        drivers/soc/bl616/phyrf/lib-gcc_10.2.0-toolchain_V2.6.1/libbl616_phyrf.a)
    if(NOT EXISTS ${_sdk}/${_fetched})
        message(FATAL_ERROR "boards/sipeed-m0s-dock/drivers/bouffalo_sdk/${_fetched} is missing: "
            "run python3 boards/sipeed-m0s-dock/tools/fetch_drivers.py (it fetches the four binary libraries of "
            "the BL616's WLAN from github.com/bouffalolab/bouffalo_sdk, release 2.3.39)")
    endif()
endforeach()

# libfhost prints every command it gives to wpa_supplicant, the WLAN password among them: the firmware
# links a copy whose printf() is bouffalo_fhost_printf() (bouffalo_compat/fhost_printf.c), which hides it.
set(_fhost_library ${CMAKE_CURRENT_BINARY_DIR}/libfhost_bl616_default_hidden_keys.a)
add_custom_command(OUTPUT ${_fhost_library}
    COMMAND ${CMAKE_OBJCOPY} --redefine-sym printf=bouffalo_fhost_printf ${_wifi6}/fhost/lib/libfhost_bl616_default.a ${_fhost_library}
    DEPENDS ${_wifi6}/fhost/lib/libfhost_bl616_default.a
    COMMENT "libfhost with its printf() on bouffalo_fhost_printf()"
    VERBATIM)
add_custom_target(sipeed_m0s_dock_fhost_library DEPENDS ${_fhost_library})
add_dependencies(sipeed_m0s_dock_wlan sipeed_m0s_dock_fhost_library)

set(_bouffalo_binary_libraries
    ${_sdk}/components/wireless/macsw/lib/libmacsw_bl616.a
    ${_sdk}/components/wireless/macsw/lib/libmacsw_config_bl616_default.a
    ${_fhost_library}
    ${_sdk}/drivers/soc/bl616/phyrf/lib-gcc_10.2.0-toolchain_V2.6.1/libbl616_phyrf.a
)
