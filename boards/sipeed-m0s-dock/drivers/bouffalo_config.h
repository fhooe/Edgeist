/* Sipeed M0S Dock: the CONFIG_ options of the Bouffalo SDK 2.3.39 code in drivers/bouffalo_sdk.
 *
 * The SDK makes them with Kconfig (build/generated/autoconfig.h of an SDK project) and puts that file
 * in front of every source (-include). This firmware is not built by the SDK: these are the options
 * its code tests, set by hand to the values of the SDK's WLAN station build for the BL616
 * (examples/wifi/sta, CHIP=bl616) where they matter here, and left undefined (off) otherwise. Forced
 * into the SDK's sources only (boards/sipeed-m0s-dock/CMakeLists.txt). */
#ifndef BOUFFALO_CONFIG_H
#define BOUFFALO_CONFIG_H

/* IS_ENABLED(CONFIG_X): 1 if CONFIG_X is defined as 1, else 0 (the helper of the SDK's generated
 * header, as in Linux's kconfig.h). */
#ifndef IS_ENABLED
#define _ZERO_WITH_COMMA_1 0,
#define _second_arg(__ignored, val, ...) val
#define _is_enabled(x) __is_enabled(x)
#define __is_enabled(val) ___is_enabled(_ZERO_WITH_COMMA_##val)
#define ___is_enabled(junk_or_comma) _second_arg(junk_or_comma 1, 0)
#define IS_ENABLED(config) _is_enabled(config)
#endif

/* --- System ------------------------------------------------------------------------------------------- */
#define CONFIG_FREERTOS 1
#define CONFIG_ROMAPI 1 /* the GLB/HBN/PDS drivers of the boot ROM (bl616_romapi_e907.c) */
#define CONFIG_FLASH_AUTO_2LINE_FALLBACK 1 /* a flash that fails in quad mode runs in dual mode */
#define CONFIG_FLASH_XIP_LENGTH 0x400000

/* --- WLAN (fhost on lwIP; the "default" profile of the MAC software) --------------------------------- */
#define CONFIG_WIFI6 1
#define CONFIG_FHOST 1
#define CONFIG_LWIP 1
#define CONFIG_RF 1
#define CONFIG_MACSW_DEFAULT 1
#define CONFIG_MACSW_PROFILE_NAME "default"
#define CONFIG_MBEDTLS 1
#define CONFIG_COEX_WIFI_MODE 0
#define CONFIG_WIFI_VERBOSITY_DEFAULT 2 /* the MAC software's messages: errors and warnings (the SDK's example: 3, information) */

/* --- mbedTLS: what wpa_supplicant uses (SAE, WPA2/3 keys), in software ------------------------------ */
#define CONFIG_MBEDTLS_ECP_C 1
#define CONFIG_MBEDTLS_ECDH_C 1
#define CONFIG_MBEDTLS_ECDSA_C 1
#define CONFIG_MBEDTLS_ECP_DP_SECP256R1_ENABLED 1
#define CONFIG_MBEDTLS_ECP_NIST_OPTIM 1
#define CONFIG_MBEDTLS_SHA1 1
#define CONFIG_MBEDTLS_SHA224 1
#define CONFIG_MBEDTLS_SHA256 1
#define CONFIG_MBEDTLS_SHA384 1
#define CONFIG_MBEDTLS_SHA512 1
#define CONFIG_MBEDTLS_MD 1
#define CONFIG_MBEDTLS_MD5 1
#define CONFIG_MBEDTLS_CIPHER 1
#define CONFIG_MBEDTLS_CIPHER_AES_ENABLED 1
#define CONFIG_MBEDTLS_CIPHER_MODE_CBC_ENABLED 1
#define CONFIG_MBEDTLS_CIPHER_MODE_CTR_ENABLED 1
#define CONFIG_MBEDTLS_CTR_DRBG_ENABLED 1
#define CONFIG_MBEDTLS_ENTROPY_C 1
/* The random generator of the security block (bflb_trng_readlen(), port/entropy_poll_alt.c) as
 * mbedTLS's entropy source. Without it mbedTLS has none (MBEDTLS_NO_DEFAULT_ENTROPY_SOURCES), and
 * WPA3's SAE cannot draw its random numbers: the join times out (WPA2 takes its nonces elsewhere). */
#define CONFIG_MBEDTLS_ENTROPY_POLL 1
#define CONFIG_MBEDTLS_PKCS5_C 1
#define CONFIG_MBEDTLS_AES_ROM_TABLES 1
#define CONFIG_MBEDTLS_AES_FEWER_TABLES 1
#define CONFIG_MBEDTLS_CFG_FILE "config-tls-generic.h"

#endif /* BOUFFALO_CONFIG_H */
