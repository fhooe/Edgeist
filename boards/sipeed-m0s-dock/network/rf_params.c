/* Sipeed M0S Dock: the RF parameters of the board for Bouffalo's RF driver (drivers/rfparam,
 * rfparam_load()), which finds them at _ld_symbol_rftlv_address (startup/sipeed_m0s_dock.ld).
 *
 * In Bouffalo's own flow the flash tool writes this block into the image from the board's devicetree
 * (bsp/board/bl616dk/config/bl_factory_params_IoTKitA_auto.dts, "wifi/brd_rf", "wifi/rf_temp",
 * "wifi/cap_temp", "bluetooth_zigbee/brd_rf"). Here it is a table, written by hand: the values of that
 * devicetree for the BL616 reference design, which the M0S module follows (the same chip, crystal and
 * matching), with the country of the lab (AT instead of CN). The chip's eFuses hold its own calibration
 * (crystal trim, power offsets from the factory test); the modes "MF" and "bf" below take those first.
 *
 * Format (rfparam_rftlv.h): 16 bytes of magic, then entries of type (16 bit), length (16 bit) and
 * value, little endian, until type 0, at most 2 KiB. Powers in dBm, power offsets in 0.25 dB steps
 * around 16 (16 = 0 dB), temperatures and channel offsets as the SDK's tool encodes them. */
#include <stdint.h>

#define TLV(type, length) (uint8_t)((type) & 0xFF), (uint8_t)((type) >> 8), (uint8_t)(length), 0x00

__attribute__((section(".rf_params"), used, aligned(8))) const uint8_t g_rf_params[] = {
    /* Magic: "BLRFPARA", "O6DkXb1k" */
    'B', 'L', 'R', 'F', 'P', 'A', 'R', 'A', 'O', '6', 'D', 'k', 'X', 'b', '1', 'k',
    /* 0x0001 crystal trim mode: M = from the eFuse (factory), F = from this table if the eFuse has none */
    TLV(0x0001, 2), 'M', 'F',
    /* 0x0002 crystal trim of this table: capcode in 36, out 36, unused 0, 60, 60 (32-bit values) */
    TLV(0x0002, 20), 36, 0, 0, 0, 36, 0, 0, 0, 0, 0, 0, 0, 60, 0, 0, 0, 60, 0, 0, 0,
    /* 0x0003 power offset mode: b = eFuse offsets, incremental; f = this table's, incremental */
    TLV(0x0003, 2), 'b', 'f',
    /* 0x0005 802.11b, dBm: 1, 2, 5.5, 11 Mbit/s */
    TLV(0x0005, 4), 20, 20, 20, 20,
    /* 0x0006 802.11g, dBm: 6, 9, 12, 18, 24, 36, 48, 54 Mbit/s */
    TLV(0x0006, 8), 18, 18, 18, 18, 18, 18, 16, 16,
    /* 0x0008 power offset per channel 1-14 (16 = 0 dB) */
    TLV(0x0008, 14), 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    /* 0x0011 the same for the low-power mode */
    TLV(0x0011, 14), 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    /* 0x0007 802.11n HT20, dBm: MCS0-MCS7 */
    TLV(0x0007, 8), 18, 18, 18, 18, 18, 16, 15, 15,
    /* 0x0009 802.11n HT40: MCS0-MCS7 */
    TLV(0x0009, 8), 18, 18, 18, 18, 18, 16, 15, 14,
    /* 0x000A-0x000C 802.11ac VHT20/40/80: MCS0-MCS9 */
    TLV(0x000A, 10), 18, 18, 18, 18, 18, 16, 15, 15, 15, 14,
    TLV(0x000B, 10), 18, 18, 18, 18, 18, 16, 15, 14, 14, 13,
    TLV(0x000C, 10), 18, 18, 18, 18, 18, 15, 14, 13, 13, 12,
    /* 0x000D-0x0010 802.11ax HE20/40/80/160: MCS0-MCS11 */
    TLV(0x000D, 12), 18, 18, 18, 18, 18, 16, 15, 15, 15, 14, 13, 13,
    TLV(0x000E, 12), 18, 18, 18, 18, 18, 16, 15, 14, 14, 13, 12, 12,
    TLV(0x000F, 12), 18, 18, 18, 18, 18, 15, 14, 13, 13, 12, 11, 11,
    TLV(0x0010, 12), 18, 18, 18, 18, 18, 15, 14, 13, 12, 11, 10, 10,
    /* 0x0020 temperature compensation off; 0x0021 linear (1) */
    TLV(0x0020, 1), 0,
    TLV(0x0021, 1), 1,
    /* 0x0022 its channels in MHz: 2412, 2427, 2442, 2457, 2472 (16-bit values) */
    TLV(0x0022, 10), 0x6C, 0x09, 0x7B, 0x09, 0x8A, 0x09, 0x99, 0x09, 0xA8, 0x09,
    /* 0x0023, 0x0024 their offsets (high and low temperature) */
    TLV(0x0023, 10), 180, 0, 168, 0, 163, 0, 160, 0, 157, 0,
    TLV(0x0024, 10), 199, 0, 186, 0, 170, 0, 165, 0, 160, 0,
    /* 0x0025 room temperature offset: 255 = -1 (256 = 0) */
    TLV(0x0025, 2), 255, 0,
    /* 0x0030 Bluetooth LE 13 dBm; 0x0031 its power offsets; 0x0032 BR/EDR 10, 8, 8 dBm; 0x0033 802.15.4 13 dBm */
    TLV(0x0030, 4), 13, 0, 0, 0,
    TLV(0x0031, 5), 16, 16, 16, 16, 16,
    TLV(0x0032, 12), 10, 0, 0, 0, 8, 0, 0, 0, 8, 0, 0, 0,
    TLV(0x0033, 4), 13, 0, 0, 0,
    /* 0x0050 country: Austria (ETSI rules, channels 1-13) */
    TLV(0x0050, 2), 'A', 'T',
    /* 0x0060 crystal trim over temperature off; 0x0061 its temperatures; 0x0062 its capcodes */
    TLV(0x0060, 1), 0,
    TLV(0x0061, 10), 253, 252, 20, 39, 39, 40, 41, 42, 43, 44,
    TLV(0x0062, 11), 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    /* end */
    0x00, 0x00, 0x00, 0x00,
};

_Static_assert(sizeof(g_rf_params) <= 2048, "the RF parameters take at most 2 KiB");
