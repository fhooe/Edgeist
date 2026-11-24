/* printf() of Bouffalo's WLAN manager (libfhost_bl616_default.a) without the network's password.
 * Written by hand.
 *
 * libfhost prints every command it gives to wpa_supplicant ("Exec %s"), the password of the network
 * among them, and has a format for connection parameters with it; Bouffalo ships the library as a
 * binary. The build's copy of the library calls this function instead of printf() (objcopy
 * --redefine-sym, drivers/bouffalo_wlan.cmake): a line that names a secret (psk, password, passphrase,
 * WEP key) is printed up to that name and the rest hidden; every other line as it is. */
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define LINE_BYTES 192U /* the secret names come early in libfhost's lines */

static const char* const g_secrets[] = { "psk", "password", "passphrase", "wep_key" };

int bouffalo_fhost_printf(const char* format, ...);

int bouffalo_fhost_printf(const char* format, ...)
{
    char line[LINE_BYTES];
    va_list arguments;
    va_list again;
    va_start(arguments, format);
    va_copy(again, arguments);
    const int length = vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);

    const char* cut = NULL;
    for (size_t k = 0; k < sizeof(g_secrets) / sizeof(g_secrets[0]); ++k) {
        const char* found = strstr(line, g_secrets[k]);
        if (found != NULL && (cut == NULL || found < cut)) {
            cut = found + strlen(g_secrets[k]);
        }
    }
    int result;
    if (length >= 0 && cut != NULL) {
        result = printf("%.*s <hidden>\r\n", (int)(cut - line), line);
    } else if (length >= 0 && (size_t)length < sizeof(line)) {
        result = fputs(line, stdout) >= 0 ? length : -1;
    } else {
        result = vprintf(format, again); /* longer than the buffer, no secret in its start */
    }
    va_end(again);
    return result;
}
