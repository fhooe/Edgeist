/* mbedtls_mpi_exp_mod() for Bouffalo SDK 2.3.39's mbedTLS port built in software. Written by hand.
 *
 * Bouffalo's port (components/crypto/mbedtls/port/bignum.c) keeps the software exponentiation as
 * mbedtls_mpi_exp_mod_original() and takes mbedtls_mpi_exp_mod() from its hardware port
 * (port/hw_acc/bignum_alt.c, the PKA engine of the security block), which this firmware does not build
 * (drivers/bouffalo_wlan.cmake). wpa_supplicant calls it for WPA3 (SAE) and the RSA code of mbedTLS. */
#include "mbedtls/bignum.h"

int mbedtls_mpi_exp_mod_original(mbedtls_mpi* X, const mbedtls_mpi* A, const mbedtls_mpi* E, const mbedtls_mpi* N, mbedtls_mpi* prec_RR);

int mbedtls_mpi_exp_mod(mbedtls_mpi* X, const mbedtls_mpi* A, const mbedtls_mpi* E, const mbedtls_mpi* N, mbedtls_mpi* prec_RR)
{
    return mbedtls_mpi_exp_mod_original(X, A, E, N, prec_RR);
}
