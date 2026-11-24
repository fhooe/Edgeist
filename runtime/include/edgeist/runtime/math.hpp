#pragma once

// The elementary functions of the runtime: exp (Softmax, Sigmoid, the losses), log (the
// losses), log1p (the binary cross entropy), tanh (Tanh, LSTM, GRU) and Adam's bias correction.
//
// With EDGEIST_DETERMINISTIC_MATH (the default) they are computed in runtime/src/math.cpp with
// the operations of IEEE 754 only (+, -, *, / in float32, one at a time and without
// contraction, and exact scaling by powers of two), so every platform gets the same bits: a
// PC with glibc, a Cortex-M33 or Cortex-M3 with newlib's single-precision expf, a Cortex-M7 or
// Cortex-M55 with its double-precision one, an ESP32, a RISC-V core without an FPU. The C
// library's functions would not give them: newlib's expf on a Cortex-M33 and glibc's expf on a
// PC round differently in about one case in ten, so a cluster with such a board as its head
// did not compute the bits of one process on the PC. Without EDGEIST_DETERMINISTIC_MATH these
// are the C library's functions.
//
// Accuracy over every float32 argument, against the exact value (measured on 2026-11-23;
// tests/test_math.cpp checks the bounds on a sample and pins a digest of the results), and
// the share of results that are not the correctly rounded float:
//
//   exp    at most 0.537 ulp (0.755 ulp of a subnormal result), 0.05 %: 2^(j/32) from a table
//          of 32 pairs of floats, the series to degree 4 on |r| <= ln 2 / 64
//   log    at most 0.840 ulp, 0.63 %: 2 atanh(f / (2 + f)) as a series in float32
//   log1p  at most 0.840 ulp, 0.4 %: the same with f = x, or with the rounding error of 1 + x
//   tanh   at most 0.816 ulp, 0.02 %: below 0.55 a polynomial of degree 6 in x^2, above it
//          1 - 2 / (exp(2x) + 1) with the rounding errors of the sum, the quotient and the
//          difference carried along (Dekker's product, no FMA)
//
// glibc's float functions are correctly rounded in nearly all cases; these are not quite,
// but they are the same everywhere.
//
// Special values as in C: exp(NaN), log(NaN), log1p(NaN), tanh(NaN) are NaN; exp(-inf) = 0,
// exp(+inf) = +inf, exp overflows to +inf above 88.7228 and is 0 below -103.972; log(0) =
// -inf, log of a negative number is NaN, log(+inf) = +inf; log1p(-1) = -inf, log1p below -1
// is NaN; tanh(+-inf) = +-1. Subnormal results of exp are rounded once.

#include <cstdint>

namespace edgeist::math {

[[nodiscard]] auto exp(float x) noexcept -> float;
[[nodiscard]] auto log(float x) noexcept -> float;
[[nodiscard]] auto log1p(float x) noexcept -> float;
[[nodiscard]] auto tanh(float x) noexcept -> float;

// 1 - base^n, Adam's bias correction of step n: base^n by repeated squaring in float64, the
// difference rounded once to float32. float64 arithmetic is IEEE 754 everywhere, in hardware
// or in software, so this gives the same bits on every platform as well; it runs once per
// optimizer step. 0 for n == 0.
[[nodiscard]] auto one_minus_power(float base, std::uint32_t n) noexcept -> float;

} // namespace edgeist::math
