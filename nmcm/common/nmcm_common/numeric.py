"""Number conversions exactly as the C++ runtime does them.

The runtime rounds to the nearest value and resolves exact halves *away from
zero*, both when it quantises to int8 (``std::round`` in ``quantize_int8``) and
when it converts float32 to float16 (``float32_to_float16_bits`` in
``runtime/src/numeric.cpp``). numpy's ``round``/``rint`` and its float16
conversion resolve halves to the even neighbour (IEEE 754 default), so
``astype(np.float16)`` gives a different result for a float32 that lies exactly
between two float16 values. Everything in the exporter that writes float16 or
int8 values, or simulates what the runtime computes, uses the functions of
this module instead.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def round_half_away(values: Any) -> np.ndarray:
    """Rounds to the nearest integer, exact halves away from zero (``std::round``).

    Exact in the type of ``values`` (float32 stays float32): the result is the
    truncated value, moved one step away from zero when the fraction that was
    cut off is at least one half. Both steps are exact. ``floor(abs(x) + 0.5)``
    is not: the sum is rounded, so the largest number below one half
    (0.49999997 in float32) would become 1, and an odd integer of 24 bits (53
    in float64) would move to its even neighbour.
    """
    values = np.asarray(values)
    if values.dtype.kind != "f":
        values = values.astype(np.float64)
    truncated = np.trunc(values)
    with np.errstate(invalid="ignore"):  # infinity minus infinity: no fraction, the value stays
        away = np.abs(values - truncated) >= 0.5
    return truncated + np.where(away, np.sign(values), np.zeros_like(values))


def float32_to_float16_bits(values: Any) -> np.ndarray:
    """Bit patterns (uint16) of ``values`` as float16, like ``float32_to_float16_bits`` of the runtime.

    Round to nearest, exact halves away from zero; values beyond the float16
    range become infinity, NaN becomes a quiet NaN, magnitudes below half of the
    smallest subnormal become (signed) zero.
    """
    data = np.ascontiguousarray(values, dtype=np.float32)
    bits = data.view(np.uint32).astype(np.uint64)
    sign = (bits >> 16) & 0x8000
    exponent = ((bits >> 23) & 0xFF).astype(np.int64)
    mantissa = bits & 0x7FFFFF
    new_exponent = exponent - 127 + 15

    # Normal float16 numbers: drop 13 mantissa bits, the first dropped bit rounds the magnitude up.
    half_mantissa = (mantissa >> 13) + ((mantissa >> 12) & 1)
    half_exponent = np.clip(new_exponent, 0, 31).astype(np.uint64) << 10
    carry = half_mantissa == 0x400
    half_mantissa = np.where(carry, 0, half_mantissa)
    half_exponent = np.where(carry, half_exponent + 0x400, half_exponent)
    normal = np.where(half_exponent >= 0x7C00, sign | 0x7C00, sign | half_exponent | half_mantissa)

    # Subnormal float16 numbers: the implicit one is shifted into the mantissa.
    shift = np.clip(14 - new_exponent, 1, 25).astype(np.uint64)
    extended = mantissa | 0x800000
    subnormal = sign | ((extended >> shift) + ((extended >> (shift - 1)) & 1))

    special = np.where(mantissa == 0, sign | 0x7C00, sign | 0x7E00)  # infinity, NaN
    result = np.select(
        [exponent == 0xFF, new_exponent >= 31, new_exponent < -10, new_exponent <= 0],
        [special, sign | 0x7C00, sign, subnormal],
        default=normal,
    )
    return result.astype(np.uint16).reshape(data.shape)


def float32_to_float16(values: Any) -> np.ndarray:
    """``values`` as a float16 array, converted like the runtime (halves away from zero)."""
    return float32_to_float16_bits(values).view(np.float16)


def round_to_float16(values: Any) -> np.ndarray:
    """``values`` rounded to float16 precision like the runtime, returned as float32.

    This is what a tensor holds after the runtime stored it as float16 and read
    it back (reading float16 is exact).
    """
    return float32_to_float16(values).astype(np.float32)
