"""Rounding like the runtime: exact halves away from zero for int8 and for float16."""

import math
import os
import struct
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.numeric import (  # noqa: E402
    float32_to_float16,
    float32_to_float16_bits,
    round_half_away,
    round_to_float16,
)


def runtime_float16_bits(value: float) -> int:
    """``float32_to_float16_bits`` of ``runtime/src/numeric.cpp``, statement by statement, on Python integers."""
    f = struct.unpack("<I", struct.pack("<f", value))[0]
    sign = (f >> 16) & 0x8000
    exponent = (f >> 23) & 0xFF
    mantissa = f & 0x7FFFFF
    if exponent == 0xFF:
        return sign | 0x7C00 if mantissa == 0 else sign | 0x7E00
    new_exponent = exponent - 127 + 15
    if new_exponent >= 31:
        return sign | 0x7C00
    if new_exponent <= 0:
        if new_exponent < -10:
            return sign
        subnormal = mantissa | 0x800000
        shift = 14 - new_exponent
        half_mantissa = subnormal >> shift
        half_mantissa += (subnormal >> (shift - 1)) & 1
        return sign | half_mantissa
    half_exponent = new_exponent << 10
    half_mantissa = mantissa >> 13
    half_mantissa += (mantissa >> 12) & 1
    if half_mantissa == 0x400:
        half_mantissa = 0
        half_exponent += 0x400
        if half_exponent >= 0x7C00:
            return sign | 0x7C00
    return sign | half_exponent | half_mantissa


def float16_values(bits) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)


def midpoints() -> np.ndarray:
    """Every float32 that lies exactly between two neighbouring non-negative finite float16 values."""
    lower = float16_values(np.arange(0, 0x7BFF))
    upper = float16_values(np.arange(1, 0x7C00))
    middle = ((lower + upper) / 2).astype(np.float32)
    assert np.array_equal(middle.astype(np.float64), (lower + upper) / 2)  # exactly representable
    return middle


def probe_values() -> np.ndarray:
    """Ties, values next to ties, range limits, special values and random numbers."""
    rng = support.make_rng(121)
    ties = midpoints()
    near = np.concatenate([np.nextafter(ties, np.float32(np.inf)), np.nextafter(ties, np.float32(-np.inf))])
    special = np.array(
        [0.0, -0.0, np.inf, -np.inf, np.nan, 65504.0, 65519.0, 65519.996, 65520.0, 65536.0, 1e30, -1e30,
         2.0**-24, 2.0**-25, np.nextafter(np.float32(2.0**-25), np.float32(0)), 2.0**-26, 1e-45, 1.0, -1.0],
        dtype=np.float32,
    )  # fmt: skip
    random = np.concatenate(
        [rng.standard_normal(4000), rng.standard_normal(2000) * 1e-6, rng.standard_normal(2000) * 3e4]
    ).astype(np.float32)
    exact = float16_values(rng.integers(0, 0x7C00, 500)).astype(np.float32)
    positive = np.concatenate([ties, near, special, random, exact])
    return np.concatenate([positive, -positive])


class RoundHalfAwayTest(unittest.TestCase):
    def test_exact_halves_go_away_from_zero(self):
        values = np.array([-3.5, -2.5, -1.5, -0.5, -0.49, 0.0, 0.49, 0.5, 1.5, 2.5, 3.5, 126.5, -127.5])
        expected = [-4, -3, -2, -1, 0, 0, 0, 1, 2, 3, 4, 127, -128]
        np.testing.assert_array_equal(round_half_away(values), expected)
        # numpy rounds halves to the even neighbour: not what the runtime does
        self.assertFalse(np.array_equal(np.rint(values), expected))

    def test_float32_input_keeps_its_type(self):
        self.assertEqual(round_half_away(np.float32([0.5, 1.5])).dtype, np.float32)

    def test_values_next_to_a_half_are_not_rounded_up(self):
        # The largest number below one half. floor(abs(x) + 0.5) gives 1 in the type of x, because
        # the sum is rounded to 1; std::round gives 0.
        for dtype in (np.float32, np.float64):
            below = np.nextafter(dtype(0.5), dtype(0))
            self.assertEqual(dtype(below + dtype(0.5)), dtype(1.0))
            result = round_half_away(np.array([below, -below, 0.5, -0.5], dtype=dtype))
            np.testing.assert_array_equal(result, [0, 0, 1, -1])
            self.assertEqual(result.dtype, dtype)
        self.assertEqual(float(np.nextafter(np.float32(0.5), np.float32(0))), 0.4999999701976776)

    def test_integers_at_the_precision_limit_stay(self):
        # An odd integer with as many bits as the mantissa: abs(x) + 0.5 lies exactly between two
        # numbers and would go to the even one.
        odd32 = np.array([2.0**23 + 1, -(2.0**23 + 1), 2.0**24 - 1, 2.0**23 + 3], dtype=np.float32)
        np.testing.assert_array_equal(round_half_away(odd32), odd32)
        odd64 = np.array([2.0**52 + 1, -(2.0**52 + 1), 2.0**53 - 1])
        np.testing.assert_array_equal(round_half_away(odd64), odd64)
        large = np.array([1e30, -1e30, 3.4e38], dtype=np.float32)
        np.testing.assert_array_equal(round_half_away(large), large)

    def test_special_values(self):
        result = round_half_away(np.float32([np.inf, -np.inf, 0.0, -0.0, np.nan]))
        np.testing.assert_array_equal(result[:4], [np.inf, -np.inf, 0.0, 0.0])
        self.assertTrue(np.isnan(result[4]))
        np.testing.assert_array_equal(round_half_away([-3, 0, 4]), [-3, 0, 4])  # integers pass through

    def test_equals_exact_rounding(self):
        # The reference rounds in exact rational arithmetic: floor(|x| + 1/2) with the sign of x.
        def reference(value) -> float:
            exact = Fraction(float(value))
            magnitude = math.floor(abs(exact) + Fraction(1, 2))
            return float(-magnitude if exact < 0 else magnitude)

        rng = support.make_rng(122)
        for dtype in (np.float32, np.float64):
            halves = (np.arange(-300, 300) + 0.5).astype(dtype)
            limit = 2.0**23 if dtype is np.float32 else 2.0**52
            edge = (limit + np.arange(-6, 6) * 0.5).astype(dtype)  # the last halves that the type can hold
            base = np.concatenate([halves, edge, -edge, rng.standard_normal(3000) * 40, rng.standard_normal(500) * 1e6, rng.standard_normal(500) * 1e-3])
            values = base.astype(dtype)
            values = np.concatenate([values, np.nextafter(values, dtype(np.inf)), np.nextafter(values, dtype(-np.inf))])
            result = round_half_away(values)
            self.assertEqual(result.dtype, dtype)
            np.testing.assert_array_equal(result, np.array([reference(v) for v in values], dtype=dtype))


class Float16Test(unittest.TestCase):
    def test_equals_the_runtime_conversion_bit_for_bit(self):
        values = probe_values()
        expected = np.array([runtime_float16_bits(float(v)) for v in values], dtype=np.uint16)
        np.testing.assert_array_equal(float32_to_float16_bits(values), expected)

    def test_exact_halves_go_away_from_zero(self):
        ties = midpoints()
        lower = float16_values(np.arange(0, 0x7BFF))
        upper = float16_values(np.arange(1, 0x7C00))
        np.testing.assert_array_equal(float32_to_float16(ties).astype(np.float64), upper)
        np.testing.assert_array_equal(float32_to_float16(-ties).astype(np.float64), -upper)
        # numpy (IEEE, halves to even) keeps the lower neighbour whenever its last bit is 0
        with np.errstate(over="ignore"):
            ieee = ties.astype(np.float16).astype(np.float64)
        even = np.arange(0, 0x7BFF) % 2 == 0
        np.testing.assert_array_equal(ieee[even], lower[even])
        np.testing.assert_array_equal(ieee[~even], upper[~even])
        self.assertEqual(int(np.count_nonzero(ieee != upper)), int(even.sum()))

    def test_equals_ieee_everywhere_else(self):
        rng = support.make_rng(122)
        values = np.concatenate([rng.standard_normal(20000), rng.standard_normal(5000) * 1e-6]).astype(np.float32)
        np.testing.assert_array_equal(float32_to_float16_bits(values), values.astype(np.float16).view(np.uint16))

    def test_range_limits(self):
        def bits(value):
            return int(float32_to_float16_bits(np.float32(value))[0])

        self.assertEqual(bits(65504.0), 0x7BFF)  # largest float16
        self.assertEqual(bits(65519.0), 0x7BFF)
        self.assertEqual(bits(65520.0), 0x7C00)  # halfway to the next power of two: infinity
        self.assertEqual(bits(-1e30), 0xFC00)
        self.assertEqual(bits(np.nan) & 0x7E00, 0x7E00)
        self.assertEqual(bits(2.0**-24), 0x0001)  # smallest subnormal
        self.assertEqual(bits(2.0**-25), 0x0001)  # exactly half of it: away from zero
        self.assertEqual(bits(np.nextafter(np.float32(2.0**-25), np.float32(0))), 0x0000)
        self.assertEqual(bits(-0.0), 0x8000)
        self.assertEqual(bits(1.0), 0x3C00)

    def test_shapes_and_round_trip(self):
        values = support.make_rng(123).standard_normal((3, 4, 5)).astype(np.float32)
        half = float32_to_float16(values)
        self.assertEqual((half.shape, half.dtype), ((3, 4, 5), np.float16))
        rounded = round_to_float16(values)
        self.assertEqual(rounded.dtype, np.float32)
        np.testing.assert_array_equal(round_to_float16(rounded), rounded)  # float16 values are fixed points
        np.testing.assert_allclose(rounded, values, rtol=2.0**-11)


if __name__ == "__main__":
    unittest.main()
