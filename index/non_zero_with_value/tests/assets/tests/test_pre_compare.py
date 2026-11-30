# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression tests for valid-prefix deterministic normalization."""

import hashlib
import importlib.util
from pathlib import Path
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location(
    "non_zero_with_value_golden", Path(__file__).resolve().parents[1] / "golden.py"
)
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


def digest(outputs):
    return hashlib.md5(b"".join(a.tobytes() for a in outputs)).hexdigest()


def outputs(n=2, size=4, tail=7, dtype=np.float64):
    value = np.full(size, tail, dtype=dtype)
    value[:n] = np.arange(1, n + 1)
    index = np.full(2 * size, tail, dtype=np.int32)
    index[:n] = np.arange(n)
    index[size:size + n] = np.arange(n) + 10
    return [value, index, np.array([n], dtype=np.int32)]


class PreCompareTest(unittest.TestCase):
    def test_tail_variation_has_one_hash_without_mutating_inputs(self):
        left, right = outputs(tail=7), outputs(tail=99)
        before = [a.tobytes() for a in left + right]
        self.assertNotEqual(digest(left), digest(right))
        normalized = golden.NonZeroWithValueSpec.pre_compare(*left, *right)
        self.assertEqual(digest(normalized[:3]), digest(normalized[3:]))
        self.assertEqual(before, [a.tobytes() for a in left + right])
        for source, result in zip(left + right, normalized):
            self.assertFalse(np.shares_memory(source, result))

    def test_valid_value_and_coordinates_remain_failures(self):
        for slot, position in ((0, 1), (1, 1), (1, 5)):
            with self.subTest(slot=slot, position=position):
                left, right = outputs(), outputs()
                left[slot][position] = 123
                normalized = golden.NonZeroWithValueSpec.pre_compare(*left, *right)
                self.assertNotEqual(digest(normalized[:3]), digest(normalized[3:]))
                verdict = golden.NonZeroWithValueSpec.compare(*normalized)
                self.assertFalse(all(item["pass"] for item in verdict))

    def test_count_mismatch_is_preserved_and_rejected(self):
        left, right = outputs(n=1), outputs(n=2)
        normalized = golden.NonZeroWithValueSpec.pre_compare(*left, *right)
        self.assertEqual(int(normalized[2][0]), 1)
        self.assertEqual(int(normalized[5][0]), 2)
        self.assertNotEqual(digest(normalized[:3]), digest(normalized[3:]))
        self.assertFalse(all(v["pass"] for v in golden.NonZeroWithValueSpec.compare(*normalized)))

    def test_empty_zero_and_full_counts(self):
        for size, n in ((0, 0), (4, 0), (4, 4)):
            with self.subTest(size=size, n=n):
                left, right = outputs(n=n, size=size, tail=7), outputs(n=n, size=size, tail=99)
                normalized = golden.NonZeroWithValueSpec.pre_compare(*left, *right)
                self.assertEqual(digest(normalized[:3]), digest(normalized[3:]))
                self.assertTrue(all(v["pass"] for v in golden.NonZeroWithValueSpec.compare(*normalized)))

    def test_valid_float_and_uint64_bits_are_preserved(self):
        cases = (
            np.array([0x7FF8000000000001, 0x8000000000000000, 0x7FF0000000000000],
                     dtype=np.uint64).view(np.float64),
            np.array([2**64 - 1, 2**63 + 1, 1], dtype=np.uint64),
        )
        for values in cases:
            with self.subTest(dtype=values.dtype):
                left = outputs(n=3, size=3, dtype=values.dtype)
                left[0] = values.copy()
                normalized = golden.NonZeroWithValueSpec.pre_compare(*left, *left)
                self.assertEqual(normalized[0].dtype, values.dtype)
                self.assertEqual(normalized[0].tobytes(), values.tobytes())

    def test_invalid_count_is_not_clamped(self):
        for count in (np.array([-1]), np.array([5]), np.array([], dtype=np.int32),
                      np.array([1, 2]), np.array([1.5]), np.array([True])):
            with self.subTest(count=count):
                left, right = outputs(), outputs()
                left[2] = count
                with self.assertRaises(ValueError):
                    golden.NonZeroWithValueSpec.pre_compare(*left, *right)

    def test_invalid_index_capacity_is_rejected(self):
        left, right = outputs(), outputs()
        left[1] = np.zeros(7, dtype=np.int32)
        with self.assertRaises(ValueError):
            golden.NonZeroWithValueSpec.pre_compare(*left, *right)

if __name__ == "__main__":
    unittest.main()
