#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU checks for the scheduling design; this does not execute AscendC instructions.

Run with Python + NumPy. Device compilation, ISA rounding, synchronization and
GEIR precision/performance still require an A5 environment.
"""

import unittest

import numpy as np


def terms(pred, target, weight, gamma, alpha):
    p = np.asarray(pred, dtype=np.float32)
    t = np.asarray(target, dtype=np.float32)
    w = np.float32(1) if weight is None else np.asarray(weight, dtype=np.float32)
    with np.errstate(all="ignore"):
        ce = ((-np.log(p)) * t) * w
        fw = ((np.exp(np.float32(gamma) * np.log(np.float32(1) - p))) * np.float32(alpha)) * t
    return ce, fw


def dense_rows(pred, target, weight, gamma, alpha):
    ce, fw = terms(pred, target, weight, gamma, alpha)
    with np.errstate(all="ignore"):
        return ((ce + np.float32(0)) * (fw + np.float32(0))).astype(pred.dtype)


def uses_exact(length, vector=64):
    blocks = (length + vector - 1) // vector
    return blocks > 1 and blocks > (length - 1).bit_length()


def add_expansion(hi, lo, value):
    """FP32 TwoSum plus the existing kernel's NaN-residual guards."""
    with np.errstate(all="ignore"):
        total = hi + value
        back = total - hi
        error = (hi - (total - back)) + (value - back)
        error = error + lo
        error = np.where(np.isnan(error), np.float32(0), error)
        new_hi = total + error
        back = new_hi - total
        new_lo = (total - (new_hi - back)) + (error - back)
        new_lo = np.where(np.isnan(new_lo), np.float32(0), new_lo)
    return new_hi, new_lo


def chunk_expansion(values, vector=64):
    """Two columns stand for CE and FW. One common reduction model is used by both schedules."""
    length = len(values)
    exact = uses_exact(length, vector)
    with np.errstate(all="ignore"):
        if not exact:
            return values.sum(axis=0, dtype=np.float32), np.zeros(2, np.float32), False
        pad = (-length) % vector
        padded = np.pad(values, ((0, pad), (0, 0)))
        blocks = padded.reshape(-1, vector, 2).sum(axis=1, dtype=np.float32)
        hi = np.zeros(2, np.float32)
        lo = np.zeros(2, np.float32)
        for block in blocks:
            hi, lo = add_expansion(hi, lo, block)
    return hi, lo, True


def append_chunk(hi, lo, part_hi, part_lo, exact):
    if exact:
        hi, lo = add_expansion(hi, lo, part_hi)
        return add_expansion(hi, lo, part_lo)
    with np.errstate(all="ignore"):
        return hi + part_hi, lo


def serial_sum(values, width):
    hi = np.zeros(2, np.float32)
    lo = np.zeros(2, np.float32)
    for start in range(0, len(values), width):
        hi, lo = append_chunk(hi, lo, *chunk_expansion(values[start:start + width]))
    return hi, lo


def partition(chunks, cores):
    base, extra = divmod(chunks, cores)
    return [(i * base + min(i, extra), base + (i < extra)) for i in range(cores)]


def parallel_sum(values, width, cores, batch_size):
    chunks = (len(values) + width - 1) // width
    # Exact GM layout: one chunk has four 32B slots, of which the first float is used.
    workspace = np.full((chunks, 4, 8), np.nan, dtype=np.float32)
    written = np.zeros(chunks, np.int32)
    # Reverse completion order deliberately; result must not depend on core completion order.
    for first, count in reversed(partition(chunks, cores)):
        for chunk in range(first, first + count):
            start = chunk * width
            part_hi, part_lo, _ = chunk_expansion(values[start:start + width])
            workspace[chunk, :2, :] = part_hi[:, None]
            workspace[chunk, 2:, :] = part_lo[:, None]
            written[chunk] += 1
    np.testing.assert_array_equal(written, np.ones(chunks, np.int32))
    hi = np.zeros(2, np.float32)
    lo = np.zeros(2, np.float32)
    for first in range(0, chunks, batch_size):
        for chunk in range(first, min(first + batch_size, chunks)):
            length = min(width, len(values) - chunk * width)
            hi, lo = append_chunk(hi, lo, workspace[chunk, :2, 0], workspace[chunk, 2:, 0], uses_exact(length))
    return hi, lo


class SoftmaxFocalLossScheduleModel(unittest.TestCase):
    def assert_same_float(self, left, right):
        np.testing.assert_array_equal(np.isnan(left), np.isnan(right))
        valid = ~np.isnan(left)
        # Includes sign of zero, infinities and every finite FP32 rounding bit.
        np.testing.assert_array_equal(left[valid].view(np.uint32), right[valid].view(np.uint32))

    def test_dense_rows_match_original_finite_reduction(self):
        rng = np.random.default_rng(44)
        for dtype in (np.float16, np.float32):
            pred = rng.uniform(0.001, 0.999, 4099).astype(dtype)
            target = rng.integers(-2, 3, pred.shape, dtype=np.int32)
            for weight_dtype in (None, np.float16, np.float32):
                weight = None if weight_dtype is None else rng.uniform(-2, 2, pred.shape).astype(weight_dtype)
                for gamma, alpha in ((2, 0.25), (0, 0.25), (1.25, -0.4), (-1.5, 0), (-1.5, 0.5)):
                    ce, fw = terms(pred, target, weight, gamma, alpha)
                    # Original R=1 path reduces one live value and seven padding zeros.
                    ce_pad = np.pad(ce[:, None], ((0, 0), (0, 7)))
                    fw_pad = np.pad(fw[:, None], ((0, 0), (0, 7)))
                    with np.errstate(all="ignore"):
                        expected = ((ce_pad.sum(1) + np.float32(0)) *
                                    (fw_pad.sum(1) + np.float32(0))).astype(dtype)
                    actual = dense_rows(pred, target, weight, gamma, alpha)
                    np.testing.assert_array_equal(actual.view(f'u{dtype().itemsize}'),
                                                  expected.view(f'u{dtype().itemsize}'))

    def test_dense_rows_keep_endpoint_and_nonfinite_semantics(self):
        pred = np.array([0, 1, -1, 2, np.nan, np.inf, -np.inf, 0.5, 0.01], np.float32)
        target = np.array([0, 1, 1, 0, 1, 0, 1, 0, -1], np.int32)
        weight = np.array([1, 0, np.inf, 1, 1, -1, 1, np.inf, -2], np.float32)
        for gamma, alpha in ((2, 0.25), (0, 0), (-2, 0.5), (-1e30, 1)):
            ce, fw = terms(pred, target, weight, gamma, alpha)
            # Mathematical length-one reduction, with no artificial padded elements.
            with np.errstate(all="ignore"):
                expected = ce[:, None].sum(1) * fw[:, None].sum(1)
            self.assert_same_float(dense_rows(pred, target, weight, gamma, alpha), expected)

    def test_split_row_preserves_order_for_plain_and_compensated_tails(self):
        rng = np.random.default_rng(118)
        for width in (256, 4096):
            for tail in (1, 7, 63, 64, 65, 511, 1024):
                if tail > width:
                    continue
                values = rng.normal(size=(width * 9 + tail, 2)).astype(np.float32)
                values[::7] *= np.float32(65536)
                values[1::7] *= np.float32(1e-4)
                expected = serial_sum(values, width)
                for cores, batch in ((2, 1), (3, 4), (8, 64)):
                    actual = parallel_sum(values, width, cores, batch)
                    self.assert_same_float(expected[0], actual[0])
                    self.assert_same_float(expected[1], actual[1])
                # Check the final finite sum against an independently widened reference.
                reference = values.astype(np.float64).sum(0)
                error_bound = 16 * np.finfo(np.float32).eps * np.abs(values.astype(np.float64)).sum(0)
                self.assertTrue(np.all(np.abs(expected[0] - reference) <= error_bound))

    def test_issue_384_and_l0_020_tail_padding_cannot_inject_nan(self):
        rng = np.random.default_rng(42)
        cases = (
            ("384", np.float32, np.finfo(np.float32).tiny, -840.1202454591839,
             2.6167944635061098e38, True, (7, 65, 2382)),
            # Only the last vector/chunk needs replay: every preceding valid term is zero.
            ("L0_020", np.float16, 6.103515625e-05, -355.8479215796559,
             -5.235125367761064, False, (44, 129146668 % 8192, 129146668 % 10624)),
        )
        for name, dtype, value, gamma, alpha, has_weight, lengths in cases:
            for length in lengths:
                with self.subTest(case=name, length=length):
                    pred = np.full(length, value, dtype)
                    target = np.zeros(length, np.int32)
                    weight = rng.uniform(0, 0.001, length).astype(np.float32) if has_weight else None
                    padding = (-length) % 8
                    old_ce, old_fw = terms(np.pad(pred, (0, padding), constant_values=0.5),
                                           np.pad(target, (0, padding)),
                                           np.pad(weight, (0, padding)) if has_weight else None, gamma, alpha)
                    self.assertTrue(np.isnan(old_fw[length:]).all())
                    self.assertTrue(np.isnan(old_ce.sum() * old_fw.sum()))
                    # ZEROING + the aligned store mask writes zero padding, without computing it.
                    ce, fw = terms(pred, target, weight, gamma, alpha)
                    ce, fw = np.pad(ce, (0, padding)), np.pad(fw, (0, padding))
                    self.assertEqual(float(ce.sum() * fw.sum()), 0.0)
                    np.testing.assert_array_equal(ce[length:], np.zeros(padding, np.float32))
                    np.testing.assert_array_equal(fw[length:], np.zeros(padding, np.float32))
                    # Real invalid inputs still propagate, even with target=0.
                    pred[:2] = [0.0, 1.0]
                    ce, fw = terms(pred, target, weight, gamma, alpha)
                    self.assertTrue(np.isnan(ce[0]))
                    self.assertTrue(np.isnan(fw[1]))

    def test_split_row_keeps_zero_overflow_nan_and_infinity_behavior(self):
        for special in (np.float32(0), np.float32(-0.0), np.float32(np.inf),
                        np.float32(-np.inf), np.float32(np.nan), np.finfo(np.float32).max):
            values = np.zeros((4096 * 4 + 13, 2), np.float32)
            values[0:128, 0] = special
            values[4096:4224, 1] = special
            values[-1] = [np.float32(0.5), np.float32(-0.5)]
            expected = serial_sum(values, 4096)
            actual = parallel_sum(values, 4096, 3, 2)
            self.assert_same_float(expected[0], actual[0])
            self.assert_same_float(expected[1], actual[1])

    def test_chunk_ownership_covers_output_once_including_issue_118(self):
        for length in (8374558, 15313079, 28449707, 11833793, 15449593):
            for width in (4096, 8192, 10624):
                chunks = (length + width - 1) // width
                for cores in (2, 3, 32, 64):
                    spans = partition(chunks, cores)
                    self.assertLessEqual(max(n for _, n in spans) - min(n for _, n in spans), 1)
                    cursor = 0
                    for first, count in spans:
                        self.assertEqual(first, cursor)
                        self.assertEqual((first * width * 2) % 32, 0)
                        cursor += count
                    self.assertEqual(cursor, chunks)
                    self.assertEqual((chunks - 1) * width + (length - (chunks - 1) * width), length)

    def test_dense_tile_capacity_and_copy_boundaries(self):
        for available_ub in (65536, 131072, 221184):
            for cores in (1, 2, 32, 64):
                for count in (64, 65, 3216, 4032, 254016, 85722000):
                    block = ((count + 63) // 64 + cores - 1) // cores * 64
                    used = (count + block - 1) // block
                    for pred_bytes in (2, 4):
                        for weight_bytes in (0, 2, 4):
                            element_bytes = 2 * pred_bytes + 8 + weight_bytes
                            tile = min(block, (available_ub // element_bytes) // 64 * 64)
                            self.assertGreater(tile, 0)
                            self.assertLessEqual(tile * element_bytes, available_ub)
                            self.assertLessEqual(used, cores)
                            for core in range(used):
                                begin = core * block
                                end = min(count, begin + block)
                                self.assertEqual(begin * pred_bytes % 32, 0)
                                last_begin = begin + ((end - begin - 1) // tile) * tile
                                self.assertGreater(end - last_begin, 0)
                                self.assertLessEqual(end - last_begin, tile)
                                # Full-vector local loads stay inside the allocated tile.
                                self.assertLessEqual(((end - last_begin + 63) // 64) * 64, tile)


if __name__ == "__main__":
    unittest.main()
