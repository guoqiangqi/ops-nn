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


def add_expansion(hi, lo, value, value_lo=None):
    """FP32 TwoSum plus the existing kernel's NaN-residual guards."""
    with np.errstate(all="ignore"):
        total = hi + value
        back = total - hi
        error = (hi - (total - back)) + (value - back)
        error = error + lo
        if value_lo is not None:
            error = error + value_lo
        error = np.where(np.isnan(error), np.float32(0), error)
        new_hi = total + error
        back = new_hi - total
        new_lo = (total - (new_hi - back)) + (error - back)
        new_lo = np.where(np.isnan(new_lo), np.float32(0), new_lo)
    return new_hi, new_lo


def reduce_blocks(values, tree):
    if tree == "numpy":
        return values.sum(axis=1, dtype=np.float32)
    while values.shape[1] > 1:
        half = values.shape[1] // 2
        values = (values[:, :half] + values[:, half:] if tree == "halves"
                  else values[:, 0::2] + values[:, 1::2])
    return values[:, 0]


def compensated_product(hi, lo):
    # FP64 intermediates model single FP32 FMA rounding for the tested values.
    def fma(a, b, c):
        return np.float32(np.float64(a) * np.float64(b) + np.float64(c))

    with np.errstate(all="ignore"):
        product = hi[0] * hi[1]
        error = fma(hi[0], hi[1], -product)
        error = fma(hi[0], lo[1], error)
        error = fma(lo[0], hi[1], error)
        error = fma(lo[0], lo[1], error)
        error = np.where(np.isfinite(error), error, np.float32(0))
        return np.where(error != 0, product + error, product)


def chunk_expansion(values, vector=64, fp32=False, tree="numpy"):
    """Two columns stand for CE and FW. One common reduction model is used by both schedules."""
    length = len(values)
    exact = uses_exact(length, vector)
    with np.errstate(all="ignore"):
        if not exact:
            return values.sum(axis=0, dtype=np.float32), np.zeros(2, np.float32), False
        pad = (-length) % vector
        padded = np.pad(values, ((0, pad), (0, 0)))
        padded = padded.reshape(-1, vector, 2)
        blocks = reduce_blocks(padded, tree)
        block_lows = None
        if fp32:
            high = (padded.view(np.uint32) & np.uint32(0xfffff000)).view(np.float32)
            high = np.where(np.isnan(padded), padded, high)
            low = padded - high
            low = np.where(np.isnan(low), np.float32(0), low)
            blocks, block_lows = reduce_blocks(high, tree), reduce_blocks(low, tree)
        hi = np.zeros(2, np.float32)
        lo = np.zeros(2, np.float32)
        for i, block in enumerate(blocks):
            hi, lo = add_expansion(hi, lo, block, None if block_lows is None else block_lows[i])
    return hi, lo, True


def append_chunk(hi, lo, part_hi, part_lo, exact):
    if exact:
        hi, lo = add_expansion(hi, lo, part_hi)
        return add_expansion(hi, lo, part_lo)
    with np.errstate(all="ignore"):
        return hi + part_hi, lo


def serial_sum(values, width, fp32=False, tree="numpy"):
    hi = np.zeros(2, np.float32)
    lo = np.zeros(2, np.float32)
    for start in range(0, len(values), width):
        hi, lo = append_chunk(hi, lo, *chunk_expansion(values[start:start + width], fp32=fp32, tree=tree))
    return hi, lo


def partition(chunks, cores):
    base, extra = divmod(chunks, cores)
    return [(i * base + min(i, extra), base + (i < extra)) for i in range(cores)]


def parallel_sum(values, width, cores, batch_size, fp32=False, tree="numpy"):
    chunks = (len(values) + width - 1) // width
    # Exact GM layout: one chunk has four 32B slots, of which the first float is used.
    workspace = np.full((chunks, 4, 8), np.nan, dtype=np.float32)
    written = np.zeros(chunks, np.int32)
    # Reverse completion order deliberately; result must not depend on core completion order.
    for first, count in reversed(partition(chunks, cores)):
        for chunk in range(first, first + count):
            start = chunk * width
            part_hi, part_lo, _ = chunk_expansion(values[start:start + width], fp32=fp32, tree=tree)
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

    def test_fp32_reduction_and_product_against_wide_reference(self):
        rng = np.random.default_rng(119)
        old_error, new_error = 0.0, 0.0
        # Same CE/FW ranges as 119/389; inputs are synthetic, not saved TTK dumps.
        for alpha, ce_range in ((0.02838080828568776, (-874, -174)),
                                (-4.870880645487781, (-0.874, -0.087))):
            for width in (4096, 7552, 8192):
                for tail in (7, 65, 1025):
                    length = 2 * width + tail
                    target = rng.integers(0, 2, length).astype(np.float32)
                    values = np.column_stack((rng.uniform(*ce_range, length).astype(np.float32) * target,
                                              np.float32(alpha) * target))
                    reference_sums = values.astype(np.float64).sum(axis=0)
                    reference = np.float32(reference_sums[0] * reference_sums[1])
                    ulp = abs(float(np.spacing(reference)))
                    for tree in ("numpy", "adjacent", "halves"):
                        hi, lo = serial_sum(values, width, fp32=True, tree=tree)
                        parallel = parallel_sum(values, width, 3, 2, fp32=True, tree=tree)
                        self.assert_same_float(hi, parallel[0])
                        self.assert_same_float(lo, parallel[1])
                        actual = float(compensated_product(hi, lo))
                        # Plain short tails retain their old rounding; bound the complete output.
                        self.assertLessEqual(abs(actual - float(reference)), ulp)
                        old_hi, _ = serial_sum(values, width, tree=tree)
                        old_error += abs(float(old_hi[0] * old_hi[1]) - float(reference)) / ulp
                        new_error += abs(actual - float(reference)) / ulp
                        if uses_exact(tail):
                            np.testing.assert_array_equal(hi.astype(np.float64) + lo, reference_sums)
                            self.assertEqual(actual, float(reference))
        self.assertLess(new_error, old_error)

    def test_fp32_split_preserves_special_values_and_subnormals(self):
        low_payload_nan = np.array([0x7f800001], np.uint32).view(np.float32)[0]
        for special in (np.float32(0), np.float32(np.inf), np.float32(-np.inf), low_payload_nan):
            values = np.zeros((4096 + 1025, 2), np.float32)
            values[:, 1] = 1
            values[0, 0] = special
            for tree in ("numpy", "adjacent", "halves"):
                with np.errstate(all="ignore"):
                    expected = np.prod(values.astype(np.float64).sum(axis=0)).astype(np.float32)
                    actual = compensated_product(*serial_sum(values, 4096, fp32=True, tree=tree))
                self.assert_same_float(np.asarray(actual), np.asarray(expected))
        rng = np.random.default_rng(389)
        values = rng.integers(1, 0x800000, (4096 + 1025, 2), dtype=np.uint32).view(np.float32)
        reference = values.astype(np.float64).sum(axis=0)
        for tree in ("numpy", "adjacent", "halves"):
            hi, lo = serial_sum(values, 4096, fp32=True, tree=tree)
            np.testing.assert_array_equal(hi.astype(np.float64) + lo, reference)

    def test_fp32_product_keeps_residual_and_signed_zero(self):
        hi = np.array([-4046256128, 219186.21875], np.float32)
        lo = np.array([-56.239898681640625, 0.006244286894798279], np.float32)
        expected = np.float32(np.prod(hi.astype(np.float64) + lo.astype(np.float64)))
        self.assertNotEqual(hi[0] * hi[1], expected)
        self.assertEqual(compensated_product(hi, lo), expected)
        for zero in (0.0, -0.0):
            for factor in (-1.0, 1.0):
                hi = np.array([zero, factor], np.float32)
                actual = compensated_product(hi, np.zeros(2, np.float32))
                self.assert_same_float(np.asarray(actual), np.asarray(hi[0] * hi[1]))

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
