#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Compare the complete BCE golden with empty identities and scalar math."""

import importlib.util
from itertools import product
import logging
import math
from pathlib import Path
import unittest

import ml_dtypes
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "actual_bce_golden", ROOT / "loss/binary_cross_entropy/tests/assets/golden.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
DTYPES = (np.float16, np.float32, ml_dtypes.bfloat16)
EMPTY_SHAPES = (
    (0,),
    (0, 5),
    (3, 0),
    (2, 0, 4),
    (2, 3, 0),
    (1, 0, 2, 1),
    (2, 1, 1, 0, 1, 1, 1, 1),
)
CONTROL_SHAPES = ((1,), (2, 3), (2, 1, 3), (1, 2, 1, 1, 1, 1, 1, 2))


def independent_reference(x, target, weight, reduction):
    terms = []
    weights = np.ones(x.shape, dtype=np.float64) if weight is None else weight
    for probability, label, importance in zip(x.flat, target.flat, weights.flat):
        probability, label, importance = map(float, (probability, label, importance))
        log_p = math.log(probability) if probability else -math.inf
        log_q = math.log1p(-probability) if probability < 1 else -math.inf
        terms.append(
            -importance * (label * max(log_p, -100) + (1 - label) * max(log_q, -100))
        )
    if reduction == "none":
        return np.asarray(terms, dtype=x.dtype).reshape(x.shape)
    value = math.fsum(terms)
    if reduction == "mean":
        value /= x.size
    return np.asarray(value, dtype=x.dtype)


class BCEGoldenEmptyReductionTest(unittest.TestCase):
    cases = 0

    def assert_unchanged(self, snapshots):
        for array, dtype, shape, strides, data in snapshots:
            self.assertEqual(array.dtype, dtype)
            self.assertEqual(array.shape, shape)
            self.assertEqual(array.strides, strides)
            self.assertEqual(array.tobytes(), data)

    def call_golden(self, x, target, weight, reduction):
        type(self).cases += 1
        arrays = (x, target) if weight is None else (x, target, weight)
        before = [(a, a.dtype, a.shape, a.strides, a.tobytes()) for a in arrays]
        # Legal endpoint probabilities use log(0), then the production -100 clamp.
        with np.errstate(divide="ignore"):
            actual = MODULE.binary_cross_entropy_golden(
                x, target, weight, reduction=reduction
            )
        self.assert_unchanged(before)
        self.assertEqual(np.asarray(actual).dtype, x.dtype)
        return np.asarray(actual)

    def run_empty(self, reduction):
        for dtype, shape, weighted in product(DTYPES, EMPTY_SHAPES, (False, True)):
            with self.subTest(dtype=str(dtype), shape=shape, weighted=weighted):
                x = np.empty(shape, dtype=dtype)
                target = np.empty_like(x)
                weight = np.empty_like(x) if weighted else None
                actual = self.call_golden(x, target, weight, reduction)
                expected_shape = shape if reduction == "none" else ()
                self.assertEqual(actual.shape, expected_shape)
                if reduction == "none":
                    self.assertEqual(actual.size, 0)
                elif reduction == "sum":
                    self.assertEqual(float(actual), 0.0)
                else:
                    self.assertTrue(np.isnan(actual.astype(np.float64)).all())

    def test_empty_none_keeps_shape(self):
        self.run_empty("none")

    def test_empty_sum_is_zero(self):
        self.run_empty("sum")

    def test_empty_mean_is_nan(self):
        self.run_empty("mean")

    def test_nonempty_strided_controls(self):
        combinations = product(
            DTYPES, CONTROL_SHAPES, ("none", "mean", "sum"), (False, True)
        )
        tolerances = {"float32": 5e-7, "float16": 2e-3, "bfloat16": 1.6e-2}
        for dtype, shape, reduction, weighted in combinations:
            with self.subTest(
                dtype=str(dtype), shape=shape, reduction=reduction, weighted=weighted
            ):
                storage = np.resize(
                    np.array([0, 0.25, 0.5, 0.75, 1], dtype=dtype),
                    (*shape[:-1], shape[-1] * 2),
                )
                x = storage[..., ::2]
                target = np.resize(
                    np.array([0, 1, 0.5, 0.25, 0.75], dtype=dtype), shape
                )
                weight = (
                    (np.arange(x.size).reshape(shape) % 3 + 1).astype(dtype)
                    if weighted
                    else None
                )
                expected = independent_reference(x, target, weight, reduction)
                actual = self.call_golden(x, target, weight, reduction)
                self.assertEqual(actual.shape, expected.shape)
                self.assertTrue(np.isfinite(actual.astype(np.float64)).all())
                tolerance = tolerances[x.dtype.name]
                np.testing.assert_allclose(
                    actual.astype(np.float64),
                    expected.astype(np.float64),
                    rtol=tolerance,
                    atol=tolerance,
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        unittest.main(verbosity=2)
    finally:
        logging.info(
            "Actual complete golden cases: %d", BCEGoldenEmptyReductionTest.cases
        )
