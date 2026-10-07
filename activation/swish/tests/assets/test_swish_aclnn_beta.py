#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Host regression of the registered Swish goldens and optional beta contract."""

import importlib.util
import itertools
import unittest
from pathlib import Path

import numpy as np
import torch

SOURCE = Path(__file__).with_name("golden.py")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
BETAS = (-2.0, 0.0, 0.5, 1.0, 2.0, 3.0)
VALUES = (-100, -10, -2, -1, -0.5, -0.0, 0, 0.5, 1, 2, 10, 100)


def reference(value, beta):
    """Evaluate the documented formula independently in float64."""
    data = value.to(torch.float64).numpy()
    scale = float(np.float32(beta))
    result = data * np.exp(-np.logaddexp(0.0, -scale * data))
    return torch.from_numpy(np.asarray(result)).to(value.dtype)


def scalar_value(beta, kind):
    factories = {
        "python": float,
        "numpy32": np.float32,
        "numpy64": np.float64,
        "torch64": lambda number: torch.tensor(number, dtype=torch.float64),
    }
    return factories[kind](beta)


def shaped_values(dtype):
    vector = torch.tensor(VALUES, dtype=dtype)
    return {
        "scalar": torch.tensor(-2.0, dtype=dtype),
        "non_contiguous": vector.reshape(3, 4).transpose(0, 1),
        "rank8": vector.reshape(1, 1, 1, 1, 1, 1, 3, 4),
        "empty_vector": torch.empty((0,), dtype=dtype),
        "empty_matrix": torch.empty((2, 0), dtype=dtype),
    }


class TestSwishAclnnBeta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("swish_host_golden", SOURCE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.aclnn = staticmethod(
            getattr(module, module.__golden__["aclnn"]["aclnnSwish"])
        )
        cls.kernel = staticmethod(getattr(module, module.__golden__["kernel"]["swish"]))

    def check_aclnn(self, value, beta, omit=False):
        before = value.clone()
        out = torch.full_like(value, 7)
        out_before = out.clone()
        options = {} if omit else {"betaOptional": beta}
        result = self.aclnn(value, out=out, **options)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        actual = result[0]
        self.assertEqual(actual.shape, value.shape)
        self.assertEqual(actual.dtype, value.dtype)
        effective_beta = 1.0 if omit or beta is None else float(beta)
        expected = reference(value, effective_beta)
        tolerance = {
            torch.float16: 0.002,
            torch.bfloat16: 0.01,
            torch.float32: 0.000002,
        }
        torch.testing.assert_close(
            actual, expected, rtol=tolerance[value.dtype], atol=0.0000004
        )
        if effective_beta == 0:
            torch.testing.assert_close(actual, value / 2, rtol=0, atol=0)
        if effective_beta == 1:
            torch.testing.assert_close(
                actual, torch.nn.functional.silu(value), rtol=0, atol=0
            )
        torch.testing.assert_close(value, before, rtol=0, atol=0)
        torch.testing.assert_close(out, out_before, rtol=0, atol=0)

    def test_explicit_beta_and_scalar_representations(self):
        kinds = ("python", "numpy32", "numpy64", "torch64")
        for dtype, beta, kind in itertools.product(DTYPES, BETAS, kinds):
            with self.subTest(dtype=dtype, beta=beta, representation=kind):
                self.check_aclnn(
                    torch.tensor(VALUES, dtype=dtype), scalar_value(beta, kind)
                )

    def test_omitted_and_none_beta_default_to_one(self):
        for dtype, omit in itertools.product(DTYPES, (False, True)):
            with self.subTest(dtype=dtype, omitted=omit):
                self.check_aclnn(torch.tensor(VALUES, dtype=dtype), None, omit=omit)

    def test_shapes_empty_and_non_contiguous_inputs(self):
        for dtype, beta, name in itertools.product(
            DTYPES, (0.0, 0.5, 1.0, 2.0), tuple(shaped_values(torch.float32))
        ):
            with self.subTest(dtype=dtype, beta=beta, shape=name):
                self.check_aclnn(shaped_values(dtype)[name], beta)

    def test_kernel_registration_remains_unchanged(self):
        for dtype, scale, soc in itertools.product(
            (np.float16, np.float32), (-2.0, 0.0, 1.0, 2.0), ("Ascend910B", "Ascend950")
        ):
            with self.subTest(dtype=dtype, scale=scale, soc=soc):
                self.check_kernel(dtype, scale, soc)

    def check_kernel(self, dtype, scale, soc):
        value = np.asarray([-2, -1, 0, 1, 2], dtype=dtype)
        before = value.tobytes()
        actual = self.kernel(value, scale=scale, short_soc_version=soc)
        expected = reference(torch.from_numpy(value), scale).numpy()
        self.assertEqual(actual.dtype, value.dtype)
        self.assertEqual(actual.shape, value.shape)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=0.002 if dtype == np.float16 else 0.000002,
            atol=0.0000004,
        )
        self.assertEqual(value.tobytes(), before)


if __name__ == "__main__":
    unittest.main()
