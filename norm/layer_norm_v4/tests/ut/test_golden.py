#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU regression tests for LayerNormV4 golden and native third-party adapters."""

import ast
import csv
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch

_SPEC = importlib.util.spec_from_file_location(
    "layer_norm_v4_golden", Path(__file__).parents[1] / "assets/golden.py"
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


class GoldenTest(unittest.TestCase):
    def test_kernel_uses_normalized_shape_length(self):
        x = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        axes = (1, 2)
        mean = x.mean(axis=axes, keepdims=True)
        rstd = 1 / np.sqrt(((x - mean) ** 2).mean(axis=axes, keepdims=True) + 1e-5)
        expected = ((x - mean) * rstd, mean.astype(np.float32), rstd.astype(np.float32))
        for ns in (np.array([-99, 0]), np.array([3, 4])):
            actual = golden.layer_norm_v4_golden(x, ns, output_dtypes=["float64"] * 3)
            for result, reference in zip(actual, expected):
                np.testing.assert_allclose(result, reference, rtol=1e-14, atol=1e-14)

    def test_kernel_rejects_invalid_rank_and_affine_shape(self):
        x = np.ones((2, 3), dtype=np.float32)
        for ns in (np.zeros((1, 1)), np.zeros(3), np.zeros(0)):
            with self.assertRaises(ValueError):
                golden.layer_norm_v4_golden(x, ns)
        # Gamma must not override the normalization rank carried by ns.
        with self.assertRaises(RuntimeError):
            golden.layer_norm_v4_golden(x, np.zeros(2), np.ones(3, dtype=np.float32))

    def test_kernel_output_types_ignore_framework_metadata(self):
        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                x = np.array([[1, 2, 4]], dtype=dtype)
                outputs = golden.layer_norm_v4_golden(
                    x, np.array(3), output_dtypes=["float64"] * 3
                )
                self.assertEqual(
                    [t.dtype for t in outputs],
                    [np.dtype(dtype), np.dtype("float32"), np.dtype("float32")],
                )
                mean = x.astype(np.float64).mean(axis=-1, keepdims=True)
                rstd = 1 / np.sqrt(
                    ((x.astype(np.float64) - mean) ** 2).mean(axis=-1, keepdims=True)
                    + 1e-5
                )
                np.testing.assert_allclose(
                    outputs[1], mean.astype(np.float32), rtol=1e-6
                )
                np.testing.assert_allclose(
                    outputs[2], rstd.astype(np.float32), rtol=1e-6
                )

    def test_fp32_reference_cancellation_and_overflow(self):
        for values in ([10000, 10000.001, 10000.002], [1e20, -1e20]):
            with self.subTest(values=values):
                x = np.array([values], dtype=np.float32)
                wide = x.astype(np.float64)
                mean = wide.mean(axis=-1, keepdims=True)
                rstd = 1 / np.sqrt(
                    ((wide - mean) ** 2).mean(axis=-1, keepdims=True) + 1e-5
                )
                expected = [
                    a.astype(np.float32) for a in ((wide - mean) * rstd, mean, rstd)
                ]
                ns = [x.shape[-1]]
                kernel = golden.layer_norm_v4_golden(x, np.array(ns))
                aclnn = golden.aclnn_layer_norm_golden(torch.from_numpy(x), ns)
                e2e = golden.torch_layer_norm_golden(torch.from_numpy(x), ns)
                for results in (
                    kernel,
                    [t.numpy() for t in aclnn],
                    [t.numpy() for t in e2e],
                ):
                    for actual, reference in zip(results, expected):
                        self.assertEqual(actual.dtype, np.float32)
                        np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=0)

    def test_api_goldens_reject_invalid_normalized_shape(self):
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        for fn in (golden.aclnn_layer_norm_golden, golden.torch_layer_norm_golden):
            for ns in ([99], [], [2, 3, 4]):
                with self.subTest(fn=fn.__name__, ns=ns):
                    with self.assertRaises(RuntimeError):
                        fn(x, ns)
        # An actual empty E2E weight is not a Kernel placeholder.
        with self.assertRaises(RuntimeError):
            golden.torch_layer_norm_golden(x, [3], torch.empty(0))

    def test_e2e_promoted_mixed_dtype(self):
        x = torch.tensor([[1, 2, 4]], dtype=torch.float32)
        weight = torch.tensor([1, 2, 3], dtype=torch.float64)
        bias = torch.tensor([0, 1, 2], dtype=torch.float64)
        mean = x.double().mean(dim=-1, keepdim=True)
        variance = ((x.double() - mean) ** 2).mean(dim=-1, keepdim=True)
        expected = (
            (x.double() - mean) / torch.sqrt(variance + 1e-5) * weight + bias
        ).float()
        actual = golden.torch_layer_norm_golden(x, [3], weight, bias)[0]
        torch.testing.assert_close(actual, expected)

    def test_aclnn_output_dtypes(self):
        x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        outputs = golden.aclnn_layer_norm_golden(
            x,
            [3],
            out=torch.empty_like(x, dtype=torch.float16),
            meanOutOptional=torch.empty(2, 1, dtype=torch.float64),
            rstdOutOptional=torch.empty(2, 1, dtype=torch.float32),
        )
        self.assertEqual(
            [t.dtype for t in outputs], [torch.float16, torch.float64, torch.float32]
        )

    def test_kernel_optional_placeholders(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        empty = np.empty(0, dtype=np.float32)
        expected = golden.layer_norm_v4_golden(x, np.array([0]))
        actual = golden.layer_norm_v4_golden(x, np.array([0]), empty, empty)
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result, reference)

    def test_third_party_optional_mixed_dtype(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.arange(6, dtype=dtype).reshape(2, 3)
            affine = torch.ones(3, dtype=torch.float32)
            for weight, bias in ((None, None), (affine, None), (None, affine)):
                expected = torch.ops.aten.native_layer_norm(x, [3], weight, bias, 1e-5)
                for adapter, ns in (
                    (golden.LayerNormV4TorchThirdParty(), torch.tensor([0])),
                    (golden.AclnnLayerNormTorchThirdParty(), [3]),
                ):
                    actual = adapter(x, ns, weight, bias)
                    for result, reference in zip(actual, expected):
                        torch.testing.assert_close(result, reference.to(result.dtype))

    def test_third_party_does_not_allocate_cpu_affine(self):
        x = torch.empty(2, 3, device="meta")
        for adapter, ns in (
            (golden.LayerNormV4TorchThirdParty(), torch.empty(1, device="meta")),
            (golden.AclnnLayerNormTorchThirdParty(), [3]),
        ):
            outputs = adapter(x, ns)
            self.assertTrue(all(t.device.type == "meta" for t in outputs))

    def test_existing_csv_output_contracts(self):
        # Include the disabled row as well as the 21 enabled cases.
        import ml_dtypes  # noqa: F401 - register numpy bfloat16

        rng = np.random.default_rng(42)
        path = Path(__file__).parents[1] / "st/arch35/ttk_kernel_layer_norm_v4_st.csv"
        with path.open() as stream:
            for row in csv.DictReader(stream):
                with self.subTest(case=row["testcase_name"]):
                    shapes = ast.literal_eval(row["input_shapes"])
                    dtypes = ast.literal_eval(row["input_dtypes"])
                    inputs = [
                        None
                        if shape is None
                        else rng.uniform(-1, 1, shape).astype(dtype)
                        for shape, dtype in zip(shapes, dtypes)
                    ]
                    out_dtypes = ast.literal_eval(row["output_dtypes"])
                    outputs = golden.layer_norm_v4_golden(
                        *inputs,
                        **ast.literal_eval(row["attributes"]),
                        output_dtypes=out_dtypes,
                    )
                    self.assertEqual(
                        tuple(t.shape for t in outputs),
                        ast.literal_eval(row["output_shapes"]),
                    )
                    self.assertEqual(tuple(str(t.dtype) for t in outputs), out_dtypes)


if __name__ == "__main__":
    unittest.main()
