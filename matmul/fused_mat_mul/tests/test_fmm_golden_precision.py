#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression tests for FusedMatMul golden rounding boundaries."""

from pathlib import Path
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "assets"))

from fmm_aclnn_golden import _apply_cube_precision, torch_fused_matmul_core
from fmm_e2e_golden import (
    CannOpsNnFusedMatmulTestSpec,
    TorchNpuFusedMatmulTestSpec,
)
from fmm_kernel_golden import _kernel_compute
import matmul_golden_util as util


class FusedMatMulGoldenPrecisionTests(unittest.TestCase):
    def test_hf32_keeps_ten_fraction_bits_and_rounds_ties_away(self):
        bits = np.array(
            [
                0x3F800000,
                0x3F800FFF,
                0x3F801000,
                0x3F801001,
                0x3F802FFF,
                0x3F803000,
                0xBF800FFF,
                0xBF801000,
                0xBF801001,
                0xBF803000,
            ],
            dtype=np.uint32,
        )
        expected = np.array(
            [
                0x3F800000,
                0x3F800000,
                0x3F802000,
                0x3F802000,
                0x3F802000,
                0x3F804000,
                0xBF800000,
                0xBF802000,
                0xBF802000,
                0xBF804000,
            ],
            dtype=np.uint32,
        )
        actual = util.hf32_truncate_np(bits.view(np.float32))
        np.testing.assert_array_equal(actual.view(np.uint32), expected)
        np.testing.assert_array_equal(
            util.hf32_truncate_np(actual).view(np.uint32), expected
        )

    def test_hf32_preserves_zero_and_nonfinite_values(self):
        bits = np.array(
            [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001, 0xFFC00001],
            dtype=np.uint32,
        )
        actual = util.hf32_truncate_np(bits.view(np.float32))
        np.testing.assert_array_equal(actual.view(np.uint32), bits)

    def test_aclnn_hf32_input_conversion_uses_shared_rounding(self):
        bits = np.array([0x3F801000, 0x3F803000, 0xBF801000], dtype=np.uint32)
        tensor = torch.from_numpy(bits.view(np.float32).copy())
        for mode in (1, 3):
            with self.subTest(cube_math_type=mode):
                actual = _apply_cube_precision([tensor], mode)[0]
                np.testing.assert_array_equal(
                    actual.numpy().view(np.uint32),
                    np.array([0x3F802000, 0x3F804000, 0xBF802000], dtype=np.uint32),
                )

    def numpy_inputs(self, dtype, op):
        a_tail, b_tail = (
            (1 / 16, 1 / 16) if dtype == util.np_bfloat16 else (1 / 32, 1 / 64)
        )
        a = np.array([[1, a_tail]], dtype=dtype)
        b = np.array([[1], [b_tail]], dtype=dtype)
        x3 = np.array([[-1 if op == "add" else 3]], dtype=dtype)
        return a, b, x3

    def test_kernel_add_preserves_mode_specific_rounding(self):
        for dtype, name in ((np.float16, "float16"), (util.np_bfloat16, "bfloat16")):
            a, b, x3 = self.numpy_inputs(dtype, "add")
            mm = a.astype(np.float32) @ b.astype(np.float32)
            high = (mm + x3.astype(np.float32)).astype(dtype)
            normal = (mm.astype(dtype) + x3).astype(dtype)
            self.assertTrue(np.any(high != normal))
            for mode, expected in ((0, high), (1, normal)):
                with self.subTest(dtype=name, inner_precise=mode):
                    actual = _kernel_compute(
                        a,
                        b,
                        x3=x3,
                        fused_op_type="add",
                        inner_precise=mode,
                        output_dtypes=(name,),
                    )[0]
                    np.testing.assert_array_equal(actual, expected)
            default = _kernel_compute(
                a,
                b,
                x3=x3,
                fused_op_type="add",
                output_dtypes=(name,),
            )[0]
            np.testing.assert_array_equal(default, normal)

    def test_kernel_and_aclnn_fusion_precision_modes_agree(self):
        for dtype, name, torch_dtype in (
            (np.float16, "float16", torch.float16),
            (util.np_bfloat16, "bfloat16", torch.bfloat16),
        ):
            for op in ("add", "mul"):
                a, b, x3 = self.numpy_inputs(dtype, op)
                torch_inputs = [
                    torch.tensor(value.astype(np.float32), dtype=torch_dtype)
                    for value in (a, b, x3)
                ]
                for mode, math_type in ((0, 4), (1, 0)):
                    with self.subTest(dtype=name, op=op, inner_precise=mode):
                        kernel = _kernel_compute(
                            a,
                            b,
                            x3=x3,
                            fused_op_type=op,
                            inner_precise=mode,
                            output_dtypes=(name,),
                        )[0]
                        aclnn = torch_fused_matmul_core(
                            torch_inputs[0],
                            torch_inputs[1],
                            x3=torch_inputs[2],
                            fused_op_type=op,
                            out_dtype=torch_dtype,
                            cube_math_type=math_type,
                        )
                        np.testing.assert_array_equal(
                            kernel.astype(np.float32), aclnn.float().numpy()
                        )

    def test_kernel_mul_preserves_mode_specific_rounding(self):
        for dtype, name in ((np.float16, "float16"), (util.np_bfloat16, "bfloat16")):
            a, b, x3 = self.numpy_inputs(dtype, "mul")
            mm = a.astype(np.float32) @ b.astype(np.float32)
            high = (mm * x3.astype(np.float32)).astype(dtype)
            normal = (mm.astype(dtype) * x3).astype(dtype)
            self.assertTrue(np.any(high != normal))
            for mode, expected in ((0, high), (1, normal)):
                with self.subTest(dtype=name, inner_precise=mode):
                    actual = _kernel_compute(
                        a,
                        b,
                        x3=x3,
                        fused_op_type="mul",
                        inner_precise=mode,
                        output_dtypes=(name,),
                    )[0]
                    np.testing.assert_array_equal(actual, expected)
            default = _kernel_compute(
                a,
                b,
                x3=x3,
                fused_op_type="mul",
                output_dtypes=(name,),
            )[0]
            np.testing.assert_array_equal(default, normal)

    def test_aclnn_math4_preserves_fp32_fusion(self):
        for dtype in (torch.float16, torch.bfloat16):
            for ndim in (2, 3):
                for op in ("add", "mul"):
                    np_dtype = (
                        np.float16 if dtype == torch.float16 else util.np_bfloat16
                    )
                    a, b, x3 = self.numpy_inputs(np_dtype, op)
                    a = torch.tensor(a.astype(np.float32), dtype=dtype)
                    b = torch.tensor(b.astype(np.float32), dtype=dtype)
                    x3 = torch.tensor(x3.astype(np.float32), dtype=dtype)
                    if ndim == 3:
                        a, b, x3 = (value.unsqueeze(0) for value in (a, b, x3))
                    mm = a.float() @ b.float()
                    expected = (mm + x3.float() if op == "add" else mm * x3.float()).to(
                        dtype
                    )
                    with self.subTest(dtype=dtype, ndim=ndim, op=op):
                        actual = torch_fused_matmul_core(
                            a,
                            b,
                            x3=x3,
                            fused_op_type=op,
                            out_dtype=dtype,
                            cube_math_type=4,
                        )
                        self.assertTrue(torch.equal(actual, expected))

    def test_aclnn_default_mode_keeps_existing_rounding(self):
        for dtype in (torch.float16, torch.bfloat16):
            for op in ("add", "mul"):
                np_dtype = np.float16 if dtype == torch.float16 else util.np_bfloat16
                a, b, x3 = self.numpy_inputs(np_dtype, op)
                a = torch.tensor(a.astype(np.float32), dtype=dtype)
                b = torch.tensor(b.astype(np.float32), dtype=dtype)
                x3 = torch.tensor(x3.astype(np.float32), dtype=dtype)
                mm = (a.float() @ b.float()).to(dtype)
                expected = mm + x3 if op == "add" else mm * x3
                with self.subTest(dtype=dtype, op=op):
                    actual = torch_fused_matmul_core(
                        a,
                        b,
                        x3=x3,
                        fused_op_type=op,
                        out_dtype=dtype,
                        cube_math_type=0,
                    )
                    self.assertTrue(torch.equal(actual, expected))

    def test_aclnn_math4_does_not_promote_higher_rank_inputs(self):
        a, b, x3 = self.numpy_inputs(np.float16, "mul")
        a = torch.tensor(a).reshape(1, 1, 1, 2)
        b = torch.tensor(b).reshape(1, 1, 2, 1)
        x3 = torch.tensor(x3).reshape(1, 1, 1, 1)
        expected = (a.float() @ b.float()).half() * x3
        actual = torch_fused_matmul_core(
            a,
            b,
            x3=x3,
            fused_op_type="mul",
            out_dtype=torch.float16,
            cube_math_type=4,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_nondefault_scale_add_stays_fp32(self):
        a, b, x3 = self.numpy_inputs(util.np_bfloat16, "add")
        a = torch.tensor(a.astype(np.float32), dtype=torch.bfloat16)
        b = torch.tensor(b.astype(np.float32), dtype=torch.bfloat16)
        x3 = torch.tensor(x3.astype(np.float32), dtype=torch.bfloat16)
        expected = (2 * (a.float() @ b.float()) + 0.5 * x3.float()).bfloat16()
        actual = torch_fused_matmul_core(
            a,
            b,
            x3=x3,
            fused_op_type="add",
            out_dtype=torch.bfloat16,
            cube_math_type=0,
            alpha=2,
            beta=0.5,
        )
        self.assertTrue(torch.equal(actual, expected))

    def test_e2e_goldens_preserve_configured_cube_math_type(self):
        a, b, x3 = self.numpy_inputs(util.np_bfloat16, "mul")
        a = torch.tensor(a.astype(np.float32), dtype=torch.bfloat16)
        b = torch.tensor(b.astype(np.float32), dtype=torch.bfloat16)
        x3 = torch.tensor(x3.astype(np.float32), dtype=torch.bfloat16)
        expected = ((a.float() @ b.float()) * x3.float()).bfloat16()
        settings = SimpleNamespace(
            npu=SimpleNamespace(matmul=SimpleNamespace(cube_math_type=4))
        )
        with mock.patch.dict(sys.modules, {"torch_npu": settings}):
            with mock.patch.dict(os.environ, {"TORCH_NPU_USE_COMPATIBLE_IMPL": "0"}):
                for spec in (TorchNpuFusedMatmulTestSpec, CannOpsNnFusedMatmulTestSpec):
                    with self.subTest(spec=spec.__name__):
                        actual = spec.golden(a, b, x3=x3, fused_op_type="mul")
                        self.assertTrue(torch.equal(actual, expected))
        settings.npu.matmul.cube_math_type = 3
        a = torch.tensor([[1.00048828125]], dtype=torch.float32)
        b = torch.ones((1, 1), dtype=torch.float32)
        expected = torch.tensor([[1.0009765625]], dtype=torch.float32)
        with mock.patch.dict(sys.modules, {"torch_npu": settings}):
            actual = CannOpsNnFusedMatmulTestSpec.golden(a, b, fused_op_type="relu")
            self.assertTrue(torch.equal(actual, expected))

    def test_project_e2e_golden_matches_compatible_precision_override(self):
        a, b, x3 = self.numpy_inputs(util.np_bfloat16, "mul")
        a = torch.tensor(a.astype(np.float32), dtype=torch.bfloat16)
        b = torch.tensor(b.astype(np.float32), dtype=torch.bfloat16)
        x3 = torch.tensor(x3.astype(np.float32), dtype=torch.bfloat16)
        expected = ((a.float() @ b.float()) * x3.float()).bfloat16()
        settings = SimpleNamespace(
            npu=SimpleNamespace(matmul=SimpleNamespace(cube_math_type=0))
        )
        with mock.patch.dict(sys.modules, {"torch_npu": settings}):
            with mock.patch.dict(os.environ, {"TORCH_NPU_USE_COMPATIBLE_IMPL": "1"}):
                actual = CannOpsNnFusedMatmulTestSpec.golden(
                    a, b, x3=x3, fused_op_type="mul"
                )
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main(verbosity=2)
