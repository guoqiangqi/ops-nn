# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch
import torch_npu

DTYPE_TOLERANCE = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float32: (1e-4, 1e-4),
}

SHAPES_2D = [
    (16, 32, 16),
    (32, 64, 32),
    (128, 256, 128),
    (1024, 1024, 1024),
]

SHAPES_BATCH = [
    (8, 16, 32, 16),
    (4, 8, 16, 8),
    (2, 4, 32, 4),
]

VALID_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

CUBE_MATH_TYPES = [0, 1, 3]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
class TestMatMulBasic:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("m,k,n", SHAPES_2D)
    def test_2d_matmul_precision(self, dtype, m, k, n):
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_npu = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_npu.cpu().float(), result_cpu.float(), rtol=rtol, atol=atol)
        assert result_npu.shape == torch.Size([m, n])
        assert result_npu.dtype == dtype

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_output_dtype_matches_input(self, dtype):
        m, k, n = 16, 32, 16
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.dtype == dtype

    def test_output_device_is_npu(self):
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.device.type in ("npu", "privateuseone")

    def test_2d_via_dispatcher(self):
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([16, 16])

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_default_cube_math_type(self, dtype):
        m, k, n = 16, 32, 16
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_default = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        result_explicit = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2, cubeMathType=0)
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_default.cpu().float(), result_explicit.cpu().float(), rtol=rtol, atol=atol)


# @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
# class TestMatMulBatch:

#     @pytest.mark.parametrize("dtype", VALID_DTYPES)
#     @pytest.mark.parametrize("batch,m,k,n", SHAPES_BATCH)
#     def test_3d_batch_matmul(self, dtype, batch, m, k, n):
#         x1 = torch.randn(batch, m, k, dtype=dtype).npu()
#         x2 = torch.randn(batch, k, n, dtype=dtype).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         rtol, atol = DTYPE_TOLERANCE[dtype]
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=rtol, atol=atol)
#         assert result.shape == torch.Size([batch, m, n])

#     def test_broadcast_batch(self):
#         x1 = torch.randn(4, 8, 16, 32, dtype=torch.float16).npu()
#         x2 = torch.randn(1, 8, 32, 16, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([4, 8, 16, 16])

#     @pytest.mark.parametrize("dims", [3, 4, 5])
#     def test_nd_matmul(self, dims):
#         batch_sizes = [4] * (dims - 2)
#         m, k, n = 16, 32, 16
#         shape1 = batch_sizes + [m, k]
#         shape2 = batch_sizes + [k, n]
#         x1 = torch.randn(*shape1, dtype=torch.float16).npu()
#         x2 = torch.randn(*shape2, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == expected.shape

#     @pytest.mark.parametrize("dims", [3, 4, 5])
#     def test_nd_matmul_precision(self, dims):
#         batch_sizes = [4] * (dims - 2)
#         m, k, n = 16, 32, 16
#         shape1 = batch_sizes + [m, k]
#         shape2 = batch_sizes + [k, n]
#         for dtype in VALID_DTYPES:
#             x1 = torch.randn(*shape1, dtype=dtype).npu()
#             x2 = torch.randn(*shape2, dtype=dtype).npu()
#             result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#             expected = torch.matmul(x1.cpu(), x2.cpu())
#             rtol, atol = DTYPE_TOLERANCE[dtype]
#             assert torch.allclose(result.cpu().float(), expected.float(), rtol=rtol, atol=atol)


# @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
# class TestMatMulCubeMathType:

#     @pytest.mark.parametrize("cubeMathType", CUBE_MATH_TYPES)
#     def test_cube_math_type_fp16(self, cubeMathType):
#         m, k, n = 16, 32, 16
#         x1 = torch.randn(m, k, dtype=torch.float16).npu()
#         x2 = torch.randn(k, n, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2, cubeMathType=cubeMathType)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([m, n])

#     @pytest.mark.parametrize("cubeMathType", CUBE_MATH_TYPES)
#     def test_cube_math_type_bf16(self, cubeMathType):
#         m, k, n = 16, 32, 16
#         x1 = torch.randn(m, k, dtype=torch.bfloat16).npu()
#         x2 = torch.randn(k, n, dtype=torch.bfloat16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2, cubeMathType=cubeMathType)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-2, atol=1e-2)
#         assert result.shape == torch.Size([m, n])

#     def test_fp32_allow_down_precision(self):
#         m, k, n = 16, 32, 16
#         x1 = torch.randn(m, k, dtype=torch.float32).npu()
#         x2 = torch.randn(k, n, dtype=torch.float32).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2, cubeMathType=1)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu(), expected, rtol=1e-2, atol=1e-2)
#         assert result.shape == torch.Size([m, n])


# @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
# class TestMatMulEdgeCases:

#     def test_1d_dot_product(self):
#         x1 = torch.randn(32, dtype=torch.float16).npu()
#         x2 = torch.randn(32, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.dot(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([])

#     def test_1d_x_2d(self):
#         x1 = torch.randn(32, dtype=torch.float16).npu()
#         x2 = torch.randn(32, 16, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([16])

#     def test_2d_x_1d(self):
#         x1 = torch.randn(16, 32, dtype=torch.float16).npu()
#         x2 = torch.randn(32, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([16])

#     def test_small_shape(self):
#         x1 = torch.randn(2, 3, dtype=torch.float16).npu()
#         x2 = torch.randn(3, 2, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([2, 2])

#     def test_large_shape(self):
#         x1 = torch.randn(512, 512, dtype=torch.float16).npu()
#         x2 = torch.randn(512, 512, dtype=torch.float16).npu()
#         result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         expected = torch.matmul(x1.cpu(), x2.cpu())
#         assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#         assert result.shape == torch.Size([512, 512])

#     def test_dtype_mismatch_raises(self):
#         x1 = torch.randn(16, 32, dtype=torch.float16).npu()
#         x2 = torch.randn(32, 16, dtype=torch.float32).npu()
#         with pytest.raises(RuntimeError):
#             torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
