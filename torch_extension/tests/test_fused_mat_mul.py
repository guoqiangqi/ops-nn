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


DTYPE_TOLERANCE = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float32: (1e-5, 1e-5),
}

SHAPES_2D = [
    (16, 16, 32),
    (32, 64, 128),
    (128, 256, 512),
    (1024, 1024, 1024),
]

SHAPES_BATCH = [
    (8, 16, 32, 16),
    (4, 8, 16, 16),
]

SHAPES_ND = [
    (4, 8, 16, 32, 16),
]

FUSED_OPS = ["add", "mul", "gelu_erf", "gelu_tanh", "relu"]

VALID_DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
@pytest.mark.skip(reason="FusedMatMul算子仅支持950芯片，当前NPU为910b")
class TestFusedMatMulBasic:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("m,n,k", SHAPES_2D)
    def test_basic_matmul_precision(self, dtype, m, n, k):
        import torch_npu
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_npu = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)
        assert result_npu.shape == torch.Size([m, n])

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_output_dtype(self, dtype):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.dtype == dtype

    def test_output_device_is_npu(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.device.type in ("npu", "privateuseone")

    def test_default_parameters(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result_default = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        result_explicit = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, bias=None, x3=None, fusedOpType="", cubeMathType=0)
        assert torch.allclose(result_default.cpu(), result_explicit.cpu(), rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
@pytest.mark.skip(reason="FusedMatMul算子仅支持950芯片，当前NPU为910b")
class TestFusedMatMulBatch:

    @pytest.mark.parametrize("batch,m,k,n", SHAPES_BATCH)
    def test_3d_batch_matmul(self, batch, m, k, n):
        import torch_npu
        x1 = torch.randn(batch, m, k, dtype=torch.float16).npu()
        x2 = torch.randn(batch, k, n, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([batch, m, n])

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("batch,m,k,n", SHAPES_BATCH)
    def test_batch_matmul_precision(self, dtype, batch, m, k, n):
        import torch_npu
        x1 = torch.randn(batch, m, k, dtype=dtype).npu()
        x2 = torch.randn(batch, k, n, dtype=dtype).npu()
        result_npu = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)

    def test_nd_matmul(self):
        import torch_npu
        for dims, m, k, n in [(4, 8, 16, 32, 16), (5, 2, 4, 8, 16, 32, 16)]:
            batch_sizes = dims[:-3]
            shape1 = batch_sizes + [dims[-3], dims[-2]]
            shape2 = batch_sizes + [dims[-2], dims[-1]]
            x1 = torch.randn(*shape1, dtype=torch.float16).npu()
            x2 = torch.randn(*shape2, dtype=torch.float16).npu()
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
            assert result.shape[-2:] == torch.Size([dims[-3], dims[-1]])


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
@pytest.mark.skip(reason="FusedMatMul算子仅支持950芯片，当前NPU为910b")
class TestFusedMatMulFusedOps:

    @pytest.mark.parametrize("fused_op", FUSED_OPS)
    def test_fused_operations(self, fused_op):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        if fused_op in ["add", "mul"]:
            x3 = torch.randn(m, n, dtype=torch.float16).npu()
            bias = torch.randn(n, dtype=torch.float16).npu()
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, bias=bias, x3=x3, fusedOpType=fused_op)
        else:
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType=fused_op)
        assert result.shape == torch.Size([m, n])
        assert result.dtype == torch.float16

    def test_matmul_with_bias(self):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        bias = torch.randn(n, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, bias=bias)
        assert result.shape == torch.Size([m, n])

    def test_matmul_without_fused_op(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="")
        result_ref = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        rtol, atol = DTYPE_TOLERANCE[torch.float16]
        assert torch.allclose(result.cpu(), result_ref.cpu(), rtol=rtol, atol=atol)

    def test_relu_fused_precision(self):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        result_npu = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="relu")
        matmul_result = torch.matmul(x1.cpu(), x2.cpu())
        result_cpu = torch.relu(matmul_result)
        rtol, atol = DTYPE_TOLERANCE[torch.float16]
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)

    def test_gelu_erf_fused_precision(self):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        result_npu = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="gelu_erf")
        matmul_result = torch.matmul(x1.cpu(), x2.cpu())
        result_cpu = torch.nn.functional.gelu(matmul_result)
        rtol, atol = DTYPE_TOLERANCE[torch.float16]
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
@pytest.mark.skip(reason="FusedMatMul算子仅支持950芯片，当前NPU为910b")
class TestFusedMatMulEdgeCases:

    def test_small_shape(self):
        import torch_npu
        x1 = torch.randn(2, 2, dtype=torch.float16).npu()
        x2 = torch.randn(2, 2, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([2, 2])

    def test_large_shape(self):
        import torch_npu
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([1024, 1024])

    def test_with_x3_parameter(self):
        import torch_npu
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        x3 = torch.randn(m, n, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, x3=x3, fusedOpType="add")
        assert result.shape == torch.Size([m, n])
