# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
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

FUSED_OPS = ["add", "mul", "gelu_erf", "gelu_tanh", "relu"]

VALID_DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestFusedMatMulBasic:

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    @pytest.mark.parametrize("m,n,k", SHAPES_2D)
    def test_basic_matmul_precision(self, dtype, m, n, k):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_npu = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)
        assert result_npu.shape == torch.Size([m, n])

    @pytest.mark.parametrize("dtype", VALID_DTYPES)
    def test_output_dtype(self, dtype):
        import torch_npu
        import ascend_ops_nn
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        assert result.dtype == dtype

    def test_output_device_is_npu(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        assert result.device.type == "privateuseone"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestFusedMatMulBatch:

    @pytest.mark.parametrize("batch,m,k,n", SHAPES_BATCH)
    def test_3d_batch_matmul(self, batch, m, k, n):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(batch, m, k, dtype=torch.float16).npu()
        x2 = torch.randn(batch, k, n, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([batch, m, n])


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestFusedMatMulFusedOps:

    @pytest.mark.parametrize("fused_op", FUSED_OPS)
    def test_fused_operations(self, fused_op):
        import torch_npu
        import ascend_ops_nn
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        if fused_op in ["add", "mul"]:
            x3 = torch.randn(m, n, dtype=torch.float16).npu()
            bias = torch.randn(n, dtype=torch.float16).npu()
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2, bias=bias, x3=x3, fusedOpType=fused_op)
        else:
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType=fused_op)
        assert result.shape == torch.Size([m, n])
        assert result.dtype == torch.float16

    def test_matmul_with_bias(self):
        import torch_npu
        import ascend_ops_nn
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        bias = torch.randn(n, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2, bias=bias)
        assert result.shape == torch.Size([m, n])

    def test_matmul_without_fused_op(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="")
        result_ref = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        rtol, atol = DTYPE_TOLERANCE[torch.float16]
        assert torch.allclose(result.cpu(), result_ref.cpu(), rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestFusedMatMulEdgeCases:

    def test_small_shape(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(1, 1, dtype=torch.float16).npu()
        x2 = torch.randn(1, 1, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([1, 1])

    def test_large_shape(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([1024, 1024])