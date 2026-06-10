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


class TestFusedMatMulMetaInference:

    def test_meta_shape_2d(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([16, 16])

    def test_meta_dtype_fp16(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.dtype == torch.float16

    def test_meta_dtype_bf16(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.bfloat16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.bfloat16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.dtype == torch.bfloat16
        assert result.shape == torch.Size([16, 16])

    def test_meta_dtype_fp32(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float32, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float32, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.dtype == torch.float32

    def test_meta_device(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.device.type == "meta"

    def test_meta_shape_3d_batch(self):
        import cann_ops_nn
        x1 = torch.empty(8, 16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(8, 32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([8, 16, 16])

    def test_meta_shape_4d_batch(self):
        import cann_ops_nn
        x1 = torch.empty(4, 8, 16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(4, 8, 32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([4, 8, 16, 16])

    def test_meta_shape_mismatch_raises(self):
        import cann_ops_nn
        x1 = torch.empty(16, 16, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="维度必须匹配|dimensions must match"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    def test_meta_invalid_fused_op_type(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="fusedOpType"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="invalid")

    def test_meta_dimension_out_of_range(self):
        import cann_ops_nn
        x1 = torch.empty(16, dtype=torch.float16, device="meta")
        x2 = torch.empty(16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="维度|dimensional"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    def test_meta_valid_fused_ops(self):
        import cann_ops_nn
        valid_ops = ["", "add", "mul", "gelu_erf", "gelu_tanh", "relu"]
        for op in valid_ops:
            x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
            x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType=op)
            assert result.shape == torch.Size([16, 16])


class TestMatMulMetaInference:

    def test_meta_shape_2d(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([16, 16])

    def test_meta_1d_dot_product(self):
        import cann_ops_nn
        x1 = torch.empty(32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([])

    def test_meta_1d_x_2d(self):
        import cann_ops_nn
        x1 = torch.empty(32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([16])

    def test_meta_2d_x_1d(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([16])

    def test_meta_dtype_mismatch_raises(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float32, device="meta")
        with pytest.raises(RuntimeError, match="dtype"):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

    def test_meta_batch_broadcast(self):
        import cann_ops_nn
        x1 = torch.empty(4, 8, 16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(1, 8, 32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == torch.Size([4, 8, 16, 16])


class TestFakeTensorSupport:

    def test_fake_tensor_shape_inference(self):
        import cann_ops_nn
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode() as fake_mode:
            x1 = torch.empty(16, 32, dtype=torch.float16)
            x2 = torch.empty(32, 16, dtype=torch.float16)
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
            assert result.shape == torch.Size([16, 16])
            assert result.dtype == torch.float16

    def test_fake_tensor_matmul_inference(self):
        import cann_ops_nn
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode() as fake_mode:
            x1 = torch.empty(16, 32, dtype=torch.float16)
            x2 = torch.empty(32, 16, dtype=torch.float16)
            result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
            assert result.shape == torch.Size([16, 16])
            assert result.dtype == torch.float16
