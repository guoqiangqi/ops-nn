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


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestMetaInference:

    def test_meta_shape_2d(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([16, 16])

    def test_meta_dtype(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.dtype == torch.float16

    def test_meta_device(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.device.type == "meta"

    def test_meta_shape_3d_batch(self):
        import ascend_ops_nn
        x1 = torch.empty(8, 16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(8, 32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.shape == torch.Size([8, 16, 16])

    def test_meta_bfloat16(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.bfloat16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.bfloat16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.dtype == torch.bfloat16
        assert result.shape == torch.Size([16, 16])

    def test_meta_float32(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float32, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float32, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.dtype == torch.float32

    def test_meta_parameter_validation(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 16, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="dimensions must match"):
            torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)

    def test_meta_invalid_fused_op_type(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="fusedOpType"):
            torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2, fusedOpType="invalid")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestFakeTensorSupport:

    def test_fake_tensor_shape_inference(self):
        import ascend_ops_nn
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode() as fake_mode:
            x1 = torch.empty(16, 32, dtype=torch.float16)
            x2 = torch.empty(32, 16, dtype=torch.float16)
            result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
            assert result.shape == torch.Size([16, 16])
            assert result.dtype == torch.float16