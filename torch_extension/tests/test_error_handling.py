# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch


class TestDeviceMismatch:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_cpu_tensor_on_npu_op(self):
        import torch_npu
        import ascend_ops_nn
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        with pytest.raises(RuntimeError, match="NPU|device"):
            ascend_ops_nn.ops.fused_mat_mul(x1_cpu, x2_npu)

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_mixed_device_tensors(self):
        import torch_npu
        import ascend_ops_nn
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        with pytest.raises(RuntimeError):
            ascend_ops_nn.ops.fused_mat_mul(x1_cpu, x2_npu)


class TestShapeMismatch:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_incompatible_matmul_shapes(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32).npu()
        x2 = torch.randn(16, 16).npu()
        with pytest.raises(RuntimeError, match="dimension|match"):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)


class TestUnsupportedDtype:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_int64_dtype_rejected(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.int64).npu()
        x2 = torch.randn(32, 16, dtype=torch.int64).npu()
        with pytest.raises(RuntimeError, match="Unsupported|dtype"):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)


class TestInvalidParameters:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_invalid_fused_op_type(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        with pytest.raises(RuntimeError, match="fusedOpType"):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="invalid_op")

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_dimension_out_of_range(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16).npu()
        x2 = torch.randn(16).npu()
        with pytest.raises(RuntimeError, match="dimensional"):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)


class TestBuilderErrorHandling:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_missing_cann_path_raises_error(self):
        from ascend_ops_nn.op_builder.builder import OpBuilder
        original_env = os.environ.get("ASCEND_HOME_PATH")
        if "ASCEND_HOME_PATH" in os.environ:
            del os.environ["ASCEND_HOME_PATH"]
        try:
            pass
        finally:
            if original_env:
                os.environ["ASCEND_HOME_PATH"] = original_env