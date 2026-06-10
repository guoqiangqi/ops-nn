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


class TestDispatcherRegistration:

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_ops_namespace_exists(self):
        import ascend_ops_nn
        assert hasattr(torch.ops, "ascend_ops_nn"), "ascend_ops_nn namespace not registered in torch.ops"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_fused_mat_mul_registered(self):
        import ascend_ops_nn
        assert hasattr(torch.ops.ascend_ops_nn, "npu_fused_mat_mul"), "npu_fused_mat_mul not registered"

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_private_use1_dispatch(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.device.type == "privateuseone"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_meta_dispatch(self):
        import ascend_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
        assert result.device.type == "meta"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_multiple_ops_independent(self):
        import ascend_ops_nn
        assert hasattr(torch.ops.ascend_ops_nn, "npu_fused_mat_mul")
        assert hasattr(torch.ops.ascend_ops_nn, "npu_batch_mat_mul_v3")


class TestAsLibraryRegistration:

    def test_as_library_ns(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import AS_LIBRARY
        assert AS_LIBRARY.ns == "ascend_ops_nn"

    def test_as_library_kind(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import AS_LIBRARY
        assert AS_LIBRARY.kind == "DEF"