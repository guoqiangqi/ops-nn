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


class TestDispatcherRegistration:

    def test_ops_namespace_exists(self):
        import cann_ops_nn
        assert hasattr(torch.ops, "cann_ops_nn"), "cann_ops_nn 命名空间未在 torch.ops 中注册"

    def test_fused_mat_mul_registered(self):
        import cann_ops_nn
        assert hasattr(torch.ops.cann_ops_nn, "fused_mat_mul"), "fused_mat_mul 未注册"

    def test_mat_mul_registered(self):
        import cann_ops_nn
        assert hasattr(torch.ops.cann_ops_nn, "mat_mul_v3"), "mat_mul_v3 未注册"

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_private_use1_dispatch_fused_mat_mul(self):
        import torch_npu
        import cann_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.device.type == "privateuseone"

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    def test_private_use1_dispatch_mat_mul(self):
        import torch_npu
        import cann_ops_nn
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.device.type in ("npu", "privateuseone")

    def test_meta_dispatch_fused_mat_mul(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.device.type == "meta"

    def test_meta_dispatch_mat_mul(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.device.type == "meta"

    def test_multiple_ops_independent(self):
        import cann_ops_nn
        assert hasattr(torch.ops.cann_ops_nn, "fused_mat_mul")
        assert hasattr(torch.ops.cann_ops_nn, "mat_mul_v3")

    def test_schema_def_registration(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder import get_as_library
        assert get_as_library().kind == "DEF"


class TestAsLibraryRegistration:

    def test_as_library_ns(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder import get_as_library
        assert get_as_library().ns == "cann_ops_nn"

    def test_as_library_kind(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder import get_as_library
        assert get_as_library().kind == "DEF"

    def test_dispatch_key_routing(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        import cann_ops_nn
        x1_meta = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2_meta = torch.empty(32, 16, dtype=torch.float16, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1_meta, x2_meta)
        assert result.device.type == "meta"
