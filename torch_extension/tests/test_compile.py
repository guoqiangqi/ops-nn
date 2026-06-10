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


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
class TestTorchCompile:

    def test_basic_compile(self):
        import torch_npu
        import ascend_ops_nn

        @torch.compile
        def model_func(x1, x2):
            return ascend_ops_nn.ops.fused_mat_mul(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = model_func(x1, x2)
        assert result.shape == (16, 16)

    def test_compile_with_fused_op(self):
        import torch_npu
        import ascend_ops_nn

        @torch.compile
        def model_func(x1, x2):
            return ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = model_func(x1, x2)
        assert result.shape == (16, 16)

    def test_compile_result_matches_eager(self):
        import torch_npu
        import ascend_ops_nn

        @torch.compile
        def model_func(x1, x2):
            return ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result_compile = model_func(x1, x2)
        result_eager = ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")
        assert torch.allclose(result_compile, result_eager, rtol=1e-3, atol=1e-3)

    def test_compile_dynamic_shape_recompilation(self):
        import torch_npu
        import ascend_ops_nn

        @torch.compile
        def model_func(x1, x2):
            return ascend_ops_nn.ops.fused_mat_mul(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result1 = model_func(x1, x2)
        assert result1.shape == (16, 16)
        x1_big = torch.randn(64, 32, dtype=torch.float16).npu()
        x2_big = torch.randn(32, 64, dtype=torch.float16).npu()
        result2 = model_func(x1_big, x2_big)
        assert result2.shape == (64, 64)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="torchair not available")
class TestTorchair:

    def test_torchair_module_available(self, torchair_available):
        if not torchair_available:
            pytest.skip("torchair not available")
        import torchair
        assert torchair is not None

    def test_graph_convert_module(self, torchair_available):
        if not torchair_available:
            pytest.skip("torchair not available")
        from ascend_ops_nn.utils.graph_convert import HAS_TORCHAIR
        assert HAS_TORCHAIR is True