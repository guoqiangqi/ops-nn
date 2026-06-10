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


def _torch_npu_compile_available():
    try:
        import torch_npu
        from torch_npu.utils._dynamo import _InductorNpuRegistry
        if _InductorNpuRegistry._disabled_register:
            return False
        from torch_npu._inductor import config as npu_config
        return True
    except Exception:
        return False


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="950算子，请在950芯片上执行")
class TestTorchCompileFusedMatMul:

    def test_basic_compile(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = model_func(x1, x2)
        assert result.shape == (16, 16)

    def test_compile_with_fused_op(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="relu")

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = model_func(x1, x2)
        assert result.shape == (16, 16)

    def test_compile_result_matches_eager(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="relu")

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result_compile = model_func(x1, x2)
        result_eager = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="relu")
        assert torch.allclose(result_compile, result_eager, rtol=1e-3, atol=1e-3)

    def test_compile_dynamic_shape_recompilation(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result1 = model_func(x1, x2)
        assert result1.shape == (16, 16)
        x1_big = torch.randn(64, 32, dtype=torch.float16).npu()
        x2_big = torch.randn(32, 64, dtype=torch.float16).npu()
        result2 = model_func(x1_big, x2_big)
        assert result2.shape == (64, 64)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skipif(not _torch_npu_compile_available(), reason="torch_npu编译后端不可用")
class TestTorchCompileMatMul:

    def test_basic_compile_mat_mul(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = model_func(x1, x2)
        assert result.shape == (16, 16)

    def test_compile_mat_mul_result_matches_eager(self):
        import torch_npu

        @torch.compile
        def model_func(x1, x2):
            return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result_compile = model_func(x1, x2)
        result_eager = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert torch.allclose(result_compile, result_eager, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
class TestTorchair:

    def test_torchair_module_available(self, torchair_available):
        if not torchair_available:
            pytest.skip("torchair不可用")
        import torchair
        assert torchair is not None

    def test_graph_convert_module(self, torchair_available):
        if not torchair_available:
            pytest.skip("torchair不可用")
        from cann_ops_nn.utils.graph_convert import HAS_TORCHAIR
        assert HAS_TORCHAIR is True

    def test_torchair_ge_converter_registered(self, torchair_available):
        if not torchair_available:
            pytest.skip("torchair不可用")
        import torch
        assert hasattr(torch.ops.cann_ops_nn, "fused_mat_mul")
        assert hasattr(torch.ops.cann_ops_nn, "mat_mul_v3")
