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
import os


class TestDeviceMismatch:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_cpu_tensor_on_npu_op_fused_mat_mul(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        with pytest.raises(RuntimeError, match="NPU|device"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1_cpu, x2_npu)

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    def test_cpu_tensor_on_npu_op_mat_mul(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        with pytest.raises(RuntimeError, match="NPU|device|PrivateUse1"):
            torch.ops.cann_ops_nn.mat_mul_v3(x1_cpu, x2_npu)

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_mixed_device_tensors(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.fused_mat_mul(x1_cpu, x2_npu)


class TestShapeMismatch:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_incompatible_matmul_shapes_fused(self):
        import torch_npu
        x1 = torch.randn(16, 32).npu()
        x2 = torch.randn(16, 16).npu()
        with pytest.raises(RuntimeError, match="dimension|match|维度"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    def test_incompatible_matmul_shapes_mat_mul(self):
        import torch_npu
        x1 = torch.randn(16, 32).npu()
        x2 = torch.randn(16, 16).npu()
        with pytest.raises(RuntimeError):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)


class TestUnsupportedDtype:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_int64_dtype_rejected_fused(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.int64).npu()
        x2 = torch.randn(32, 16, dtype=torch.int64).npu()
        with pytest.raises(RuntimeError, match="Unsupported|dtype|类型"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    def test_dtype_mismatch_mat_mul(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float32).npu()
        with pytest.raises(RuntimeError, match="dtype|类型"):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)


class TestInvalidParameters:

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_invalid_fused_op_type(self):
        import torch_npu
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        with pytest.raises(RuntimeError, match="fusedOpType"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="invalid_op")

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU 不可用")
    @pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
    def test_dimension_out_of_range(self):
        import torch_npu
        x1 = torch.randn(16).npu()
        x2 = torch.randn(16).npu()
        with pytest.raises(RuntimeError, match="dimensional|维度"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)


class TestMetaParameterValidation:

    def test_meta_shape_mismatch(self):
        import cann_ops_nn
        x1 = torch.empty(16, 16, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="维度必须匹配|dimensions must match"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    def test_meta_dimension_out_of_range(self):
        import cann_ops_nn
        x1 = torch.empty(16, dtype=torch.float16, device="meta")
        x2 = torch.empty(16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="维度|dimensional"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)

    def test_meta_invalid_fused_op(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        with pytest.raises(RuntimeError, match="fusedOpType"):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="invalid_op")

    def test_meta_dtype_mismatch(self):
        import cann_ops_nn
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float32, device="meta")
        with pytest.raises(RuntimeError, match="dtype|类型"):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)


class TestBuilderErrorHandling:

    @pytest.mark.skip(reason="重复注册schema会导致RuntimeError，跳过此测试")
    def test_missing_cann_path_inference(self):
        from cann_ops_nn.op_builder.builder import OpBuilder
        original_env = os.environ.get("ASCEND_HOME_PATH")
        if "ASCEND_HOME_PATH" in os.environ:
            del os.environ["ASCEND_HOME_PATH"]
        try:
            from cann_ops_nn.ops.matmul.mat_mul_v3 import MatMulOpBuilder
            builder = MatMulOpBuilder()
            inferred_path = builder.cann_path
            assert os.path.exists(inferred_path), f"自动推导的CANN路径不存在: {inferred_path}"
        finally:
            if original_env:
                os.environ["ASCEND_HOME_PATH"] = original_env

    def test_abi_inconsistency_raises(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder = subclass()
                break
            except Exception:
                continue
        if builder is None:
            pytest.skip("无可用的 OpBuilder 子类")
        cxx_args = builder.cxx_args()
        expected_abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        assert expected_abi in cxx_args, f"ABI标志不匹配: 期望{expected_abi}"
