# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import sys
import pytest
import torch


TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestAbiCompatibility:

    def test_glibcxx_use_cxx11_abi_flag(self):
        abi_value = torch._C._GLIBCXX_USE_CXX11_ABI
        assert abi_value in (0, 1), f"异常的 ABI 值: {abi_value}"

    def test_builder_cxx_args_contain_abi_flag(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("无可用的 OpBuilder 子类进行测试")
        cxx_args = builder_instance.cxx_args()
        expected_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        assert expected_flag in cxx_args, f"ABI 标志不匹配: 期望 {expected_flag} 在 {cxx_args} 中"

    def test_cxx_args_contain_security_flags(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("无可用的 OpBuilder 子类进行测试")
        cxx_args = builder_instance.cxx_args()
        assert "-fPIC" in cxx_args, "在 cxx_args 中未找到 -fPIC"
        assert "-fstack-protector-all" in cxx_args, "缺少安全加固标志"
        assert "-O3" in cxx_args, "缺少优化标志 -O3"
        assert "-std=c++17" in cxx_args, "缺少 C++17 标志"

    def test_ldflags_contain_ascendcl(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("无可用的 OpBuilder 子类进行测试")
        ldflags = builder_instance.extra_ldflags()
        assert "-lascendcl" in ldflags, "ldflags 中未找到 -lascendcl"
        assert "-ltorch_npu" in ldflags, "ldflags 中未找到 -ltorch_npu"


class TestEnvironmentVariables:

    def test_ascend_home_path_set(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        assert "ASCEND_HOME_PATH" in os.environ, "ASCEND_HOME_PATH 未在环境变量中"
        assert os.path.exists(cann_path), f"ASCEND_HOME_PATH 路径不存在: {cann_path}"

    def test_ld_library_path_set(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        assert len(ld_path) > 0, "LD_LIBRARY_PATH 为空"
        assert cann_path in ld_path or "Ascend" in ld_path, "LD_LIBRARY_PATH 不包含 CANN"

    def test_python_version(self):
        version = sys.version_info
        assert version.major == 3, f"需要 Python 3，当前版本为 {version.major}"
        assert version.minor >= 8, f"需要 Python 3.8+，当前版本为 3.{version.minor}"

    def test_pytorch_version(self):
        import torch
        major, minor = torch.__version__.split(".")[:2]
        assert int(major) >= 2, f"需要 PyTorch >=2.0，当前版本为 {torch.__version__}"


class TestDataTypeCompatibility:

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
    def test_dtype_supported_on_meta(self, dtype_name):
        import cann_ops_nn
        dtype = getattr(torch, dtype_name)
        x1 = torch.empty(16, 32, dtype=dtype, device="meta")
        x2 = torch.empty(32, 16, dtype=dtype, device="meta")
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.dtype == dtype

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
    def test_mat_mul_dtype_supported_on_meta(self, dtype_name):
        import cann_ops_nn
        dtype = getattr(torch, dtype_name)
        x1 = torch.empty(16, 32, dtype=dtype, device="meta")
        x2 = torch.empty(32, 16, dtype=dtype, device="meta")
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.dtype == dtype
