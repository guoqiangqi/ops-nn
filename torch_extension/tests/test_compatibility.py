# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You can not use this file except in compliance with the License.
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
        assert abi_value in (0, 1), f"Unexpected ABI value: {abi_value}"

    def test_builder_cxx_args_contain_abi_flag(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("No OpBuilder subclass available to test")
        cxx_args = builder_instance.cxx_args()
        expected_flag = f"-D_GLIBCXX_USE_CXX11_ABI={torch._C._GLIBCXX_USE_CXX11_ABI}"
        assert expected_flag in cxx_args, f"ABI flag mismatch: expected {expected_flag} in {cxx_args}"

    def test_cxx_args_contain_security_flags(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("No OpBuilder subclass available to test")
        cxx_args = builder_instance.cxx_args()
        assert "-fPIC" in cxx_args, "-fPIC not found in cxx_args"
        assert "-fstack-protector-all" in cxx_args, "security hardening flag missing"


class TestEnvironmentVariables:

    def test_ascend_home_path_set(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        assert "ASCEND_HOME_PATH" in os.environ, "ASCEND_HOME_PATH not in environment"
        assert os.path.exists(cann_path), f"ASCEND_HOME_PATH path does not exist: {cann_path}"

    def test_ld_library_path_set(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        assert len(ld_path) > 0, "LD_LIBRARY_PATH is empty"
        assert cann_path in ld_path or "Ascend" in ld_path, "LD_LIBRARY_PATH does not include CANN"

    def test_python_version(self):
        version = sys.version_info
        assert version.major == 3, f"Python 3 required, got {version.major}"
        assert version.minor >= 8, f"Python 3.8+ required, got 3.{version.minor}"

    def test_pytorch_version(self):
        import torch
        major, minor = torch.__version__.split(".")[:2]
        assert int(major) >= 2, f"PyTorch >=2.0 required, got {torch.__version__}"