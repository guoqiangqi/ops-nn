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
import pytest


TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPythonDependencies:

    def test_requirements_txt_exists(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        assert os.path.exists(req_file), "未找到 requirements.txt"

    def test_requirements_txt_not_empty(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read().strip()
        assert len(content) > 0, "requirements.txt 为空"

    def test_torch_available(self):
        try:
            import torch
            assert torch.__version__ is not None
        except ImportError:
            pytest.fail("torch 未安装")

    def test_torch_npu_available(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 未安装（在某些环境中为可选依赖）")

    def test_pytest_available(self):
        try:
            import pytest
            assert pytest.__version__ is not None
        except ImportError:
            pytest.fail("pytest 未安装")

    def test_numpy_available(self):
        try:
            import numpy
            assert numpy.__version__ is not None
        except ImportError:
            pytest.fail("numpy 未安装")

    def test_requirements_contains_pytest(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read()
        assert "pytest" in content, "requirements中未列出pytest"


class TestCppDependencies:

    def test_ascendcl_lib_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        lib_path = os.path.join(cann_path, "lib64", "libascendcl.so")
        assert os.path.exists(lib_path), "未找到 libascendcl.so"

    def test_ld_library_path_contains_cann(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        assert cann_path in ld_path or "Ascend" in ld_path, "LD_LIBRARY_PATH 不包含 CANN 路径"

    def test_torch_npu_so_exists(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        lib_dir = os.path.join(torch_npu_path, "lib")
        assert os.path.exists(lib_dir), "未找到 torch_npu lib 目录"

    def test_builder_ldflags_contain_cann_lib_path(self, torch_npu_available, cann_ops_nn_available):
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
            pytest.skip("无可用的 OpBuilder 子类")
        ldflags = builder_instance.extra_ldflags()
        assert any("-L" in flag and "lib64" in flag for flag in ldflags), "ldflags中缺少CANN lib64路径"

    def test_builder_ldflags_contain_torch_npu_lib_path(self, torch_npu_available, cann_ops_nn_available):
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
            pytest.skip("无可用的 OpBuilder 子类")
        ldflags = builder_instance.extra_ldflags()
        assert any("-L" in flag and "torch_npu" in flag and "lib" in flag for flag in ldflags), "ldflags中缺少torch_npu lib路径"
