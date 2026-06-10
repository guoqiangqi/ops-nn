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


class TestCannPathResolution:

    def test_ascend_home_path_env(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        assert os.path.exists(cann_path), f"未找到 CANN 路径: {cann_path}"

    def test_cann_include_dir(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        include_dir = os.path.join(cann_path, "include")
        assert os.path.exists(include_dir), f"未找到 CANN include 目录: {include_dir}"

    def test_cann_lib64_dir(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        lib_dir = os.path.join(cann_path, "lib64")
        assert os.path.exists(lib_dir), f"未找到 CANN lib64 目录: {lib_dir}"

    def test_acl_h_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        acl_h = os.path.join(cann_path, "include", "acl", "acl.h")
        assert os.path.exists(acl_h), "在 CANN include 中未找到 acl/acl.h"

    def test_ascendcl_lib_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH 未设置")
        lib_path = os.path.join(cann_path, "lib64", "libascendcl.so")
        assert os.path.exists(lib_path), "在 CANN lib64 中未找到 libascendcl.so"

    def test_builder_get_cann_path(self, cann_path, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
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
        assert builder_instance._cann_path == cann_path

    def test_cann_path_auto_inference(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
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
        inferred_path = builder_instance.get_cann_path()
        assert os.path.exists(inferred_path), f"自动推导的CANN路径不存在: {inferred_path}"

    @pytest.mark.skip(reason="移除ASCEND_HOME_PATH后重新实例化Builder会导致schema重复注册")
    def test_cann_path_without_env_variable(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        original_env = os.environ.get("ASCEND_HOME_PATH")
        if "ASCEND_HOME_PATH" in os.environ:
            del os.environ["ASCEND_HOME_PATH"]
        try:
            inferred_path = OpBuilder.get_cann_path if hasattr(OpBuilder, "get_cann_path") else None
            if inferred_path:
                inferred = inferred_path(None)
                assert os.path.exists(inferred), "自动推导的CANN路径不存在"
        finally:
            if original_env:
                os.environ["ASCEND_HOME_PATH"] = original_env


class TestTorchNpuPathResolution:

    def test_torch_npu_importable(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
        import torch_npu
        assert torch_npu.__file__ is not None

    def test_torch_npu_include_dir(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        include_path = os.path.join(torch_npu_path, "include")
        assert os.path.exists(include_path), f"未找到 torch_npu include 目录: {include_path}"

    def test_torch_npu_lib_dir(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu 不可用")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        lib_path = os.path.join(torch_npu_path, "lib")
        assert os.path.exists(lib_path), f"未找到 torch_npu lib 目录: {lib_path}"

    def test_builder_torch_npu_path(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        import torch_npu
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
        expected_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        assert builder_instance._torch_npu_path == expected_path

    def test_include_paths_contain_torch_npu_include(self, torch_npu_available, cann_ops_nn_available):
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
        include_paths = builder_instance.include_paths()
        assert any("torch_npu" in p and "include" in p for p in include_paths), "include_paths中缺少torch_npu/include"

    def test_include_paths_contain_hccl(self, torch_npu_available, cann_ops_nn_available):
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
        include_paths = builder_instance.include_paths()
        assert any("hccl" in p for p in include_paths), "include_paths中缺少hccl路径"
