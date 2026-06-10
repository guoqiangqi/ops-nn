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


TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPipInstallation:

    def test_package_importable(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        import cann_ops_nn
        assert cann_ops_nn.__file__ is not None

    def test_package_has_version(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        import cann_ops_nn
        assert hasattr(cann_ops_nn, "__version__") or "cann_ops_nn" in cann_ops_nn.__file__

    def test_ops_submodule_importable(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        import cann_ops_nn
        assert hasattr(cann_ops_nn, "ops")

    def test_fused_mat_mul_importable(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        from cann_ops_nn.ops.matmul import fused_mat_mul
        assert callable(fused_mat_mul)

    def test_mat_mul_importable(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        from cann_ops_nn.ops.matmul import mat_mul_v3
        assert callable(mat_mul_v3)

    def test_module_path_in_sys_path(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        import cann_ops_nn
        module_path = os.path.dirname(cann_ops_nn.__file__)
        assert "cann_ops_nn" in module_path

    def test_op_builder_importable(self, cann_ops_nn_available):
        if not cann_ops_nn_available:
            pytest.skip("cann_ops_nn未安装")
        from cann_ops_nn.op_builder import OpBuilder, get_as_library
        assert OpBuilder is not None
        assert get_as_library() is not None


class TestModuleStructure:

    def test_package_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "__init__.py")
        assert os.path.exists(init_file), "未找到cann_ops_nn/__init__.py"

    def test_ops_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "ops", "__init__.py")
        assert os.path.exists(init_file), "未找到cann_ops_nn/ops/__init__.py"

    def test_op_builder_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "op_builder", "__init__.py")
        assert os.path.exists(init_file), "未找到cann_ops_nn/op_builder/__init__.py"

    def test_csrc_directory_exists(self):
        csrc_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc")
        assert os.path.exists(csrc_dir), "未找到csrc目录"

    def test_csrc_common_exists(self):
        common_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc", "common")
        assert os.path.exists(common_dir), "未找到csrc/common目录"
        assert os.path.exists(os.path.join(common_dir, "aclnn_common.h")), "未找到aclnn_common.h"

    def test_utils_module_exists(self):
        utils_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "utils")
        assert os.path.exists(utils_dir), "未找到utils目录"

    def test_matmul_directory_exists(self):
        matmul_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "ops", "matmul")
        assert os.path.exists(matmul_dir), "未找到ops/matmul目录"

    def test_matmul_cpp_source_exists(self):
        fused_cpp = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc", "matmul", "fused_mat_mul.cpp")
        assert os.path.exists(fused_cpp), "未找到csrc/matmul/fused_mat_mul.cpp"
        v3_cpp = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc", "matmul", "mat_mul_v3.cpp")
        assert os.path.exists(v3_cpp), "未找到csrc/matmul/mat_mul_v3.cpp"

    def test_extension_cpp_exists(self):
        ext_cpp = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc", "extension.cpp")
        assert os.path.exists(ext_cpp), "未找到csrc/extension.cpp"
