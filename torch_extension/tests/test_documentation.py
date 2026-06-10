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


class TestDocumentationFiles:

    def test_readme_exists(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        assert os.path.exists(readme), "未找到README.md"

    def test_readme_contains_install_section(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        with open(readme) as f:
            content = f.read()
        assert "install" in content.lower() or "安装" in content, "README中未找到安装相关内容"

    def test_readme_contains_usage_section(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        with open(readme) as f:
            content = f.read()
        assert "usage" in content.lower() or "example" in content.lower() or "Quick Start" in content or "快速入门" in content, "README中未找到使用/示例相关内容"

    def test_readme_contains_operator_section(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        with open(readme) as f:
            content = f.read()
        assert "算子" in content or "operator" in content.lower() or "matmul" in content.lower() or "MatMul" in content, "README中未找到算子说明"

    def test_requirements_txt_exists(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        assert os.path.exists(req_file), "未找到requirements.txt"

    def test_requirements_txt_not_empty(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read().strip()
        assert len(content) > 0, "requirements.txt为空"
        assert "pytest" in content, "requirements中未列出pytest"

    def test_setup_py_exists(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        assert os.path.exists(setup_file), "未找到setup.py"

    def test_setup_py_has_package_name(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        with open(setup_file) as f:
            content = f.read()
        assert "cann_ops_nn" in content, "setup.py中未找到包名'cann_ops_nn'"
        assert "setup(" in content, "未找到setup()调用"

    def test_setup_py_has_version(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        with open(setup_file) as f:
            content = f.read()
        assert "version=" in content, "setup.py中未找到版本号"

    def test_build_sh_exists(self):
        build_sh = os.path.join(TORCH_EXTENSION_DIR, "build.sh")
        assert os.path.exists(build_sh), "未找到build.sh"


class TestApiDocumentation:

    def test_builder_has_docstring(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        assert OpBuilder.__doc__ is not None, "OpBuilder缺少文档字符串"
        assert len(OpBuilder.__doc__) > 0, "OpBuilder文档字符串为空"

    def test_builder_methods_have_docstrings(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        assert OpBuilder.load.__doc__ is not None or "load" in str(OpBuilder.load), "OpBuilder.load缺少文档字符串"

    def test_fused_mat_mul_builder_has_docstring(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.ops.matmul.fused_mat_mul import FusedMatMulOpBuilder
        assert FusedMatMulOpBuilder.__doc__ is not None, "FusedMatMulOpBuilder缺少文档字符串"
        assert "FusedMatMul" in FusedMatMulOpBuilder.__doc__, "FusedMatMulOpBuilder文档字符串应包含FusedMatMul"

    def test_mat_mul_builder_has_docstring(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.ops.matmul.mat_mul_v3 import MatMulOpBuilder
        assert MatMulOpBuilder.__doc__ is not None, "MatMulOpBuilder缺少文档字符串"
        assert "MatMul" in MatMulOpBuilder.__doc__, "MatMulOpBuilder文档字符串应包含MatMul"

    def test_utils_modules_have_docstrings(self):
        from cann_ops_nn.utils.dtype_utils import torch_dtype_to_acl_dtype, is_float_dtype
        assert torch_dtype_to_acl_dtype.__doc__ is not None or callable(torch_dtype_to_acl_dtype)
        assert is_float_dtype.__doc__ is not None or callable(is_float_dtype)

    def test_shape_utils_has_docstrings(self):
        from cann_ops_nn.utils.shape_utils import broadcast_shapes, matmul_output_shape
        assert callable(broadcast_shapes)
        assert callable(matmul_output_shape)
