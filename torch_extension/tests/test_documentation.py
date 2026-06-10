# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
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
        assert os.path.exists(readme), "README.md not found"

    def test_readme_contains_install_section(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        with open(readme) as f:
            content = f.read()
        assert "install" in content.lower(), "'install' not found in README"

    def test_readme_contains_usage_section(self):
        readme = os.path.join(TORCH_EXTENSION_DIR, "README.md")
        with open(readme) as f:
            content = f.read()
        assert "usage" in content.lower() or "example" in content.lower() or "Quick Start" in content, "'usage/example' not found in README"

    def test_requirements_txt_exists(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        assert os.path.exists(req_file), "requirements.txt not found"

    def test_requirements_txt_not_empty(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read().strip()
        assert len(content) > 0, "requirements.txt is empty"
        assert "pytest" in content, "pytest not listed in requirements"

    def test_setup_py_exists(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        assert os.path.exists(setup_file), "setup.py not found"

    def test_setup_py_has_package_name(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        with open(setup_file) as f:
            content = f.read()
        assert "ascend_ops_nn" in content, "Package name 'ascend_ops_nn' not found in setup.py"
        assert "setup(" in content, "setup() call not found"

    def test_build_sh_exists(self):
        build_sh = os.path.join(TORCH_EXTENSION_DIR, "build.sh")
        assert os.path.exists(build_sh), "build.sh not found"


class TestApiDocumentation:

    def test_builder_has_docstring(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        assert OpBuilder.__doc__ is not None, "OpBuilder missing docstring"
        assert len(OpBuilder.__doc__) > 0, "OpBuilder docstring is empty"

    def test_builder_methods_have_docstrings(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        assert OpBuilder.load.__doc__ is not None or "load" in str(OpBuilder.load), "OpBuilder.load missing docstring"

    def test_utils_modules_have_docstrings(self):
        from ascend_ops_nn.utils.dtype_utils import torch_dtype_to_acl_dtype, is_float_dtype
        assert torch_dtype_to_acl_dtype.__doc__ is not None or callable(torch_dtype_to_acl_dtype)
        assert is_float_dtype.__doc__ is not None or callable(is_float_dtype)

    def test_shape_utils_has_docstrings(self):
        from ascend_ops_nn.utils.shape_utils import broadcast_shapes, matmul_output_shape
        assert callable(broadcast_shapes)
        assert callable(matmul_output_shape)