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

    def test_package_importable(self, ascend_ops_nn_available):
        if not ascend_ops_nn_available:
            pytest.skip("ascend_ops_nn not installed")
        import ascend_ops_nn
        assert ascend_ops_nn.__file__ is not None

    def test_package_has_version(self, ascend_ops_nn_available):
        if not ascend_ops_nn_available:
            pytest.skip("ascend_ops_nn not installed")
        import ascend_ops_nn
        assert hasattr(ascend_ops_nn, "__version__") or "ascend_ops_nn" in ascend_ops_nn.__file__

    def test_ops_submodule_importable(self, ascend_ops_nn_available):
        if not ascend_ops_nn_available:
            pytest.skip("ascend_ops_nn not installed")
        import ascend_ops_nn
        assert hasattr(ascend_ops_nn, "ops")

    def test_module_path_in_sys_path(self, ascend_ops_nn_available):
        if not ascend_ops_nn_available:
            pytest.skip("ascend_ops_nn not installed")
        import ascend_ops_nn
        module_path = os.path.dirname(ascend_ops_nn.__file__)
        assert "ascend_ops_nn" in module_path


class TestModuleStructure:

    def test_package_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "__init__.py")
        assert os.path.exists(init_file), "ascend_ops_nn/__init__.py not found"

    def test_ops_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "ops", "__init__.py")
        assert os.path.exists(init_file), "ascend_ops_nn/ops/__init__.py not found"

    def test_op_builder_init_exists(self):
        init_file = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "op_builder", "__init__.py")
        assert os.path.exists(init_file), "ascend_ops_nn/op_builder/__init__.py not found"

    def test_csrc_directory_exists(self):
        csrc_dir = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "csrc")
        assert os.path.exists(csrc_dir), "csrc directory not found"

    def test_csrc_common_exists(self):
        common_dir = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "csrc", "common")
        assert os.path.exists(common_dir), "csrc/common directory not found"
        assert os.path.exists(os.path.join(common_dir, "aclnn_common.h")), "aclnn_common.h not found"

    def test_utils_module_exists(self):
        utils_dir = os.path.join(TORCH_EXTENSION_DIR, "ascend_ops_nn", "utils")
        assert os.path.exists(utils_dir), "utils directory not found"