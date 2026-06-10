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
import pytest


TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPythonDependencies:

    def test_requirements_txt_exists(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        assert os.path.exists(req_file), "requirements.txt not found"

    def test_requirements_txt_not_empty(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read().strip()
        assert len(content) > 0, "requirements.txt is empty"

    def test_torch_available(self):
        try:
            import torch
            assert torch.__version__ is not None
        except ImportError:
            pytest.fail("torch not installed")

    def test_torch_npu_available(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not installed (optional in some environments)")

    def test_pytest_available(self):
        try:
            import pytest
            assert pytest.__version__ is not None
        except ImportError:
            pytest.fail("pytest not installed")

    def test_numpy_available(self):
        try:
            import numpy
            assert numpy.__version__ is not None
        except ImportError:
            pytest.fail("numpy not installed")


class TestCppDependencies:

    def test_ascendcl_lib_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        lib_path = os.path.join(cann_path, "lib64", "libascendcl.so")
        assert os.path.exists(lib_path), "libascendcl.so not found"

    def test_ld_library_path_contains_cann(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        assert cann_path in ld_path or "Ascend" in ld_path, "LD_LIBRARY_PATH does not contain CANN path"

    def test_torch_npu_so_exists(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not available")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        lib_dir = os.path.join(torch_npu_path, "lib")
        assert os.path.exists(lib_dir), "torch_npu lib directory not found"