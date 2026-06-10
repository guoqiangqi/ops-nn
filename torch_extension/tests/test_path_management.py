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
            pytest.skip("ASCEND_HOME_PATH not set")
        assert os.path.exists(cann_path), f"CANN path not found: {cann_path}"

    def test_cann_include_dir(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        include_dir = os.path.join(cann_path, "include")
        assert os.path.exists(include_dir), f"CANN include dir not found: {include_dir}"

    def test_cann_lib64_dir(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        lib_dir = os.path.join(cann_path, "lib64")
        assert os.path.exists(lib_dir), f"CANN lib64 dir not found: {lib_dir}"

    def test_acl_h_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        acl_h = os.path.join(cann_path, "include", "acl", "acl.h")
        assert os.path.exists(acl_h), "acl/acl.h not found in CANN include"

    def test_ascendcl_lib_exists(self, cann_path):
        if not cann_path:
            pytest.skip("ASCEND_HOME_PATH not set")
        lib_path = os.path.join(cann_path, "lib64", "libascendcl.so")
        assert os.path.exists(lib_path), "libascendcl.so not found in CANN lib64"

    def test_builder_get_cann_path(self, cann_path, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        builder_cann_path = OpBuilder._cann_path
        assert builder_cann_path == cann_path or builder_cann_path is not None


class TestTorchNpuPathResolution:

    def test_torch_npu_importable(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not available")
        import torch_npu
        assert torch_npu.__file__ is not None

    def test_torch_npu_include_dir(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not available")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        include_path = os.path.join(torch_npu_path, "include")
        assert os.path.exists(include_path), f"torch_npu include dir not found: {include_path}"

    def test_torch_npu_lib_dir(self, torch_npu_available):
        if not torch_npu_available:
            pytest.skip("torch_npu not available")
        import torch_npu
        torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        lib_path = os.path.join(torch_npu_path, "lib")
        assert os.path.exists(lib_path), f"torch_npu lib dir not found: {lib_path}"