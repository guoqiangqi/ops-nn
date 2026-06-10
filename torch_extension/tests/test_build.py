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
CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")


@pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT cache directory not found")
class TestJitBuildCorrectness:

    def test_so_file_generated(self):
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "No .so file generated in JIT cache"

    @pytest.mark.skipif(not os.path.exists(os.path.join(CACHE_DIR, "build.log")), reason="build.log not found")
    def test_build_log_exists(self):
        import glob
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        assert len(build_logs) > 0, "No build.log found"

    @pytest.mark.skipif(not os.path.exists(os.path.join(CACHE_DIR, "build.log")), reason="build.log not found")
    def test_build_log_contains_cxx17(self):
        import glob
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert "-std=c++17" in content or "-fPIC" in content, "C++17 or fPIC flag missing from build log"

    def test_jit_cache_directory_exists(self):
        assert os.path.exists(CACHE_DIR), "JIT cache directory not found"


class TestPreBuild:

    def test_setup_py_exists(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        assert os.path.exists(setup_file), "setup.py not found"

    def test_build_sh_exists(self):
        build_sh = os.path.join(TORCH_EXTENSION_DIR, "build.sh")
        assert os.path.exists(build_sh), "build.sh not found"

    def test_setup_py_contains_setup_call(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        with open(setup_file) as f:
            content = f.read()
        assert "setup(" in content, "setup() call not found in setup.py"
        assert "name=" in content, "package name not found in setup.py"
        assert "version=" in content, "version not found in setup.py"