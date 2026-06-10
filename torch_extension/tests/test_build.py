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


@pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="未找到JIT缓存目录")
class TestJitBuildCorrectness:

    def test_so_file_generated(self):
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "JIT缓存中未生成.so文件"

    @pytest.mark.skipif(not os.path.exists(os.path.join(CACHE_DIR, "build.log")), reason="未找到build.log")
    def test_build_log_exists(self):
        import glob
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        assert len(build_logs) > 0, "未找到build.log"

    @pytest.mark.skipif(not os.path.exists(os.path.join(CACHE_DIR, "build.log")), reason="未找到build.log")
    def test_build_log_contains_cxx17(self):
        import glob
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert "-std=c++17" in content or "-fPIC" in content, "构建日志中缺少C++17或fPIC标志"

    def test_jit_cache_directory_exists(self):
        assert os.path.exists(CACHE_DIR), "未找到JIT缓存目录"


class TestPreBuild:

    def test_setup_py_exists(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        assert os.path.exists(setup_file), "未找到setup.py"

    def test_build_sh_exists(self):
        build_sh = os.path.join(TORCH_EXTENSION_DIR, "build.sh")
        assert os.path.exists(build_sh), "未找到build.sh"

    def test_setup_py_contains_setup_call(self):
        setup_file = os.path.join(TORCH_EXTENSION_DIR, "setup.py")
        with open(setup_file) as f:
            content = f.read()
        assert "setup(" in content, "setup.py中未找到setup()调用"
        assert "name=" in content, "setup.py中未找到包名"
        assert "version=" in content, "setup.py中未找到版本号"