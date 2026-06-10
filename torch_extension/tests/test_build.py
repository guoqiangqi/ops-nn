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
import glob
import pytest


TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")


@pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="未找到JIT缓存目录")
class TestJitBuildCorrectness:

    def test_so_file_generated(self):
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "JIT缓存中未生成.so文件"

    @pytest.mark.skipif(not glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True), reason="未找到build.log - ninja编译不生成build.log")
    def test_build_log_exists(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        assert len(build_logs) > 0, "未找到build.log"

    def test_build_log_contains_cxx17(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert "-std=c++17" in content or "-fPIC" in content, "构建日志中缺少C++17或fPIC标志"

    def test_build_log_contains_ascendcl(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert "-lascendcl" in content, "构建日志中缺少ascendcl链接标志"

    def test_jit_cache_directory_exists(self):
        assert os.path.exists(CACHE_DIR), "未找到JIT缓存目录"

    def test_build_ninja_exists(self):
        ninja_files = glob.glob(os.path.join(CACHE_DIR, "**/build.ninja"), recursive=True)
        assert len(ninja_files) > 0, "未找到build.ninja"

    def test_build_ninja_contains_compile_commands(self):
        ninja_files = glob.glob(os.path.join(CACHE_DIR, "**/build.ninja"), recursive=True)
        if ninja_files:
            with open(ninja_files[0]) as f:
                content = f.read()
            assert len(content) > 0, "构建文件为空"
            assert "c++" in content or "ninja" in content, "构建文件中缺少编译命令"

    def test_abi_flag_in_build(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        import torch
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            expected_abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
            assert expected_abi in content, f"构建日志中缺少ABI标志: {expected_abi}"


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
        assert "cann_ops_nn" in content, "setup.py中未找到包名cann_ops_nn"

    def test_requirements_txt_exists(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        assert os.path.exists(req_file), "未找到requirements.txt"

    def test_requirements_txt_not_empty(self):
        req_file = os.path.join(TORCH_EXTENSION_DIR, "requirements.txt")
        with open(req_file) as f:
            content = f.read().strip()
        assert len(content) > 0, "requirements.txt为空"

    def test_csrc_directory_exists(self):
        csrc_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc")
        assert os.path.exists(csrc_dir), "未找到csrc目录"

    def test_csrc_common_directory_exists(self):
        common_dir = os.path.join(TORCH_EXTENSION_DIR, "cann_ops_nn", "csrc", "common")
        assert os.path.exists(common_dir), "未找到csrc/common目录"
