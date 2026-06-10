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


CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")
TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestCompilationLogging:

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT cache directory not found")
    def test_build_log_exists(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        assert len(build_logs) > 0, "No build.log found"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT cache directory not found")
    def test_build_log_content(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert len(content) > 0, "Build log is empty"
            assert "gcc" in content or "g++" in content or "ninja" in content, "Compiler info missing from build log"

    def test_verbose_mode_flag_in_builder(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        import inspect
        load_sig = inspect.signature(OpBuilder.load)
        assert "verbose" in load_sig.parameters, "verbose parameter not found in OpBuilder.load"


class TestRuntimeLogging:

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_error_message_contains_context(self):
        pass