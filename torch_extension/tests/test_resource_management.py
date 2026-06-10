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
import time
import pytest


CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")


class TestCompilationCache:

    def test_cache_directory_creation(self):
        assert os.path.exists(os.path.dirname(CACHE_DIR)), "Base cache directory does not exist"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT cache directory not found")
    def test_cache_directory_has_files(self):
        import glob
        cache_files = glob.glob(os.path.join(CACHE_DIR, "**/*"), recursive=True)
        assert len(cache_files) > 0, "Cache directory is empty"

    def test_loaded_ops_cache_in_builder(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        assert hasattr(OpBuilder, "_loaded_ops"), "_loaded_ops cache not found in OpBuilder"
        assert isinstance(OpBuilder._loaded_ops, dict), "_loaded_ops should be a dict"


class TestMemoryManagement:

    def test_builder_load_caching(self, torch_npu_available, ascend_ops_nn_available):
        if not torch_npu_available or not ascend_ops_nn_available:
            pytest.skip("torch_npu or ascend_ops_nn not available")
        from ascend_ops_nn.op_builder.builder import OpBuilder
        assert hasattr(OpBuilder, "_loaded_ops"), "OpBuilder missing _loaded_ops cache attribute"

    @pytest.mark.skip(reason="Requires actual operator implementation and NPU")
    def test_cache_so_disk_usage(self):
        import glob
        if os.path.exists(CACHE_DIR):
            total_size = sum(
                os.path.getsize(f) for f in glob.glob(os.path.join(CACHE_DIR, "**/*"), recursive=True)
                if os.path.isfile(f)
            )
            cache_size_mb = total_size / 1024 / 1024
            assert cache_size_mb < 100, f"Cache too large: {cache_size_mb:.2f}MB"

    @pytest.mark.skip(reason="Requires actual operator implementation and NPU")
    def test_no_memory_leak_on_repeated_calls(self):
        import gc
        pass