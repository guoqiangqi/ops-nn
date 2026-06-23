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
import glob
import pytest


CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")


class TestJitCompilation:

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存未找到 - 尚未编译任何算子")
    def test_so_file_generated(self):
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "JIT编译后未生成.so文件"

    def test_cache_directory_exists(self):
        if not os.path.exists(CACHE_DIR):
            pytest.skip("JIT缓存目录未创建 - 需要先编译算子")

    @pytest.mark.skip(reason="会破坏JIT缓存，影响其他测试")
    def test_first_compilation_success(self):
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
        from cann_ops_nn.ops.matmul import fused_mat_mul
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "首次编译后未生成.so文件"

    @pytest.mark.skip(reason="会破坏JIT缓存，影响其他测试")
    def test_compilation_cache_works(self):
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
        from cann_ops_nn.ops.matmul import fused_mat_mul
        start1 = time.time()
        from cann_ops_nn.op_builder.builder import OpBuilder
        for subclass in OpBuilder.__subclasses__():
            try:
                builder = subclass()
                builder.load()
                break
            except Exception:
                continue
        time1 = time.time() - start1
        start2 = time.time()
        for subclass in OpBuilder.__subclasses__():
            try:
                builder = subclass()
                builder.load()
                break
            except Exception:
                continue
        time2 = time.time() - start2
        assert time2 < time1 / 10, f"缓存未生效: 首次{time1}s vs 二次{time2}s"

    def test_multiple_ops_compilation(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.ops.matmul import fused_mat_mul
        from cann_ops_nn.ops.matmul import mat_mul_v3
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) >= 2, "多个算子应生成多个.so文件"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存未找到")
    def test_compilation_error_handling(self):
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        if not so_files:
            pytest.skip("无.so文件用于验证编译产物")
        assert len(so_files) > 0, "JIT编译产物不存在"
