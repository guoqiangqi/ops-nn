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
import time
import pytest


CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")


class TestJitCompilation:

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存未找到 - 尚未编译任何算子")
    def test_so_file_generated(self):
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "JIT编译后未生成.so文件"

    @pytest.mark.skip(reason="会破坏JIT缓存，影响其他测试")
    def test_first_compilation_success(self):
        pass

    @pytest.mark.skip(reason="会破坏JIT缓存，影响其他测试")
    def test_compilation_cache_works(self):
        pass

    @pytest.mark.skip(reason="batch_mat_mul_v3算子尚未实现")
    def test_multiple_ops_compilation(self):
        from ascend_ops_nn.ops.matmul import fused_mat_mul
        from ascend_ops_nn.ops.matmul import batch_mat_mul_v3
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) >= 2, "多个算子应生成多个.so文件"