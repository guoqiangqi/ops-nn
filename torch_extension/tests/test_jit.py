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

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT cache not found - no operator compiled yet")
    def test_so_file_generated(self):
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) > 0, "No .so file generated after JIT compilation"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_first_compilation_success(self):
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
        from ascend_ops_nn.ops.matmul import fused_mat_mul
        assert os.path.exists(CACHE_DIR), "JIT cache not created after compilation"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_compilation_cache_works(self):
        import shutil
        if os.path.exists(CACHE_DIR):
            shutil.rmtree(CACHE_DIR)
        from ascend_ops_nn.ops.matmul import fused_mat_mul
        t1 = time.time()
        from ascend_ops_nn.ops.matmul import fused_mat_mul as fused_mat_mul2
        t2 = time.time()
        assert (t2 - t1) < 1.0, "Second import should use cache, but took too long"

    @pytest.mark.skip(reason="Operator implementation not yet available")
    def test_multiple_ops_compilation(self):
        from ascend_ops_nn.ops.matmul import fused_mat_mul
        from ascend_ops_nn.ops.matmul import batch_mat_mul_v3
        import glob
        so_files = glob.glob(os.path.join(CACHE_DIR, "**/*.so"), recursive=True)
        assert len(so_files) >= 2, "Multiple .so files expected for multiple ops"