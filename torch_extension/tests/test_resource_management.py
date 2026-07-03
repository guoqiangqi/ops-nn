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


class TestCompilationCache:

    def test_cache_directory_creation(self):
        cache_base = os.path.dirname(os.path.normpath(CACHE_DIR))
        if not os.path.exists(cache_base):
            pytest.skip("基础缓存目录~/.cache不存在")
        assert os.path.exists(cache_base), "基础缓存目录不存在"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存目录未找到")
    def test_cache_directory_has_files(self):
        cache_files = glob.glob(os.path.join(CACHE_DIR, "**/*"), recursive=True)
        assert len(cache_files) > 0, "缓存目录为空"

    def test_loaded_ops_cache_in_builder(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        assert hasattr(OpBuilder, "_loaded_ops"), "OpBuilder中未找到_loaded_ops缓存"
        assert isinstance(OpBuilder._loaded_ops, dict), "_loaded_ops应为字典类型"

    def test_load_returns_cached_module(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance is None:
            pytest.skip("无可用的 OpBuilder 子类")
        module1 = builder_instance.load()
        module2 = builder_instance.load()
        assert module1 is module2, "重复加载应返回同一模块实例"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存目录未找到")
    def test_cache_so_disk_usage(self):
        total_size = sum(
            os.path.getsize(f) for f in glob.glob(os.path.join(CACHE_DIR, "**/*"), recursive=True)
            if os.path.isfile(f)
        )
        cache_size_mb = total_size / 1024 / 1024
        assert cache_size_mb < 500, f"缓存过大: {cache_size_mb:.2f}MB"


class TestMemoryManagement:

    def test_builder_load_caching(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        assert hasattr(OpBuilder, "_loaded_ops"), "OpBuilder缺少_loaded_ops缓存属性"

    @pytest.mark.skip(reason="需要实际算子实现和NPU")
    def test_no_memory_leak_on_repeated_calls(self):
        import gc
        import torch
        import torch_npu
        torch_npu.npu.empty_cache()
        initial_memory = torch_npu.npu.memory_allocated()
        for _ in range(100):
            x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
            del x1, x2, result
        gc.collect()
        torch_npu.npu.empty_cache()
        final_memory = torch_npu.npu.memory_allocated()
        memory_growth = final_memory - initial_memory
        assert memory_growth < 10 * 1024 * 1024, f"检测到内存泄漏: {memory_growth}字节"

    @pytest.mark.skip(reason="需要实际算子实现和NPU")
    def test_module_load_memory_usage(self):
        import psutil
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder_instance = None
        for subclass in OpBuilder.__subclasses__():
            try:
                builder_instance = subclass()
                break
            except Exception:
                continue
        if builder_instance:
            builder_instance.load()
        mem_after = process.memory_info().rss / 1024 / 1024
        mem_growth = mem_after - mem_before
        assert mem_growth < 200, f"模块加载内存增长过大: {mem_growth}MB"
