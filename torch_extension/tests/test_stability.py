# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.stability
class TestLongRunning:

    def test_continuous_execution_fused_mat_mul(self):
        import torch_npu
        import time
        import numpy as np
        duration_seconds = 60
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        latencies = []
        memory_samples = []
        start_time = time.time()
        while time.time() - start_time < duration_seconds:
            torch_npu.npu.synchronize()
            t1 = time.time()
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
            torch_npu.npu.synchronize()
            t2 = time.time()
            latencies.append(t2 - t1)
            memory_samples.append(torch_npu.npu.memory_allocated())
            time.sleep(0.1)
        assert max(latencies) / min(latencies) < 1.1, "检测到性能不稳定"
        assert max(memory_samples) / min(memory_samples) < 1.1, "检测到内存不稳定"

    def test_continuous_execution_mat_mul(self):
        import torch_npu
        import time
        import numpy as np
        duration_seconds = 60
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        latencies = []
        memory_samples = []
        start_time = time.time()
        while time.time() - start_time < duration_seconds:
            torch_npu.npu.synchronize()
            t1 = time.time()
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
            torch_npu.npu.synchronize()
            t2 = time.time()
            latencies.append(t2 - t1)
            memory_samples.append(torch_npu.npu.memory_allocated())
            time.sleep(0.1)
        assert max(latencies) / min(latencies) < 1.1, "检测到性能不稳定"
        assert max(memory_samples) / min(memory_samples) < 1.1, "检测到内存不稳定"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.stability
class TestConcurrent:

    def test_multi_thread_calls_fused_mat_mul(self):
        import torch_npu
        from concurrent.futures import ThreadPoolExecutor

        def worker(worker_id):
            x1 = torch.randn(256, 256, dtype=torch.float16).npu()
            x2 = torch.randn(256, 256, dtype=torch.float16).npu()
            for _ in range(100):
                result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
                assert result.shape == (256, 256)

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(worker, i) for i in range(8)]
            for future in futures:
                future.result()

    def test_multi_thread_calls_mat_mul(self):
        import torch_npu
        from concurrent.futures import ThreadPoolExecutor

        def worker(worker_id):
            x1 = torch.randn(256, 256, dtype=torch.float16).npu()
            x2 = torch.randn(256, 256, dtype=torch.float16).npu()
            for _ in range(100):
                result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
                assert result.shape == (256, 256)

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(worker, i) for i in range(8)]
            for future in futures:
                future.result()


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.stability
class TestErrorRecovery:

    def test_recovery_after_error_fused_mat_mul(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        try:
            torch.ops.cann_ops_nn.fused_mat_mul(x1_cpu, x2_npu)
        except RuntimeError:
            pass
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        assert result.shape == (16, 16)

    def test_recovery_after_error_mat_mul(self):
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        try:
            torch.ops.cann_ops_nn.mat_mul_v3(x1_cpu, x2_npu)
        except RuntimeError:
            pass
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        assert result.shape == (16, 16)
