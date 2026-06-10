# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import time
import pytest
import torch


SIZES = [512, 1024, 2048, 4096]
ITERATIONS = 50
WARMUP_ITERATIONS = 10


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
@pytest.mark.performance
class TestFirstCallLatency:

    def test_first_call_latency(self):
        import torch_npu
        import ascend_ops_nn
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        assert elapsed <= 60.0, f"First call latency {elapsed}s exceeds 60s threshold"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
@pytest.mark.performance
class TestSteadyLatency:

    @pytest.mark.parametrize("size", SIZES)
    def test_steady_latency(self, size):
        import torch_npu
        import ascend_ops_nn
        import numpy as np
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        latencies = []
        for _ in range(100):
            torch_npu.npu.synchronize()
            start = time.time()
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
            torch_npu.npu.synchronize()
            latencies.append(time.time() - start)
        p50 = np.percentile(latencies, 50)
        print(f"Size {size}x{size}: P50 latency = {p50*1000:.2f}ms")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
@pytest.mark.performance
class TestThroughput:

    def test_throughput(self):
        import torch_npu
        import ascend_ops_nn
        size = 4096
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        gflops = (size * size * size * 2 * ITERATIONS) / (elapsed * 1e9)
        assert gflops >= 150, f"Throughput {gflops:.2f} GFLOPS < 150 GFLOPS threshold"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
@pytest.mark.performance
class TestSpeedup:

    def test_npu_vs_cpu_speedup(self):
        import torch_npu
        import ascend_ops_nn
        size = 4096
        x1_npu = torch.randn(size, size, dtype=torch.float16).npu()
        x2_npu = torch.randn(size, size, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            ascend_ops_nn.ops.fused_mat_mul(x1_npu, x2_npu)
        torch_npu.npu.synchronize()
        npu_time = time.time() - start
        x1_cpu = x1_npu.cpu()
        x2_cpu = x2_npu.cpu()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.matmul(x1_cpu, x2_cpu)
        cpu_time = time.time() - start
        speedup = cpu_time / npu_time
        assert speedup >= 30, f"Speedup {speedup:.2f}x < 30x threshold"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
@pytest.mark.skip(reason="Operator implementation not yet available")
@pytest.mark.performance
class TestMemoryLeak:

    def test_memory_leak(self):
        import torch_npu
        import ascend_ops_nn
        import gc
        torch_npu.npu.empty_cache()
        initial_memory = torch_npu.npu.memory_allocated()
        for _ in range(100):
            x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
            del x1, x2, result
        gc.collect()
        torch_npu.npu.empty_cache()
        final_memory = torch_npu.npu.memory_allocated()
        memory_growth = final_memory - initial_memory
        assert memory_growth < 10 * 1024 * 1024, f"Memory leak detected: {memory_growth} bytes"