# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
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


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.performance
class TestFirstCallLatency:

    def test_first_call_latency_fused_mat_mul(self):
        import torch_npu
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        assert elapsed <= 60.0, f"首次调用延迟{elapsed}s超过60s阈值"

    def test_first_call_latency_mat_mul(self):
        import torch_npu
        x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        assert elapsed <= 60.0, f"首次调用延迟{elapsed}s超过60s阈值"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.performance
class TestSteadyLatency:

    @pytest.mark.parametrize("size", SIZES)
    def test_steady_latency_fused_mat_mul(self, size):
        import torch_npu
        import numpy as np
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        latencies = []
        for _ in range(100):
            torch_npu.npu.synchronize()
            start = time.time()
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
            torch_npu.npu.synchronize()
            latencies.append(time.time() - start)
        p50 = np.percentile(latencies, 50)
        print(f"尺寸{size}x{size}: P50延迟 = {p50*1000:.2f}ms")

    @pytest.mark.parametrize("size", SIZES)
    def test_steady_latency_mat_mul(self, size):
        import torch_npu
        import numpy as np
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        latencies = []
        for _ in range(100):
            torch_npu.npu.synchronize()
            start = time.time()
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
            torch_npu.npu.synchronize()
            latencies.append(time.time() - start)
        p50 = np.percentile(latencies, 50)
        print(f"尺寸{size}x{size}: P50延迟 = {p50*1000:.2f}ms")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.performance
class TestThroughput:

    def test_throughput_fused_mat_mul(self):
        import torch_npu
        size = 4096
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        gflops = (size * size * size * 2 * ITERATIONS) / (elapsed * 1e9)
        assert gflops >= 150, f"吞吐量{gflops:.2f} GFLOPS低于150 GFLOPS阈值"

    def test_throughput_mat_mul(self):
        import torch_npu
        size = 4096
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        for _ in range(WARMUP_ITERATIONS):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        gflops = (size * size * size * 2 * ITERATIONS) / (elapsed * 1e9)
        print(f"吞吐量: {gflops:.2f} GFLOPS")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.performance
class TestSpeedup:

    def test_npu_vs_cpu_speedup_fused_mat_mul(self):
        import torch_npu
        size = 4096
        x1_npu = torch.randn(size, size, dtype=torch.float16).npu()
        x2_npu = torch.randn(size, size, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.ops.cann_ops_nn.fused_mat_mul(x1_npu, x2_npu)
        torch_npu.npu.synchronize()
        npu_time = time.time() - start
        x1_cpu = x1_npu.cpu()
        x2_cpu = x2_npu.cpu()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.matmul(x1_cpu, x2_cpu)
        cpu_time = time.time() - start
        speedup = cpu_time / npu_time
        assert speedup >= 30, f"加速比{speedup:.2f}x低于30x阈值"

    def test_npu_vs_cpu_speedup_mat_mul(self):
        import torch_npu
        size = 4096
        x1_npu = torch.randn(size, size, dtype=torch.float16).npu()
        x2_npu = torch.randn(size, size, dtype=torch.float16).npu()
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.ops.cann_ops_nn.mat_mul_v3(x1_npu, x2_npu)
        torch_npu.npu.synchronize()
        npu_time = time.time() - start
        x1_cpu = x1_npu.cpu()
        x2_cpu = x2_npu.cpu()
        start = time.time()
        for _ in range(ITERATIONS):
            torch.matmul(x1_cpu, x2_cpu)
        cpu_time = time.time() - start
        speedup = cpu_time / npu_time
        print(f"加速比: {speedup:.2f}x")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
@pytest.mark.skip(reason="NPU算子kernel包未安装，执行报EZ9999错误")
@pytest.mark.performance
class TestMemoryLeak:

    def test_memory_leak_fused_mat_mul(self):
        import torch_npu
        import gc
        torch_npu.npu.empty_cache()
        initial_memory = torch_npu.npu.memory_allocated()
        for _ in range(100):
            x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
            result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
            del x1, x2, result
        gc.collect()
        torch_npu.npu.empty_cache()
        final_memory = torch_npu.npu.memory_allocated()
        memory_growth = final_memory - initial_memory
        assert memory_growth < 10 * 1024 * 1024, f"检测到内存泄漏: {memory_growth}字节"

    def test_memory_leak_mat_mul(self):
        import torch_npu
        import gc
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
