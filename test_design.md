# ops-nn Torch接口框架测试验收标准方案

---

## 一、文档概述

### 1.1 目的

本文档定义 ops-nn Torch接口框架的测试验收标准，确保框架功能正确、性能达标、稳定可靠，满足生产环境使用要求。

### 1.2 适用范围

适用于 ops-nn 仓库的 torch_extension 模块，包括：
- C++ Binding 层
- Python OpBuilder 层
- 算子 Python 接口层
- Graph 模式支持
- Autograd 支持

### 1.3 验收标准等级

| 等级 | 说明 | 要求 |
|------|------|------|
| P0 | 核心功能 | 必须通过，阻塞发布 |
| P1 | 重要功能 | 必须通过，阻塞发布 |
| P2 | 一般功能 | 建议通过，不阻塞发布 |
| P3 | 优化项 | 不阻塞发布 |

---

## 二、测试环境要求

### 2.1 硬件环境

| 项目 | 要求 | 验收标准 |
|------|------|----------|
| NPU设备 | 华为昇腾910/310系列 | 必须支持 |
| CPU | x86_64架构 | 必须 |
| 内存 | >= 32GB | 建议 |
| NPU数量 | >= 1 | 必须支持单卡 |

### 2.2 软件环境

| 软件 | 版本要求 | 验收标准 |
|------|----------|----------|
| Python | 3.8 - 3.11 | P0 |
| PyTorch | >= 2.0 | P0 |
| torch_npu | 与CANN版本匹配 | P0 |
| CANN | >= 8.0.RC1 | P0 |
| torchair | >= 2.1 (可选) | P2 |

### 2.3 环境变量

```bash
# 必需环境变量
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

# 可选环境变量
export ASCEND_OPP_BUILT_IN=/usr/local/Ascend/ascend-toolkit/opp/built-in/op_impl/ai_core/tbe
```

---

## 三、功能测试验收标准

### 3.1 框架基础功能（P0）

#### 3.1.1 JIT编译功能

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 首次编译 | 成功编译并生成.so文件 | 检查编译日志和输出文件 |
| 编译缓存 | 第二次加载无需重新编译 | 清除Python缓存，重新导入检查编译次数 |
| 编译错误处理 | 编译失败提供清晰错误信息 | 故意引入语法错误，检查错误信息 |
| 多算子编译 | 支持同时编译多个算子 | 同时导入多个算子 |

**测试用例：**

```python
def test_jit_compilation():
    import ascend_ops_nn
    from ascend_ops_nn.ops.matmul import fused_mat_mul
    
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    
    result = fused_mat_mul(x1, x2)
    assert result.shape == (16, 16)
```

#### 3.1.2 OpBuilder 基础功能

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| Schema注册 | 成功注册到PyTorch Dispatcher | 检查 torch.ops.ascend_ops_nn 中是否存在算子 |
| Meta注册 | 形状推导正确 | 使用 FakeTensor 或 meta device 测试 |
| PrivateUse1注册 | NPU实现正确路由 | 在NPU设备上调用算子验证 |
| 编译参数配置 | cxx_args 和 ldflags 正确传递 | 检查编译日志 |

**测试用例：**

```python
def test_op_builder():
    from ascend_ops_nn.op_builder.builder import OpBuilder
    
    builder = FusedMatMulOpBuilder()
    
    assert builder.name == "npu_fused_mat_mul"
    assert len(builder.sources()) > 0
    assert builder.schema() is not None
    
    op_module = builder.load()
    assert op_module is not None
```

#### 3.1.3 C++ Binding 层

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| Tensor转换 | torch::Tensor -> aclTensor 正确转换 | 验证NPU算子调用结果正确 |
| 设备检查 | 非NPU设备输入抛出异常 | 传入CPU tensor验证错误信息 |
| 形状验证 | 形状不匹配抛出异常 | 传入形状不匹配的tensor |
| 异常处理 | ACLNN错误码正确转换为异常 | 触发ACLNN错误验证异常信息 |

### 3.2 算子功能测试（P0）

#### 3.2.1 fused_mat_mul 算子

**基础功能测试矩阵：**

| 测试维度 | 测试参数 | 验收标准 | 优先级 |
|----------|----------|----------|--------|
| 数据类型 | float16, bfloat16, float32 | 精度误差在允许范围内 | P0 |
| 矩阵形状 | 2D-6D | 输出形状正确 | P0 |
| 批量处理 | batch_size: 1, 8, 16 | 结果正确 | P0 |
| 融合操作 | add, mul, gelu_erf, gelu_tanh, relu | 融合结果正确 | P1 |
| 偏置项 | 有/无bias | 结果正确 | P1 |

**精度验收标准：**

| 数据类型 | RTOL | ATOL |
|----------|------|------|
| float16 | 1e-3 | 1e-3 |
| bfloat16 | 1e-2 | 1e-2 |
| float32 | 1e-5 | 1e-5 |

**测试用例示例：**

```python
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("m,n,k", [(16, 16, 32), (128, 256, 512), (1024, 1024, 1024)])
def test_fused_mat_mul_precision(dtype, m, n, k):
    x1 = torch.randn(m, k, dtype=dtype).npu()
    x2 = torch.randn(k, n, dtype=dtype).npu()
    
    result_npu = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    result_cpu = torch.matmul(x1.cpu(), x2.cpu())
    
    rtol, atol = get_tolerance(dtype)
    assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)
    assert result_npu.shape == torch.Size([m, n])
```

#### 3.2.2 其他算子测试

对于每个算子，需覆盖：

1. **基础功能测试**
   - 标准输入输出验证
   - 边界条件测试
   - 异常输入处理

2. **参数组合测试**
   - 必选参数测试
   - 可选参数测试
   - 默认值测试

3. **数据类型测试**
   - 支持的数据类型全覆盖
   - 不支持的数据类型验证错误提示

### 3.3 Meta 函数测试（P0）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 形状推导 | 输出形状与实际计算一致 | 使用meta device验证 |
| 类型推导 | 输出类型正确 | 检查dtype属性 |
| 参数校验 | 非法参数抛出异常 | torch._check 验证 |
| FakeTensor支持 | 支持torch.compile | 使用torch.compile测试 |

**测试用例：**

```python
def test_meta_inference():
    with torch._C._set_tracing_state(True):
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        assert result.shape == torch.Size([16, 16])
        assert result.dtype == torch.float16
        assert result.device.type == "meta"
```

### 3.4 Dispatcher 注册测试（P0）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| Schema注册 | torch.ops 中可见 | dir(torch.ops.ascend_ops_nn) 检查 |
| Dispatch Key | PrivateUse1 正确注册 | NPU tensor调用验证 |
| Meta Dispatch | Meta key 正确注册 | Meta tensor调用验证 |
| 多算子共存 | 多个算子独立工作 | 同时导入多个算子测试 |

**测试用例：**

```python
def test_dispatcher_registration():
    import torch
    
    assert hasattr(torch.ops, 'ascend_ops_nn')
    assert hasattr(torch.ops.ascend_ops_nn, 'npu_fused_mat_mul')
    
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    
    result = torch.ops.ascend_ops_nn.npu_fused_mat_mul(x1, x2)
    assert result.device.type == 'privateuseone'
```

### 3.5 Graph 模式测试（P1）

#### 3.5.1 torch.compile 支持

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 基础编译 | torch.compile 成功编译 | @torch.compile 装饰函数 |
| 图捕获 | Dynamo 成功捕获算子 | torch.export 验证 |
| 图执行 | 编译后结果正确 | 对比编译前后结果 |
| 重编译 | 形状变化触发重编译 | 动态形状测试 |

**测试用例：**

```python
def test_torch_compile():
    @torch.compile
    def model_func(x1, x2):
        return ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")
    
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    
    result = model_func(x1, x2)
    assert result.shape == (16, 16)
    
    result_eager = ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")
    assert torch.allclose(result, result_eager, rtol=1e-3, atol=1e-3)
```

#### 3.5.2 torchair 支持（P2）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| GE转换 | Fx->GE转换成功 | 检查转换日志 |
| 图下沉 | NPU图执行正确 | torchair 编译执行 |
| 性能提升 | Graph模式性能优于Eager | 性能对比测试 |

### 3.6 Autograd 测试（P1）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 前向计算 | 前向结果正确 | 对比CPU结果 |
| 反向计算 | 梯度计算正确 | 对比CPU梯度 |
| 梯度形状 | 梯度形状与输入一致 | shape 检查 |
| requires_grad | 支持梯度控制 | 验证 requires_grad=False |
| 梯度累积 | 支持多次backward | 梯度累加验证 |

**测试用例：**

```python
def test_autograd():
    x1 = torch.randn(16, 32, dtype=torch.float32, requires_grad=True).npu()
    x2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True).npu()
    
    output = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    loss = output.sum()
    loss.backward()
    
    assert x1.grad is not None
    assert x2.grad is not None
    assert x1.grad.shape == x1.shape
    assert x2.grad.shape == x2.shape
```

### 3.7 异常处理测试（P0）

| 异常场景 | 验收标准 | 错误信息要求 |
|----------|----------|--------------|
| 设备不匹配 | 抛出 RuntimeError | 明确提示 "must be on NPU device" |
| 形状不匹配 | 抛出 RuntimeError | 明确提示期望形状和实际形状 |
| 类型不支持 | 抛出 RuntimeError | 明确提示支持的类型 |
| 参数非法 | 抛出 ValueError/TypeError | 明确提示参数要求 |
| ACLNN错误 | 抛出 RuntimeError | 包含ACLNN错误码和描述 |

**测试用例：**

```python
def test_error_handling():
    x1 = torch.randn(16, 32).npu()
    x2 = torch.randn(16, 16).npu()
    
    with pytest.raises(RuntimeError, match="dimensions must match"):
        ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    
    x1_cpu = torch.randn(16, 32)
    x2_npu = torch.randn(32, 16).npu()
    
    with pytest.raises(RuntimeError, match="must be on NPU"):
        ascend_ops_nn.ops.fused_mat_mul(x1_cpu, x2_npu)
```

---

## 四、性能测试验收标准

### 4.1 功能正确性前提

所有性能测试必须在功能正确性测试通过后进行。

### 4.2 延迟测试（P0）

#### 4.2.1 首次调用延迟

| 算子 | 验收标准 | 测试方法 |
|------|----------|----------|
| fused_mat_mul | JIT编译 + 首次执行 <= 60秒 | 计时统计 |
| 其他算子 | JIT编译 + 首次执行 <= 60秒 | 计时统计 |

**测试方法：**

```python
def test_first_call_latency():
    import time
    
    x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
    x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
    
    start = time.time()
    result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    torch_npu.npu.synchronize()
    elapsed = time.time() - start
    
    assert elapsed <= 60.0, f"First call latency {elapsed}s exceeds 60s threshold"
```

#### 4.2.2 稳定调用延迟

| 算子 | 输入规模 | 验收标准 | 对比基准 |
|------|----------|----------|----------|
| fused_mat_mul | 1024x1024 | P50 <= 5ms | torch.matmul on CPU |
| fused_mat_mul | 2048x2048 | P50 <= 30ms | torch.matmul on CPU |
| fused_mat_mul | 4096x4096 | P50 <= 200ms | torch.matmul on CPU |

**测试方法：**

```python
def test_steady_latency():
    import time
    import numpy as np
    
    sizes = [1024, 2048, 4096]
    
    for size in sizes:
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        
        # Warmup
        for _ in range(10):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # Benchmark
        latencies = []
        for _ in range(100):
            torch_npu.npu.synchronize()
            start = time.time()
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
            torch_npu.npu.synchronize()
            latencies.append(time.time() - start)
        
        p50 = np.percentile(latencies, 50)
        print(f"Size {size}x{size}: P50 latency = {p50*1000:.2f}ms")
```

### 4.3 吞吐量测试（P1）

| 算子 | 输入规模 | 验收标准 |
|------|----------|----------|
| fused_mat_mul | 1024x1024 | >= 50 GFLOPS |
| fused_mat_mul | 2048x2048 | >= 100 GFLOPS |
| fused_mat_mul | 4096x4096 | >= 150 GFLOPS |

**计算公式：**

```
Throughput (GFLOPS) = (M * N * K * 2) / (time * 1e9)
```

**测试方法：**

```python
def test_throughput():
    size = 4096
    iterations = 50
    
    x1 = torch.randn(size, size, dtype=torch.float16).npu()
    x2 = torch.randn(size, size, dtype=torch.float16).npu()
    
    # Warmup
    for _ in range(10):
        ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    
    # Benchmark
    torch_npu.npu.synchronize()
    start = time.time()
    for _ in range(iterations):
        ascend_ops_nn.ops.fused_mat_mul(x1, x2)
    torch_npu.npu.synchronize()
    elapsed = time.time() - start
    
    gflops = (size * size * size * 2 * iterations) / (elapsed * 1e9)
    assert gflops >= 150, f"Throughput {gflops:.2f} GFLOPS < 150 GFLOPS threshold"
```

### 4.4 加速比测试（P1）

对比 PyTorch CPU 实现：

| 算子 | 输入规模 | 验收标准 |
|------|----------|----------|
| fused_mat_mul | 1024x1024 | NPU/CPU >= 10x |
| fused_mat_mul | 2048x2048 | NPU/CPU >= 20x |
| fused_mat_mul | 4096x4096 | NPU/CPU >= 30x |

**测试方法：**

```python
def test_speedup():
    size = 4096
    
    # NPU
    x1_npu = torch.randn(size, size, dtype=torch.float16).npu()
    x2_npu = torch.randn(size, size, dtype=torch.float16).npu()
    
    torch_npu.npu.synchronize()
    start = time.time()
    for _ in range(50):
        ascend_ops_nn.ops.fused_mat_mul(x1_npu, x2_npu)
    torch_npu.npu.synchronize()
    npu_time = time.time() - start
    
    # CPU
    x1_cpu = x1_npu.cpu()
    x2_cpu = x2_npu.cpu()
    
    start = time.time()
    for _ in range(50):
        torch.matmul(x1_cpu, x2_cpu)
    cpu_time = time.time() - start
    
    speedup = cpu_time / npu_time
    assert speedup >= 30, f"Speedup {speedup:.2f}x < 30x threshold"
```

### 4.5 内存测试（P1）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 内存泄漏 | 多次调用内存不增长 | 循环调用 + 内存监控 |
| 内存占用 | <= 理论值的2倍 | 理论值 = 输入+输出+workspace |
| 显存释放 | 调用结束后显存释放 | 显存监控 |

**测试方法：**

```python
def test_memory_leak():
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
```

---

## 五、兼容性测试验收标准

### 5.1 PyTorch 版本兼容性（P0）

| PyTorch版本 | 验收标准 | 测试内容 |
|-------------|----------|----------|
| 2.0.x | 全部测试通过 | 功能+性能 |
| 2.1.x | 全部测试通过 | 功能+性能 |
| 2.2.x | 全部测试通过 | 功能+性能 |
| 2.3.x | 全部测试通过 | 功能+性能 |

**测试命令：**

```bash
for version in 2.0.1 2.1.0 2.2.0 2.3.0; do
    pip install torch==$version
    pytest tests/ -v
done
```

### 5.2 CANN 版本兼容性（P0）

| CANN版本 | 验收标准 | 测试内容 |
|----------|----------|----------|
| 8.0.RC1 | 全部测试通过 | 功能+性能 |
| 8.0.RC2 | 全部测试通过 | 功能+性能 |
| 8.0.RC3 | 全部测试通过 | 功能+性能 |

### 5.3 Python 版本兼容性（P1）

| Python版本 | 验收标准 | 测试内容 |
|------------|----------|----------|
| 3.8 | 全部测试通过 | 功能测试 |
| 3.9 | 全部测试通过 | 功能测试 |
| 3.10 | 全部测试通过 | 功能测试 |
| 3.11 | 全部测试通过 | 功能测试 |

### 5.4 数据类型兼容性（P0）

| 数据类型 | 验收标准 | 测试算子 |
|----------|----------|----------|
| float16 | 精度达标 | 所有算子 |
| bfloat16 | 精度达标 | 核心算子 |
| float32 | 精度达标 | 所有算子 |
| int8 | 精度达标 | 支持的算子 |
| int32 | 精度达标 | 支持的算子 |

### 5.5 设备兼容性（P1）

| 设备类型 | 验收标准 | 测试内容 |
|----------|----------|----------|
| 单卡NPU | 全部测试通过 | 功能+性能 |
| 多卡NPU | 分布式功能正常 | 分布式测试 |
| CPU | 错误提示清晰 | 异常处理测试 |

---

## 六、稳定性测试验收标准

### 6.1 长时间运行测试（P1）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 持续运行 | 连续运行24小时无崩溃 | 循环调用 |
| 内存稳定 | 内存使用稳定无泄漏 | 内存监控 |
| 性能稳定 | 性能波动 < 10% | 定时采样 |

**测试方法：**

```python
def test_long_running():
    import time
    import psutil
    
    duration = 24 * 3600  # 24 hours
    start_time = time.time()
    
    x1 = torch.randn(1024, 1024, dtype=torch.float16).npu()
    x2 = torch.randn(1024, 1024, dtype=torch.float16).npu()
    
    latencies = []
    memory_samples = []
    
    while time.time() - start_time < duration:
        torch_npu.npu.synchronize()
        t1 = time.time()
        ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        t2 = time.time()
        
        latencies.append(t2 - t1)
        memory_samples.append(torch_npu.npu.memory_allocated())
        
        time.sleep(1)
    
    # Verify stability
    assert max(latencies) / min(latencies) < 1.1, "Performance instability detected"
    assert max(memory_samples) / min(memory_samples) < 1.1, "Memory instability detected"
```

### 6.2 并发测试（P2）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| 多线程调用 | 结果正确，无崩溃 | ThreadPoolExecutor |
| 多进程调用 | 结果正确，无崩溃 | multiprocessing |

**测试方法：**

```python
def test_concurrent_calls():
    from concurrent.futures import ThreadPoolExecutor
    import threading
    
    def worker(worker_id):
        x1 = torch.randn(256, 256, dtype=torch.float16).npu()
        x2 = torch.randn(256, 256, dtype=torch.float16).npu()
        
        for _ in range(100):
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
            assert result.shape == (256, 256)
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, i) for i in range(8)]
        for future in futures:
            future.result()  # Will raise exception if worker failed
```

### 6.3 异常恢复测试（P2）

| 测试项 | 验收标准 | 测试方法 |
|--------|----------|----------|
| OOM恢复 | OOM后能恢复 | 触发OOM后重新调用 |
| 错误恢复 | 错误后能继续正常调用 | 故意触发错误后重新调用 |

---

## 七、测试用例设计规范

### 7.1 测试用例模板

```python
import pytest
import torch
import torch_npu
import ascend_ops_nn

class TestOperator:
    """算子测试类"""
    
    @pytest.mark.parametrize("param1", [value1, value2])
    @pytest.mark.parametrize("param2", [value1, value2])
    def test_function_name(self, param1, param2):
        """测试描述
        
        测试目的：说明测试目标
        预期结果：说明预期输出
        """
        # Arrange: 准备测试数据
        x1 = torch.randn(16, 32, dtype=torch.float16).npu()
        x2 = torch.randn(32, 16, dtype=torch.float16).npu()
        
        # Act: 执行测试
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # Assert: 验证结果
        assert result.shape == (16, 16)
        assert result.dtype == torch.float16
```

### 7.2 测试覆盖度要求

| 测试类型 | 覆盖度要求 | 优先级 |
|----------|------------|--------|
| 功能测试 | >= 90% | P0 |
| 性能测试 | >= 80% | P1 |
| 异常测试 | >= 80% | P0 |
| Autograd测试 | >= 70% | P1 |
| Graph测试 | >= 60% | P2 |

### 7.3 参数化测试设计

对于每个算子，需覆盖以下参数组合：

1. **形状参数化**
   - 2D: [16x16, 128x128, 1024x1024]
   - 3D: [8x16x16, 16x128x128]
   - 4D: [4x8x16x16]
   - 边界形状: [1x1, 2x2]

2. **数据类型参数化**
   - float16
   - bfloat16 (如支持)
   - float32
   - int8 (如支持)

3. **融合操作参数化**
   - 无融合
   - add
   - mul
   - gelu_erf
   - gelu_tanh
   - relu

4. **特殊场景参数化**
   - 有bias vs 无bias
   - 有x3 vs 无x3
   - 不同cubeMathType

---

## 八、验收流程

### 8.1 验收阶段

| 阶段 | 内容 | 负责人 | 时间 |
|------|------|--------|------|
| 阶段一 | 单元测试验收 | 开发人员 | 开发完成后 |
| 阶段二 | 集成测试验收 | 测试人员 | 合入主分支前 |
| 阶段三 | 性能测试验收 | 性能工程师 | 合入主分支前 |
| 阶段四 | 发布验收 | 发布负责人 | 发布前 |

### 8.2 验收检查清单

#### 8.2.1 功能验收清单

- [ ] 所有P0测试用例通过
- [ ] 所有P1测试用例通过率 >= 95%
- [ ] 测试覆盖度达标
- [ ] 无P0级别缺陷
- [ ] 无P1级别遗留缺陷
- [ ] 文档完整

#### 8.2.2 性能验收清单

- [ ] 延迟指标达标
- [ ] 吞吐量指标达标
- [ ] 加速比达标
- [ ] 无内存泄漏
- [ ] 性能稳定性达标

#### 8.2.3 兼容性验收清单

- [ ] PyTorch版本兼容性通过
- [ ] CANN版本兼容性通过
- [ ] Python版本兼容性通过
- [ ] 数据类型兼容性通过

### 8.3 验收通过标准

| 项目 | 通过标准 | 阻塞级别 |
|------|----------|----------|
| P0功能测试 | 100%通过 | 阻塞发布 |
| P1功能测试 | >= 95%通过 | 阻塞发布 |
| P0性能测试 | 指标达标 | 阻塞发布 |
| P1性能测试 | >= 80%达标 | 不阻塞 |
| P0兼容性测试 | 100%通过 | 阻塞发布 |

---

## 九、测试交付物

### 9.1 测试代码交付物

```
torch_extension/tests/
├── conftest.py                    # pytest配置
├── test_fused_mat_mul.py         # fused_mat_mul测试
├── test_batch_mat_mul_v3.py      # batch_mat_mul_v3测试
├── test_activation.py            # activation算子测试
├── test_norm.py                  # norm算子测试
├── test_autograd.py              # Autograd测试
├── test_compile.py               # torch.compile测试
├── test_performance.py           # 性能测试
├── test_stability.py             # 稳定性测试
├── test_compatibility.py         # 兼容性测试
└── utils/                        # 测试工具
    ├── __init__.py
    ├── common.py                 # 公共测试函数
    └── metrics.py                # 性能指标工具
```

### 9.2 测试报告交付物

1. **功能测试报告** (test_report_functional.html)
   - 测试用例总数
   - 通过率统计
   - 失败用例详情
   - 覆盖度报告

2. **性能测试报告** (test_report_performance.html)
   - 延迟分布图
   - 吞吐量对比图
   - 加速比图表
   - 内存使用曲线

3. **兼容性测试报告** (test_report_compatibility.html)
   - 版本矩阵
   - 兼容性表格
   - 问题列表

### 9.3 文档交付物

1. **测试计划** - 本文档
2. **测试用例说明** - 每个测试用例的详细说明
3. **测试执行指南** - 如何执行测试
4. **问题跟踪表** - 缺陷跟踪和修复记录

---

## 十、测试执行指南

### 10.1 环境准备

```bash
# 1. 安装依赖
pip install pytest pytest-html pytest-cov torch torch_npu

# 2. 安装ascend_ops_nn
cd torch_extension
pip install -e .

# 3. 设置环境变量
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH
```

### 10.2 执行测试

```bash
# 执行所有测试
pytest tests/ -v

# 执行功能测试
pytest tests/ -v -k "not performance and not stability"

# 执行性能测试
pytest tests/test_performance.py -v -s

# 执行单个算子测试
pytest tests/test_fused_mat_mul.py -v

# 生成覆盖率报告
pytest tests/ --cov=ascend_ops_nn --cov-report=html

# 生成HTML报告
pytest tests/ --html=report.html --self-contained-html

# 并行执行
pytest tests/ -n 8
```

### 10.3 调试测试

```bash
# 详细输出
pytest tests/test_fused_mat_mul.py -v -s

# 失败时进入调试
pytest tests/test_fused_mat_mul.py --pdb

# 只运行失败的测试
pytest tests/ --lf

# 停止于第一个失败
pytest tests/ -x
```

---

## 十一、风险和应对措施

### 11.1 测试风险

| 风险项 | 影响程度 | 概率 | 应对措施 |
|--------|----------|------|----------|
| NPU资源不足 | 高 | 中 | 提前申请资源，准备备用环境 |
| CANN版本不兼容 | 高 | 中 | 多版本测试，及时沟通 |
| 测试用例覆盖不全 | 中 | 高 | 代码review，补充边界用例 |
| 性能指标不合理 | 中 | 中 | 参考业界标准，逐步调整 |
| 测试环境不稳定 | 中 | 低 | 重试机制，环境监控 |

### 11.2 测试资源需求

| 资源类型 | 数量 | 用途 | 时间 |
|----------|------|------|------|
| NPU设备 | 2台 | 功能+性能测试 | 1周 |
| CPU服务器 | 1台 | 编译+对比测试 | 1周 |
| 存储空间 | 100GB | 测试数据+日志 | 持续 |
| 测试人员 | 2人 | 测试执行 | 1周 |

---

## 十二、附录

### 12.1 测试数据准备

```python
def generate_test_data(shape, dtype, device='npu'):
    """生成测试数据"""
    if dtype == torch.float16:
        return torch.randn(*shape, dtype=dtype, device=device) * 0.1
    elif dtype == torch.bfloat16:
        return torch.randn(*shape, dtype=torch.float32, device=device).to(dtype)
    else:
        return torch.randn(*shape, dtype=dtype, device=device)
```

### 12.2 精度对比工具

```python
def compare_results(result_npu, result_cpu, dtype, name=""):
    """对比NPU和CPU结果"""
    if dtype == torch.float16:
        rtol, atol = 1e-3, 1e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-2
    else:
        rtol, atol = 1e-5, 1e-5
    
    max_diff = (result_npu.cpu() - result_cpu).abs().max().item()
    mean_diff = (result_npu.cpu() - result_cpu).abs().mean().item()
    
    print(f"{name} - Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")
    
    assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol), \
        f"Precision check failed for {name}"
```

### 12.3 性能指标计算

```python
def calculate_metrics(size, iterations, elapsed_time):
    """计算性能指标"""
    m, n, k = size, size, size
    
    # 延迟 (ms)
    avg_latency = elapsed_time / iterations * 1000
    
    # 吞吐量 (GFLOPS)
    flops = m * n * k * 2 * iterations
    throughput = flops / elapsed_time / 1e9
    
    # 带宽 (GB/s)
    data_size = (m * k + k * n + m * n) * 2  # float16
    bandwidth = data_size * iterations / elapsed_time / 1e9
    
    return {
        'latency_ms': avg_latency,
        'throughput_gflops': throughput,
        'bandwidth_gbs': bandwidth
    }
```

---

**文档版本：v1.0**  
**创建日期：2026-06-02**  
**基于文档：design1.md v1.0**  
**审核状态：待审核**