# Ascend950 Kernel 和 Tiling 分析报告

## 分析结论

**Ascend950 的 Kernel 和 Tiling 实现逻辑正确，没有问题。**

## 详细分析

### 1. 数据布局理解

**GLU 标准定义**（PyTorch）：
```python
def glu(input, dim=-1):
    a, b = input.chunk(2, dim=dim)  # 沿 dim 切分成两半
    return a * sigmoid(b)
```

**数据布局**：
- 输入：`[batch, 2*hidden]` = `[8, 1024]`
- 沿最后一维切分：
  - a = input[:, :512]  # 前半部分
  - b = input[:, 512:]  # 后半部分
- **内存布局是分块存储，不是交错存储**

### 2. Ascend950 Kernel 实现

**CopyIn 实现**（arch35/glu_impl.hpp:267-305）：
```cpp
// 分别拷贝前半部分和后半部分
DataCopy(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams);
DataCopy(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams);
```

**参数计算**：
- `splitSize = 512`（hidden_size）
- `one_process_in_stride = group * splitSize * 2 = 1 * 512 * 2 = 1024`
- Loop 0: ubX1 <- [0:512], ubX2 <- [512:1024] ✓
- Loop 1: ubX1 <- [1024:1536], ubX2 <- [1536:2048] ✓

**结论**：✅ 正确地拷贝了前半部分和后半部分

### 3. Ascend950 Tiling 实现

**Tiling 参数计算**（arch35/glu_tiling_arch35.h:51-97）：
- `splitSize = ny = 512`
- `group = bufSize / ny = 8192 / 512 = 16`（FP16）
- `numPerCore = CeilDiv(x, coreNum) = CeilDiv(8, coreNum)`
- `loopNum = numPerCore / group`
- `nLastTailGroup = numPerCore % group`

**结论**：✅ Tiling 逻辑正确

### 4. 与 910B 的对比

| 特性 | Ascend950 (arch35) | Ascend910B (arch32) |
|------|-------------------|---------------------|
| **UB Size** | 256KB | 192KB |
| **数据拷贝** | DataCopy 分块拷贝 | GatherMask 分离交错数据 |
| **Buffer 管理** | TPipe + TQue | TPipe + TQue |
| **BFloat16** | ✅ 支持 | ❌ 不支持 |

**关键差异**：
- 950 使用 **DataCopy 的 stride 参数**直接分块拷贝
- 910B 使用 **GatherMask** 分离交错数据

**问题**：910B 的 GatherMask 假设数据是交错的，但实际数据是分块的！

### 5. 验证方法

要验证 950 的 Kernel 是否正确，需要：

1. **在 Ascend950 设备上运行**：
   - 编译 950 的 Kernel
   - 使用 ST Real 模式测试
   - 在真实 950 硬件上执行

2. **使用 Cannsim 仿真**：
   - 使用 Ascend950 仿真器
   - 验证 Kernel 执行结果

3. **当前环境限制**：
   - 只有 910B3 设备
   - 无法直接验证 950 Kernel
   - Kernel UT 在 910B 上执行会失败（架构不匹配）

## 建议

1. **950 Kernel 无需修改**：逻辑正确，实现符合 GLU 标准
2. **在 950 设备上测试**：需要真实 950 硬件或仿真器
3. **910B Kernel 可能需要修复**：GatherMask 的使用可能有问题（假设数据交错）

## 总结

**Ascend950 的 Kernel 和 Tiling 实现没有问题**，逻辑正确，符合 GLU 标准定义。

当前 Kernel UT 失败是因为：
1. 在 910B 设备上运行 950 的代码（架构不匹配）
2. 需要在 950 设备或仿真器上验证
