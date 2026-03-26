# Kernel 执行报错位置分析

## 报错位置：GatherMask 数据分离

### 症状演变

1. **最初**：输出全为 0
   - 原因：Tiling 配置错误（loopNum=1）

2. **修复 Tiling 后**：Batch 0 全为 0，其他 batch 有错误值
   - 原因：第一次循环没有正确执行

3. **修复 repeat 后**：输出很多 0.5
   - 原因：Sigmoid(0) = 0.5，说明 x2Local 全为 0
   - **根本原因**：GatherMask 没有正确分离数据

### 核心问题：UB Size 不匹配

**Ascend950 vs 910B**：
- Ascend950: 256KB UB
- Ascend910B: **192KB UB**（小 25%）

**当前 Buffer 分配**：
```cpp
bufferSize = 512 elements
xLocal:  512 * 2 * 2 bytes = 2KB
x1Local: 512 * 2 bytes = 1KB  
x2Local: 512 * 2 bytes = 1KB
yLocal:  512 * 2 bytes = 1KB
tmpBuf:  512 * 2 bytes = 1KB
Total: 6KB per iteration
```

### GatherMask 问题

**当前实现**：
```cpp
uint16_t repeat = (count + 63) / 64;  // count=512, repeat=8
GatherMask(x1Local, xLocal, 1, false, 0, {1, repeat, 8, 0}, rsvdCnt);
GatherMask(x2Local, xLocal, 2, false, 0, {1, repeat, 8, 0}, rsvdCnt);
```

**可能的问题**：
1. **stride 参数理解错误**：stride=1/2 的含义在 910B 上可能不同
2. **repeat 计算错误**：应该基于输入还是输出？
3. **Buffer 对齐**：910B 可能有更严格的对齐要求
4. **xLocal 数据未正确加载**：DataCopy 可能失败

### 验证方法

需要检查：
1. xLocal 是否正确加载了输入数据
2. GatherMask 是否正确分离了 x1 和 x2
3. Sigmoid 输入（x2Local）是否有正确的值

### 建议

1. **使用原始实现的 TPipe/TQue 机制**：更可靠
2. **参考 910B 上已验证的算子实现**
3. **使用 ST Real 模式测试**：编译安装算子后测试
4. **使用 msprof/cannsim 调试**：查看实际执行流程

## 结论

**报错位置**：GatherMask 数据分离环节（CopyIn → ComputeSigmoidAndMul）

**根本原因**：
1. UB Size 差异导致 Buffer 分配策略需要调整
2. GatherMask 在 910B 上的行为可能与 950 不同
3. 需要完整移植原始实现的流水线机制
