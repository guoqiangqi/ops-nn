# GM访存优化总结

## 快速统计

| 数据类型            | GetValue次数 | SetValue次数 | 总计      | 主要位置                                 |
| --------------- | ---------- | ---------- | ------- | ------------------------------------ |
| logitLengthsGm  | 7          | 0          | 7       | GetPosOffset, ComputeAlpha/Beta/Grad |
| targetLengthsGm | 7          | 0          | 7       | GetPosOffset, ComputeAlpha/Beta/Grad |
| targetsGm       | ~10+       | 0          | ~10+    | GetTargetLabel (被多处调用)               |
| logProbGm       | 13         | 0          | 13      | ComputeAlpha/Beta/Grad               |
| alphaGm         | 6          | 4          | 10      | ComputeAlpha, ComputeGrad            |
| betaGm          | 9          | 4          | 13      | ComputeBeta, ComputeGrad             |
| lossGm          | 1          | 1          | 2       | ComputeAlpha, ComputeGrad            |
| **总计**          | **~53**    | **~9**     | **~62** | -                                    |

## 核心问题

### 1. 重复读取长度信息 ⚠️

- **问题**: `logitLengthsGm` 和 `targetLengthsGm` 在循环中被反复读取
- **位置**: Line 200, 205, 249, 250, 298, 299, 353, 354, 368, 369, 437, 438
- **影响**: 14次不必要的GM访存

### 2. 单元素随机访存 ⚠️⚠️

- **问题**: `logProbGm.GetValue()` 通过复杂offset单元素访问
- **位置**: ComputeAlpha/Beta/Grad中约13处
- **影响**: 无法利用DMA批量传输，缓存命中率低

### 3. 间隔大的顺序访存 ⚠️

- **问题**: `alphaGm`/`betaGm` 每次只访问一个元素，间隔=vocabSize_
- **位置**: 动态规划循环中
- **影响**: 内存带宽利用率极低（每次只传输4字节）

### 4. GetPosOffset重复计算 ⚠️

- **问题**: 每次调用都要遍历前面的sample，重复读取长度
- **位置**: 在ComputeAlpha/Beta/Grad中被频繁调用
- **影响**: 每个position额外6-9次GM访存

## 优化方案（按优先级）

### 🔥 方案1: 预加载长度信息到UB

```cpp
// 在Init或Process开始时批量加载
LocalTensor<int32_t> logitLengthsUb = tempBuf1.Get<int32_t>(batchSize_);
LocalTensor<int32_t> targetLengthsUb = tempBuf2.Get<int32_t>(batchSize_);
AscendC::DataCopy(logitLengthsUb, logitLengthsGm, batchSize_);
AscendC::DataCopy(targetLengthsUb, targetLengthsGm, batchSize_);
```

**收益**: 减少14次GM访存，延迟降低10-100倍

### 🔥 方案2: 批量加载logProb数据

```cpp
// 对于每个position，批量加载整个vocabSize_
LocalTensor<float> logProbVec = tempBuf1.Get<float>(vocabSize_);
int64_t offset = GetPosOffset(sample, t, u);
AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSize_);
// 后续从UB读取
float logPLabel = logProbVec.GetValue(label);
```

**收益**: 将13次单元素访存合并为批量DMA，性能提升显著

### ⚡ 方案3: 预计算sample offset

```cpp
// 在Init中预计算每个sample的起始offset
LocalTensor<int64_t> sampleOffsetsUb = tempBuf3.Get<int64_t>(batchSize_);
// 简化GetPosOffset，避免重复计算
```

**收益**: 减少GetPosOffset中的重复访存

### ⚡ 方案4: 批量处理边界情况

```cpp
// 对于第一行/列，可以批量计算和写回
LocalTensor<float> alphaRow = tempBuf1.Get<float>(U);
// ... 批量计算 ...
AscendC::DataCopy(alphaGm[offset], alphaRow, U);
```

**收益**: 部分优化alpha/beta的访存效率

## 预期性能提升

| 优化方案            | 减少GM访存次数 | 预期性能提升 |
| --------------- | -------- | ------ |
| 方案1 (长度信息)      | ~14次     | 10-15% |
| 方案2 (logProb批量) | ~13次     | 15-20% |
| 方案1+2           | ~27次     | 25-35% |
| 方案1+2+3+4       | ~40-50次  | 40-60% |

## 实施建议

1. **第一步**: 实施方案1（最简单，收益明显）
2. **第二步**: 实施方案2（收益最大）
3. **第三步**: 实施方案3（需要重构，收益中等）
4. **第四步**: 实施方案4（需要仔细分析，收益中等）

## 注意事项

- ⚠️ UB空间限制：确保tempBuf有足够空间
- ⚠️ 数据一致性：预加载数据在使用期间不被修改
- ⚠️ 边界条件：处理batchSize_为0或1的情况
- ✅ 测试验证：每个方案都需要完整测试

## 代码位置参考

- **用户关注位置**: Line 353 (`logitLengthsGm.GetValue(s)`)
- **详细分析**: 见 `GM访存分析报告.md`
- **位置标注**: 见 `GM访存位置标注.md`
