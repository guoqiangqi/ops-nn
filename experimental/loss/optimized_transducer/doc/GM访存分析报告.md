# GM访存分析报告

## 一、直接GM访存统计

### 1.1 按数据类型分类统计

#### logitLengthsGm.GetValue() - 共7处

- **GetPosOffset()**: 2处 (Line 200, 205)
- **ComputeAlpha()**: 1处 (Line 249)
- **ComputeBeta()**: 1处 (Line 298)
- **ComputeGrad()**: 3处 (Line 353, 368, 437)

#### targetLengthsGm.GetValue() - 共7处

- **GetPosOffset()**: 2处 (Line 201, 206)
- **ComputeAlpha()**: 1处 (Line 250)
- **ComputeBeta()**: 1处 (Line 299)
- **ComputeGrad()**: 3处 (Line 354, 369, 438)

#### targetsGm.GetValue() - 共约10+处

- **GetTargetLabel()**: 1处 (Line 221)
- **ComputeAlpha()**: 约3处 (通过GetTargetLabel调用)
- **ComputeBeta()**: 约3处 (通过GetTargetLabel调用)
- **ComputeGrad()**: 约3处 (通过GetTargetLabel调用)

#### logProbGm.GetValue() - 共13处

- **ComputeAlpha()**: 4处 (Line 259, 267, 277, 279)
- **ComputeBeta()**: 4处 (Line 308, 316, 326, 328)
- **ComputeGrad()**: 5处 (Line 386, 387, 393, 398, 403)

#### alphaGm.GetValue() - 共6处

- **ComputeAlpha()**: 5处 (Line 260, 268, 280, 281, 288)
- **ComputeGrad()**: 1处 (Line 377)

#### alphaGm.SetValue() - 共4处

- **ComputeAlpha()**: 4处 (Line 253, 261, 269, 283)

#### betaGm.GetValue() - 共9处

- **ComputeBeta()**: 4处 (Line 309, 317, 329, 330)
- **ComputeGrad()**: 5处 (Line 378, 388, 393, 399, 404)

#### betaGm.SetValue() - 共4处

- **ComputeBeta()**: 4处 (Line 302, 310, 318, 332)

#### lossGm.GetValue() - 共1处

- **ComputeGrad()**: 1处 (Line 402)

#### lossGm.SetValue() - 共1处

- **ComputeAlpha()**: 1处 (Line 289)

### 1.2 总计统计

- **读取操作 (GetValue)**: 约58处
- **写入操作 (SetValue)**: 约9处
- **总计**: 约67处直接GM访存

## 二、访存规律分析

### 2.1 访存模式分类

#### 模式1: 长度信息重复读取

**问题**: `logitLengthsGm` 和 `targetLengthsGm` 在循环中被重复读取

- 在 `GetPosOffset()` 中，每次调用都要遍历所有前面的sample来累加offset
- 在 `ComputeAlpha()`, `ComputeBeta()`, `ComputeGrad()` 中，每个sample都要读取一次T和U
- 在 `ComputeGrad()` 的循环中，每次跨sample都要重新读取T和U

**影响**: 

- 访问延迟高（GM访存延迟远高于L1缓存）
- 重复读取相同数据

#### 模式2: 随机访问logProbGm

**问题**: `logProbGm.GetValue()` 通过复杂offset计算访问，访问模式不连续

- 通过 `GetPosOffset()` 计算offset，然后加上label或blankIdx
- 访问模式: `offset + label` 或 `offset + blankIdx_`

**影响**:

- 缓存命中率低
- 无法利用向量化访存

#### 模式3: 顺序访问alpha/beta但间隔大

**问题**: `alphaGm` 和 `betaGm` 的访问虽然相对顺序，但每次只访问一个元素

- 在动态规划循环中，每次只读取/写入一个float值
- 访问间隔 = `vocabSize_` (通常很大，如1000+)

**影响**:

- 内存带宽利用率低
- 每次访存只传输4字节，效率极低

#### 模式4: 单元素访存

**问题**: 所有GM访存都是单元素访问（GetValue/SetValue）

- 没有批量访存
- 没有利用向量化指令

**影响**:

- 访存开销大（每次访存都有固定开销）
- 无法利用DMA批量传输

### 2.2 热点访存区域

1. **ComputeAlpha()**: 约20次GM访存/position
2. **ComputeBeta()**: 约20次GM访存/position  
3. **ComputeGrad()**: 约15次GM访存/position
4. **GetPosOffset()**: 在循环中被频繁调用，每次都要读取多个长度信息

## 三、优化方案

### 方案1: 预加载长度信息到UB (Unified Buffer)

**优化点**: 将 `logitLengthsGm` 和 `targetLengthsGm` 批量加载到UB

```cpp
// 在Init或Process开始时
LocalTensor<int32_t> logitLengthsUb = tempBuf1.Get<int32_t>(batchSize_);
LocalTensor<int32_t> targetLengthsUb = tempBuf2.Get<int32_t>(batchSize_);

// 批量加载
AscendC::DataCopy(logitLengthsUb, logitLengthsGm, batchSize_);
AscendC::DataCopy(targetLengthsUb, targetLengthsGm, batchSize_);

// 后续使用UB中的数据
int32_t T = logitLengthsUb.GetValue(sample);
int32_t U = targetLengthsUb.GetValue(sample) + 1;
```

**收益**: 

- 减少约14次GM访存（7+7）
- 访问延迟从GM降低到UB（约10-100倍提升）

### 方案2: 预计算并缓存offset信息

**优化点**: 避免在 `GetPosOffset()` 中重复计算和访存

```cpp
// 在Init中预计算每个sample的起始offset
LocalTensor<int64_t> sampleOffsetsUb = tempBuf3.Get<int64_t>(batchSize_);
for (int32_t s = 0; s < batchSize_; ++s) {
    int64_t offset = 0;
    for (int32_t prev = 0; prev < s; ++prev) {
        int32_t Ts = logitLengthsUb.GetValue(prev);
        int32_t Us = targetLengthsUb.GetValue(prev) + 1;
        offset += Ts * Us;
    }
    sampleOffsetsUb.SetValue(s, offset);
}

// 简化GetPosOffset
int64_t GetPosOffset(int32_t sampleIdx, int32_t t, int32_t u) {
    int32_t U = targetLengthsUb.GetValue(sampleIdx) + 1;
    int64_t baseOffset = sampleOffsetsUb.GetValue(sampleIdx);
    return (baseOffset + t * U + u) * vocabSize_;
}
```

**收益**:

- 减少GetPosOffset中的重复访存
- 简化offset计算逻辑

### 方案3: 批量加载logProb数据

**优化点**: 在ComputeAlpha/Beta/Grad中，批量加载需要的logProb数据

```cpp
// 对于每个position，批量加载整个vocabSize_的logProb
LocalTensor<float> logProbVec = tempBuf1.Get<float>(vocabSize_);
int64_t offset = GetPosOffset(sample, t, u);
AscendC::DataCopy(logProbVec, logProbGm[offset], vocabSize_);

// 后续从UB中读取
float logPLabel = logProbVec.GetValue(label);
float logPBlank = logProbVec.GetValue(blankIdx_);
```

**收益**:

- 将多次单元素GM访存合并为一次批量DMA传输
- 提高缓存命中率

### 方案4: 批量读写alpha/beta

**优化点**: 使用DataCopy批量传输alpha/beta数据

**挑战**: alpha/beta的访问模式是动态规划的，不是完全顺序的

**部分优化**: 对于边界情况（u=0或t=0的行/列），可以批量处理

```cpp
// 对于第一行（t=0），可以批量计算
LocalTensor<float> alphaRow = tempBuf1.Get<float>(U);
for (int32_t u = 0; u < U; ++u) {
    // 计算alpha[0][u]
}
// 批量写回
AscendC::DataCopy(alphaGm[offset00 / vocabSize_], alphaRow, U);
```

### 方案5: 合并访存操作

**优化点**: 将相邻的读取操作合并

```cpp
// 优化前: 两次单独访存
float logPBlank = logProbGm.GetValue(offsetFromT + blankIdx_);
float logPLabel = logProbGm.GetValue(offsetFromU + label);

// 优化后: 如果offsetFromT和offsetFromU在同一块，批量加载
// 或者使用向量化指令同时读取多个元素
```

### 方案6: 使用L1缓存优化

**优化点**: 利用AscendC的L1缓存机制

- 对于重复访问的数据，确保数据在L1缓存中
- 调整访问顺序以提高缓存命中率

## 四、优化优先级建议

### 高优先级（立即实施）

1. **方案1**: 预加载长度信息到UB
   
   - 实现简单
   - 收益明显（减少14次GM访存）
   - 风险低

2. **方案3**: 批量加载logProb数据  
   
   - 收益最大（减少13次单元素访存）
   - 实现相对简单

### 中优先级（后续优化）

3. **方案2**: 预计算offset信息
   
   - 需要重构GetPosOffset逻辑
   - 收益中等

4. **方案4**: 批量处理alpha/beta边界情况
   
   - 需要仔细分析访问模式
   - 收益中等

### 低优先级（长期优化）

5. **方案5**: 合并访存操作
   
   - 需要复杂的依赖分析
   - 收益较小

6. **方案6**: L1缓存优化
   
   - 需要硬件特性支持
   - 收益不确定

## 五、预期性能提升

- **方案1 +$ $方案3**: 预计减少约27次GM访存/position，性能提升约20-30%
- **全部方案**: 预计减少约40-50次GM访存/position，性能提升约40-60%

## 六、实施注意事项

1. **UB空间限制**: 需要确保tempBuf有足够空间存储预加载数据
2. **数据一致性**: 确保预加载的数据在使用期间不被修改
3. **边界条件**: 注意处理batchSize_为0或1的特殊情况
4. **测试验证**: 每个优化方案都需要完整的测试验证
