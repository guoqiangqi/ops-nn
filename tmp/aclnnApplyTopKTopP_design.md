# aclnnApplyTopKTopP 算子设计文档

## 1. 需求背景

### 1.1 交付场景

| 维度 | 内容 |
|------|------|
| 芯片形态 | 在已有 Atlas A2 训练系列产品/Atlas A2 推理系列产品、Atlas A3 训练系列产品/Atlas A3 推理系列产品、Ascend 950PR/Ascend 950DT 基础上新增 Atlas 推理系列产品（Ascend 310P / DAV_2002） |
| 数据类型 | FLOAT32、FLOAT16（310P 无 BF16 硬件，不注册 BF16 binary） |
| 功能范围 | top-k + top-p 采样过滤（combined / top-k only / top-p only 三种模式） |
| 交付件 | 算子包（aclnn 接口 + op_host + op_kernel + config），通过 `aclnnApplyTopKTopP` 接口调用 |

### 1.2 交付标准

| 标准 | 要求 |
|------|------|
| 精度 | 对称差 ≤ 1（每 batch 保留集合与标杆差异不超过 1 个元素）；共同保留位置相对误差 max ≤ 5、avg ≤ 1.5、rms ≤ 1.5 |
| 性能 | 不劣于其他平台同算子 |
| 功能 | 支持 combined（p+k）、top-k only（仅 k）、top-p only（仅 p）三种模式 |
| 生态对接 | PR 合入后 `aclnnApplyTopKTopP` 即为本实现，opplugin（`torch_npu.npu_top_k_top_p`）直接调用，无需修改 |

## 2. 功能介绍

### 2.1 算子功能

对原始 logits 进行 top-k 和 top-p 采样过滤，将不符合阈值的位置置为 -inf。常用于 LLM 推理中的 logits 采样过滤阶段。

### 2.2 输入输出

| 参数 | 输入/输出 | 数据类型 | shape | 说明 |
|------|----------|---------|-------|------|
| logits | 输入 | FLOAT32 / FLOAT16 | [batch, vocab] | 原始未归一化概率 |
| p | 输入（可选） | FLOAT32 / FLOAT16 | [batch] | top-p 阈值，值域 [0, 1]，dtype 须与 logits 一致 |
| k | 输入（可选） | INT32 | [batch] | top-k 阈值，值域 [1, vocab] |
| out | 输出 | FLOAT32 / FLOAT16 | [batch, vocab] | 过滤后的 logits，shape 与 logits 一致 |

约束：p 和 k 不能同时为空。

### 2.3 计算逻辑

```
1. 排序：
   sortedValue, sortedIndices = sort(logits, dim=-1, descending=false, stable=true)

2. top-k 过滤：
   kthValue = sortedValue[b][vocab - k[b]]
   sortedValue[b][v] = -inf, if sortedValue[b][v] < kthValue

3. softmax + cumsum（fp32 计算）：
   probs = softmax(sortedValue, dim=-1)
   cumsum = cumsum(probs, dim=-1)

4. top-p 过滤：
   sortedValue[b][v] = -inf, if cumsum[b][v] <= 1 - p[b]
   sortedValue[b][-1] 保留（至少保留 1 个元素）

5. scatter 还原：
   out[b][sortedIndices[b][v]] = sortedValue[b][v]
```

### 2.4 已知约束

- batch 上限 32768（受 CANN Sort 内部 ScatterElementsV2 大 batch 崩溃限制，详见 7.1）
- vocab 上限约 126000（受 HBM 总内存限制）
- k 值域 [1, vocab]（不能超过词表大小）
- 310P 不支持 BF16（无硬件，binary config 不注册）

## 3. GPU 源码分析

### 3.1 参考实现

PyTorch CPU 参考实现（作为标杆）：

```python
def top_k_top_p(logits, p, k):
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)

    # top-k
    kth_idx = logits_sort.size(1) - k.to(torch.long)
    kth_value = logits_sort.gather(1, kth_idx.unsqueeze(1))
    logits_sort.masked_fill_(logits_sort < kth_value, -float("inf"))

    # top-p
    probs = logits_sort.to(torch.float32).softmax(dim=-1)
    cumsum = probs.cumsum(dim=-1)
    mask = cumsum <= 1 - p.unsqueeze(1)
    mask[:, -1] = False
    logits_sort.masked_fill_(mask, -float("inf"))

    # scatter back
    return torch.empty_like(logits_sort).scatter_(1, logits_idx, logits_sort)
```

### 3.2 计算顺序

NPU 实现保持与 GPU/CPU 参考一致的计算顺序：sort → top-k mask → softmax → cumsum → top-p mask → scatter。

差异仅在于：
- sort 由 aclnn 层的 `l0op::Sort` 完成（CANN 内置算子），不在自定义 kernel 内
- softmax / cumsum 在 kernel 内分 chunk 在 UB 上计算，chunk 间用 carry 链接

### 3.3 数据并行策略

- 按 batch 维度切分，每个 core 处理 `batchPerCore_` 个 batch
- 每个 batch 独立处理，无跨 core 数据依赖
- 310P 上 top-p only 模式复用 combined kernel（`SetMode(2)`），不使用独立 top-p kernel（避免 v-split 跨 core softMaxGm 竞争）

## 4. IR 与接口描述

### 4.1 aclnn 接口定义

```cpp
// 第一段：计算 workspace 大小，构建 executor
aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(
    const aclTensor* logits,
    const aclTensor* p,
    const aclTensor* k,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

// 第二段：执行计算
aclnnStatus aclnnApplyTopKTopP(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

### 4.2 aclnn 层执行流程

```
aclnnApplyTopKTopPGetWorkspaceSize:
  1. CheckParams(logits, p, k, out)        // dtype/shape/format 校验
  2. Contiguous(logits)                     // 保证连续
  3. Sort(logits, dim=-1, descending=false) // CANN 内置排序
  4. ApplyTopKTopPWithSorted(sortedValue, sortedIndices, p, k)  // 自定义算子
  5. ViewCopy(res, out)                     // 结果拷贝到输出

aclnnApplyTopKTopP:
  CommonOpExecutorRun(workspace, workspaceSize, executor, stream)  // 框架执行
```

### 4.3 内部算子 IR（ApplyTopKTopPWithSorted）

算子名：`ApplyTopKTopPWithSorted`

```cpp
Input("sorted_value")   .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)
Input("sorted_indices") .DataType({DT_INT32})                      .Format(ND)
Input("p")              .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)  .Optional()
Input("k")              .DataType({DT_INT32})                      .Format(ND)  .Optional()
Output("out")           .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)
```

310P binary config 只注册 fp32 + fp16。

### 4.4 命名策略

`aclnnApplyTopKTopP` 为本实现的接口名，PR 合入后即为 CANN 官方实现。opplugin 通过 `EXEC_NPU_CMD(aclnnApplyTopKTopP, ...)` 直接调用，无需任何适配。

- opplugin 无需修改
- 新增 310P 支持，不影响其他平台（条件编译隔离）

## 5. API 方案设计 & 算子实现方案

### 5.1 整体架构

```
用户调用
  └─ torch_npu.npu_top_k_top_p(logits, p, k)        # opplugin 层（无需修改）
       └─ aclnnApplyTopKTopP (两段式)                # aclnn 接口层
            └─ Contiguous → Sort → ApplyTopKTopPWithSorted → ViewCopy
                                          │
                                          ├─ 310P: arch20 kernel（条件编译 __CCE_AICORE__ == 200）
                                          └─ 其他平台: 原始 kernel
```

### 5.2 310P 平台适配方案

| 适配项 | 方案 | 说明 |
|--------|------|------|
| DataCopyPad 禁用 | `DataCopy` + `AlignUp` 替代 | GM→UB 可能 over-read，消费者用非对齐原始长度处理，不参与计算 |
| SetValue 到 GM 不落盘 | `SToMTE3Sync` / `MTE3ToSSync` 管线同步 | scatter 阶段每次 SetValue 前后包裹，防止 MTE3 cache line 回写覆盖 S 管线写 |
| 无 BF16 硬件 | `#define bfloat16_t int16_t` + binary config 不注册 bf16 | bf16 路径不编译，实际不触发 |
| top-p only 跨 core 竞争 | `SetMode(2)` 复用 combined kernel | kthValue=-1e30 旁路 top-k，避免独立 top-p kernel 的 v-split 问题 |
| group 批量输出 DataCopy 对齐 | `GROUP_SIZE = BLOCK_BYTES / sizeof(outputT)` | fp32=8、fp16=16，确保 `GROUP_SIZE * vocab` 是 32B 整数倍，避免 DataCopy 截断丢数据 |
| batch 间 sortedValueLocal 数据竞争 | `SToMTE2Sync()` | batch b 的 scatter（S 管线读 sortedValueLocal）与 batch b+1 的 DataCopy（MTE2 管线写 sortedValueLocal）需同步，否则读到下一 batch 的数据导致错误过滤 |
| tiling outTensorBytes 计算偏差 | `outTensorBytes = BLOCK_BYTES * dataNumInit_` | 匹配 kernel 实际分配 `InitBuffer(outQueue, BLOCK_BYTES * dataNumInit_)`，旧值 `ubFactorElementAligned_ * inputDataTypeByte` 低估，导致 calUbSize_ 过大、calBuf 越界 UB |

### 5.3 Kernel 实例化

```cpp
#if __CCE_AICORE__ == 200
    // 310P: arch20 kernel
    // tilingKey=0: combined (top-k + top-p) → Process()
    // tilingKey=1: top-k only → ProcessTopK()
    // tilingKey=2: top-p only → SetMode(2) + Process()  ← 复用 combined kernel
    #include "arch20/apply_top_k_top_p_with_sorted.h"
#else
    // 其他平台: 原始 kernel
    // tilingKey=2: 独立 ApplyTopPWithSorted kernel
    #include "apply_top_k_top_p_with_sorted.h"
    #include "apply_top_p_with_sorted.h"
#endif
```

### 5.4 Tiling 策略

```
dataNumInit_           = min(vocab, 1024)                      // 尾部块大小
ubFactorElement_       = min(vocab, 1024)                      // UB 分块大小
ubFactorElementAligned_ = CeilAlign(ubFactorElement_, dataPerBlock)
GROUP_SIZE             = BLOCK_BYTES / sizeof(outputT)          // group 批量输出个数（fp32=8, fp16=16）
batchPerCore_          = batchSize / coreNum
tailBatch_             = batchSize % coreNum
outTensorBytes         = BLOCK_BYTES * dataNumInit_             // 匹配 kernel 实际分配
workspace              = 16MB + batchSize * BLOCK_BYTES * 2     // arch20 kernel 需存 mGmCumsumGTIndex + mGmRemVals
```

### 5.5 管线同步

group 路径（vocab ≤ 1024）中 scatter 写 outTensor（UB），不直接写 GM。同步需求是 UB 的读写依赖：

```cpp
// group 路径同步链：
Duplicate(outTensor, -inf, ...);   // V 管线写 UB（填 -inf）
VToSSync();                        // V→S：确保 -inf 填充完成后再 scatter
for (b = 0; b < GROUP_SIZE; b++) {
    scatter → outTensor.SetValue() // S 管线写 UB
    SToMTE2Sync();                 // S→MTE2：确保 scatter 读完 sortedValueLocal，下一 batch 的 DataCopy 才能覆盖
}
SToMTE3Sync();                     // S→MTE3：确保 scatter 写完 outTensor，DataCopy 才能读 outTensor 拷贝到 GM
DataCopy(mGmOut_, outTensor, ...); // MTE3 读 UB → 写 GM
MTE3ToVSync();                     // MTE3→V：确保 DataCopy 完成，下一 group 的 Duplicate 才能覆盖 outTensor
```

大 vocab scatter 路径（vocab > 8192）中 scatter 直接写 GM，但**不需要逐个 SetValue 前后同步**：

```cpp
// 路径 3 实际同步链：
FillNegInf(all batches);     // DataCopy (MTE3) 写 -inf 到 GM
SyncAll();                   // 全局同步，确保 -inf 全部落盘 GM
for (phase = 0; phase < 2; phase++) {
    for (b ...) {
        if ((batchIdx & 1) == phase) {
            InitProcess(batchIdx);     // 读 GM 数据，计算 cumsum
            ProcessRemain(batchIdx);   // scatter: mGmOut_.SetValue() 逐个写 GM（S 管线，无逐个 sync）
            DataCacheCleanAndInvalid(mGmOut_);  // 整批 scatter 完成后一次性 flush S 管线 cache
        }
    }
    SyncAll();                // 奇偶分相同步
}
```

不需要逐个 SetValue 同步的原因：
1. **SetValue 之间无冲突**：同一 batch 内每个 SetValue 写不同 gmIndex，S 管线内有序执行
2. **FillNegInf 与 scatter 之间有 SyncAll**：保证 MTE3 的 -inf 全部落盘 GM，S 管线的 SetValue 不会和 MTE3 冲突
3. **DataCacheCleanAndInvalid 批量 flush**：整个 batch scatter 完成后一次 flush，比逐个 sync 高效

奇偶分相（phase 0 = 偶数 batch，phase 1 = 奇数 batch）防止相邻 batch 的 SetValue 同时写相邻 GM cache line 造成跨 core 竞争。

### 5.6 GM→UB DataCopy consumer contract

310P 禁用 DataCopyPad，GM→UB 用 `DataCopy` + `AlignUp(elem, BLOCK_BYTES/sizeof(T))`。当 elem 非 32B 对齐时会 over-read 尾部到 UB。消费者必须用非对齐的原始长度（`dataNumInit_` / `tailUbFactorElement_`）进行后续向量操作，不能用具对齐的拷贝长度。当前所有调用点均遵守此约定。

## 6. 标杆脚本

使用 PyTorch CPU 参考实现作为标杆，见 3.1 节。

标杆特点：
- `sort` 使用 `stable=True` 保证稳定排序
- softmax / cumsum 在 fp32 下计算（即使输入是 fp16）
- 输出 -inf（不是 sentinel 值如 -65504）

ATK 测试框架使用自定义精度比对（`symmetric_diff_benchmark`）：
- cond1：每 batch 保留集合（非 -inf 位置）对称差 ≤ 1
- cond2：共同保留位置相对误差 max ≤ 5、avg ≤ 1.5、rms ≤ 1.5

## 7. 已知问题

### 7.1 CANN Sort 大 batch 崩溃（不可解，需规避）

| 项 | 内容 |
|----|------|
| 现象 | batch ≥ 65534 时 aclnnApplyTopKTopP 内部 `l0op::Sort` 崩溃，错误 `DDR address out of range`，fault kernel 为 `ScatterElementsV2` |
| 根因 | CANN Sort 内部由 GE 框架动态分解为子 kernel（含 ScatterElementsV2），大 batch 时 ScatterElementsV2 产生越界地址访问。ScatterElementsV2 是运行时动态插入，不在 Sort 源码中，无法静态定位调用点 |
| 结论 | CANN 内置 Sort 的限制，非本算子问题。测试用例限制 batch ≤ 32768 规避 |

### 7.2 Cumsum 分块精度边界（可接受）

| 项 | 内容 |
|----|------|
| 现象 | 大 vocab（> 8192）时，个别用例每 batch 有 1 个元素的保留/过滤翻转 |
| 根因 | kernel 内 cumsum 按 1024 元素分块 + carry 链接，与 PyTorch 全量 cumsum 的 fp32 非结合性导致几 ULP 差异。在 top-p 边界（cumsum ≈ 1-p）处，几 ULP 差异导致 1 个元素翻转 |
| 结论 | 非逻辑 bug，fp32 非结合性的固有特性。通过自定义 acc（对称差 ≤ 1）容忍 |

### 7.3 OOM（vocab 过大）

| 项 | 内容 |
|----|------|
| 现象 | vocab > 126000 时 aclrtMalloc 失败 |
| 根因 | Sort + ApplyTopKTopPWithSorted 需要多份 GM buffer（input + sorted value + sorted indices + output），总内存超过 HBM |
| 结论 | 合理的资源限制，测试用例限制总元素数 |

## 8. 兼容修改

### 8.1 aclnn 接口

PR 合入后 `aclnnApplyTopKTopP` 即为本实现：
- opplugin 无需修改（`EXEC_NPU_CMD(aclnnApplyTopKTopP, ...)` 直接调用）
- aclnn 源码无芯片预检，芯片支持由算子注册表（binary config + tiling）决定
- 新增 310P config，不影响其他平台

### 8.2 算子包兼容

- def.cpp 新增 `AddConfig("ascend310p", aicore_config)`，不影响其他平台配置
- binary config 只注册 fp32 + fp16（310P 无 bf16 硬件）
- arch20 kernel 通过 `#if __CCE_AICORE__ == 200` 条件编译，不影响其他平台

### 8.3 top-p only 模式兼容

310P 上 tilingKey=2 不走独立 `ApplyTopPWithSorted` kernel，改用 combined kernel + `SetMode(2)`：
- `SetMode(2)` 将 kthValue 设为 -1e30，旁路 top-k 过滤
- 避免 310P 上独立 top-p kernel 的 v-split + softMaxGm 跨 core 竞争问题
- 其他平台仍走独立 top-p kernel，不受影响

## 9. 测试验收范围

### 9.1 算子约束

| 约束 | 范围 |
|------|------|
| dtype | fp32, fp16 |
| shape | 2D: [batch, vocab] |
| batch | [1, 32768]（上限受 CANN Sort 限制） |
| vocab | [1, 126000]（上限受 HBM 限制） |
| k | [1, vocab] |
| p | [0, 1] |
| p dtype | 须与 logits 一致 |

### 9.2 测试模式

| tilingKey | 模式 | 触发条件 | 310P 实现路径 |
|-----------|------|---------|--------------|
| 0 | combined (top-k + top-p) | p 和 k 都提供 | combined kernel `Process()` |
| 1 | top-k only | 仅提供 k | combined kernel `ProcessTopK()` |
| 2 | top-p only | 仅提供 p | combined kernel `SetMode(2)` + `Process()` |

### 9.3 精度验收标准

采用自定义对称差比对（`symmetric_diff_benchmark`），不用逐元素严格比对（因 cumsum 分块精度差异）：

- cond1：每 batch 保留集合对称差 ≤ 1（通过）
- cond2：共同保留位置相对误差 max ≤ 5、avg ≤ 1.5、rms ≤ 1.5（通过）
- 两者同时满足 = PASS

### 9.4 测试路径

| 路径 | 说明 |
|------|------|
| aclnn C API 直调 | ATK `pyaclnn` backend，直接调 `aclnnApplyTopKTopP` 两段式 |
| opplugin (PyTorch) | ATK `npu` backend，调 `torch_npu.npu_top_k_top_p`，验证 opplugin → aclnn → kernel 全链路 |
| C++ example | 直接调 `aclnnApplyTopKTopP` 两段式，和 CPU 参考比对 |
| opplugin 脚本 | `test_opplugin_shapes.py`：13 组 shape × 2 dtype × 3 模式 = 78 case |
