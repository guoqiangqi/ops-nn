# ApplyTopKTopPWithSorted 算子设计文档

## 1. 需求背景

### 1.1 交付场景

| 维度 | 内容 |
|------|------|
| 芯片形态 | Atlas 推理系列产品（Ascend 310P / DAV_2002） |
| 数据类型 | FLOAT32、FLOAT16（310P 无 BF16 硬件，不注册 BF16 binary） |
| 功能范围 | top-k + top-p 采样过滤（combined / top-k only / top-p only 三种模式） |
| 交付件 | 算子包（op_host + op_kernel + config），通过 aclnnApplyTopKTopP 接口调用 |

### 1.2 交付范围

- 算子包：`index/apply_top_k_top_p_with_sorted/`
- 接口：`aclnnApplyTopKTopP`（与 CANN 内置同名，通过 vendor 注册表优先级覆盖）
- 平台支持：在已有 910B / 910_93 / 950 基础上新增 310P

### 1.3 交付标准

| 标准 | 要求 |
|------|------|
| 精度 | 对称差 ≤ 1（每 batch 保留集合与标杆差异不超过 1 个元素）；共同保留位置相对误差 max ≤ 5、avg ≤ 1.5、rms ≤ 1.5 |
| 性能 | 不劣于其他平台同算子 |
| 功能 | 支持 combined（p+k）、top-k only（仅 k）、top-p only（仅 p）三种模式 |

## 2. 功能介绍

### 2.1 算子功能

对排序后的 logits 进行 top-k 和 top-p 采样过滤，将不符合阈值的位置置为 -inf。

### 2.2 输入输出

| 参数 | 输入/输出 | 数据类型 | shape | 说明 |
|------|----------|---------|-------|------|
| sorted_value | 输入 | FLOAT32 / FLOAT16 | [batch, vocab] | 升序排序后的 logits |
| sorted_indices | 输入 | INT32 | [batch, vocab] | 排序索引 |
| p | 输入（可选） | FLOAT32 / FLOAT16 | [batch] | top-p 阈值，值域 [0, 1] |
| k | 输入（可选） | INT32 | [batch] | top-k 阈值，值域 [1, vocab] |
| out | 输出 | FLOAT32 / FLOAT16 | [batch, vocab] | 过滤后的 logits |

约束：p 和 k 不能同时为空；p 的 dtype 须与 sorted_value 一致。

### 2.3 计算逻辑

```
1. top-k 过滤：
   kthValue = sortedValue[b][vocab - k[b]]
   sortedValue[b][v] = -inf, if sortedValue[b][v] < kthValue

2. softmax + cumsum：
   probs = softmax(sortedValue, dim=-1)    // fp32 计算
   cumsum = cumsum(probs, dim=-1)

3. top-p 过滤：
   sortedValue[b][v] = -inf, if cumsum[b][v] <= 1 - p[b]
   sortedValue[b][-1] 保留（至少保留 1 个元素）

4. scatter 还原：
   out[b][sortedIndices[b][v]] = sortedValue[b][v]
```

### 2.4 已知约束

- sorted_value 和 sorted_indices 必须是预先排序的（由 aclnn 层的 Sort 完成）
- vocab ≤ 1024 时走 group-of-8 模式（Mode C）；1024 < vocab ≤ 8192 走整行 UB 模式（Mode A）；vocab > 8192 走 GM scatter 模式（Mode B）
- k ≤ 1024（K_VALUE_MAX）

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

GPU/CPU 参考实现的计算顺序：sort → top-k mask → softmax → cumsum → top-p mask → scatter。

NPU 实现保持与 GPU 一致的计算顺序，差异仅在于：
- sort 由 aclnn 层的 `l0op::Sort` 完成，不在 kernel 内
- softmax / cumsum 在 UB 内分 chunk 计算，chunk 间用 carry 链接（`Adds(cumSumRes, cumSumRes, cumsumData, ...)`）

### 3.3 数据并行策略

- 按 batch 维度切分，每个 core 处理 `batchPerCore_` 个 batch
- 每个 batch 独立处理，无跨 core 数据依赖
- top-p only 模式（tilingKey=2）在 310P 上复用 combined kernel + `SetMode(2)`，不使用独立 top-p kernel（避免 v-split 跨 core softMaxGm 竞争）

## 4. IR 与接口描述

### 4.1 IR 定义

算子名：`ApplyTopKTopPWithSorted`

```cpp
// op_def
Input("sorted_value")   .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)
Input("sorted_indices") .DataType({DT_INT32})                      .Format(ND)
Input("p")              .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)  .Optional()
Input("k")              .DataType({DT_INT32})                      .Format(ND)  .Optional()
Output("out")           .DataType({DT_FLOAT, DT_FLOAT16, DT_BF16})  .Format(ND)
```

310P binary config 只注册 fp32 + fp16（不注册 bf16）。

### 4.2 aclnn 接口

```cpp
// 两段式接口
aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(
    const aclTensor* logits, const aclTensor* p, const aclTensor* k,
    aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnApplyTopKTopP(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

aclnn 层执行流程：`Contiguous(logits) → Sort → ApplyTopKTopPWithSorted → ViewCopy(out)`

命名风格：与 CANN 内置 `aclnnApplyTopKTopP` 完全一致，通过 vendor 注册表优先级覆盖内置实现。

## 5. API 方案设计 & 算子实现方案

### 5.1 整体架构

```
用户调用
  └─ torch_npu.npu_top_k_top_p(logits, p, k)        # op-plugin 层
       └─ EXEC_NPU_CMD(aclnnApplyTopKTopP, ...)      # aclnn 两段式
            └─ Contiguous → Sort → ApplyTopKTopPWithSorted → ViewCopy
                                         └─ 自定义 kernel（arch20）
```

### 5.2 310P 平台适配方案

| 适配项 | 方案 | 说明 |
|--------|------|------|
| DataCopyPad 禁用 | `DataCopy` + `AlignUp` 替代 | GM→UB 可能 over-read，消费者用非对齐长度处理 |
| SetValue 到 GM 不落盘 | `SToMTE3Sync` / `MTE3ToSSync` 管线同步 | 每次 SetValue 前后包裹 |
| 无 BF16 硬件 | `#define bfloat16_t int16_t` | binary config 不注册 bf16，实际不编译 bf16 路径 |
| top-p only 跨 core 竞争 | `SetMode(2)` 复用 combined kernel | 旁路 top-k（kthValue=-1e30），避免独立 top-p kernel 的 v-split 问题 |

### 5.3 Kernel 实例化

```cpp
#if __CCE_AICORE__ == 200
    // 310P: arch20 kernel
    #include "arch20/apply_top_k_top_p_with_sorted.h"
    // tilingKey=0,1: combined / top-k → ApplyTopKTopPWithSorted
    // tilingKey=2: top-p only → ApplyTopKTopPWithSorted + SetMode(2)
#else
    // 其他平台: 原始 kernel
    // tilingKey=2: 独立 ApplyTopPWithSorted kernel
#endif
```

### 5.4 Tiling 策略

```
dataNumInit_    = min(vocab, 1024)          // 尾部块大小
ubFactorElement_ = min(vocab, 1024)         // UB 分块大小
ubFactorElementAligned_ = CeilAlign(ubFactorElement_, dataPerBlock)
workspace = 16MB + batchSize * BLOCK_BYTES * 2
```

core 分配：`batchPerCore_ = batchSize / coreNum`，`tailBatch_ = batchSize % coreNum`

### 5.5 管线同步

scatter 阶段每次 `SetValue` 到 GM 前后需管线同步：

```cpp
scatterTensor.SetValue(0, ...);           // UB 写（S 管线）
SToMTE3Sync();                            // S → MTE3 同步
mGmOut_[baseGmIdx_ + gmIndex].SetValue(0, ...);  // GM 写（S 管线）
MTE3ToSSync();                            // MTE3 → S 同步
```

原因：`DataCopy`（MTE3 管线）写 32B 整块到 GM（填 -inf），`SetValue`（S 管线）写单个元素到 GM（scatter），两者写同一 cache line 需显式同步，否则 MTE3 cache line 回写会覆盖 S 管线的写。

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

### 7.1 CANN Sort 大 batch 崩溃（不可解）

| 项 | 内容 |
|----|------|
| 现象 | batch ≥ 65534 时 `aclnnApplyTopKTopP` 内部 `l0op::Sort` 崩溃，错误 `DDR address out of range`，fault kernel 为 `ScatterElementsV2` |
| 根因 | CANN Sort 内部 GE 框架动态分解时，ScatterElementsV2 kernel 对大 batch 产生越界地址访问。ScatterElementsV2 是 GE 运行时动态插入的子 kernel，不在 Sort 源码中，无法静态定位调用点 |
| 结论 | CANN 内置 Sort 的限制，非本算子问题。测试用例需限制 batch 上限（建议 ≤ 32768） |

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

### 8.1 aclnn 接口兼容

算子名 `aclnnApplyTopKTopP` 与 CANN 内置同名。通过 vendor 注册表优先级覆盖：

```
op-plugin → libopapi.so (内置 stub) → 算子注册表查询
  → opp/built-in (内置实现)
  → opp/vendors/customize_nn (本实现，优先级更高) ← 选中
```

- op-plugin 无需修改（`EXEC_NPU_CMD(aclnnApplyTopKTopP, ...)` 自动走 vendor 实现）
- 内置 stub 无芯片预检，芯片支持由注册表决定
- 对其他平台（910B 等）无影响（vendor 包只注册 310P config）

### 8.2 算子包兼容

- def.cpp 新增 `AddConfig("ascend310p", aicore_config)`，不影响其他平台配置
- binary config 只注册 fp32 + fp16，不注册 bf16（310P 无 bf16 硬件）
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
| k | [1, min(vocab, 1024)] |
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
| op-plugin (PyTorch) | ATK `npu` backend，调 `torch_npu.npu_top_k_top_p` |
| C++ example | `./test_aclnn_apply_top_k_top_p <vocabSize> [batchSize] [mode]` |
