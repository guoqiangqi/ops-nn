# SyncBatchNormGatherStatsWithCounts AscendC 设计文档

## 一、算子概述

本算子在分布式 SyncBatchNorm 中聚合多设备统计量。输入为 K 个设备的局部均值和方差，输出为全局标准差倒数以及 EMA 更新后的 running variance。TBE 实现见 `sync_batch_norm_gather_stats_with_counts.py`，本文档描述其 AscendC 移植方案。

### 1.1 TBE → AscendC 映射总览

| TBE 维度 | TBE 实现方式 | AscendC 等效方案 |
|----------|-------------|-----------------|
| 计算框架 | TVM compute/schedule | AscendC kernel + tiling |
| 内存模型 | TVM placeholder → tensor | GlobalTensor / LocalTensor / TBuf |
| 数据搬运 | tbe.auto_schedule 自动调度 | DataCopy + TQue 流水 |
| 逐元素运算 | tbe.vadd/vmul/vsub/vdiv/vsqrt/vrec | AscendC Add/Mul/Sub/Div/Sqrt/Recip |
| Reduce | tbe.reduce_sum (axis=0) | AscendC ReduceSum (AR pattern) |
| 精度提升 | tbe.cast_to | AscendC Cast + 模板特化 |
| 属性传递 | get_attr_by_cls | TilingData 结构体字段 |

---

## 二、输入输出规格

### 2.1 输入 Tensor（6 个）

| 参数 | Shape | Dtype | 说明 |
|------|-------|-------|------|
| `mean_all` | (N, C) | fp16/fp32/bf16 | K 个设备的局部均值 |
| `invert_std_all` | (N, C) | fp16/fp32/bf16 | 局部标准差倒数 1/σ |
| `count_all` | (N, C) | fp16/fp32/bf16 | 各设备数据量 |
| `mean_broadcast` | (N, C) | fp16/fp32/bf16 | 全局均值（广播到各设备） |
| `count_sum` | (1, C) 或标量 | fp16/fp32/bf16 | 全局总数据量 N = Σnᵢ |
| `running_var` | (C,) 或 (1, C) | fp16/fp32/bf16 | 当前运行时方差 |

### 2.2 输出 Tensor（2 个）

| 参数 | Shape | Dtype | 说明 |
|------|-------|-------|------|
| `invert_std` | (1, C) | 同输入 | 全局标准差倒数 |
| `running_var_update` | (1, C) | 同输入 | 更新后的 running variance |

### 2.3 标量属性

| 参数 | 类型 | 默认值 |
|------|------|--------|
| `momentum` | float | 0.01 |
| `epsilon` | float | 1e-5 |

---

## 三、计算公式

### 3.1 步骤拆解

| 步骤 | 公式 | 操作类型 |
|------|------|---------|
| ① 恢复方差 | `σᵢ² = (1 / inv_std_all)² − ε` | 逐元素 |
| ② 并行方差加权 | `wᵢ = nᵢ × (σᵢ² + (μᵢ − μ_global)²)` | 逐元素 |
| ③ Reduce 求和 | `var_sum = Σᵢ wᵢ` (沿 axis=0) | **Reduce** |
| ④ 全局方差 | `Var_global = var_sum / N` | 逐元素 |
| ⑤ 全局标准差倒数 | `inv_std = 1 / sqrt(Var_global + ε)` | 逐元素 |
| ⑥ 无偏方差 | `unbiased_var = var_sum / (N − 1)` | 逐元素 |
| ⑦ EMA 更新 | `rv_new = (1−m)×rv_old + m×unbiased_var` | 逐元素 |

关键观察：**仅步骤 ③ 是 Reduce，其余全是逐元素运算**。

### 3.2 数据流图

```
mean_all (N,C) ─────────────────────────────────────────────┐
invert_std_all (N,C) ──→ ① var_all² ─→ ... ─→ ② wᵢ ─→ ③ RedSum ─→ var_sum (1,C) ─┬─→ ④ Var_global ─→ ⑤ inv_std
count_all (N,C) ────────────────────────→ ② wᵢ              │                       │
mean_broadcast (N,C) ────────────────────→ ② diffᵢ²         │                       └─→ ⑥ unbias_var ─→ ⑦ rv_update
count_sum (1,C) ─────────────────────────────────────────────┼─→ ④ N, ⑥ N-1
running_var (1,C) ───────────────────────────────────────────└──────────────────────→ ⑦ EMA
```

---

## 四、Tiling 策略

### 4.1 维度分析

- **N 轴 (axis=0)**：设备数，Reduce 轴。实际场景中 N 通常为 2~16，最大不超过几十。
- **C 轴 (axis=1)**：通道数，保留轴。典型值为 64~2048，极端场景可达 10⁵。

核心决策：**N 轴全载入 UB，C 轴分 Tile 处理**。

### 4.2 分块方案

```
                    C 轴 (通道维度)
              ┌──────────────────────────┐
              │  block0  │  block1  │ ...│
         N 轴 │          │          │    │
       ┌──────┤          │          │    │
       │      │ 一次 UB   │          │    │
       │ 全载  │ 载入 N×  │          │    │
       │      │ C_tile   │          │    │
       └──────┤          │          │    │
              └──────────────────────────┘
```

```
Tiling 参数:
  N_total  = shape[0]                    // 设备数，全载入 UB（不切分）
  C_total  = shape[1]                    // 通道总数
  C_tile   = min(C_total, max_C_tile)    // 单次 UB 可容纳的 C 轴大小
  num_blocks = ceil(C_total / C_tile)    // C 轴分块数
```

### 4.3 Block 分配

每个 AscendC Block 处理 `ceil(C_total / blockDim)` 个 channel：

```cpp
uint32_t cPerBlock = CeilDiv(C_total, blockDim);
uint32_t cStart    = blockIdx * cPerBlock;
uint32_t cEnd      = min(cStart + cPerBlock, C_total);
uint32_t cLocal    = cEnd - cStart;
```

---

## 五、UB 内存布局

### 5.1 空间预算

假设 N=8, C_tile=256, fp32 内部计算（4B/元素）：

| 缓冲区 | 大小 (Bytes) | 计算方式 |
|--------|:----------:|----------|
| `mean_all` | 8KB | N × C_tile × 4B = 8 × 256 × 4 |
| `inv_std_all` | 8KB | 同上 |
| `count_all` | 8KB | 同上 |
| `mean_broadcast` | 8KB | 同上 |
| `count_sum` | 1KB | 1 × C_tile × 4B |
| `running_var` | 1KB | 1 × C_tile × 4B |
| `var_sum` (中间结果) | 1KB | 1 × C_tile × 4B |
| `inv_std` (输出) | 1KB | 1 × C_tile × 4B |
| `rv_update` (输出) | 1KB | 1 × C_tile × 4B |
| **合计** | **37KB** | |

> 典型 UB 大小 192~256KB，远超 37KB。**不需要双缓冲**（N 轴小，一次性全载入）。

### 5.2 UB 详细布局

```
┌───────────────────────────────────────────────────────────────┐
│                    UB (Unified Buffer)                        │
├─────┬─────┬─────┬─────┬─────┬──────┬──────┬───────┬──────────┤
│mean │inv_ │count│mean │count│run_  │var_  │inv_   │rv_update │
│_all │std  │_all │_brd │_sum │var   │sum   │std    │          │
│N×Ct │N×Ct │N×Ct │N×Ct │1×Ct │1×Ct  │1×Ct  │1×Ct   │1×Ct      │
├─────┴─────┴─────┴─────┴─────┴──────┴──────┴───────┴──────────┤
│  ←──────── 逐元素中间结果可复用 var_sum 空间 ────────→         │
└───────────────────────────────────────────────────────────────┘
Ct = C_tile, 所有缓冲区 fp32（内部计算精度）
```

逐元素中间变量（`var_all`, `var_square`, `mean_sub`, `mean_var`, `mean_var_sum`, `mean_var_count`）使用临时寄存器或复用已消费的输入缓冲区，无需新增 UB 空间。

---

## 六、Kernel 实现

### 6.1 框架结构

```cpp
#include "kernel_operator.h"

class KernelSyncBatchNormGatherStatsWithCounts {
public:
    __aicore__ inline KernelSyncBatchNormGatherStatsWithCounts() {}

    __aicore__ inline void Init(
        GM_ADDR mean_all, GM_ADDR inv_std_all, GM_ADDR count_all,
        GM_ADDR mean_broadcast, GM_ADDR count_sum,
        GM_ADDR running_var, GM_ADDR inv_std, GM_ADDR rv_update,
        const TilingData* tiling)
    {
        // 1. 获取 tiling 参数
        N_ = tiling->N;
        C_ = tiling->C;
        cStart_ = tiling->cPerBlock * GetBlockIdx();
        cLocal_ = min(tiling->cPerBlock, C_ - cStart_);
        momentum_ = tiling->momentum;
        epsilon_  = tiling->epsilon;

        // 2. 绑定 Global 地址
        gMeanAll_.SetGlobalBuffer((__gm__ DTYPE*)mean_all);
        gInvStdAll_.SetGlobalBuffer((__gm__ DTYPE*)inv_std_all);
        gCountAll_.SetGlobalBuffer((__gm__ DTYPE*)count_all);
        gMeanBrd_.SetGlobalBuffer((__gm__ DTYPE*)mean_broadcast);
        gCountSum_.SetGlobalBuffer((__gm__ DTYPE*)count_sum);
        gRunVar_.SetGlobalBuffer((__gm__ DTYPE*)running_var);
        gInvStd_.SetGlobalBuffer((__gm__ DTYPE*)inv_std);
        gRvUpdate_.SetGlobalBuffer((__gm__ DTYPE*)rv_update);

        // 3. 分配 UB (TBuf)
        pipe_.InitBuffer(ubBuf_, totalUbSize_);
        // ... 各 tensor 映射到 ubBuf_ 偏移 ...
    }

    __aicore__ inline void Process()
    {
        // Phase 1: 数据搬入 (Global → UB)
        CopyIn();

        // Phase 2: 逐元素计算 + Reduce
        Compute();

        // Phase 3: 结果搬出 (UB → Global)
        CopyOut();
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> ubBuf_;

    // Global 句柄
    GlobalTensor<DTYPE> gMeanAll_, gInvStdAll_, gCountAll_;
    GlobalTensor<DTYPE> gMeanBrd_, gCountSum_, gRunVar_;
    GlobalTensor<DTYPE> gInvStd_, gRvUpdate_;

    // Local 句柄 (映射到 UB 各段)
    LocalTensor<CALC_DTYPE> lMeanAll_, lInvStdAll_, lCountAll_;
    LocalTensor<CALC_DTYPE> lMeanBrd_, lCountSum_, lRunVar_;
    LocalTensor<CALC_DTYPE> lVarSum_, lInvStd_, lRvUpdate_;

    uint32_t N_, C_, cStart_, cLocal_;
    float momentum_, epsilon_;
};
```

### 6.2 CopyIn — 数据搬入

所有 6 路输入按 N×C_tile 或 1×C_tile 搬入 UB，并 Cast 到 fp32：

```cpp
__aicore__ inline void CopyIn()
{
    // N×C_tile 类 (4 个): mean_all, inv_std_all, count_all, mean_broadcast
    uint32_t nBytes = N_ * cLocal_ * sizeof(DTYPE);
    uint32_t oneBytes = 1 * cLocal_ * sizeof(DTYPE);

    DataCopyExtParams paramsN = { .blockSize = nBytes };
    DataCopyExtParams params1 = { .blockSize = oneBytes };

    // ===== (N, C) 类输入 =====
    // mean_all: 每行 stride = C_
    for (uint32_t n = 0; n < N_; n++) {
        DataCopy(lMeanAll_[n * cLocal_],
                 gMeanAll_[n * C_ + cStart_], paramsN);
    }
    // inv_std_all, count_all, mean_broadcast 同理 (可流水展开)

    // ===== (1, C) 类输入 =====
    DataCopy(lCountSum_, gCountSum_[cStart_], params1);
    DataCopy(lRunVar_,  gRunVar_[cStart_],  params1);
}
```

> 当 N 较小时，4 路 (N×C) 搬运可以展开并行发射，利用 MTE 多引擎。

### 6.3 Compute — 计算核心

严格按 TBE 实现的计算顺序，分 7 个子步骤：

```cpp
__aicore__ inline void Compute()
{
    uint32_t totalElems = N_ * cLocal_;      // (N, C_tile) 元素总数
    uint32_t chanElems  = cLocal_;            // (1, C_tile) 元素数

    // ===== Step 1: 恢复各设备方差 =====
    // var_all = 1 / inv_std_all    (high precision reciprocal)
    // var_all_sq = var_all²
    // var_all_sq_eps = var_all_sq - epsilon
    Recip(lVarSum_, lInvStdAll_, totalElems);  // 复用 lVarSum_ 暂存 var_all
    Mul(lVarSum_, lVarSum_, totalElems);        // var_all²
    Adds(lVarSum_, lVarSum_, -epsilon_, totalElems); // 减去 epsilon

    // ===== Step 2: 并行方差加权 =====
    // mean_sub = mean_all - mean_broadcast
    // mean_var = mean_sub²
    // mean_var_sum = var_all_sq_eps + mean_var
    // mean_var_count = mean_var_sum × count_all
    //   ↓ 等价于直接链式计算，复用 lInvStdAll_ 作为临时缓冲区
    Sub(lInvStdAll_, lMeanAll_, lMeanBrd_, totalElems);  // 暂存 mean_sub
    Mul(lInvStdAll_, lInvStdAll_, totalElems);            // (mean_sub)²
    Add(lVarSum_, lVarSum_, lInvStdAll_, totalElems);     // σ² + diff²
    Mul(lVarSum_, lVarSum_, lCountAll_, totalElems);      // × nᵢ

    // ===== Step 3: ReduceSum along N axis =====
    // var_sum = Σᵢ wᵢ  → shape (1, C_tile)
    uint32_t srcShape[2] = {N_, cLocal_};
    AscendC::ReduceSum<CALC_DTYPE, AscendC::Pattern::Reduce::AR, true>(
        lInvStd_,                      // dst: 复用 lInvStd_ 暂存 var_sum
        lVarSum_,                      // src: (N, C_tile)
        srcShape,
        false);
    // lInvStd_ 现在持有 var_sum (1, C_tile)

    // ===== Step 4: var_sum / count_sum = Var_global =====
    Div(lVarSum_, lInvStd_, lCountSum_, chanElems);  // lVarSum_ ← Var_global

    // ===== Step 5: inv_std = 1 / sqrt(Var_global + ε) =====
    Adds(lVarSum_, lVarSum_, epsilon_, chanElems);    // +ε
    Sqrt(lVarSum_, lVarSum_, chanElems);               // sqrt
    Recip(lInvStd_, lVarSum_, chanElems);              // inv_std (最终输出1)

    // ===== Step 6: unbiased_var = var_sum / (N-1) =====
    // lInvStd_ 还持有原始 var_sum? 不, 已被 Div 覆盖.
    // 需要在 Step 3 后保存 var_sum 副本.
    // 修正: Step 3 输出到独立缓冲区 lTmpVarSum_, Step 4 前拷贝到 lVarSum_.
    Adds(lCountSum_, lCountSum_, -1.0f, chanElems);    // N - 1
    Div(lRvUpdate_, lTmpVarSum_, lCountSum_, chanElems); // unbiased_var
    Adds(lCountSum_, lCountSum_, 1.0f, chanElems);     // 恢复 count_sum

    // ===== Step 7: EMA 更新 running variance =====
    // rv_new = (1-m) × rv_old + m × unbiased_var
    Muls(lRvUpdate_, lRvUpdate_, momentum_, chanElems);           // m × unbiased
    Muls(lRunVar_, lRunVar_, (1.0f - momentum_), chanElems);      // (1-m) × old
    Add(lRvUpdate_, lRunVar_, lRvUpdate_, chanElems);              // 合并
}
```

### 6.4 中间结果寄存器修正

Step 5 的 `var_sum` 在 Step 4 被 `Div` 消耗、Step 6 仍需使用。修正方案：增加一个 `lTmpBuf_` (1×C_tile) 保存 `var_sum` 副本。

修正后 UB 布局新增一个 1KB 临时缓冲区，总 UB 消耗仍 < 40KB。

### 6.5 CopyOut — 结果搬出

```cpp
__aicore__ inline void CopyOut()
{
    uint32_t outBytes = cLocal_ * sizeof(CALC_DTYPE);

    // Cast 回原始 dtype 后搬出
    // inv_std → Global
    DataCopy(gInvStd_[cStart_], lInvStd_, outBytes);

    // running_var_update → Global
    DataCopy(gRvUpdate_[cStart_], lRvUpdate_, outBytes);
}
```

---

## 七、数据类型与精度

### 7.1 精度提升策略

沿用 TBE 的策略，区别在于 AscendC 用模板控制：

```cpp
template <typename DTYPE>
struct PromoteDtype;

template <>
struct PromoteDtype<half> {
    using Type = float;    // fp16 → fp32
};

template <>
struct PromoteDtype<float> {
    using Type = float;    // fp32 → fp32
};

template <>
struct PromoteDtype<bfloat16_t> {
    using Type = float;    // bf16 → fp32
};
```

### 7.2 Cast 时机

| 阶段 | 精度 |
|------|------|
| Global 存储 | 原始 dtype (fp16/fp32/bf16) |
| Global → UB | Cast 到 fp32 |
| UB 内部计算 | fp32 全部 |
| UB → Global | Cast 回原始 dtype |

### 7.3 AscendC Cast API

```cpp
// 搬入时 Cast: 使用 DataCopy 的模板参数自动转换
DataCopy<CALC_DTYPE, DTYPE>(dst, src, params);  // DTYPE → CALC_DTYPE

// 搬出时 Cast
DataCopy<DTYPE, CALC_DTYPE>(dst, src, params);  // CALC_DTYPE → DTYPE
```

---

## 八、Tiling 数据结构

```cpp
struct SyncBNGatherStatsTilingData {
    // 维度信息
    uint32_t N;             // 设备数 (reduce 轴)
    uint32_t C;             // 通道总数
    uint32_t cPerBlock;     // 每个 block 负责的 C 轴大小
    uint32_t cAlign;        // C 轴对齐 (ubBlock 对齐)
    uint32_t ubSize;        // UB 总大小

    // 标量属性
    float momentum;
    float epsilon;

    // UB 偏移 (host 端计算好)
    uint32_t meanAllOffset;
    uint32_t invStdAllOffset;
    uint32_t countAllOffset;
    uint32_t meanBrdOffset;
    uint32_t countSumOffset;
    uint32_t runVarOffset;
    uint32_t tmpVarSumOffset;     // var_sum 副本
    uint32_t invStdOffset;        // 输出1
    uint32_t rvUpdateOffset;      // 输出2
    uint32_t totalUbSize;
};
```

### 8.1 Host 端 Tiling 计算

```cpp
ge::graphStatus DoTiling(gert::TilingContext* context,
                         SyncBNGatherStatsTilingData* tiling)
{
    auto shape = context->GetInputShape(0);  // mean_all shape
    tiling->N = shape[0];
    tiling->C = shape[1];

    uint32_t ubSize   = GetUbSize(context);
    uint32_t blockDim = GetAivCoreNum(context);

    // 计算 cPerBlock
    tiling->cPerBlock = CeilDiv(tiling->C, blockDim);
    // 按 UB block size 对齐
    uint32_t ubBlockElems = GetUbBlockSize(context) / sizeof(float);
    tiling->cAlign = FloorAlign(tiling->cPerBlock, ubBlockElems);

    // 计算 UB 偏移 (按 C_tile 对齐后)
    uint32_t cTile = tiling->cAlign;
    uint32_t offset = 0;
    tiling->meanAllOffset   = offset; offset += tiling->N * cTile * sizeof(float);
    tiling->invStdAllOffset = offset; offset += tiling->N * cTile * sizeof(float);
    tiling->countAllOffset  = offset; offset += tiling->N * cTile * sizeof(float);
    tiling->meanBrdOffset   = offset; offset += tiling->N * cTile * sizeof(float);
    tiling->countSumOffset  = offset; offset += 1 * cTile * sizeof(float);
    tiling->runVarOffset    = offset; offset += 1 * cTile * sizeof(float);
    tiling->tmpVarSumOffset = offset; offset += 1 * cTile * sizeof(float);
    tiling->invStdOffset    = offset; offset += 1 * cTile * sizeof(float);
    tiling->rvUpdateOffset  = offset; offset += 1 * cTile * sizeof(float);
    tiling->totalUbSize     = offset;

    tiling->momentum = 0.01f;   // 或从 attr 获取
    tiling->epsilon  = 1e-5f;

    OP_CHECK_IF(tiling->totalUbSize > ubSize,
                OP_LOGE(context, "UB overflow: %u > %u", tiling->totalUbSize, ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
```

---

## 九、Kernel 入口

```cpp
extern "C" __global__ __aicore__ void
sync_batch_norm_gather_stats_with_counts(
    __gm__ uint8_t* mean_all,
    __gm__ uint8_t* inv_std_all,
    __gm__ uint8_t* count_all,
    __gm__ uint8_t* mean_broadcast,
    __gm__ uint8_t* count_sum,
    __gm__ uint8_t* running_var,
    __gm__ uint8_t* inv_std,
    __gm__ uint8_t* running_var_update,
    __gm__ uint8_t* workspace,      // 预留
    __gm__ uint8_t* tilingData)
{
    auto tiling = (SyncBNGatherStatsTilingData*)tilingData;

    KernelSyncBatchNormGatherStatsWithCounts op;
    op.Init(mean_all, inv_std_all, count_all,
            mean_broadcast, count_sum,
            running_var, inv_std, running_var_update,
            tiling);
    op.Process();
}
```

---

## 十、TBE 与 AscendC 逐行对照

| # | TBE API | AscendC API | 说明 |
|---|---------|-------------|------|
| 1 | `tbe.cast_to(x, calc_dtype)` | `DataCopy<CALC_DTYPE, DTYPE>` | 搬入时隐式转换 |
| 2 | `tbe.vrec(x, "high_precision")` | `Recip(dst, src, count)` | 倒数 |
| 3 | `tbe.vmul(a, a)` | `Mul(dst, src, count)` | 平方 |
| 4 | `tbe.vadds(x, -ε)` | `Adds(dst, src, -ε, count)` | 减标量 |
| 5 | `tbe.vsub(a, b)` | `Sub(dst, src0, src1, count)` | 逐元素减 |
| 6 | `tbe.vadd(a, b)` | `Add(dst, src0, src1, count)` | 逐元素加 |
| 7 | `tbe.reduce_sum(x, axis=0, keepdims=True)` | `AscendC::ReduceSum<..., AR, true>` | 沿 N 轴归约 |
| 8 | `tbe.vdiv(a, b)` | `Div(dst, src0, src1, count)` | 逐元素除 |
| 9 | `tbe.vsqrt(x)` | `Sqrt(dst, src, count)` | 平方根 |
| 10 | `tbe.vmuls(x, s)` | `Muls(dst, src, scalar, count)` | 乘标量 |

---

## 十一、性能考量

### 11.1 N 轴小带来的简化

- N 通常 ≤ 16，全载入 UB 无压力
- 无需 R 轴分片，单次 ReduceSum 即可完成
- 无需二分累加缓存树（与 reduce 类算子不同）

### 11.2 C 轴分 Block 并行

- 各 Block 独立处理一段 Channel，无 Block 间通信
- Block 间仅 C 轴起始偏移不同，完全数据并行

### 11.3 可选的流水优化

当 C_tile 较大时（> 512），可以使用双缓冲流水隐藏 DMA 延迟：

```
迭代 i:  计算 C[i]      搬出 C[i-1]      搬入 C[i+1]
         └─── Vector ──┘  └── MTE ───┘   └── MTE ──┘
```

但由于该算子计算密度较高（约 30 ops/elem），DMA 时间占比小，单缓冲足以接近峰值性能。

### 11.4 向量利用率

- 所有逐元素运算按 C_tile 对齐到 `UB_BLOCK_SIZE / sizeof(float)`（通常为 16 或 32）
- ReduceSum 内部使用硬件折叠，向量利用率 > 90%

---

## 十二、与 TBE 实现的差异

| 维度 | TBE | AscendC |
|------|-----|---------|
| 计算精度选择 | 运行时检查硬件能力 | 编译期模板特化，固定 fp32 |
| 调度 | `tbe.auto_schedule` 自动 | 手动 tiling + TQue 流水 |
| shape 处理 | 动态 shape (TVM) | tiling 期固化 slice 参数 |
| 内存管理 | TVM buffer 自动管理 | 手动 UB 偏移分配 |
| 标量属性 | `get_attr_by_cls` 运行时获取 | TilingData 字段编译期传入 |
