# ClippedSwiglu 910d (Ascend 950) 设计文档

## 1. 概述

本文档描述 ClippedSwiglu 算子在 Ascend 950 (910d) 平台上的设计方案。整体设计延续 910b 的架构，在 `interleaved=False`（前后切分）模式下引入二维核间切分策略，提升小 batch 场景的并行度。

## 2. 数学定义

与 910b 一致，无变化。

对输入张量 x（维度为 [a,b,c,d,e,f,g...]），基于 `dim` 参数合轴为 [b, 2n]：

```
b = prod(x.shape[:dim])
2n = prod(x.shape[dim:])
```

根据 `interleaved` 切分 x 为 A、B：

- **interleaved=True（奇偶切分）**：`A = x[:, 0::2]`, `B = x[:, 1::2]`
- **interleaved=False（前后切分）**：`A = x[:, :n]`, `B = x[:, n:]`

变体 SwiGlu 计算：

```
A = clamp(A, max=limit)
B = clamp(B, -limit, limit) + bias
y = A * sigmoid(alpha * A) * B
```

输出 y shape：(b, n)

## 3. 平台差异

| 项目 | 910b | 910d |
|------|------|------|
| SocVersion | ASCEND910B | ASCEND950 (待确认枚举值) |
| AIV Core 数量 | 48 | 56 |
| UB 大小 | 192KB | 248KB |
| 支持 dtype | float32, float16, bf16 | 同 910b |

## 4. 核间切分策略

### 4.1 interleaved=True（奇偶切分）— 不变

与 910b 一致：将 b*n 个 pair 展平为 1D，按 pair 总数在核间均匀切分，核内按 UB 容量循环处理。

```
pairTotal = dim2H * realBatchSize / 2
pairFrontBlock = ceil(pairTotal / allCore)
usedCore = ceil(pairTotal / pairFrontBlock)
```

每个核处理 `pairPreBlock` 个 pair，核内循环 `ceil(pairPreBlock / hUbFactor)` 次。

### 4.2 interleaved=False（前后切分）— 一维展平切分

#### 910b 策略（一维）

```
bCore = min(b, allCore), nCore = 1
沿 b 方向切分，n 方向仅在 UB 内切分
```

#### 910d 策略（一维展平）

将 `b * dimH` 展平为 1D，按 pair 总数在核间均匀切分，`bUbFactor = 1`:

```
totalPairs = b * dimH
pairFrontBlock = ceil(totalPairs / allCore)
usedCore = ceil(totalPairs / pairFrontBlock)
```

**Block 映射（1D → 2D 还原）：**

每个核处理的 pair 索引范围映射回原始 `(batch, h)` 坐标：

```
pairStart = blockIdx * pairFrontBlock
pairEnd = min(pairStart + pairFrontBlock, totalPairs)
pairPreBlock = pairEnd - pairStart

// 一次 loop 处理 hUbFactor 个 pair，跨越 batch 边界时分段处理
bStart = pairStart / dimH
hStart = pairStart % dimH
```

**典型场景分析：**

| 场景 | b | dimH | totalPairs | allCore | pairFrontBlock | usedCore | 说明 |
|------|---|------|-----------|---------|---------------|----------|------|
| 大批量 | 3200 | 128 | 409600 | 56 | 7315 | 56 | 均匀 1D 切分 |
| 中等批量 | 4 | 128 | 512 | 56 | 10 | 52 | 尾核无数据处理 |
| 极小批量 | 1 | 128 | 128 | 56 | 3 | 43 | 充分并行 |
| 极小 H | 1 | 1 | 1 | 56 | 1 | 1 | 数据不足，单核 |

### 4.3 isLongH 的消除

910b 中 `isLongH` 区分 dim2H 是否能放入 UB，决定核内是 batch 级切分还是 H 级切分。910d 中:
- **interleaved=False 无 groupIndex**: 展平为 1D，`bUbFactor = 1`，核内统一 H 级循环
- **groupIndex 存在**: `bUbFactor` 由 `hUbFactor`/`dimH` 关系决定，支持多 batch 合并

不再需要 `isLongH` 分支。

## 5. 数据搬运设计

### 5.1 变量命名

| 变量 | 含义 |
|------|------|
| `bBlockOffset` | 当前核负责的 batch 起始偏移 (bStart) |
| `hBlockOffset` | 当前核负责的 H 方向起始偏移 (nStart) |
| `bi` | batch 组索引, 在外层 while 循环中递增 |
| `hi` | H 方向 loop 索引, 在内层 for 循环中递增 |
| `hBlockFactor` | interleaved=True 时每核分配的 pair 数 (pairFrontBlock) |

### 5.2 interleaved=False — 两次 DataCopyPad

`blockCount = bUbFactor`, `blockLen = hUbFactor * sizeof(T)`, `srcStride = (dimH * 2 - curPairs) * sizeof(T)`。尾块 blockCount/blockLen 递减。

**左半边 (A 部分) GM Offset:**

```
leftGmOffset = (bBlockOffset + bi * bUbFactor) * dimH * 2 + hBlockOffset + hi * hUbFactor
```

**右半边 (B 部分) GM Offset:**

```
rightGmOffset = leftGmOffset + dimH
```

UB Buffer 布局:
- 左半边 → `xLocal[0 .. hUbFactor * bUbFactor - 1]`
- 右半边 → `xLocal[hUbFactor * bUbFactor .. 2 * hUbFactor * bUbFactor - 1]`

CopyIn 流程: AllocTensor → 左半 DataCopyPad → 右半 DataCopyPad → EnQue。

### 5.3 interleaved=True — 一次 DataCopyPad

`blockCount = 1`, `blockLen = hUbFactor * sizeof(T) * 2`。一次搬入 A/B 交替的连续数据:

```
inputGmOffset = (blockIdx * hBlockFactor + hi * hUbFactor) * 2
```

UB Buffer 布局: 全部放入 `xLocal[0 .. 2 * hUbFactor - 1]`。910d 支持 interleaved 指令，ComputeSwiglu VF 内直接通过 interleaved 指令完成 Cast 和奇偶分离，无需额外的 Gather 步骤。

### 5.4 CopyOut

`blockCount = bUbFactor`, `blockLen = hUbFactor * sizeof(T)`, `dstStride = dimH * sizeof(T)`。

```
yGmOffset = (bBlockOffset + bi * bUbFactor) * dimH + hBlockOffset + hi * hUbFactor
```

## 6. TilingData 结构

精简后的 TilingData 只包含 kernel 侧计算必须的参数。原有的 `isLongH`、`isInterleaved`、`isGroup` 等控制标志和 `ubMaxPair` 等中间计算结果不再下发，kernel 侧依据新的 UB 因子自行推导。

```cpp
BEGIN_TILING_DATA_DEF(ClippedSwigluTilingData)
  TILING_DATA_FIELD_DEF(int64_t, realCoreNum);    // kernel 侧实际使用的核数 (usedCore)
  TILING_DATA_FIELD_DEF(int64_t, dimBatchSize);   // 合轴后的 batch 维度 b
  TILING_DATA_FIELD_DEF(int64_t, dimH);           // 合轴后输出 y 的最后一维 n (输入为 2n, 输出为 n)
  TILING_DATA_FIELD_DEF(int64_t, groupNum);       // groupIndex 存在时为其 shape 值, 不存在时为 0
  TILING_DATA_FIELD_DEF(int64_t, hUbFactor);      // H 方向的 UB factor (outYQue 的值)
  TILING_DATA_FIELD_DEF(int64_t, bUbFactor);      // b 方向的 UB factor (每 loop 处理的 batch 数)
  TILING_DATA_FIELD_DEF(float, gluAlpha);         // 属性 alpha 的取值
  TILING_DATA_FIELD_DEF(float, gluLimit);         // 属性 limit 的取值
  TILING_DATA_FIELD_DEF(float, gluBias);          // 属性 bias 的取值
END_TILING_DATA_DEF;
```

### 6.1 字段说明

| 字段 | 说明 |
|------|------|
| `realCoreNum` | kernel 侧参与计算的实际核数, 等于 `bCore * nCore` |
| `dimBatchSize` | 合轴后 batch 方向的维度, 即 `prod(x.shape[:dim])` |
| `dimH` | 输出 y 的最后一维, 即 `n = dim2H / 2` |
| `groupNum` | groupIndex 张量的 shape 值, 无 groupIndex 时为 0 |
| `hUbFactor` | H 方向的 UB 切分因子, 即一个 loop 在 H 方向能处理的元素个数 |
| `bUbFactor` | b 方向的 UB 切分因子, 即一个 loop 能同时处理的 batch 数 |
| `gluAlpha` | SwiGlu 变体的 alpha 参数 (float) |
| `gluLimit` | clamp 门限值 (float) |
| `gluBias` | SwiGlu 变体的 bias 参数 (float) |

### 6.2 UB 切分模型

UB 空间划分为 4 个 Buffer: `inXQue`、`outYQue`、`vectorBuf`、`reduceSumBuf`。

| Buffer | 用途 | 大小 (字节) |
|--------|------|-------------|
| `inXQue` | 输入 x 的双缓冲队列 | `hUbFactor * bUbFactor * 2 * sizeof(T)` |
| `outYQue` | 输出 y 的双缓冲队列 | `hUbFactor * bUbFactor * sizeof(T)` |
| `vectorBuf` | 中间计算 Buffer | `hUbFactor * bUbFactor * sizeof(T)` |
| `reduceSumBuf` | groupIndex 的 ReduceSum Buffer | 无 groupIndex 时 = 0, 有 groupIndex 时 = 32 |

**容量约束** (`DB = 2`):

```
DB * inXQue + DB * outYQue + vectorBuf + reduceSumBuf = allUbSize
```

代入展开:

```
2 * (hUbFactor * bUbFactor * 2 * sizeof(T))
+ 2 * (hUbFactor * bUbFactor * sizeof(T))
+ hUbFactor * bUbFactor * sizeof(T)
+ reduceSumBuf
= allUbSize

=> 7 * hUbFactor * bUbFactor * sizeof(T) + reduceSumBuf = allUbSize
```

### 6.3 hUbFactor 与 bUbFactor 计算规则

定义 `ubFactor = (allUbSize - reduceSumBuf) / (7 * sizeof(T))`。

**默认**: `hUbFactor = ubFactor`, `bUbFactor = 1`。

**小 H 优化** (仅 `interleaved == False`):

当 `dimH < hUbFactor` 时，H 方向用不完 UB，多余空间分配给 b 方向以合并多 batch 处理:

```
hUbFactor = dimH
bUbFactor = ubFactor / hUbFactor
```

**hUbFactor 32 字节对齐**: 计算后需按 32 字节对齐 (`AlignBytes(hUbFactor * sizeof(T)) / sizeof(T)`)。

各场景汇总:

| 条件 | hUbFactor | bUbFactor | 说明 |
|------|-----------|-----------|------|
| `interleaved == True` | `ubFactor` | `1` | 奇偶切分，每次搬入 2*hUbFactor 元素 |
| `interleaved == False` (无 groupIndex) | `ubFactor` | `1` | 展平 1D 切分，单 batch |
| `interleaved == False` (有 groupIndex) 且 `dimH < hUbFactor` | `dimH` | `ubFactor / dimH` | groupIndex 场景小 H，多 batch 合并 |

## 7. TilingKey 变量化设计

参照 `cross_entropy_loss` 的 TPL tiling key 模式。TilingKey 由两个维度组成，编译期展开为 4 个模板分支：

| 维度 | 取值 | 含义 |
|------|------|------|
| `isGroup` | 0 | groupIndex 不存在 |
| | 1 | groupIndex 存在 |
| `isInterleaved` | 0 | interleaved=False (前后切分) |
| | 1 | interleaved=True (奇偶切分) |

**Key 计算**: `tilingKey = (isGroup << 1) | isInterleaved`，取值 0/1/2/3。

**TilingKey 声明** (`op_kernel/arch35/clipped_swiglu_tiling_key.h`):

```cpp
#define CLIPPED_SWIGLU_TPL_KEY_DECL()                                                              \
    ASCENDC_TPL_UINT_DECL(isGroup, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1),                  \
        ASCENDC_TPL_UINT_DECL(isInterleaved, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0, 1)

ASCENDC_TPL_ARGS_DECL(ClippedSwiglu, CLIPPED_SWIGLU_TPL_KEY_DECL());

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(isGroup, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(isInterleaved, ASCENDC_TPL_UI_LIST, 0, 1)));
```

**Host 侧 GetTilingKey**:

```cpp
uint64_t ClippedSwigluTiling::GetTilingKey() const
{
    return (static_cast<uint64_t>(isGroup_) << 1) | static_cast<uint64_t>(isInterleaved_);
}
```

**Kernel 侧** 通过 `ASCENDC_TPL_ARGS_SEL` 在编译期选择对应分支实现。

## 8. Tiling 计算（Host 侧）

### 8.1 核间切分 (DoOpTiling)

**groupIndex 存在时**: kernel 侧需要先对 groupIndex 做 ReduceSum 得到 allB，因此 host 侧下发全部核数:

```cpp
if (isGroup_ == 1) {
    // groupIndex 场景: 全核下发, kernel 侧自行根据 ReduceSum 结果切分
    tilingData_.set_realCoreNum(static_cast<int64_t>(coreNumAll_));
}
```

**interleaved=False 无 groupIndex 时**: 将 `b * dimH` 展平为 1D，均匀分核，`bUbFactor = 1`:

```cpp
else if (isInterleaved_ == 0) {
    int64_t totalPairs = dimBatchSize_ * (dim2H_ / 2);   // b * dimH
    int64_t pairFrontBlock = (totalPairs + coreNumAll_ - 1) / coreNumAll_;
    int64_t usedCore = (totalPairs + pairFrontBlock - 1) / pairFrontBlock;
    tilingData_.set_realCoreNum(usedCore);
}
```

**interleaved=True 无 groupIndex**: 与 910b 一致，pair 切分:

```cpp
else {
    int64_t pairTotal = (dim2H_ / 2) * dimBatchSize_;
    int64_t pairFrontBlock = (pairTotal + coreNumAll_ - 1) / coreNumAll_;
    int64_t usedCore = (pairTotal + pairFrontBlock - 1) / pairFrontBlock;
    tilingData_.set_realCoreNum(usedCore);
}
```

最后下发公共字段:

```cpp
tilingData_.set_dimBatchSize(dimBatchSize_);
tilingData_.set_dimH(dim2H_ / 2);   // 输入 2n, 输出 n
tilingData_.set_groupNum(isGroup_ ? groupNum_ : 0);
```

### 8.2 UB Buffer 计算 (CountMaxPair → CountUbFactor)

Host 侧计算 `hUbFactor` 和 `bUbFactor`, 替代原有的 `ubMaxPair`。910d 无需 `UB_RESERVE`。

```cpp
ge::graphStatus ClippedSwigluTiling::CountUbFactor()
{
    int64_t dtypeSize = (xDtype_ == ge::DT_FLOAT) ? sizeof(float) : sizeof(bfloat16_t);
    int64_t allUbSize = static_cast<int64_t>(ubSize_);
    int64_t reduceSumBuf = isGroup_ ? 32 : 0;

    // ubFactor = (allUbSize - reduceSumBuf) / (7 * sizeof(T))
    int64_t ubFactor = (allUbSize - reduceSumBuf) / (7 * dtypeSize);

    // 默认: hUbFactor = ubFactor, bUbFactor = 1
    hUbFactor_ = ubFactor;
    bUbFactor_ = 1;

    // 32 字节对齐 hUbFactor
    hUbFactor_ = AlignBytes(hUbFactor_ * dtypeSize) / dtypeSize;

    // 小 H 优化: 仅 interleaved=False 且 dimH < hUbFactor 时触发
    if (isInterleaved_ == 0 && dimH_ < hUbFactor_) {
        hUbFactor_ = dimH_;
        // dimH 也需 32 字节对齐
        hUbFactor_ = AlignBytes(hUbFactor_ * dtypeSize) / dtypeSize;
        bUbFactor_ = ubFactor / hUbFactor_;
    }

    tilingData_.set_hUbFactor(hUbFactor_);
    tilingData_.set_bUbFactor(bUbFactor_);
    return ge::GRAPH_SUCCESS;
}
```

其中 `dimH_ = dim2H_ / 2`。

### 8.3 PostTiling — BlockDim 变更

```cpp
// 只启动实际使用的核数
context_->SetBlockDim(realCoreNum);
tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                         context_->GetRawTilingData()->GetCapacity());
```

## 9. Kernel 侧变更

### 9.1 整体计算流程

**groupIndex 存在时** 的完整 Pipeline: **ReduceAllVf → CopyIn → ComputeSwiglu → CopyUb2Ub → CopyOut**。

```
ReduceAllVf:  groupIndex 做 ReduceSum 得到 allB (总 batch 数)
  ↓
CalTiling:    根据 allB 和 realCoreNum 计算核间/核内切分
  ↓
CopyIn:       从 GM 搬运 x 到 UB (inXQue)
  ↓
ComputeSwiglu: Cast + 分离 A/B + SwiGlu 计算 + Cast 回 → 结果写入 vectorBuf
  ↓
CopyUb2Ub:    UB 内部纯拷贝: vectorBuf → outYQue (一条 VF 指令)
  ↓
CopyOut:      从 outYQue 搬运 y 到 GM
```

**groupIndex 不存在时**: 跳过 ReduceAllVf, `allB = dimBatchSize`, 其余相同。

**interleaved=True**: b 方向循环次数固定为 1 (已展平为 1D), 仅 H 方向循环。

910d 支持 interleaved 指令, `ComputeSwiglu` VF 内直接完成:
- Cast xDtype → float
- 奇偶分离 A/B (interleaved=True) 或左右分离 A/B (interleaved=False)
- SwiGlu 计算: clamp → sigmoid → mul
- Cast float → xDtype
- 结果写入 vectorBuf

参考: `swiglu_mx_quant_with_dual_axis` 的 `ComputeSwiglu` 实现模式。

### 9.2 GroupIndex ReduceSum (ReduceAllVf)

参照 `swiglu_mx_quant` 的 `ReduceAllVf` VF 指令实现。当 `groupNum > 0` 时，复用 `inXQue` 存放 groupIndex，无需单独的 groupQueue。`ReduceAllVf` 通过引用参数 `int64_t &allB` 直接返回结果，无需 `SetValue`/`GetValue` 中转:

```cpp
// 1. DataCopy 搬运 groupIndex 到 UB (复用 inXQue)
LocalTensor<int64_t> groupLocal = xQueue_.AllocTensor<int64_t>();
DataCopyPad(groupLocal, groupIndexGm_[0],
    {.blockCount = 1, .blockLen = tl_->groupNum * sizeof(int64_t), .srcStride = 0, .dstStride = 0});
xQueue_.EnQue(groupLocal);
groupLocal = xQueue_.DeQue<int64_t>();

// 2. ReduceAllVf: VF 逐段累加 + ReduceSum 汇总，直接通过引用返回 allB
int64_t allB;
ReduceAllVf(allB);
xQueue_.FreeTensor(groupLocal);

// 3. 同步 V 流水线
event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
SetFlag<HardEvent::V_S>(eventVS);
WaitFlag<HardEvent::V_S>(eventVS);
```

`ReduceAllVf` 核心逻辑:
- 按 VF 寄存器宽度分段搬运 groupIndex 数据
- 逐段累加到 `addReg`
- 对 `addReg` 做 `ReduceSum` 得到标量和
- 处理尾部剩余元素
- 取 `GetValue(0)` 得到最终 sum，赋值给 `allB` 引用参数

**groupIndex 不存在时**: `allB = tl_->dimBatchSize`，跳过以上步骤，`inXQue` 直接用于后续 CopyIn。

### 9.3 CalTilingParam — allB 驱动切分

Kernel 侧先确定总 batch 数 `allB`:
- **groupIndex 存在时**: `allB = ReduceAllVf 结果` (通过引用参数返回)
- **groupIndex 不存在时**: `allB = tl_->dimBatchSize`

然后根据 `allB`、`realCoreNum`、`dimH`、`hUbFactor` 计算切分，只区分 `isInterleaved`，不再区分 `isGroup`。

核间切分策略:
- 优先按 `allB` 分配 batch 方向核数: `bCore = min(allB, realCoreNum)`
- 剩余核数给 H 方向: `hCore = realCoreNum / bCore`
- `usedCoreNum_ = bCore * hCore`

**interleaved=False 路径** (含 groupIndex 和无 groupIndex) — 2D 核间切分:

```cpp
// 2D core split: bCore * hCore
int64_t bCore = (allB < coreNum) ? allB : coreNum;
int64_t hCore = coreNum / bCore;
usedCoreNum_ = bCore * hCore;

int64_t bIdx = blockIdx / hCore;
int64_t hIdx = blockIdx % hCore;

// Batch-level split
int64_t batchFrontBlock = (allB + bCore - 1) / bCore;
batchPreBlock_ = (bIdx < bCore - 1) ? batchFrontBlock : (allB - batchFrontBlock * (bCore - 1));
bBlockOffset_ = bIdx * batchFrontBlock;

// H-level split
int64_t hFrontBlock = (dimH + hCore - 1) / hCore;
int64_t hPreBlock = (hIdx < hCore - 1) ? hFrontBlock : (dimH - hFrontBlock * (hCore - 1));
hBlockOffset_ = hIdx * hFrontBlock;

bLoopTimes_ = ceil(batchPreBlock_ / bUbFactor);
hLoopTimes_ = ceil(hPreBlock / hUbFactor);
pairLastLoop_ = hPreBlock - hUbFactor * (hLoopTimes_ - 1);
pairFrontLoop_ = hUbFactor;
```

**interleaved=True 路径** — `bCore=1`, 所有核分给 H:

```cpp
// bCore=1, all cores for H. b-loop runs 1 time.
usedCoreNum_ = coreNum;
batchPreBlock_ = allB;
bBlockOffset_ = 0;

// 1D pair split across cores
int64_t pairTotal = allB * dimH;
int64_t pairFrontBlock = (pairTotal + coreNum - 1) / coreNum;
int64_t pairPreBlock = (blockIdx < coreNum - 1) ? pairFrontBlock : (pairTotal - pairFrontBlock * (coreNum - 1));
hBlockOffset_ = blockIdx * pairFrontBlock;

bLoopTimes_ = 1;
hLoopTimes_ = ceil(pairPreBlock / hUbFactor);
pairLastLoop_ = pairPreBlock - hUbFactor * (hLoopTimes_ - 1);
pairFrontLoop_ = hUbFactor;
```

### 9.4 Process — 循环控制

统一 2D for 循环结构: 外层 `bi` (b 方向), 内层 `hi` (h 方向)。`ProcessSingleLoop` 已消除，CopyIn/ComputeSwiglu/CopyUb2Ub/CopyOut 直接内联:

```cpp
for (int64_t bi = 0; bi < bLoopTimes_; bi++) {
    int64_t bOffset = bBlockOffset_ + bi * bUbFactor;
    int64_t curBatches = (bi == bLoopTimes_ - 1)
        ? (batchPreBlock_ - bi * bUbFactor) : bUbFactor;
    for (int64_t hi = 0; hi < hLoopTimes_; hi++) {
        int64_t hOffset = hBlockOffset_ + hi * hUbFactor;
        int64_t curPairs = (hi == hLoopTimes_ - 1) ? pairLastLoop_ : pairFrontLoop_;
        CopyIn(bOffset, curBatches, hOffset, curPairs);
        ComputeSwiglu(curPairs);
        CopyUb2Ub(curPairs);
        CopyOut(bOffset, curBatches, hOffset, curPairs);
    }
}
```

- **interleaved=False**: `bLoopTimes_` 由 `batchPreBlock_ / bUbFactor` 计算；`bOffset` 随 `bi * bUbFactor` 递增
- **interleaved=True**: `bLoopTimes_ = 1`, `bOffset = 0`, `curBatches = allB`; `hOffset` 为 1D pair 偏移

### 9.5 CopyIn — 分 interleaved 模式

参考 `swiglu_mx_quant_with_dual_axis` 的 `CopyInSwiglu`。Buffer 布局:
- 左半边 (A): `xLocal[0 .. hUbFactor * bUbFactor - 1]`
- 右半边 (B): `xLocal[hUbFactor * bUbFactor .. 2 * hUbFactor * bUbFactor - 1]`

**interleaved=False (两次 DataCopyPad)**:

`blockCount = curBatches`, `blockLen = curPairs * sizeof(T)`, `srcStride = (dimH * 2 - curPairs) * sizeof(T)`。

```cpp
LocalTensor<inType> xLocal = xQueue_.AllocTensor<inType>();
int64_t halfSize = tl_->hUbFactor * curBatches;
int64_t leftGmOffset = (bBlockOffset + bi * tl_->bUbFactor) * tl_->dimH * 2
                       + hBlockOffset + hi * tl_->hUbFactor;

// 左半边 (A)
DataCopyPad(xLocal, xGm_[leftGmOffset],
    {.blockCount = curBatches, .blockLen = curPairs * sizeof(inType),
     .srcStride = (tl_->dimH * 2 - curPairs) * sizeof(inType), .dstStride = 0});

// 右半边 (B), GM 偏移 = leftGmOffset + dimH, 从 xLocal[halfSize] 开始
DataCopyPad(xLocal[halfSize], xGm_[leftGmOffset + tl_->dimH],
    {.blockCount = curBatches, .blockLen = curPairs * sizeof(inType),
     .srcStride = (tl_->dimH * 2 - curPairs) * sizeof(inType), .dstStride = 0});

xQueue_.EnQue(xLocal);
```

**interleaved=True (一次 DataCopyPad)**:

`blockCount = 1`, `blockLen = hUbFactor * sizeof(T) * 2`。

```cpp
LocalTensor<inType> xLocal = xQueue_.AllocTensor<inType>();
int64_t inputGmOffset = (blockIdx * pairFrontBlock + loopIdx * tl_->hUbFactor) * 2;

DataCopyPad(xLocal, xGm_[inputGmOffset],
    {.blockCount = 1, .blockLen = tl_->hUbFactor * sizeof(inType) * 2,
     .srcStride = 0, .dstStride = 0});
xQueue_.EnQue(xLocal);
```

### 9.6 CopyOut

`blockCount = curBatches`, `blockLen = curPairs * sizeof(T)`, `dstStride = dimH * sizeof(T)`。

```cpp
LocalTensor<inType> yLocal = yQueue_.DeQue<inType>();
int64_t yGmOffset = (bBlockOffset + bi * bUbFactor) * tl_->dimH
                    + hBlockOffset + hi * tl_->hUbFactor;

DataCopyPad(yGm_[yGmOffset], yLocal,
    {.blockCount = curBatches, .blockLen = curPairs * sizeof(inType),
     .srcStride = 0, .dstStride = tl_->dimH * sizeof(inType)});
yQueue_.FreeTensor(yLocal);
```

### 9.7 ComputeSwiglu — 910d Interleaved VF 指令

910d 支持 interleaved VF 指令，`ComputeSwiglu` 在一条 VF 流水内完成全部计算，结果写入 `vectorBuf`:

```
1. Cast xDtype → float (使用 interleaved 模式自动分离奇偶/左右)
2. clamp A, clamp B + bias
3. sigmoid(alpha * A) * A * B
4. Cast float → xDtype
5. 结果写入 vectorBuf
```

**interleaved=True**: VF 指令直接以 interleaved 模式读取 A (偶数位) 和 B (奇数位)，无需 Gather。
**interleaved=False**: VF 指令使用 Copy+Mask 从 UB 的左右半区分 A 和 B。

### 9.8 CopyUb2Ub — vectorBuf → outYQue

ComputeSwiglu 结果在 `vectorBuf`，需要一条 UB 内部纯拷贝 VF 指令搬入 `outYQue`:

```cpp
// vectorBuf → outYQue (UB 内部拷贝, 无 GM 参与)
LocalTensor<inType> yLocal = yQueue_.AllocTensor<inType>();
LocalTensor<inType> vecLocal = vectorBuf_.Get<inType>();
DataCopy(yLocal, vecLocal, curPairs);
yQueue_.EnQue(yLocal);
```

参照 `swiglu_mx_quant_with_dual_axis` 的 `ComputeSwiglu` 实现模式。

## 10. 文件变更清单

参照 `cross_entropy_loss` 的 arch35 目录结构，910d 与 910b 代码分离。

### 10.1 910b 侧 (不变)

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| `op_host/clipped_swiglu_tiling.h` | 不变 | 910b TilingData + Tiling 类 |
| `op_host/clipped_swiglu_tiling.cpp` | 不变 | 910b DoOpTiling/PostTiling |
| `op_kernel/clipped_swiglu.hpp` | 不变 | 910b Kernel 实现 |
| `op_kernel/clipped_swiglu.cpp` | 不变 | Kernel 入口 |
| `op_host/clipped_swiglu_infershape.cpp` | 不变 | 形状推导 |
| `op_graph/clipped_swiglu_proto.h` | 不变 | 原型定义 |

### 10.2 910d 侧 (新增/修改)

| 文件 | 变更类型 | 说明 |
|------|----------|------|
| `op_host/clipped_swiglu_def.cpp` | 修改 | 添加 `ascend950` AICore 配置 |
| `op_host/clipped_swiglu_tiling_arch35.cpp` | **新增** | 910d Tiling 实现 (IsCapable/DoOpTiling/CountUbFactor/PostTiling/GetTilingKey) |
| `op_host/clipped_swiglu_tiling.h` | 修改 | 添加 910d TilingData 字段；添加 ClippedSwigluTilingArch35 类声明 |
| `op_kernel/arch35/clipped_swiglu_tiling_key.h` | **新增** | TilingKey 声明 (isGroup × isInterleaved → 4 分支) |
| `op_kernel/arch35/clipped_swiglu_tiling_data.h` | **新增** | Kernel 侧 TilingData 纯结构体 (9 字段) |
| `op_kernel/arch35/clipped_swiglu_impl.h` | **新增** | 910d Kernel 实现 (按 TilingKey 分支) |
| `op_kernel/arch35/clipped_swiglu_apt.cpp` | **新增** | Kernel 入口 (APT 模板实例化) |
| `op_host/config/ascend950/` | 新增 | 950 平台配置文件 |
| `tests/ut/op_host/test_clipped_swiglu_arch35_tiling.cpp` | **新增** | 910d Tiling UT |

## 11. 精度与性能考量

### 11.1 精度

- 计算逻辑与 910b 一致，精度标准相同
- FP32: atol=1e-5, rtol=1e-5
- FP16/BF16: atol=1e-3, rtol=1e-3

### 11.2 性能

- **大 batch 场景**（b >= allCore）：nCore=1，性能与 910b 一致
- **小 batch 场景**（b < allCore）：nCore > 1，n 方向多核并行，性能提升倍率接近 nCore
- **极小 batch**（b=1）：nCore=allCore，所有核并行处理 n 维度
- 核间无数据依赖，无同步开销

### 11.3 负载均衡

- b 方向：前 bCore-1 个核处理 `ceil(b/bCore)` 个 batch，最后 1 个核处理剩余 batch
- n 方向：前 nCore-1 个核处理 `ceil(n/nCore)` 个元素，最后 1 个核处理剩余元素
- 当 b 和 n 均不能整除对应核数时，尾核负载略轻
