# global_lp_pool 算子设计 DESIGN

> 本文件是算子的**总体设计**，覆盖「算子是什么、对外接口、端到端语义与验收」。

## 1. Overview

### 1.1 算子功能

GlobalLpPool 对输入张量的空间维度进行全局 Lp 池化计算，输出空间维度归约为 1（keepdims=True）。兼容 ONNX GlobalLpPool 算子。

### 1.2 算子定义(自然语言)

输入 x 为 4D (NCHW) 或 5D (NCD0D1D2) 张量。对每个 (N, C) 通道的空间维度独立计算 Lp 范数：先取绝对值的 p 次幂，对空间维度求和，再取 1/p 次幂。属性 p 为 Lp 范数指数（默认 2.0）。输出 y 与输入同 dtype，空间维度全部为 1。

### 1.3 数学公式(LaTeX)

$$y_{n,c} = \left(\sum_{s \in \text{spatial}} |x_{n,c,s}|^p\right)^{1/p}$$

其中 spatial = {H, W}（4D）或 {D0, D1, D2}（5D），p > 0。

等价的分解形式（实现采用）：

$$y = \text{PostElewise}\left(\text{ReduceSum}\left(\text{PreElewise}(x)\right)\right)$$

- PreElewise: $|x|^p$（p=1 → Abs，p=2 → Mul，其余 → Abs→Ln→Muls→Exp）
- ReduceSum: 沿空间维度求和
- PostElewise: $\text{result}^{1/p}$（p=1 → identity，p=2 → Sqrt，其余 → Ln→Muls→Exp）

### 1.4 特殊值与数值稳定性

- **NaN 输入**：Abs(NaN)=NaN，NaN^p=NaN，sum 含 NaN=NaN，NaN^(1/p)=NaN。含 NaN 的通道输出为 NaN。
- **+Inf 输入**：|Inf|=Inf，Inf^p=Inf，sum 含 Inf=Inf，Inf^(1/p)=Inf。输出为 Inf。
- **-Inf 输入**：|-Inf|=Inf，后续同 +Inf。
- **零输入**：|0|^p=0，sum=0，0^(1/p)=0。全零输入输出为 0。
  - 通用 p 路径：Ln(0)=-Inf，Exp(-Inf)=0，结果正确但 Ln(0) 产生 -Inf 中间值。
- **溢出风险**：fp16 下 |x|^p 当 |x| 较大且 p 较大时可能溢出。中间计算全部在 fp32 进行，Cast 回原 dtype 在 PostElewise 末尾。
- **精度敏感点**：通用 p 路径的 Abs→Ln→Muls→Exp 链对精度最敏感；p=1 和 p=2 快速路径精度最高。

## 2. Interface

### 2.1 算子原型

- **ONNX IR**：`GlobalLpPool`（ONNX opset 2+）
- **Inputs**：
  - `x`：输入张量，4D (NCHW) 或 5D (NCD0D1D2)，REQUIRED
- **Attributes**：
  - `p`：Lp 范数指数，OPTIONAL float，默认 2.0，取值范围 (0, +∞)
- **Outputs**：
  - `y`：输出张量，与 x 同 dtype，空间维度为 1

### 2.2 算子规格(受支持 dtype 组合)

| x | y |
|---|---|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

### 2.3 数据 Format 支持

ND（Natural Data format）。输入和输出均为 ND。

### 2.4 约束与限制

- **shape 范围**：仅支持 4D (NCHW) 或 5D (NCD0D1D2)，rank = 4 或 5。
- **dtype 约束**：仅支持 float16、float32、bfloat16；输入输出 dtype 必须一致。
- **format 约束**：仅支持 ND。
- **attr 值域约束**：p > 0（p=0 时行为未定义，不建议使用）。
- **对齐要求**：空间维度无对齐要求（DataCopyPad 处理非对齐）。
- **空 tensor**：支持。N=0 或 C=0 时输出为空（EMPTY_A，usedCoreNum=0）；空间维度=0 时输出填充 0.0f（EMPTY_R）。
- **动态 shape**：支持动态 shape 和动态 rank（DynamicShapeSupportFlag=true, DynamicRankSupportFlag=true）。

### 2.5 OpDef 代码片段

```cpp
namespace ops {

class GlobalLpPool : public OpDef {
public:
    explicit GlobalLpPool(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("p").AttrType(OPTIONAL).Float(2.0f);

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);

        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(GlobalLpPool);

} // namespace ops
```

---

## 3. Shape 与 DataType 推导 (InferShape / InferDataType)

### 3.1 InferShape

输出 shape 由输入 shape 推导，keepdims=True：

- 4D 输入 [N, C, H, W] → 输出 [N, C, 1, 1]
- 5D 输入 [N, C, D0, D1, D2] → 输出 [N, C, 1, 1, 1]

规则：输出 rank = 输入 rank，前 2 维（N, C）保持不变，维度 [2, rank-1] 全部设为 1。

边界处理：
- **unknown rank**：输出也设为 unknown rank（透传）。
- **rank ≠ 4 且 rank ≠ 5**：返回 GRAPH_FAILED。
- **空 tensor**：N=0 或 C=0 时输出对应维也为 0；空间维=0 时输出空间维为 1（keepdims）。

### 3.2 InferDataType

输出 dtype = 输入 dtype（无 promotion）。与 §2.2 组合表一致：输入输出 dtype 必须相同。

---

## 4. 端到端验证 (Validation)

### 4.1 参考实现 (Golden)

```python
import numpy as np

def global_lp_pool_golden(x, p=2.0):
    """独立 golden 实现，基于 §1.3 数学公式"""
    spatial_axes = tuple(range(2, x.ndim))
    return np.power(
        np.sum(np.power(np.abs(x), p), axis=spatial_axes, keepdims=True),
        1.0 / p
    ).astype(x.dtype)
```

Golden 独立于被测 kernel，使用 numpy 高精度计算（fp64 中间值），作为精度对比基准。

### 4.2 端到端测试用例矩阵

| 用例 | shape | dtype | p | 覆盖场景 |
|:-----|:------|:------|:-|:--------|
| basic_4d_fp16_p2 | [1, 64, 32, 32] | fp16 | 2.0 | 基础 4D + p=2 快速路径 |
| small_spatial_4d_fp16_p1 | [2, 32, 4, 4] | fp16 | 1.0 | 小空间 + p=1 快速路径 |
| large_channel_4d_fp16_p3 | [1, 256, 16, 16] | fp16 | 3.0 | 大通道 + 通用 p 路径 |
| basic_5d_fp16_p2 | [1, 32, 4, 8, 8] | fp16 | 2.0 | 5D 输入 |
| empty_a_axis | [0, 64, 32, 32] | fp16 | 2.0 | 空 tensor (N=0) |
| empty_r_axis | [1, 64, 0, 0] | fp16 | 2.0 | 空 tensor (空间=0) |
| fp32_4d_p2 | [2, 32, 16, 16] | fp32 | 2.0 | fp32 dtype |
| bf16_4d_p2 | [2, 32, 16, 16] | bf16 | 2.0 | bf16 dtype |
| spatial_1 | [2, 32, 1, 1] | fp16 | 2.0 | 空间维度=1（退化） |
| large_spatial | [1, 64, 64, 64] | fp16 | 2.0 | 大空间维度 |

### 4.3 精度验收标准

| dtype | rtol | atol | metric | 说明 |
|:------|:-----|:-----|:-------|:-----|
| float32 | 1e-5 | 1e-5 | max_relative | fp32 累加，精度高 |
| float16 | 1e-3 | 1e-3 | max_relative | fp32 中间累加，Cast 回 fp16 |
| bfloat16 | 4e-3 | 4e-3 | max_relative | fp32 中间累加，Cast 回 bf16 |

特殊值逐点对齐要求：NaN→NaN，Inf→Inf，全零→0。

---

## 5. 开发视图

```
global_lp_pool/
├── op_graph/
│   ├── CMakeLists.txt
│   └── global_lp_pool_proto.h          # GEIR REG_OP 注册
├── op_host/
│   ├── global_lp_pool_def.cpp          # OpDef 注册：输入/输出/属性/dtype组合
│   ├── global_lp_pool_infershape.cpp   # InferShape 注册
│   ├── arch35/
│   │   ├── global_lp_pool_tiling_arch35.cpp  # TilingFunc 入口 + 全部切分函数
│   │   └── global_lp_pool_tiling_arch35.h    # TilingFunc 声明
│   └── config/
│       └── ascend950/                  # 信息库配置
├── op_kernel/
│   ├── CMakeLists.txt
│   └── arch35/
│       ├── global_lp_pool.cpp          # Kernel 入口函数（模板分发）
│       ├── global_lp_pool_kernel.h     # Kernel 类实现（normal + empty 共用）
│       ├── global_lp_pool_tiling_data.h  # TilingData struct 定义
│       └── global_lp_pool_tiling_key.h   # TilingKey 模板参数定义
├── examples/
│   └── arch35/
│       └── test_geir_global_lp_pool.cpp  # GEIR 调用示例
└── tests/
    ├── st/                             # 系统测试
    └── ut/                             # 单元测试
```

---

## 6. TilingKey 模板划分

### 6.1 TilingKey C++ 结构定义

```c++
// global_lp_pool_tiling_key.h
#ifndef GLOBAL_LP_POOL_TILING_KEY_H_
#define GLOBAL_LP_POOL_TILING_KEY_H_
#include "ascendc/host_api/tiling/template_argument.h"

namespace gert {
namespace tiling {

ASCENDC_TPL_ARGS_DECL(GlobalLpPool,
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1), );

ASCENDC_TPL_SEL(
    // normal template: isEmptyTensor=0, isTailR=1 (AR pattern)
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
                         ASCENDC_TPL_BOOL_SEL(isTailR, 1), ),
    // empty tensor template: isEmptyTensor=1, isTailR=0
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
                         ASCENDC_TPL_BOOL_SEL(isTailR, 0), ), );

} // namespace tiling
} // namespace gert
#endif
```

### 6.2 TPL_SEL 组合表

| TPL_SEL | isEmptyTensor | isTailR | 触发条件 | 覆盖 dtype | 覆盖 shape |
|:--------|:--------------|:--------|:---------|:-----------|:-----------|
| 0 | 0 | 1 | 非空 tensor，R 在尾轴（AR pattern） | fp16/bf16/fp32 | 4D/5D 非空 |
| 1 | 1 | 0 | 空 tensor（A=0 或 R=0） | fp16/bf16/fp32 | 含 0 维 |

### 6.3 模板划分表与 binary 实例数

| 模板 | dtype | binary 数 | 边界 case 路由 |
|------|-------|----------|---------------|
| Kernel<fp16, isEmptyTensor=0, isTailR=1> | fp16 | 1 | 4D/5D 非空全场景 |
| Kernel<bf16, isEmptyTensor=0, isTailR=1> | bf16 | 1 | 4D/5D 非空全场景 |
| Kernel<fp32, isEmptyTensor=0, isTailR=1> | fp32 | 1 | 4D/5D 非空全场景 |
| Kernel<fp16, isEmptyTensor=1, isTailR=0> | fp16 | 1 | 空 tensor 全场景 |
| Kernel<bf16, isEmptyTensor=1, isTailR=0> | bf16 | 1 | 空 tensor 全场景 |
| Kernel<fp32, isEmptyTensor=1, isTailR=0> | fp32 | 1 | 空 tensor 全场景 |
| **合计** | | **6** | |

> 注：dtype 不进 key（DTYPE_X 编译期注入），axisNum 不进 key（运行时 if/else 分发 4D/5D）。

---

## 7. TilingData 汇总结构体

### 7.1 TilingData C++ 结构体定义

```c++
// global_lp_pool_tiling_data.h
#pragma once
#include <cstdint>

struct GlobalLpPoolTilingData {
    // ─── pattern description ───
    int32_t axisNum;       // = 2 (axis count after merge)
    int64_t axisShape[9];  // axis sizes after merge: [A, R, 1, ...]
    int64_t axisStride[9]; // GM strides in elements: [C*H*W, W, 0, ...]

    // ─── multi-core split ───
    int64_t aLoopCntTotal;     // = aSplitChunkCnt (only one outer A axis)
    int64_t aSplitChunkCnt;    // = CeilDiv(axisShape[0], aUbFactor)
    int64_t aBigCoreLoopCnt;   // big core loop count (= small + 1)
    int64_t aSmallCoreLoopCnt; // small core loop count (= aLoopCntTotal / coreNum)
    int32_t aBigCoreCnt;       // big core count (= aLoopCntTotal % coreNum)
    int32_t usedCoreNum;       // actual used core count

    // ─── UB split ───
    int32_t aSplitAxisIdx;   // = 0 (outermost A)
    int32_t rSplitAxisIdx;   // = 1 (outermost R)
    int64_t aUbFactor;       // valid: A chunk element count
    int64_t aUbFactorAlign;  // padded: = aUbFactor (tail-R, A is not burst tail)
    int64_t rUbFactor;       // valid: R chunk element count
    int64_t rUbFactorAlign;  // padded: CeilAlign(rUbFactor, BS) when isTailR
    int64_t innerAProd;      // = 1
    int64_t innerAProdAlign; // = 1
    int64_t innerRProd;      // = 1
    int64_t innerRProdAlign; // = 1

    // ─── outer R loop ───
    int64_t rLoopCntTotal; // = CeilDiv(axisShape[1], rUbFactor)

    // ─── UB buffer sizes in bytes (blockSize aligned) ───
    int64_t preReduceUbSize;  // CeilAlign(unit * sizeof(D_T), blockSize) + 128B(VL guard)
    int64_t postReduceUbSize; // CeilAlign(aTotal * sizeof(D_T), blockSize)
    int64_t tmpBufUbSize;     // CeilAlign(unit * sizeof(float), blockSize) + 256B(VL guard)
    int64_t cacheBufUbSize;   // = 16 * 1024 (恒定)
    int64_t cacheLevelStride; // = CeilAlign(aUbFactorAlign, 8) — 32B-aligned per-layer stride
    int64_t is_fast_path;     // 1 = no need ClearInnerBurstTailPadVf

    // ─── operator-specific ───
    float p;    // Lp norm power exponent
    float invP; // = 1.0f / p, precomputed for post-elewise
};
```

### 7.2 字段表

| 字段 | 类型 | 含义 | 来源（Host Tiling 步骤） | kernel 消费点 |
|------|------|------|--------------------------|---------------|
| axisNum | int32_t | 合轴后轴数=2 | FusedAxis | 无直接消费 |
| axisShape[0] | int64_t | A = N*C | FusedAxis | Init: axisShape0_ |
| axisShape[1] | int64_t | R = H*W 或 D0*D1*D2 | FusedAxis | Init: axisShape1_ |
| axisStride[0] | int64_t | A 方向 GM stride = R | FusedAxis | CopyIn: GM 偏移计算 |
| aUbFactor | int64_t | A chunk 有效元素数 | CalcAUbFactor | Process: A chunk 大小 |
| aUbFactorAlign | int64_t | A chunk 对齐后元素数 | CalcAUbFactor/TryExpandA | Init: buffer 大小 |
| rUbFactor | int64_t | R chunk 有效元素数 | CalcRFromBudget | Process: R chunk 大小 |
| rUbFactorAlign | int64_t | R chunk 对齐后元素数 | CalcRFromBudget | Init: buffer 大小 / Reduce shape |
| rLoopCntTotal | int64_t | R 外层循环次数 | CalcMultiCoreSplit | Process: bisection 参数 |
| usedCoreNum | int32_t | 实际使用核数 | CalcMultiCoreSplit | Process: blockIdx 范围检查 |
| aBigCoreCnt | int32_t | 大核数 | CalcMultiCoreSplit | UnravelBlockRange |
| aBigCoreLoopCnt | int64_t | 大核循环数 | CalcMultiCoreSplit | UnravelBlockRange |
| aSmallCoreLoopCnt | int64_t | 小核循环数 | CalcMultiCoreSplit | UnravelBlockRange |
| preReduceUbSize | int64_t | preInQue buffer 字节 | CalcBufferSizes | Init: InitBuffer |
| postReduceUbSize | int64_t | outQue buffer 字节 | CalcBufferSizes | Init: InitBuffer |
| tmpBufUbSize | int64_t | tmpBuf buffer 字节 | CalcBufferSizes | Init: InitBuffer |
| cacheBufUbSize | int64_t | cacheBuf buffer 字节(=16KB) | 常量 | Init: InitBuffer |
| cacheLevelStride | int64_t | cache 树 per-layer stride | CalcBufferSizes | DoCaching/PostElewise |
| p | float | Lp 范数指数 | GetShapeAttrsInfo | PreElewise/PostElewise |
| invP | float | 1/p 预计算 | SetAndPrintTilingData | PostElewise |

### 7.3 范式特有约束

| 约束 | 说明 | 影响字段 |
|------|------|---------|
| valid/padded 双字段分离 | valid→GM stride/输出元素数；padded→UB 预算/Reduce srcShape | aUbFactor/aUbFactorAlign, rUbFactor/rUbFactorAlign |
| cacheBufUbSize 恒定 16KB | 二分缓存树专用 buffer | cacheBufUbSize = 16 * 1024 |
| 空 tensor 字段重映射 | EMPTY_A: usedCoreNum=0；EMPTY_R: axisShape[0]=aTotal | 见 §9 空 tensor 短路 |
| VF LoadAlign 过读保护 | preReduceUbSize +128B(b16)，tmpBufUbSize +256B(fp32) | preReduceUbSize, tmpBufUbSize |

---

## 8. 分支判定与场景覆盖

### 8.1 tilingKey 路由表

| tilingKey | 分支名 | 进入条件 | 覆盖场景 | dtype 组合 |
|-----------|--------|----------|----------|------------|
| 0 (isEmptyTensor=0, isTailR=1) | normal-tail-R | 非空 tensor，R 在尾轴 | 主块+尾块+二分缓存树 | §2.2 全部 |
| 1 (isEmptyTensor=1, isTailR=0) | empty | A=0 或 R=0 | 空 tensor 短路 | §2.2 全部 |

### 8.2 分支优先级与互斥

```mermaid
flowchart TD
    A[输入 shape/dtype] --> B{A=0?}
    B -- 是 --> C[EMPTY_A 分支, usedCoreNum=0]
    B -- 否 --> D{R=0?}
    D -- 是 --> E[EMPTY_R 分支, 填充 0.0f]
    D -- 否 --> F[normal-tail-R 分支]
    F --> G[CalcAUbFactor → CalcRFromBudget → TryExpandA]
    G --> H[CheckCacheBufConstraint]
    H --> I[CalcBufferSizes → CalcMultiCoreSplit]
    I --> J[SetTilingKey=0, SetBlockDim]
    C --> K[SetTilingKey=1, SetBlockDim=0]
    E --> K
```

分支互斥：EMPTY_A/EMPTY_R 在 FusedAxis 阶段检测后短路，不进入 normal tiling 流程。

### 8.3 场景覆盖矩阵

| dtype | 4D 非空 | 5D 非空 | 空 tensor (A=0) | 空 tensor (R=0) | 覆盖完整 |
|-------|---------|---------|-----------------|-----------------|---------|
| fp16 | key=0 | key=0 | key=1 | key=1 | yes |
| bf16 | key=0 | key=0 | key=1 | key=1 | yes |
| fp32 | key=0 | key=0 | key=1 | key=1 | yes |

---

## 9. Host 侧 Tiling 方案

### 9.1 框架前置

本算子无值依赖输入（p 是属性而非输入张量），无需值依赖三处契约。

InferShape 约定：
- rank=4 或 5 时正常推导（空间维度设为 1）
- unknown rank 时透传
- 其他 rank 返回 GRAPH_FAILED

### 9.2 输入预处理 / 合轴

合轴策略（FusedAxis）：
- A = N * C（合并前 2 个非归约轴）
- R = H * W（4D）或 D0 * D1 * D2（5D）（合并所有归约轴）
- 合轴后 axisNum=2，axisShape=[A, R]，axisStride=[R, 1]
- tail-R pattern：R 在尾轴（最内层轴）

空 tensor 检测：
- A=0 → isEmptyA=true，EMPTY_A 分支
- R=0 且 A>0 → isEmptyR=true，EMPTY_R 分支

异常值校验顺序：dtype → format → rank(必须4或5) → attr(p>0)

### 9.3 UB 切分

三步算法：

**Step 1: CalcAUbFactor**
```c++
int64_t maxInitElem = MAX_INNER_A_INIT / dtypeSize;  // 512 / dtypeSize
int64_t atmp = std::min(maxInitElem, CeilDiv(totalA, coreNum));
aUbFactor = std::min(atmp, totalA);
aUbFactorAlign = aUbFactor;  // tail-R: A is not burst tail
```

**Step 2: CalcRFromBudget**
```c++
int64_t ubAvailable = ubSize - CACHE_BUF_UB_SIZE;  // 扣除 16KB cacheBuf
int64_t bytesPerRElem = (DB * N_PRE_REUSE + N_PRE_PARALLEL) * dtypeSize
                       + 2 * sizeof(float);  // preIn(DB=2) + tmpBuf(2×fp32)
int64_t aOnlyBytes = (N_OUT + N_POST_EXTRA) * dtypeSize * aUbFactorAlign;
int64_t rIMax = (ubAvailable - aOnlyBytes) / (aUnit * bytesPerRElem);
rUbFactor = std::min(rIMax, R);
// 多 chunk 时 FloorAlign 对齐
if (rUbFactor < R) rUbFactor = FloorAlign(rUbFactor, blockSize / dtypeSize);
rUbFactorAlign = CeilAlign(rUbFactor, blockSize / dtypeSize);
```

**Step 3: TryExpandA**
```c++
// R 全载时尝试扩大 aUbFactor
if (rUbFactor == R) {
    int64_t atmpNew = ubAvailable / (bytesPerRElem * rUbFactorAlign + aOnlyBytes);
    atmpNew = std::min(atmpNew, CACHE_BUF_UB_SIZE / sizeof(float));
    if (atmpNew > aUbFactor) {
        aUbFactor = atmpNew;
        aUbFactorAlign = aUbFactor;
    }
}
```

### 9.4 多核切分

```c++
aSplitChunkCnt = CeilDiv(A, aUbFactor);
rLoopCntTotal = CeilDiv(R, rUbFactor);

int64_t aLoopCntTotal = aSplitChunkCnt;
aSmallCoreLoopCnt = aLoopCntTotal / coreNum;
aBigCoreCnt = aLoopCntTotal % coreNum;
aBigCoreLoopCnt = aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0);
usedCoreNum = (aSmallCoreLoopCnt > 0) ? coreNum : aBigCoreCnt;
```

### 9.5 Buffer 大小公式

```c++
unit = aUbFactorAlign * rUbFactorAlign;
aTotal = aUbFactorAlign;

// VF LoadAlign 过读保护
preReduceUbSize = CeilAlign(unit * dtypeSize, blockSize) + 128;  // b16: +128B
postReduceUbSize = CeilAlign(aTotal * dtypeSize, blockSize);
tmpBufUbSize = CeilAlign(unit * sizeof(float), blockSize) + 256; // fp32: +256B
cacheBufUbSize = 16384;  // 16KB 恒定
cacheLevelStride = CeilAlign(aTotal, 8);  // 32B-aligned (8 fp32 elements)
```

### 9.6 CheckCacheBufConstraint

二分缓存树超过 16KB 时缩减 aUbFactor：

```c++
int64_t bisectionPos = FindNearestPower2(rLoopCntTotal);
int64_t cacheCount = CalLog2(bisectionPos) + 1;
int64_t totalLayers = cacheCount + 1;  // +1 for reduce dst
int64_t perLayerBytes = cacheLevelStride * sizeof(float);
if (totalLayers * perLayerBytes > CACHE_BUF_UB_SIZE) {
    // ShrinkAUbAndRecalc: 缩减 aUbFactor 并重算所有依赖
    maxAElems = cacheBudget / (totalLayers * sizeof(float));
    aUbFactor = std::min(FloorAlign(maxAElems, 8), A);
    // 重新计算所有 buffer 大小和多核切分
}
```

### 9.7 空 tensor Tiling

**EMPTY_A (A=0)**：usedCoreNum=0，所有 split 字段=0，SetBlockDim(0)。

**EMPTY_R (R=0, A>0)**：
- aUbFactor 按 CalcAUbFactor 逻辑计算
- 大小核均衡分核
- postReduceUbSize = CeilAlign(aUbFactor * dtypeSize, blockSize)
- rUbFactor=0, rLoopCntTotal=0
- Kernel 中填充 0.0f 到输出

### 9.8 Host 侧注册

```c++
IMPL_OP_OPTILING(GlobalLpPool)
    .Tiling(gert::tiling::GlobalLpPoolTilingFunc::ComputeTiling)
    .TilingParse<gert::GlobalLpPoolCompileInfo>(gert::TilingParseForGlobalLpPool);
```

### 9.9 Tiling 整体结构

```pseudocode
function ComputeTiling(ctx):
    GetPlatformInfoFromCtx()      // UB size, core num, block size
    GetShapeAttrsInfo()            // dtype, shape, p
    FusedAxis()                    // A=N*C, R=spatial, detect empty
    if isEmptyA or isEmptyR:
        ComputeEmptyTiling()      // EMPTY_A or EMPTY_R branch
        SetTilingKey(1)
        SetBlockDim(usedCoreNum)
        return
    ComputeNormalTiling():
        CalcAUbFactor()
        CalcRFromBudget()
        TryExpandA()
        CalcBufferSizes()
        CalcMultiCoreSplit()
        CheckCacheBufConstraint()
        SetAndPrintTilingData()
        SetTilingKey(0)            // GET_TPL_TILING_KEY(0, 1)
        SetBlockDim(usedCoreNum)
```

### 9.10 确定性保证

- **accumulation_order: stable_in_axis**：固定 A/R 切分 + 固定二分缓存树累加顺序，同设备同输入多次执行 bitwise 可复现。
- **bitwise_reproducible: true**：kernel 路径固定（p=1 走 Abs，p=2 走 Mul/Sqrt，其余走 Ln/Muls/Exp），二分缓存树累加顺序确定。
- **numerical_tolerance**：fp16 rtol=1e-3 吸收 fp32→fp16 Cast 位差；fp32 中间累加保证精度。

---

## 10. Kernel 侧计算方案

### 10.1 Kernel 入口

```c++
template <bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void global_lp_pool(GM_ADDR input_x, GM_ADDR output_y,
                                           GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GlobalLpPoolTilingData);
    GET_TILING_DATA_WITH_STRUCT(GlobalLpPoolTilingData, tilingData, tiling);
    GlobalLpPoolKernel<DTYPE_X, isEmptyTensor, isTailR> op;
    op.Init(input_x, output_y, workspace, tiling, &tilingData);
    op.Process();
}
```

DTYPE_X 由框架编译期注入（fp16/bf16/fp32），不进 TilingKey。isEmptyTensor 和 isTailR 由 TilingKey 模板参数分发。

### 10.2 Kernel 类声明

```c++
template <typename D_T, bool isEmptyTensor, bool isTailR>
class GlobalLpPoolKernel {
    static constexpr int32_t VF_VL_F32 = 64;   // 256 / sizeof(float)
    static constexpr int32_t VF_BLK_SIZE = 32;  // bytes per dataBlock

    GlobalLpPoolTilingData* tilingData_;
    GlobalTensor<D_T> xGm_;
    GlobalTensor<D_T> yGm_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> preInQue_;    // DB=2 double buffer
    TBuf<QuePosition::VECCALC> tmpBuf_;       // copies=2 (Phase A main+tail)
    TBuf<QuePosition::VECCALC> cacheBuf_;      // 16KB cache tree
    TQue<QuePosition::VECOUT, 1> outQue_;      // single output buffer

    // ... tiling params, bisection params, buffer sizes ...
};
```

### 10.3 Init

```c++
__aicore__ inline void Init(GM_ADDR inputX, GM_ADDR outputY, GM_ADDR workspace,
                            GM_ADDR tiling, const GlobalLpPoolTilingData* tilingData)
{
    tilingData_ = const_cast<GlobalLpPoolTilingData*>(tilingData);
    xGm_.SetGlobalBuffer((__gm__ D_T*)inputX);
    yGm_.SetGlobalBuffer((__gm__ D_T*)outputY);

    // 读取 tiling 参数
    aUbFactor_ = tilingData->aUbFactor;
    rUbFactor_ = tilingData->rUbFactor;
    rLoopCntTotal_ = tilingData->rLoopCntTotal;
    usedCoreNum_ = tilingData->usedCoreNum;
    axisShape0_ = tilingData->axisShape[0];  // A
    axisShape1_ = tilingData->axisShape[1];  // R
    p_ = tilingData->p;
    invP_ = tilingData->invP;

    // 二分树参数
    bisectionPos_ = FindNearestPower2(rLoopCntTotal_);
    bisectionTail_ = rLoopCntTotal_ - bisectionPos_;
    treeDepth_ = CalLog2(bisectionPos_) + 1;

    // UB buffer 分配
    pipe_.InitBuffer(preInQue_, 2, bufSizePre_);      // DB=2
    pipe_.InitBuffer(tmpBuf_, bufSizeTmp_ * 2);        // copies=2
    pipe_.InitBuffer(cacheBuf_, bufSizeCache_);         // 16KB
    pipe_.InitBuffer(outQue_, 1, bufSizePost_);         // single
}
```

### 10.4 Process

**Normal path (isEmptyTensor=false):**

```c++
__aicore__ inline void Process()
{
    if constexpr (isEmptyTensor) {
        if (usedCoreNum_ == 0) return;  // EMPTY_A guard
        // EMPTY_R: fill output with 0.0f
        for (aIdx in blockRange) {
            auto outBuf = outQue_.AllocTensor<D_T>();
            Duplicate<D_T>(outBuf, 0.0f, aLen);
            CopyOutFn(outBuf, aOff, aLen);
        }
        return;
    }

    for (aIdx in blockRange) {
        ProcessAChunk(aOff, aLen);
    }
}
```

**ProcessAChunk:**

```c++
__aicore__ inline void ProcessAChunk(int64_t aOff, int64_t aLen)
{
    ClearCacheTreeVf();  // 清零 cacheBuf

    for (rIdx = 0; rIdx < bisectionPos_; rIdx++) {
        // Phase A: 主块+尾块配对
        if (rIdx < bisectionTail_) {
            ProcessOneChunkVf(aOff, aLen, rIdx, rLenMain, 0, true);       // main → tmpBuf[0]
            ProcessOneChunkVf(aOff, aLen, tailIdx, rLenTail, 1, true);     // tail → tmpBuf[1]
            MergeTmpBufVf();      // tmpBuf[0] += tmpBuf[1]
            ReduceSumOnTmp0();    // ReduceSum(tmpBuf[0]) → tmpBuf[0]
        } else {
            ProcessOneChunkVf(aOff, aLen, rIdx, rLenMain, 0, false);       // main → tmpBuf[0]
            ReduceSumOnTmp0();    // ReduceSum(tmpBuf[0]) → tmpBuf[0]
        }
        DoCachingVf(rIdx);  // 二分缓存树吸收
    }

    // PostElewise: 逆幂 + Cast 回原 dtype
    auto outBuf = outQue_.AllocTensor<D_T>();
    PostElewiseVf(rootIdx, aLen, outBuf);
    CopyOutFn(outBuf, aOff, aLen);
}
```

**ProcessOneChunkVf:**

```c++
__aicore__ inline void ProcessOneChunkVf(int64_t aOff, int64_t aLen, int64_t rIdx,
                                          int64_t rLen, int32_t tmpBufIdx, bool needZeroTail)
{
    auto preIn = preInQue_.AllocTensor<D_T>();
    CopyInChunk(preIn, aOff, aLen, rIdx, rLen);  // DataCopyPad
    preInQue_.EnQue(preIn);
    preIn = preInQue_.DeQue<D_T>();
    PreElewiseVf(preIn, tmpBufIdx, rLen);  // Cast→fp32 + Power(|x|^p)
    preInQue_.FreeTensor(preIn);
    if (needZeroTail && rLen < rUbFactorAlign_)
        ZeroRowTailVf(tmpBufIdx, rLen);  // 清零 partial chunk 尾部
}
```

### 10.5 CopyIn

```c++
__aicore__ inline void CopyInChunk(LocalTensor<D_T>& dst, int64_t aOff, int64_t aLen,
                                    int64_t rChunkIdx, int64_t rLen)
{
    uint32_t blockLen = rLen * sizeof(D_T);
    uint16_t blockCount = aLen;
    int64_t srcStride = axisShape1_ * sizeof(D_T) - blockLen;  // GM stride (bytes)
    int64_t paddedRowBytes = rUbFactorAlign_ * sizeof(D_T);
    uint32_t alignedBytes = CeilAlign(blockLen, VF_BLK_SIZE);
    int64_t dstStride = (paddedRowBytes - alignedBytes) / VF_BLK_SIZE;  // UB stride (datablocks)
    uint8_t rightPad = (alignedBytes - blockLen) / sizeof(D_T);

    DataCopyExtParams copyParams(blockCount, blockLen, srcStride, dstStride, 0);
    DataCopyPadExtParams<D_T> padParams(true, 0, rightPad, 0);
    int64_t gmOff = aOff * axisShape1_ + rChunkIdx * rUbFactor_;
    DataCopyPad(dst, xGm_[gmOff], copyParams, padParams);
}
```

> K=2 平台分级（全平台支持）：blockCount=aLen, blockLen=rLen×sizeof(D_T)，单次 DataCopyPad 搬入 [A, R] 矩阵块。

### 10.6 PreElewise

PreElewise 将 Cast(b16→fp32) + Power(|x|^p) 合并在同一 VF 链内：

```c++
__aicore__ inline void PreElewiseVf(LocalTensor<D_T>& preIn, int32_t tmpBufIdx, int64_t rLen)
{
    constexpr bool kNeedCast = !(std::is_same_v<D_T, float>);
    LocalTensor<float> workBuf = tmpBuf_.Get<float>()[slotOff];

    // Step 1: Cast b16 → fp32 (if needed)
    CastToFloatVf<kNeedCast>(workBuf, preIn, totalF32, totalCount);

    // Step 2: Power |x|^p (dispatch by p value)
    PowerVf(pwrAddr, pwrLoopNum, pwrRemaining, pVal);
}
```

**PowerVf 分派：**

```c++
__aicore__ inline void PowerVf(__ubuf__ float* pwrAddr, uint16_t pwrLoopNum,
                                uint32_t pwrRemaining, float pVal)
{
    if (pVal == 1.0f) {
        AbsLoopVf(pwrAddr, pwrLoopNum, pwrRemaining);       // p=1: |x|
    } else if (pVal == 2.0f) {
        // p=2: x*x (inline,省略 Abs)
        for (i in vfLoopNum) {
            vx = LoadAlign(pwrAddr + i * 64);
            Mul(vx, vx, vx, mask);
            StoreAlign(pwrAddr + i * 64, vx, mask);
        }
    } else {
        GeneralPowerVf(pwrAddr, pwrLoopNum, pwrRemaining, pVal);  // Abs→Ln→Muls→Exp
    }
}
```

### 10.7 二分缓存树算法

```c++
__aicore__ inline void DoCachingVf(int64_t rIdx)
{
    int64_t cid = GetCacheID(rIdx);  // 二分树位置

    for (k in repeatTime) {
        va = LoadAlign(reduceOut + off);  // 读取 ReduceSum 结果

        // 吸收所有低层 cache
        for (j = 0; j < cid; j++) {
            vc = LoadAlign(cacheBase + j * lvlStride + off);
            Add(va, va, vc, mask);
        }

        // 覆写 cache[cid] 层
        StoreAlign(cacheBase + cid * lvlStride + off, va, mask);
    }
}
```

**GetCacheID** (位运算)：

```c++
__aicore__ static inline int64_t GetCacheID(int64_t idx)
{
    return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}
```

**cacheBuf 布局**：
- levelStride = CeilAlign(aUbFactorAlign, 8) (32B 对齐)
- 树根位置 = (treeDepth - 1) * cacheLevelStride
- 不需预清零（ClearCacheTreeVf 在每个 A chunk 开始时执行）

### 10.8 pad 清零与 garbage 隔离

| 场景 | is_fast_path | 触发 VF | 说明 |
|------|:------------|:--------|:-----|
| p=1, tail-R | 1 | ZeroRowTailVf (partial chunk) | 仅清零 partial chunk 行尾 |
| p=2, tail-R | 1 | ZeroRowTailVf (partial chunk) | 同上 |
| 通用 p, tail-R | 1 | ZeroRowTailVf (partial chunk) | 同上 |

- **is_fast_path=1**：恒为快速路径（is_fast_path 字段固定为 1），不需 ClearInnerBurstTailPadVf。
- **ZeroRowTailVf**：当 rLen < rUbFactorAlign 时，清零 [rLen, rUbFactorAlign) 的尾部 stale 数据。
- **A 方向 garbage 隔离**：A 各 lane 独立，天然隔离，不需额外清零。

### 10.9 Reduce 高阶 API

```c++
__aicore__ inline void ReduceSumOnTmp0()
{
    // UB layout: [A_bundle, R_bundle] → shape {A, R}
    // Pattern::Reduce::AR: first dim (A) kept, second dim (R) reduced
    uint32_t shape[] = {aUbFactorAlign_, rUbFactorAlign_};
    ReduceSum<float, Pattern::Reduce::AR, true>(reduceDst, reduceSrc, shape, true);
    // srcInnerPad=true; src/dst 不重叠 (dst = cacheBuf[treeDepth * stride])
}
```

**dst 写入位置**：cacheBuf[treeDepth * cacheLevelStride]（避开所有有效 cache 层）。
**Reduce 后**：从 cacheBuf reduceDstOff 拷回 tmpBuf[0]。

### 10.10 PostElewise

```c++
__aicore__ inline void PostElewiseVf(int64_t rootIdx, int64_t aLen, LocalTensor<D_T>& outBuf)
{
    __ubuf__ float* rootPtr = cacheBuf_.Get<float>()[rootIdx * cacheLevelStride];
    __ubuf__ D_T* outPtr = outBuf;

    // Dispatch by invP value (must be OUTSIDE __VEC_SCOPE__)
    if (invP_ == 1.0f) {        // p=1: identity + Cast
        // LoadAlign → PostCastAndStoreVf
    } else if (invP_ == 0.5f) { // p=2: Sqrt + Cast
        // LoadAlign → Sqrt → PostCastAndStoreVf
    } else {                     // general: Ln→Muls→Exp + Cast
        // LoadAlign → Ln → Muls(invP) → Exp → PostCastAndStoreVf
    }
}
```

> **VF 约束**：runtime if/else（invP 值判断）必须在 `__VEC_SCOPE__` 外部，否则 bisheng 段错误。

### 10.11 CopyOut

```c++
__aicore__ inline void CopyOutFn(LocalTensor<D_T>& src, int64_t aOff, int64_t aLen)
{
    uint32_t blockLen = aLen * sizeof(D_T);
    DataCopyExtParams copyParams(1, blockLen, 0, 0, 0);  // blockCount=1, single burst
    DataCopyPad(yGm_[aOff], src, copyParams);
}
```

tail-R 路径：blockLen = aLen × sizeof(D_T)，blockCount = 1，srcStride = 0，dstStride = 0。

---

## 11. API 映射、验证与内存管理

### 11.1 API 映射总表

| 计算步骤 | AscendC API | 关键参数 | 约束 |
|----------|-------------|----------|------|
| CopyIn | `DataCopyPad` | DataCopyExtParams + DataCopyPadExtParams | stride: GM=byte, UB=datablock(32B) |
| Cast (b16→fp32) | `Reg::Cast<float, D_T>` + `CastTrait` | DIST_UNPACK_B16 | 扩位转换 |
| Power p=1 | `Reg::Abs` | mask | 单条 VF 指令 |
| Power p=2 | `Reg::Mul` | src==dst (x*x) | 单条 VF 指令 |
| Power general | `Reg::Abs` → `Reg::Ln` → `Reg::Muls` → `Reg::Exp` | 链长 4 | LocalMemBar between stages |
| MergeTmpBuf | `Reg::Add` | src0 + src1 → src0 | tmpBuf[0] += tmpBuf[1] |
| ReduceSum | `ReduceSum<float, Pattern::AR, true>` | shape={A,R}, srcInnerPad=true | src/dst 不重叠 |
| ZeroRowTail | `Reg::StoreAlign` + `Reg::Duplicate` | mask | 清零 partial chunk 尾部 |
| ClearCacheTree | `Reg::StoreAlign` + `Reg::Duplicate` | mask | 16KB cacheBuf 清零 |
| DoCaching | `Reg::LoadAlign` + `Reg::Add` + `Reg::StoreAlign` | cacheLevelStride 32B 对齐 | 二分树吸收 |
| PostElewise p=1 | `Reg::LoadAlign` + Cast | PostCastAndStoreVf | 缩位 Cast |
| PostElewise p=2 | `Reg::Sqrt` + Cast | PostCastAndStoreVf | 缩位 Cast |
| PostElewise general | `Reg::Ln` → `Reg::Muls` → `Reg::Exp` + Cast | 链长 4 | 缩位 Cast |
| CopyOut | `DataCopyPad` | blockLen=aLen×sizeof(D_T) | 不要求 32B 对齐 |

### 11.2 内存管理

**Buffer 分配方案表：**

| Buffer | 用途 | dtype | 大小 | Double Buffer | 角色复用 |
|--------|------|-------|------|:---:|----------|
| preInQue_ | 输入数据 | D_T | preReduceUbSize (+128B VL guard) | DB=2 | CopyIn → PreElewise → 释放 |
| tmpBuf_ | fp32 中间结果 | float | tmpBufUbSize×2 (+256B VL guard) | copies=2 | PreElewise → Reduce → DoCaching |
| cacheBuf_ | 二分缓存树 | float | 16KB (恒定) | single | DoCaching → PostElewise 读取树根 |
| outQue_ | 输出数据 | D_T | postReduceUbSize | single | PostElewise → CopyOut → 释放 |

**约束声明：**
- preInQue_ 使用 TQue（DB=2 流水线重叠）
- tmpBuf_ / cacheBuf_ 使用 TBuf（无 EnQue/DeQue，直接 Get<float>()）
- cacheBuf_ / outQue_ 物理分离，禁止复用

### 11.3 UB 容量验证

**UB 预算不等式：**

```latex
% UB 预算 (padded 尺寸)
% DB × preReduceUbSize + 2 × tmpBufUbSize + cacheBufUbSize + postReduceUbSize ≤ ubSize
%
% 其中:
%   preReduceUbSize = CeilAlign(aUbFactorAlign × rUbFactorAlign × sizeof(D_T), 32) + 128
%   tmpBufUbSize = CeilAlign(aUbFactorAlign × rUbFactorAlign × sizeof(float), 32) + 256
%   cacheBufUbSize = 16384 (16KB 恒定)
%   postReduceUbSize = CeilAlign(aUbFactorAlign × sizeof(D_T), 32)
%
% Ascend950 代入:
%   ubSize = 192KB (典型值)
%   ubAvailable = ubSize - 16384 = 176KB
%   bytesPerRElem = 2×sizeof(D_T) + 2×sizeof(float) (DB=2 preIn + 2×fp32 tmpBuf)
%   rIMax = (ubAvailable - aOnlyBytes) / (aUnit × bytesPerRElem)
```

**cacheBuf 硬约束：**

```latex
% totalLayers × cacheLevelStride × sizeof(float) ≤ cacheBufUbSize(16KB)
%
% 其中:
%   totalLayers = CalLog2(bisectionPos) + 2  (cacheCount + 1 for reduce dst)
%   cacheLevelStride = CeilAlign(aUbFactorAlign, 8)
%
% 若超限: ShrinkAUbAndRecalc 缩减 aUbFactor
```

---

## 12. 分支设计目录

| tilingKey | 分支名 | 进入条件(摘要) | 覆盖场景 | 设计文件 |
|-----------|--------|----------------|----------|----------|
| 0 | normal-tail-R | 非空 tensor, R 在尾轴 (AR pattern) | 4D/5D 非空全场景 | develop/design/DESIGN-BRANCH-0.md (待生成) |
| 1 | empty | A=0 或 R=0 | 空 tensor 短路 | develop/design/DESIGN-BRANCH-1.md (待生成) |

---

## 13. 迭代规划 (里程碑)

| # | 里程碑 | 依赖 | 期望通过基线 |
|---|--------|------|--------------|
| 1 | TilingData 汇总结构体 (§7) | 固定阶段(骨架) | 编译通过 |
| 2 | 公共 TilingUT + 公共 Tiling (§7/§8/§9) | 里程碑 1 | 公共 Tiling UT 全通过 |
| 3 | Branch-0 (normal-tail-R): TilingUT→Tiling→Kernel ST→Kernel (§12) | 里程碑 2 | §4.2 非空用例全通过，rtol/atol 达标 |
| 4 | Branch-1 (empty): TilingUT→Tiling→Kernel ST→Kernel (§12) | 里程碑 2 | §4.2 空 tensor 用例全通过 |
| 5 | 批量黑盒验证 ST (§4.2 全矩阵) | 全部分支 | §4.2 全矩阵全通过 |
