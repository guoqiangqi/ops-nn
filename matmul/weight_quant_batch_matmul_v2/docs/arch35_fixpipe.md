# arch35 平台 WeightQuantBatchMatmulV2 算子 FixPipe 详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上对 **FixPipe（Fixed Pipe，固定功能流水线）** 的使用方式，包括 FixPipe 在 Cube 核中的位置与硬件能力、FixPipe 硬件反量化算法（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）、`SetQuantScalar` / `SetQuantVector` 的 scale 配置与 uint64 位模式巧思、ASW（Adaptive Sliding Window）路径与 IterBatch 路径的端到端驱动、FixPipe 的双重语义（输入反量化 vs 输出量化）、Tiling Key 约束、L0C 与 NBatchOut 优化，以及寄存器级 FixPipe 原语（`SetFixPipeConfig`、`DataCopyCO12Dst`、`Fixpipe`、`QuantMode_t::VDEQF16/F322F16`）的参考实现。
>
> **平台范围说明**：FixPipe 反量化路径专用于 arch35 主平台 **DAV_3510**（Ascend 950PR / 950DT / V100），由 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 宏激活（`weight_quant_batch_matmul_v2.cpp:286` 的 `#else` 分支）；`__DAV_310R6__`（910-55 / 310R6）子型号不支持 FixPipe 反量化，走矢量核软件反量化路径。本文如无特殊说明，「arch35」指 DAV_3510 主平台。
>
> FixPipe 是 arch35 上区别于矢量核软件反量化的**第二条反量化通路**——无需 AIV 参与，weight 保持低比特进 L0B，MMAD 做定点乘累加，反量化在 L0C→GM 输出阶段由硬件一次完成。理解 FixPipe 是理解 arch35「高吞吐定点 GEMM」路径的关键。
>
> 相关源码位置：
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`：ASW 路径（FixPipe 反量化主入口，`SetQuantScalar/SetQuantVector`、`Iterate`、`GetTensorC`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`：ASW 块（`WINDOW_LEN=4` 滑动窗、zig-zag N 反转、`offsetScale=nOffset`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`：IterBatch 路径（`CalcMmWithBatch`、`IterateBatch`，**不调用 `SetSingleShape`**）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`：IterBatch 块（`L0C_SIZE_256K` batch 约束、广播轴判定、`offsetScale=0`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：arch35 主入口，三层 `#if`/`#elif`/`#else` 分派（FixPipe 在 `#else` 分支 `:286`，受 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` + `__CUBE_S8S4_S4S4__` 宏守卫）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：FixPipe 路径 tiling key 约束（`:588-607`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`：`WeightQuantBatchMatmulV2ASWTilingDataParams`（ASW 与 IterBatch 共用）
> - `op_kernel/arch35/tool_arch35.h`：同步 flag、`L1_SIZE`、`C0_SIZE_B8`
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h`：输出量化路径（`SetQuantScalar/SetQuantVector` `:151-157`、`quantScaleValue_` 初始化 `:405`、`GetTensorC` `:410-422`）
> - `op_kernel/fixpipe/`：寄存器级 FixPipe 参考实现（910B / arch220，`Stage1` weight×diag→L0C→FixPipe dequant、`Stage2` A×weightFP16→L0C→Fixpipe to GM）

---

## 1. FixPipe 是什么

### 1.1 硬件定位

arch35 的 AI Core（立方体核 AIC + 矢量核 AIV）中，**FixPipe（FIXP）是 Cube 核（AIC）内部的第三条执行管道**，位于 MMAD 之后，负责把 L0C 中的累加结果「修整（fix）」后写回 GM 或 UB：

```
Cube 核（AIC）内部：
  MTE1 (L1→L0A/L0B) ──▶ MMAD (L0A×L0B→L0C) ──▶ FIXP (L0C→GM / L0C→UB)
                                                     │
                                                     ├── 类型转换（FP32→FP16/BF16，INT32→FP16/BF16/INT8）
                                                     ├── 反量化（×scale，VDEQF16）
                                                     ├── 量化（×scale，输出 INT8）
                                                     ├── bias 累加
                                                     └── 写回 GM / UB
```

| 管道 | 全称 | 功能 | 涉及存储 |
|---|---|---|---|
| **MTE1** | Memory Transfer Engine 1 | L1 → L0A / L1 → L0B 搬运 | L1（源）、L0A/L0B（目的） |
| **MMAD** | Matrix Multiply-Accumulate | L0A × L0B → L0C 矩阵乘加 | L0A/L0B（源）、L0C（目的） |
| **FIXP** | FixPipe | L0C → GM / L0C → UB 写回（含硬件反量化、量化、bias 累加、类型转换） | L0C（源）、GM/UB（目的） |

> FixPipe 是 Cube 核的「输出后处理」单元。MMAD 产生的 L0C 累加结果不能直接被 GM 读取，必须经 FixPipe 完成类型转换与可选的反量化/量化/bias 后才能落盘。L0A/L0B/L0C 由 `MatmulImpl` 库托管，开发者通过 `GetTensorC` / `IterateBatch` 等 API 间接触发 FIXP。

### 1.2 FixPipe 的两类用途

本算子中 FixPipe 承担两种截然不同的「乘 scale」语义，**硬件单元相同，配置语义不同**：

| 用途 | 触发路径 | scale 来源 | B 进 L0B 时类型 | L0C 类型 | y 输出类型 | 语义 |
|---|---|---|---|---|---|---|
| **输入反量化**（AntiQuant） | ASW / IterBatch | `antiquantScale` | INT8/INT4（低比特） | INT32 | FP16/BF16 | 把定点 MMAD 的 INT32 结果乘 scale 恢复为浮点 |
| **输出量化**（Quant） | N-first BasicBlock（int8 输出） | `quantScale` | FP16/BF16（已反量化） | FP32 | INT8 | 把浮点结果乘 scale 压缩为 INT8 |

> **核心区别**：输入反量化是「先定点乘累加，输出时再反量化」（B 保持低比特，吞吐高）；输出量化是「先浮点乘累加，输出时再量化」（B 已是浮点，精度高）。两者复用同一套 `SetQuantScalar/SetQuantVector` API 与 FixPipe 硬件单元，仅 scale 来源与 B 类型不同。

本文档聚焦于 **FixPipe 硬件反量化**（输入反量化），这是 arch35 上 FixPipe 的主要且独特的用法。

---

## 2. FixPipe 硬件反量化算法（`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`）

### 2.1 核心思想：先乘再反量化

矢量核软件反量化是「先反量化再乘」（AIV 把 weight 在 UB 内恢复为 FP16 再送 L0B，MMAD 做浮点乘累加）。FixPipe 硬件反量化反过来——**先定点乘累加，再在输出阶段一次性反量化**：

$$
\text{L0C} = \sum_k x_{fp16} \times w_{int8/int4} \quad (\text{定点 MMAD，结果 INT32})
$$

$$
y_{fp16} = \text{FixPipe}\Big( \text{L0C}_{int32} \times \text{antiquantScale} \Big) + \text{bias}
$$

weight **全程保持低比特**（INT8/INT4）进入 L0B，MMAD 做 `INT8×FP16→INT32` 的混合精度乘累加，反量化推迟到 L0C→GM 阶段由 FixPipe 硬件乘 scale 完成。

### 2.2 数据流

```
GM(weight INT8/INT4) ──MTE2──▶ L1B ──MTE1──▶ L0B(INT8/INT4) ──┐
                                                                ├──MMAD──▶ L0C(INT32) ──FIXP(×scale, +bias)──▶ GM(y FP16/BF16)
GM(x FP16) ────────────MTE2──▶ L1A ──MTE1──▶ L0A(FP16) ───────┘
                                                          ▲
                              GM(antiquantScale uint64) ──┘ SetQuantScalar/SetQuantVector 配置
```

关键点：
1. **A/B 均为 `TPosition::GM`**：库内部全权管理 GM→L2→L1→L0A/L0B 的完整搬运（与 RegBase/BasicBlock 的 `TPosition::TSCM` 不同）。
2. **B 为 `wType`（低比特）**：不经过 AIV 反量化，直接以 INT8/INT4 进 L0B。
3. **scale 在 FIXP 阶段应用**：`SetQuantScalar/SetQuantVector` 把 scale 配置进 FixPipe 硬件寄存器，L0C→GM 时每个元素乘 scale。
4. **AIC_ONLY**：AIV 不参与，`Process()` 开头 `if ASCEND_IS_AIV { return; }` 直接跳过。

### 2.3 与矢量核反量化的对比

| 维度 | 矢量核软件反量化 | FixPipe 硬件反量化 |
|---|---|---|
| `ALGORITHM` | `WQBMMV2_ALGO_VECTOR_ANTIQUANT` (0) | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) |
| 执行单元 | AIV（V 管道） | AIC（FIXP 管道） |
| B 进 L0B 类型 | FP16/BF16（已反量化） | INT8/INT4（保持低比特） |
| MMAD 类型 | FP16×FP16→FP32 | INT8×FP16→INT32 |
| 反量化时机 | B 进 L0B 之前（AIV UB 内） | L0C 出 GM 时（FixPipe 硬件） |
| 反量化粒度 | PerTensor/PerChannel/PerGroup/MX | **仅 PerTensor/PerChannel** |
| offset 支持 | ✓ | ✗（`HAS_ANTIQUANT_OFFSET` 恒 0） |
| weight 格式 | ND / NZ | **仅 ND**（`IS_WEIGHT_NZ` 恒 0） |
| AIV 参与 | 是 | **否**（AIC_ONLY） |
| SOC 要求 | `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16` | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` |
| 编译宏 | — | `__CUBE_S8S4_S4S4__` |
| 精度 | 高 | 受定点累加影响 |
| 吞吐 | 受 AIV 反量化带宽限制 | **高**（weight 不膨胀，无 AIV 瓶颈） |

> **为什么 FixPipe 不支持 PerGroup/MX？** PerGroup 需要沿 K 维逐组切换 scale，而 FixPipe 硬件在 L0C→GM 阶段只能配置一个标量（PerTensor）或沿 N 的向量（PerChannel）scale，无法沿 K 维切换。故 PerGroup/MX 只能走矢量核路径。
>
> **为什么 FixPipe 不支持 offset？** FixPipe 硬件的 L0C→GM 后处理只支持「乘 scale + 加 bias」，没有「乘 scale 前先加 offset」的通路。反量化公式 $w_{dequant} = (w + offset) \times scale$ 中的 offset 项在定点路径下无法折叠进 MMAD，故 `HAS_ANTIQUANT_OFFSET` 恒为 0。

---

## 3. scale 配置：`SetQuantScalar` / `SetQuantVector`

### 3.1 两个 API

FixPipe 反量化的核心是 `matmul::MatmulImpl` 的两个 scale 配置 API（`adaptive_sliding_window.h:207-223`）：

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    mm_.SetQuantScalar(block_.offset_.scaleScalar);              // 标量 scale：整个 L0C 乘同一 scale
} else {
    mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]); // 向量 scale：每 N 列乘对应 scale
}
mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);             // 可选 bias
mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);        // B 为 wType（INT8/INT4），未反量化
mm_.Iterate();
mm_.GetTensorC(cGlobal_[block_.offset_.offsetC]);                // 触发 FixPipe L0C→GM，硬件反量化
```

| API | 反量化粒度 | scale 形状 | 行为 |
|---|---|---|---|
| `SetQuantScalar(scalar)` | PerTensor | 标量 `(1,)` | L0C 每个元素乘同一 scale |
| `SetQuantVector(vec)` | PerChannel | 向量 `(N,)` | L0C 第 n 列乘 scale[n] |

### 3.2 uint64 位模式巧思（type-punning）

FixPipe 路径的 `antiquantScale` 在 host 侧以 **UINT64 / INT64** 类型下发，而非 FP16/BF16。kernel 侧将其位模式（bit pattern）按 64 位整数直接读入，写入 FixPipe 硬件寄存器（`adaptive_sliding_window.h:118`）：

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale);
} else {
    scaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);
}
```

- **PerTensor**：`scaleScalar`（`uint64_t`）持有 FP16/BF16 scale 的位模式，通过 `SetQuantScalar` 写入 FixPipe 标量寄存器。
- **PerChannel**：`scaleGlobal_`（`GlobalTensor<uint64_t>`）按 N 轴排列，`offsetScale = nOffset`（`asw_block.h:181`），通过 `SetQuantVector` 写入 FixPipe 向量寄存器。

> **为什么要 type-punning？** FixPipe 硬件寄存器按 64 位整数寻址，把 FP16/BF16 scale 的位模式当作 uint64 读取可避免一次类型转换的 scalar 开销，直接 DMA 进寄存器。这是「把浮点位模式当整数搬运」的常见技巧。`scaleScalar` 字段类型为 `uint64_t`（`asw_block.h:53`）。

### 3.3 `SetQuantScalar/SetQuantVector` 的双重语义

同一对 API 在两条路径下语义不同，但硬件单元相同：

| 路径 | scale 来源 | B 类型 | L0C 类型 | y 类型 | 语义 |
|---|---|---|---|---|---|
| **ASW / IterBatch**（FixPipe 反量化） | `antiquantScale` | INT8/INT4 | INT32 | FP16/BF16 | 输入反量化 |
| **N-first BasicBlock**（int8 输出） | `quantScale` | FP16/BF16 | FP32 | INT8 | 输出量化 |

输出量化场景见 `cube_compute.h:151-157`：当 `yType == int8_t`，L0C 累加完成后，FixPipe 在写回 GM 时对 L0C 结果做量化（`C_int8 = C_fp32 * quantScale`）。

- `quantScaleValue_`（PerTensor 标量）在 `Init` 时从 GM 读取首元素：`quantScaleValue_ = quantScaleGlobal_.GetValue(0)`（`cube_compute.h:405`）。
- `quantScaleGlobal_`（PerChannel 向量）在 `Init` 时绑定 GM：`quantScaleGlobal_.SetGlobalBuffer(quantScale)`（`cube_compute.h:321`）。
- 输出量化使用 `mmObj_.GetTensorC(yGlobal_[outOffset])`（`cube_compute.h:414`）触发 FixPipe L0C→GM 写回，库内部按 `quantPre` 模式做 FP32→INT8 转换。

---

## 4. ASW 路径（Adaptive Sliding Window）

ASW 用于**非 batch（或 batch=1）的 FixPipe 反量化**，是 FixPipe 反量化的主力路径。源码：`op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`。

### 4.1 类骨架与 MatmulConfig

```cpp
constexpr MatmulConfig MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG = GetMDLConfig(false, false, 0, false, false, false, true);

class WeightQuantBatchMatmulV2ASWKernel {
    matmul::MatmulImpl<aType, bType, cType, biasMatmulType, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG> mm_;
    WeightQuantBmmAswBlock block_;
    GlobalTensor<uint64_t> scaleGlobal_;
    // ...
};
```

- **`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG`**（`:59,92`）：`GetMDLConfig` 最后一个参数 `true` 打开 unit flag，FixPipe 反量化所需——它让库在 FIXP 阶段正确应用 `SetQuantScalar/SetQuantVector` 配置的 scale。
- **A/B/C 均为 `TPosition::GM`**（`:88-90`）：库全权托管 GM→L0 搬运。
- **`mm_.SetSubBlockIdx(0)`**（`:106`）：AIC_ONLY 单子核。

### 4.2 AIC_ONLY 守卫

`Init`（`:96-108`）与 `Process`（`:132-146`）开头均有：

```cpp
if ASCEND_IS_AIV {
    return;
}
```

AIV 子核直接返回，只有 AIC 执行 FixPipe 反量化逻辑。任务比在主入口设为 `KERNEL_TYPE_AIC_ONLY`（`weight_quant_batch_matmul_v2.cpp:150`）。

### 4.3 scale 加载（`UpdateGlobalAddr`，`:111-130`）

```cpp
if constexpr (antiQuantType == QuantType::PER_TENSOR) {
    block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale);   // 标量：位模式读入
} else {
    scaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)antiquantScale);     // 向量：绑定 GM
}
aGlobal_.SetGlobalBuffer((__gm__ xType*)x);
bGlobal_.SetGlobalBuffer((__gm__ wType*)weight);
cGlobal_.SetGlobalBuffer((__gm__ yType*)y);
if (tiling_->matmulTiling.isBias) {
    biasGlobal_.SetGlobalBuffer((__gm__ biasType*)bias);
}
```

### 4.4 滑动窗（`asw_block.h`）

ASW 的「滑动窗」是一种 **M-N tile 的调度策略**，提升 L2 cache 局部性：

- **`WINDOW_LEN = 4`**（`asw_block.h:77`）：窗口长度 4，即 4 行 M 为一组。
- **`mCoreNum = Min(WINDOW_LEN, mCnt)`**（`:97`）：每组的 M 行数。
- **zig-zag N 反转**（`UpdateBasicIndex`，`:102-120`）：奇数行 N 方向反转，相邻行的 N tile 访问方向交替，使 weight 在 L2 的复用最大化：

```cpp
if (rowIdx & 1) {
    params_.nIndex = params_.nCnt - 1 - params_.nIndex;   // 奇数行 N 反转
}
```

- **`mBaseTail / nBaseTail`**（`:93-94`）：M/N 尾块大小。
- **尾块再切分**（`UpdateBlockParams`，`:122-152`）：最后一轮（`roundIdx == round - 1`）按 `mTailTile × nTailTile` 再切分，把尾块分配给多核。

### 4.5 主循环（`ComputeBasicOptiLoop`，`:148-164`）

```cpp
for (uint64_t roundIndex = 0; roundIndex < block_.params_.round; ++roundIndex) {
    block_.UpdateBasicIndex(roundIndex);
    block_.UpdateBlockParams(roundIndex);
    if (block_.params_.singleCoreM == 0 || block_.params_.singleCoreN == 0) {
        continue;
    }
    mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN, tiling_->matmulTiling.Ka);
    block_.CalcGMOffset<aTrans, bTrans, CubeFormat::ND>();
    SetMMParaAndCompute();   // 见 §3.1
}
```

每个 round 处理一个 (M, N) tile：设 single shape → 算 GM 偏移 → 配置 scale + Iterate + GetTensorC。

### 4.6 batch>1 的处理（`ComputeBmmOptiLoop`，`:167-205`）

当 `batchC > 1`，ASW 退化为 4D 嵌套循环（`batchC1 × batchC2 × batchC3 × batchC4`），每个 batch 组合调一次 `ComputeBasicOptiLoop`：

```cpp
for (b1) for (b2) for (b3) for (b4) {
    block_.offset_.batchCOffset = ...;
    block_.offset_.batchAOffset = ...;
    block_.offset_.batchBOffset = ...;
    block_.ResetAddressOffsets();
    ComputeBasicOptiLoop();
}
```

> 注意：ASW 的 batch 处理是「逐 batch 调 Iterate」，每个 batch 独立做一次完整 GEMM + FixPipe 反量化。这与 IterBatch 的「多 batch 一次 IterateBatch」不同。

### 4.7 GM 偏移计算（`CalcGMOffset`，`asw_block.h:160-188`）

```cpp
offset_.offsetA = aTrans ? mOffset : mOffset * Ka;     // + batchAOffset * M * Ka
offset_.offsetB = bTrans ? nOffset * Kb : nOffset;     // + batchBOffset * N * Kb
offset_.offsetC = mOffset * N + nOffset;               // + batchCOffset * M * N
offset_.offsetScale = nOffset;                          // PerChannel scale 按 N 索引
offset_.offsetBias = nOffset;                           // bias 按 N 索引（可选 + batchCOffset * N）
```

- `offsetScale = nOffset`：PerChannel scale 沿 N 轴排列，第 n 列用 scale[n]。
- `offsetBias = nOffset`：bias 同样沿 N 轴。

---

## 5. IterBatch 路径（多 batch FixPipe 反量化）

IterBatch 用于 **batch matmul 的 FixPipe 反量化**，用 `mm_.IterateBatch()` 替代 `mm_.Iterate()` + `GetTensorC()`，一次处理多 batch。源码：`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`。

### 5.1 与 ASW 的关键差异

| 维度 | ASW | IterBatch |
|---|---|---|
| 输出 API | `Iterate()` + `GetTensorC()` | `IterateBatch()`（一次多 batch） |
| batch 处理 | 逐 batch 调 Iterate | 多 batch 聚合到 L0C，一次 FIXP 写回 |
| MatmulConfig | `MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG` | `MM_CFG_MULTI_BATCH` / `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` |
| `SUB_ALGORITHM` | `ASW` (4) | `ITERATE_BATCH` (6) / `ITERATE_BATCH_NO_BATCH_OUT` (8) |
| L0C 优化 | 无 | **NBatchOut**（L0C 容纳多 batch） |
| `SetSingleShape` | ✓（每 tile 设 `singleCoreM/N`） | ✗（用 `matmulTiling` 完整 M/N，库内部 tile） |
| M/N 切分 | kernel 显式切 tile（`mCnt × nCnt`） | 不切（完整 M×N，仅 batch 维循环） |
| `offsetScale` | `nOffset`（随 N tile 移动） | `0`（恒定，完整 N） |
| `offsetBias` | `nOffset`（+ 可选 batch） | `0`（恒定） |
| 滑动窗 / zig-zag | ✓（`WINDOW_LEN=4`） | ✗ |

### 5.2 MatmulConfig

主入口（`weight_quant_batch_matmul_v2.cpp:67-71`）定义两种 batch 配置：

```cpp
constexpr MatmulBatchParams batchParams{false, BatchMode::BATCH_LESS_THAN_L1, false, BatchOutMode::MULTI_BATCH};
constexpr MatmulConfig MM_CFG_MULTI_BATCH = GetMMConfig<configMode>(batchParams);

constexpr MatmulBatchParams batchParamsNoBatchOut{false, BatchMode::BATCH_LESS_THAN_L1, false,
                                                  BatchOutMode::SINGLE_BATCH};
constexpr MatmulConfig MM_CFG_MULTI_BATCH_NO_BATCH_OUT = GetMMConfig<configMode>(batchParamsNoBatchOut);
```

- `MM_CFG_MULTI_BATCH`（`BatchOutMode::MULTI_BATCH`）：多 batch 输出，对应 `ITERATE_BATCH` (6)。
- `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`（`BatchOutMode::SINGLE_BATCH`）：单 batch 输出，对应 `ITERATE_BATCH_NO_BATCH_OUT` (8)。

### 5.3 `CalcMmWithBatch`（`iterbatch.h:134-154`）

```cpp
for (uint64_t loopIndex = 0; loopIndex < block_.params_.loopTimes; loopIndex++) {
    if constexpr (antiQuantType == QuantType::PER_TENSOR) {
        mm_.SetQuantScalar(block_.offset_.scaleScalar);
    } else {
        mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);
    }
    block_.GetMultiBatchInfo(loopIndex);
    block_.CalcGMOffset();
    if (block_.tilingData_->matmulTiling.isBias) {
        mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
    }
    mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
    mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
    mm_.SetBatchNum(block_.params_.batchANum, block_.params_.batchBNum);
    mm_.IterateBatch(cGlobal_[block_.offset_.offsetC], false, 0, false,
                     block_.params_.singleASize, block_.params_.singleBSize);
}
```

- `SetBatchNum(batchANum, batchBNum)`：设置本次 `IterateBatch` 要处理的 A/B batch 数。
- `IterateBatch(cGm, ...)`：一次调用处理多个 batch 的 MMAD，结果并排存于 L0C，**一次 FIXP 写回 GM**。
- **注意**：IterBatch **不调用 `SetSingleShape`**（对比 ASW 的 `mm_.SetSingleShape(singleCoreM, singleCoreN, Ka)`）。IterBatch 使用 `matmulTiling` 中的完整 M/N/Ka，由库内部按 `baseM/baseN` 自行 tile；`singleASize = M×Ka`、`singleBSize = N×Kb`（`iterbatch_block.h:95-98`）作为每个 batch 的 GM 步长传给 `IterateBatch`。

### 5.4 NBatchOut 优化（`iterbatch_block.h:104-106`）

```cpp
constexpr uint64_t L0C_SIZE_256K = 256 * 1024UL;

params_.nBatchOutNum = Min(L0C_SIZE_256K / (tilingData_->matmulTiling.baseM *
                                            tilingData_->matmulTiling.baseN *
                                            tilingData_->matmulTiling.dbL0C * sizeof(int32_t)),
                           static_cast<uint64_t>(tilingData_->matmulTiling.BatchNum));
```

- **`L0C_SIZE_256K = 256KB`**：L0C 总容量。
- **单个 batch 的 L0C 占用** = `baseM × baseN × dbL0C × sizeof(int32_t)`（INT32 结果）。
- **`nBatchOutNum`** = L0C 能容纳的 batch 数与总 batch 数取 min。
- **意义**：多个 batch 的 MMAD 结果并排存于 L0C，一次 FIXP 写回 GM，**减少 L0C→GM 的写回次数**，提升效率。这要求 L0C 能容纳多个 `baseM × baseN` 的 INT32 结果。

### 5.5 广播轴判定（`iterbatch_block.h:123-164`）

batch matmul 中 A 和 B 的 batch 维度可能不同（如 A batch=1，B batch=N，需广播）。`UpdateBatchInfo` 比较 `batchA1..4` 与 `batchB1..4` 各维，确定广播轴：

```cpp
constexpr uint8_t NO_NEED_BROADCAST = 0;
constexpr uint8_t A_NEED_BROADCAST = 1;
constexpr uint8_t B_NEED_BROADCAST = 2;
```

- 从最内维 `batch4` 向外逐维比较，找到第一个不等的维度。
- `broadcastFlag` 标记 A 还是 B 需要广播。
- `iterBatch1/2/3` 为三重循环界（`Process()` 中 `for (b1) for (b2) for (b3)`），`innerBatchNum` 为内层 batch 数。

### 5.6 GM 偏移与 scale/bias 偏移（`iterbatch_block.h:231-254`）

IterBatch 的 `CalcGMOffset` 与 ASW 有一个**关键差异**——scale 与 bias 的偏移恒为 0：

```cpp
offset_.offsetScale = 0;   // 恒 0（iterbatch_block.h:252）
offset_.offsetBias = 0;    // 恒 0（iterbatch_block.h:253）
```

| 路径 | `offsetScale` | `offsetBias` | 原因 |
|---|---|---|---|
| **ASW** | `nOffset`（沿 N tile 移动） | `nOffset`（+ 可选 batchCOffset×N） | ASW 显式沿 M/N 切 tile，每个 tile 的 N 起点不同，须按 N 索引 scale/bias |
| **IterBatch** | `0`（恒定） | `0`（恒定） | IterBatch 每次 `IterateBatch` 处理完整 M×N（库内部按 `baseM/baseN` 自行 tile），不沿 N 显式切分，scale/bias 向量始终从起始读取 |

> **为何 IterBatch 的 scale 偏移恒 0？** IterBatch 路径不调用 `SetSingleShape`，库使用 `matmulTiling` 中的完整 M/N/Ka。每个 batch 的 GEMM 覆盖整个 N 维，PerChannel scale 向量长度 = N，始终从 `scaleGlobal_[0]` 起读完整向量。这与 ASW「逐 N tile 读取 scale[nOffset:nOffset+baseN]」形成对比——ASW 由 kernel 显式管理 N tile，IterBatch 由库内部管理。

### 5.7 `Process` 流程（`iterbatch.h:111-132`）

```cpp
if (blockIdx_ >= block_.tilingData_->matmulTiling.usedCoreNum) { return; }
if (block_.params_.innerBatchNum == 0) {
    block_.offset_.batchCOffset = 0;
    CalcMmWithBatch();                                    // 无广播：单循环
} else {
    for (b1) for (b2) for (b3) {
        block_.GetBroadcastBatchOffset(b1, b2, b3);
        CalcMmWithBatch();                                // 有广播：三重循环
    }
}
```

---

## 6. Tiling Key 约束

### 6.1 FixPipe 路径的 tiling key（`arch35_tiling_key.h:588-607`）

FixPipe 反量化路径的 tiling key 在 `arch35_tiling_key.h:588-607` 定义，约束如下：

| 字段 | 允许值 | 说明 |
|---|---|---|
| `KERNEL_TYPE` | `AIC_ONLY` | 无 AIV 配对 |
| `SOC_VERSION_TYPE` | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` (3) | 须支持 INT8/INT4 定点 MMAD |
| `SUB_SOC_VERSION_TYPE` | `WQBMMV2_DEFAULT` | — |
| `ALGORITHM` | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) | FixPipe 硬件反量化 |
| `SUB_ALGORITHM` | `ASW` (4) / `ITERATE_BATCH` (6) / `ITERATE_BATCH_NO_BATCH_OUT` (8) | 三条子路径 |
| `TEMPLATE_CUSTOM` | `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2` | 固定模板 |
| `TRANS_A` / `TRANS_B` | 0 / 1 | 支持转置组合 |
| `ANTIQUANT_TYPE` | `PER_TENSOR` (1) / `PER_CHANNEL` (2) | **不支持 PerGroup/MX** |
| `QUANT_TYPE` | `PER_TENSOR` (1) / `NONE` (0) | 输出量化粒度 |
| `HAS_ANTIQUANT_OFFSET` | 0 | **恒 0**，FixPipe 不支持 offset |
| `HAS_BIAS` | 0 / 1 | bias 可选 |
| `IS_BIAS_FP32` | 0 | bias 非 FP32 |
| `IS_WEIGHT_NZ` | 0 | **恒 0**，weight 须 ND |
| `TILING_STRUCT` | `WeightQuantBatchMatmulV2ASWTilingDataParams` | ASW 与 IterBatch 共用 |

### 6.2 编译宏守卫

FixPipe 路径受**两层宏**联合守卫：

**第一层：`__FIXED_POINT_ONLY_CUBE_TO_L0C__`（路径分派守卫）**

`weight_quant_batch_matmul_v2.cpp` 的主入口按三段 `#if`/`#elif`/`#else` 分派，FixPipe 路径位于 `#else` 分支：

```cpp
#if !defined(__DAV_310R6__) && !__FIXED_POINT_ONLY_CUBE_TO_L0C__   // 行 30：矢量核反量化（主 arch35）
    ... KERNEL_TYPE_MIX_AIC_1_2，RegBase / BasicBlock / CustomWeightNz ...
#elif defined(__DAV_310R6__)                                        // 行 177：矢量核反量化（910-55 / 310R6）
    ... KERNEL_TYPE_MIX_AIC_1_1，BasicBlock ...
#else                                                               // 行 286：FixPipe 反量化（主 arch35，定点 only）
    ... KERNEL_TYPE_AIC_ONLY，ASW / IterBatch ...
#endif
```

- `#else` 分支激活条件：`__DAV_310R6__` **未定义** 且 `__FIXED_POINT_ONLY_CUBE_TO_L0C__` **已定义**。
- 即 FixPipe 反量化专用于 **DAV_3510 主平台**（Ascend 950PR / 950DT / V100），不适用于 `__DAV_310R6__`（910-55 / 310R6）子型号（后者走矢量核反量化）。
- `__FIXED_POINT_ONLY_CUBE_TO_L0C__` 表示该 SOC 的 Cube 核只支持定点结果写 L0C（INT32），浮点结果须由 FixPipe 后处理恢复。

**第二层：`__CUBE_S8S4_S4S4__`（头文件与分派宏守卫）**

```cpp
#if __CUBE_S8S4_S4S4__                                    // 行 58：包含 ASW / IterBatch 头文件
#include "weight_quant_batch_matmul_v2_adaptive_sliding_window.h"
#include "weight_quant_batch_matmul_v2_iterbatch.h"
#endif
...
#if __CUBE_S8S4_S4S4__                                    // 行 117：定义 ASW / IterBatch 分派宏
#define INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL(...)      ...
#define INVOKE_WEIGHT_QUANT_BMM_ITERBATCH_IMPL(...)    ...
#endif
```

`__CUBE_S8S4_S4S4__` 表示 SOC 支持 `INT8×INT8→INT32` 与 `INT4×INT4→INT32` 的定点 MMAD。两层宏同时成立时，FixPipe 反量化路径才被编译进 kernel。

> **宏关系小结**：`__FIXED_POINT_ONLY_CUBE_TO_L0C__` 决定「走哪条反量化通路」（矢量核 vs FixPipe），`__CUBE_S8S4_S4S4__` 决定「FixPipe 定点 MMAD 是否可用」。两者均由编译工具链根据目标 SOC 自动定义，开发者无需手动设置。

### 6.3 路径选择（batch 维度）

- **batch=1 或非 batch** → ASW（`SUB_ALGORITHM = ASW`）。
- **batch>1 且需多 batch 聚合输出** → IterBatch（`SUB_ALGORITHM = ITERATE_BATCH`）。
- **batch>1 但单 batch 输出** → IterBatch NoBatchOut（`SUB_ALGORITHM = ITERATE_BATCH_NO_BATCH_OUT`）。

### 6.4 ASW 分派变体（`weight_quant_batch_matmul_v2.cpp:292-451`）

主入口为 ASW 路径定义了 **16 个 `if constexpr` 分派分支**（`:292-451`），覆盖 `TRANS_A × TRANS_B × ANTIQUANT_TYPE × HAS_BIAS` 的组合。每个分支以 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL` 宏实例化 `WeightQuantBatchMatmulV2ASWKernel` 模板：

| TRANS_A | TRANS_B | ANTIQUANT_TYPE | HAS_BIAS | cpp 行号 |
|---|---|---|---|---|
| false | false | PER_TENSOR | false | `:299-301` |
| false | false | PER_CHANNEL | false | `:302-311` |
| true  | true  | PER_TENSOR | true  | `:312-321` |
| true  | true  | PER_TENSOR | false | `:322-331` |
| true  | true  | PER_CHANNEL | true  | `:332-341` |
| true  | true  | PER_CHANNEL | false | `:342-351` |
| false | false | PER_TENSOR | true  | `:352-361` |
| false | true  | PER_TENSOR | true  | `:362-371` |
| true  | false | PER_TENSOR | true  | `:372-381` |
| false | true  | PER_TENSOR | false | `:382-391` |
| true  | false | PER_TENSOR | false | `:392-401` |
| false | false | PER_CHANNEL | true  | `:402-411` |
| false | true  | PER_CHANNEL | true  | `:412-421` |
| true  | false | PER_CHANNEL | true  | `:422-431` |
| false | true  | PER_CHANNEL | false | `:432-441` |
| true  | false | PER_CHANNEL | false | `:442-451` |

> 所有分支的 `QUANT_TYPE` 均为 `PER_TENSOR`、`HAS_ANTIQUANT_OFFSET` 均为 `false`、`IS_BIAS_FP32` 均为 `false`、`IS_WEIGHT_NZ` 均为 `false`——这与 §6.1 的 tiling key 约束一致。

### 6.5 IterBatch 分派变体（`weight_quant_batch_matmul_v2.cpp:452-476`）

IterBatch 路径定义 **4 个分派分支**，按 `SUB_ALGORITHM × ANTIQUANT_TYPE` 组合，`MatmulConfig` 由 `mmCfg` 模板参数注入：

| SUB_ALGORITHM | ANTIQUANT_TYPE | MatmulConfig | cpp 行号 |
|---|---|---|---|
| `ITERATE_BATCH` | PER_TENSOR | `MM_CFG_MULTI_BATCH` | `:452-457` |
| `ITERATE_BATCH` | PER_CHANNEL | `MM_CFG_MULTI_BATCH` | `:458-463` |
| `ITERATE_BATCH_NO_BATCH_OUT` | PER_TENSOR | `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` | `:464-469` |
| `ITERATE_BATCH_NO_BATCH_OUT` | PER_CHANNEL | `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` | `:470-475` |

> IterBatch 分支的约束检查较 ASW 宽松——仅校验 `SOC_VERSION_TYPE`、`SUB_ALGORITHM`、`ANTIQUANT_TYPE` 三个字段，其余字段（`TRANS_A/B`、`HAS_BIAS` 等）通过 `static_cast<bool>(TRANS_A)` 动态传入模板，不再逐组合枚举。

---

## 7. Tiling Data 结构

### 7.1 `WeightQuantBatchMatmulV2ASWTilingDataParams`（`arch35_tiling_data.h:86-95`）

ASW 与 IterBatch **共用**此 tiling data 结构：

```cpp
struct WeightQuantBatchMatmulV2ASWTilingDataParams {
    uint32_t hasBias = 0;       // 预留字段（未使用），见下方说明
    uint32_t mTailTile = 0;     // M 尾块再切分数
    uint32_t nTailTile = 0;     // N 尾块再切分数
    uint32_t reserved1 = 0;
    AscendC::tiling::TCubeTiling matmulTiling;   // 库托管 tiling（baseM/baseN/baseK/dbL0C/BatchNum 等）
    WeightQuantBatchMatmulV2BatchParams params;  // batch 维度
};
```

> **`hasBias` 字段 vs `matmulTiling.isBias`**：结构体中的 `hasBias` 字段（源码注释「预留参数，当前不支持有 Bias 的场景」，`arch35_tiling_data.h:88`）**当前未被 kernel 代码读取**，是历史遗留的预留位。**bias 的实际开关由 `matmulTiling.isBias` 控制**——`adaptive_sliding_window.h:127` 与 `iterbatch.h:105` 均以 `tiling_->matmulTiling.isBias` 判断是否 `SetGlobalBuffer(bias)` 与 `SetBias(...)`。因此 FixPipe 路径**支持 bias**（tiling key `HAS_BIAS` 可为 0 或 1，见 §6.1），只是不通过结构体顶部的 `hasBias` 字段传递。

### 7.2 `WeightQuantBatchMatmulV2BatchParams`（`arch35_tiling_data.h:66-84`）

```cpp
struct WeightQuantBatchMatmulV2BatchParams {
    uint64_t batchA, batchB, batchC;          // A/B/C 总 batch
    uint64_t batchA1, batchA2, batchA3, batchA4;   // A 的 4D 分解
    uint64_t batchB1, batchB2, batchB3, batchB4;   // B 的 4D 分解
    uint64_t batchC1, batchC2, batchC3, batchC4;   // C 的 4D 分解
    uint64_t biasWithBatch = 0;               // bias 是否随 batch 变化
};
```

- batch 4D 分解用于 IterBatch 的广播轴判定（`UpdateBatchInfo` 逐维比较 `batchA1..4` vs `batchB1..4`）。
- `biasWithBatch`：bias 是否随 batch 偏移（`asw_block.h:184-186`）。

### 7.3 `TCubeTiling` 关键字段

FixPipe 路径依赖库托管的 `TCubeTiling`，关键字段：

| 字段 | 含义 | FixPipe 用法 |
|---|---|---|
| `M / N / Ka / Kb` | 矩阵形状 | GM 偏移计算 |
| `baseM / baseN` | 单 tile 形状 | L0C 占用、NBatchOut 计算 |
| `dbL0C` | L0C 双缓冲数 | NBatchOut 计算 |
| `BatchNum` | batch 数 | NBatchOut 上界 |
| `usedCoreNum` | 使用核数 | 核循环界 |
| `isBias` | 是否有 bias | `SetBias` 条件 |

---

## 8. 寄存器级 FixPipe 原语参考（`op_kernel/fixpipe/`）

> ⚠️ 本节的 `op_kernel/fixpipe/` 目录是 **910B（arch220，`__CCE_AICORE__ == 220`）平台**的**寄存器级手写 FixPipe 实现**，**不在 arch35 编译范围内**（`CMakeLists.txt` 仅编译 `arch35/weight_quant_batch_matmul_v2.cpp`）。但它清晰地展示了 FixPipe 硬件原语（`SetFixPipeConfig`、`DataCopyCO12Dst`、`Fixpipe`、`QuantMode_t::VDEQF16/F322F16`）的工作方式，对理解 arch35 库托管 FixPipe 的底层机制极具参考价值。

arch35 的 ASW/IterBatch 路径通过 `MatmulImpl` 库**间接**驱动 FixPipe（`SetQuantScalar/SetQuantVector` + `GetTensorC`/`IterateBatch`），库内部隐藏了 FixPipe 的寄存器配置。`op_kernel/fixpipe/` 则**直接手写** FixPipe 指令，把反量化拆成两个 Stage。

### 8.1 两阶段 FixPipe 反量化（`weight_quant_batch_matmul_v2_fixpipe.h`）

该实现用 **对角阵（diag）技巧** 把 weight 的反量化折叠进两次 MMAD + FixPipe：

**Stage 1**（`weight_quant_batch_matmul_v2_fixpipe_stage1.h`）：weight × 对角阵 → L0C INT32 → FixPipe 反量化为 weight_FP16

$$
\text{weight}_{fp16} = \text{FixPipe}_{\text{VDEQF16}}\Big( \text{weight}_{int8} \times \text{diag} + \text{antiquantOffset} \Big) \times \text{antiquantScale}
$$

**Stage 2**（`weight_quant_batch_matmul_v2_fixpipe_stage2.h`）：A × weight_FP16 → L0C FP32 → Fixpipe 输出 y_FP16

$$
y_{fp16} = \text{FixPipe}_{\text{F322F16}}\Big( A_{fp16} \times \text{weight}_{fp16} \Big) + \text{bias}
$$

### 8.2 对角阵（`static_diag_constant.h`）

```cpp
static constexpr volatile __gm__ int8_t FIXP_EYE_DIAG[1024] = { ... };  // 128×128 单位对角阵（int8）
```

- 128×128 的 `int8_t` 单位阵（对角线 1，其余 0），共 1024 字节。
- `weight_{int8} × diag` 等价于把 weight 的每一列「拷贝」到 L0C 对应位置——这是一次**恒等变换**，目的是借 MMAD 把 INT8 weight 升格为 L0C 中的 INT32，再由 FixPipe 反量化为 FP16。
- `LoadDiag`（`fixpipe.h:434-468`）：启动时从 GM 载入 diag 到 L0B，常驻。

### 8.3 Stage1 的 FixPipe 原语

`WeightFixpDequant`（`stage1.h:127-141`）展示 FixPipe 反量化的核心原语：

```cpp
__aicore__ inline void WeightFixpDequant(const LocalTensor<half>& weightFP16L1, uint64_t pingpongOffset,
                                         uint64_t antiqScaleOffset, const uint32_t kSize, const uint32_t nSize)
{
    SetFixPipeConfig(antiqScaleFP_[antiqScaleOffset]);           // 配置 FixPipe 的 scale 寄存器
    DataCopyCO12DstParams params;
    params.nSize = nSize;
    params.mSize = kSize;
    params.dstStride = 256;                                       // 常量化优化，stride 固定 256
    params.srcStride = kSize;
    params.quantPre = QuantMode_t::VDEQF16;                       // 反量化模式：INT32 → FP16（乘 scale）
    params.reluPre = 0;
    params.channelSplit = 0;
    params.nz2ndEn = 0;
    DataCopy(weightFP16L1, weightS32L0c_[pingpongOffset], params);  // L0C(INT32) → L1(FP16)，FixPipe 反量化
}
```

- **`SetFixPipeConfig(scale)`**：把 scale（uint64 位模式）写入 FixPipe 硬件寄存器。
- **`DataCopyCO12Dst`**（`DataCopy` 的 CO1→Dst 变体）：L0C（CO1）→ L1，期间 FixPipe 硬件按 `quantPre` 模式做转换。
- **`QuantMode_t::VDEQF16`**：Vector Dequant to F16，即 L0C 的 INT32 乘 scale 后转为 FP16。这正是 arch35 `SetQuantScalar/SetQuantVector` 在库内部触发的硬件操作。
- **`AntiqScaleToFixpipe`**（`stage1.h:98-101`）：scale 从 L1 → FixPipe 寄存器（`TPosition::C2PIPE2GM`），`FIXP_BLK_SIZE = 128B`。

### 8.4 Stage2 的 FixPipe 原语

`FixpOutY16Gm`（`stage2.h:169-172`）展示 L0C→GM 的 FixPipe 原语：

```cpp
__aicore__ inline void FixpOutY16Gm(const uint64_t outOffset, const uint64_t nOffset)
{
    Fixpipe(yGm_[outOffset], y32C01_[nOffset * baseMLen_], fixpipeParams_);
}
```

- **`Fixpipe`** 指令：L0C（CO1）→ GM，带类型转换与可选 bias。
- **`FixpipeParamsV220`**（`stage2.h:184`）：Fixpipe 参数，`quantPre = QuantMode_t::F322F16`（`stage2.h:47`）即 FP32→FP16。
- **`LoadBias16InBT`**（`stage2.h:115-118`）：bias 从 L1 → BT（Bias Table），`BT_BLK_SIZE = 64B`。

### 8.5 与 arch35 库托管路径的对照

| 维度 | `op_kernel/fixpipe/`（910B 手写） | arch35 ASW/IterBatch（库托管） |
|---|---|---|
| 反量化阶段 | 两阶段（Stage1 weight 反量化 + Stage2 GEMM） | 一阶段（定点 GEMM 后 FixPipe 直接反量化输出） |
| 对角阵 | 需要 `FIXP_EYE_DIAG`（128×128） | 不需要（B 直接进 L0B 做 GEMM） |
| scale 配置 | `SetFixPipeConfig` + `AntiqScaleToFixpipe` | `mm_.SetQuantScalar/SetQuantVector` |
| L0C→输出 | `DataCopy`（CO12Dst，VDEQF16）+ `Fixpipe`（F322F16） | `mm_.GetTensorC` / `mm_.IterateBatch` |
| scale 类型 | uint64（位模式） | uint64（位模式，相同） |
| offset 支持 | ✓（`AntiqOffsetToBT` + MMAD bias 端口） | ✗ |
| 平台 | 910B（arch220） | arch35（DAV_3510） |

> **关键洞察**：arch35 的库托管路径把「weight 反量化」与「GEMM」合并为一次定点 MMAD——B 保持 INT8/INT4 直接做 GEMM，L0C 得到 INT32 累加结果，FixPipe 一次乘 scale 输出 FP16。这比 910B 手写路径的「先反量化 weight 为 FP16 再做浮点 GEMM」更高效（weight 不膨胀、无中间 FP16 weight），但牺牲了 offset 支持与 PerGroup 粒度。

### 8.6 L1 内存布局（`fixpipe.h:216-251`）

`op_kernel/fixpipe/` 的 L1（512KB）布局展示了 FixPipe 路径的缓冲区规划，可作为理解 arch35 L1 占用的参考：

```
L1 (512KB) 布局（fixpipe.h:225-250）：
  0    - 64K   weightS8L1Ping    (INT8 weight)
  64K  - 128K  weightS8L1Pong    (双缓冲)
  128K - 129K  antiScaleL1Ping   (uint64 scale)
  129K - 130K  antiOffsetL1Ping  (int32 offset)
  130K - 131K  biasL1Ping        (half bias)
  131K - 256K  aF16L1Ping        (FP16 A，双缓冲)
  256K - 381K  aF16L1Pong
  381K - 382K  antiScaleL1Pong
  382K - 383K  antiOffsetL1Pong
  383K - 384K  biasL1Pong
  384K - 448K  weightF16L1Ping   (反量化后的 FP16 weight，双缓冲)
  448K - 512K  weightF16L1Pong
```

- 基本块 `processBaseN_ = 32`、`processBaseK_ = 256`（`fixpipe.h:154-155`）。
- L0 容量：`L0A_MAX_SIZE_910B = 64KB`、`L0B_MAX_SIZE_910B = 64KB`、`L0C_MAX_SIZE_910B = 128KB`（`tool.h:201-203`）。
- `FIXPIPE_TABLE_MAX_SIZE_910B = 2048`（FixPipe scale 寄存器表）、`BIAS_TABLE_MAX_SIZE_910B = 1024`（bias 表）。

---

## 9. 端到端数据流

### 9.1 ASW 路径（batch=1，FixPipe 反量化）

```
1. AIC Init:
   ├─ if ASCEND_IS_AIV { return; }                       // AIC_ONLY
   ├─ scale 加载: scaleScalar = *(uint64*)antiquantScale  (PerTensor)
   │                或 scaleGlobal_.SetGlobalBuffer(...)   (PerChannel)
   └─ mm_.Init(&matmulTiling, tPipe)

2. AIC Process (每个 round / tile):
   ├─ block_.UpdateBasicIndex / UpdateBlockParams         // 滑动窗 + zig-zag
   ├─ mm_.SetSingleShape(singleCoreM, singleCoreN, Ka)
   ├─ block_.CalcGMOffset()                                // offsetA/B/C/Scale/Bias
   └─ SetMMParaAndCompute():
       ├─ mm_.SetQuantScalar(scaleScalar)  或  mm_.SetQuantVector(scaleGlobal_[nOffset])
       ├─ mm_.SetBias(biasGlobal_[offsetBias])             // 可选
       ├─ mm_.SetTensorA(aGlobal_[offsetA], aTrans)        // GM → L1A → L0A (库内 MTE2+MTE1)
       ├─ mm_.SetTensorB(bGlobal_[offsetB], bTrans)        // GM → L1B → L0B (INT8/INT4，库内 MTE2+MTE1)
       ├─ mm_.Iterate()                                    // MMAD: L0A(FP16) × L0B(INT8) → L0C(INT32)，库内 K 累加
       └─ mm_.GetTensorC(cGlobal_[offsetC])                // FIXP: L0C(INT32) × scale → GM(y FP16/BF16)
```

### 9.2 IterBatch 路径（batch>1，FixPipe 反量化）

```
1. AIC Init:
   ├─ if ASCEND_IS_AIV { return; }                        // AIC_ONLY
   └─ mm_.Init(&matmulTiling, tPipe)                       // mmCfg = MULTI_BATCH / NO_BATCH_OUT

2. AIC Process:
   ├─ if innerBatchNum == 0: CalcMmWithBatch()             // 无广播
   └─ else: for (b1) for (b2) for (b3):
       ├─ GetBroadcastBatchOffset(b1, b2, b3)
       └─ CalcMmWithBatch():
           for (loopIndex in loopTimes):
             ├─ mm_.SetQuantScalar(scaleScalar)  或  mm_.SetQuantVector(scaleGlobal_[offsetScale])
             ├─ block_.GetMultiBatchInfo(loopIndex)        // batchANum / batchBNum / batchIndex
             ├─ block_.CalcGMOffset()
             ├─ mm_.SetBias(...)                            // 可选
             ├─ mm_.SetTensorA / SetTensorB
             ├─ mm_.SetBatchNum(batchANum, batchBNum)
             └─ mm_.IterateBatch(cGm, ...)                  // 多 batch MMAD → L0C(INT32)，一次 FIXP → GM(y FP16)
                                                            // nBatchOutNum 受 L0C_SIZE_256K 约束
```

### 9.3 三管道流水

FixPipe 路径的 Cube 核内部三管道流水（库托管）：

```
tile N:        MTE1: L1→L0A/L0B ──▶ MMAD: L0A×L0B→L0C ──▶ FIXP: L0C×scale→GM
tile N+1:                        MTE1: L1→L0A/L0B ──▶ MMAD ──▶ FIXP
tile N+2:                                              MTE1 ──▶ MMAD ──▶ FIXP
              ▲ L0A/L0B/L0C 双缓冲（dbL0A/dbL0B/dbL0C）使三管道并行
```

- 当 MMAD 计算第 N 个 tile 时，MTE1 搬运第 N+1 个 tile，FIXP 写回第 N-1 个 tile 的 L0C 结果。
- L0C 双缓冲（`dbL0C`）是 FIXP 与 MMAD 并行的前提。
- IterBatch 的 NBatchOut 优化进一步让多个 batch 的 L0C 结果聚合，减少 FIXP 写回次数。

---

## 10. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `__FIXED_POINT_ONLY_CUBE_TO_L0C__` | — | 工具链（外部） | 激活 FixPipe `#else` 分支（`:286`），表示 Cube 核只支持定点结果写 L0C |
| `__CUBE_S8S4_S4S4__` | — | 工具链（外部） | SOC 支持 INT8/INT4 定点 MMAD，激活 ASW/IterBatch 头文件与分派宏 |
| `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` | 2 | `arch35_tiling_key.h:90` | FixPipe 硬件反量化算法 |
| `WQBMMV2_SUB_ALGO_ASW` | 4 | `arch35_tiling_key.h:96` | ASW 子路径 |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH` | 6 | `arch35_tiling_key.h:98` | IterBatch 子路径（多 batch 输出） |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT` | 8 | `arch35_tiling_key.h:100` | IterBatch 子路径（单 batch 输出） |
| `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` | 3 | `arch35_tiling_key.h:82` | FixPipe 反量化所需 SOC（INT8/INT4 MMAD） |
| `WINDOW_LEN` | 4 | `asw_block.h:77` | ASW 滑动窗长度 |
| `L0C_SIZE_256K` | 256×1024 | `iterbatch_block.h:28` | L0C 容量（IterBatch NBatchOut 约束） |
| `NO_NEED_BROADCAST` | 0 | `iterbatch_block.h:29` | 无广播 |
| `A_NEED_BROADCAST` | 1 | `iterbatch_block.h:30` | A 需广播 |
| `B_NEED_BROADCAST` | 2 | `iterbatch_block.h:31` | B 需广播 |
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `FIXP_BLK_SIZE` | 128 | `tool.h:194` | FixPipe 寄存器块大小（C2PIPE2GM，128B） |
| `BT_BLK_SIZE` | 64 | `tool.h:195` | Bias Table 块大小（C2，64B） |
| `FIXPIPE_TABLE_MAX_SIZE_910B` | 2048 | `tool.h:205` | FixPipe scale 表最大容量 |
| `BIAS_TABLE_MAX_SIZE_910B` | 1024 | `tool.h:204` | Bias 表最大容量 |
| `L0C_MAX_SIZE_910B` | 128×1024 | `tool.h:203` | L0C 容量（910B，参考实现用） |
| `QuantMode_t::VDEQF16` | — | `stage1.h:136` | FixPipe 反量化模式：INT32×scale→FP16 |
| `QuantMode_t::F322F16` | — | `stage2.h:47` | FixPipe 类型转换模式：FP32→FP16 |

---

## 11. 关键源码索引

### 11.1 arch35 FixPipe 反量化路径（库托管）

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | arch35 主入口，三层分派（`:30` 矢量核/`:177` 310R6/`:286` FixPipe `#else`）、`__FIXED_POINT_ONLY_CUBE_TO_L0C__`+`__CUBE_S8S4_S4S4__` 守卫（`:58-61,117`）、ASW 16 分支分派（`:292-451`）、IterBatch 4 分支分派（`:452-476`）、`MM_CFG_MULTI_BATCH` 定义（`:66-71`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | ASW 路径：`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG`（`:59,92`）、`AIC_ONLY`（`:100-102,135-137`）、`scaleScalar` uint64 位模式（`:118`）、`SetMMParaAndCompute`（`:207-223`）、`ComputeBmmOptiLoop`（`:167-205`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` | ASW 块：`WINDOW_LEN=4`（`:77`）、zig-zag N 反转（`:117-119`）、尾块再切分（`:122-152`）、`CalcGMOffset`（`:160-188`，`offsetScale=nOffset`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | IterBatch 路径：`CalcMmWithBatch`（`:134-154`）、`SetBatchNum`+`IterateBatch`（`:151-152`）、`mmCfg` 模板参数、**无 `SetSingleShape`** |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | IterBatch 块：`L0C_SIZE_256K`（`:28`）、`nBatchOutNum`（`:104-106`）、`UpdateBatchInfo` 广播轴判定（`:123-164`）、`GetBroadcastBatchOffset`（`:213-229`）、`CalcGMOffset`（`:231-254`，`offsetScale=0`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | FixPipe tiling key 约束（`:588-607`）、`WQBMMV2_ALGO_FIXPIPE_ANTIQUANT`（`:90`）、`WQBMMV2_SOC_SUPPORT_MMAD_S8S4`（`:82`） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASWTilingDataParams`（`:86-95`）、`WeightQuantBatchMatmulV2BatchParams`（`:66-84`） |
| `op_kernel/arch35/tool_arch35.h` | `L1_SIZE=512`（`:45`）、同步 flag（`:54-59`） |

### 11.2 寄存器级 FixPipe 参考实现（910B，`op_kernel/fixpipe/`）

| 文件 | 关键内容 |
|---|---|
| `op_kernel/fixpipe/weight_quant_batch_matmul_v2_fixpipe.h` | 手写 FixPipe 主 kernel：`OffsetParam`（`:44-53`）、`InitBuffer` L1 布局（`:216-251`）、`Process` 主循环（`:257-318`）、`Stage1Process`/`MixStage1Stage2`/`Stage2Process`（`:624-806`）、`LoadDiag`（`:434-468`）、`processBaseN_=32`/`processBaseK_=256`（`:154-155`） |
| `op_kernel/fixpipe/weight_quant_batch_matmul_v2_fixpipe_stage1.h` | Stage1：weight×diag→L0C INT32→FixPipe 反量化为 FP16；`WeightFixpDequant`（`:127-141`，`VDEQF16`）、`SetFixPipeConfig`（`:130`）、`AntiqScaleToFixpipe`（`:98-101`）、`AntiqOffsetToBT`（`:85-88`）、`pingpongSize_=32*256`（`:184`） |
| `op_kernel/fixpipe/weight_quant_batch_matmul_v2_fixpipe_stage2.h` | Stage2：A×weightFP16→L0C FP32→Fixpipe 输出 y FP16；`FixpOutY16Gm`（`:169-172`，`Fixpipe` 指令）、`FixpipeParamsV220`（`:184`，`F322F16`）、`LoadBias16InBT`（`:115-118`）、`ComputeY32Bias`（`:135-145`） |
| `op_kernel/fixpipe/static_diag_constant.h` | `FIXP_EYE_DIAG[1024]`：128×128 int8 单位对角阵（`:20-47`） |

### 11.3 输出量化（FixPipe 双重语义参考）

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | int8 输出路径的 `SetQuantScalar/SetQuantVector`（`:151-157`，scale 来自 `quantScale`）、`quantScaleGlobal_` 绑定（`:321`）、`quantScaleValue_` 初始化（`:405`）、`GetTensorC` 重载（`:410,419`） |

---

## 12. 阅读建议

1. **先理解 FixPipe 定位**：本文 §1 建立 FixPipe 作为 Cube 核第三条管道的硬件认知，明确其「L0C 后处理单元」角色。
2. **抓住核心算法**：§2 的「先乘再反量化」是 FixPipe 反量化的灵魂，对照矢量核「先反量化再乘」理解两者差异。
3. **理解 scale 配置**：§3 的 `SetQuantScalar/SetQuantVector` 与 uint64 位模式是 FixPipe 反量化的配置接口，注意双重语义。
4. **读两条路径**：§4（ASW）与 §5（IterBatch）是 arch35 FixPipe 的两条实际执行路径，对照阅读理解 batch=1 与 batch>1 的差异。
5. **看寄存器级参考**：§8 的 `op_kernel/fixpipe/` 展示了库托管路径隐藏的底层原语（`SetFixPipeConfig`、`VDEQF16`、`Fixpipe`），有助于建立对 FixPipe 硬件的直观认知。
6. **结合专题文档**：
   - [arch35 反量化详细介绍](arch35_antiquant.md)：FixPipe 反量化与矢量核反量化的完整对照、各 dtype cast 路径。
   - [arch35 L0 详细介绍](arch35_l0.md)：L0A/L0B/L0C 驱动、FIXP 管道、L0C→GM/UB、NBatchOut 优化。
   - [arch35 立方体核详细介绍](arch35_cube_core.md)：AIC 硬件、MMAD、三管道流水、`AIC_ONLY` 任务比。
   - [arch35 总览](arch35_overview.md)：算子公式、硬件层级、五条 Tiling 路径总览。

---

## 13. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
