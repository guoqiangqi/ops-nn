# arch35 平台 WeightQuantBatchMatmulV2 算子 输出反量化（Y Dequant）详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的 **输出反量化（Y 输出反量化 / Y Dequant）** 机制——把立方体核（AIC）MMAD 产出的 **INT32 累加结果** 还原为最终 **FP16/BF16 输出 y** 的全过程。
>
> 输出反量化是 arch35 矢量核反量化路径族中 **VCV（Vector-Cube-Vector）变体** 的标志性任务，与「weight 输入反量化」相对：weight 反量化发生在 GEMM **之前**（把低比特 weight 恢复为高比特进 L0B），而输出反量化发生在 GEMM **之后**（把定点累加的 INT32 结果乘二维 scale + bias 恢复为浮点输出）。二者一前一后，共同构成 VCV 的「V→C→V」闭环。
>
> 本文档以 **kernel 侧微核 `AntiQuantYB32`** 为核心，自顶向下展开：先建立「输出反量化是什么 / 为什么需要」的概念，再逐行剖析寄存器级微核实现，然后覆盖驱动函数、参数加载、结果写回、UB 生命周期复用、跨核同步、双缓冲流水、M/N 双重切分与末块收尾，最后给出常量与源码索引。各上下游组件（AIC MMAD、FixPipe、UB 布局、寄存器原语）的深入细节见文末「相关文档」。
>
> **平台与路径范围说明**：输出反量化专用于 arch35 主平台 **DAV_3510** 上的 **VCV 变体**（`WeightQuantVcvMatmulBasicBlock`），准入条件为 `xType == int8_t`（S8S4 路径，INT4 NZ weight 经两步 cast 反量化为 INT8 进 L0B，MMAD 做 `FP16×INT8→INT32`）。它区别于 FixPipe 硬件反量化（ASW / IterBatch 路径，一维 scale、AIC_ONLY）与普通矢量核反量化（BasicBlock / RegBase，无 Y 反量化、AIC 的 FIXP 直接把 L0C 反量化为 FP16 写 GM）。本文如无特殊说明，「输出反量化」均指 VCV 路径下由 AIV 完成的 INT32→FP16/BF16 二维反量化。
>
> 相关源码位置（Kernel 侧，`op_kernel/arch35/`）：
> - `n_first/anti_quant_y_vf.h`：**输出反量化寄存器级微核** `AntiQuantYB32`，`LocalAddressYParam` 参数结构，`C32_TO_FP32_TRAIT` / `FP32_TO_F16` CastTrait
> - `n_first/weight_quant_batch_matmul_v2_vec_compute.h`：AIV 侧反量化驱动 `BasicBlockLibVectorAntiQuantCompute`，含 `AntiQuantYWithKc` / `CalLocalAddrForYVf` / `CopyKcScaleBiasGmToUb` / `CopyYUbToGm` / `InitKCG` / `End`
> - `n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：**VCV 路径总调度** `WeightQuantVcvMatmulBasicBlock`，AIC/AIV 双核协同、4 套 flag 同步、双重切分、末块 Y 反量化
> - `n_first/weight_quant_batch_matmul_v2_cube_compute.h`：AIC 侧 MMAD 驱动，`GetTensorC(yUb)` 把 L0C(INT32) 中转到 UB
> - `n_first/basic_block_config.h`：`WqmmConfig` / `BasicBlockOffsetParam` / `UbBufferInfo` / `GetS8S4NzBufferInfo` UB 布局
> - `tool_arch35.h`：平台常量与同步 flag（`SYNC_AIC_FIX_AIV_VF_FLAG=3` / `SYNC_AIV_MTE3_AIC_FIX_FLAG=4` / `FP32_BLOCK_SIZE=8` / `C0_SIZE_B8=32`）

---

## 1. 输出反量化是什么

### 1.1 在算子流水线中的位置

`WeightQuantBatchMatmulV2` 的核心运算是「量化 weight 反量化后做批量矩阵乘」。在 arch35 VCV 路径下，数据流为三段式 **V→C→V**：

```
① weight 输入反量化         ② 矩阵乘（MMAD）           ③ Y 输出反量化
AIV (Vector) ──────────▶ AIC (Cube) ──────────▶ AIV (Vector) ──────▶ GM
  UB 内 INT4 NZ → INT8       L0A×L0B → L0C              UB 内 INT32 → FP16/BF16
  MTE3 写入 L1               (FP16×INT8→INT32)           写回 GM(y)
```

- **第一段 V（weight 反量化）**：AIV 在 UB 内把低比特 weight（INT4 NZ）经 S8S4 两步 cast 反量化为 INT8，MTE3 写入 L1 供 AIC 消费。
- **中间 C（矩阵乘）**：AIC 从 L1 读入 L0B(INT8)，与 L0A(FP16) 做 MMAD，L0C 产出 **INT32 累加结果**。
- **第三段 V（输出反量化）**：AIC 把 L0C(INT32) 经 FIXP 写入 AIV 的 UB，AIV 再做 **Y 输出反量化**（perToken×perChannel 二维 scale + bias）转为 FP16/BF16 写回 GM。

> **本文聚焦的「输出反量化」即第三段「→V」**：它把 AIC 定点乘累加的 INT32 结果，乘以二维 scale（沿 M 的 perToken scale × 沿 N 的 perChannel scale）、加 bias、转回 FP16/BF16。微核实现见 `anti_quant_y_vf.h:46-92` 的 `AntiQuantYB32`。

### 1.2 输出反量化 vs weight 输入反量化

arch35 上「反量化」一词出现在两处，方向相反，须严格区分：

| 维度 | weight 输入反量化（AntiQuant） | Y 输出反量化（Y Dequant） |
|---|---|---|
| 发生时机 | GEMM **之前** | GEMM **之后** |
| 处理对象 | weight（B 操作数） | MMAD 累加结果（L0C） |
| 输入类型 | INT4 / INT8（低比特） | **INT32**（定点累加结果） |
| 输出类型 | INT8 / FP16（进 L0B） | **FP16 / BF16**（最终输出 y） |
| 执行单元 | AIV（V 管道） | AIV（V 管道） |
| scale 维度 | PerTensor / PerChannel / PerGroup / MX | **perToken × perChannel（二维）** |
| offset 支持 | ✓（`HAS_ANTIQUANT_OFFSET`） | ✗（输出反量化无 offset，仅有 bias） |
| 源码 | `basic_block_vf_nd.h` / `basic_block_vf_nz.h` / `basic_block_vf_mx.h` | **`anti_quant_y_vf.h`** |
| 触发路径 | 所有矢量核反量化路径 | **仅 VCV 变体** |

> 二者同名「反量化」但语义截然不同：weight 反量化是「把 weight 还原为浮点（或 INT8）以便做高精度/混合精度 GEMM」；输出反量化是「把定点 GEMM 的 INT32 结果还原为浮点输出」。VCV 路径同时包含这两类反量化，是 arch35 上唯一同时承担「输入反量化 + 输出反量化」的路径。

### 1.3 与 FixPipe 硬件反量化的关系

arch35 上把 L0C 的 INT32 还原为浮点输出有 **两条通路**，输出反量化（AIV 软件）是其中之一：

| 通路 | 执行单元 | scale 维度 | bias | 适用场景 |
|---|---|---|---|---|
| **FixPipe 硬件反量化** | AIC（FIXP 管道，L0C→GM） | 一维（PerTensor 标量 / PerChannel 沿 N 向量） | ✓ | ASW / IterBatch（ND weight，无 offset，一维 scale） |
| **Y 输出反量化（本文）** | AIV（V 管道，UB 内） | **二维（perToken × perChannel）** | ✓ | VCV（NZ + PerGroup + S8S4，需二维 scale） |

> 当输出只需一维 scale 时，FixPipe 在 L0C→GM 阶段一次完成，无需 AIV 参与（AIC_ONLY）；当输出需要 **perToken×perChannel 二维 scale** 时，FixPipe 的一维能力不足，须把 INT32 中转到 UB 交 AIV 做二维反量化——这正是输出反量化存在的原因（详见 §3）。

---

## 2. 数学模型

### 2.1 核心公式

输出反量化把 AIC 的 INT32 累加结果 $C_{int32}$ 转为最终 FP16/BF16 输出 $y$：

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(C_{int32}) \times \underbrace{cScale}_{\text{perChannel}} \times \underbrace{kScale}_{\text{perToken}} + \text{bias} \Big)
$$

展开五步：

1. **INT32 → FP32**：`Cast<float, int32_t, C32_TO_FP32_TRAIT>`（`anti_quant_y_vf.h:78`）
2. **× cScale**（perChannel，沿 N）：`Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll)`（`:79`）
3. **× kScale**（perToken，沿 M）：`Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll)`（`:80`）
4. **+ bias**（可选，沿 N）：`Add(yVreg, yVreg, biasVreg, maskAll)`（`:82`，`if constexpr (hasBias)`）
5. **FP32 → FP16/BF16**：`Cast<yType, float, FP32_TO_F16>`（`:85`）

### 2.2 各量的来源与广播方向

| 量 | 含义 | dtype | 来源（GM） | UB 缓冲 | 形状 | 广播方向 |
|---|---|---|---|---|---|---|
| `C_{int32}` | AIC MMAD 的 L0C INT32 累加结果 | int32_t | AIC FIXP 写入 UB | `ubOutputS32Buffer_` / `ubHighBitTotalBuffer_` | `[M, N]` | — |
| `cScale` | perChannelScale（通道维 scale） | float | `antiQuantYPerChannelScaleGlobal_`（perChannelScale 入参） | `ubAntiQuantYPerChannelScaleTotalBuffer_` | `[N]` | 沿 M 广播（每列同一 scale） |
| `kScale` | perTokenScale（token 维 scale） | float | `antiQuantYPerTokenScaleGlobal_`（perTokenScale 入参） | `ubAntiQuantYPerTokenScaleTotalBuffer_` | `[M]` | 沿 N 广播（每行同一 scale） |
| `bias` | 偏置（可选） | float | `antiQuantYBiasGlobal_`（bias 入参） | `ubAntiQuantYBiasTotalBuffer_` | `[N]` | 沿 M 广播（每列同一 bias） |
| `y` | 最终输出 | half / bfloat16_t | `antiQuantYF16Global_`（y 出参） | 原地写回 `ubHighBitTotalBuffer_` | `[M, N]` | — |

> **命名辨析**：`cScale`（perChannel）对应 weight 的 **N 通道维**，每通道一个 scale；`kScale`（perToken）对应 x 的 **M token 维**，每 token 一个 scale。二者相乘实现 **二维（M×N）逐元素缩放**——这是输出反量化区别于 FixPipe 一维 scale 的核心。`cScale` 与 `bias` 同为 `[N]` 向量，沿 M 广播；`kScale` 为 `[M]` 向量，沿 N 广播。二维缩放的几何含义：每个输出元素 `y[m,n]` 乘以 `kScale[m] × cScale[n]`。

### 2.3 与算子公式的对应

算子层面的反量化公式为 $w_{dequant} = (w + offset) \times scale$。当 weight 为 PerGroup 且输出需 perToken×perChannel 缩放时，该 scale 无法在 weight 输入反量化阶段一次性确定（perToken scale 依赖 x 的行统计，在 GEMM 之后才有）。故 VCV 把 weight 输入反量化停在 INT8（仅做 dtype 转换，不做 scale），scale 推迟到输出阶段，由 perToken×perChannel 二维 scale 在 INT32 结果上一次性施加：

$$
C_{int32} = \sum_k x_{fp16}[m,k] \times w_{int8}[k,n] \quad (\text{S8S4 MMAD})
$$

$$
y[m,n] = \text{cast\_fp16}\Big( C_{int32}[m,n] \times cScale[n] \times kScale[m] + bias[n] \Big)
$$

> 即 weight 的 `scale` 被拆解为 `cScale`（沿 N，对应 weight 的 perChannel/perGroup 折算到 N）与 `kScale`（沿 M，对应 x 的 perToken 统计），二者在 INT32 结果上相乘还原。这种「定点 GEMM + 二维输出缩放」是 VCV 在 PerGroup + NZ 场景下的精度/吞吐折中。

---

## 3. 为什么需要输出反量化

### 3.1 根本原因：二维缩放与 FixPipe 一维能力的不匹配

输出反量化诞生的根本原因是 **输出反量化的二维缩放需求与 AIC FixPipe 一维能力的不匹配**：

1. **输出反量化需 perToken×perChannel 二维缩放**：MMAD 的 INT32 累加结果需还原为 FP16/BF16 输出，需沿 M（perToken）与沿 N（perChannel）两个方向各乘一个 scale 再加 bias。
2. **FixPipe 只能一维 scale**：AIC 的 FixPipe 硬件反量化只能做「L0C(INT32) × scale → FP16」的**一维** scale 缩放——`SetQuantScalar` 配置一个标量（PerTensor，整张 L0C 乘同一 scale），或 `SetQuantVector` 配置沿 N 的向量（PerChannel，第 n 列乘 scale[n]）。**无法同时应用 perToken×perChannel 二维 scale 再加 bias**。
3. **故交还 AIV**：把 INT32 结果中转到 AIV 的 UB，由 AIV 的矢量寄存器做二维 `Mul × cScale × kScale + bias`，再转 FP16/BF16 写回 GM。

### 3.2 VCV 场景的三个叠加约束

输出反量化仅在 VCV 变体启用，因其同时满足以下条件：

| 条件 | 取值 | 与输出反量化的关系 |
|---|---|---|
| weight 格式 | **NZ** | NZ 要求矢量核软件反量化（FixPipe 不支持 NZ） |
| weight 反量化粒度 | **PerGroup** | PerGroup 要求矢量核（FixPipe 不支持 PerGroup） |
| weight 反量化目标类型 | **INT8**（`xType == int8_t`） | S8S4 路径，MMAD 做 `FP16×INT8→INT32`，L0C 存 INT32 |
| 输出 dtype | **FP16/BF16** | 须把 INT32 反量化为浮点输出 |
| 输出反量化粒度 | **perToken×perChannel 二维** | FixPipe 一维不足，交 AIV |

> **关键辨析**：VCV 模板 `<xType, wType, biasType, yType, ...>` 中 `xType == int8_t` 指 **weight（B 操作数）类型**（也是 L1 weight 缓冲 `weightS8L1_` 与 MMAD 的 B 操作数类型），**不是输出类型**。输出 `yType` 为 `half` / `bfloat16_t`，由 `AntiQuantYB32<yType>` 产出。代码中 `IsSameType<xType, int8_t>::value` 用于选中 S8S4 专属的 UB 布局（`GetS8S4NzBufferInfo`，`basic_block_config.h:190`）与 `C0_SIZE_B8=32`（`vec_compute.h:154`），并激活 Y 反量化通路（`End()` 仅在 `xType==int8_t` 时释放 Y 反量化 EventID，`vec_compute.h:1183-1187`）。

### 3.3 与近邻路径的对照

| 路径 | L0C 类型 | 输出去向 | 输出反量化 | 二维 scale |
|---|---|---|---|---|
| BasicBlock / RegBase | FP32 | AIC FIXP→GM(FP16) | ✗（FIXP 直接反量化） | ✗ |
| FixPipe（ASW / IterBatch） | INT32 | AIC FIXP→GM(FP16) | ✗（FIXP 硬件一维） | ✗（仅一维） |
| **VCV（本文）** | **INT32** | **AIV UB→GM(FP16/BF16)** | **✓（AIV 二维）** | **✓** |

> VCV 是 arch35 上唯一做 perToken×perChannel 二维输出反量化的路径。其代价是 AIC 与 AIV 之间出现 **双向数据流**（weight 反量化 AIV→AIC，Y 反量化 AIC→AIV）与相应的 4 套跨核 flag 同步（见 §10）。

---

## 4. 端到端数据流

输出反量化涉及 AIC 与 AIV 双核协同，完整数据流如下：

```
【AIC 侧：产生 INT32 并中转到 UB】
  GM(x FP16) ──MTE2──▶ L1A ──MTE1──▶ L0A(FP16) ──┐
                                                   ├──MMAD──▶ L0C(INT32)
  L1B(weight INT8, AIV 反量化后写入) ──MTE1──▶ L0B(INT8) ─┘
                                                                       │
                              mmObj_.GetTensorC(ubOutputS32Buffer_) ◀──┘  (FIXP: L0C→UB, INT32 原样中转)
                                                                       │ flag 3: AIC→AIV (FIXP 写完, 可读)
                                                                       ▼
【AIV 侧：Y 输出反量化】
  GM(cScale/kScale/bias FP32) ──MTE2──▶ UB(双缓冲) ──┐
                                                      ├──V 管道──▶ AntiQuantYB32
  UB(INT32 C, 来自 AIC FIXP) ────────────────────────┘            (INT32→FP32→×cScale×kScale[+bias]→FP16)
                                                                            │
                                                              原地写回 UB(FP16) ◀──┘
                                                                            │ flag 4: AIV→AIC (V 读完, 可覆盖)
                                                                            ▼
【AIV 侧：写回 GM】
  UB(FP16) ──MTE3──▶ GM(y FP16/BF16)
```

关键步骤：

1. **AIC MMAD**：`FP16 × INT8 → INT32`，L0C 存 INT32 累加结果（`cube_compute.h:159` 的 `mmObj_.Iterate`）。
2. **AIC FIXP 中转**：`cubeCompute_.GetTensorC(ubOutputS32Buffer_)`（`vcv_basic_block.h:180`）调用 `mmObj_.GetTensorC(yUb, 0, true)`（`cube_compute.h:418-424`，第三参 `true` 表示写 UB 而非 GM），把 L0C(INT32) 原样写入 AIV 的 `ubOutputS32Buffer_`。**AIC 不施加任何输出量化**——`cubeCompute_` 实例化为 `WeightQuantBatchMatmulV2CubeCompute<xType, int32_t, int32_t, ...>`（`vcv_basic_block.h:94`，`<biasType, yType>` 均为 `int32_t`），故 `cube_compute.h:151` 的 `if constexpr (IsSameType<yType, int8_t>::value)` 分支（`SetQuantScalar`/`SetQuantVector`）在编译期全部被排除，仅搬移原始 INT32。
3. **AIC 清除 A 全载标记**：`cubeCompute_.ClearAFullLoadFlag()`（`vcv_basic_block.h:182`）在单 buffer（A 全载，`al1DbNum_ == SINGLE_BUFFER_NUM`）场景下，清除上一轮循环遗留的 `MTE1_MTE2` 同步标记（`cube_compute.h:293-299` 的 `Set/Wait<MTE1_MTE2>`），防止跨块标记残留导致后续 `WaitMTE1ToMTE2` 误等。双 buffer 场景下为空操作。
4. **跨核同步**：AIC 写完 UB 后 `SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG=3)`（`vcv_basic_block.h:181`）；AIV 读前 `WaitAicToAiv<PIPE_V>(flag 3)`（`:165`）。
5. **AIV 参数加载**：`CopyKcScaleBiasGmToUb`（`vec_compute.h:548`）把 GM 的 cScale/kScale/bias 按双缓冲搬到 UB。
6. **AIV Y 反量化**：`AntiQuantYWithKc` → `AntiQuantYB32`（`vec_compute.h:1094` / `anti_quant_y_vf.h:46`）在矢量寄存器内完成 INT32→FP16/BF16。
7. **AIV 写回 GM**：`CopyYUbToGm`（`vec_compute.h:1145`）把 UB(FP16) 经 MTE3 写回 GM(y)。
8. **跨核同步**：AIV 读完 UB 后 `SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG=4)`（`vcv_basic_block.h:164`），通知 AIC 可覆盖 UB 写下一块。

> 与普通 BasicBlock 数据流相比，VCV 多出第 2~8 步：L0C 不直接写 GM，而是中转到 UB，由 AIV 完成 Y 反量化再写回 GM。这是「双向数据流」的体现——AIC 的 INT32 结果回流到 AIV。

> **`GetTensorC` 两个重载的辨析**：`WeightQuantBatchMatmulV2CubeCompute` 提供两个 `GetTensorC` 重载——`GetTensorC(const BasicBlockOffsetParam&)`（`cube_compute.h:409-416`）调用 `mmObj_.GetTensorC(yGlobal_[outOffset])` 把 L0C **直写 GM**（普通 BasicBlock / FixPipe 路径用此重载，由 FIXP 在写 GM 时施加一维反量化）；`GetTensorC(LocalTensor<yType>& yUb)`（`cube_compute.h:418-424`）调用 `mmObj_.GetTensorC(yUb, 0, true)` 把 L0C **中转写 UB**（VCV 专用，第三参 `true` 指示目的为 UB 而非 GM，不施加任何量化）。VCV 因需二维反量化而选 UB 重载，把后续处理权交给 AIV。

---

## 5. AntiQuantYB32 微核逐行解析

### 5.1 参数结构 `LocalAddressYParam`

`anti_quant_y_vf.h:30-37` 定义输出反量化的 UB 物理地址参数包：

```cpp
template <typename yType>
struct LocalAddressYParam {
    __local_mem__ int32_t* yOriginPhyAddr;    // L0C INT32 原始输出（AIC FIXP 写入 UB 的 INT32 C）
    __local_mem__ float*   cScalePhyAddr;      // perChannelScale (FP32)，沿 N
    __local_mem__ float*   kScalePhyAddr;      // perTokenScale (FP32)，沿 M
    __local_mem__ float*   biasPhyAddr;        // bias (FP32)，沿 N（仅 hasBias 时有效）
    __local_mem__ yType*   yPhyAddr;           // 反量化后 FP16/BF16 输出（原地写回 yOriginPhyAddr 区域）
};
```

- 5 个 `__local_mem__` 指针均为 **UB 物理地址**（`GetPhyAddr()` 获取），供 `MicroAPI::DataCopy` 直接寻址。
- `yPhyAddr` 与 `yOriginPhyAddr` 指向**同一 UB 区域**（`CalLocalAddrForYVf` 中 `yPhyAddr = (yType*)yOriginPhyAddr`，`vec_compute.h:1131`），实现原地复用——INT32 输入与 FP16 输出共享 `[0, 128KB)` UB（见 §9）。
- 由 `CalLocalAddrForYVf`（`vec_compute.h:1125-1140`）按双缓冲槽位填充（见 §6.2）。

### 5.2 CastTrait 常量

`anti_quant_y_vf.h:39-44` 定义两套类型转换 trait：

```cpp
static constexpr MicroAPI::CastTrait C32_TO_FP32_TRAIT = {
    MicroAPI::RegLayout::UNKNOWN,      // 输入寄存器布局：INT32 无奇偶拆分
    MicroAPI::SatMode::UNKNOWN,        // 饱和模式：默认
    MicroAPI::MaskMergeMode::ZEROING,  // 掩码合并：无效 lane 置零
    AscendC::RoundMode::CAST_RINT      // 舍入：round to nearest even
};

static constexpr MicroAPI::CastTrait FP32_TO_F16 = {
    MicroAPI::RegLayout::ZERO,          // 输出寄存器布局：偶位置（FP16 占 FP32 一半）
    MicroAPI::SatMode::NO_SAT,          // 不饱和（溢出不截断，依赖 FP16 范围）
    MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};
```

| CastTrait | 转换 | RegLayout | SatMode | RoundMode | 位置 |
|---|---|---|---|---|---|
| `C32_TO_FP32_TRAIT` | INT32 → FP32 | `UNKNOWN` | `UNKNOWN` | `CAST_RINT` | `:39-41` |
| `FP32_TO_F16` | FP32 → FP16/BF16 | `ZERO` | `NO_SAT` | `CAST_RINT` | `:43-44` |

> `FP32_TO_F16` 的 `RegLayout::ZERO` 表示 FP16 结果落在 32-bit lane 的偶数位置（低 16 位），配合 `DIST_PACK_B32` 存储把 4 个 FP16 打包入 1 个 32-bit slot。`NO_SAT` 表示不做饱和截断——INT32→FP32→FP16 的溢出由 FP16 自身范围承担，避免不必要的截断损失。
>
> **`yType` 对 `half` / `bfloat16_t` 的统一处理**：`AntiQuantYB32<yType>` 的 `Cast<yType, float, FP32_TO_F16>` 由 `yType` 模板参数决定输出精度——当 `yType = half` 时产出 FP16（E5M10），当 `yType = bfloat16_t` 时产出 BF16（E8M7）。二者均为 16-bit，故 `RegLayout::ZERO`（低 16 位落位）、`DIST_PACK_B32`（4 个打包入 1 个 32-bit slot）、`ubYOffset * 2`（半宽写偏移）完全一致，无需为 BF16 单独分支。`CopyYUbToGm` 亦通过 `antiQuantYF16Global_`（`GlobalTensor<half>`，`vec_compute.h:138`）与 `ReinterpretCast<half>()` 统一以 16-bit 视角写回 GM，由算子上层在出参 `y` 上按真实 `yType` 解释。

### 5.3 微核签名与模板参数

`anti_quant_y_vf.h:46-49`：

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam,
                                     uint64_t nRealL0Size,    // N 方向实际元素数（已 CeilAlign 到 64）
                                     uint64_t nRealVRegSize,  // 单寄存器组 N 元素数（恒 64）
                                     uint16_t ubLoopN,        // N 方向寄存器组数 = CeilDiv(nRealL0Size, 64)
                                     uint16_t ubLoopM)        // M 方向行数
```

- `yType`：输出类型（`half` / `bfloat16_t`），由 VCV 模板的 `yType` 传入。
- `hasBias`：编译期 bool，控制是否加载 bias 并做 `Add`。由 `AntiQuantYWithKc` 根据 `hasBias_` 选择 `<yType, true>` 或 `<yType, false>` 实例化（`vec_compute.h:1107-1113`），消除无 bias 时的 bias 加载开销。
- 调用方传入：`nRealL0Size = CeilAlign(nRealL0Size, 64)`、`nRealVRegSize = 64`（即 `ANTIQUANT_Y_STANDARD_N_SIZE`）、`ubLoopN = CeilDiv(nRealL0Size, 64)`、`ubLoopM = mRealL0Size`（`vec_compute.h:1108-1112`）。

### 5.4 计算主体逐行解析

`anti_quant_y_vf.h:50-92`：

```cpp
__VEC_SCOPE__
{
    RegTensor<int32_t> yOriginVreg;              // ① INT32 输入寄存器
    RegTensor<float>   yVreg;                    // ② FP32 中间结果寄存器
    RegTensor<float>   antiQuantCScaleVreg;      // ③ cScale (perChannel) 寄存器
    RegTensor<float>   antiQuantKScaleVreg;      // ④ kScale (perToken) 寄存器
    RegTensor<float>   biasVreg;                 // ⑤ bias 寄存器
    RegTensor<yType>   yF16Vreg;                 // ⑥ FP16/BF16 输出寄存器
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

    uint32_t nRealL0Temp = nRealL0Size;          // 用于尾块 mask（对齐后通常为全 1）
    for (uint16_t nId = 0; nId < ubLoopN; nId++) {
        // —— 外层循环：沿 N 方向，每组 64 元素 ——
        if constexpr (hasBias) {
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(
                biasVreg, localAddressParam.biasPhyAddr + nId * nRealVRegSize);           // bias[nId*64 : (nId+1)*64]
        }
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(
            antiQuantCScaleVreg, localAddressParam.cScalePhyAddr + nId * nRealVRegSize);  // cScale[nId*64 : ...]

        MicroAPI::MaskReg yResultMask = MicroAPI::UpdateMask<float>(nRealL0Temp);          // 尾块存储 mask
        for (uint16_t mId = 0; mId < ubLoopM; mId++) {
            // —— 内层循环：沿 M 方向，每行 ——
            uint64_t yOffset   = nId * nRealVRegSize + mId * nRealL0Size;                  // INT32 读偏移（int32 单位）
            uint64_t ubYOffset = (nId * nRealVRegSize >> 1) + mId * nRealL0Size;            // FP16 写偏移（>>1 因 FP16 半宽）
            MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_NORM>(
                yOriginVreg, localAddressParam.yOriginPhyAddr + yOffset);                   // 读 64 个 INT32
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                antiQuantKScaleVreg, localAddressParam.kScalePhyAddr + mId);                // kScale[mId] 广播到 64 lane

            MicroAPI::Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll); // INT32 → FP32
            MicroAPI::Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                      // × cScale (沿 N)
            MicroAPI::Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                      // × kScale (沿 M)
            if constexpr (hasBias) {
                MicroAPI::Add(yVreg, yVreg, biasVreg, maskAll);                             // + bias (沿 N)
            }

            MicroAPI::Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);            // FP32 → FP16/BF16

            MicroAPI::DataCopy<yType, MicroAPI::StoreDist::DIST_PACK_B32>(
                localAddressParam.yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);         // 打包写回 UB
        }
    }
}
```

### 5.5 关键设计点

| 设计点 | 说明 | 位置 |
|---|---|---|
| **双重循环 N 外 M 内** | 外层 `ubLoopN` 沿 N 每组 64 元素，内层 `ubLoopM` 沿 M 每行。cScale/bias 在外层加载一次，沿 M 内层循环复用——避免每行重复加载 cScale/bias | `:61-89` |
| **cScale `DIST_NORM` 加载** | cScale 沿 N 排布，普通连续加载 64 个 FP32，与 INT32 行的 N 元素一一对应 | `:66-67` |
| **kScale `DIST_BRC_B32` 广播** | kScale 沿 M 排布（每行 1 个 FP32 标量），用 B32 广播把 1 个 FP32 广播到整个 256B 寄存器（64 个 FP32 lane），供该行所有 N 元素共用 | `:75-76` |
| **bias `DIST_NORM` 加载** | bias 沿 N，与 cScale 同布局，外层加载沿 M 复用 | `:63-65` |
| **二维缩放顺序** | `× cScale`（沿 N）后 `× kScale`（沿 M），二者可交换（乘法可交换），先 cScale 因其已加载为整组寄存器 | `:79-80` |
| **`ubYOffset * 2`** | FP16 占 INT32 一半字节，写偏移乘 2 使 FP16 结果落在 INT32 行的前半区域（原地覆盖，不越界） | `:72,88` |
| **`DIST_PACK_B32` 存储** | 4 个 FP16 lane 打包入 1 个 32-bit slot，与 INT32 的 4B 对齐写入模式兼容，确保原地覆盖时不破坏相邻数据 | `:87-88` |
| **`yResultMask`** | 基于 `nRealL0Temp`（对齐后的 N）更新，控制存储的有效 lane（对齐后通常全有效，保留以处理真实尾块） | `:69` |
| **`maskAll` 用于计算** | 所有计算（Cast/Mul/Add）用 `ALL` mask，对整组 64 元素操作；存储用 `yResultMask` 控制尾块 | `:58,78-85` |

### 5.6 偏移地址的几何含义

INT32 读偏移 `yOffset = nId*64 + mId*nRealL0Size` 与 FP16 写偏移 `ubYOffset = nId*32 + mId*nRealL0Size` 描述了 UB 内的行列布局：

- **INT32 布局**（`yOriginPhyAddr`，int32 单位）：行优先 `[M][N]`，每行 `nRealL0Size` 个 int32（= `nRealL0Size*4` 字节），`mId` 选行，`nId` 选行内 64 元素组。
- **FP16 布局**（`yPhyAddr`，写时 `*2`）：FP16 占 INT32 一半字节，故行内 N 方向偏移减半（`nId*32`），但行步长 `mId*nRealL0Size` 保持——FP16 行落在 INT32 行的前半字节区域，行间不重叠。

> 这种「FP16 行落在 INT32 行前半」的原地布局是 UB 生命周期复用的基础（见 §9）：AIC 写入完整 INT32 行（`nRealL0Size*4` 字节），AIV 反量化后用 FP16（`nRealL0Size*2` 字节）覆盖前半，后半留作「垃圾」，由后续 `CopyYUbToGm` 按 FP16 步长读出有效部分。

---

## 6. 驱动函数

### 6.1 `AntiQuantYWithKc`：Y 反量化入口

`vec_compute.h:1094-1120` 是输出反量化的驱动函数，由 VCV 调度器在每块的「上一块 Y 反量化」时机调用：

```cpp
__aicore__ inline void AntiQuantYWithKc(uint64_t nRealL0Size, uint64_t mRealL0Size) {
    if (unlikely(mRealL0Size == 0)) {
        // 空任务也推进 flag，避免 SetFlag/WaitFlag 失配
        SetFlag<HardEvent::V_MTE2>(
            vecEventIdAntiQuantYVToMte2_[(ubMte2AntiquantYLoopIdx_ - 1) & (UB_ANTI_QUANT_Y_BUFFER_NUM - 1)]);
        return;
    }

    LocalAddressYParam<yType> addressParam;
    CalLocalAddrForYVf(addressParam);                                          // 计算 UB 物理地址（含双缓冲选槽）
    uint16_t loopN = CeilDiv(nRealL0Size, ANTIQUANT_Y_STANDARD_N_SIZE);        // N 方向寄存器组数

    if (hasBias_) {
        AntiQuantYB32<yType, true>(addressParam, CeilAlign(nRealL0Size, ANTIQUANT_Y_STANDARD_N_SIZE),
                                    ANTIQUANT_Y_STANDARD_N_SIZE, loopN, (uint16_t)mRealL0Size);
    } else {
        AntiQuantYB32<yType, false>(addressParam, CeilAlign(nRealL0Size, ANTIQUANT_Y_STANDARD_N_SIZE),
                                     ANTIQUANT_Y_STANDARD_N_SIZE, loopN, (uint16_t)mRealL0Size);
    }

    // V 完成，通知 MTE2 可覆盖该双缓冲槽
    SetFlag<HardEvent::V_MTE2>(
        vecEventIdAntiQuantYVToMte2_[(ubMte2AntiquantYLoopIdx_ - 1) & (UB_ANTI_QUANT_Y_BUFFER_NUM - 1)]);
    // V→MTE3 同步栅栏（CopyYUbToGm 前，确保 V 写完 UB）
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
}
```

要点：

1. **空任务处理**：`mRealL0Size == 0`（该子核无 M 任务）时仍 `SetFlag<V_MTE2>` 推进 flag，避免双缓冲的 `WaitFlag` 永等——因为 `CopyKcScaleBiasGmToUb` 在搬参数前会 `WaitFlag<V_MTE2>` 等待 V 读完上一槽。
2. **`hasBias_` 编译期分派**：`hasBias_` 是 `InitKCG` 时传入的成员（`vec_compute.h:288`），据此选择 `<yType, true>` / `<yType, false>` 模板实例化，消除无 bias 时的 bias 加载与 Add 指令。
3. **参数对齐**：传给 `AntiQuantYB32` 的 `nRealL0Size` 经 `CeilAlign(..., 64)` 对齐到寄存器组宽度，`nRealVRegSize` 恒为 64（`ANTIQUANT_Y_STANDARD_N_SIZE`），`ubLoopM` 为 `mRealL0Size`（每行一次内层迭代）。
4. **双缓冲 flag**：`SetFlag<V_MTE2>` 用 `(ubMte2AntiquantYLoopIdx_ - 1) & 1` 选择双缓冲槽，通知 MTE2 该槽已被 V 读完可覆盖。
5. **V→MTE3 栅栏**：`SetFlag/WaitFlag<V_MTE3>` 确保 V 管道把 FP16 写回 UB 后，MTE3 才开始 `CopyYUbToGm` 搬到 GM。

### 6.2 `CalLocalAddrForYVf`：UB 地址计算

`vec_compute.h:1125-1140` 根据 `ubMte2AntiquantYLoopIdx_` 选择双缓冲槽，填充 `LocalAddressYParam`：

```cpp
__aicore__ inline void CalLocalAddrForYVf(LocalAddressYParam<yType>& localAddressParam) {
    uint64_t mte3BufIdx = (ubMte2AntiquantYLoopIdx_ - 1) & (UB_ANTI_QUANT_Y_BUFFER_NUM - 1);  // 双缓冲槽 (0/1)
    uint64_t antiquantParamOffset = mte3BufIdx * ANTI_QUANT_Y_PER_CHANNEL_SCALE_SINGLE_BUFFER_SIZE;

    localAddressParam.yOriginPhyAddr = (__local_mem__ int32_t*)ubHighBitTotalBuffer_.GetPhyAddr();  // INT32 C 区域
    localAddressParam.yPhyAddr = (__local_mem__ yType*)localAddressParam.yOriginPhyAddr;            // 原地：FP16 输出覆盖 INT32
    localAddressParam.cScalePhyAddr = (__local_mem__ float*)ubAntiQuantYPerChannelScaleTotalBuffer_.GetPhyAddr(antiquantParamOffset);
    localAddressParam.kScalePhyAddr = (__local_mem__ float*)ubAntiQuantYPerTokenScaleTotalBuffer_.GetPhyAddr(antiquantParamOffset);
    if (hasBias_) {
        localAddressParam.biasPhyAddr = (__local_mem__ float*)ubAntiQuantYBiasTotalBuffer_.GetPhyAddr(antiquantParamOffset);
    }
}
```

- **`mte3BufIdx = (ubMte2AntiquantYLoopIdx_ - 1) & 1`**：`ubMte2AntiquantYLoopIdx_` 在 `CopyKcScaleBiasGmToUb` 末尾自增（`vec_compute.h:583`），故 `AntiQuantYWithKc` 读的是「上一轮」MTE2 搬入的参数槽（`-1`），`& 1` 在双缓冲间轮转。
- **`yOriginPhyAddr = ubHighBitTotalBuffer_.GetPhyAddr()`**：INT32 C 来自 `ubHighBitTotalBuffer_`，即 VCV `Init` 中 `ubOutputS32Buffer_` 重解释的 `[0, 128KB)` 区域（`vcv_basic_block.h:114,119-120`）。
- **`yPhyAddr = (yType*)yOriginPhyAddr`**：FP16 输出原地写回 INT32 区域（生命周期错开，见 §9）。
- **cScale/kScale/bias 偏移**：三个参数缓冲各 2KB（双缓冲，单槽 1KB），`antiquantParamOffset` 按 `mte3BufIdx` 选槽，确保 V 读槽 N 时 MTE2 写槽 N⊕1。

> **`-1` 的含义**：`ubMte2AntiquantYLoopIdx_` 在 `CopyKcScaleBiasGmToUb` 中先搬参数再自增。VCV 调度顺序为「先 `CopyKcScaleBiasGmToUb`（搬当前块参数，`idx` 自增）→ 后 `AntiQuantYWithKc`（用上一块参数做 Y 反量化）」，故 Y 反量化用的是 `idx - 1` 槽的参数。这是「当前块 weight 反量化 ‖ 上一块 Y 反量化」流水在参数缓冲上的体现。

---

## 7. 参数加载：`CopyKcScaleBiasGmToUb`

`vec_compute.h:548-584` 把 GM 的 cScale/kScale/bias 按双缓冲搬到 UB，供后续 `AntiQuantYB32` 消费：

```cpp
__aicore__ inline void CopyKcScaleBiasGmToUb(uint64_t nRealL0Size, uint64_t mRealL0Size,
                                              uint64_t nOffset, uint64_t mOffset) {
    // ① 等待 V 读完上一轮该槽（双缓冲）
    if (ubMte2AntiquantYLoopIdx_ >= UB_ANTI_QUANT_Y_BUFFER_NUM) {
        WaitFlag<HardEvent::V_MTE2>(
            vecEventIdAntiQuantYVToMte2_[ubMte2AntiquantYLoopIdx_ & (UB_ANTI_QUANT_Y_BUFFER_NUM - 1)]);
    }
    if (unlikely(mRealL0Size == 0)) {
        ubMte2AntiquantYLoopIdx_++;   // 空任务也推进计数，避免 flag 失配
        return;
    }

    // ② cScale (perChannel, 沿 N)：从 GM[nOffset] 搬 nRealL0Size 个 FP32，对齐到 32B (8 FP32)
    uint64_t nCopyLenAlign = CeilAlign(nRealL0Size, static_cast<uint64_t>(FP32_BLOCK_SIZE));
    DataCopyPad2D(ubAntiQuantYPerChannelScaleTotalBuffer_[(ubMte2AntiquantYLoopIdx_ % UB_ANTI_QUANT_Y_BUFFER_NUM) *
                                                          ANTI_QUANT_Y_PER_CHANNEL_SCALE_SINGLE_BUFFER_SIZE],
                  antiQuantYPerChannelScaleGlobal_[nOffset], 1, nRealL0Size, nCopyLenAlign, nRealL0Size);

    // ③ kScale (perToken, 沿 M)：从 GM[mOffset] 搬 mRealL0Size 个 FP32
    uint64_t mCopyLenAlign = CeilAlign(mRealL0Size, static_cast<uint64_t>(FP32_BLOCK_SIZE));
    DataCopyPad2D(ubAntiQuantYPerTokenScaleTotalBuffer_[(ubMte2AntiquantYLoopIdx_ % UB_ANTI_QUANT_Y_BUFFER_NUM) *
                                                        ANTI_QUANT_Y_PER_TOKEN_SCALE_SINGLE_BUFFER_SIZE],
                  antiQuantYPerTokenScaleGlobal_[mOffset], 1, mRealL0Size, mCopyLenAlign, mRealL0Size);

    // ④ bias (沿 N，可选)：从 GM[nOffset] 搬 nRealL0Size 个 FP32
    if (hasBias_) {
        DataCopyPad2D(ubAntiQuantYBiasTotalBuffer_[(ubMte2AntiquantYLoopIdx_ % UB_ANTI_QUANT_Y_BUFFER_NUM) *
                                                   ANTI_QUANT_Y_BIAS_SINGLE_BUFFER_SIZE],
                      antiQuantYBiasGlobal_[nOffset], 1, nRealL0Size, nCopyLenAlign, nRealL0Size);
    }

    // ⑤ MTE2→V 同步，通知 V 参数可读
    event_t eventIdAntiquantYMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    SetFlag<HardEvent::MTE2_V>(eventIdAntiquantYMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdAntiquantYMTE2ToV);
    ubMte2AntiquantYLoopIdx_++;
}
```

要点：

| 步骤 | 说明 |
|---|---|
| ① `WaitFlag<V_MTE2>` | 双缓冲保护：仅当已搬过 ≥2 轮时才需等 V 读完该槽（首轮无前驱） |
| ② cScale 搬运 | `DataCopyPad2D` 1 行 × `nRealL0Size` 列，dst 对齐 `FP32_BLOCK_SIZE=8`（32B），src 步长 `nRealL0Size`（GM 紧凑） |
| ③ kScale 搬运 | 沿 M，搬 `mRealL0Size` 个 FP32，dst 对齐 8 |
| ④ bias 搬运 | 沿 N，与 cScale 同布局，仅 `hasBias_` 时执行 |
| ⑤ `MTE2_V` 同步 | 同一函数内 `SetFlag` 后立即 `WaitFlag`，确保 MTE2 搬完才让 V 读——这是一个「管道内顺序栅栏」 |
| `ubMte2AntiquantYLoopIdx_++` | 末尾自增，驱动双缓冲轮转与 `CalLocalAddrForYVf` 的槽位选择 |

> **对齐**：`FP32_BLOCK_SIZE = 8`（`tool_arch35.h:50`），即 32B（UB 最小对齐单元）/ 4B(FP32)。cScale/kScale/bias 的 UB 写入须 32B 对齐，故 `CeilAlign(nRealL0Size, 8)`；GM 源按真实 `nRealL0Size` 步长读（紧凑），UB 目的按对齐步长写（跳过 padding）。`DataCopyPad2D` 会自动处理尾块 padding（`tool_arch35.h:84-108`）。

---

## 8. 结果写回：`CopyYUbToGm`

`vec_compute.h:1145-1161` 把 UB 内的 FP16 反量化结果经 MTE3 写回 GM(y)：

```cpp
__aicore__ inline void CopyYUbToGm(uint64_t nRealL0Size, uint64_t mRealL0Size, __gm__ half* yGm,
                                    const BasicBlockOffsetParam& offsetParam, uint64_t aivMOffset) {
    if (unlikely(mRealL0Size == 0)) { return; }
    antiQuantYF16Global_.SetGlobalBuffer(yGm);
    uint64_t yGmAddrOffset = (offsetParam.mOffset + aivMOffset) * offsetParam.nSize + offsetParam.nOffset;

    DataCopyPad2D(antiQuantYF16Global_[yGmAddrOffset],
                  ubHighBitTotalBuffer_.template ReinterpretCast<half>(),
                  mRealL0Size, nRealL0Size,
                  CeilAlign(nRealL0Size, ANTIQUANT_Y_STANDARD_N_SIZE) * 2,   // dst stride: FP16 行步长（含 padding）
                  offsetParam.nSize);                                         // src stride: GM 行步长

    event_t eventIdMTE3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_V>());
    SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV);
}
```

- **源**：`ubHighBitTotalBuffer_.ReinterpretCast<half>()`——读 UB 的 FP16 区域（`AntiQuantYB32` 写回的 FP16 结果，落在 INT32 区域前半）。
- **目的**：`antiQuantYF16Global_[yGmAddrOffset]`，其中 `yGmAddrOffset = (mOffset + aivMOffset) * nSize + nOffset`，按 GM 的 `[M][N]` 行优先布局定位。
- **搬运方向**：UB → GM（与 `CopyKcScaleBiasGmToUb` 的 GM → UB 方向相反）。`DataCopyPad2D` 此处以 `GlobalTensor` 为 dst、`LocalTensor` 为 src 调用，底层 `DataCopyPad` 按 tensor 类型自动判定搬运方向为 MTE3（UB→GM）。
- **步长**：UB 源步长 `CeilAlign(nRealL0Size, 64) * 2`（FP16，含寄存器组对齐 padding），GM 目的步长 `nSize`（GM 行紧凑）。`DataCopyPad2D` 把 UB 对齐布局转回 GM 紧凑布局，丢弃 padding。
- **`aivMOffset`**：子核在 M 方向的偏移（两子核沿 M 切分，见 §12），使每个子核写回自己负责的 M 行段。
- **`MTE3_V` 栅栏**：`SetFlag/WaitFlag` 确保 MTE3 写完 GM 后才让 V 继续下一轮（防止 V 覆盖 UB 时 MTE3 未读完）。

> `CopyYUbToGm` 紧跟 `AntiQuantYWithKc` 之后调用（`vcv_basic_block.h:167-169` / `:272-274`），二者共用 `AntiQuantYWithKc` 末尾建立的 `V_MTE3` 栅栏——`AntiQuantYWithKc` 的 `SetFlag/WaitFlag<V_MTE3>` 确保 V 写完 UB，`CopyYUbToGm` 的 MTE3 即可读 UB 写 GM。

---

## 9. UB 布局与生命周期复用

### 9.1 VCV 的 UB 总体布局

VCV `Init`（`vcv_basic_block.h:105-123`）分配 248KB UB：

```cpp
ubOutputS32Buffer_ = LocalTensor<int32_t>(TPosition::LCM, 0, 248 * 1024 / sizeof(int32_t));  // 248KB
// AIV 侧：
LocalTensor<xType> ubWeightS8Buffer = ubOutputS32Buffer_.template ReinterpretCast<xType>();
vecCompute_.InitKCG(antiQuantGroupSize, hasBias, ubWeightS8Buffer, 128 * 1024);  // 从 128KB 起分配
```

`InitKCG`（`vec_compute.h:284-322`）在 `highBitUbOffset = 128KB` 之后布局各缓冲：

| UB 偏移 | 大小 | 缓冲 | 用途 |
|---|---|---|---|
| `0` | 128KB | `ubHighBitTotalBuffer_`（=`ubOutputS32Buffer_` 的 `[0,128KB)`） | **生命周期复用**：weight 反量化阶段存 INT8 weight；Y 反量化阶段存 INT32 C 与 FP16 输出 |
| `128KB` | 96KB | `ubWeightInputLowBitTotalBuffer_` | weight 低比特输入（INT4 NZ） |
| `224KB` | 12KB | `ubAntiQuantScaleTotalBuffer_` | weight 反量化 scale（PerGroup） |
| `236KB` | 2KB | `ubAntiQuantYPerTokenScaleTotalBuffer_` | **kScale**（perToken，双缓冲各 1KB） |
| `238KB` | 2KB | `ubAntiQuantYPerChannelScaleTotalBuffer_` | **cScale**（perChannel，双缓冲各 1KB） |
| `240KB` | 2KB | `ubAntiQuantYBiasTotalBuffer_` | **bias**（双缓冲各 1KB） |
| `242KB` | — | `ubAntiQuantScaleMaskBuffer_` | scale mask（32B） |

### 9.2 `[0, 128KB)` 的生命周期复用（核心）

`[0, 128KB)` 区域在 weight 反量化与 Y 反量化之间**分时复用**，是 VCV 在紧张 UB 资源下跑通的关键：

| 阶段 | `[0, 128KB)` 存储内容 | 写入者 | 读取者 |
|---|---|---|---|
| ① weight 反量化 | INT8 weight（反量化后待 MTE3 写 L1） | AIV V 管道（cast 产出） | AIV MTE3（写 L1） |
| ② Y 反量化 | INT32 C（AIC FIXP 写入）→ FP16 输出 | AIC FIXP（写 INT32）→ AIV V（原地写 FP16） | AIV V（读 INT32，写 FP16）→ AIV MTE3（读 FP16 写 GM） |

- **阶段①**：`ubHighBitTotalBuffer_` 在 weight 反量化时存 INT8 weight，`WeightAntiQuantCompute`（`vec_compute.h:599`）的 V 管道把反量化结果写入，MTE3 读出写 L1。
- **阶段②**：同一 `ubHighBitTotalBuffer_` 在 Y 反量化时被 AIC FIXP 写入 INT32 C（`GetTensorC(ubOutputS32Buffer_)`），AIV V 读 INT32 做 Y 反量化，原地写 FP16，再 MTE3 读 FP16 写 GM。

> **复用安全性**：阶段①与阶段②**不可同时占用** `[0, 128KB)`，由跨核 flag 3/4 严格隔开（见 §10）。AIC 写 INT32 前 `WaitAivToAic<PIPE_FIX>(flag 4)`（等 AIV 读完上一轮 weight/FP16）；AIV 读 INT32 前 `WaitAicToAiv<PIPE_V>(flag 3)`（等 AIC 写完 INT32）。这种复用避免了为 INT32 C 额外分配 128KB UB。

### 9.3 参数双缓冲

cScale/kScale/bias 各 2KB（双缓冲，单槽 1KB = 256 FP32）：

| 缓冲 | 总大小 | 单槽 | 单槽容量 | 轮转 |
|---|---|---|---|---|
| `ubAntiQuantYPerTokenScaleTotalBuffer_` | 2KB | 1KB | 256 FP32 | `mte3BufIdx = idx & 1` |
| `ubAntiQuantYPerChannelScaleTotalBuffer_` | 2KB | 1KB | 256 FP32 | `mte3BufIdx = idx & 1` |
| `ubAntiQuantYBiasTotalBuffer_` | 2KB | 1KB | 256 FP32 | `mte3BufIdx = idx & 1` |

- **双缓冲目的**：MTE2 搬当前块参数（槽 N⊕1）时，V 读上一块参数（槽 N）做 Y 反量化，二者并行。
- **同步**：`vecEventIdAntiQuantYVToMte2_[2]`（`vec_compute.h:173`）两个 `V_MTE2` EventID，`CopyKcScaleBiasGmToUb` 搬前 `WaitFlag`（等 V 读完），`AntiQuantYWithKc` 末尾 `SetFlag`（通知可覆盖）。
- **容量约束**：单槽 256 FP32，故 N（cScale/bias）或 M（kScale）单块最多 256——由 tiling 的 `nL1Size`/`mL1Size` 约束保证。

---

## 10. 跨核同步（flag 3 / flag 4）

### 10.1 两对 flag

输出反量化引入 AIC 与 AIV 之间的**双向**同步，用两对 flag：

| flag | 值 | 方向 | set 管道 / wait 管道 | 语义 |
|---|---|---|---|---|
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC → AIV | AIC `PIPE_FIX` set / AIV `PIPE_V` wait | AIC 完成 L0C→UB(INT32) 写入，AIV 可做 Y 反量化 |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV → AIC | AIV `PIPE_MTE3` set / AIC `PIPE_FIX` wait | AIV 读完 UB（Y 反量化 + 写回 GM 完成），AIC 可覆盖 UB 写下一块 |

> 另有 `SYNC_AIV_AIC_FLAG=8` / `SYNC_AIC_AIV_FLAG=9` 用于 weight 反量化的 L1 交付（AIV 写 weight 到 L1 → AIC 读 L1 做 MMAD），与本文的 3/4 独立。两对 flag 独立运作，使 weight 反量化与 Y 反量化可并行流水。

### 10.2 flag 3 / flag 4 时序

VCV `ComputeBasicBlockNzKn`（`vcv_basic_block.h:142-186`）中，Y 反量化处理「上一块」的输出，时序为：

```
AIC 侧:  [WaitAivToAic<PIPE_FIX>(flag4)] → GetTensorC(UB,INT32) → [SetAicToAiv<PIPE_FIX>(flag3)] → ClearAFullLoadFlag → 下一块 MMAD
                                       ▲                              │
                                       │ flag4: AIV 读完, 可写        │ flag3: L0C 写完, 可读
                                       │                              ▼
AIV 侧:  ... → [SetAivToAic<PIPE_MTE3>(flag4)] ──────────────▶ [WaitAicToAiv<PIPE_V>(flag3)] → AntiQuantYWithKc → CopyYUbToGm → ...
```

> 上图中，AIC 与 AIV 通过 flag 4（AIV→AIC，UB 可覆盖）与 flag 3（AIC→AIV，L0C 可读）形成「生产—消费」握手：AIC 写完 INT32 并清标记后推进下一块 MMAD，AIV 读 INT32 做 Y 反量化并写回 GM，二者在 UB `[0,128KB)` 上交替读写、互不踩踏。

1. **AIV 通知 AIC 可写**（flag 4）：AIV 完成上一块的 Y 反量化 + 写回 GM，`SetAivToAic<PIPE_MTE3>(flag 4)`（`:164`）。
2. **AIC 等待并写 INT32**：AIC `WaitAivToAic<PIPE_FIX>(flag 4)`（`:179`），确认 AIV 读完 UB，`GetTensorC(ubOutputS32Buffer_)` 把 L0C(INT32) 写入 UB（`:180`）。
3. **AIC 通知 AIV 可读**（flag 3）：AIC `SetAicToAiv<PIPE_FIX>(flag 3)`（`:181`）。
4. **AIC 清除 A 全载标记**：`cubeCompute_.ClearAFullLoadFlag()`（`:182`）——仅 `al1DbNum_ == SINGLE_BUFFER_NUM`（A 全载）时执行 `Set/Wait<MTE1_MTE2>` 清除上一轮遗留标记，双 buffer 时为空操作（`cube_compute.h:293-299`）。
5. **AIV 等待并反量化**：AIV `WaitAicToAiv<PIPE_V>(flag 3)`（`:165`），`AntiQuantYWithKc` + `CopyYUbToGm`（`:166-169`）。

### 10.3 模板化同步函数

`vcv_basic_block.h:54-86` 用模板函数封装 flag 操作，避免 AIC/AIV 重复代码：

```cpp
template <const pipe_t pipe>
__aicore__ inline void SetAivToAic(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);
}
template <const pipe_t pipe>
__aicore__ inline void WaitAivToAic(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);  // 双 flag 等待（防丢）
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}
template <const pipe_t pipe>
__aicore__ inline void SetAicToAiv(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);   // 双 flag 设置
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);
}
template <const pipe_t pipe>
__aicore__ inline void WaitAicToAiv(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}
```

- **`SYNC_MODE4 = 4`**：4 核同步模式（`tool_arch35.h:58`）。
- **`FLAG_ID_MAX = 16`**（`:59`）：`WaitAivToAic` / `SetAicToAiv` 用 `flag + 16` 与 `flag` 双 flag，确保跨核信号可靠传递（AIC→AIV 方向 set 两个、wait 一个；AIV→AIC 方向 set 一个、wait 两个）。
- **`pipe` 模板参数**：指定在哪个管道上 set/wait（`PIPE_FIX` / `PIPE_V` / `PIPE_MTE3`），确保 flag 与对应管道的指令序对齐。

---

## 11. 双缓冲与流水

### 11.1 Y 反量化双缓冲

Y 反量化的参数（cScale/kScale/bias）与 UB 数据区均双缓冲，使 MTE2 搬参数与 V 反量化并行：

```
时刻 t:   MTE2 搬块 N+1 参数(槽1) ──┐
                                     ├─并行──▶ V 用块 N 参数(槽0) 做 Y 反量化
时刻 t+1: MTE2 搬块 N+2 参数(槽0) ──┐
                                     ├─并行──▶ V 用块 N+1 参数(槽1) 做 Y 反量化
```

- `ubMte2AntiquantYLoopIdx_`（`vec_compute.h:121`）：MTE2 搬参数计数，驱动双缓冲轮转。
- `CopyKcScaleBiasGmToUb` 写槽 `idx % 2`，`AntiQuantYWithKc`/`CalLocalAddrForYVf` 读槽 `(idx-1) % 2`。
- `UB_ANTI_QUANT_Y_BUFFER_NUM = DOUBLE_BUFFER_NUM = 2`（`vec_compute.h:162`）。

### 11.2 VCV 流水重叠

输出反量化与 weight 反量化、AIC MMAD 在块间重叠：

```
Block i:   [weight反量化 N切] ──┐                [Y反量化 M切(上一块)] ──┐
Block i+1:                    [weight反量化 N切] ──┐ [Y反量化 M切(块i)] ──┐
AIC:                          [MMAD 块i] ──[FIXP→UB 块i] ──[MMAD 块i+1] ...
```

1. **weight 反量化 ‖ Y 反量化**：AIV 在块 i+1 的 weight 反量化阶段，同时做块 i 的 Y 反量化（两阶段 K 迭代中间插入，见 §12）。
2. **AIC MMAD ‖ AIV Y 反量化**：AIC 做块 i+1 的 MMAD 时，AIV 做块 i 的 Y 反量化（flag 3/4 与 flag 8/9 独立）。
3. **首块无 Y 反量化**（`cvLoopIdx_ == 0`，尚无完成的 MMAD 结果）。
4. **末块 Y 反量化在 `End()` 中串行执行**（见 §13）。

> 详见 [arch35_double_buffer.md](arch35_double_buffer.md) 与 [arch35_vcv.md](arch35_vcv.md) §8 的流水时序图。

---

## 12. M/N 双重切分

VCV 的 AIV 同时承担 weight 反量化（沿 N 切）与 Y 反量化（沿 M 切），实现两类任务的负载均衡。`ComputeBasicBlockNzKn`（`vcv_basic_block.h:142-186`）AIV 侧：

```cpp
if ASCEND_IS_AIV {
    // —— weight 反量化：两子核切 N ——
    uint64_t mte2RealN = curOffsetParam.nL1Size > C0_SIZE_B8 ?
                             CeilAlign(curOffsetParam.nL1Size >> 1, C0_SIZE_B8) : curOffsetParam.nL1Size;
    uint64_t nL1Offset = GetSubBlockIdx() * mte2RealN;           // sub-core 0/1 各取一半 N
    mte2RealN = GetSubBlockIdx() == 0 ? mte2RealN : curOffsetParam.nL1Size - mte2RealN;
    IterateNzKnWithKAiv(...);                                     // 阶段一：搬首个 K 段 + weight 反量化

    if (curCvLoopIdx > 0) {
        // —— Y 反量化：两子核切 M（上一块）——
        uint64_t lastBasicBlockMSize = lastOffsetParam.mL1Size - (lastOffsetParam.mL1Size >> 1);
        uint64_t lastBasicBlockMOffset = GetSubBlockIdx() == 0 ? 0 : lastBasicBlockMSize;
        lastBasicBlockMSize = GetSubBlockIdx() == 0 ? lastBasicBlockMSize : (lastOffsetParam.mL1Size >> 1);

        SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);       // flag4: 可写
        WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);           // flag3: 可读
        vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);    // Y 反量化
        vecCompute_.CopyYUbToGm(lastOffsetParam.nL1Size, lastBasicBlockMSize, ...,
                                lastOffsetParam, lastBasicBlockMOffset);               // 写回 GM
    }
    // —— 阶段二：搬剩余 K + 预搬当前块 Y 反量化参数 ——
    IterateNzKnWithKAiv(...);
    vecCompute_.CopyKcScaleBiasGmToUb(curOffsetParam.nL1Size, antiquantYMSize,
                                      curOffsetParam.nOffset, curOffsetParam.mOffset + antiquantYMOffset);
}
```

| 任务 | 切分轴 | sub-core 0 | sub-core 1 | 原因 |
|---|---|---|---|---|
| weight 反量化 | N（外轴） | N 的上半 | N 的下半 | weight NZ 格式与 scale 沿 N 分布 |
| **Y 反量化** | **M（外轴）** | M 的上半（`mL1Size - mL1Size/2`） | M 的下半（`mL1Size/2`） | kScale（perToken）沿 M 分布；M 切让两子核各写一半输出行，均衡 GM 写带宽 |

> **为什么切换切分轴？** weight 反量化沿 N 切是因为 weight 的 NZ 格式与 scale 沿 N 分布；Y 反量化沿 M 切是因为 kScale（perToken）沿 M 分布，且 M 切让两个子核各处理一半输出行，均衡写回 GM 的带宽。这种「N 切做 weight、M 切做 Y」的双重切分是 VCV 独有的负载均衡策略。`aivMOffset`（sub-core 的 M 偏移）传给 `CopyYUbToGm` 定位 GM 写入起点。

---

## 13. 末块处理：`End`

普通 BasicBlock 的 `End()` 仅做同步等待与事件释放；VCV 的 `End()`（`vcv_basic_block.h:254-284`）额外处理**最后一块的 Y 反量化**——因为 `ComputeBasicBlockNzKn` 中 Y 反量化处理的是「上一块」的输出，最后一块的 Y 反量化在循环中无人触发，必须在 `End()` 中补做。

```cpp
__aicore__ inline void End(const BasicBlockOffsetParam& curOffsetParam) {
    if ASCEND_IS_AIC {
        if (cvLoopIdx_ > 0) {
            WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);     // 等 AIV 读完
            cubeCompute_.GetTensorC(ubOutputS32Buffer_);             // 最后一块 L0C→UB(INT32)
            SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);         // 通知 AIV 可读
        }
        cubeCompute_.EndSync(cvLoopIdx_);
    } else {
        if (cvLoopIdx_ > 0) {
            SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);     // flag4（与 AIC 配对）
            uint64_t lastBasicBlockMSize = curOffsetParam.mL1Size - (curOffsetParam.mL1Size >> 1);
            uint64_t lastBasicBlockMOffset = GetSubBlockIdx() == 0 ? 0 : lastBasicBlockMSize;
            lastBasicBlockMSize = GetSubBlockIdx() == 0 ? lastBasicBlockMSize : (curOffsetParam.mL1Size >> 1);
            WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);          // 等 AIC 写完
            vecCompute_.AntiQuantYWithKc(curOffsetParam.nL1Size, lastBasicBlockMSize);   // 最后一块 Y 反量化
            vecCompute_.CopyYUbToGm(curOffsetParam.nL1Size, lastBasicBlockMSize,
                                    reinterpret_cast<__gm__ half*>(curOffsetParam.yGmAddr),
                                    curOffsetParam, lastBasicBlockMOffset);               // 写回 GM
        }
        // 等待 AIC 的 MTE1 同步（weight 反量化与 MMAD 的 L1 交付）
        if (cvLoopIdx_ > 0) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }
        if (cvLoopIdx_ > 1) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }
        vecCompute_.End();    // 释放 EventID（含 Y 反量化专用 vecEventIdAntiQuantYVToMte2_）
    }
}
```

要点：

1. **AIC 补做最后一块的 L0C→UB 中转**：`GetTensorC(ubOutputS32Buffer_)` + flag 3。
2. **AIV 补做最后一块的 Y 反量化 + 写回**：`AntiQuantYWithKc` + `CopyYUbToGm`，同样按 M 二切分。
3. **`vecCompute_.End()`**（`vec_compute.h:1166-1201`）释放 weight 反量化的 `V_MTE2` / `MTE3_V` EventID，以及 VCV 专用的 `vecEventIdAntiQuantYVToMte2_`（Y 反量化双缓冲 EventID，仅 `xType==int8_t` 时释放，`:1196-1200`）。
4. 末块 Y 反量化在 `End()` 中**串行执行**（无后续块可重叠），是 VCV 流水的「排空」阶段。

---

## 14. CastTrait 与 Load/Store Dist 速查

### 14.1 输出反量化涉及的 CastTrait

| CastTrait | 转换 | RegLayout | SatMode | MaskMergeMode | RoundMode | 位置 |
|---|---|---|---|---|---|---|
| `C32_TO_FP32_TRAIT` | INT32 → FP32 | `UNKNOWN` | `UNKNOWN` | `ZEROING` | `CAST_RINT` | `anti_quant_y_vf.h:39-41` |
| `FP32_TO_F16` | FP32 → FP16/BF16 | `ZERO` | `NO_SAT` | `ZEROING` | `CAST_RINT` | `anti_quant_y_vf.h:43-44` |

### 14.2 LoadDist（UB → RegTensor）

| LoadDist | 含义 | 输出反量化用途 | 位置 |
|---|---|---|---|
| `DIST_NORM` | 普通连续搬运 | cScale / bias / INT32 C 加载 | `:66,73` |
| `DIST_BRC_B32` | 32B（8 个 FP32）广播到 256B | **kScale 广播**：1 个 FP32 标量沿 N 广播到 64 lane | `:75` |

> **`DIST_BRC_B32` 详解**：kScale 是 perToken 标量（每 M 行 1 个 FP32）。`DIST_BRC_B32` 把 1 个 FP32（32-bit）广播到整个 256B 寄存器（64 个 FP32 lane），供该行所有 N 元素共用——这与 cScale 的 `DIST_NORM`（每 lane 一个独立 FP32）形成对照，体现 kScale 沿 M、cScale 沿 N 的正交性。

### 14.3 StoreDist（RegTensor → UB）

| StoreDist | 含义 | 输出反量化用途 | 位置 |
|---|---|---|---|
| `DIST_PACK_B32` | 4 个 FP16 lane 打包入 1 个 32-bit slot | **FP16 结果写回 UB**（原地覆盖 INT32 区域前半） | `:87` |

> **`DIST_PACK_B32` 详解**：`FP32_TO_F16` cast 后，FP16 结果落在 32-bit lane 的低 16 位（`RegLayout::ZERO`）。`DIST_PACK_B32` 把 4 个 FP16 lane 打包入 1 个 32-bit slot，使 256B FP32 寄存器（64 FP32 → 64 FP16 有效）写回 UB 时占 128B（`ubYOffset * 2` 因 FP16 占 INT32 一半字节）。这与 INT32 的 4B 对齐写入模式兼容，确保原地覆盖时不破坏相邻数据。

---

## 15. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `ANTIQUANT_Y_STANDARD_N_SIZE` | 64 | `vec_compute.h:178` | Y 反量化 N 方向单寄存器组元素数（`VECTOR_REG_WIDTH/sizeof(int32_t)` = 256/4） |
| `UB_ANTI_QUANT_Y_BUFFER_NUM` | 2 | `vec_compute.h:162` | Y 反量化参数双缓冲数（`DOUBLE_BUFFER_NUM`） |
| `ANTI_QUANT_Y_PER_TOKEN_SCALE_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:158` | kScale UB 总大小（双缓冲，单槽 1KB = 256 FP32） |
| `ANTI_QUANT_Y_PER_CHANNEL_SCALE_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:159` | cScale UB 总大小（双缓冲，单槽 1KB） |
| `ANTI_QUANT_Y_BIAS_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:160` | bias UB 总大小（双缓冲，单槽 1KB） |
| `ANTI_QUANT_Y_*_SINGLE_BUFFER_SIZE` | 1KB | `vec_compute.h:165-171` | 各参数单缓冲大小（= TOTAL / 2） |
| `FP32_BLOCK_SIZE` | 8 | `tool_arch35.h:50` | FP32 对齐单元（32B / 4B），`CopyKcScaleBiasGmToUb` 对齐用 |
| `VECTOR_REG_WIDTH` | 256B | `AscendC` | 矢量寄存器宽度（256B = 64 FP32 = 64 INT32） |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | INT8 NZ C0 大小，AIV 切 N 对齐用 |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | `tool_arch35.h:56` | AIC FIXP→AIV V（L0C 写完，可做 Y 反量化） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | `tool_arch35.h:57` | AIV MTE3→AIC FIX（Y 反量化+写回完，可覆盖 UB） |
| `SYNC_MODE4` | 4 | `tool_arch35.h:58` | 4 核同步模式 |
| `FLAG_ID_MAX` | 16 | `tool_arch35.h:59` | 双 flag 偏移（`flag + 16` 配对） |
| `UB_AVAILABLE_SIZE` | 248KB | `vec_compute.h:156` | AIV 可用 UB 总量 |
| `L1_SIZE` | 512(KB) | `tool_arch35.h:45` | L1/TSCM 容量 |

---

## 16. 源码索引

### 16.1 输出反量化核心源码

| 文件 | 关键内容 |
|---|---|
| `op_kernel/arch35/n_first/anti_quant_y_vf.h` | **输出反量化微核**：`LocalAddressYParam`（`:30-37`）、`C32_TO_FP32_TRAIT`（`:39-41`）、`FP32_TO_F16`（`:43-44`）、`AntiQuantYB32`（`:46-92`，计算主体 `:78-88`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | AIV 驱动：`UpdateGlobalAddr`（`:184-202`，Y globals `:192-194`）、`InitKCG`（`:284-322`，Y 缓冲 `:296-303`、EventID `:319-321`）、`CopyKcScaleBiasGmToUb`（`:548-584`）、`AntiQuantYWithKc`（`:1094-1120`）、`CalLocalAddrForYVf`（`:1125-1140`）、`CopyYUbToGm`（`:1145-1161`）、`End`（`:1166-1201`）、Y 反量化常量（`:158-178`）、Y globals（`:135-138`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h` | VCV 总调度：`Init`（`:105-123`，`ubOutputS32Buffer_` `:114`、`InitKCG` `:120`）、`ComputeBasicBlockNzKn` AIV（`:142-186`，Y 反量化 `:158-170`）、AIC（`:177-186`，`GetTensorC` `:180`、`ClearAFullLoadFlag` `:182`）、`End`（`:254-284`）、flag 模板（`:54-86`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_cube_compute.h` | AIC MMAD：`GetTensorC(param)`→GM（`:409-416`，普通路径用）与 `GetTensorC(yUb)`→UB（`:418-424`，VCV 用，第三参 `true`）、`ClearAFullLoadFlag`（`:293-299`，清 A 全载遗留标记）、`LaunchMatmul`（`:110-160`，`Iterate` `:159`）、`SetQuantScalar/Vector`（`:151-157`，VCV 编译期排除） |
| `op_kernel/arch35/n_first/basic_block_config.h` | `WqmmConfig`（`:32-39`）、`BasicBlockOffsetParam`（`:41-56`）、`UbBufferInfo`（`:76-89`）、`GetS8S4NzBufferInfo`（`:108-123`） |
| `op_kernel/arch35/tool_arch35.h` | flag（`:54-59`）、`FP32_BLOCK_SIZE`（`:50`）、`C0_SIZE_B8`（`:51`）、`CeilAlign/CeilDiv`（`:63-82`）、`DataCopyPad2D`（`:84-108`）、`GetKBUnit`（`:110-123`） |

### 16.2 全局张量与 tiling 入参映射

| kernel 全局张量 | 算子入参 | 含义 | 绑定位置 |
|---|---|---|---|
| `antiQuantYPerTokenScaleGlobal_` | `perTokenScale` | kScale（沿 M） | `vec_compute.h:192` |
| `antiQuantYPerChannelScaleGlobal_` | `perChannelScale`（`scale`） | cScale（沿 N） | `vec_compute.h:193` |
| `antiQuantYBiasGlobal_` | `bias` | bias（沿 N） | `vec_compute.h:194` |
| `antiQuantYF16Global_` | `y`（出参） | 最终 FP16/BF16 输出 | `vec_compute.h:1152` |

> 注意：上述全局仅在 `IsSameType<xType, int8_t>::value`（S8S4 / VCV 路径）时绑定（`vec_compute.h:191-194`）。非 int8 路径绑定 `antiQuantOffsetGlobal_`（weight 反量化 offset），不启用 Y 反量化。

---

## 17. 阅读建议

1. **先建立概念**：§1~§3 理解「输出反量化是什么、为什么需要」，抓住「perToken×perChannel 二维 scale vs FixPipe 一维」这一根本矛盾。
2. **细读微核**：§5 逐行剖析 `AntiQuantYB32`，重点理解双重循环（N 外 M 内）、`DIST_BRC_B32`（kScale 广播）、`DIST_PACK_B32`（FP16 打包写回）与原地偏移 `ubYOffset * 2`。
3. **看驱动与数据流**：§4、§6~§8 理解从 AIC L0C(INT32) → UB → V 反量化 → GM 的完整链路，以及 `AntiQuantYWithKc` / `CalLocalAddrForYVf` / `CopyKcScaleBiasGmToUb` / `CopyYUbToGm` 的协同。
4. **理解 UB 复用与同步**：§9、§10 理解 `[0,128KB)` 生命周期复用与 flag 3/4 双向同步——这是 VCV 双向数据流安全性的基石。
5. **看流水与切分**：§11、§12 理解双缓冲并行与 M/N 双重切分，体会「当前块 weight 反量化 ‖ 上一块 Y 反量化」的流水重叠。
6. **结合专题文档**：
   - [arch35 VCV 路径详细介绍](arch35_vcv.md)：VCV 完整设计、4 套 flag 体系、两阶段 K 迭代。
   - [arch35 VF 微核详细介绍](arch35_vf.md)：`AntiQuantYB32` 与其它 VF 微核的对照、LoadDist/StoreDist 体系。
   - [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md）：weight 输入反量化与输出反量化的完整对照。
   - [arch35 FixPipe 详细介绍](arch35_fixpipe.md)：FixPipe 硬件反量化（一维）与本文（AIV 软件二维）的对照。
   - [arch35 UB 详细介绍](arch35_ub.md)：UB 布局、生命周期复用、`DIST_PACK_B32` 打包写回细节。
   - [arch35 跨核同步详细介绍](arch35_cross_core_sync.md)：flag 3/4/8/9 的完整同步体系。
   - [arch35 寄存器详细介绍](arch35_registers.md)：`DIST_BRC_B32` / `DIST_PACK_B32` / CastTrait 寄存器原语。

---

## 18. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 VCV 路径详细介绍](arch35_vcv.md)
- [arch35 VF 微核详细介绍](arch35_vf.md)
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)
- [arch35 UB 详细介绍](arch35_ub.md)
- [arch35 跨核同步详细介绍](arch35_cross_core_sync.md)
- [arch35 双缓冲详细介绍](arch35_double_buffer.md)
- [arch35 矢量核（Vector Core / AIV）详细介绍](arch35_vector_core.md)
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)
- [arch35 寄存器详细介绍](arch35_registers.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
