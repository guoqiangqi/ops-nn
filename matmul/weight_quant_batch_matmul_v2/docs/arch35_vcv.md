# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（VCV 路径）

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的 **VCV（Vector-Cube-Vector）路径**——一条以「矢量核反量化 weight → 立方体核做矩阵乘 → 矢量核再做 Y 输出反量化」三段式协同为核心的特化流水线。
>
> VCV 既是 arch35 矢量核反量化路径族中对 **双向数据流** 的唯一实现，也是 N-first 基础块路径族（BasicBlock / TailResplit / VCV）中的特化变体。它与普通 BasicBlock 共享同一套 AIV 反量化微核与 UB 布局，但额外承担 **Y 输出反量化**，因而引入 INT32 L0C→UB 中转、UB 生命周期复用、4 套跨核 flag、模板化同步函数、双重切分（N 切 + M 切）、两阶段 K 迭代等一系列独特设计。
>
> 本文从「VCV 概念定位 → 适用场景 → 数据流与存储 → 双反量化机制 → 跨核同步 → 时序优化 → 与近邻路径对照」逐层展开。各相关组件的深入细节见文末「相关文档」所列专题文档。
>
> 相关源码位置（Kernel 侧，`op_kernel/arch35/`）：
> - `n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`：**VCV 路径总调度**，`WeightQuantVcvMatmulBasicBlock` 类，AIC/AIV 双核协同、4 套 flag 模板化同步、两阶段 K 迭代、双重切分、`End` 末块 Y 反量化
> - `n_first/anti_quant_y_vf.h`：**Y 输出反量化微核** `AntiQuantYB32`（INT32→FP32→×cScale→×kScale→[+bias]→FP16/BF16），寄存器级 `MicroAPI` 实现
> - `n_first/weight_quant_batch_matmul_v2_vec_compute.h`：AIV 侧反量化驱动 `BasicBlockLibVectorAntiQuantCompute`，含 VCV 专用的 `InitKCG` / `CopyKcScaleBiasGmToUb` / `AntiQuantYWithKc` / `CopyYUbToGm` / `CalLocalAddrForYVf` / `End`
> - `n_first/weight_quant_batch_matmul_v2_cube_compute.h`：AIC 侧 MMAD 驱动 `WeightQuantBatchMatmulV2CubeCompute`，含 `GetTensorC(yUb)`（L0C→UB 中转）、`ClearAFullLoadFlag`、A 预加载、L1 布局
> - `n_first/basic_block_config.h`：`WqmmConfig` / `BasicBlockOffsetParam` / `VecAntiQuantConfig` / `UbConsumeConfig` / `L1ConsumeConfig` / `LocalAddressYParam` 等配置结构、UB 布局求解 `GetS8S4NzBufferInfo`
> - `n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`：基础块控制器，核间 M×N 任务分派（VCV 复用同一调度框架）
> - `tool_arch35.h`：平台常量与同步 flag（`SYNC_AIV_AIC_FLAG=8` / `SYNC_AIC_AIV_FLAG=9` / `SYNC_AIC_FIX_AIV_VF_FLAG=3` / `SYNC_AIV_MTE3_AIC_FIX_FLAG=4` / `FLAG_ID_MAX=16` / `C0_SIZE_B8=32` / `SYNC_MODE4`）
> - `weight_quant_batch_matmul_v2.cpp`：算子主入口，`ALGORITHM` / `SUB_ALGORITHM` 路径分派

---

## 1. VCV 概念定位

### 1.1 「VCV」在本文档中的两层含义

在 arch35 的语境里，「VCV」一词兼具两层含义，本文档统一加以介绍：

| 层次 | 含义 | 涉及范围 |
|---|---|---|
| **VCV 流水线（广义）** | **V**ector → **C**ube → **V**ector 的三段式数据流：AIV 先反量化 weight，AIC 再做矩阵乘，最后（可选）由 AIV 做 Y 反量化 | arch35 上所有「矢量核软件反量化」路径（RegBase / BasicBlock / CMCT / Custom / VCV 变体）的共性抽象 |
| **VCV 变体（狭义）** | `WeightQuantVcvMatmulBasicBlock`（`n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`）——N-first 基础块的特化变体，AIC 做 INT8×FP16→INT32 混合精度乘累加、AIV 额外做 Y 反量化 | 仅 NZ + PerGroup + S8S4（INT8 weight）场景 |

> 广义 VCV 流水线是 arch35 tiling 文档对「矢量核反量化 weight → 立方体核做矩阵乘」这条主线流水线的统称（见 `arch35_tiling.md:44`）。本算子的绝大多数矢量核反量化路径都符合「V→C」前两段；而 VCV **变体** 的特殊之处在于补齐了第三段「→V」，形成完整的「V→C→V」闭环。

### 1.2 命名解读：Vector-Cube-Vector

「VCV」即 **V**ector-Cube-**V**ector，描述数据在两类物理核之间的往返流向：

```
                ① weight 反量化                ② 矩阵乘                ③ Y 输出反量化
AIV (Vector) ───────────────────▶ AIC (Cube) ──────────────────▶ AIV (Vector) ──────────▶ GM
  UB 内 INT4/INT8 → INT8            L0A×L0B → L0C                  UB 内 INT32 → FP16/BF16
  写入 L1 供 AIC 消费                (INT8×FP16→INT32)              写回 GM(y)
```

- **第一段 V**：AIV 在 UB 内把低比特 weight（INT4 NZ）经 S8S4 两步 cast 反量化为 INT8，再 MTE3 写入 L1。
- **中间 C**：AIC 从 L1 读入 L0B(INT8)，与 L0A(FP16) 做 MMAD，L0C 产出 INT32 累加结果。
- **第二段 V**：AIC 把 L0C(INT32) 经 FIXP 写入 AIV UB，AIV 再做 Y 反量化（perToken×perChannel scale + bias）转为 FP16/BF16 写回 GM。

普通 BasicBlock 只有前两段「V→C」（AIC 的 FIXP 直接把 L0C 反量化为 FP16 写 GM）；VCV 变体因输出反量化需 perToken×perChannel **二维** scale + bias，而 AIC 的 FIXP 只能做**一维** scale（`SetQuantScalar`/`SetQuantVector`），无法在 FIXP 阶段完成二维反量化，故把第三段「→V」交还给 AIV，形成完整 VCV 闭环。

### 1.3 为什么需要 VCV 变体

VCV 变体诞生的根本原因是 **输出反量化的二维缩放需求与 FixPipe 一维能力的不匹配**：

1. **输出反量化需 perToken×perChannel 二维缩放**：MMAD 的 INT32 累加结果需还原为 FP16/BF16 输出，需沿 M（perToken）与沿 N（perChannel）两个方向各乘一个 scale 再加 bias。AIC 的 FixPipe 硬件反量化只能做「L0C(INT32) × scale → FP16」的**一维** scale 缩放（`SetQuantScalar` 标量 / `SetQuantVector` 沿 N 向量），无法同时应用 perToken×perChannel 二维 scale 再加 bias。
2. **weight 为 NZ + PerGroup**：NZ 格式与 PerGroup 粒度要求 weight 必须在 AIV 的 UB 内做软件反量化（FixPipe 不支持 offset / PerGroup / NZ）。
3. **混合精度 MMAD（S8S4）**：既然 FixPipe 不参与最终输出（由 AIV 做 Y 反量化），weight 反量化的终点无需回到 FP16，而是停在 INT8——A 进 L0A 为 FP16/BF16，B 进 L0B 为 INT8（经 S8S4 两步 cast 反量化），MMAD 做 `FP16×INT8→INT32`，L0C 存 INT32 累加结果。INT8 weight 比 FP16 weight 节省一半 L1/L0B 带宽，是 VCV 在 AIV 已须参与的前提下对吞吐的优化。

于是 AIV 必须同时承担「weight 反量化（INT4→INT8，写 L1）」与「Y 反量化（INT32→FP16/BF16，读 L0C→UB→GM）」两类任务，AIC 与 AIV 之间出现 **双向数据流**——这正是 VCV 区别于其它所有路径的核心特征。

> **类型参数辨析（重要）**：VCV 模板 `<xType, wType, biasType, yType, ...>` 中：
> - `xType == int8_t` 是 **weight 反量化的目标类型**（也是 L1 weight 缓冲 `weightS8L1_` 与 MMAD 的 B 操作数类型），编译期经 `IsSameType<xType, int8_t>::value` 选中 `C0_SIZE_B8=32`（`vec_compute.h:154`）与 `GetS8S4NzBufferInfo` UB 布局（`basic_block_config.h:190`）。
> - `yType` 是**算子最终输出类型**，由 `AntiQuantYB32<yType>` 与 `CopyYUbToGm` 产出为 **FP16/BF16**（`half`）：`CopyYUbToGm` 用 `antiQuantYF16Global_`（`GlobalTensor<half>`，`vec_compute.h:138`）与 `ubHighBitTotalBuffer_.ReinterpretCast<half>()`（`vec_compute.h:1155`）写回 GM；`AntiQuantYB32` 用 `FP32_TO_F16` cast trait 与 `ubYOffset * 2`（FP16 占 INT32 一半字节，`anti_quant_y_vf.h:85-88`）。
>
> 即 **VCV 的「INT8」指 weight（B 操作数），而非输出**。这与本仓库 `arch35_tiling.md:531` / `arch35_l1.md:995` 所述「`xType == int8_t`（KCG 路径）」一致。

---

## 2. 适用场景与路径定位

### 2.1 准入条件

VCV 变体是 N-first 基础块路径族的特化成员，其准入条件可归纳为：

| 条件 | 取值 | 说明 |
|---|---|---|
| weight 格式 | **NZ**（`IS_WEIGHT_NZ == true`） | NZ 格式要求矢量核软件反量化 |
| weight 反量化目标类型 | **INT8**（`xType == int8_t`） | S8S4 路径：INT4 NZ → INT8，进 L0B 做混合精度 MMAD |
| 输出 dtype | **FP16/BF16**（`yType == half / bfloat16_t`） | 由 AIV Y 反量化产出（**非** INT8，见 §1.3 辨析） |
| 输出反量化粒度 | **perToken×perChannel 二维** | FixPipe 只能一维，故交 AIV |
| weight 反量化粒度 | **PerGroup**（`ANTIQUANT_TYPE == PER_GROUP`） | weight PerGroup 反量化，FixPipe 不支持 |
| weight dtype | INT4（经 S8S4 两步 cast → INT8） | S8S4 路径，INT4 NZ → INT8 |
| SOC 能力 | `WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16`（L1→BT BF16 搬移） | 矢量核反量化路径所需硬件能力 |
| 任务比 | **`MIX_AIC_1_2`**（1 AIC : 2 AIV） | VCV 仅用于 1:2，不存在 310R6 场景（见 §2.3） |

> 与普通 BasicBlock 相比，VCV 多了「S8S4（INT8 weight）+ Y 反量化」；与 FixPipe 路径（ASW / IterBatch）相比，VCV 多了「PerGroup + NZ + 二维输出反量化」能力。换言之，VCV 占据的是 **「NZ + PerGroup + S8S4（INT8 weight）+ perToken×perChannel 输出反量化」同时成立** 的窄场景。

### 2.2 在五条 Tiling 路径中的位置

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派：

| 路径 | `SUB_ALGORITHM` | 反量化执行 | AIV 参与 | 双向数据流 | 适用场景 |
|---|---|---|---|---|---|
| RegBase | `ANTI_REG_SCSC` (5) | AIV UB | 是（双子核 N/K 切分） | 否 | PerGroup ND/NZ 通用 |
| N-first BasicBlock | `N_FIRST_BASIC_BLOCK` (3) | AIV UB | 是 | 否 | 通用矢量核反量化 |
| N-first TailResplit | `N_FIRST_TAIL_RESPLIT` (2) | AIV UB（CMCT 库托管） | 是 | 否 | 高性能 CMCT 库托管 |
| **VCV** | BasicBlock 变体 | AIV UB + **Y 反量化** | 是（切 N + 切 M） | **是** | **NZ + PerGroup + S8S4（INT8 weight）** |
| Custom Backward | `CUSTOM_BACKWARD_COMPATIBLE` (7) | AIV UB + workspace | 是 | 否 | 向后兼容 |
| ASW / IterBatch | `ASW` (4) / `ITERATE_BATCH` (6,8) | FixPipe 硬件 | 否 | 否 | 不支持 offset/PerGroup/MX |

**BasicBlock、TailResplit、VCV 三者构成 arch35 矢量核反量化路径的「N-first 基础块路径族」**：共享同一套 AIV 反量化微核与 UB 布局，差异仅在块调度、尾块切分与是否承担 Y 反量化。

### 2.3 仅用于 1:2 配比

VCV 路径**仅用于 `KERNEL_TYPE_MIX_AIC_1_2`**（1 个 AIC 配 2 个 AIV 子核）。代码佐证：

- `vcv_basic_block.h:54-86` 的四个模板化同步函数 `SetAivToAic<pipe>` / `WaitAivToAic<pipe>` / `SetAicToAiv<pipe>` / `WaitAicToAiv<pipe>` 均**无 `#ifndef __DAV_310R6__` 守卫**——而普通 BasicBlock（`basic_block.h:300-318`）在 `SetAicToAiv` / `WaitAivToAic` 中有该守卫以退化到单子核。
- VCV 的 `cv` 切分（`vcv_basic_block.h:149-153, 159-162`）固定按 `GetSubBlockIdx()` 二分，假定两个 AIV 子核并存。

因此 310R6（Ascend 910-55 / 310R6，1:1 配比）不走 VCV；VCV 是 DAV_3510（V100 等）1:2 场景下的专属变体。

### 2.4 代码组织与分派现状

`WeightQuantVcvMatmulBasicBlock`（`n_first/weight_quant_batch_matmul_v2_vcv_basic_block.h`）是一个**自包含的 VCV 流水线实现**：它在单个头文件中完整定义了 AIC/AIV 双核协同、4 套 flag 模板化同步、双重切分、两阶段 K 迭代与 `End` 末块 Y 反量化，仅依赖 `weight_quant_batch_matmul_v2_cube_compute.h` / `weight_quant_batch_matmul_v2_vec_compute.h` / `basic_block_config.h`。

需注意它与主分派表（`weight_quant_batch_matmul_v2.cpp`）的关系：

- 当前主入口对 `ALGORITHM == VECTOR_ANTIQUANT` 且 `IS_WEIGHT_NZ == true` 的 NZ + A16 场景，统一经 `InvokeKernel`（`cmct_convertor.h:469`）路由到 CMCT 库托管的 `ScmcKernel`（`cmct_convertor.h:388`），由 `Cmct::Prologue::BAntiquantScmc` 做 weight 反量化、`BlockMmad` 做 MMAD，**直写 GM(FP16)**——该路径只覆盖「V→C」两段，不做 Y 反量化。
- `WeightQuantVcvMatmulBasicBlock` 头文件当前**未被任何 `.h`/`.cpp` `#include`**，其类模板也**未在分派表中实例化**，是一份待启用/参考用的完整「V→C→V」实现。本文档以其源码为依据描述 VCV 的完整设计与数据流；当 perToken×perChannel 二维输出反量化场景上线时，该实现即为此路径的 kernel 侧载体。

> 因此，本文所述「VCV 路径」指 `WeightQuantVcvMatmulBasicBlock` 所实现的 **设计**，而非当前默认分派中已生效的运行时路径。读者在排查实际运行 kernel 时，应先确认 tiling 是否将对应场景路由到该实现。

---

## 3. 数据流与存储层次

### 3.1 端到端数据流

VCV 路径的完整数据流（对应 `arch35_overview.md:311-319` 的 §5.3）：

```
【第一段 V：weight 反量化】
  1. AIV MTE2: GM(weight INT4 NZ, scale, offset) ──DataCopyPad2D──▶ AIV UB
  2. AIV V:    RegTensor ← DataCopy(DIST_UNPACK4_B8)
               S4 → FP16 → ×scale → S8 两步 cast   // AntiQuantS8S4NzKnGroupVf
               DataCopy → UB(weightS8)
  3. AIV MTE3: UB(weightS8) ──DataCopy──▶ L1(weightS8L1, INT8)
  4. [跨核同步] AIV SetFlag(SYNC_AIV_AIC_FLAG=8) → AIC WaitFlag

【中间 C：矩阵乘】
  5. AIC MTE2: GM(x FP16) ──Nd2Nz──▶ L1(aF16L1)
  6. AIC MTE1: L1(aF16L1) → L0A(FP16)；L1(weightS8L1) → L0B(INT8)
  7. AIC MMAD: L0A(FP16) × L0B(INT8) → L0C(INT32)     // 混合精度乘累加
  8. AIC FIXP: L0C(INT32) ──GetTensorC(yUb)──▶ AIV UB(ubOutputS32Buffer_, INT32)
  9. [跨核同步] AIC SetFlag(SYNC_AIC_FIX_AIV_VF_FLAG=3) → AIV WaitFlag

【第二段 V：Y 输出反量化】
 10. AIV MTE2: GM(cScale, kScale, bias) ──DataCopyPad2D──▶ AIV UB
 11. AIV V:    Cast(INT32→FP32) → Mul(cScale) → Mul(kScale) → [Add(bias)] → Cast(FP32→FP16/BF16)
               // AntiQuantYB32 微核 (anti_quant_y_vf.h:46-92)
 12. AIV MTE3: UB(FP16) ──DataCopyPad2D──▶ GM(y FP16/BF16)
```

> 与普通 BasicBlock 数据流（`arch35_overview.md:281-297` §5.1）相比，VCV 多出第 8~12 步：L0C 不直接写 GM，而是中转到 UB，由 AIV 完成 Y 反量化再写回 GM。

### 3.2 双向数据流图解

VCV 是 arch35 上**唯一存在双向数据流**的路径：

```
        weight(INT8)                 L0C(INT32)
AIV ─────────────────▶ AIC ─────────────────▶ AIV
  (MTE3→L1, flag 8)     (FIXP→UB, flag 3)      (Y 反量化→GM)
        ◀─────────────────  ◀─────────────────
        (flag 9: L1 可覆盖)   (flag 4: UB 已消费)
```

- **AIV→AIC**：weight 反量化结果（INT8）写入 L1，flag 8 通知 AIC 可消费；AIC 读完 flag 9 通知 AIV 可覆盖 L1。
- **AIC→AIV**：MMAD 的 L0C(INT32) 经 FIXP 写入 UB，flag 3 通知 AIV 可做 Y 反量化；AIV 读完 flag 4 通知 AIC 可覆盖 UB。

这种双向数据流是 VCV 需要 4 套 flag（而非普通 BasicBlock 的 2 套）的根本原因（详见 §5）。

### 3.3 UB 布局：weight S8 与 C S32 生命周期复用

VCV 的核心存储巧思是 **`ubOutputS32Buffer_`（248KB）被两类数据生命周期复用**（`vcv_basic_block.h:114`，`vec_compute.h:281-322` 的 `InitKCG`）：

```
ubOutputS32Buffer_ (248KB, TPosition::LCM, int32_t)
  ├─ [0, 128KB):   weight S8 反量化工作区 (复用为 ubHighBitTotalBuffer_, int8)
  ├─ [128KB, 224KB): weight 低比特输入 (96KB, ubWeightInputLowBitTotalBuffer_)
  ├─ [224KB, 236KB): antiquantScale (12KB, S8S4 专用)
  ├─ [236KB, 238KB): perTokenScale / kScale (2KB, 双缓冲)
  ├─ [238KB, 240KB): perChannelScale / cScale (2KB, 双缓冲)
  ├─ [240KB, 242KB): bias (2KB, 双缓冲)
  └─ [242KB+, 32B):  scale mask (4 个 uint64, 全 0x00000000ffffffff)
```

**生命周期复用原理**：

1. **weight 反量化阶段**（AIV V 管道）：`[0, 128KB)` 作为 `ubHighBitTotalBuffer_` 存放反量化中间结果（INT8），完成后经 MTE3 写入 L1。
2. **weight 已写入 L1 后**：`[0, 128KB)` 不再被 AIV 需要，随即被 AIC 的 `GetTensorC(ubOutputS32Buffer_)` 覆盖写入 INT32 的 MMAD 结果。
3. **Y 反量化阶段**（AIV V 管道）：`[0, 128KB)` 此时存的是 INT32 的 C，`CalLocalAddrForYVf`（`vec_compute.h:1125-1140`）把 `ubHighBitTotalBuffer_.GetPhyAddr()` 重解释为 `int32_t* yOriginPhyAddr`，原地读出 INT32 做 Y 反量化，结果 FP16 又写回同一区域（`yPhyAddr = yOriginPhyAddr`，`ubYOffset * 2` 因 FP16 占 INT32 一半字节）。

> 这种复用避免了为 INT32 C 额外分配 248KB UB，在 arch35 紧张的 UB 资源（共约 248KB 可用，`vec_compute.h:156`）下是 VCV 能跑通的关键。代价是 weight 反量化与 Y 反量化**不能同时占用 `[0, 128KB)`**，必须由 flag 3/4 严格同步（见 §5.4）。

### 3.4 L1 布局：INT8 weight 双缓冲

VCV 的 L1 布局（`vcv_basic_block.h:105-123` 的 `Init`，`cube_compute.h:347-407`）与普通 BasicBlock 类似，但 weight 为 INT8：

```
L1 (512KB, TPosition::TSCM)
  ├─ WeightL1_P0 (weightS8L1_, INT8, baseN * stepKb * baseK)
  ├─ AL1_P0 (aF16L1_, FP16, 双缓冲)
  ├─ AL1_P1
  └─ WeightL1_P1 (weightS8L1_ + weightS8L1DbOffset_)
```

- `weightS8L1_`（`vcv_basic_block.h:99`）：`LocalTensor<xType>(TSCM, 0, 512KB/sizeof(xType))`，INT8 weight 双缓冲。
- `weightS8L1DbOffset_`（`:111`）：`512 * GetKBUnit<int8_t>() - weightL1Space`，即双缓冲偏移，`(cvLoopIdx_ & 1) * weightS8L1DbOffset_` 实现 P0/P1 交替。
- A 矩阵 L1（`aF16L1_`）紧跟 weight 之后，同样双缓冲；A 全载（`stepKa > stepKb`）时走单 buffer 的 A0/A1 交错布局（`cube_compute.h:186-226`）。

> 与普通 BasicBlock 的 `weightF16L1_`（FP16）相比，VCV 的 `weightS8L1_` 因 INT8 比 FP16 节省一半空间，L1 上能容纳更大的 weight 块或更多 A 缓冲。

### 3.5 MatmulImpl 类型：INT32 L0C 写 UB

VCV 的 `MatmulImpl` 类型定义（`vcv_basic_block.h:89-94`）是它区别于普通 BasicBlock 的编译期标志：

```cpp
// vcv_basic_block.h (VCV): FP16×INT8→INT32, C 写 UB
using MMImpl = MatmulImpl<
    MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.aTrans>,   // A: L1 NZ
    MatmulL1GmType<TPosition::TSCM, CubeFormat::NZ, xType, wqmmConfig.bTrans>,   // B: L1 NZ
    MatmulType<TPosition::VECIN, CubeFormat::ND_ALIGN, int32_t>,                 // C: → UB (VECIN)
    MatmulType<TPosition::TSCM, CubeFormat::ND, int32_t>, CFG_MDL,               // bias: L1
    matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>, WQBmmCustomPolicy>;
```

对照普通 BasicBlock（`basic_block.h:60-63`）：

```cpp
// basic_block.h (普通): FP16×FP16→FP32, C 写 GM
using MMImpl = MatmulImpl<L1GmType<TSCM,NZ,xType>, L1GmType<TSCM,NZ,xType>,
                          MatmulType<GM, ND, yType>, ...>;   // C: → GM
```

关键差异：

| 字段 | 普通 BasicBlock | VCV |
|---|---|---|
| C 输出位置 | `TPosition::GM`（直写 GM） | `TPosition::VECIN`（写 UB） |
| C 格式 | `ND` | `ND_ALIGN` |
| C 类型 | `yType`（FP16/BF16） | `int32_t`（INT32 累加结果） |
| 策略 | 默认 | `WQBmmCustomPolicy`（自定义策略） |
| bias 类型 | `biasType` | `int32_t` |

`TPosition::VECIN` 使 `mmOBJ_.GetTensorC(yUb, 0, true)`（`cube_compute.h:419-424`）把 L0C(INT32) 经 FIXP 写到传入的 UB 张量 `ubOutputS32Buffer_`，而非 GM。这是 VCV 双向数据流的物理基础。

> **AIC 不施加任何输出量化**：VCV 的 `cubeCompute_` 实例化类型为 `WeightQuantBatchMatmulV2CubeCompute<xType, int32_t, int32_t, wqmmConfig, MMImpl>`（`vcv_basic_block.h:94`，`<biasType, yType>` 均为 `int32_t`）。故 `cube_compute.h:151/320/366/404` 的 `if constexpr (IsSameType<yType, int8_t>::value)` 分支（`SetQuantScalar` / `SetQuantVector` / 读取 `quantScaleGlobal_`）在**编译期全部被排除**——AIC 既不读 `quantScale`，也不配置 FixPipe 量化寄存器，`GetTensorC(yUb, 0, true)` 仅把原始 INT32 累加结果中转到 UB。所有缩放（perToken×perChannel）与偏置均交由 AIV 的 Y 反量化完成（见 §4.2）。这也印证了 §1.3 的结论：VCV 的输出是 AIV 产出的 FP16/BF16，而非 AIC FixPipe 量化出的 INT8。

---

## 4. 双反量化机制

VCV 的 AIV 侧承担两类反量化，本节分别详述。

### 4.1 weight 反量化：S8S4 两步 cast

VCV 的 weight 反量化走 **S8S4 路径**：INT4 NZ → INT8（而非普通 BasicBlock 的 INT4→FP16）。这是为了配合 AIC 的 `FP16×INT8→INT32` 混合精度 MMAD。

**两步 cast 流程**（由 `BasicBlockLibVectorAntiQuantCompute::WeightAntiQuantCompute` 驱动，微核 `AntiQuantS8S4NzKnGroupVf` 在 `basic_block_vf_nz.h`）：

```
INT4 NZ ──cast──▶ FP16 ──×scale──▶ FP16 ──cast──▶ INT8 ──▶ L1(weightS8L1_)
```

- 第一步：INT4 → FP16（解包 + cast），乘 perGroup scale。
- 第二步：FP16 → INT8（饱和截断 cast），写入 L1。

> 普通BasicBlock 的 weight 反量化终点是 FP16（`weightF16L1_`），VCV 的终点是 INT8（`weightS8L1_`）。`C0_SIZE_B8=32`（`tool_arch35.h:51`）即 INT8 立方体路径的 C0 对齐粒度，是 VCV 在 N 方向子核切分时对齐到 32（而非普通路径的 `BLOCK_CUBE=16`）的根源。

### 4.2 Y 输出反量化：AntiQuantYB32 微核

Y 反量化是 VCV 的标志性任务，把 AIC 的 INT32 累加结果转为最终 FP16/BF16 输出。

#### 4.2.1 数学公式

$$
y_{fp16} = \text{cast\_to\_fp16}\Big( \text{cast\_to\_fp32}(y_{int32}) \times cScale \times kScale + bias \Big)
$$

其中：

| 量 | 含义 | 来源 | 广播方向 |
|---|---|---|---|
| `y_{int32}` | AIC MMAD 的 L0C INT32 累加结果 | `ubOutputS32Buffer_`（AIC FIXP 写入） | — |
| `cScale` | perChannelScale（FP32），沿 N 轴每通道 1 个 | `antiQuantYPerChannelScaleGlobal_`（GM） | 沿 M 广播 |
| `kScale` | perTokenScale（FP32），沿 M 轴每 token 1 个 | `antiQuantYPerTokenScaleGlobal_`（GM） | 沿 N 广播 |
| `bias` | 偏置（FP32，可选），沿 N 轴 | `antiQuantYBiasGlobal_`（GM） | 沿 M 广播 |

> 命名提示：`cScale`（perChannel）对应 weight 的 N 通道维，`kScale`（perToken）对应 x 的 M token 维。二者相乘实现二维（M×N）逐元素缩放。

#### 4.2.2 微核实现（`anti_quant_y_vf.h:46-92`）

`AntiQuantYB32<yType, hasBias>` 在 AIV 的矢量寄存器内完成全部计算：

```cpp
template <typename yType, bool hasBias>
__aicore__ inline void AntiQuantYB32(LocalAddressYParam<yType>& localAddressParam,
                                     uint64_t nRealL0Size, uint64_t nRealVRegSize,
                                     uint16_t ubLoopN, uint16_t ubLoopM) {
    __VEC_SCOPE__ {
        RegTensor<int32_t> yOriginVreg;   // INT32 输入
        RegTensor<float>   yVreg;          // FP32 中间
        RegTensor<float>   antiQuantCScaleVreg, antiQuantKScaleVreg, biasVreg;
        RegTensor<yType>   yF16Vreg;       // FP16/BF16 输出
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, MaskPattern::ALL>();

        for (uint16_t nId = 0; nId < ubLoopN; nId++) {
            if constexpr (hasBias) {
                DataCopy<float, DIST_NORM>(biasVreg, biasPhyAddr + nId * nRealVRegSize);   // bias 沿 N
            }
            DataCopy<float, DIST_NORM>(antiQuantCScaleVreg, cScalePhyAddr + nId * nRealVRegSize);  // cScale 沿 N
            MicroAPI::MaskReg yResultMask = MicroAPI::UpdateMask<float>(nRealL0Temp);
            for (uint16_t mId = 0; mId < ubLoopM; mId++) {
                DataCopy<int32_t, DIST_NORM>(yOriginVreg, yOriginPhyAddr + yOffset);          // INT32 C
                DataCopy<float, DIST_BRC_B32>(antiQuantKScaleVreg, kScalePhyAddr + mId);      // kScale 沿 M 广播

                Cast<float, int32_t, C32_TO_FP32_TRAIT>(yVreg, yOriginVreg, maskAll);   // INT32→FP32
                Mul(yVreg, yVreg, antiQuantCScaleVreg, maskAll);                        // × cScale
                Mul(yVreg, yVreg, antiQuantKScaleVreg, maskAll);                        // × kScale
                if constexpr (hasBias) Add(yVreg, yVreg, biasVreg, maskAll);            // + bias
                Cast<yType, float, FP32_TO_F16>(yF16Vreg, yVreg, maskAll);              // FP32→FP16/BF16

                DataCopy<yType, DIST_PACK_B32>(yPhyAddr + ubYOffset * 2, yF16Vreg, yResultMask);  // 写回 UB
            }
        }
    }
}
```

关键实现细节：

| 细节 | 说明 | 位置 |
|---|---|---|
| `C32_TO_FP32_TRAIT` | `{RegLayout::UNKNOWN, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT}` | `:39-41` |
| `FP32_TO_F16` | `{RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT}` | `:43-44` |
| `ANTIQUANT_Y_STANDARD_N_SIZE` | `VECTOR_REG_WIDTH / sizeof(int32_t) = 64`，N 方向单寄存器组元素数 | `vec_compute.h:178` |
| `DIST_BRC_B32` | kScale 按 32-bit 广播加载，1 个 FP32 沿 N 广播到整组寄存器 | `:75` |
| `DIST_PACK_B32` | 4 个 FP16 lane 打包入 1 个 32-bit slot 存储，故 `ubYOffset * 2`（FP16 占 INT32 一半字节） | `:87-88` |
| 双重循环 | 外层 `ubLoopN`（N 方向），内层 `ubLoopM`（M 方向）；cScale/bias 在外层加载一次沿 M 复用 | `:61-89` |

#### 4.2.3 Y 反量化驱动（`vec_compute.h:1094-1120`）

`AntiQuantYWithKc(nRealL0Size, mRealL0Size)` 是 Y 反量化的驱动函数：

```cpp
__aicore__ inline void AntiQuantYWithKc(uint64_t nRealL0Size, uint64_t mRealL0Size) {
    if (unlikely(mRealL0Size == 0)) {
        SetFlag<HardEvent::V_MTE2>(vecEventIdAntiQuantYVToMte2_[...]);   // 空任务也推进 flag
        return;
    }
    LocalAddressYParam<yType> addressParam;
    CalLocalAddrForYVf(addressParam);                                     // 计算 UB 物理地址
    uint16_t loopN = CeilDiv(nRealL0Size, ANTIQUANT_Y_STANDARD_N_SIZE);   // N 方向寄存器组数
    if (hasBias_) {
        AntiQuantYB32<yType, true>(addressParam, CeilAlign(nRealL0Size, 64), 64, loopN, mRealL0Size);
    } else {
        AntiQuantYB32<yType, false>(addressParam, CeilAlign(nRealL0Size, 64), 64, loopN, mRealL0Size);
    }
    SetFlag<HardEvent::V_MTE2>(...);    // V 完成，通知 MTE2 可覆盖
    SetFlag<HardEvent::V_MTE3>(...); WaitFlag<HardEvent::V_MTE3>(...);  // V→MTE3 同步栅栏
}
```

`CalLocalAddrForYVf`（`vec_compute.h:1125-1140`）根据 `ubMte2AntiquantYLoopIdx_` 选择双缓冲槽位，把 `ubHighBitTotalBuffer_`（即 `ubOutputS32Buffer_` 的 `[0,128KB)`）重解释为 `int32_t* yOriginPhyAddr`，并把 cScale/kScale/bias 的 UB 偏移算出——这正是 §3.3 所述生命周期复用的代码体现。

#### 4.2.4 参数加载与写回

- **参数加载** `CopyKcScaleBiasGmToUb`（`vec_compute.h:548-584`）：MTE2 把 GM 的 cScale（沿 N）、kScale（沿 M）、bias（沿 N）按双缓冲搬到 UB，对齐到 `FP32_BLOCK_SIZE=8`，并 `SetFlag/WaitFlag<MTE2_V>` 同步。
- **结果写回** `CopyYUbToGm`（`vec_compute.h:1145-1161`）：MTE3 把 UB 的 FP16 结果按 `DataCopyPad2D` 写回 GM，`yGmAddrOffset = (mOffset + aivMOffset) * nSize + nOffset`，行步长 `CeilAlign(nRealL0Size, 64) * 2`（FP16），列步长 `nSize`。

---

## 5. 跨核同步：4 套 flag 体系

VCV 因双向数据流使用 **4 套 flag**，是 arch35 上 flag 通道最多的路径。本节详述其设计与时序。

### 5.1 4 套 flag 总览

| flag 常量 | 值 | 方向 | set 管道 / wait 管道 | 含义 | 定义位置 |
|---|---|---|---|---|---|
| `SYNC_AIV_AIC_FLAG` | 8 | AIV → AIC | AIV `PIPE_MTE3` set / AIC `PIPE_MTE1` wait | AIV 完成 weight(INT8) 写入 L1，AIC 可做 MMAD | `tool_arch35.h:54` |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC → AIV | AIC `PIPE_MTE1` set / AIV `PIPE_MTE3` wait | AIC 完成 L1→L0 读取，L1 weight 可覆盖 | `tool_arch35.h:55` |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV → AIC | AIV `PIPE_MTE3` set / AIC `PIPE_FIX` wait | AIV 已读完上一轮 L0C(INT32)，AIC 可覆盖 UB | `tool_arch35.h:57` |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC → AIV | AIC `PIPE_FIX` set / AIV `PIPE_V` wait | AIC 完成 L0C→UB(INT32) 写入，AIV 可做 Y 反量化 | `tool_arch35.h:56` |

**两对 flag 的解耦**：

- **flag 8/9** 同步 weight 搬运（AIV→AIC 单向，与普通 BasicBlock 共用）。
- **flag 3/4** 同步 Y 结果移交（AIC→AIV 反向，VCV 专用）。

两对 flag 独立运作，使 weight 反量化与 Y 反量化可并行流水——AIC 在做第 N 块的 MMAD 时，AIV 可同时做第 N-1 块的 Y 反量化。

> **flag ID 互换说明**：VCV 的 weight L1 同步虽复用 `SYNC_AIC_AIV_FLAG`/`SYNC_AIV_AIC_FLAG` 两个常量，但**用法与普通 BasicBlock 相反**——VCV 的 `SetAivToAic` 传 `SYNC_AIV_AIC_FLAG`(8)、`SetAicToAiv` 传 `SYNC_AIC_AIV_FLAG`(9)（见 `vcv_basic_block.h:214`/`:222`/`:241`/`:248`）；普通 BasicBlock 的 `SetAivToAic` 传 `SYNC_AIC_AIV_FLAG`(9)、`SetAicToAiv` 传 `SYNC_AIV_AIC_FLAG`(8)。因 VCV 与普通 BasicBlock 不会同核共存，flag ID 互换不影响正确性，仅是两套代码的命名约定差异。

### 5.2 模板化同步函数（`vcv_basic_block.h:54-86`）

VCV 将四个同步函数**模板化**，通过 `pipe` 模板参数指定 set/wait 所在管道——这是它区别于普通 BasicBlock（管道硬编码）的关键：

```cpp
template <const pipe_t pipe>
__aicore__ inline void SetAivToAic(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);                    // 单 flag
}

template <const pipe_t pipe>
__aicore__ inline void WaitAivToAic(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);     // 双 flag（等双子核）
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);
}

template <const pipe_t pipe>
__aicore__ inline void SetAicToAiv(uint64_t syncFlag) {
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag + FLAG_ID_MAX);      // 双 flag（通知双子核）
    CrossCoreSetFlag<SYNC_MODE4, pipe>(syncFlag);
}

template <const pipe_t pipe>
__aicore__ inline void WaitAicToAiv(uint64_t syncFlag) {
    CrossCoreWaitFlag<SYNC_MODE4, pipe>(syncFlag);                   // 单 flag
}
```

**管道参数化映射**：

| 同步场景 | set 管道 | wait 管道 | 调用形式 |
|---|---|---|---|
| weight 搬运（AIV→AIC） | `PIPE_MTE3` | `PIPE_MTE1` | `SetAivToAic<PIPE_MTE3>(8)` / `WaitAivToAic<PIPE_MTE1>(8)` |
| weight 搬运（AIC→AIV） | `PIPE_MTE1` | `PIPE_MTE3` | `SetAicToAiv<PIPE_MTE1>(9)` / `WaitAicToAiv<PIPE_MTE3>(9)` |
| Y 移交（AIV→AIC） | `PIPE_MTE3` | `PIPE_FIX` | `SetAivToAic<PIPE_MTE3>(4)` / `WaitAivToAic<PIPE_FIX>(4)` |
| Y 移交（AIC→AIV） | `PIPE_FIX` | `PIPE_V` | `SetAicToAiv<PIPE_FIX>(3)` / `WaitAicToAiv<PIPE_V>(3)` |

> **`+FLAG_ID_MAX` 的不对称**：`SetAivToAic`（AIV 侧）单 set，`WaitAivToAic`（AIC 侧）双 wait（`flag` + `flag+16`）；`SetAicToAiv`（AIC 侧）双 set，`WaitAicToAiv`（AIV 侧）单 wait。这种不对称对应 1:2 配比下「一个 AIC 对两个 AIV 子核」的同步语义：AIC 的 wait 要等两个子核都 set，AIC 的 set 要通知两个子核。`FLAG_ID_MAX=16`（`tool_arch35.h:59`）是 flag 通道扩展基数，`flag` 与 `flag+16` 构成一对区分双子核的双 flag。

### 5.3 weight 同步时序

`IterateNzKnWithKAiv`（`vcv_basic_block.h:191-226`）与 `IterateNzKnWithKAic`（`:228-250`）的 weight 同步：

```cpp
// AIV 侧 (IterateNzKnWithKAiv)
for (...; cvLoopIdx_++) {
    if (cvLoopIdx_ > 1) {
        WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG);   // 等 AIC 读完 weight（flag 9）
    }
    vecCompute_.WeightAntiQuantCompute(..., weightS8L1_[(cvLoopIdx_ & 1) * weightS8L1DbOffset_], ...);
    SetAivToAic<PIPE_MTE3>(SYNC_AIV_AIC_FLAG);         // 通知 AIC：weight 就绪（flag 8）
}

// AIC 侧 (IterateNzKnWithKAic)
for (...; cvLoopIdx_++) {
    cubeCompute_.CopyAAndBiasGmToL1(...);
    WaitAivToAic<PIPE_MTE1>(SYNC_AIV_AIC_FLAG);        // 等 AIV 写完 weight（flag 8，双 flag 等双子核）
    cubeCompute_.LaunchMatmul(...);                      // mte1 mmad fixp 流水
    SetAicToAiv<PIPE_MTE1>(SYNC_AIC_AIV_FLAG);         // 通知 AIV：weight 已读完（flag 9，双 flag 通知双子核）
}
```

> **隐式预发**：`cvLoopIdx_ > 1` 守卫使首轮不 wait（因尚无已完成的 AIC 消费），实现 weight 同步的预发流水。

### 5.4 Y 反量化移交同步（核心特色）

Y 反量化移交是 VCV 的核心特色（`vcv_basic_block.h:158-186`）。由于 `ComputeBasicBlockNzKn` 中 Y 反量化处理的是「上一块」的输出，时序为：

```cpp
// AIV 侧（curCvLoopIdx > 0 时，处理上一块的 Y）
SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知 AIC：AIV 已准备好接收 Y（flag 4）
WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);        // 等 AIC：L0C(INT32) 已写入 UB（flag 3）
vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);  // V: Y 反量化
vecCompute_.CopyYUbToGm(...);                           // MTE3: Y 写回 GM

// AIC 侧（cvLoopIdx_ > 0 时）
WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);    // 等 AIV：准备好接收 Y（flag 4）
cubeCompute_.GetTensorC(ubOutputS32Buffer_);            // FIXP: L0C(INT32) → UB
SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);       // 通知 AIV：Y 已写入 UB（flag 3）
cubeCompute_.ClearAFullLoadFlag();
```

> **UB 共享**：`ubOutputS32Buffer_`（248KB，`TPosition::LCM`）同时被 AIC 的 FIXP 写入（INT32）和 AIV 的 V 读取（Y 反量化）。flag 3/4 协调这一共享 UB 的读写时序——AIV 读完上一轮（set flag 4）后才允许 AIC 写入新一轮；AIC 写完（set flag 3）后才允许 AIV 读取。这保证了 §3.3 所述生命周期复用的安全性。

### 5.5 与普通 BasicBlock 同步的对比

| 维度 | 普通 BasicBlock | VCV |
|---|---|---|
| flag 数 | 2 套（8/9） | 4 套（8/9/3/4） |
| 数据流方向 | 单向（AIV→AIC） | 双向（AIV→AIC + AIC→AIV） |
| 同步函数 | 管道硬编码（`PIPE_MTE3`/`PIPE_MTE1`） | 模板化（`<pipe>` 参数化） |
| `__DAV_310R6__` 守卫 | 有（退化单子核） | 无（仅 1:2） |
| `SetAivToAic` 传值 | `SYNC_AIC_AIV_FLAG`(9) | `SYNC_AIV_AIC_FLAG`(8) |
| 涉及管道 | `PIPE_MTE3` / `PIPE_MTE1` | 额外 `PIPE_FIX` / `PIPE_V` |

---

## 6. 双重切分与两阶段 K 迭代

### 6.1 双重切分：N 切 + M 切

VCV 的 AIV 同时承担 weight 反量化（沿 N 切）与 Y 反量化（沿 M 切），实现两类任务的负载均衡。`ComputeBasicBlockNzKn`（`vcv_basic_block.h:142-186`）：

```cpp
if ASCEND_IS_AIV {
    uint64_t kMte2Offset = 0;
    uint64_t curCvLoopIdx = cvLoopIdx_;
    // 【weight 反量化：两子核沿 N 切】
    uint64_t mte2RealN = curOffsetParam.nL1Size > C0_SIZE_B8 ?
                             CeilAlign(curOffsetParam.nL1Size >> 1, C0_SIZE_B8) :
                             curOffsetParam.nL1Size;
    uint64_t nL1Offset = GetSubBlockIdx() * mte2RealN;
    mte2RealN = GetSubBlockIdx() == 0 ? mte2RealN : curOffsetParam.nL1Size - mte2RealN;

    IterateNzKnWithKAiv(kMte2Offset, Min(curOffsetParam.kSize, DOUBLE_BUFFER_NUM * curOffsetParam.kbL1Size), ...);

    if (curCvLoopIdx > 0) {
        // 【Y 反量化：两子核沿 M 切】（上一块的 M 输出）
        uint64_t lastBasicBlockMSize = lastOffsetParam.mL1Size - (lastOffsetParam.mL1Size >> 1);
        uint64_t lastBasicBlockMOffset = GetSubBlockIdx() == 0 ? 0 : lastBasicBlockMSize;
        lastBasicBlockMSize = GetSubBlockIdx() == 0 ? lastBasicBlockMSize : (lastOffsetParam.mL1Size >> 1);
        // subBlockIdx==0 取上半 (mL1Size - mL1Size/2)，subBlockIdx==1 取下半 (mL1Size/2)
        ...
        vecCompute_.AntiQuantYWithKc(lastOffsetParam.nL1Size, lastBasicBlockMSize);
        vecCompute_.CopyYUbToGm(...);
    }
    ...
}
```

**切分逻辑**：

| 任务 | 切分轴 | 子核 0 | 子核 1 | 对齐 |
|---|---|---|---|---|
| weight 反量化 | N（外轴） | N 的前半 | N 的后半 | `C0_SIZE_B8=32` |
| Y 反量化 | M（外轴） | M 的上半（`mL1Size - mL1Size/2`） | M 的下半（`mL1Size/2`） | 无 |

> **为什么切换切分轴？** weight 反量化沿 N 切是因为 weight 的 NZ 格式与 scale 沿 N 分布；Y 反量化沿 M 切是因为 kScale（perToken）沿 M 分布，且 M 切能让两个子核各处理一半输出行，均衡写回 GM 的带宽。这种「N 切做 weight、M 切做 Y」的双重切分是 VCV 独有的负载均衡策略。

> **`C0_SIZE_B8=32` 对齐**：VCV 的 MMAD 输入 B 是 INT8，其 NZ 格式的 C0 为 32（`C0_SIZE_B8`，`tool_arch35.h:51`），而非普通 FP16/BF16 路径的 `BLOCK_CUBE=16`。因此 N 方向子核切分时需对齐到 32，否则 `GetTensorC(ubOutputS32Buffer_)` 写入的 INT32 结果与 AIV 读取的 INT8 weight 会因 C0 不匹配而错位。

### 6.2 两阶段 K 迭代

VCV 的 weight 反量化在 `ComputeBasicBlockNzKn` 中分**两阶段**执行（`:155-174`），这是 VCV 区别于普通 BasicBlock 的核心时序优化：

```cpp
// 阶段一：仅搬前 2*kbL1Size 的 K（双缓冲填满即可）
IterateNzKnWithKAiv(kMte2Offset, Min(curOffsetParam.kSize, DOUBLE_BUFFER_NUM * curOffsetParam.kbL1Size), ...);

if (curCvLoopIdx > 0) {
    // 插入上一块的 Y 反量化
    ...
}

// 阶段二：搬剩余 K，预搬当前块 Y 反量化参数
IterateNzKnWithKAiv(kMte2Offset, curOffsetParam.kSize, ...);
vecCompute_.CopyKcScaleBiasGmToUb(...);
```

**设计意图**：

- **阶段一**只搬 `Min(kSize, 2 * kbL1Size)` 的 K（刚好填满 weight L1 双缓冲 P0/P1），让 AIC **尽快开始首轮 MMAD**。
- 两阶段之间**插入上一块的 Y 反量化**，实现「当前块 weight 反量化 ‖ 上一块 Y 反量化」的并行。
- **阶段二**搬剩余 K，并预搬当前块 Y 反量化所需的 cScale/kScale/bias 参数。

> 这比普通 BasicBlock 的纯 weight 反量化循环多了 Y 反量化的交错。普通 BasicBlock 的 `ComputeBasicBlockAivNdNkNzKn`（`basic_block.h:117-169`）只有一个 K 循环；VCV 拆成两段并在中间塞入 Y 反量化，是「weight 反量化与 Y 反量化解耦流水」的时序体现。

### 6.3 AIC 侧流程

AIC 侧（`vcv_basic_block.h:177-186`）对应：

```cpp
} else {  // AIC
    if (cvLoopIdx_ > 0) {
        WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 等 AIV 准备好接收 Y
        cubeCompute_.GetTensorC(ubOutputS32Buffer_);            // FIXP: L0C(INT32) → UB
        SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);       // 通知 AIV: Y 已写入
        cubeCompute_.ClearAFullLoadFlag();                      // 清除 A 全载遗留同步标记
    }
    IterateNzKnWithKAic(curOffsetParam);                        // 本轮 MMAD
}
```

AIC 在每轮 `ComputeBasicBlockNzKn` 开头先处理「上一块的 L0C→UB 移交」，再进入本轮的 MMAD 循环。`ClearAFullLoadFlag`（`cube_compute.h:293-299`）在 A 全载（单 buffer）时清除上一轮遗留的 `MTE1_MTE2` 同步标记，避免 flag 串扰。

---

## 7. End 收尾：末块 Y 反量化

普通 BasicBlock 的 `End()` 仅做同步等待与事件释放；VCV 的 `End()`（`vcv_basic_block.h:254-284`）额外处理**最后一块的 Y 反量化**——因为 `ComputeBasicBlockNzKn` 中 Y 反量化处理的是「上一块」的输出，最后一块的 Y 反量化在循环中无人触发，必须在 `End()` 中补做一次。

```cpp
__aicore__ inline void End(const BasicBlockOffsetParam& curOffsetParam) {
    if ASCEND_IS_AIC {
        if (cvLoopIdx_ > 0) {
            WaitAivToAic<PIPE_FIX>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 等 AIV 准备好接收最后一块 Y
            cubeCompute_.GetTensorC(ubOutputS32Buffer_);
            SetAicToAiv<PIPE_FIX>(SYNC_AIC_FIX_AIV_VF_FLAG);      // 通知 AIV: 最后一块 Y 已写入
        }
        cubeCompute_.EndSync(cvLoopIdx_);                          // 清理 A 双缓冲 EventID
    } else {
        if (cvLoopIdx_ > 0) {
            SetAivToAic<PIPE_MTE3>(SYNC_AIV_MTE3_AIC_FIX_FLAG);   // 通知 AIC: 准备好接收最后一块 Y
            uint64_t lastBasicBlockMSize = curOffsetParam.mL1Size - (curOffsetParam.mL1Size >> 1);
            uint64_t lastBasicBlockMOffset = GetSubBlockIdx() == 0 ? 0 : lastBasicBlockMSize;
            lastBasicBlockMSize = GetSubBlockIdx() == 0 ? lastBasicBlockMSize : (curOffsetParam.mL1Size >> 1);
            WaitAicToAiv<PIPE_V>(SYNC_AIC_FIX_AIV_VF_FLAG);       // 等 AIC: 最后一块 L0C 写完
            vecCompute_.AntiQuantYWithKc(curOffsetParam.nL1Size, lastBasicBlockMSize);  // 最后一块 Y 反量化
            vecCompute_.CopyYUbToGm(...);                          // 写回 GM
        }
        if (cvLoopIdx_ > 0) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }   // 消耗遗留 weight flag
        if (cvLoopIdx_ > 1) { WaitAicToAiv<PIPE_MTE3>(SYNC_AIC_AIV_FLAG); }   // 消耗遗留 weight flag
        vecCompute_.End();                                         // 释放 V_MTE2 / MTE3_V / AntiQuantY EventID
    }
}
```

**末块处理要点**：

1. AIC 侧先 `WaitAivToAic<PIPE_FIX>(4)` 等 AIV 准备好，再 `GetTensorC` 把最后一块 L0C 写入 UB，`SetAicToAiv<PIPE_FIX>(3)` 通知 AIV。
2. AIV 侧先 `SetAivToAic<PIPE_MTE3>(4)` 通知 AIC 可写，再 `WaitAicToAiv<PIPE_V>(3)` 等 AIC 写完，然后执行 `AntiQuantYWithKc` + `CopyYUbToGm`。
3. 末块 Y 反量化同样按 M 二切分（与 `ComputeBasicBlockNzKn` 一致）。
4. 最后消耗遗留的 weight 同步 flag（`cvLoopIdx_ > 0` 与 `> 1` 两次 `WaitAicToAiv<PIPE_MTE3>(9)`），对应双缓冲 P0/P1 的收尾。
5. `vecCompute_.End()`（`vec_compute.h:1166-1201`）释放 weight 反量化的 `V_MTE2` / `MTE3_V` EventID，以及 VCV 专用的 `vecEventIdAntiQuantYVToMte2_`（Y 反量化双缓冲 EventID）。

> **CPU 仿真排除**：所有 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 调用都被 `#ifndef __CCE_KT_TEST__` 守卫（`vcv_basic_block.h:57,65,75,83`），在 CPU 仿真（`__CCE_KT_TEST__`）下被条件编译排除，避免缺少硬件同步原语导致仿真失败。

---

## 8. 关键常量与配置速查

### 8.1 同步常量（`tool_arch35.h:53-59`）

| 常量 | 值 | 含义 |
|---|---|---|
| `SYNC_AIV_AIC_FLAG` | 8 | AIV→AIC weight 同步（VCV 用法） |
| `SYNC_AIC_AIV_FLAG` | 9 | AIC→AIV weight 同步（VCV 用法） |
| `SYNC_AIC_FIX_AIV_VF_FLAG` | 3 | AIC FIXP→AIV V（L0C 写完，可做 Y 反量化） |
| `SYNC_AIV_MTE3_AIC_FIX_FLAG` | 4 | AIV MTE3→AIC FIXP（UB 已消费，可覆盖） |
| `SYNC_MODE4` | 4 | 配对核同步模式（1 AIC : 2 AIV） |
| `FLAG_ID_MAX` | 16 | flag 通道扩展基数（`flag` 与 `flag+16` 区分双子核） |

### 8.2 平台与缓冲常量

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `L1_SIZE` | 512 | `tool_arch35.h:45` | L1/TSCM 容量（KB） |
| `C0_SIZE_B8` | 32 | `tool_arch35.h:51` | INT8 立方体路径 C0 对齐粒度 |
| `DOUBLE_BUFFER_NUM` | 2 | `tool_arch35.h:43` | 双缓冲数 |
| `QUADRUPLE_BUFFER_NUM` | 4 | `tool_arch35.h:42` | 四缓冲数 |
| `UB_AVAILABLE_SIZE` | 248KB | `vec_compute.h:156` | AIV UB 可用容量 |
| `ANTIQUANT_Y_STANDARD_N_SIZE` | 64 | `vec_compute.h:178` | Y 反量化 N 方向单寄存器组元素数（`VECTOR_REG_WIDTH/sizeof(int32_t)`） |
| `ANTI_QUANT_Y_PER_TOKEN_SCALE_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:158` | kScale UB 双缓冲总量 |
| `ANTI_QUANT_Y_PER_CHANNEL_SCALE_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:159` | cScale UB 双缓冲总量 |
| `ANTI_QUANT_Y_BIAS_TOTAL_BUFFER_SIZE` | 2KB | `vec_compute.h:160` | bias UB 双缓冲总量 |
| `UB_ANTI_QUANT_Y_BUFFER_NUM` | 2 | `vec_compute.h:162` | Y 反量化参数双缓冲数 |
| `FP32_BLOCK_SIZE` | 8 | `tool_arch35.h:50` | FP32 UB 对齐粒度 |

### 8.3 `GetS8S4NzBufferInfo` UB 布局（`basic_block_config.h:108-123`）

VCV 走 `xType == int8_t` 的 NZ 分支，UB 布局由 `GetS8S4NzBufferInfo` 求解：

| 字段 | 值 | 含义 |
|---|---|---|
| `ubWeightOutputHighBitBufferNum` | 4 | weight 高比特输出四缓冲 |
| `weightInputLowbitUbTotalSize` | 96KB | weight 低比特输入总量 |
| `highBitDataUbTotalSize` | 128KB | weight 反量化输出（INT8）总量 |
| `antiQuantScaleUbTotalSize` | 12KB | S8S4 scale 总量 |
| `antiQuantScaleMaskBufferSize` | 32B | scale mask（4 个 uint64，全 `0x00000000ffffffff`） |

> `antiQuantScaleMaskBuffer_` 在 `InitKCG`（`vec_compute.h:306-309`）被预置为 4 个 `0x00000000ffffffff`，用于 S8S4 cast 的掩码控制。

---

## 9. 与近邻路径对照

### 9.1 VCV vs 普通 BasicBlock

| 维度 | 普通 BasicBlock | VCV |
|---|---|---|
| 适用场景 | 通用矢量核反量化 | NZ + PerGroup + S8S4 + 二维输出反量化 |
| MMAD 类型 | FP16×FP16→FP32 | FP16×INT8→INT32 |
| weight 反量化终点 | FP16（`weightF16L1_`） | INT8（`weightS8L1_`） |
| L0C 输出 | FP32 → GM（`TPosition::GM`） | INT32 → UB（`TPosition::VECIN`） |
| FIXP 行为 | L0C→GM 反量化为 FP16 | L0C→UB 中转 INT32 |
| AIV 任务 | weight 反量化 | weight 反量化 + Y 反量化 |
| 数据流 | 单向（AIV→AIC） | 双向（AIV→AIC + AIC→AIV） |
| flag 数 | 2 套（8/9） | 4 套（8/9/3/4） |
| 同步函数 | 管道硬编码 | 模板化（`<pipe>`） |
| AIV 切分 | 单一（N 或 K） | 双重（N 切 weight + M 切 Y） |
| K 迭代 | 单阶段循环 | 两阶段（中间插 Y 反量化） |
| `End()` | 仅同步清理 | 额外补做末块 Y 反量化 |
| UB 复用 | 无 | weight S8 与 C S32 生命周期复用 |
| 配比 | 1:2 与 1:1（310R6） | 仅 1:2 |
| C0 对齐 | `BLOCK_CUBE=16` | `C0_SIZE_B8=32` |

### 9.2 VCV vs FixPipe 路径（ASW / IterBatch）

| 维度 | VCV | FixPipe（ASW / IterBatch） |
|---|---|---|
| 反量化执行 | AIV 软件（weight + Y） | AIC FixPipe 硬件 |
| weight 进 L0B 类型 | INT8（AIV 反量化后） | INT8/INT4（保持低比特） |
| MMAD 累加类型 | INT32 | INT32 |
| Y 反量化位置 | AIV UB（INT32→FP16） | AIC L0C→GM（INT32×scale→FP16） |
| 支持 offset | 是 | 否 |
| 支持 PerGroup/MX | 是 | 否 |
| 支持 NZ weight | 是 | 否（要求 ND） |
| 支持 perToken×perChannel 二维输出反量化 | 是（AIV Y 反量化→FP16/BF16） | 否（仅一维 scale→FP16/INT8） |
| AIV 参与 | 是（`MIX_AIC_1_2`） | 否（`AIC_ONLY`） |
| SOC 能力 | `L1_TO_BT_BF16` | `MMAD_S8S4` |

> VCV 与 FixPipe 都做 `FP16×INT8→INT32` 混合精度 MMAD，差异在 INT32 结果的去向：VCV 把 INT32 交还 AIV 做二维反量化（因 FixPipe 只能一维 scale），FixPipe 直接在 L0C→GM 阶段硬件反量化（因只需一维 scale）。VCV 是「PerGroup + NZ + perToken×perChannel 二维输出反量化」场景下 FixPipe 能力不足时的补充路径。

### 9.3 VCV 在矢量核反量化路径族中的能力定位

| 能力 | RegBase | BasicBlock | CMCT | VCV | Custom Backward | ASW | IterBatch |
|---|---|---|---|---|---|---|---|
| 反量化算法 | 矢量核 | 矢量核 | 矢量核 | 矢量核 + Y 反量化 | 矢量核 | FixPipe | FixPipe |
| AIV 参与 | 是 | 是 | 是 | 是 | 是 | 否 | 否 |
| 双向数据流 | 否 | 否 | 否 | **是** | 否 | 否 | 否 |
| NZ weight | 是 | 是 | 是 | **是** | 是 | 否 | 否 |
| PerGroup | 是 | 是 | 是 | **是** | 是 | 否 | 否 |
| offset 支持 | 是 | 是 | 是 | **是** | 是 | 否 | 否 |
| perToken×perChannel 二维输出反量化 | 否 | 否 | 否 | **是** | 否 | 否 | 否 |
| 任务比 | 1:2 | 1:2 / 1:1 | 1:2 | 1:2 | 1:2 | AIC_ONLY | AIC_ONLY |

> VCV 是唯一同时满足「NZ + PerGroup + S8S4（INT8 weight）+ perToken×perChannel 二维输出反量化」的路径，其代价是双向数据流带来的 4 套 flag 同步复杂度与 UB 生命周期复用约束。

---

## 10. 端到端时序总览

下述时序展示 VCV 在连续两个基础块（Block i 与 Block i+1）上的流水重叠，重点体现「当前块 weight 反量化 ‖ 上一块 Y 反量化」的并行：

```
AIV 子核 0/1:
  Block i:    [weight反量化 N切] ──┐                [Y反量化 M切(上一块)] ──┐
                                   │                ◀── flag 3 (AIC 写完 L0C)
                                   │ set flag 4 ──▶ (AIC 可覆盖 UB)
                                   │ set flag 8 ──▶ (AIC 可消费 weight)
  Block i+1:  [weight反量化 N切] ──┘ wait flag 9 ◀── (AIC 读完 weight)     │
                                                                             │
AIC:                                                                        │
  Block i:    wait flag 8 ◀── [MMAD L0A×L0B→L0C] ──▶ set flag 9            │
              wait flag 4 ◀── [GetTensorC L0C→UB] ──▶ set flag 3 ──────────┘
  Block i+1:  wait flag 8 ◀── [MMAD] ──▶ set flag 9
              wait flag 4 ◀── [GetTensorC] ──▶ set flag 3
```

**并行点**：

1. **weight 反量化 ‖ Y 反量化**：AIV 在 Block i+1 的 weight 反量化阶段，同时做 Block i 的 Y 反量化（两阶段 K 迭代中间插入）。
2. **AIC MMAD ‖ AIV Y 反量化**：AIC 在做 Block i+1 的 MMAD 时，AIV 在做 Block i 的 Y 反量化（flag 3/4 与 flag 8/9 独立）。
3. **UB 生命周期复用**：Block i 的 weight S8 写 L1 后，UB `[0,128KB)` 立即被 Block i-1 的 L0C(INT32) 覆盖，无需额外缓冲。

**串行点**：

1. 首块（`cvLoopIdx_ == 0`）无 Y 反量化（因尚无完成的 MMAD 结果）。
2. 末块 Y 反量化在 `End()` 中串行执行。
3. UB 的 `[0,128KB)` 在 weight 反量化与 Y 反量化之间不可同时占用，由 flag 3/4 严格隔开。

---

## 11. 相关文档

| 文档 | 涉及 VCV 的内容 |
|---|---|
| [arch35 总览](arch35_overview.md) | §3.5 VCV 路径的 Y 反量化、§5.3 VCV 路径 Y 反量化数据流 |
| [arch35 N-first 策略](arch35_n_first_strategy.md) | §10 VCV 变体：NZ + INT8 输出 + Y 反量化 |
| [arch35 反量化详细介绍](arch35_antiquant.md) | §7 VCV 路径反量化与 Y 反量化（含 `AntiQuantYB32` 微核、UB 共享与 4 套 flag） |
| [arch35 跨核同步详细介绍](arch35_cross_core_sync.md) | §5 VCV 路径跨核同步（4 套 flag、模板化同步函数、weight/Y 同步时序、End 收尾） |
| [arch35 基础块详细介绍](arch35_basic_block.md) | §8 VCV 变体（MMAD 类型变化、UB 复用、双重切分、两阶段 K 迭代、专用 flag） |
| [arch35 立方体核详细介绍](arch35_cube_core.md) | VCV INT8 Cube + L0C→UB、MatmulImpl 特殊配置 |
| [arch35 矢量核详细介绍](arch35_vector_core.md) | §8.3 VCV 路径 AIV 侧、模板化双 flag 同步 |
| [arch35 L0 详细介绍](arch35_l0.md) | §5 VCV 路径的 L0 使用（INT32 L0C→UB 中转、双 flag 同步、Y 反量化） |
| [arch35 L1 详细介绍](arch35_l1.md) | VCV 路径 L1 布局（int8 cube + Y 反量化）、模板化双 flag |
| [arch35 UB 详细介绍](arch35_ub.md) | VCV `ubOutputS32Buffer_`（248KB AIC/AIV 复用）、`InitKCG` 复用 UB |
| [arch35 Tiling 详细介绍](arch35_tiling.md) | VCV 流水线概念、VCV 数据流、RegBase/VCV TilingData |
| [arch35 Tiling Key 分派](arch35_tiling_key_dispatch.md) | s8s4 二分、FixPipe 段分派 |

---

## 12. VCV 要点总结

1. **VCV = Vector-Cube-Vector 三段式闭环**：AIV 反量化 weight（V）→ AIC 矩阵乘（C）→ AIV 做 Y 反量化（V）。普通 BasicBlock 只有前两段「V→C」，VCV 补齐第三段「→V」形成完整闭环。
2. **专为 NZ + PerGroup + S8S4 + 二维输出反量化场景**：weight 经 S8S4 反量化为 INT8（`xType == int8_t`）做 `FP16×INT8→INT32` 混合精度 MMAD；输出需 perToken×perChannel 二维 scale + bias，FixPipe 只能一维，故把 Y 反量化交还 AIV，产出 **FP16/BF16** 输出（`yType == half`）。VCV 的「INT8」指 weight（B 操作数）而非输出（见 §1.3）。
3. **双向数据流是核心特征**：AIV→AIC（weight）与 AIC→AIV（L0C INT32）双向，需 4 套 flag（8/9 同步 weight，3/4 同步 Y）解耦，是 arch35 上 flag 最多的路径。
4. **模板化同步函数**：`SetAivToAic<pipe>` 等四个函数通过 `pipe` 参数指定管道（`PIPE_MTE3`/`PIPE_MTE1`/`PIPE_FIX`/`PIPE_V`），区别于普通 BasicBlock 的硬编码管道。
5. **UB 生命周期复用**：`ubOutputS32Buffer_`（248KB）的 `[0,128KB)` 在 weight 反量化（存 INT8）与 Y 反量化（存 INT32 C）间复用，靠 flag 3/4 隔开，避免额外分配 UB。
6. **MatmulImpl 特殊配置**：C 输出位置 `TPosition::VECIN`（UB 而非 GM）、类型 `int32_t`、格式 `ND_ALIGN`、策略 `WQBmmCustomPolicy`，使 `GetTensorC(yUb)` 把 L0C(INT32) 写到 UB。
7. **双重切分负载均衡**：AIV 两子核在 weight 反量化阶段切 N（对齐 `C0_SIZE_B8=32`）、在 Y 反量化阶段切 M，分别匹配 scale 分布与写回带宽。
8. **两阶段 K 迭代**：阶段一只搬 `2*kbL1Size` 的 K 让 AIC 尽快首发 MMAD，中间插入上一块 Y 反量化，阶段二搬剩余 K——实现「当前块 weight 反量化 ‖ 上一块 Y 反量化」并行。
9. **`End()` 补做末块 Y 反量化**：因循环内 Y 反量化处理「上一块」，最后一块须在 `End()` 中补做，并消耗遗留的 weight 双缓冲 flag。
10. **仅用于 1:2 配比**：无 `__DAV_310R6__` 守卫，固定双子核切分，是 DAV_3510（V100 等）1:2 场景专属变体，310R6（1:1）不走 VCV。
11. **AIC 不做输出量化**：`cubeCompute_` 的 `yType` 实参为 `int32_t`，`SetQuantScalar`/`SetQuantVector` 分支编译期排除，AIC 仅中转原始 INT32 到 UB；所有缩放/偏置由 AIV Y 反量化完成，输出为 FP16/BF16（见 §3.5、§1.3）。
12. **代码组织现状**：`WeightQuantVcvMatmulBasicBlock` 是自包含的完整「V→C→V」实现，当前未被主分派表 `#include`/实例化；NZ + A16 场景现行走 CMCT 库 `ScmcKernel`（仅「V→C」）。本文描述的是该实现的完整设计（见 §2.4）。
