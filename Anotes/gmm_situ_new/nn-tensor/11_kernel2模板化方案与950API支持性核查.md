# kernel2（DSQ 段）模板化方案与 K3 API 的 950 支持性核查

> 回答两个问题：① 方案 A 的 kernel2 能否也套用模板？② K3 移植所用 API 若只支持 910B，kernel2 有何替代方案？
> 结论先行：**K3 的 API 在 950 上几乎全部支持（担心不成立），仅 Tanh in-place 两处必改**；kernel2 可以套模板，且比 K3 移植更模板化的路线存在（cgmct `BlockEpiloguePertokenQuant` 现成组件）。

## 1. K3 API 在 950（arch35/dav-3510）的支持性核查

### 1.1 判定表（逐 API，证据 = 3510 头文件实现 + arch35 现网实例双背书）

架构对应：910B(A2/A3)=`__NPU_ARCH__ 2201`=`impl/basic_api/dav_c220/`；**950=arch35=`__NPU_ARCH__ 3510`=`impl/basic_api/dav_3510/`（全套实现目录独立存在）**。

| # | K3 用法 | 判定 | 证据 |
| --- | --- | --- | --- |
| 1 | `Sigmoid(dst, src, sharedTmp, calCount)` 4 参 | ✅ | arch 宏列表显式含 3510（`asc-devkit/include/adv_api/activation/sigmoid.h:57-61`），专用 `sigmoid_3510_impl.h`（Reg/LoadAlign→Exp→Div）；3510 实现不消耗 sharedTmp（tmpBuf 尺寸逻辑不变）；K3 用法 dst≠src 合规 |
| 2 | `Tanh(dst, src, calCount)` | ⚠️ **必改** | 3510 支持（`adv_api/math/tanh.h:32-41`，专用 `tanh_3510_impl.h`，clamp ±8.8 对 β·tanh(x/β) 数值等价），**但官方注明不允许 src/dst 地址重叠**——K3 是 `Tanh(gate, gate, ...)` in-place（dequant_situ_quant.h:1116、1125 两处） |
| 3 | `Muls/Mul/Abs/Add/Adds` | ✅ | arch35 大量实例：`ops-nn/quant/swi_glu_quant/op_kernel/arch35/swi_glu_quant.h:242-308`、`ops-transformer/mc2/moe_distribute_dispatch_v2/op_kernel/arch35/...arch35.h:423-476` |
| 4 | `Max(..., BinaryRepeatParams{1,1,1,0,8,0})` 折叠树 | ✅ | 逐参数相同实例：`moe_distribute_dispatch_setup_arch35.h:655-674`（elemPerRefFp32=64、repStride=8 与 K3 完全一致，可原样移植） |
| 5 | `WholeReduceMax(..., ORDER_ONLY_VALUE)` 8 参 | ✅⚠️ | 3510 实现支持（`dav_3510/kernel_operator_vec_reduce_impl.h:402/423`）；注意：已标 deprecated（建议迁移 `ReduceRepeat`）；依赖保留 UB（编译不能开 `--cce-disable-asc-reserved-ubuf`，默认不开） |
| 6 | `SetDeqScale(1.0f)` + 三跳 Cast 链 | ✅✅ | **arch35 有逐字节相同实现**：`ops-nn/quant/swi_glu_quant/op_kernel/arch35/swi_glu_quant_base.h:159-178`（CAST_RINT→SetDeqScale→CAST_ROUND→CAST_TRUNC 与 K3 完全同构）；第二实例 `moe_distribute_dispatch_arch35.h:435-484` |
| 7 | `DataCopyPad` GM↔UB（含右 padding） | ✅ | arch35 全量使用（`swi_glu_quant.h:212-214`、`DataCopyPadExtParams`/`PaddingMode::Compact` 变体均有） |
| 8 | `Duplicate / PipeBarrier<PIPE_V> / SetFlag/WaitFlag(V_S, MTE2_V, MTE3_MTE2, MTE3_V)` | ✅ | arch35 各有实例；`FetchEventID` 模式一致（`mc2/common/op_kernel/mc2_kernel_utils.h:22-26` 的 SyncFunc 三件套 = K3 的 V_S 用法） |
| 9 | TPipe/TQue 手写队列模型 | ✅ | **950 一等开发模式**：ops-transformer arch35 下 174 个文件使用 TQue；`cla_gate_quant_common.h:165-216` 与 K3 结构完全同型 |
| 10 | `AscendC::Reg` 命名空间 | ✅ | 公共 API（`include/basic_api/reg_compute/`，`MicroAPI = Reg` 别名），arch35 多处使用 |
| 11 | `GetCoreMemSize(UB)` | ✅ | arch35 tiling 广泛使用（host 侧 API 与芯片解耦） |

**结论：K3 移植路线成立**。必改项仅 2 处：
1. `Tanh(gate, gate, ...)` in-place → 三选一：① out-of-place（tmpBuf 有余量）；② 手动展开 `Muls(2x)→Exp→Adds(±1)→Div`（swi_glu_quant arch35 同风格，全部 ✅ API）；③ 保留实测（文档风险）；
2. 建议项：`WholeReduceMax` → 高层 `ReduceMax(dst, src, tmp, count, false)`（arch35 生态主流，`swi_glu_quant.h:302`）或 `ReduceRepeat`（官方继任者）。

### 1.2 arch35 生态的三种并存开发模式（定位 K3 移植的位置）

| 模式 | 代表算子 | 与 K3 的关系 |
| --- | --- | --- |
| 手写 TPipe/TQue + 普通高层 API | `swi_glu_quant`(arch35)、`moe_distribute_*`(arch35) | **1:1**（K3 即此模式，直接移植） |
| TPipe/TQue + `asc_vf_call(Reg/MicroAPI)` | `cla_gate_quant`(arch35) | 性能进阶方向（3510 高层 API 本身是 Reg 的封装） |
| CGMCT/Blaze 块模板 | `grouped_matmul_swiglu_quant_v2`(arch35)、ops-tensor blaze | matmul 融合专用（见 §2 模板化路线） |

**950 上没有被强制走 Blaze/CGMCT**——纯向量量化 kernel 走第一种模式完全合法。`swi_glu_quant` 就是"950 原生的 swiglu+per-token INT8 量化"算子（与 K3 只差激活公式），其 arch35 实现是 kernel2 的直接参照。

## 2. kernel2 套模板：三方案对比

### 方案 K-1：K3 移植（手写 TPipe/TQue）——功能基线

见 `09_DSQ段_950移植方案.md` + 本文 §1 修订（Tanh 两处）。整行 [1×6144] 进 UB → FP32 → Situ → absmax/127 → rint → int8。改动最小、数值语义已验证；缺点：非模板化，UB 布局/同步/padding 技巧全部自带维护。

### 方案 K-2：cgmct 模板化（swiglu_quant_v2 pertoken 先例）——推荐目标形态

**关键发现：`BlockEpiloguePertokenQuant`（`ops-transformer/gmm/common/cgmct/epilogue/block_epilogue_pertoken_quant.h`）是现成的"读 GM workspace → 整行 absmax/127 → INT8 + FLOAT yScale"组件**，与业务段2 的量化部分完全一致：

```cpp
// 接口（block_epilogue_pertoken_quant.h:89-100）
struct Arguments {
    GM_ADDR workSpaceGMAddr;    // 输入 S（激活后的值）GM
    GM_ADDR smoothScaleGMAddr;  // 可选 smooth，业务 false
    GM_ADDR yGmAddr;            // 输出 INT8 [M, H]
    GM_ADDR yScaleGmAddr;       // 输出 FLOAT [M]
    uint32_t rowLen;            // H
    uint32_t ubAvail;
    bool hasSmooth;
};
__aicore__ inline void operator()(uint32_t realM);   // 段2 入口
```

- 内部 MicroAPI 实现，**三跳 cast 链 trait 与 K3 舍入语义逐字节一致**（`castTraitF32ToI16{CAST_RINT}` → `castTraitI16ToF16{CAST_ROUND}` → `castTraitF16ToI8{CAST_TRUNC}`，:55-67）；
- 支持 INT8/INT4/FP8/HIFLOAT8 输出（`INT8_MAX_VALUE=127`，:39-47）——业务 INT8 ✅；
- 先例：swiglu_quant_v2 的 950 pertoken 路径 = 段1 `BlockEpilogueDequantSwiglu`（AIC 每 tile 两次 mmad 取 B 左/右半 + AIV dequant×scale + SwiGLU → S 写 GM）→ `SyncAll()` → 段2 `BlockEpiloguePertokenQuant(realM)` 整行 absmax（`kernel_gmm_swiglu_pertoken_quant.h:353-357`）。**跨 tile 整行 absmax 依赖的解法 = S 物化 GM + SyncAll + 独立 AIV pass**。

套用到业务（结构 = swiglu_quant_v2 pertoken，激活换 Situ）：

```
段1 GMM：Blaze fixpipe_quant（见 08 文档）→ gmmOut (M,2H) BF16 GM
段2a Situ 激活：新写 AIV kernel（或做成 epilogue）
   读 gmmOut 行 [2H] → FP32 → gate=前半(β·tanh(g/β)·sigmoid(g)) / up=后半(c·tanh(u/c))
   → S = gate_part × up_part [H] → 写 GM workspace
段2b 量化：BlockEpiloguePertokenQuant（现成，0 开发）→ y INT8 + yScale FLOAT
```

段2a 新写（Situ = K3 的 Sigmoid/Tanh/Mul 序列，§1 已证 API 全支持；比 K3 简单——无 absmax、无量化，纯 elementwise+切分）。两种组织：
- **K-2a（三段式）**：段2a 独立 kernel + 段2b 现成模板 → 多一次 S (21504×3072×4B≈258MB FP32 / 132MB BF16) GM 往返；
- **K-2b（两段式）**：把 Situ 并入段1 的 AIV epilogue（仿 `BlockEpilogueDequantSwiglu` 结构：Blaze fixpipe_quant 的 `BlockEpiloguePerTokenScale` 输出后接激活；或自写 epilogue 替换——epilogue 是鸭子类型模板参数，UT `KernelSmokeEpilogue` 已示范可外部替换）→ 段2 只剩 `BlockEpiloguePertokenQuant`。**注意**：Situ 的 gate/up 是 N 前后半配对，GMM epilogue 按 baseN tile 产出，单 tile 只有半行数据——需调度器提供 `bLeftNOffset/bRightNOffset`（`BlockSchedulerGmmSwatWithTailSplit` 的 swiglu 视图已支持，`block_scheduler_gmm_swat_with_tail_split.h:366-407`），且 AIC 需对同一 M tile 的左右半各做一次 mmad（`kernel_qgmm_swiglu_mx.h` 的 concatN 先例）——即段1 从"普通 GMM"改成"swiglu 式双半 GMM"，工程量中等。

### 方案 K-3：swi_glu_quant arch35 风格（ops-nn 亲兄弟参照）

`ops-nn/quant/swi_glu_quant/op_kernel/arch35/`（swi_glu_quant.h / _base.h / _static.h）= 950 原生 swiglu + per-token INT8 量化。把其激活部分（swish）换成 Situ 序列即得业务段2 全功能（激活+量化一体）。与 K-1 同为手写模式，但代码已是 950 原生（无移植负担）、三跳 cast/ReduceMax 用法即目标形态。

### 三方案对比与推荐

| 维度 | K-1 K3 移植 | K-2a 三段模板化 | K-2b 两段模板化 | K-3 swi_glu_quant 改 |
| --- | --- | --- | --- | --- |
| 开发量 | 小（2 处 Tanh 改动） | 中（段2a 新写 + 段2b 零） | 大（段1 改双半 GMM） | 小-中（换激活公式） |
| GM 往返 | gmmOut 1 次 | gmmOut + S 2 次 | S 1 次（gmmOut 不落直接激活）| gmmOut 1 次 |
| 模板化/可维护 | 低 | 高（段2b 复用 cgmct） | 最高（全程模板） | 低 |
| 数值风险 | 最低（已验证序列） | 低（cast 链一致） | 中（重构段1） | 低 |

**推荐**：Phase 1 用 **K-1**（或 K-3，二选一：优先 K-1 保数值、K-3 保 950 原生风格）打通功能；Phase 2 视性能切 **K-2a**（段2b 零开发是最大收益）；K-2b 仅当 gmmOut GM 往返成为带宽瓶颈且全融合（Phase 3）不做时的折中。

## 3. 对 07/09/10 文档的修订要点

1. `09` §2.2 修订：同步模型"若走 Blaze Tensor API 需重写"→ 无需，TPipe/TQue 在 950 是一等模式；新增 Tanh in-place 必改项、WholeReduceMax→ReduceMax 建议项；
2. `07` §4.2 / `10` R2 的 bias 设计决策 → **降级为"不适用"**：业务确认 bias 由 MSD 框架上游消化（weightAssistMatrix 离线语义），融合算子接口不设 bias（详见 `13_swiglu_v2_A8W4_MSD机制与arch35处理.md` §4）；
3. `10` Phase 1.2 的 INT4 host 预处理 → **直接复用现成组件** `Int4WeightToInt8Preprocess`（见 13 号文档 §3），Phase 1 即 AIV kernel 内预处理，无需 host 转换、无需 Phase 2 自研 prologue。
