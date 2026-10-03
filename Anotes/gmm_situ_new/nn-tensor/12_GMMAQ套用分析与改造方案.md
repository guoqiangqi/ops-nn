# GMMAQ（quant_grouped_matmul_activation_quant_mx）套用分析与改造方案

> 回答：`quant_grouped_matmul_activation_quant_mx` 能否直接套用到业务 shape？不能的话如何改造？
> 结论先行：**不能直接套用**（输入类型/scale 机制/激活/量化/输出五个层面全不匹配）；**推荐改造 = 路线 1：段1 用 kernel_qgmm_mix_fixpipe_quant 栈 + 段2 独立 AIV kernel，0 行 ops-tensor 改动**。GMMAQ 的真正价值是段2 的 AIV 骨架纪律与"epilogue 可替换"的组装契约。

## 1. GMMAQ 是什么（结构速览）

- Kernel：`ops-tensor/include/blaze/gemm/kernel/kernel_qgmm_mx_activation_quant.h`，`GemmUniversal` 按 `ScheduleType == KernelGroupedMmadWithScaleMxActivationQuant` 特化（dispatch_policy.h:26）。
- 数据流（与 fixpipe_quant 的 GM workspace 模式**不同**）：AIC MMAD(MX) → L0C(float) → Fixpipe `DUAL_DST_SPLIT_M` 直写 **UB 地址 0**（无 GM workspace）→ `Sync::NotifyVector` → AIV `WaitForCube` 从 UB 0 读 → 激活 → MX 量化 → GM。tile 粒度 AIC↔AIV 双向往返（kernel:442-454）。
- 组件：`BlockMmad` 特化于 `GroupedMatmulWithScaleMx`（`block_mmad_qgmm_mx.h`，E8M0 scale 走 `l0scalea/l0scaleb` 硬件通路，**在 MMAD 前生效**）；epilogue 为 MX-quant 系列（gelu/gelu_tanh/swiglu）；调度器 `BlockSchedulerGmmSwatWithTailSplit`（MxGroupInfo 视图）。
- 激活：GeluTanh/GeLU/SwiGLU 三种，公式固定**无插件机制**；量化：MX per-32-group E8M0（OCP/cuBLAS/DynDtypeRange），输出仅 fp8/fp4 + E8M0 yScale。

## 2. 直接套用差距矩阵（结论：✗ 全不匹配，仅调度兼容）

| 维度 | 业务需求 | GMMAQ 提供 | 判定 |
| --- | --- | --- | --- |
| A/B 类型 | x INT8 / weight INT4 NZ | 仅 fp8_e5m2/e4m3、fp4x2_e2m1/e1m2（block_mmad_qgmm_mx.h:302-305） | ✗ |
| scale 机制 | **deqScale uint64（fp32 低 32 位）Fixpipe 后乘** + perTokenScale float | scaleA/B **E8M0 进 MMAD 前**（硬件 l0scale 通路），无 perTokenScale 概念（Params/MxGroupInfo 均无字段） | ✗ 语义相反 |
| 激活 | Situ（β·tanh(g/β)·sigmoid(g) × c·tanh(u/c)） | GeluTanh/GeLU/SwiGLU 固定公式 | ✗ |
| 量化 | **per-row 整行 absmax/127 + rint** → INT8 + FLOAT yScale | MX per-32-group **E8M0** → fp8/fp4 | ✗ 粒度/scale dtype/算法全不同 |
| 输出 | 段1 gmmOut BF16 / 段2 INT8+FLOAT | 仅 fp8/fp4 + E8M0 | ✗ |
| 中间结构 | 两段式，gmmOut 落 GM | 单 kernel 直出，无中间输出 | ✗ |
| groupList / 调度 / 芯片 | (14,) INT64 type0/1/2；SWAT；950 | 全支持（kernel:338-355）；950 arch35 组件 | ✓ |

## 3. 改造路线

### 路线 1（推荐）：段1 = fixpipe_quant 栈；段2 = 独立 AIV kernel —— **0 行 ops-tensor 改动**

段1 逐项对齐（详见 `08_GMM段_blaze实现方案.md`）：

| 业务需求 | fixpipe_quant 栈对应 | 状态 |
| --- | --- | --- |
| x INT8 ND | `AType=int8_t`（static_assert kernel:74-75） | ✓ |
| weight INT4 NZ | 算子侧展开 int4→int8 后 `LayoutB=nz_layout_ptn` 传入——**仓内既定约定**（docs kernel_qgmm_mix_fixpipe_quant.md:17："INT4 数据展开、A4W4 激活预处理和行归约不属于本组件，由算子实现侧完成"） | ✓（现成组件 `Int4WeightToInt8Preprocess`，见 13 号文档） |
| deqScale uint64 per-channel | `X2ScaleType=uint64_t`（:76-77），PERCHANNEL 模式，`[G,1,N]` 视图（kernel:454-460） | ✓ |
| perTokenScale (M,) float | `BlockEpiloguePerTokenScale`（`(fixpipe [+xRowSum·offset]) × perTokenScale`） | ✓ |
| gmmOut BF16 | epilogue `OutType=bfloat16_t`（static_assert 允许 float/half/bf16） | ✓ |

段2 见 11 号文档（K-1/K-2/K-3 三方案）。需新写的数值组件仅两个：`Situ` 激活序列、`absmax/127` 量化（后者 K-2 路线直接用现成 `BlockEpiloguePertokenQuant`）。

**唯一可选的 ops-tensor 上游改动**：段1 fixpipe 输出 half 中转（L0C→half workspace→epilogue 转 bf16，有一次 half 舍入）；若需消除，放开 kernel:78 `CType==half` 断言改 float workspace（block_mmad_a8w8_fixpipe_quant.md:71 表明 half/bf16/float 的 Fixpipe 搬出均支持）——单行改动，低风险，可回馈上游。

### 路线 2（不推荐）：改造 GMMAQ 本体

需同时：① `block_mmad_qgmm_mx.h` 放开 int8/int4（`NEED_*_SET_L1_K_ZERO`、`MmadTraitMX`→普通 trait ≈ 把 a8w8 fixpipe 路径抄一遍）；② Params 加 deqScale/perTokenScale 字段与偏移；③ 新写 Situ epilogue；④ MX 量化换 absmax/127 并解决 per-row 跨 tile（见 §4）。**成本 ≈ 重写且丢掉 Fixpipe 反量化硬件能力，无收益**。

### 路线 3（远期）：全融合单 kernel

见 10 号文档 Phase 3。GMMAQ 的结构限制（§4）决定了它不能照搬。

## 4. GMMAQ 对段2 的真正启示（结构性结论）

1. **GMMAQ 能 tile 粒度融合的原因**：其量化粒度是 32 元素组（≤ baseN），**tile 内自洽**。业务 absmax 是**整行 3072 归约**，baseN ≤ 256 时一行跨 ~12 个 N tile——**tile 局部做不完，结构性排除 GMMAQ 式融合**；只允许：段2 独立 kernel（行数据 GM 已齐，swiglu_quant_v2 pertoken 先例 = S 物化 GM + SyncAll + 独立 AIV pass），或行级归约 workspace/atomic-max 二阶段。
2. **可复用的是 AIV 骨架纪律，不是数值组件**：UB 双缓冲自适应（按 TOTAL_UB_SIZE 降级，block_epilogue_gelu_tanh_mx_quant.h:157-163）、M 子块二分（GetTaskRation 半 M，:224-230）、`DataCopyPad` 尾块跨行拷贝（:250-263）、`WaitFlag(MTE3_V)→计算→SetFlag/WaitFlag(V_MTE3)→Copy→SetFlag(MTE3_V)` 的 copy 纪律（:232-247）。段2 无论走哪条路线都建议照此骨架。
3. **epilogue 是鸭子类型模板参数**：UT `tests/ut/op_kernel/quant_grouped_matmul_activation_quant/qgmm_mx_activation_quant.h:58-93` 的 `KernelSmokeEpilogue` 证明 epilogue 可在算子/UT 层任意替换——段1/段2 的自定义组件（Situ、absmax/127）不需要动 ops-tensor。
4. **2H 切分的现成机制**（远期全融合参考）：`kernel_qgmm_swiglu_mx.h` 证明"GMM + 2H 左右半激活 + 量化"单 kernel 在调度层（`bLeftNOffset/bRightNOffset`，block_scheduler:366-407）与 MMAD 层（`RunConcatN/CopyConcatGM2L1` 自动拼左右半）已有机制；但其限定 MXFP8 输入 + MX tile-local 量化，且 per-row absmax 跨 tile 问题依旧——作为 Phase 3 参考，不做首选。

## 5. 与 kernel_qgmm_mix_fixpipe_quant 的关系（平行兄弟，非包含）

- 二者是 `GemmUniversal` 的独立特化（ScheduleType 分流：`KernelGroupedMmadWithScaleMxActivationQuant` vs `KernelGroupedMmadWithScaleFixpipeQuant`）；BlockMmad/epilogue 家族各自独立。
- 共享物：`BlockSchedulerGmmSwatWithTailSplit`（三套视图：GetNextBlock / GetNextMxBlock / GetNextSwigluBlock）+ kernel_universal 外壳。
- 组装路径（已验证可行）：段1 `MatmulWithScaleFixpipeQuant + tuple<int8,uint64> + nz + BlockEpiloguePerTokenScale<bfloat16_t, half>`（ops 仓 `gmm_s8s4_perchannel_tensor_api.h` 已在生产使用同栈）；段2 借 GMMAQ epilogue 骨架 + 新写数值组件。
