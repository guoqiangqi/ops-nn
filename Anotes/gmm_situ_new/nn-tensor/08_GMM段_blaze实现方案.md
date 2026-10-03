# GMM 段：基于 ops-tensor Blaze 的实现方案（A8W4 MoE 分组矩阵乘 → BF16）

> 选定组件：`kernel_qgmm_mix_fixpipe_quant.h`（`KernelGroupedMmadWithScaleFixpipeQuant`）。
> 直接样例：`ops-tensor/tests/ut/op_kernel/quant_grouped_matmul/gmm_fixpipe_quant.h` + `test_gmm_fixpipe_quant.cpp`（scale `[groupNum, quantGroupNum, N]` uint64、perTokenScale float `[totalM]`、groupList int64）。

## 1. 组件组装（照搬 UT，`gmm_fixpipe_quant.h:39-61`）

```cpp
#include "blaze/gemm/policy/dispatch_policy.h"
// nn 仓算子内的 include 方式参照 weight_quant_batch_matmul_v2_blaze.h:17-19

using Layout      = asc::te::nd_ext_layout_ptn;
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;   // (占位M, N, K, groupNum)
using Policy      = Blaze::Gemm::MatmulWithScaleFixpipeQuant<0UL, false,
                        Blaze::Gemm::KernelGroupedMmadWithScaleFixpipeQuant>;
using BTypeTuple  = AscendC::Std::tuple<int8_t, uint64_t>;   // (B 值类型, scale 类型)
using Mmad        = Blaze::Gemm::Block::BlockMmad<Policy, int8_t, Layout,
                        BTypeTuple, asc::te::nz_layout_ptn /* FRACTAL_NZ weight */,
                        half /* L0C/Fixpipe 中间 */, Layout, int32_t /* BiasType 槽位 */, Layout>;
using Epilogue    = Blaze::Epilogue::Block::BlockEpiloguePerTokenScale<bfloat16_t, half>;
using Scheduler   = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using Kernel      = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, Mmad, Epilogue, Scheduler>;
```

关键 static_assert（`kernel_qgmm_mix_fixpipe_quant.h:74-89`，决定改造边界）：
- A/B 仅 `int8_t`（"S8S4" 的约定：INT4 展开成 INT8 由算子实现侧在调用前完成）→ **INT4 必须解包**（§3）；
- Fixpipe scale 仅 `uint64_t` → 与业务 deqScale UINT64 一致；
- Fixpipe 中间 CType 仅 `half`；最终输出由 Epilogue 的 `OutType=bfloat16_t` 承载 → 业务 BF16 输出 ✓。

kernel 启动：`KERNEL_TYPE_MIX_AIC_1_2`（AIC 算 + AIV epilogue），`<<<coreNum>>>`。

## 2. 业务输入 → Blaze Params 映射表

（`gmm_fixpipe_quant.h:63-100` 的 params 传法 + 业务值）

| 业务输入 | Blaze 参数 | 值 / 说明 |
| --- | --- | --- |
| x (21504, 3584) INT8 ND | `params.mmadParams.aGmAddr` | totalM=21504 沿 M 按 expert 顺序拼接；`gmmParams.m` = 21504 |
| weight INT4 NZ（解包后 INT8 NZ） | `params.mmadParams.bGmAddr` | 每组 NZ 帧 `Align32(n) × Align16(k)` = 6144×3584 字节；见 §3 |
| deqScale (14, 1, 6144) UINT64 | `params.mmadParams.scaleBGmAddr` | 逻辑 shape `[G, quantGroupNum, N]`；业务 KGroupCount=1 → `quantGroupSize = k = 3584`，quantGroupNum = 1 → **[14, 1, 6144] 完全吻合**；`gmmParams.quantMode = PERCHANNEL_MODE`（KGroupCount=1 时 per-group 退化为 per-channel，走 Fixpipe 单次反量化，避免跨 K-group 的 `SetAtomicAdd<half>` 累加） |
| perTokenScale (21504,) FLOAT | `params.epilogueParams.perTokenScaleGmAddr` | float [totalM]，AIV 按 `groupMOffset + mPos` 索引（`kernel_qgmm_mix_fixpipe_quant.h:472-476`） |
| bias | ~~(14, 6144) FLOAT~~ | **接口不设 bias**（MSD 框架上游消化，见 §4.2 修订与 13 号文档）；对称量化 withOffset=false，rowSum 预处理不启用 |
| groupList (14,) INT64 | `params.groupListGmAddr` + `gmmParams.groupListType` | 均匀 14×1536：Length 型（type=1，每项 1536）或 Offset 型（type=0，累积偏移）；`gmmParams.groupNum = 14` |
| （GMM 中间输出） | `params.mmadParams.cGmAddr` = `params.epilogueParams.workspaceGmAddr` | per-core half workspace（AIC Fixpipe 写入、AIV epilogue 读出） |
| gmmOut (21504, 6144) BF16 | `params.epilogueParams.outGmAddr` | 算子 workspace 中的 GM 缓冲（段2 输入） |
| - | `params.epilogueParams.{n, baseM, baseN, withOffset}` | n=6144；withOffset=false（offset/xRowSum 传 nullptr） |

`gmmParams` 其余字段：`m=21504, n=6144, k=3584, baseM/baseN/baseK, kAL1/kBL1, nBufferNum, dbL0C`（§5 tiling）。

## 3. INT4 weight 解包（torch int32 5D → Blaze INT8 NZ）

### 3.1 布局换算

| 项 | 业务（torch int32 5D） | Blaze 目标（int8 NZ 帧） |
| --- | --- | --- |
| 逻辑 shape | (G=14, K=3584, N=6144)，每 int32 打包 8 个 INT4 | 每组 `[K, N]` int8，NZ 帧 (k1, n1, k0, n0) |
| 帧参数 | (14, n1=96=6144/64, k1=224=3584/16, k0=16, n0=8 int32/行 = 64 int4) | k1=ceil(3584/16)=224, k0=16, **n0=c0=32（int8 的 32B 对齐）**, n1=ceil(6144/32)=192 → **(14, 192, 224, 16, 32) int8** |
| 每组字节数 | 96×224×16×8×4B = 3584×6144/2 = 11.01MB | Align32(6144)×Align16(3584) = 22.02MB（`kernel_qgmm_mix_fixpipe_quant.h:273-282` 的非转置 NZ 每组偏移） |

解包操作：每 int32 → 8 个 nibble → 符号扩展为 int8；n 方向粒度 64→32 重排（每个 torch n0 块拆成 2 个 Blaze c0 块）。K/N 均整除，无 padding 问题。

### 3.2 实现路径 —— ⚠️ 2026-10-03 修订：直接复用现成组件，下表原路径①②作废

> **现成组件已存在**：ops 仓 `gmm/grouped_matmul/op_kernel/arch35/int4_weight_to_int8_preprocess.h` 的 `Int4WeightToInt8Preprocess<LayoutB>`——kernel 内 AIV 预处理（INT4 GM → INT8 NZ workspace），与 Blaze 主 kernel 同 launch（预处理 → `SyncAll<false>()` → `pipe->Reset()` → 进 kernel，组装样例 `gmm_s8s4_perchannel_tensor_api.h:62-88`）。
> 业务 torch 5D (14,96,224,16,8) = **legacy C0=64 KN-NZ** → 走其 `ConvertNzTile` 分支（`inputTransposedNz=false, inputNzC032=false`），零开发。详见 13 号文档 §3.2。

~~原路径①（host 预处理，Phase 1）/ ②（仿 GroupedWeightPrologueMx 自研 AIV prologue，Phase 2）保留备查~~。Phase 2 性能优化方向改为：评估预处理耗时（14×11MB 读 + 22MB 写，AIV 全核并行），必要时再考虑解包与 GMM 的更深度重叠。

## 4. 设计决策点

### 4.1 deqScale UINT64 的编码核对（风险点 R1，必须先验证）

- 业务：fp32 scale 在**低 32 位**（A2/A3 quant_matmul 系列的成熟约定；swiglu_quant_v2 A8W4 的 uint64 deqScale 例值 0x3D4000CC 同为低 32 位 fp32）。
- Blaze UT：`FIXPIPE_SCALE_ONE = 0x000040003F800000ULL`（`test_gmm_fixpipe_quant.cpp:38`）——高 32 位 0x4000、低 32 位 0x3F800000(=1.0f)，即 950 Fixpipe 反量化指令的 mul+shift 硬件编码。
- **行动项**：段1 落地前先跑通 UT `test_gmm_fixpipe_quant`（单测命令 `bash build.sh --opkernel -u --ops=quant_grouped_matmul`），确认 950 Fixpipe 对 uint64 deqScale 的位域预期（低32=fp32 scale 时高32 是否必须为 shift 值）；若不一致，host 侧组装 tiling/params 前做一次编码转换。另可对照 ops 仓 S8S4 先例的 scale 生成方式（同用 `GetTensorAddr<uint64_t>`）。

### 4.2 bias (14, 6144) FLOAT 的落点 —— ⚠️ 2026-10-03 修订：本节已废弃

> 业务确认：**bias 是 MSD 算法的一部分，走 INT4→INT8 解包路线时由 MSD 框架在上游消化（weightAssistMatrix 离线折算语义），融合算子接口不设 bias 输入**。原 a/b/c 三选项分析不再适用，详见 `13_swiglu_v2_A8W4_MSD机制与arch35处理.md` §2.2/§4。段1 公式简化为 `gmmOut = Fixpipe(x@w8, deqScale) × perTokenScale`（对称量化，withOffset=false，rowSum 预处理不启用）。

## 5. tiling 建议（M=21504, N=6144, K=3584, G=14）

| 参数 | 建议值 | 依据 |
| --- | --- | --- |
| baseM | 128（或 256） | 950 L0 tile；`BlockSchedulerGmmSwatWithTailSplit` 组内波前分块；UT 用例 16~64，业务 M 大可放大 |
| baseN | 128 或 256 | UB 约束：epilogue tile `ceil(baseM/2)×baseN ≤ 128×256`（GMMAQ epilogue doc 同类约束） |
| baseK | 64 或 128 | int8 L0B 对齐 16；K=3584=28×128 整除 |
| kAL1 / kBL1 | baseK×2 / baseK×2（两者整数倍关系） | `kernel_qgmm_mx` 同类约束：较大者为较小者整数倍 |
| dbL0C | 2 | L0C 双缓冲 |
| nBufferNum | 2 | UT 默认 |
| quantMode / quantGroupSize | PERCHANNEL / 任意（KGroupCount=1 不触发 per-group 累加路径） | §2 |
| coreNum | `GetAicCoreNum()`（MIX_AIC_1_2 模式 AIC:AIV=1:2） | UT 启动方式 `<<<GetAicCoreNum()>>>` |
| workspace | per-core half workspace（Blaze 按 coreNum×tile 预留）+ gmmOut 258MB | host tiling 计算；BF16 21504×6144×2B ≈ 258MB |

均匀分组 1536×14：SWAT 调度各组内 baseM=128 → 12 个 M 块/组，无尾块；N=6144/baseN=128 → 48 块；K=3584/baseK=128 → 28 次 K 迭代。

## 6. 数值路径（段1 全链）

```
AIC:  x INT8 × w INT8 → L0C int32 累加
      Fixpipe: int32 → half，同时 × deqScale[g,0,n]（uint64 硬件解码 mul+shift）
      → 写 per-core half workspace
AIV:  BlockEpiloguePerTokenScale: (fixpipe_half → FP32) × perTokenScale[m] → bfloat16_t
      → 写 gmmOut (GM)
```

精度注记：L0C int32 精确；Fixpipe half 中间（±65504 上限，业务数值由 deqScale 保证不溢出）；perTokenScale 在 FP32 域乘——与 A2/A3 上 `quant_batch_matmul` 系（out=(x@w)×deqScale×perTokenScale+bias，BF16 输出）的数值序一致。

## 7. 验证步骤

1. 先跑 tensor 仓现成 UT：`bash build.sh --opkernel -u --ops=quant_grouped_matmul`（`test_gmm_fixpipe_quant` 覆盖 PerChannel ND/NZ/ZN、PerGroup ND/NZ、withOffset）——确认环境与 uint64 scale 编码。
2. 用业务 shape 构造单测用例：G=14, m=1536(×14), n=6144, k=3584, quantMode=PERCHANNEL, groupListType=1（Length 全 1536），INT8 B（先手工解包 weight）。
3. golden：numpy int32 累加 → ×deqScale(fp32) → ×perTokenScale → +bias → BF16，rtol/atol 按 BF16 阈值 1e-3。
