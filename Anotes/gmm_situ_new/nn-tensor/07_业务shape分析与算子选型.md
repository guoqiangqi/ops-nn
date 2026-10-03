# group_matmul_situ_quant 业务 shape 分析与算子选型

> 目标：给定业务 shape，在 ops-nn / ops-tensor 两仓中选择算子套用并制定修改方案；算子需基于 ops-tensor（Blaze Tensor API）实现，支持 Ascend 950（arch35/dav-3510）。
> 前置文档：`README.md`（11 个参考算子调研）、`ops-tensor/03_quant_grouped_matmul_activation_quant_mx.md`、`ops-nn/03_dequant_situ_quant.md`。

## 1. 业务 shape 拆解

业务是 **MoE W4A8 分组矩阵乘 → Situ 激活 → INT8 动态量化** 的两段融合：

```
段1 GMM（W4A8 MoE grouped matmul）:
  x (21504, 3584) INT8 ND                -- totalM=21504（14 expert 的 token 沿 M 拼接）, K=3584
  × weight (14, 3584, 6144) INT4 FRACTAL_NZ   -- G=14, K=3584, N=6144
      torch 侧 int32 5D (14, 96, 224, 16, 8)  -- (G, n1=6144/64, k1=3584/16, k0=16, n0=8×int32=64×int4)
  + scale/deqScale (14, 1, 6144) UINT64 NCL   -- fp32 scale 打包在低 32 位；per-group，KGroupCount=1
  + perTokenScale (21504,) FLOAT              -- per-token（M 方向）
  + bias (14, 6144) FLOAT                     -- per-group per-channel
  + groupList (14,) INT64                     -- 21504 = 14×1536，均匀分组
  ⇒ gmmOut (21504, 6144) BF16

段2 DSQ（dequant_situ_quant，BF16 路径）:
  gmmOut (21504, 6144) BF16   -- [M, 2H]，M=21504，2H=6144，H=3072
  ⇒ Situ 激活（gate/up 前后半切分，activate_left=true → gate=前半）
  ⇒ y (21504, 3072) INT8 + yScale (21504,) FLOAT   -- dynamic quant（absmax/127）
```

数值公式：

```
段1: gmmOut[m, n] = ( Σ_k x[m,k]·w[g,k,n] ) × deqScale[g, 0, n] × perTokenScale[m] + bias[g, n]
段2: gate = gmmOut[:, :3072], up = gmmOut[:, 3072:]
     situ_a = β·tanh(gate/β)·sigmoid(gate)          (β=4.0)
     up'    = linearβ·tanh(up/linearβ)              (linearβ=25.0, >0 时启用)
     situOut = situ_a × up'                          -- [M, 3072]
     yScale[m] = absmax(situOut[m, :]) / 127
     y[m, :] = rint(situOut[m, :] / yScale[m])       -- INT8
```

## 2. 选型结论（先给结果）

| 段 | 选择 | 角色 |
| --- | --- | --- |
| 段1 GMM | **ops-tensor `kernel_qgmm_mix_fixpipe_quant.h`（KernelGroupedMmadWithScaleFixpipeQuant）** 组件组合；UT 直接样例：`tests/ut/op_kernel/quant_grouped_matmul/gmm_fixpipe_quant.h` + `test_gmm_fixpipe_quant.cpp` | Blaze kernel 主体，A8W8-fixpipe 分组矩阵乘，AIC Fixpipe 反量化 + AIV perTokenScale |
| 段1 参考（nn→tensor 适配层范式） | **ops-nn `matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_blaze.h`** | "nn 仓引用 tensor 仓"的现成模板（include 写法、tiling 解包、Blaze 组装、kernel 调用） |
| 段2 DSQ | **ops-nn `quant/dequant_situ_quant/op_kernel/dequant_situ_quant.h` 的 `DequantSituQuantK3Kernel<bfloat16_t>`**（tiling key `DSQ_BF16_DYNAMIC=40000`） | Situ 激活 + dynamic quant 向量 kernel，移植到 950（当前 tiling `IsCapable()` 对 RegBase SoC 返回 false，即 950 不支持——移植动机） |
| 融合先例（可选 Phase 3） | ops-tensor `kernel_qgmm_swiglu_mx.h` + `block_epilogue_swiglu_mx_quant.h`（QGMM+SwiGLU+MX，同为 2H→H 门控切分） | 全融合（单 kernel）可行性参考 |

**不选** ops-nn `weight_quant_batch_matmul_v2`（aclnnWeightQuantBatchMatmulV2/V3/Nz）作为段1 承载，理由见 §3。

## 3. 为什么现有 aclnn 算子不能直接承载（差距矩阵）

### 3.1 段1 vs aclnnWeightQuantBatchMatmulV2/V3/Nz（ops-nn）

| # | 业务需求 | 接口现状 | 判定 | 证据 |
| --- | --- | --- | --- | --- |
| 1 | x INT8 | 950 上 x 仅 FP16/BF16（binary json 18 组全 fp16/bf16） | ✗ | `op_host/op_api/aclnn_weight_quant_batch_matmul_v2.cpp:75-76,119-120` |
| 2 | perTokenScale FLOAT | 接口无此参数 | ✗ | 三接口原型（`aclnn_..._v2.cpp:1743-1892`） |
| 3 | groupList (14,) | 接口无此参数；950 aclnn 强制 x 2 维、weight 3D 专家维无处安放 | ✗ | cpp:55-56；def 无 group_list |
| 4 | deqScale UINT64 (14,1,6144) | 950 上 antiquantScale 仅 FP16/BF16/E8M0，UINT64 不支持 | ✗ | cpp:82-83；V2 文档 :136 |
| 5 | weight INT4 NZ | Nz 接口可收，但布局要求 (⌈n/16⌉,⌈k/16⌉,16,16)，与业务 torch 5D (14,96,224,16,8) 的 64 粒度 n0 分块不同，需重排 | △ | Nz 文档 :326-339 |
| 6 | bias (14,6144) FLOAT | (n,) FLOAT 仅 x=BF16 时支持 | △ | V2 文档 :456 |

结论：**必须新增算子**。但该算子的 `arch35/` 适配层（Blaze 引用方式、CMake 依赖注入）是新增算子的直接模板。

### 3.2 段1 vs ops-tensor 其他 GMM kernel

| Kernel | 差距 | 判定 |
| --- | --- | --- |
| `kernel_qgmm_mix_fixpipe_quant.h` | bias 硬编码关闭（isBias=false）；INT4 需前置解包为 INT8 | ✅ 选定（其余全匹配：INT8 A、NZ B、uint64 per-group/per-channel scale、FP32 perTokenScale、groupList 0/1/2、BF16 输出） |
| `kernel_qgmm_cube.h`（AIC-only） | 无 per-group scale、无 perTokenScale | ✗ |
| `kernel_wqgmm_mix_weight_prologue.h`（A8W4 MX） | 量化语义是 MX E8M0（scaleA/scaleB=fp8_e8m0, group=64），与 uint64 deqScale + FP32 perTokenScale 不符；但其 `GroupedWeightPrologueMx`（AIV 解包 + 共享 L1 + CrossCore ready/free）是 INT4 解包 prologue 的范式 | △ 范式参考 |
| `kernel_wqmm_mix_pergroup.h`（T-CG A8W4） | A 是 FP8、输出 INT8、无分组、groupSize 固定 32 | ✗ |
| `kernel_qgmm_mx_activation_quant.h`（GMMAQ） | MX 输入（FP8/FP4+E8M0），非 INT8×INT4+deqScale；但 AIC→workspace→AIV 融合 epilogue 结构是段2 融合的范式 | △ 范式参考 |

### 3.3 段2 vs 现有 dsq 算子

`dequant_situ_quant` 的 BF16 路径与业务**完全一致**（[M,2H] BF16 → [M,H] INT8 + [M] FLOAT，dynamic），仅芯片不支持 950：

- `dequant_situ_quant_tiling.cpp:98-104`：`IsCapable()` 对 RegBase SoC（950）返回 false → 需新写 arch35 tiling；
- kernel 侧 `DequantSituQuantK3Kernel<bfloat16_t>`（`dequant_situ_quant.h:829-1287`）为平台无关 AscendC 向量代码，可整体移植（详见 `09_DSQ段_950移植方案.md`）。

## 4. 融合形态决策：两段式 kernel（推荐） vs 单 kernel 全融合

| 形态 | 描述 | 可行性 | 结论 |
| --- | --- | --- | --- |
| **A. 两段式（推荐）** | 一个算子（一次 aclnn 调用），内部两个 kernel launch：① Blaze GMM（现成组件）→ gmmOut BF16 落 GM workspace（21504×6144×2B = 258MB）；② DSQ 向量 kernel（K3 移植）读 gmmOut → y/yScale | 组件全部现成/成熟，gmmOut 落 GM 与 A2/A3 两算子串联的数值行为一致（都有一次 BF16 舍入） | **Phase 1-2 落地** |
| B. 全融合单 kernel | Situ+quant 做成 Blaze epilogue 接在 GMM 后 | **跨 N tile 依赖**：gate/up 是 N=6144 的前后半配对，absmax 是整行 3072 归约；baseN ≤ 256 时单 tile 无法完成，需自定义 epilogue + DualDst 整行 workspace（`qgmm_swiglu_mx` 范式，寄存器级 `AscendC::Reg` 编程）+ 调度约束，工程量大 | Phase 3 可选 |

决策依据（`qgmm_swiglu_mx` 先例）：其 `BlockEpilogueSwigluMxQuant` 在 UB 内做前半/后半配对（`block_epilogue_swiglu_mx_quant.h:376-380`，gate 从 `nSrcUbAligned` 偏移读），前提是 AIC Fixpipe 已把 baseM×2H 整行块写入 workspace——对业务 2H=6144 意味着单块 baseN=6144（L0 放不下）或 epilogue 需跨块累积，故不做首选。

## 5. 总体架构（选定方案 A）

```
aclnnGroupMatmulSituQuant(x, weight, deqScale, perTokenScale, groupList, y, yScale, attrs)
        │            （无 bias 输入：bias 由 MSD 框架上游消化，见 13 号文档 §4）
        ▼ op_host (infershape / tiling / def)
        │  workspace = [expandedWeight INT8 NZ] + [gmmOut BF16 21504×6144] + [GMM per-core half workspace]
        ▼
   ┌─────────────────────────────────────────────────────────┐
   │ kernel 1: GMM（单 kernel 两阶段，MIX_AIC_1_2）             │
   │   阶段0 AIV: Int4WeightToInt8Preprocess (现成组件,        │
   │             C0=64 KN-NZ → INT8 NZ) → SyncAll → Reset      │
   │   阶段1 Blaze: AIC x(INT8)×w(INT8NZ) → L0C int32          │
   │        → Fixpipe×deqScale → half 写 per-core workspace    │
   │   AIV: BlockEpiloguePerTokenScale<bfloat16_t, half>       │
   │        (×perTokenScale, withOffset=false) → gmmOut BF16   │
   └─────────────────────────────────────────────────────────┘
         │ gmmOut (GM workspace, 258MB)
         ▼
   ┌─────────────────────────────────────────────────────────┐
   │ kernel 2: DSQ（AIV，K3 移植 或 cgmct 模板化，见 11 号文档） │
   │   整行 [1×6144] BF16 → FP32 → gate/up 切分                │
   │   → Situ 激活（Sigmoid/Tanh/Mul）→ absmax/127             │
   │   → ×invScale → rint → INT8；yScale=absmax/127 (FP32)     │
   └─────────────────────────────────────────────────────────┘
         │
         ▼ y (21504,3072) INT8 + yScale (21504,) FLOAT
```

后续文档：
- `08_GMM段_blaze实现方案.md`：组件组装、参数映射、INT4 解包、deqScale 处理、tiling。
- `09_DSQ段_950移植方案.md`：K3 移植的复用/重写清单、数值保真点。
- `10_融合算子落地路线.md`：新增算子文件清单、CMake/依赖、分阶段计划、风险。
- `11_kernel2模板化方案与950API支持性核查.md`：K3 API 950 逐项核查（仅 Tanh in-place 必改）、kernel2 三方案（K-1/K-2/K-3）。
- `12_GMMAQ套用分析与改造方案.md`：GMMAQ 不可直接套用的差距矩阵与推荐改造路线。
- `13_swiglu_v2_A8W4_MSD机制与arch35处理.md`：MSD bias 机制、arch35 A8W4 真相（S8S4 per-channel 先例）、段1 最终模板。
