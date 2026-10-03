# 类似 group_matmul_situ_quant 算子调研（ops-nn + ops-tensor）

> 调研日期：2026-10-02
> 目标：在 `ops-nn` 与 `ops-tensor` 两仓中定位与 `group_matmul_situ_quant`（分组矩阵乘 + Situ 激活 + 在位量化输出）类似的算子，整理其计算流程、输入输出 shape 与数据类型。

## 1. 语义拆解与检索结论

`group_matmul_situ_quant` 可拆为三段语义：

1. **group_matmul**：分组矩阵乘（MoE expert 场景，groupList/groupIndex 描述分组）；
2. **situ**：Situ 激活（`situ_a = β·tanh(gate/β)·sigmoid(gate)`，`situOut = situ_a × up`，gate/up 取 x 的前后半）；
3. **quant**：在位（situ/in-place）动态量化，输出低精度数据 y + 缩放因子 yScale（双输出）。

**两仓中不存在完全同名的算子**（全库 grep `group_matmul_situ|situ_quant|gmm_situ` 仅命中 `dequant_situ_quant`）。按上述三段语义的组合贴近度，选定 11 个参考算子：ops-tensor 的 grouped_matmul 全系列 5 个（GMM 主体）+ ops-nn 的 6 个（matmul+激活+量化融合、Situ 激活量化、grouped 动态量化）。

## 2. 算子清单与关联性

### ops-tensor（Blaze kernel 样例，Ascend 950）— `ops-tensor/`

| 文档 | 算子 | 关联点 | 关联度 |
| --- | --- | --- | --- |
| 01 | grouped_matmul_no_quant | 非量化 GMM 基线（groupType/groupListType 语义最全：-1/0/2 轴 + Offset/Length/Sparse） | ★★★ |
| 02 | quant_grouped_matmul_mx | MX 量化 GMM（MXFP8/MXFP4 输入 + E8M0 scale，M/K 轴分组，ND/NZ/ZN weight） | ★★★★ |
| 03 | **quant_grouped_matmul_activation_quant_mx** | **GMM → GeluTanh → MX 动态量化双输出 y/yScale，整体结构与目标算子最接近** | ★★★★★ |
| 04 | quant_grouped_matmul_cubeonly | INT8/FP8 GMM，scale 反量化在 Fixpipe 阶段（AIC-only 路径参考） | ★★★ |
| 05 | grouped_matmul_mx_a8w4 | FP8 激活 × packed FP4 weight GMM（AIV prologue 解包 + ZN 布局参考） | ★★★ |

### ops-nn（ACLNN 算子库）— `ops-nn/`

| 文档 | 算子 | 关联点 | 关联度 |
| --- | --- | --- | --- |
| 01 | **quant_matmul_activation_quant** | **matmul → gelu → MX 动态量化双输出 yOut/yScaleOut，融合结构与目标算子一致（非 grouped）**；950 专属 | ★★★★★ |
| 02 | **situ_mx_quant** | **Situ 激活 + MX 量化**（"situ_quant" 段的算子级直接实现）；950 专属 | ★★★★★ |
| 03 | **dequant_situ_quant** | **名称直接含 "situ_quant"**：dequant → Situ 激活 → quant（INT8 输出，支持 groupIndex MoE 分组）；A2/A3 | ★★★★★ |
| 04 | dequant_swiglu_quant (V1/V2) | 平行结构：dequant → Swiglu → quant；V2 支持 groupIndex + FP8/FP4 输出 + activateDim | ★★★★ |
| 05 | grouped_dynamic_mx_quant (V1/V2) | groupIndex 分组 + 32 块 MX 动态量化（FP8/FP4 + E8M0 scale），GMM 前置量化配套 | ★★★★ |
| 06 | grouped_dynamic_block_quant (V1/V2) | groupList 分组 + 矩形块粒度线性 scale 量化（FP8/HiF8 + FP32 scale），另一种 grouped 量化配套 | ★★★ |

## 3. 关键横向对比

### 输出量化（situ quant 段）对比

| 算子 | 量化算法 | y dtype | scale dtype | yScale shape 规律 |
| --- | --- | --- | --- | --- |
| quant_grouped_matmul_activation_quant_mx | MX 动态（scaleAlg 0/1/2） | FP8/FP4（同输入） | E8M0 | `[G·m, ceil(N/64)·2]`（行 × (组数,2)） |
| quant_matmul_activation_quant | MX 动态（scaleAlg 0/1/2） | FP8/FP4（同 x1） | E8M0 | `(batch, m, ceil(n/64), 2)` |
| situ_mx_quant | MX OCP | FP8 | E8M0 | `x.shape[:-1] + [ceil(H/64), 2]`，H=x 尾维/2 |
| dequant_situ_quant | static（scale+offset）/ dynamic（absmax/127） | INT8 | FP32 | `[M]`（或 x.shape[:-1]） |
| dequant_swiglu_quant V2 | static / dynamic | INT8/HiF8/FP8/FP4 | FP32 | yOut 去尾维 |
| grouped_dynamic_mx_quant | MX（scaleAlg 0/1/2） | FP8/FP4 | E8M0 | `[m/64+g, n, 2]` |
| grouped_dynamic_block_quant | 线性 scale（块 absmax/类型最大值） | HiF8/FP8 | FP32 | `[M//rowBlockSize+g, ceil(N/colBlockSize)]` |

**共性规律**：MX 系输出的 yScale 均为 E8M0 且尾维带 2（32 元素一组、双 lane 交织、64 元素寻址）；scale shape 的 dim0 均出现 `+g`（每组额外一条组边界 scale）。

### GMM 主体（group_matmul 段）对比

| 维度 | ops-tensor no_quant | ops-tensor quant_mx | ops-tensor gmmaq | ops-nn（无对应 GMM aclnn） |
| --- | --- | --- | --- | --- |
| 分组轴 | -1/0/2 | M（ND）/K（DN） | M（固定） | — |
| groupList 编码 | Offset/Length/Sparse | Offset/Length/Sparse | Length（每组=m） | dequant_situ_quant 用 groupIndex（INT64） |
| 输入 dtype | fp16/bf16/fp32 | MXFP8/MXFP4 + E8M0 | MXFP8/MXFP4 + E8M0 | — |
| 输出 | 同输入 dtype | fp16/bf16/fp32 | **FP8/FP4 + E8M0 yScale** | — |

## 4. 若实现 group_matmul_situ_quant 的组合建议

> 注：本节为第一轮参考算子调研时的初步组合思路；2026-10-03 深入分析后 GMMAQ 不可直接套用（见 12 号文档），最终方案以 §5 的 07-13 号文档为准。

- **整体框架**（GMM → 激活 → 量化双输出，AIC+AIV MIX）：~~参考 ops-tensor `quant_grouped_matmul_activation_quant_mx`~~（GMMAQ 为 MXFP8/FP4 专用，见 12 号文档差距矩阵）；最终框架 = 段1 Blaze fixpipe_quant 栈 + 段2 独立 AIV kernel（07 号文档）。
- **Situ 激活替换 GeluTanh**：公式与 activate_left 语义参考 ops-nn `situ_mx_quant` / `dequant_situ_quant`（β、linear_beta 参数）。
- **MX 动态量化 epilogue**：scaleAlg/dstTypeMax/roundMode 语义在 ops-tensor gmmaq 与 ops-nn quant_matmul_activation_quant / grouped_dynamic_mx_quant 三处一致，可互为对照。
- **MoE groupIndex 语义**（cumsum 边界、末元素=行数）：参考 ops-nn `grouped_dynamic_mx_quant`（groupIndex）与 `dequant_situ_quant`（groupIndexOptional）。
- **INT8/scale+offset 型量化路径**（若输出 INT8）：参考 ops-nn `dequant_situ_quant` 的 static/dynamic 两模式。

## 5. 业务 shape 与实现方案（2026-10-02 增补，2026-10-03 修订）

给定业务 shape（MoE W4A8 GMM → Situ 激活 → INT8 动态量化，950/arch35，基于 ops-tensor API）后的选型与落地方案：

| 文档 | 内容 |
| --- | --- |
| 07_业务shape分析与算子选型.md | 业务 shape 拆解、选型结论（GMM=Blaze `kernel_qgmm_mix_fixpipe_quant`、DSQ=K3 BF16 移植）、现有 aclnn 算子差距矩阵、两段式 vs 全融合决策 |
| 08_GMM段_blaze实现方案.md | 组件组装代码、业务→Blaze 参数映射、INT4→INT8 解包（修订：复用现成组件）、deqScale uint64 编码（R1）、tiling 建议；bias 决策已废弃 |
| 09_DSQ段_950移植方案.md | K3 BF16 kernel 的复用/重写清单、数值保真点（rint 三跳 cast、absmax/127）、950 tiling 建议值；Tanh in-place 必改项 |
| 10_融合算子落地路线.md | 新算子文件清单（nn 仓）、IR/aclnn 接口（无 bias）、两 kernel 串联、CMake/依赖接线、Phase 1-3 计划（修订版）、风险清单（R2 已消除） |
| 11_kernel2模板化方案与950API支持性核查.md | K3 全部 API 的 950 逐项核查（仅 Tanh in-place 必改）、kernel2 三方案对比（K-1 K3 移植 / K-2 cgmct 模板化 / K-3 swi_glu_quant 风格） |
| 12_GMMAQ套用分析与改造方案.md | GMMAQ 不可直接套用的五维差距矩阵、推荐改造路线（段1 fixpipe_quant + 段2 独立 AIV，0 行 tensor 仓改动）、per-row absmax 跨 tile 结构性结论 |
| 13_swiglu_v2_A8W4_MSD机制与arch35处理.md | swiglu_quant_v2 双平台真相（910B MSD 拆位 vs 950 MxA8W4/无 INT8×INT4）、MSD bias=weightAssistMatrix 离线折算、**950 S8S4 per-channel 先例（业务段1 最终模板：现成 Int4WeightToInt8Preprocess + Blaze fixpipe 两阶段单 kernel）**、业务 bias 结论（接口不设 bias） |

方案要点（2026-10-03 修订后）：新增算子 `group_matmul_situ_quant`（ops-nn），内部两段式 kernel——段1 **照抄 ops 仓 `gmm_s8s4_perchannel_tensor_api.h` 两阶段结构**（AIV `Int4WeightToInt8Preprocess`（C0=64 KN-NZ 零开发匹配业务 torch 5D）→ SyncAll → Blaze `MatmulWithScaleFixpipeQuant + BlockEpiloguePerTokenScale<bfloat16_t, half>`，PERCHANNEL，withOffset=false）；段2 移植 `DequantSituQuantK3Kernel<bfloat16_t>`（API 已核查 950 全支持，仅 Tanh 两处必改；Phase 2 可切 cgmct `BlockEpiloguePertokenQuant` 现成模板）。**接口不设 bias**（MSD 框架上游消化，R2 消除）。首要风险仅剩 R1：uint64 deqScale 高 32 位编码核对。

## 6. 目录结构

```
nn-tensor/
├── README.md                                    # 本文件（总览与对比）
├── 07_业务shape分析与算子选型.md                 # ★ 业务 shape → 选型（方案文档，下同）
├── 08_GMM段_blaze实现方案.md
├── 09_DSQ段_950移植方案.md
├── 10_融合算子落地路线.md
├── 11_kernel2模板化方案与950API支持性核查.md     # ★ 2026-10-03 增补
├── 12_GMMAQ套用分析与改造方案.md                 # ★ 2026-10-03 增补
├── 13_swiglu_v2_A8W4_MSD机制与arch35处理.md      # ★ 2026-10-03 增补（段1 最终模板）
├── ops-tensor/                                  # ops-tensor 仓 grouped_matmul 系列（参考算子调研）
│   ├── 01_grouped_matmul_no_quant.md
│   ├── 02_quant_grouped_matmul_mx.md
│   ├── 03_quant_grouped_matmul_activation_quant_mx.md   # ★ 最接近目标算子
│   ├── 04_quant_grouped_matmul_cubeonly.md
│   └── 05_grouped_matmul_mx_a8w4.md
└── ops-nn/                                      # ops-nn 仓融合量化算子（参考算子调研）
    ├── 01_quant_matmul_activation_quant.md              # ★ matmul+激活+量化融合
    ├── 02_situ_mx_quant.md                              # ★ Situ 激活+MX 量化
    ├── 03_dequant_situ_quant.md                         # ★ 名称直接对应 situ_quant
    ├── 04_dequant_swiglu_quant.md
    ├── 05_grouped_dynamic_mx_quant.md
    └── 06_grouped_dynamic_block_quant.md
```

各算子文档均含：源码路径、计算流程、输入输出表（shape/dtype/布局）、属性表、数据类型组合与约束，关键结论均标注源码文件与行号。
