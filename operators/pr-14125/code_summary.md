# PR 代码概要

PR: #14125 | 算子: chunk_loss_grad | 侧别: 混合

## 变更文件概览

| # | 文件 | 侧别 | 变更类型 | 说明 |
|---|------|------|---------|------|
| 1 | docs/zh/menu_aclnn_api.md | 文档 | 修改 | 菜单增加 aclnnChunkLossBackward |
| 2 | docs/zh/op_api_list.md | 文档 | 修改 | API 列表登记 ChunkLoss 反向 |
| 3 | loss/chunk_loss_grad/CMakeLists.txt | 构建 | 新增 | 注册 arch22/arch35 源与 ascend950 Tensor API include |
| 4 | loss/chunk_loss_grad/README.md | 文档 | 新增 | 中文规格：公式、约束、产品支持 |
| 5 | loss/chunk_loss_grad/README_en.md | 文档 | 新增 | 英文规格 |
| 6 | loss/chunk_loss_grad/docs/aclnnChunkLossBackward.md | 文档 | 新增 | aclnn 接口文档 |
| 7 | loss/chunk_loss_grad/examples/test_aclnn_chunk_loss_backward.cpp | 示例 | 新增 | aclnn 调用样例 |
| 8 | loss/chunk_loss_grad/op_api/aclnn_chunk_loss_backward.cpp | Host | 新增 | L2 参数校验 + Contiguous + 调 L0 |
| 9 | loss/chunk_loss_grad/op_api/aclnn_chunk_loss_backward.h | Host | 新增 | aclnn 对外声明 |
| 10 | loss/chunk_loss_grad/op_api/chunk_loss_grad.cpp | Host | 新增 | L0 `ChunkLossGrad` 入图 |
| 11 | loss/chunk_loss_grad/op_api/chunk_loss_grad.h | Host | 新增 | L0 声明 |
| 12 | loss/chunk_loss_grad/op_host/arch22/chunk_loss_grad_tiling.cpp | Host | 新增 | A2/A3 tiling 入口与 key1 条件 |
| 13 | loss/chunk_loss_grad/op_host/arch22/chunk_loss_grad_tiling_arch22.h | Host | 新增 | Arch22 TilingData 定义 |
| 14 | loss/chunk_loss_grad/op_host/arch35/chunk_loss_grad_tiling.cpp | Host | 新增 | A5 多路径 tiling（key0/1/2 + scheduleMode） |
| 15 | loss/chunk_loss_grad/op_host/arch35/chunk_loss_grad_tiling_arch35.h | Host | 新增 | Arch35 TilingData 定义 |
| 16 | loss/chunk_loss_grad/op_host/chunk_loss_grad_def.cpp | Host | 新增 | REG_OP 输入输出与平台 config |
| 17 | loss/chunk_loss_grad/op_host/chunk_loss_grad_infershape.cpp | Host | 新增 | InferShape/InferDataType |
| 18 | loss/chunk_loss_grad/op_host/chunk_loss_grad_tiling_common.h | Host | 新增 | 公共校验与 `BuildChunkLossGradTiling` |
| 19-21 | op_host/config/*/chunk_loss_grad_binary.json | Host | 新增 | 910b/910_93/950 二进制配置 |
| 22 | op_kernel/arch22/chunk_loss_grad_optimized.h | Kernel | 新增 | Arch22 单窗优化路径（key1） |
| 23 | op_kernel/arch22/chunk_loss_grad_tiling_data_arch22.h | Kernel | 新增 | Kernel 侧 Arch22 TilingData |
| 24 | op_kernel/arch35/chunk_loss_grad.cpp | Kernel | 新增 | Arch35 入口与 tiling key 派发 |
| 25 | op_kernel/arch35/chunk_loss_grad_batch.h | Kernel | 新增 | scheduleMode=3 大 stride 批路径 |
| 26 | op_kernel/arch35/chunk_loss_grad_cube.h | Kernel | 新增 | Blaze Basic Cube 封装 |
| 27 | op_kernel/arch35/chunk_loss_grad_direct.h | Kernel | 新增 | Direct CV 路径（key2，P 经 UB） |
| 28 | op_kernel/arch35/chunk_loss_grad_direct_block.h | Kernel | 新增 | DirectBlock Cube Run/RunLogitsReuse |
| 29 | op_kernel/arch35/chunk_loss_grad_direct_options.h | Kernel | 新增 | BUILD_MASK 编译选项位 |
| 30 | op_kernel/arch35/chunk_loss_grad_direct_vector.h | Kernel | 新增 | Direct 路径 VF（MakeGradientNZ） |
| 31 | op_kernel/arch35/chunk_loss_grad_fused_arch35.h | Kernel | 新增 | Opt 路径（key0，Blaze+流水） |
| 32 | op_kernel/arch35/chunk_loss_grad_legacy.h | Kernel | 新增 | Tiny 路径（key1） |
| 33 | op_kernel/arch35/chunk_loss_grad_p_gm.h | Kernel | 新增 | Direct P-via-GM 变体 |
| 34 | op_kernel/arch35/chunk_loss_grad_tiling_data_arch35.h | Kernel | 新增 | Kernel 侧 Arch35 TilingData |
| 35 | op_kernel/arch35/chunk_loss_grad_vector.h | Kernel | 新增 | MicroAPI VF：MakeGradient/Accumulate |
| 36 | op_kernel/chunk_loss_grad.cpp | Kernel | 新增 | Arch22 入口（key0 native / key1 opt） |
| 37 | op_kernel/common/chunk_loss_grad_fused.h | Kernel | 新增 | Arch22 native 通用路径 |
| 38-45 | tests/**、torch_extension/** | 测试/扩展 | 新增 | UT/ST 与 torch 扩展 |

---

## 文件1: op_kernel/chunk_loss_grad.cpp（Kernel侧）

### 变更概要
新增 Arch22（ascend910b/910_93）kernel 入口：`KERNEL_TYPE_MIX_AIC_1_2`，按 `TILING_KEY` 派发 opt/native。

### 代码脉络
**入口**: `chunk_loss_grad` → **数据流**: GM(hidden/weight/labels/softmaxMax/softmaxSum/gradOutput) + TilingData → Init/Process → **计算核心**: Cube logits + Vector MakeG + Cube weight + Vector Reduce → **输出**: `gradWeightOut` GM

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| TILING_KEY_IS(1) | 27-30 | Host 判定完整 Cube 单窗（N/H/V 对齐） | `ChunkLossGradArch22Opt::Kernel` | Init/Process |
| TILING_KEY_IS(0) | 31-35 | 默认/回退 | `ChunkLossGradNative::Kernel` | Init/Process |

**关键变量**:
| 变量 | 来源 | 用途 |
|------|------|------|
| tilingData | GET_TILING_DATA_WITH_STRUCT | 形状、tile、workspace、alpha、ignoreIndex |
| DTYPE_HIDDEN | 编译期二进制 | FP16/BF16 模板实参 |

### 业务语义（Kernel 侧）
**数学运算**: ℓ=hWᵀ；g=α(exp(ℓ−m)/s − 1[j=y])（ignore 行清零）；D=q·gᵀh | **计算模式**: AIC-AIV MIX Cooperative | **同步契约**: AIC↔AIV CrossCore（LOGITS/G/PARTIAL/SLOT）

**分支业务含义**:
| 分支条件 | 位置(行) | 业务含义 | 变更? |
|---------|---------|---------|-------|
| key1 | 27 | 单 token 窗优化路径 | 新增 |
| key0 | 31 | 通用多窗路径 | 新增 |

**模板参数语义**:
| 参数 | 取值 | 业务含义 | 变更? |
|------|------|---------|-------|
| DTYPE_HIDDEN | half/bfloat16_t | 隐藏态/权重精度 | 新增 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| tilingData | arch22 tiling_data h:19-36 | Host BuildChunkLossGradTiling | tiling_common.h:45-109 | TilingData传递 |

---

## 文件2: op_kernel/arch35/chunk_loss_grad.cpp（Kernel侧）

### 变更概要
新增 Arch35（ascend950）入口：key2 Direct/PGm、key1 Legacy、key0 Opt/Batch（由 scheduleMode 再分）。

### 代码脉络
**入口**: `chunk_loss_grad` → **数据流**: 同 Arch22 + Arch35 扩展字段（scheduleMode/slotCount/tokenPitch…） → **计算核心**: 多后端派发 → **输出**: gradWeightOut

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| TILING_KEY_IS(2) & P_VIA_GM | 30-35 | largeDense + L1/UB 满足 + BUILD_MASK | `ChunkLossGradPGm::GemmUniversal` | InitSocState/Process |
| TILING_KEY_IS(2) else | 36-39 | 同上，P 走 UB | `ChunkLossGradDirect::GemmUniversal` | InitSocState/Process |
| TILING_KEY_IS(1) | 41-44 | N≤4,H≤32,V≤32 tiny | `ChunkLossGradLegacy::Kernel` | Process |
| key0 & scheduleMode==3 | 46-49 | hiddenDim>65535 回退 | `ChunkLossGradBatch::Kernel` | Process |
| key0 else | 50-54 | 常规 Opt（Blaze） | `ChunkLossGradOpt::Kernel` | InitSocState/Process |

**关键变量**:
| 变量 | 来源 | 用途 |
|------|------|------|
| tilingData.scheduleMode | Host arch35 tiling | 选择 Batch/流水/Direct options 编码 |
| BUILD_MASK | direct_options.h | 编译期 Direct 特性开关 |

### 业务语义（Kernel 侧）
**数学运算**: 同公式 | **计算模式**: AIC-AIV MIX Cooperative；Direct 路径叠加 5-Stage Cube Pipeline（BlockMmad + L0C→UB/Fixpipe） | **同步契约**: AIC↔AIV CrossCore + 核内 HardEvent（MTE↔V / FIX↔M）

**模板参数语义**:
| 参数 | 取值 | 业务含义 | 变更? |
|------|------|---------|-------|
| DTYPE_HIDDEN | half/bf16 | 输入输出精度；BF16 启用更完整 BUILD_MASK | 新增 |

---

## 文件3: op_kernel/common/chunk_loss_grad_fused.h（Kernel侧）

### 变更概要
Arch22 native（及概念同源）通用 MIX 实现：按 vocab/token 双层窗循环，AIC 两次 Matmul，AIV MakeG+ReduceWeight。

### 代码脉络
**入口**: `Kernel::Process` → **数据流**: workspace 分 logits/logitsGrad/partial/accum → **计算核心**: `ComputeLogits`→`MakeG`→`ComputeWeight`→`ReduceWeight` → **输出**: 末 token 窗 Cast 写 GM

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| ASCEND_IS_AIC/AIV | 88-106 | MIX 角色 | Cube vs Vector 握手 | CrossCore* |
| label==ignoreIndex | 143,166-169 | 忽略标签 | Duplicate(g,0) | Duplicate |
| tokenOffset!=0 | 197-203 | 非首窗 | Add 累加到 accum | Add/DataCopyPad |
| final | 205-215 | 末窗 | Muls(q)+Cast 写输出 | Muls/Cast |

**关键变量**:
| 变量 | 来源 | 用途 |
|------|------|------|
| group/lane | GetBlockIdx | MIX 组与 AIV 车道（偶数/奇数） |
| vectorChunk | tiling | UB 向量块元素数 |
| alpha / ignoreIndex | tiling | 归一化系数与忽略标签 |

### 业务语义（Kernel 侧）
**数学运算**: MakeG 实现 g；Reduce 实现跨 N 累加后乘 q | **计算模式**: AIC-AIV MIX Cooperative；AIV 侧 Simple Vector Pipeline（单缓冲 TQue depth=1） | **同步契约**: CrossCore LOGITS_READY=8 / G_READY=9 / PARTIAL_READY=10 / SLOT_RELEASED=11；核内 V_S/S_V、V_MTE3/MTE3_V

---

## 文件4: op_kernel/arch22/chunk_loss_grad_optimized.h（Kernel侧）

### 变更概要
单 token 窗优化：缓存 max/sum/labels/upstream，批处理 MakeG（Brcb+双缓冲 Prefetch），双车道 Reduce。

### 代码脉络
**入口**: `Kernel::Process` → **数据流**: 一次 logits/weight Cube，无 accum 槽 → **计算核心**: `MakeGBatched` + `ReduceWeight` → **输出**: 直接写 gradWeight

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| ignored bit | 302-309 | 批内忽略行 | Duplicate 行清零 | Duplicate |
| targetHeads | 251-273 | 本 tile 含正确类 | SetValue−1 | HardEvent V_S |

### 业务语义（Kernel 侧）
**计算模式**: AIC-AIV MIX + Double Buffer Vector（input/output 2-slot HardEvent） | **同步契约**: 同 CrossCore 四握手；MTE2↔V / V↔MTE3 双缓冲

**模板参数语义**: InputType × Tiling

---

## 文件5: op_kernel/arch35/chunk_loss_grad_fused_arch35.h（Kernel侧）

### 变更概要
Arch35 Opt：Blaze Cube + 转置布局 MakeG（vocab 半切到两 AIV）+ 可选双 slot 流水 `ProcessPipeline`。

### 代码脉络
**入口**: `Process` → scheduleMode==2 且 chunks>1 走 Pipeline，否则 Serial → MakeG/Reduce

**分支业务含义**:
| 分支条件 | 位置(行) | 业务含义 | 变更? |
|---------|---------|---------|-------|
| scheduleMode==2 && chunks>1 | 94-98 | 多 chunk 双 slot 前瞻流水 | 新增 |
| residentAccum | 114-118 | UB 常驻累加器 vs 分段 | 新增 |
| deferred alpha | 140 | α 过大/过小则延后乘 | 新增 |

### 业务语义（Kernel 侧）
**计算模式**: AIC-AIV MIX + Blaze BlockMmad（近 5-Stage Cube） | **同步契约**: GroupSync 每 slot 独立 flag（2+slot…8+slot）

---

## 文件6: op_kernel/arch35/chunk_loss_grad_direct.h / p_gm.h（Kernel侧）

### 变更概要
largeDense Direct 路径：logits L0C→UB epilogue 直通；G 写 L1 NZ；weight Cube 从 L1×GM；Vector Finalize 输出。`p_gm` 将 P 落到 GM workspace。

### 代码脉络
**入口**: `GemmUniversal::Process` → AIC `ProduceG`/`Weight`，AIV `MakeFullG`/`Finalize`

**关键变量**:
| 变量 | 来源 | 用途 |
|------|------|------|
| CV_N=128 | 常量 | token 分片 |
| P_H=256 | 常量 | H 维 weight 分片 |
| G_L1_BASE=256KiB | 常量 | L1 中 G NZ 基址 |
| scheduleMode>>MODE_SHIFT | tiling | 运行时 options 位 |

### 业务语义（Kernel 侧）
**计算模式**: 5-Stage Cube Pipeline（DirectBlock）+ AIC-AIV MIX + Compile-Time Branch Dispatch（`if constexpr` options） | **同步契约**: DirectSync Tile/G/P Ready/Free（AIC↔AIV）；L0C FIX_M；可选 OUTPUT_DOUBLE_BUFFER

---

## 文件7: op_kernel/arch35/chunk_loss_grad_legacy.h / batch.h（Kernel侧）

### 变更概要
- Legacy：tiny 形状，MatmulIntf + MicroAPI MakeG，逻辑同 native。
- Batch：`hiddenDim>65535` 时启用；MakeG 按行批拷贝 max/sum/labels。

### 业务语义（Kernel 侧）
**计算模式**: AIC-AIV MIX Cooperative | **同步契约**: GroupSync flag 4–7

---

## 文件8: op_kernel/arch35/chunk_loss_grad_vector.h / direct_vector.h（Kernel侧）

### 变更概要
SIMD-Regbase VF：`MakeGradientVF`/`MakeGradientRowsVF`/`MakeGradientNZ*` 实现 softmax 梯度；`AccumulateVF` 实现跨窗累加与最终 Cast。

### 业务语义（Kernel 侧）
**数学运算**: g=α(softmax(ℓ)−e_y)；ignore→0 | **计算模式**: Multi-Step Vector Decomposition（VF 链）+ Compile-Time Branch（precise Exp/Div、addOld、final）

---

## 文件9: op_host/chunk_loss_grad_tiling_common.h（Host侧 tiling）

### 变更概要
公共 `BuildChunkLossGradTiling`：校验 alpha/shape/dtype、算 core 组、workspace、Cube tiling。

### 业务语义（tiling 实现）
**切分策略**: 按 vocab 轴分核组（VOCAB_TILE），按 token 轴 TOKEN_TILE 滑窗；每组 1 AIC + 2 AIV | **Buffer策略**: 单缓冲 VECIN/VECOUT 预算校验 `4096*(4+4+2)+8192`

**校验策略**:
| 校验条件 | 位置(行) | 数学不变量 | 变更? |
|---------|---------|-----------|-------|
| context/平台/shape 非空 | 45-47 | 指针有效 | 新增 |
| alpha 有限且 >0 | 49-51 | α∈(0,+∞)∩finite | 新增 |
| hidden/weight 2D 且 H 对齐 | 55-61 | dim=2，weight[1]=H，尺寸>0≤INT32_MAX | 新增 |
| dtype FP16/BF16 一致 | 63-65 | 输入精度契约 | 新增 |
| labels/max/sum/[N]，gradOut[1]，dtype | 67-74 | 附属输入形状 | 新增 |
| aic≥1 且 aiv≥2*groups | 77-79 | MIX 1:2 核资源 | 新增 |
| workspace 溢出 | 98-99 | perCore*groups 不溢出 | 新增 |
| UB 下限 | 108-109 | 向量队列可放下 | 新增 |
| Cube GetTiling 成功 | 126-128 | logits/weight 两套 TCubeTiling | 新增 |

**切分变量语义**:
| 变量 | 公式 | 业务含义 | 变更? |
|------|------|---------|-------|
| numCoreGroups | min(aic,(V+Vt-1)/Vt) | 并行 MIX 组数 | 新增 |
| logitsBytes | align512(Nt*Vt*4) | logits FP32 workspace | 新增 |
| logitsGradBytes | align512(Nt*Vt*2) | g 低精度 workspace | 新增 |
| partialBytes | align512(Vt*H*4) | 部分 D FP32 | 新增 |
| perCore | L+G+2*P | 每组 workspace | 新增 |
| vectorChunk | 4096 | 默认向量块 | 新增 |

**TilingKey 语义**:
| 轴 | 取值 | 业务含义 | 变更? |
|----|------|---------|-------|
| key | 0（本函数默认） | native/通用 | 新增 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| alpha | Attr GetFloat(0) | GetChunkLossGradAlpha:35-39 | 49-51 | 外部输入(Attr) |
| ignoreIndex | Attr GetInt(1) | GetChunkLossGradIgnoreIndex:29-33 默认-100 | aclnn CheckParams | 外部输入(Attr) |
| numTokens/hiddenDim/vocabSize | InputShape | 58 | 59-61 | 外部输入(Shape) |
| coreNum | platform aic | 77 | 78-79 | 硬件配置 |

---

## 文件10: op_host/arch22/chunk_loss_grad_tiling.cpp（Host侧 tiling）

### 变更概要
满足 N∈[128,512]∧N%128=0，H∈[128,8192]∧H%128=0，V≥1024∧V%128=0 时用 TOKEN=512/VOCAB=128 并 SetTilingKey(1)；失败或未命中回退 TOKEN=32/VOCAB=128 key0。

### 业务语义（tiling 实现）
**切分策略**: 完整 Cube 单窗 vs 小窗多步 | **TilingKey**: 1=opt，0=native

---

## 文件11: op_host/arch35/chunk_loss_grad_tiling.cpp（Host侧 tiling）

### 变更概要
在 common Build 之后：tiny→key1；H>65535→scheduleMode=3；largeDense 且偶 V、L1/UB 够→Direct key2；否则动态缩小 tokenTile/vectorChunk，scheduleMode=1/2，key0。

### 业务语义（tiling 实现）
**切分策略**: vocab 轴分核；token 轴 Nt；Direct 固定 tokenTile=128 | **Buffer策略**: Direct 双 L1 G slot + UB 向量预算；Opt 比较 resident/segmented accum

**校验策略**:
| 校验条件 | 位置(行) | 数学不变量 | 变更? |
|---------|---------|-----------|-------|
| Direct L1/UB/AIV 资源 | 95-96 | 256KiB+2*gL1≤L1；vectorBytes+16KiB≤UB；aiv≥2*groups | 新增 |
| perCore 溢出 | 100-101,189-191 | workspace 可表示 | 新增 |
| tokenTile 缩到 16 仍不 fit | 171-172 | UB 可放下 staging+accum | 新增 |

**切分变量语义**:
| 变量 | 公式 | 业务含义 | 变更? |
|------|------|---------|-------|
| vocabTileSize | largeDense?64/128:16（或256特例） | V 维 tile，保证 ≥4*aic 任务 | 新增 |
| tokenTileSize | min(N,512/256) 可折半 | N 维窗 | 新增 |
| slots | numTokenChunks>1 或 tasks>groups →2 | GM L/G/P 双槽前瞻 | 新增 |
| scheduleMode | 1/2/3/5\|(options<<8) | 串行/流水/Batch/Direct | 新增 |
| residentAccum | 非单窗且 mode0 | UB 常驻累加 | 新增 |

**TilingKey 语义**:
| 轴 | 取值 | 业务含义 | 变更? |
|----|------|---------|-------|
| 1 | tiny | Legacy | 新增 |
| 2 | Direct | L0C→UB + L1 G | 新增 |
| 0 | Opt/Batch | Blaze 或 Batch | 新增 |

---

## 文件12: op_host/chunk_loss_grad_def.cpp / infershape.cpp（Host侧）

### 变更概要
- Def：6 入 1 出，Attr alpha/ignore_index，平台 910b/910_93/950（950 指 arch35 kernelSrc）。
- Infer：输出 shape/dtype = weight。

### 业务语义（tiling 实现）
非 tiling 文件；Infer 不校验数值，仅传 shape/type。

---

## 文件13: op_api/aclnn_chunk_loss_backward.cpp / chunk_loss_grad.cpp（Host侧）

### 变更概要
L2：ND、dtype、shape、alpha、SOC、非别名校验 → Contiguous → L0 `ChunkLossGrad` → ViewCopy。L0：AllocTensor + ADD_TO_LAUNCHER_LIST_AICORE。

### 代码脉络
**入口**: `aclnnChunkLossBackwardGetWorkspaceSize` → CheckParams → l0op::ChunkLossGrad → **输出**: gradWeightOut

**校验策略**（aclnn，供跨文件防御）:
| 校验条件 | 位置(行) | 数学不变量 | 变更? |
|---------|---------|-----------|-------|
| 非空 ND | 55-60 | 格式契约 | 新增 |
| 输出不别名输入 | 62-65 | 无原地 | 新增 |
| dtype 组合 | 67-75 | FP16/BF16+INT64+FP32 | 新增 |
| shape N,H,V 与附属 | 33-51,76 | 2D/[N]/[1]，元素积防溢出 | 新增 |
| alpha 有限正且 float 可表 | 78-83 | α>0 | 新增 |
| SOC A2/A3/A5 | 84-87 | 平台支持 | 新增 |

---

## 函数清单（全变更文件汇总）

| 函数 | 签名 | 行范围 | 所属文件 | 角色 | 变更? |
|------|------|--------|---------|------|-------|
| chunk_loss_grad | `__global__ __aicore__ void (GM_ADDR×9)` | 20-36 | op_kernel/chunk_loss_grad.cpp | 入口 | 新增 |
| chunk_loss_grad | 同上 | 23-57 | op_kernel/arch35/chunk_loss_grad.cpp | 入口 | 新增 |
| ChunkLossGradNative::Kernel::Init/Process/ComputeLogits/ComputeWeight/MakeG/ReduceWeight | template | 43-228 | common/chunk_loss_grad_fused.h | 计算 | 新增 |
| ChunkLossGradArch22Opt::Kernel::* | template | 53-338 | arch22/chunk_loss_grad_optimized.h | 计算 | 新增 |
| ChunkLossGradOpt::Kernel::* | template | 46-320+ | arch35/chunk_loss_grad_fused_arch35.h | 计算 | 新增 |
| ChunkLossGradOpt::Cube::Compute | template | 31-97 | arch35/chunk_loss_grad_cube.h | 计算 | 新增 |
| ChunkLossGradLegacy::Kernel::* | template | 55-198+ | arch35/chunk_loss_grad_legacy.h | 计算 | 新增 |
| ChunkLossGradBatch::Kernel::* | template | 55-222+ | arch35/chunk_loss_grad_batch.h | 计算 | 新增 |
| ChunkLossGradDirect::GemmUniversal::* | template | 359-511 | arch35/chunk_loss_grad_direct.h | 计算 | 新增 |
| ChunkLossGradDirect::VectorStage::* | template | 85-341 | arch35/chunk_loss_grad_direct.h | 计算 | 新增 |
| ChunkLossGradDirect::DirectBlock::Run/RunLogitsReuse | template | 48-265+ | arch35/chunk_loss_grad_direct_block.h | 计算 | 新增 |
| ChunkLossGradPGm::GemmUniversal::* | template | 285-362+ | arch35/chunk_loss_grad_p_gm.h | 计算 | 新增 |
| MakeGradientVF/AccumulateVF/MakeGradientRowsVF… | `__simd_vf__` | 29-248+ | arch35/chunk_loss_grad_vector.h | 计算 | 新增 |
| MakeGradientNZ* | `__simd_vf__` | 24-106+ | arch35/chunk_loss_grad_direct_vector.h | 计算 | 新增 |
| BuildChunkLossGradTiling | template ge::graphStatus | 42-140 | op_host/chunk_loss_grad_tiling_common.h | 入口/tiling | 新增 |
| Tiling (arch22) | ge::graphStatus(TilingContext*) | 14-34 | op_host/arch22/…tiling.cpp | 入口 | 新增 |
| Tiling (arch35) | ge::graphStatus(TilingContext*) | 25-223 | op_host/arch35/…tiling.cpp | 入口 | 新增 |
| InferShape/InferType | graphStatus | 18-29 | op_host/chunk_loss_grad_infershape.cpp | 入口 | 新增 |
| ChunkLossGrad (OpDef ctor) | explicit | 20-68 | op_host/chunk_loss_grad_def.cpp | 入口 | 新增 |
| aclnnChunkLossBackwardGetWorkspaceSize | aclnnStatus | 93-126 | op_api/aclnn_chunk_loss_backward.cpp | 入口 | 新增 |
| aclnnChunkLossBackward | aclnnStatus | 127-132 | op_api/aclnn_chunk_loss_backward.cpp | 入口 | 新增 |
| CheckParams/CheckShape | 本地 | 33-90 | op_api/aclnn_chunk_loss_backward.cpp | 辅助 | 新增 |
| l0op::ChunkLossGrad | const aclTensor* | 24-37 | op_api/chunk_loss_grad.cpp | 入口 | 新增 |

## 调用关系图（变更函数）

| 函数 | 调用者 | 调用者计数 | 无外部调用者? | 重复调用链? |
|------|--------|-----------|--------------|------------|
| chunk_loss_grad (arch22/35) | 运行时按 binary 加载 | 0（框架） | 是,白名单:Kernel入口 | |
| ChunkLossGradNative::Kernel::Process | chunk_loss_grad key0 | 1 | 否 | |
| ChunkLossGradArch22Opt::Kernel::Process | chunk_loss_grad key1 | 1 | 否 | |
| ChunkLossGradOpt::Kernel::Process | arch35 key0 | 1 | 否 | |
| ChunkLossGradLegacy::Kernel::Process | arch35 key1 | 1 | 否 | |
| ChunkLossGradBatch::Kernel::Process | arch35 key0+mode3 | 1 | 否 | |
| ChunkLossGradDirect::GemmUniversal::Process | arch35 key2 (!P_VIA_GM) | 1 | 否 | |
| ChunkLossGradPGm::GemmUniversal::Process | arch35 key2 (P_VIA_GM) | 1 | 否 | |
| BuildChunkLossGradTiling | arch22 Tiling; arch35 Tiling | 2+ | 否 | arch22 成功/失败两处；arch35 先调一次 |
| Tiling(arch22/35) | IMPL_OP_OPTILING 注册 | 0（框架） | 是,白名单:宏注册 | |
| InferShape/InferType | IMPL_OP_INFERSHAPE | 0（框架） | 是,白名单:宏注册 | |
| ChunkLossGrad OpDef | OP_ADD | 0（框架） | 是,白名单:宏注册 | |
| aclnnChunkLossBackwardGetWorkspaceSize | 外部 aclnn | 0（框架） | 是,白名单:extern C | |
| l0op::ChunkLossGrad | aclnn GetWorkspaceSize | 1 | 否 | |
| CheckParams | GetWorkspaceSize | 1 | 否 | |

## API 调用索引（全变更文件汇总）

| API | 行号(代表) | 所属文件 | 上下文 | 变更? |
|-----|------|---------|--------|-------|
| matmul::MatmulImpl::IterateAll | fused.h:124,133; optimized; legacy; batch | 多文件 | logits/weight Cube | 新增 |
| Blaze::Gemm::Block::BlockMmad / Cube::Compute | cube.h:31+; fused_arch35 | Opt Cube | 新增 |
| DirectBlock::Run / RunLogitsReuse | direct_block.h | Direct Cube+L0C→UB | 新增 |
| DataCopyPad / DataCopy | fused/optimized/legacy/batch/opt/direct | GM↔UB | 新增 |
| Exp/Adds/Muls/Mul/Sub/Add/Cast/Duplicate/Brcb | fused/optimized/VF | Softmax 梯度与累加 | 新增 |
| EnQue/DeQue | fused/legacy/batch | 单缓冲 TQue | 新增 |
| InitBuffer | 各 Kernel Init | TQue/TBuf/UB | 新增 |
| CrossCoreSetFlag/WaitFlag | 各 GroupSync/DirectSync | AIC↔AIV | 新增 |
| SetFlag/WaitFlag HardEvent | 多文件 | MTE↔V / V↔S / FIX↔M | 新增 |
| PipeBarrier | 多文件 | PIPE_V/PIPE_ALL | 新增 |
| MicroAPI LoadAlign/Exp/Div/Select/StoreAlign | vector.h / direct_vector.h | VF 内核 | 新增 |
| asc::te::copy (l0c_to_ub) | direct.h:416-418 | Fixpipe 到 UB | 新增 |

## 常量清单（全变更文件汇总）

| 常量 | 值 | 位置(文件:行) | 用途 | 变更? |
|------|-----|-------------|------|-------|
| LOGITS_READY/G_READY/PARTIAL_READY/SLOT_RELEASED | 8/9/10/11 | common/chunk_loss_grad_fused.h:21-24 | Arch22 CrossCore | 新增 |
| 同上 | 4/5/6/7 | legacy.h/batch.h:23-26 | Arch35 legacy/batch | 新增 |
| VOCAB_TILE / MAX_LANE_ROWS / BATCH_ROWS | 128/256/16 | optimized.h:25-27 | Opt 批处理 | 新增 |
| VECTOR_ELEMENTS | 16*128=2048 | optimized.h:34 | 双缓冲块 | 新增 |
| MM_CONFIG | GetMDLConfig(...) | fused/optimized/legacy/batch | Matmul 配置 | 新增 |
| BUILD_MASK | 931 | direct_options.h:20 | Direct 编译选项位或 | 新增 |
| BF16_VT128…REUSE_LOGITS_L0A | 1…512 | direct_options.h:21-29 | 选项位 | 新增 |
| MODE_SHIFT | 8 | direct_options.h:30 | scheduleMode 高位 options | 新增 |
| CV_N / P_H / G_L1_BASE | 128/256/256KiB | direct.h:23-25 | Direct 几何与 L1 | 新增 |
| FLOAT_LANES | 64 | vector.h:21 | VF 通道数 | 新增 |
| RESERVE | 16KiB | arch35 tiling.cpp:22 | UB 预留 | 新增 |

## TilingData 值域溯源（全仓）

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 | 变更? |
|---------------|---------------------|------|---------|------|-------|
| numTokens | tiling_common:85; arch35:107/197 | hiddenShape[0] | shape | >0 ≤INT32_MAX | 新增 |
| hiddenDim | tiling_common:86 | hiddenShape[1] | shape | =weight[1] | 新增 |
| vocabSize | tiling_common:87 | weightShape[0] | shape | >0 | 新增 |
| coreNum | tiling_common:88; arch35:110/200 | min(aic,(V+Vt-1)/Vt) | aic,V,Vt | aiv≥2*coreNum | 新增 |
| tokenTile | common 模板参 / arch35:111/201 | TOKEN_TILE 或动态 | N,UB | Direct 固定 128 | 新增 |
| vocabTile | common VOCAB_TILE / arch35:112/202 | 16/64/128/256… | V,dtype,aic | Direct 可折半 | 新增 |
| vectorChunk | common:91=4096; arch35:113/203 | vectorElements | UB | ≥1024 折半 | 新增 |
| logitsBytes | common:93; arch35:204 / Direct=0 | align512(Nt*Vt*4) | Nt,Vt | Direct 无 GM L | 新增 |
| logitsGradBytes | common:94; arch35:205 / Direct=0 | align512(Nt*Vt*2) | | | 新增 |
| partialBytes | common:95; arch35:98/206 | align512(Vt*H*4) 或 Direct partial | | | 新增 |
| coreWorkspaceBytes | common:96; arch35:117/207 | perCore | slots | 防溢出 | 新增 |
| logitsTiling/weightTiling | common:126-127 | MultiCoreMatmulTiling | shape,dtype | GetTiling≥0；Direct 路径不依赖 | 新增 |
| scheduleMode | arch35 only | 1/2/3/5\|(opt<<8) | 路径 | Arch22 结构无此字段 | 新增 |
| tokenPitch | arch35:119/209 | Align(Nt或tokenTile,16) | | | 新增 |
| cacheElements | arch35:120/210 | Align(*,64) | | | 新增 |
| residentAccum | arch35:211 | 0/1 | UB 模式 | | 新增 |
| accumElements | arch35:212 | lane 累加元素 | | | 新增 |
| slotCount | arch35:123/213 | 1/2 | 流水 | Direct=2 | 新增 |
| ignoreIndex | common:84 | Attr 默认-100 | Attr | | 新增 |
| alpha | common:82 | Attr float | Attr | finite 且 >0 | 新增 |
| reserved | common:83 | 0 | | | 新增 |

## 芯片架构参数

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| aicNum (910B2 典型) | 24 | npu-arch / platform.GetCoreNumAic() | numCoreGroups 上限、Direct 任务波次 |
| aivNum | 2×aic（MIX 1:2） | GetCoreNumAiv() | 要求 aiv≥2*groups |
| UB (DAV_2201) | 192 KiB | GetCoreMemSize(UB) / npu-arch | common UB 下限校验；arch22 opt 静态断言 |
| UB (DAV_3510) | 248 KiB 每 AIV | GetCoreMemSize(UB) | arch35 vectorBytes+RESERVE |
| L1 (DAV_3510) | 512 KiB | GetCoreMemSize(L1) | Direct：256KiB+2*gL1 ≤ L1 |
| L0C (DAV_3510) | 256 KiB | npu-arch | Direct/Blaze Cube 输出缓冲能力 |
| 对齐 | 16/64/512 B | 代码 Align | pitch、cache、workspace |

## 跨文件防御摘要

| 关联文件 | 关键发现 | 位置(文件:行) | 变更文件? | 影响范围 |
|---------|---------|-------------|----------|---------|
| op_api/aclnn_chunk_loss_backward.cpp | L2 全面 shape/dtype/alpha/SOC/别名校验；labels/device 值不 D2H | 53-89 | 是 | 进入 kernel 前契约 |
| op_host/chunk_loss_grad_tiling_common.h | alpha 有限>0；2D shape；附属 [N]/[1]；aic/aiv；UB；Cube tiling | 45-128 | 是 | TilingData 字段可信 |
| op_host/arch35/…tiling.cpp | Direct L1/UB 再校验；tokenTile 折半直至 fit；H>65535→mode3 | 36-172 | 是 | key/scheduleMode |
| op_host/arch22/…tiling.cpp | key1 严格 N/H/V 对齐与范围；失败回退 key0 | 18-33 | 是 | opt 路径前提 N%128=0 等 |
| op_host/chunk_loss_grad_infershape.cpp | 仅复制 weight shape/dtype，无数值校验 | 18-29 | 是 | 图推断 |
| op_host/chunk_loss_grad_def.cpp | 声明 dtype/format/平台 | 22-67 | 是 | 图定义 |
| Kernel 各实现 | 不再重复校验 alpha/shape；直接用 tiling 字段 | 多处 | 是 | 「上游已校验」 |

## 跨文件关联

### Tiling → Kernel 数据流
`ChunkLossGradArch22TilingData` / `ChunkLossGradArch35TilingData` 字段（Tiling 填充 → Kernel 使用）:

| TilingData 字段 | Tiling 填充位置 | Kernel 使用位置 | 用途 |
|---------------|----------------|----------------|------|
| numTokens/hiddenDim/vocabSize | tiling_common / arch35 | 各 Process 循环界 | 全局形状 |
| coreNum/vocabTile/tokenTile | 同上 | vocab/token 偏移步进 | 多核切分 |
| vectorChunk | 同上 | Reduce 分块 | UB 粒度 |
| logits/logitsGrad/partial/coreWorkspaceBytes | 同上 | workspace 指针切分 | GM 临时区 |
| logitsTiling/weightTiling | common makeMatmul | Matmul.Init | Cube 参数 |
| scheduleMode/slotCount/… | arch35 only | arch35 入口/Opt/Direct | 路径与流水 |
| alpha/ignoreIndex | Attr | MakeG / VF | 数学系数 |

### 同步标志 / 常量关联
| 定义位置 | 值 | 引用位置 | 影响范围 |
|---------|-----|---------|---------|
| fused.h LOGITS_READY… | 8-11 | Arch22 native/opt | AIC↔AIV |
| legacy/batch | 4-7 | Arch35 tiny/batch | AIC↔AIV |
| fused_arch35 GroupSync | 2+slot…8+slot | Opt 流水 | 每 slot |
| DirectSync / PGm DirectSync | 2/4/6/8/10 + id | Direct | Tile/G/P |

### 模板派发链
| 条件 | 派发目标 | 所在文件 |
|------|---------|---------|
| Arch22 key1 | ChunkLossGradArch22Opt::Kernel | op_kernel/chunk_loss_grad.cpp |
| Arch22 key0 | ChunkLossGradNative::Kernel | 同上 |
| Arch35 key2 & P_VIA_GM | ChunkLossGradPGm::GemmUniversal | arch35/chunk_loss_grad.cpp |
| Arch35 key2 else | ChunkLossGradDirect::GemmUniversal | 同上 |
| Arch35 key1 | ChunkLossGradLegacy::Kernel | 同上 |
| Arch35 key0 mode3 | ChunkLossGradBatch::Kernel | 同上 |
| Arch35 key0 else | ChunkLossGradOpt::Kernel | 同上 |

### Include / 调用链
```
aclnnChunkLossBackwardGetWorkspaceSize
  → l0op::ChunkLossGrad → AICore launch ChunkLossGrad
Host: IMPL_OP_OPTILING(ChunkLossGrad).Tiling → arch22/arch35 Tiling
  → BuildChunkLossGradTiling / Direct 字段填充
Kernel arch22: chunk_loss_grad.cpp
  → arch22/chunk_loss_grad_optimized.h | common/chunk_loss_grad_fused.h
Kernel arch35: arch35/chunk_loss_grad.cpp
  → fused_arch35(+cube/vector) | legacy | batch | direct(+block/vector/options) | p_gm
TilingData 头: op_host/*_tiling_arch*.h ↔ op_kernel/*_tiling_data_arch*.h（字段对齐）
```
