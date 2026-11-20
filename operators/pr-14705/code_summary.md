# PR 代码概要

PR: #14705 | 算子: ChunkLoss | 侧别: 混合

## 变更文件概览

| # | 文件 | 侧别 | 变更类型 | 说明 |
|---|------|------|---------|------|
| 1 | loss/chunk_loss/CMakeLists.txt | 构建 | 新增 | 算子工程入口 |
| 2 | loss/chunk_loss/README.md | 文档 | 新增 | 中文功能/公式说明 |
| 3 | loss/chunk_loss/README_en.md | 文档 | 新增 | 英文说明 |
| 4 | loss/chunk_loss/docs/aclnnChunkLoss.md | 文档 | 新增 | aclnn API 文档 |
| 5 | loss/chunk_loss/docs/torchapi_chunk_loss.md | 文档 | 新增 | Torch API 文档 |
| 6 | loss/chunk_loss/docs/torchapi_chunk_loss_en.md | 文档 | 新增 | Torch API 英文文档 |
| 7 | loss/chunk_loss/examples/CMakeLists.txt | 构建 | 新增 | 样例构建 |
| 8 | loss/chunk_loss/examples/arch35/test_aclnn_chunk_loss_arch35.cpp | Host(样例) | 新增 | arch35 aclnn 样例 |
| 9 | loss/chunk_loss/examples/test_aclnn_chunk_loss_arch22.cpp | Host(样例) | 新增 | arch22 aclnn 样例 |
| 10 | loss/chunk_loss/op_api/aclnn_chunk_loss.cpp | Host | 新增 | L2 aclnn 校验与构图 |
| 11 | loss/chunk_loss/op_api/aclnn_chunk_loss.h | Host | 新增 | aclnn 接口声明 |
| 12 | loss/chunk_loss/op_api/chunk_loss.cpp | Host | 新增 | L0op 注册与 Launch |
| 13 | loss/chunk_loss/op_api/chunk_loss.h | Host | 新增 | L0op 声明 |
| 14 | loss/chunk_loss/op_host/arch22/chunk_loss_tiling_arch22.cpp | Host | 新增 | 910B/910_93 tiling |
| 15 | loss/chunk_loss/op_host/arch35/chunk_loss_tiling_arch35.cpp | Host | 新增 | 950 tiling（SelectTileM/Scenario） |
| 16 | loss/chunk_loss/op_host/chunk_loss_def.cpp | Host | 新增 | REG_OP 定义 |
| 17 | loss/chunk_loss/op_host/chunk_loss_infershape.cpp | Host | 新增 | InferShape/InferDataType |
| 18 | loss/chunk_loss/op_host/chunk_loss_tiling.h | Host | 新增 | ChunkLossTilingData 定义 |
| 19–21 | op_host/config/{ascend910_93,ascend910b,ascend950}/chunk_loss_binary.json | Host(配置) | 新增 | 分平台二进制配置 |
| 22 | loss/chunk_loss/op_kernel/CMakeLists.txt | 构建 | 新增 | arch22/arch35 KERNEL_SRC 分流 |
| 23 | op_kernel/arch22/chunk_loss_common_arch22.h | Kernel | 新增 | arch22 常量/WS/Scenario/Params |
| 24 | op_kernel/arch22/chunk_loss_cube_op.h | Kernel | 新增 | arch22 Cube Pass1/Pass2 |
| 25 | op_kernel/arch22/chunk_loss_hand_mmad.h | Kernel | 新增 | HandMmadZ/HandMmadH |
| 26 | op_kernel/arch22/chunk_loss_kernel_arch22.h | Kernel | 新增 | AIC/AIV Kernel 分发 |
| 27 | op_kernel/arch22/chunk_loss_vec_op.h | Kernel | 新增 | arch22 Vector online LSE/BuildDz |
| 28 | op_kernel/arch35/chunk_loss_arch35.cpp | Kernel | 新增 | arch35 `__global__` 入口 |
| 29 | op_kernel/arch35/chunk_loss_common_arch35.h | Kernel | 新增 | arch35 常量/WS/Scenario/Params |
| 30 | op_kernel/arch35/chunk_loss_cube_helper.h | Kernel | 新增 | Nd2Nz/LoadData/Mmad/Fixpipe 封装 |
| 31 | op_kernel/arch35/chunk_loss_kernel_arch35.h | Kernel | 新增 | arch35 AIC/AIV 主实现 |
| 32 | op_kernel/arch35/cube_op.h | Kernel | 新增 | arch35 CubeOp（L0C→UB / GM） |
| 33 | op_kernel/arch35/vector_api/copy_z_dz.h | Kernel | 新增 | GM↔UB DataCopy 辅助 |
| 34 | op_kernel/arch35/vector_api/vf_accum_dh.h | Kernel | 新增 | Vector float 累加 dH |
| 35 | op_kernel/arch35/vector_api/vf_build_dz.h | Kernel | 新增 | BuildDz（softmax−onehot） |
| 36 | op_kernel/arch35/vector_api/vf_online_lse.h | Kernel | 新增 | Online max/sum LSE |
| 37 | op_kernel/chunk_loss.cpp | Kernel | 新增 | arch22 默认 `__global__` 入口 |
| 38 | op_kernel/chunk_loss_kernel.h | Kernel | 新增 | 默认 include arch22 kernel |
| 39 | op_kernel/chunk_loss_tiling_data.h | Kernel | 新增 | Kernel 侧 TilingData 镜像 |
| 40–47 | tests/ut/** | 测试 | 新增 | Host/Kernel UT |
| 48–51 | torch_extension/** | Host(扩展) | 新增 | PyTorch 扩展与图转换 |

**侧别判定证据**：`op_kernel/**` 含 `__aicore__`/`AscendC::`/`CrossCoreSetFlag` → Kernel；`op_host/**`、`op_api/**` 含 `gert::TilingContext`/`IMPL_OP`/`REG_OP`/`aclnn` → Host。整体为**混合**。

---

## 文件1: op_api/aclnn_chunk_loss.cpp（Host侧）

### 变更概要
新增 L2 API：参数/dtype/format/shape 校验后 Contiguous，调用 `l0op::ChunkLoss`，ViewCopy 回写输出。

### 代码脉络
**入口**: `aclnnChunkLossGetWorkspaceSize` → **数据流**: aclTensor 入参校验 → Contiguous → L0 构图 → **计算核心**: 无本地计算（仅构图） → **输出**: workspaceSize + executor；`aclnnChunkLoss` 走 `CommonOpExecutorRun`

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| 任一张量为 nullptr | 67–69 | 空指针 | 返回 ACLNN_ERR_PARAM_NULLPTR | — |
| `!isfinite(alpha) \|\| alpha<=0` | 71–73 | 非法归一化系数 | ACLNN_ERR_PARAM_INVALID | — |
| dtype/format/shape 不匹配 | 74–98 | 契约破坏 | ACLNN_ERR_PARAM_INVALID | GetDataType/GetViewShape |
| Contiguous/L0 返回空 | 108–115 | 内部失败 | ACLNN_ERR_INNER_NULLPTR | Contiguous/ChunkLoss |

**关键变量**:
| 变量 | 来源 | 用途 |
|------|------|------|
| m/h/v | hidden/weight ViewShape | shape 一致性校验 |
| alpha | 入参 double | 须 finite 且 >0 |
| ignoreIndex | 入参 | 透传属性 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| alpha | 入参:58 | 调用方 | aclnn:71–73；tiling 复验 | 外部输入 |
| m/h/v | 局部:91–93 | GetViewShape | 94–98 | 外部输入 shape |

---

## 文件2: op_api/chunk_loss.cpp（Host侧）

### 变更概要
L0 注册 `OP_TYPE_REGISTER(ChunkLoss)`，`ADD_TO_LAUNCHER_LIST_AICORE` 挂 AICore。

### 代码脉络
**入口**: `l0op::ChunkLoss` ← aclnn 调用 → **数据流**: 输入/输出/属性打包 → **计算核心**: 无 → **输出**: 返回 loss 张量句柄

---

## 文件3: op_host/chunk_loss_def.cpp（Host侧）

### 变更概要
`OP_ADD(ChunkLoss)`：3 入（hidden/weight/labels）+4 出（loss/max/sum/dH）+Attr(alpha, ignore_index)；配置 ascend910b / 910_93 / 950。

### 代码脉络
**入口**: `ChunkLoss::ChunkLoss` 构造（宏注册） → **数据流**: OpDef 元数据 → **输出**: 图注册

---

## 文件4: op_host/chunk_loss_infershape.cpp（Host侧）

### 变更概要
InferShape：`hidden[M,H]`, `weight[V,H]`, `labels[M]` → `loss[]`, `max/sum[M]`, `dH[M,H]`；InferDataType：loss/max/sum=FP32，dH=hidden dtype。

### 代码脉络
**入口**: `InferShapeChunkLoss` / `InferDataTypeChunkLoss`（`IMPL_OP_INFERSHAPE`） → **数据流**: 读入 shape → 写输出 shape → **输出**: GRAPH_SUCCESS/FAILED

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| 指针为空 | 23–26 | 缺 shape | GRAPH_FAILED | GetInputShape |
| dim 数非法 / M≠labels / H≠W.H | 27–32 | 形状不兼容 | GRAPH_FAILED | GetDim |
| M/H/V <1 | 33–35 | 空维 | GRAPH_FAILED | GetDim |

---

## 文件5: op_host/chunk_loss_tiling.h（Host侧）

### 变更概要
定义 `ChunkLossTilingData`（m/h/v/aicNum/nSplit/deterministic/tileM/alpha/ignoreIndex/syncBaseAddr）与 `ChunkLossCompileInfo`。

### 代码脉络
**入口**: `REGISTER_TILING_DATA_CLASS` → Kernel 通过 `chunk_loss_tiling_data.h` 镜像同名字段使用。

---

## 文件6: op_host/arch22/chunk_loss_tiling_arch22.cpp（Host侧 tiling）

### 变更概要
arch22 tiling：校验 dtype/attrs；`aic=min(GetCoreNumAic(), mTiles)`；固定 `tileM=128,nSplit=1,deterministic=0`；计算 UserWorkspace；写 syncBaseAddr。

### 代码脉络
**入口**: `TilingChunkLoss`（`IMPL_OP_OPTILING`） → **数据流**: shape/attrs/platform → 填 TilingData → SetBlockDim/TilingKey/Workspace → **输出**: GRAPH_SUCCESS

### 业务语义（tiling 实现）

**切分策略**: 按 M 轴 tile（TileM=128）分配 AIC | **Buffer策略**: Host 侧规划 WS（logit ping-pong ×kStages、dhAcc×kStages、partial、ZFull 条件、dZ）；Kernel 内 UB 由 VecOp/Cube 自管

**校验策略**:
| 校验条件 | 位置(行) | 数学不变量 | 变更? |
|---------|---------|-----------|-------|
| 指针非空 | 60–62 | 上下文完整 | 新增 |
| hidden/weight 同为 FP16/BF16 | 66–68 | dtype(X)=dtype(W)∈{fp16,bf16} | 新增 |
| labels=I64, loss/max/sum=FP32, dH=hidden | 70–74 | 输出 dtype 契约 | 新增 |
| alpha finite 且 >0 | 82–84 | α>0 ∧ finite(α) | 新增 |
| aic==0 → 1；aic>mTiles → mTiles | 92–98 | 1≤aic≤⌈M/128⌉ | 新增 |

**切分变量语义**:
| 变量 | 公式 | 业务含义 | 变更? |
|------|------|---------|-------|
| mTiles | (m+127)/128 | M 方向 tile 数 | 新增 |
| aic | min(GetCoreNumAic(), mTiles) | 实际启用 AIC 数 | 新增 |
| tileM | 128 | 固定 M 切块 | 新增 |
| nSplit | 1 | arch22 不拆 V | 新增 |
| UserWorkspace | logit+dhAcc+partial+zFull+dZ 对齐512 | 用户 WS 字节数 | 新增 |

**TilingKey 语义**:
| 轴 | 取值 | 业务含义 | 变更? |
|----|------|---------|-------|
| TilingKey | 恒 0 | dtype 由 opc 分 binary，不靠 key | 新增 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| aic | 局部:91 | GetCoreNumAic | 92–98 钳位 | 硬件配置 |
| m/h/v | 局部:87–89 | GetOriginShape | InferShape+tiling 前置 dtype | 外部输入 |
| syncBaseAddr | TilingData | aclrtGetHardwareSyncAddr:111–117 | 失败写 0 | 硬件/平台 API |

---

## 文件7: op_host/arch35/chunk_loss_tiling_arch35.cpp（Host侧 tiling）

### 变更概要
arch35 增强 tiling：`SelectTileM`（32/64/128）、`SelectScenario`（nSplit/l0cToUb/tileM=112）、确定性与 rem-V/短 M 强制 TempDh、`kAicCap950=28`、M*V 阈值决定是否保留 Cube Pass2。

### 代码脉络
**入口**: `TilingChunkLoss` → **数据流**: shape → SelectScenario → 修正 nSplit/deterministic/aic → 填 TilingData/WS → **输出**: GRAPH_SUCCESS

### 业务语义（tiling 实现）

**切分策略**: 主切 M（自适应 tileM）；可选按 V 的 nSplit 多核共享同一 M-tile | **Buffer策略**: WS 含 fp32 logit、dhAcc、partial、statePartial(nSplit>1)、tempDh(deterministic)、zFull、dZ；双缓冲深度 kStages=2

**校验策略**:
| 校验条件 | 位置(行) | 数学不变量 | 变更? |
|---------|---------|-----------|-------|
| 同 arch22 的 dtype/alpha | 237–261 | 同上 | 新增 |
| aic>28 → 28 | 273–276 | AIC≤28（950PR Mix 块） | 新增 |
| remVTempKeep / shortMForceTempDh | 295–302 | rem-V/短 M → deterministic=1∧nSplit=1 | 新增 |
| m*v < 2e9 → nSplit=1 | 304–308 | 小中规模走 Vector float dH | 新增 |

**切分变量语义**:
| 变量 | 公式 | 业务含义 | 变更? |
|------|------|---------|-------|
| tileM | SelectTileM / Scenario | 32/64/112/128 | 新增 |
| nSplit | Scenario；后处理可强制 1 | V 方向核拆分数 | 新增 |
| deterministic | GetDeterministic / rem 强制 | 0/1（Atomic 或 TempDh） | 新增 |
| want | nSplit>1 ? mTiles*nSplit : mTiles | 期望 block 数上限 | 新增 |

**TilingKey 语义**:
| 轴 | 取值 | 业务含义 | 变更? |
|----|------|---------|-------|
| TilingKey | 0 | 同 arch22；bf16 不可用 key=1 | 新增 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| tileM | scen.tileM:281 | SelectScenario | 入口侧 32/64/112/128 回退 | Host 计算 |
| nSplit | scen:282 | SelectScenario+强制修正 | 295–308 | Host 计算 |
| deterministic | 278/283 | GetDeterministic+修正 | remV/shortM | Host/运行时开关 |
| aic | 268 | GetCoreNumAic 封顶 28 | 310–315 vs want | 硬件配置 |

---

## 文件8: op_kernel/chunk_loss_tiling_data.h（Kernel侧）

### 变更概要
Kernel 镜像 `struct ChunkLossTilingData`，字段与 Host `BEGIN_TILING_DATA_DEF` 对齐。

### 变量溯源
字段见「TilingData 值域溯源」表。

---

## 文件9: op_kernel/chunk_loss.cpp（Kernel侧）

### 变更概要
arch22 默认入口：`KERNEL_TYPE_MIX_AIC_1_2`；读 TilingData；设 SoftSync；推导 `rematZ`/`logitAsZ`（ShortV）；`Kernel<DTYPE_HIDDEN>`。

### 代码脉络
**入口**: `__global__ chunk_loss` → **数据流**: GM 入参 + Tiling → Params → **计算核心**: `chunkloss::Kernel` AIC/AIV 分派 → **输出**: loss/max/sum/dH + WS

**分支覆盖**:
| 分支条件 | 位置(行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|---------|---------|---------|----------|
| syncBaseAddr==0 | 23 | 无硬件 sync | 回退 `0xfee00000000` | SetSyncBaseAddr |
| nTiles≤2 ∧ m≤1 | 46–47 | ShortV+单行 | rematZ=1 | — |
| nTiles≤2 ∧ m>1 | 48 | ShortV 多行 | logitAsZ=1 | — |
| DTYPE_HIDDEN | 52–55 | opc 编译 dtype | 实例化 Kernel | — |

### 业务语义（Kernel 侧）

**数学运算**: Z=XWᵀ；online LSE；loss=α·Σ(max+log(sum)−Zᵢ,ᵧ)；dZ=α(softmax−onehot)；dH=dZ·W | **计算模式**: **AIC-AIV MIX Cooperative**（`KERNEL_TYPE_MIX_AIC_1_2` + `CrossCoreSetFlag`）兼 **5-Stage Cube Pipeline**（HandMmad + Fixpipe）与 **Compile-Time Branch Dispatch**（`if constexpr` 模板） | **同步契约**: AIC↔AIV CrossCore mode2（flag 0–7）；MTE↔Vector 由 VecOp 内 SetFlag/WaitFlag

**分支业务含义**:
| 分支条件 | 位置(行) | 业务含义 | 变更? |
|---------|---------|---------|-------|
| rematZ | 47 | Pass2 重算 Z，跳过 ZFull | 新增 |
| logitAsZ | 48 | Pass2 复用 Pass1 logit GM | 新增 |

**模板参数语义**:
| 参数 | 取值 | 业务含义 | 变更? |
|------|------|---------|-------|
| DTYPE_HIDDEN | half/bf16（编译宏） | 元素类型 | 新增 |
| TileM 等（Kernel 模板默认） | 128/true/... | arch22 默认场景 | 新增 |

### 变量溯源
| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| params.m/h/v/aicNum | Params:489+ | tilingData:34–37 | Host tiling | TilingData传递 |
| params.rematZ/logitAsZ | Params:503–505 | 入口计算:45–48 | 本地推导 | 编译期常量+tiling |
| params.nSplit | Params:502 | 固定写 1:38 | Host arch22 亦写 1 | 常量/Tiling |

---

## 文件10: op_kernel/arch22/chunk_loss_kernel_arch22.h（Kernel侧）

### 变更概要
`Kernel::operator()<AIC>` → `CubeOp::Process`；`<AIV>` → `VecOp::Process`；可选 `Launch`。

### 代码脉络
**入口**: `operator()` → CubeOp/VecOp.Process → Pass1 Z+LSE → Pass2 BuildDz+dH

### 业务语义（Kernel 侧）
同文件9；模板 `kPreloadZ/kFullLoadH/kCallbackZ/kBatchZ/kWsNz` 控制 Cube 流水与 NZ workspace。

---

## 文件11: op_kernel/arch22/chunk_loss_common_arch22.h（Kernel侧）

### 变更概要
定义 tile/flag/workspace 布局、`SelectTileM`/`SelectScenario`、`Params`。

### 业务语义（Kernel 侧）
**同步契约**: flag 映射见文件头注释（Temp/AivFreeP2/Remat/AicDone/AivFree）；AIC↔AIV CrossCore。

**模板/常量**:
| 常量 | 值 | 业务含义 | 变更? |
|------|-----|---------|-------|
| kTileMDefault | 128 | 默认 M tile | 新增 |
| kTileN | 256 | V tile | 新增 |
| kTileH | 256 | H tile（Pass2） | 新增 |
| kStages | 2 | logit/dZ 双缓冲深度 | 新增 |

---

## 文件12: op_kernel/arch22/chunk_loss_cube_op.h / hand_mmad.h（Kernel侧）

### 变更概要
Cube Pass1：`HandMmadZ` 算 Z=XWᵀ Fixpipe→logit GM；Pass2：`HandMmadH` 用 dZ×W 累加 dhAcc。SoftSync/unitFlag + CrossCore Wait AIV。

### 代码脉络
**入口**: `CubeOp::Process` → HandMmadZ/HandMmadH → **输出**: logit/dZ/dhAcc GM

### 业务语义
**计算模式**: 5-Stage Cube Pipeline（Load L1 → Mmad → Fixpipe）+ AIC-AIV 协同 | **同步**: CrossCoreWaitFlag(AivFree) before Fixpipe；SetFlag AicDone / Remat / Temp

---

## 文件13: op_kernel/arch22/chunk_loss_vec_op.h（Kernel侧）

### 变更概要
AIV：Pass1 OnlineMax/OnlineSum + NLL/loss；Pass2 BuildDz；写 max/sum/dH；可选 AtomicAdd / SyncAll 确定性 loss。

### 代码脉络
**入口**: `VecOp::Process` → Wait AicDone → CE → Set AivFree → Pass2 Wait Remat → BuildDz → Set FreeP2 → Wait Temp → **输出**: loss/max/sum/dH

### 业务语义
**数学运算**: online LSE + CE + dZ | **计算模式**: Multi-Step Vector Decomposition（logits/reduce/state/dz 分包）+ Double Buffer（kStages=2） | **同步**: MTE↔V 本地；AIC↔AIV CrossCore

---

## 文件14: op_kernel/arch35/chunk_loss_arch35.cpp（Kernel侧）

### 变更概要
950 入口：填 Params；校正 tileM；`SelectScenario` 得 l0c；M*V<2e9 强制 GM Pass2；按 tileM×l0c 模板分发 `Kernel<DT,TM,l0c>`。

### 代码脉络
**入口**: `__global__ chunk_loss` → 分发 → `Kernel::operator()` AIC/AIV

**分支业务含义**:
| 分支条件 | 位置(行) | 业务含义 | 变更? |
|---------|---------|---------|-------|
| tileM∉{32,64,112,128} | 49–51 | 回退 SelectTileM | 新增 |
| rem<16 关 l0c | 55–58 | unitFlag Fixpipe→UB 不安全 | 新增 |
| mv < 2e9 | 63–66 | Vector float dH / nSplit=1 | 新增 |
| l0c true/false | 71–77 | L0C→UB vs GM logit | 新增 |
| TILING_KEY 0/1（无 DTYPE_HIDDEN） | 100–120 | half/bf16 备选路径 | 新增 |

**模板参数语义**:
| 参数 | 取值 | 业务含义 | 变更? |
|------|------|---------|-------|
| Element | DTYPE_HIDDEN / half / bf16 | 元素类型 | 新增 |
| TileM | 32/64/112/128 | M 切块 | 新增 |
| kL0cToUb | true/false | Pass1 Fixpipe 直写 UB | 新增 |

---

## 文件15: op_kernel/arch35/chunk_loss_kernel_arch35.h（Kernel侧）

### 变更概要
AIC：Cube MatmulZW + CrossCore；Pass2 Cube dH 或配合 AIV。AIV：online LSE（vf_online_lse）、BuildDz、可选 Vector AccumDh；nSplit 时 mt/ni 二维核映射。

### 代码脉络
**入口**: `operator()<AIC/AIV>` → Pass1 N-loop → Pass2 H/N-loop → **输出**: GM loss/max/sum/dH

### 业务语义（Kernel 侧）

**数学运算**: 同 README 公式 | **计算模式**: AIC-AIV MIX + 5-Stage Cube + Compile-Time Branch（`if constexpr (kL0cToUb)`）+ Reg VF | **同步契约**: mode2 CrossCore；L0C→UB 用 mode4（flagId / flagId+kFlagIdMax）

**高性能设计**:
- 流水线：Pass1 Cube↔Vec ping-pong（kStages=2）；Pass2 dual L0C Fixpipe 与下一次 Mmad 重叠
- Buffer：UB 248KB（`kUbSize`）；logit 半核 `kHalfM*kTileN*sizeof(float)`×2；L1 512KB / L0A/B 64KB / L0C 256KB
- 多核：按 M-tile 步进 `aicNum`；nSplit>1 时 `core→(mt,ni)`，`ntStep=nSplit`
- UB 切分：V 维 kTileN=256；H 维 kTileH=256；尾部 `CollectVTails` 处理 <16 stub

---

## 文件16: op_kernel/arch35/cube_op.h + cube_helper.h + vector_api/*（Kernel侧）

### 变更概要
Cube 封装 Pass1/Pass2；VF 实现 Online LSE / BuildDz / AccumDh；copy_z_dz 负责 GM↔UB。

### 业务语义
**API 核心**: `Mmad`/`Fixpipe`/`DataCopy(Pad)`/`WholeReduceMax`/`Exp`/`Sub`/`CrossCoreSet/WaitFlag`/`AtomicAdd`（路径相关）

---

## 文件17–其余（文档/测试/样例/torch_extension）

文档与 README 固化数学公式与产品支持；UT 覆盖 tiling/infershape/aclnn/kernel；torch_extension 提供 Python 绑定。侧别：文档/构建不参与 Kernel/Host 检视主路径；样例与 UT 属 Host 调用链验证。

---

## 函数清单（全变更文件汇总）

| 函数 | 签名 | 行范围 | 所属文件 | 角色 | 变更? |
|------|------|--------|---------|------|-------|
| aclnnChunkLossGetWorkspaceSize | aclnnStatus(…) | 58–125 | op_api/aclnn_chunk_loss.cpp | 入口(L2) | 新增 |
| aclnnChunkLoss | aclnnStatus(…) | 127–131 | op_api/aclnn_chunk_loss.cpp | 入口(执行) | 新增 |
| IsNdFormat | static bool(…) | 40–46 | op_api/aclnn_chunk_loss.cpp | 辅助 | 新增 |
| ViewCopyIfNeeded | static aclnnStatus(…) | 48–56 | op_api/aclnn_chunk_loss.cpp | 辅助 | 新增 |
| l0op::ChunkLoss | const aclTensor*(…) | 28–36 | op_api/chunk_loss.cpp | 入口(L0) | 新增 |
| ChunkLoss::ChunkLoss | explicit ChunkLoss(const char*) | 16–66 | op_host/chunk_loss_def.cpp | 入口(REG_OP) | 新增 |
| InferShapeChunkLoss | static ge::graphStatus(…) | 14–47 | op_host/chunk_loss_infershape.cpp | 入口(Infer) | 新增 |
| InferDataTypeChunkLoss | static ge::graphStatus(…) | 49–56 | op_host/chunk_loss_infershape.cpp | 入口(Infer) | 新增 |
| UserWorkspace (arch22) | uint64_t(aicNum,h,v,elemBytes) | 33–46 | op_host/arch22/…tiling_arch22.cpp | 辅助(WS) | 新增 |
| TilingChunkLoss (arch22) | static ge::graphStatus(…) | 49–132 | op_host/arch22/…tiling_arch22.cpp | 入口(Tiling) | 新增 |
| TilingParseChunkLoss (arch22) | static ge::graphStatus(…) | 134–144 | op_host/arch22/…tiling_arch22.cpp | 入口(Parse) | 新增 |
| SelectTileM (host35) | uint32_t(m,aicNum,v) | 35–110 | op_host/arch35/…tiling_arch35.cpp | 辅助 | 新增 |
| SelectScenario (host35) | ScenarioCfg(…) | 120–198 | op_host/arch35/…tiling_arch35.cpp | 辅助 | 新增 |
| UserWorkspace (arch35) | uint64_t(…) | 200–223 | op_host/arch35/…tiling_arch35.cpp | 辅助(WS) | 新增 |
| TilingChunkLoss (arch35) | static ge::graphStatus(…) | 226–349 | op_host/arch35/…tiling_arch35.cpp | 入口(Tiling) | 新增 |
| TilingParseChunkLoss (arch35) | static ge::graphStatus(…) | 351–361 | op_host/arch35/…tiling_arch35.cpp | 入口(Parse) | 新增 |
| chunk_loss (arch22) | __global__ __aicore__ void(…) | 15–56 | op_kernel/chunk_loss.cpp | 入口(Kernel) | 新增 |
| chunk_loss (arch35) | __global__ __aicore__ void(…) | 22–123 | op_kernel/arch35/chunk_loss_arch35.cpp | 入口(Kernel) | 新增 |
| Kernel::operator()<AIC/AIV> | void(Params) | 42–53 | arch22/chunk_loss_kernel_arch22.h | 入口/分发 | 新增 |
| Launch (arch22) | CHUNK_LOSS_GLOBAL void(…) | 58–64 | arch22/chunk_loss_kernel_arch22.h | 入口 | 新增 |
| CubeOp::Process | void(Params) | 40–235 | arch22/chunk_loss_cube_op.h | 计算 | 新增 |
| VecOp::Process | void(Params) | 47–581 | arch22/chunk_loss_vec_op.h | 计算 | 新增 |
| HandMmadZ / HandMmadH | class methods | ~104–610 | arch22/chunk_loss_hand_mmad.h | 计算 | 新增 |
| SelectTileM/SelectScenario | HOST_DEVICE | 224–487 | arch22/chunk_loss_common_arch22.h | 辅助 | 新增 |
| Kernel::operator()<AIC> | void(Params) | 52–237 | arch35/chunk_loss_kernel_arch35.h | 计算 | 新增 |
| Kernel::operator()<AIV> | void(Params) | 240–765 | arch35/chunk_loss_kernel_arch35.h | 计算 | 新增 |
| Launch (arch35) | __global__ void(Params) | 769–774 | arch35/chunk_loss_kernel_arch35.h | 入口 | 新增 |
| CubeOp::Init/MatmulZW/… | 多方法 | 40–395 | arch35/cube_op.h | 计算 | 新增 |
| MakeVTail/CollectVTails | device | 60–126 | arch35/chunk_loss_common_arch35.h | 辅助 | 新增 |
| OnlineMax/OnlineSum | device | 50–… | arch35/vector_api/vf_online_lse.h | 计算 | 新增 |
| VfSubBrcbExp / VfSubMaxExp | __simd_vf__ | 24–48 | vf_online_lse / vf_build_dz | 计算 | 新增 |
| UseVecDh | bool(m,v,nSplit) | 72–80 | vf_accum_dh.h | 辅助 | 新增 |

---

## 调用关系图（变更函数）

| 函数 | 调用者 | 调用者计数 | 无外部调用者? | 重复调用链? |
|------|--------|-----------|--------------|------------|
| aclnnChunkLossGetWorkspaceSize | 样例/UT/torch（外部 API） | ≥3 | 否 | |
| aclnnChunkLoss | 样例/UT | ≥2 | 否 | |
| l0op::ChunkLoss | aclnnChunkLossGetWorkspaceSize:112 | 1 | 否 | |
| InferShapeChunkLoss | IMPL_OP_INFERSHAPE 宏注册 | 1 | 是,白名单:宏注册 | |
| InferDataTypeChunkLoss | IMPL_OP_INFERSHAPE 宏注册 | 1 | 是,白名单:宏注册 | |
| TilingChunkLoss (arch22/35) | IMPL_OP_OPTILING 宏注册 | 各1 | 是,白名单:宏注册 | |
| TilingParseChunkLoss | IMPL_OP_OPTILING 宏注册 | 各1 | 是,白名单:宏注册 | |
| ChunkLoss OpDef ctor | OP_ADD 宏注册 | 1 | 是,白名单:宏注册 | |
| chunk_loss (arch22/35) | 运行时 kernel 入口 | 1 | 是,白名单:Kernel入口 | |
| SelectTileM (host35) | SelectScenario:131；Tiling 间接 | ≥1 | 否 | |
| SelectScenario (host35) | TilingChunkLoss:280 | 1 | 否 | |
| UserWorkspace | TilingChunkLoss WS 赋值 | 各1 | 否 | |
| CubeOp::Process | Kernel\<AIC\>::operator() | 1 | 否 | |
| VecOp::Process | Kernel\<AIV\>::operator() | 1 | 否 | |
| Kernel::operator() (arch35) | chunk_loss_arch35 分发宏 | 多分支各1 | 否 | Branch tileM×l0c 各调一次 |
| OnlineMax/OnlineSum | Vec/AIV Pass1 循环 | 多次 | 否 | N-tile 循环重复 |
| BuildDz | Pass2 循环 | 多次 | 否 | N-tile×bank 重复 |

---

## API 调用索引（全变更文件汇总）

| API | 行号(代表) | 所属文件 | 上下文 | 变更? |
|-----|-----------|---------|--------|-------|
| CrossCoreSetFlag / WaitFlag | 多处 | arch22/35 kernel | AIC↔AIV 握手 | 新增 |
| Fixpipe / Mmad / LoadData / Nd2Nz | hand_mmad / cube_helper / cube_op | Cube Pass1/2 | 新增 |
| DataCopy / DataCopyPad | vec_op / copy_z_dz | GM↔UB | 新增 |
| WholeReduceMax / BlockReduceMax / Brcb / Exp / Sub / Max | vf_online_lse | online LSE | 新增 |
| Exp/Sub (Reg VF) | vf_build_dz / vf_online_lse | softmax 路径 | 新增 |
| AtomicAdd | vec_op / kernel_arch35 | dhAcc/loss 累加路径 | 新增 |
| SetSyncBaseAddr / GetUserWorkspace | chunk_loss.cpp | SoftSync + WS | 新增 |
| InitBuffer (TBuf VECCALC) | kernel_arch35:86 | L0C→UB logit UB | 新增 |
| PipeBarrier\<PIPE_V\> | vf_online_lse | reduce 间隔 | 新增 |

---

## 常量清单（全变更文件汇总）

| 常量 | 值 | 位置(文件:行) | 用途 | 变更? |
|------|-----|-------------|------|-------|
| kTileMDefault | 128 | common_arch22/35 | 默认 M tile | 新增 |
| kTileN | 256 | common_* | V tile | 新增 |
| kTileH | 256 | common_* | Pass2 H tile | 新增 |
| kStages | 2 | common_* | 双缓冲深度 | 新增 |
| kPartialStride | 8 | common_*/tiling | partial 行跨度 | 新增 |
| kFlagAicDone | 5 | common_* | Pass1 AIC→AIV | 新增 |
| kFlagAivFree0/1 | 6/7 | common_* | AIV→AIC 空闲 | 新增 |
| kFlagTempReady | 0(arch22)/8(arch35) | common_* | Pass2 AIC→AIV | 新增 |
| kFlagIdMax | 16 | arch35 common | mode4 第二 AIV 偏移 | 新增 |
| kSyncModeL0cUb | 4 | arch35 common | L0C→UB CrossCore 模式 | 新增 |
| kNegInfBits / kPadLogit | 0xFF800000 / -1e30 | common_* | pad/init max | 新增 |
| kAicCap950 | 28 | tiling_arch35:273 | AIC 封顶 | 新增 |
| kCubeOnlyMV | 2000000000 | tiling_arch35 / arch35 entry | 小中规模阈值 | 新增 |
| kL1Size/kL0AbSize/kL0CSize/kUbSize | 512K/64K/256K/248K | arch35 common:144–147 | on-chip 容量 | 新增 |
| kC0Size | 16 | arch22 common:52 | fractal C0 | 新增 |
| kCubeAlign | 16 | arch35 common:37 | V 尾对齐 | 新增 |

---

## TilingData 值域溯源（全仓）

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 | 变更? |
|---------------|---------------------|------|---------|------|-------|
| m | arch22:101 / arch35:318 | hidden.Dim(0) | shape | ≥1（InferShape） | 新增 |
| h | arch22:102 / arch35:319 | hidden.Dim(1) | shape | ≥1；=weight.Dim(1) | 新增 |
| v | arch22:103 / arch35:320 | weight.Dim(0) | shape | ≥1 | 新增 |
| aicNum | arch22:104 / arch35:321 | min(GetCoreNumAic[,28], want) | platform/mTiles/nSplit | ≥1 | 新增 |
| nSplit | arch22:105(=1) / arch35:322 | SelectScenario+强制 | m,v,aic,det | ≥1 | 新增 |
| deterministic | arch22:106(=0) / arch35:323 | GetDeterministic / rem 强制 | runtime flag | 0/1 | 新增 |
| tileM | arch22:107(=128) / arch35:324 | SelectTileM/Scenario | m,aic,v | 32/64/112/128 | 新增 |
| alpha | arch22:108 / arch35:325 | Attr[0] | attrs | finite ∧ >0 | 新增 |
| ignoreIndex | arch22:109 / arch35:326 | Attr[1] | attrs | 透传 | 新增 |
| syncBaseAddr | arch22:111–117 / arch35:328–333 | aclrtGetHardwareSyncAddr 或 0 | 平台 | 可为 0（kernel 回退） | 新增 |

Kernel 使用位置：`chunk_loss.cpp` / `chunk_loss_arch35.cpp` 经 `GET_TILING_DATA_WITH_STRUCT` 读入 Params。

---

## 芯片架构参数

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| aicNum (910B2 典型) | 24 | platform.GetCoreNumAic；npu-arch 典型 SKU | BlockDim、WS 乘子、核映射 |
| aicNum (950PR PCIE 典型) | 28；代码 `kAicCap950=28` 封顶 | GetCoreNumAic + 硬封顶 | CrossCore 空闲块、切分 |
| aicNum (950PR Server 典型) | 32（运行时再 cap 到 28） | npu-arch | 同上 |
| UB (DAV_2201) | 192 KB | npu-arch | arch22 Vec 打包约束 |
| UB (DAV_3510) | 248 KB（代码 `kUbSize`） | common_arch35:147 | L0C→UB / CE workspace |
| L0C (DAV_2201/3510) | 128 KB / 256 KB | npu-arch；代码 kL0CSize=256K | Cube 累加与 dual bank |
| L1 (arch35 代码) | 512 KB | kL1Size | FullLoadA / ShuffleK |
| L0A/B (arch35) | 64 KB | kL0AbSize | Mmad 输入缓冲 |
| kTileN / kCubeAlign | 256 / 16 | 代码常量 | V 切分与尾块 |
| MIX 配比 | AIC:AIV = 1:2 | KERNEL_TYPE_MIX_AIC_1_2 | 半核 kHalfM=TileM/2 |

---

## 跨文件防御摘要

| 关联文件 | 关键发现 | 位置(文件:行) | 变更文件? | 影响范围 |
|---------|---------|-------------|----------|---------|
| op_api/aclnn_chunk_loss.cpp | alpha finite>0；dtype/format/shape 全量校验 | 71–98 | 是 | 上游已拦非法 α/shape |
| op_host/chunk_loss_infershape.cpp | DimNum 与 M/H 对齐；空维失败 | 27–35 | 是 | 图编译期形状契约 |
| op_host/arch22/…tiling_arch22.cpp | 再次校验 dtype/alpha；aic≤mTiles | 66–98 | 是 | tiling 入参可信 |
| op_host/arch35/…tiling_arch35.cpp | 同上 + aic≤28 + rem-V 强制 det/nSplit | 243–308 | 是 | Kernel 可见 nSplit/det/tileM 已收敛 |
| op_host/chunk_loss_tiling.h ↔ tiling_data.h | 字段一一对应 | tiling.h:22–31 / tiling_data.h:24–35 | 是 | 结构布局一致 |
| op_kernel/chunk_loss.cpp | syncAddr 回退常量；ShortV 推 remat/logitAsZ | 23–48 | 是 | sync/ZFull 策略 |
| op_kernel/arch35/chunk_loss_arch35.cpp | tileM 合法集回退；mv 阈值关 nSplit/l0c | 49–66 | 是 | 与 Host Scenario 双保险 |
| op_kernel/*/common_*.h | Workspace 偏移函数与 Host UserWorkspace 对齐意图 | LogitElements 等 | 是 | WS 布局 |
| npu-arch skill | 910B aic≈24；950PR aic≈28/32；UB/L0C 代际差 | skill 文档 | 否 | 解释硬编码 28/248K |

---

## 跨文件关联

### Tiling → Kernel 数据流
`ChunkLossTilingData` 字段（Tiling 填充 → Kernel 使用）:

| TilingData 字段 | Tiling 填充位置 | Kernel 使用位置 | 用途 |
|---------------|----------------|----------------|------|
| m,h,v | tiling_arch22/35 set_* | Params / 循环上界 | shape |
| aicNum | set_aicNum | 核映射、WS 偏移 | 多核 |
| nSplit | set_nSplit | arch35 核二维映射；arch22 入口强制 1 | V 拆分 |
| deterministic | set_deterministic | arch35 TempDh/Atomic 路径 | 确定性 |
| tileM | set_tileM | arch35 模板分发；arch22 固定 128 | M tile |
| alpha, ignoreIndex | set_* | CE / BuildDz | 损失与忽略 |
| syncBaseAddr | set_syncBaseAddr | SetSyncBaseAddr（arch22 入口；arch35 依赖系统/默认） | Soft FFTS |

### 同步标志 / 常量关联
| 定义位置 | 值 | 引用位置 | 影响范围 |
|---------|-----|---------|---------|
| common_arch22 flag 0–7 | Temp/FreeP2/Remat/AicDone/AivFree | CubeOp/VecOp/hand_mmad | Pass1/2 AIC↔AIV |
| common_arch35 flag 5–9 + mode4 | AicDone/AivFree/Temp/AddDone | kernel_arch35 / cube_op | L0C→UB 与 GM 路径 |

### 模板派发链
| 条件 | 派发目标 | 所在文件 |
|------|---------|---------|
| COMPUTE_UNITS 910b/910_93 | chunk_loss.cpp → arch22 Kernel | op_kernel/CMakeLists.txt |
| COMPUTE_UNITS ascend950 | chunk_loss_arch35.cpp → arch35 Kernel | 同上 |
| tileM×l0c×DTYPE | Kernel\<DT,TM,l0c\> | chunk_loss_arch35.cpp |
| CORE_TYPE AIC/AIV | CubeOp vs VecOp / AIV 主体 | kernel_arch22/35.h |

### Include / 调用链
```
aclnnChunkLossGetWorkspaceSize
  → l0op::ChunkLoss → AICore Launch
      → (Host) TilingChunkLoss / InferShape
      → (Device) chunk_loss
           → arch22: Kernel → CubeOp + VecOp (+ HandMmad)
           → arch35: Kernel → CubeOp + vf_online_lse/vf_build_dz/vf_accum_dh
```
