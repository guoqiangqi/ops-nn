# 代码概要

算子: ChunkLoss | 功能: 融合 LM Head 线性变换与稀疏交叉熵，按词表维流式计算并回传 dH 梯度 | 侧别: 混合（Kernel + Host + op_api）

## 侧别识别结论

| 侧别 | 证据路径 | 特征 |
|------|---------|------|
| **Kernel** | `op_kernel/**` | `__global__ __aicore__ chunk_loss`、`AscendC::`、`pipe.InitBuffer`、`CrossCoreSetFlag/WaitFlag`、`KERNEL_TYPE_MIX_AIC_1_2` |
| **Host** | `op_host/**` | `gert::TilingContext`、`ChunkLossTilingData`、`IMPL_OP_OPTILING`、`IMPL_OP_INFERSHAPE`、`OP_ADD`/`REG_OP` |
| **Host(API)** | `op_api/**` | `aclnnChunkLoss*`、`l0op::ChunkLoss`、`ADD_TO_LAUNCHER_LIST_AICORE` |

判定：**混合**（同一算子目录同时含 Kernel 与 Host/tiling/aclnn）。

架构分支：
- **arch22**（Ascend910B / DAV_2201）：默认入口 `op_kernel/chunk_loss.cpp` → `arch22/*`
- **arch35**（Ascend950 / DAV_3510）：`op_kernel/arch35/chunk_loss_arch35.cpp` → `arch35/*`

---

## 代码脉络

**入口**:
- Kernel: `chunk_loss(...)`（`op_kernel/chunk_loss.cpp:15` / `arch35/chunk_loss_arch35.cpp:22`）→ 被框架按 TilingKey/二进制调度；白名单 Kernel 入口
- Host Tiling: `TilingChunkLoss`（`op_host/arch22/...:49` / `arch35/...:226`）→ `IMPL_OP_OPTILING(ChunkLoss)` 注册
- Host Infer: `InferShapeChunkLoss` / `InferDataTypeChunkLoss` → `IMPL_OP_INFERSHAPE`
- ACLNN: `aclnnChunkLossGetWorkspaceSize` → `l0op::ChunkLoss` → `aclnnChunkLoss`

**数据流**:
```
GM: hidden[M,H], weight[V,H], labels[M]
  → AIC Cube Pass1: Z_tile = X_tile @ W_tile^T  (Fixpipe→logit WS / L0C→UB)
  → AIV Vec Pass1: online LSE (max/sum) + NLL 累加 loss；checkpoint Z→ZFull（可选）
  → AIV Pass2: BuildDz = alpha*(softmax(Z)-one_hot(y)) → dZ WS
  → AIC Cube Pass2 或 AIV VecAccumDh: dH = dZ @ W
  → 写回 GM: loss(scalar), max[M], sum[M], dH[M,H]
```

**计算核心**:
- arch22: `CubeOp::Process` + `VecOp::Process`（按 `AscendC::AIC`/`AIV` 模板特化）
- arch35: `Kernel::operator()<AIC|AIV>`（同文件双 Pass；Pass2 可走 `UseVecDh`）
- 循环语义: 外层按 M-tile 分配到 AIC；内层按 V 维 N-tile（`kTileN=256`）流式；Pass2 再按 H-tile（`kTileH=256`）累加 dH

**分支覆盖**:
| 分支条件 | 位置(文件:行) | 触发场景 | 处理逻辑 | 涉及 API |
|---------|-------------|---------|---------|----------|
| `shortV && m<=1` → rematZ | `chunk_loss.cpp:45-46` | nTiles≤2 且 M=1 | Pass2 重算 Z，跳过 ZFull | HandZ.Compute, SetRemat |
| `shortV && m>1` → logitAsZ | `chunk_loss.cpp:47` | nTiles≤2 且 M>1 | Pass2 重读 Pass1 logit GM | CopyLogits, BuildDz |
| `nSplit>1` 核分配 | `cube_op.h`/`kernel_arch35.h` | 短 M 长 V | 同 M-tile 多核切 N | CrossCore*, GetBlockIdx |
| `kL0cToUb` / `l0c` | `chunk_loss_arch35.cpp:52-65` | 大 M 且场景允许 | Pass1 L0C→UB 直通 | FixpipeUbSplitM, CrossCore mode4 |
| `UseVecDh` / `mv < 2e9` | `vf_accum_dh.h:72-79` | 中小 MV 且 nSplit==1 | Pass2 Vector float dH | VecAccumDhTile |
| `remVTempKeep`/`shortMForceTempDh` | `tiling_arch35.cpp:295-301` | rem-V/短 M | 强制 deterministic + nSplit=1 | Host 写 TilingData |
| `label==ignoreIndex` | Vec Pass1 | ignore 行 | nll=0、dZ=0、dH 行清零 | valid[] 门控 |
| dtype FP16/BF16 | 入口 `#if DTYPE_HIDDEN` / TILING_KEY | 编译期 dtype 二进制 | 模板 `Kernel<Element>` | — |
| tileM 32/64/112/128 | `chunk_loss_arch35.cpp:78-86` | Host 选择 | 编译期 TileM 分发 | — |

**关键变量流转**:
| 变量 | 来源 | 用途 | 流转路径 |
|------|------|------|----------|
| m/h/v | TilingData | shape | Host set_* → Kernel params |
| aicNum | TilingData←GetCoreNumAic | 实际启用 AIC 数 | Host 截断到 mTiles/want → BlockDim |
| nSplit | TilingData（arch22=1；arch35 场景） | V 维核间切分 | Host SelectScenario → Kernel 核映射 |
| deterministic | TilingData（arch35） | dH 累加确定性 | Host GetDeterministic/强制 → AtomicAdd/TempDh |
| tileM | TilingData | M 维 tile | Host SelectTileM → Kernel 模板参数 |
| alpha / ignoreIndex | Attr→TilingData | 归一化与 ignore | Host attrs → Kernel CE/dZ |
| syncBaseAddr | aclrtGetHardwareSyncAddr | Soft FFTS 基址 | Host→Tiling→SetSyncBaseAddr（arch22） |
| rematZ/logitAsZ | Kernel 入口计算（arch22） | 跳过 ZFull 策略 | chunk_loss.cpp 填 Params |
| workspace | GetUserWorkspace | logit/dhAcc/ZFull/dZ/TempDh | Host UserWorkspace 公式对齐 Kernel 布局 |

**核心 API**: `DataCopy`/`DataCopyPad`、`InitBuffer`、`Mmad`/`MmadUnit`、`Fixpipe*`、`CrossCoreSetFlag`/`CrossCoreWaitFlag`、`SetFlag`/`WaitFlag`(HardEvent)、`PipeBarrier`、`SetAtomicAdd`、`WholeReduceMax`/`BlockReduceMax`、`Exp`/`Sub`/`Mul`/`Cast`、`Duplicate`、`Brcb`

**输出**: GM `loss`/`maxOut`/`sumOut`/`dH` → 同步：AIC↔AIV CrossCore（Pass1 flag 5/6/7；Pass2 Remat/Temp/FreeP2）；核内 HardEvent；同核 AtomicAdd 多 N-tile 累加 dhAcc

---

## 算子业务语义（Kernel 侧）

**数学运算**:
- \(Z = X W^{\mathsf T}\)
- \(\mathrm{nll}_i = \mathrm{logsumexp}(Z_i) - Z_{i,y_i}\)（ignore→0）
- \(loss = \alpha\sum_i \mathrm{nll}_i\)
- \(\mathrm{dZ}_i = \alpha(\mathrm{softmax}(Z_i)-e_{y_i})\)
- \(\mathrm{dH} = \mathrm{dZ}\, W\)（不回传 dW）

**输入输出**: 3 输入（hidden/weight/labels）→ 4 输出（loss/max/sum/dH）

**计算模式**: **AIC-AIV MIX Cooperative**（`KERNEL_TYPE_MIX_AIC_1_2` + `ASCEND_IS_AIC/AIV` 特化 + CrossCore）叠加 **5-Stage Cube Pipeline**（L1/L0 嵌套 K 循环 + Mad + Fixpipe）与 **Double Buffer**（`kStages=2` logit/dZ ping-pong）

**同步契约**:
| 层次 | 机制 | 意图 |
|------|------|------|
| AIC↔AIV | CrossCoreSet/WaitFlag mode2（arch35 L0C→UB 用 mode4） | Pass1 Z 就绪 / AIV 释放 bank；Pass2 Remat→BuildDz→dH |
| 同核流水 | HardEvent Set/Wait（MTE1/MTE2/M/FIX/V） | Cube L1↔L0↔Fixpipe 重叠 |
| 同核屏障 | PipeBarrier\<PIPE_V/M\> | Vector reduce/exp 与 Cube M 屏障 |
| 累加 | SetAtomicAdd\<float\> | 多 N-tile 写同一 dhAcc |

### 分支业务含义
| 分支条件 | 位置 | 业务含义 | 处理逻辑 |
|---------|------|---------|---------|
| rematZ / logitAsZ | arch22 入口 | 短词表省 ZFull HBM | 重算或重读 logit |
| nSplit | arch35 tiling/kernel | 短序列填满 AIC：同 M 切 V | 私有 dhAcc stripe，statePartial merge |
| L0C→UB | arch35 | 大 M 降低 Fixpipe→GM 带宽 | CE 直接吃 UB float |
| UseVecDh | arch35 | 中小规模精度/调度更稳 | Pass2 跳过 Cube，AIV float GEMV 式累加 |
| ignore_index | Vec | padding/特殊标签不计 loss | valid 门控 |

### 模板参数语义
| 参数 | 取值 | 业务含义 |
|------|------|---------|
| Element / DTYPE_HIDDEN | half / bfloat16_t | 输入输出元素类型（按二进制） |
| TileM | 32/64/112/128 | M 维 tile；arch22 默认 128 |
| kL0cToUb / kPreloadZ / kFullLoadH | bool | arch35 L0C 直通；arch22 Cube 预取/满载 H |
| kStages | 2 | Pass1/Pass2 双缓冲深度 |
| kTileN / kTileH | 256 | V/H 维 tile |

---

## Tiling 业务语义（tiling 实现）

**切分策略**: 按 M×N 网格（M-tile 分核 + V 维 N-tile 流式；arch35 可 nSplit 在核间再切 N） | **Buffer策略**: 固定 `kStages=2` 双缓冲；workspace 按 aic×stages×tile 公式；ShortV 可跳过 ZFull

**TilingKey 轴**: 固定 `SetTilingKey(0)`；dtype 由 per-dtype opc 二进制选择（非 key 轴）

### 校验策略
| 校验条件 | 位置(文件:行) | 数学不变量 |
|---------|-------------|-----------|
| hidden/weight 均为 FP16 或 BF16 且一致 | arch22:66-68 / arch35:243-245 | 同精度线性层 |
| labels=INT64；loss/max/sum=FP32；dH=hidden dtype | arch22:70-74 / arch35:247-251 | 输出 dtype 契约 |
| alpha 有限且 >0 | arch22:82-84 / arch35:259-261 | 归一化系数正有限 |
| InferShape: dim 2/2/1；M 对齐；H 对齐；正维 | infershape.cpp:27-35 | shape 拓扑 |
| aclnn: ND、dim、shape 对齐、alpha | aclnn_chunk_loss.cpp:71-97 | API 层参数合法 |

### 切分变量语义
| 变量 | 公式 | 业务含义 |
|------|------|---------|
| mTiles | `(m+tileM-1)/tileM` | M 维工作块数 |
| aic | `min(GetCoreNumAic(), mTiles 或 mTiles*nSplit)`；arch35 再 cap≤28 | 实际启动 AIC |
| nSplit | SelectScenario（长 V 或短 M） | 每 M-tile 并行 N 工作者数 |
| tileM | SelectTileM / 场景覆盖（含 112） | 每核每次处理的 token 行数 |
| UserWorkspace | logit+dhAcc+partial(+state)+(+tempDh)+zFull+dZ，512B 对齐 | 用户 workspace 字节 |

### TilingKey 语义
| 轴 | 取值 | 业务含义 |
|----|------|---------|
| tilingKey | 恒 0 | 与单 entry 二进制匹配；dtype 不走 key |
| deterministic | 0/1（Host）；场景强制 | 0 非确定性 Atomic；1 Atomic(+FIX)/TempDh |

---

## 变量溯源

| 变量 | 声明(文件:行) | 初始化(文件:行) | 校验(文件:行) | 来源类型 |
|------|-------------|----------------|-------------|---------|
| ChunkLossTilingData.m/h/v | tiling.h:22-24；tiling_data.h:25-27 | set_m/h/v tiling_*.cpp | InferShape/aclnn shape 检查 | 外部输入 shape |
| aicNum | tiling.h:25 | GetCoreNumAic + 截断 | aic==0→1 | 硬件配置+切分 |
| nSplit | tiling.h:26 | arch22=1；arch35 SelectScenario | — | Host 策略 |
| deterministic | tiling.h:27 | GetDeterministic / 强制 | — | 外部开关+策略 |
| tileM | tiling.h:28 | kTileM=128 或 SelectTileM | rem\<16 调整 | Host 策略 |
| alpha | tiling.h:29 | attrs[0] | finite && >0 | 外部输入 Attr |
| ignoreIndex | tiling.h:30 | attrs[1] | 指针非空 | 外部输入 Attr |
| syncBaseAddr | tiling.h:31 | aclrtGetHardwareSyncAddr | 失败写 0 | 硬件配置 |
| Params.* | common_arch22.h:512 / arch35:452 | kernel 入口从 tiling 填充 | — | TilingData 传递 |
| CompileInfo.aicNum/sysWorkspace | tiling.h:36-39 | TilingParse GetCoreNumAic/GetLibApiWorkSpaceSize | compile==nullptr | 硬件配置 |

> 来源类型判定：TilingData 传递 → 已校验；硬件配置（GetCoreNumAic 等）→ 硬件保证；编译期常量 → 固定；外部输入 → 需关注

---

## 函数清单

> 完整函数列表（核心实现；辅助 workspace 偏移函数见 common 头文件）。

| 函数 | 签名 | 行范围 | 角色 |
|------|------|--------|------|
| chunk_loss | `extern "C" __global__ __aicore__ void chunk_loss(GM_ADDR..., GM_ADDR tiling)` | chunk_loss.cpp:15-55；arch35.cpp:22-122 | 入口 |
| Kernel::operator()\<AIC/AIV\> | `void operator()(Params const&)` | kernel_arch22.h:39-54；kernel_arch35.h:52-238/241+ | 入口分发 |
| CubeOp::Process / MatmulZW / MatmulDH | arch22/35 Cube | cube_op.* | 计算核心 |
| VecOp::Process | arch22 vec_op.h:47+ | 计算核心（CE/dZ/cast） |
| HandMmadZ/H::Compute | hand_mmad.h | 计算核心（手写 mmad） |
| OnlineMax/OnlineSum/BuildDz/VecAccumDhTile | vector_api/* | 计算核心 |
| SelectTileM/SelectScenario | common + host tiling | 初始化/策略 |
| TilingChunkLoss / TilingParseChunkLoss | host arch22/35 | 回调 |
| InferShape/InferDataTypeChunkLoss | infershape.cpp:14-56 | 回调 |
| aclnnChunkLossGetWorkspaceSize / aclnnChunkLoss | aclnn_*.cpp | 入口 |
| l0op::ChunkLoss | chunk_loss.cpp:28-35 | 辅助构图 |

---

## 调用关系图

| 函数 | 调用者 | 调用者计数 | 无外部调用者? | 重复调用链? |
|------|--------|-----------|--------------|------------|
| chunk_loss | 运行时/框架按二进制 entry | 框架 | 是,白名单:Kernel入口 | |
| Kernel::operator() | chunk_loss 入口 | 1 | 否 | |
| CubeOp::Process / MatmulZW | Kernel\<AIC\> | 1+ | 否 | N-tile 循环多次 |
| VecOp::Process / AIV 体 | Kernel\<AIV\> | 1 | 否 | |
| TilingChunkLoss | IMPL_OP_OPTILING 注册 | 宏 | 是,白名单:宏注册 | |
| InferShapeChunkLoss | IMPL_OP_INFERSHAPE | 宏 | 是,白名单:宏注册 | |
| ChunkLoss OpDef ctor | OP_ADD | 宏 | 是,白名单:宏注册 | |
| aclnnChunkLossGetWorkspaceSize | 用户/examples/torch_ext/UT | 多 | 否 | |
| l0op::ChunkLoss | aclnnChunkLossGetWorkspaceSize:112 | 1 | 否 | |
| SelectTileM/SelectScenario | Host Tiling + Kernel 入口 | 多 | 否 | Host/Kernel 镜像各调 |
| BuildDz | Vec Pass2 循环 | 多 | 否 | 每 N-tile |
| UseVecDh | Kernel AIC/AIV Pass2 门控 | 2+ | 否 | |

---

## API 调用索引

> 代表性 AscendC API（全量调用集中在 hand_mmad / vec_op / kernel_arch35 / cube_op / vector_api；计数见 Grep）。

| API | 行号（代表） | 上下文 |
|-----|------|--------|
| InitBuffer | hand_mmad.h:64-67；vec_op.h:76；cube_op.h:48-51；kernel_arch35.h:86,249 | L1/L0/UB 分配 |
| DataCopy / DataCopyPad | hand_mmad LoadL1；vec_op labels/logits；copy_z_dz.h | GM↔L1/UB |
| CrossCoreSetFlag | common SetRemat/Temp；hand_mmad Fixpipe 后；kernel_arch35 Pass1/2 | AIC→AIV |
| CrossCoreWaitFlag | Cube/Vec Pass 交接 | 等待对端 bank |
| SetFlag/WaitFlag HardEvent | hand_mmad / cube_op / vec | 核内流水重叠 |
| PipeBarrier | hand_mmad PIPE_M；online_lse PIPE_V | 同核屏障 |
| SetAtomicAdd/None | cube_op Pass2；kernel_arch35 Pass2 | dhAcc 多 tile 累加 |
| MmadUnit / Mad 路径 | cube_helper.h / hand_mmad | Cube 乘加 |
| FixpipeGmRowMajor / FixpipeUbSplitM | cube_helper / cube_op | L0C→GM 或 UB |
| WholeReduceMax / BlockReduceMax | vf_online_lse.h:57-69 | online max |
| Exp/Sub/Mul/Cast/Duplicate/Brcb | online_lse / build_dz / vec_op | LSE 与 softmax-dZ |
| SetSyncBaseAddr | chunk_loss.cpp:23 | Soft FFTS |

---

## 常量清单

| 常量 | 值 | 位置(行) | 用途 |
|------|-----|---------|------|
| kTileMDefault | 128 | common_*:35/44 | 默认 M tile |
| kTileN | 256 | common | V 维 tile |
| kTileH | 256 | common | Pass2 H tile |
| kStages | 2 | common | 双缓冲深度 |
| kPartialStride | 8 | common/host | partial workspace 步长 |
| kCubeAlign | 16 | arch35 common:37 | Cube N 对齐 |
| kL1Size | 512*1024 | arch35:144；arch22 L1_SIZE | L1 容量 |
| kL0AbSize | 64*1024 | arch35:145；hand_mmad | L0A/B |
| kL0CSize | 256*1024 (35) / 128*1024 (22) | common/hand_mmad | L0C |
| kUbSize | 248*1024 | arch35:147 | UB（3510） |
| kAicCap950 | 28 | tiling_arch35.cpp:273 | 950PR Mix 核上限 |
| kCubeOnlyMV | 2000000000 | vf_accum_dh / arch35 入口 | VecDh vs Cube Pass2 |
| kL0cMinMTiles | 28 | SelectScenario | 启用 L0C→UB |
| kNSplitMinNTiles | 32 | SelectScenario | 启用 nSplit |
| kFlagAicDone/AivFree* | 5/6/7 等 | common | CrossCore flag id |
| kPadLogit / kNegInfBits | -1e30 / 0xFF800000 | common | pad / -inf |
| kDataPerRepeat | 64 | common | Vector reduce 粒度 |

---

## 跨文件防御摘要

| 关联文件 | 关键发现 | 位置(文件:行) | 影响范围 |
|---------|---------|-------------|---------|
| op_host/chunk_loss_infershape.cpp | shape/dim 拓扑失败返回 GRAPH_FAILED | 23-35 | m/h/v 合法性 |
| op_host/arch22/chunk_loss_tiling_arch22.cpp | dtype/alpha 校验；aic 截断到 mTiles | 66-98 | TilingData |
| op_host/arch35/chunk_loss_tiling_arch35.cpp | 同上 + rem-V/短 M 强制 det；mv 阈值清 nSplit；aic cap 28 | 243-315 | nSplit/deterministic/aicNum |
| op_api/aclnn_chunk_loss.cpp | API 层 null/dtype/format/shape/alpha | 67-97 | 构图前拦截 |
| op_kernel/chunk_loss_tiling_data.h | Kernel 镜像结构字段与 Host 一致 | 24-35 | GET_TILING_DATA |
| op_host/chunk_loss_tiling.h | BEGIN_TILING_DATA_DEF 字段注释（nSplit/det/tileM） | 21-32 | Host↔Kernel 契约 |
| arch35/chunk_loss_arch35.cpp | tileM 非法回退 SelectTileM；mv 阈值关 L0C | 48-65 | 模板分发安全 |
| arch22 chunk_loss.cpp | ShortV 设 rematZ/logitAsZ；nSplit 强制 1 | 37-47 | workspace 与 Pass2 路径 |

---

## TilingData 值域溯源

| TilingData 字段 | Host 侧计算(文件:行) | 公式 | 输入参数 | 约束 |
|---------------|---------------------|------|---------|------|
| m | arch22:101 / arch35:318 | `hidden.dim0` | shape | m≥1（Infer/aclnn） |
| h | :102 / :319 | `hidden.dim1` | shape | =weight.dim1 |
| v | :103 / :320 | `weight.dim0` | shape | v≥1 |
| aicNum | arch22:91-98,104；arch35:268-315,321 | GetCoreNumAic，截断到 mTiles（×nSplit），arch35≤28 | platform, m, tileM, nSplit | ≥1 |
| nSplit | arch22:105=1；arch35:322 | SelectScenario；强制场景改 1 | m,v,aic,det | ≥1 |
| deterministic | arch22:106=0；arch35:278,283,323 | GetDeterministic；remV/shortM→1 | context flag, shape | 0/1 |
| tileM | arch22:107=128；arch35:324 | SelectTileM/Scenario（可 32/64/112/128） | m,v,aic | rem 优先 ≥16 或 0 |
| alpha | :108 / :325 | attrs[0] | attr | finite && >0 |
| ignoreIndex | :109 / :326 | attrs[1] | attr | 任意 int64 |
| syncBaseAddr | :110-117 / :327-333 | aclrtGetHardwareSyncAddr 或 0 | runtime | 可选 |

---

## 芯片架构参数

| 参数 | 值 | 来源 | 影响范围 |
|------|-----|------|---------|
| aicNum (910B2 典型) | 24 | npu-arch / GetCoreNumAic | 多核切分上限 |
| aicNum (950PR 典型) | 28（代码 cap） | tiling_arch35 kAicCap950；npu-arch | CrossCore/BlockDim |
| aicNum (950PR Server) | 32（硬件）；软件 cap 28 | npu-arch + 代码 | 同上 |
| L1 | 512 KB | hand_mmad / arch35 common | Cube L1 分配 |
| L0A/L0B | 64 KB | 同上 | Cube |
| L0C | 128 KB (DAV_2201) / 256 KB (DAV_3510) | hand_mmad / arch35 | 与代码常量一致 |
| UB | 192 KB (2201 规格) / 248 KB (3510，代码 kUbSize) | npu-arch + common | Vec UB map |
| 对齐 | 16（Cube N/C0）；DataCopy 32B | kCubeAlign / kC0Size | pad/stub VTail |
| Mix 配比 | AIC:AIV = 1:2 | KERNEL_TYPE_MIX_AIC_1_2 | 双 AIV 分半 M |

---

## 代码关联

**上游文件**:
| 文件路径 | 关联方式 | 依据 |
|----------|----------|------|
| op_host/chunk_loss_tiling.h | TilingData 定义 | Kernel tiling_data.h 镜像注释 |
| register/op_impl_registry.h 等 | Host 注册 | IMPL_OP_* |
| kernel_operator.h / matmul_intf | AscendC | include |

**下游文件**:
| 文件路径/API | 关联方式 | 依据 |
|----------|----------|------|
| AscendC DataCopy/Mmad/Fixpipe/CrossCore/... | API 依赖 | Kernel 调用 |
| examples / torch_extension / tests | 调用链 | aclnnChunkLoss |

---

## 高性能设计（仅 Kernel 侧）

**流水线模式**: AIC-AIV 协同 + Cube 多级缓冲异步（HardEvent）+ 双缓冲 stages

**流水线设计**:
| 机制 | 状态 | 设计意图 |
|------|------|----------|
| EnQue/DeQue同步 | 无（本算子用 CrossCore+HardEvent，非 TQue 经典管道） | CV 协作 |
| Buffer 管理模式 | Double Buffer（kStages=2）+ Cube L1/L0 ping-pong | 搬入与计算重叠；Pass1/2 bank |

**切分策略**（需给出具体数值）:
| 维度 | 切分方式 | 每核处理量 | 切分粒度 |
|------|----------|-----------|---------|
| 多核切分 | 按 M-tile；可选 nSplit 切 N | 约 `ceil(mTiles/aic)` 个 M-tile；nSplit 时每核管 `ceil(nTiles/nSplit)` | tileM∈{32,64,112,128}；aic≤24/28 |
| UB切分 | 半核分半 M（kHalfM=TileM/2） | 单次最多 TileM/2 × TileN float logits | TileN=256；H tile=256 |

**Buffer 规划**:
| Buffer | 类型 | 大小(B) | 用途 |
|--------|------|------|------|
| L1 | TBuf | ≤512KB | A/B 双 stage |
| L0A/L0B | TBuf | 64KB each | mmad 输入 |
| L0C | TBuf | 128KB(22)/256KB(35) | 累加/双 bank Fixpipe |
| UB（AIV） | TBuf VECCALC | arch35 248KB；arch22 按 kUbBytes 打包 | logits/reduce/state/dz/dhTmp |
| WS logit | GM | aic×2×tileM×256×elem/float | Pass1 ping-pong |
| WS dhAcc | GM | aic×tileM×h×4（arch22 另×stages 变体） | float dH 累加 |
| WS ZFull | GM | stripes×tileM×v（ShortV 可为 0） | Pass2 remat 检查点 |
| WS dZ | GM | aic×2×tileM×256×elem | Pass2 dZ ping-pong |
| WS TempDh | GM | det 时 aic×tileM×h×4（arch35） | 确定性 RMW |

---

## 跨文件关系（多文件时填充）

| 关系类型 | 源文件 | 目标文件 | 内容 | 位置 |
|---------|--------|---------|------|------|
| include | chunk_loss.cpp | chunk_loss_kernel.h → arch22/kernel_arch22.h | 默认 arch22 分发 | kernel.h:19 |
| include | chunk_loss_arch35.cpp | chunk_loss_kernel_arch35.h | arch35 Kernel | arch35.cpp:19 |
| include | kernel_arch35.h | common + cube_op + vector_api/* | 模块拼装 | :26-31 |
| include | cube_op.h / vec_op.h | common_arch22.h | Params/flags/workspace | |
| 数据流 | tiling_arch22/35.cpp | chunk_loss.cpp / arch35.cpp | set_* → tilingData.* → Params | Host SaveToBuffer → GET_TILING_DATA |
| 共享结构 | chunk_loss_tiling.h | chunk_loss_tiling_data.h | 字段镜像 | 两侧 struct |
| 共享常量 | common_arch* ↔ host tiling | kTileN/kStages/kPartialStride/Select* | Host/Kernel 公式对齐 | |
| 函数调用 | aclnn_chunk_loss.cpp | l0op::ChunkLoss | API→图 | :112 |
| 函数调用 | Kernel AIC | CubeOp::Process/Matmul* | | |
| 函数调用 | Kernel AIV | Online*/BuildDz/VecAccum* | | |
| 镜像策略 | SelectTileM/SelectScenario | host arch35 ↔ common_arch35 | 必须保持同步（注释明示） | |

---

## 架构差异速记

| 项 | arch22 (910B) | arch35 (950) |
|----|---------------|--------------|
| 入口 TU | op_kernel/chunk_loss.cpp | arch35/chunk_loss_arch35.cpp |
| Pass1 logit 类型 | Element（fp16/bf16）staging | float Fixpipe |
| Pass2 dH |  predominantly Cube HandH + Atomic | 中小 MV：Vec float；超大：Cube |
| nSplit | Host 固定 1 | 场景可选；常被阈值打回 1 |
| L0C→UB | 无 | 大 M 可选 |
| L0C 容量 | 128KB | 256KB |
| Soft sync | SetSyncBaseAddr(syncBaseAddr) | 入口未显式 Set（依赖默认/部署） |
