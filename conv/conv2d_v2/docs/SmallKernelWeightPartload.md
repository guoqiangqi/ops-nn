# Conv2DV2 SmallKernel 支持 Weight 不全载 L1 方案

> 本文是 weight 不全载（part_load_weight）特性在 **small_case_opt 重构后软件架构**
> （`f78826937 conv small kernel refactor.` 之后）上的迁移版设计文档。原方案基于
> `Conv2dSmallKernel*` 类继承体系实现（`conv2d_small_kernel{,_parallelism,_fm_partload}.h`），
> 重构后这些类被删除，本特性改为以独立的 L1 策略模块
> `small_case_opt/weight_partload/` 落地，tiling 侧方案不变。

## 1. 背景与现状（重构后）

重构后的小核软件架构为四层流水（`small_case_opt/`）：

```
Pipeline（入口，按 IsHwMode 选 Scheme）
  -> BlockScheduler/Scheme（M 模式 m_scheme.h / HW 模式 hw_scheme.h 的分块与空间迭代）
  x L1 策略（full_load / cin_split / fm_partload / weight_partload 的 Processor）
  -> Processor（编排：group/batch/chunk/N-tile 循环、事件状态机）
  -> TileOps（stateless 叶子操作，conv2d_small_kernel_tile_ops.h）
```

重构前后的能力对应：

| 旧类（已删除） | 重构后 L1 策略 | 现有能力 |
|---|---|---|
| `Conv2dSmallKernel` | `FullLoadProcessor` | FM 全载 AL1；weight 一次性全载 BL1 |
| `Conv2dSmallKernelParallelism` | `CinSplitProcessor` | FM 主动对半/四分切 Cin，双缓冲；weight 按 cin 块搬入 |
| `Conv2dSmallKernelFmPartload` | `FmPartloadProcessor` | FM 按 tiling 的 kAL1 切块；weight 一次性全载 BL1 |
| `Conv2dSmallKernelWeightPartload`（本特性） | `WeightPartloadProcessor` | weight 按 (K 块 × N tile) 重载，不全载 L1 |

三个既有策略的共同前提仍是 **weight 必须整块驻留 L1**：
`FullLoadProcessor` 的 `bl1ElemCount = k1Total * n1PerCore * GN0 * GK0`（`LoadWeightL1Tool`
一次搬入），`CinSplitProcessor::LoadWeightL1Block` 只把当前 Cin 块写到全量 BL1 的对应 K
偏移；`FmPartloadProcessor` 复用前者的 chunk 机制一次性全载。当 `kBL1 < 全 K` 且/或
`nBL1 < singleCoreCo`（大 weight、L1 放不下）时，这些 key 一律回落到大核路径，小核失效。

## 2. tiling 决策路径（复核结论，与重构前一致）

SmallKernel 不是由常规 tiling 算法选择，而是 **打 tilingkey 时反查 tilingData 的满载标志**：

```
DoOpTiling()/DoLibApiTiling()            conv2d_v2_base_tiling.cpp
  -> SetTilingKey()                      conv2d_v2_base_tiling_tilingkey.cpp
       -> tilingKeyPara_.smallKernel = GetSmallKernelVal()
       -> ReSetTilingKeyPara()
       -> GET_TPL_TILING_KEY(... SmallKernel)
```

`GetSmallKernelVal()` 的判定要素：

1. `IsSmallKernelBlocked()` 一票否决：`DAV_9201/9202`、不连续输入、weight UB trans、
   C04、`innerBatch > 1`、`pad >= kernel`。
2. 计算 `fmpKSize = weightKSize = ci1*kh*kw*k0`、
   `singleCoreNSize = AlignB(CeilDiv(co/group, nDim), n0)`。
3. 满载标志 `kAL1Fullload`、`kBL1Fullload`、`nL1Fullload`、`mL1Fullload`；
   `bl1Fullload = kBL1Fullload && nL1Fullload`。
4. 分支：
   - `!al1Full && bl1Full`（NZ 且 dtype ∈ {fp16*fp16, int8*int8, fp16*int8}）→ `CONV_SMALL_KERNEL_FM_PARTLOAD`
   - `al1Full && bl1Full`（NZ）→ `CONV_SMALL_KERNEL`

上游算法侧本来就会产出「FM 全载 + weight 不全载」：M-mode 的 `SetL1TilingRes()`
在 `FULL_LOAD_AL1` 模式下令 `mAL1` 取满、`kBL1/nBL1` 取区间值。因此新增能力不需要改
tiling 算法，只需放宽 `GetSmallKernelVal()` 的 `bl1Fullload` 前置条件，并在 kernel 侧
补齐分块重载。

tilingkey 侧（复核后的关键结论）：

- **NZ 权重**：`CONV2D_SCALAR_OPT_SEL`（`common/op_kernel/arch35/conv_tilingkey.h`）在普通
  schedule 的每个 SEL 中只展开 `SmallKernel ∈ {0,1,2}`，这些 SEL 对
  `FmapTiling/WeightTiling/L1PingPong/L0PingPong/OutputOrder` 的约束是固定的，新判定产生
  的组合（例如 `FULLLOAD_AL1 + OTHER`）并不一定存在。
- **非 NZ 权重**：`CONV2D_SMALL_KERNEL_NCHW_SEL()` 把各维度写死，weight 部分载的组合
  完全没有实例。

结论：需要新增一组专用的 SEL，并把该路径下**内核不使用的 key 维度固定**，避免 key
空间膨胀。

## 3. 方案总览

1. tiling 侧给 SmallKernel 新增独立 tilingkey 值 `CONV_SMALL_KERNEL_WEIGHT_PARTLOAD(3)`，
   **优先决策**（先于 FmPartload / 全载 SmallKernel 判定），只对 NZ 权重返回（arch 范围
   由 arch35 tiling 目录本身 + `GetSmallKernelVal()` 头部的 9201/9202、5162 早退保证，
   不再重复判 npuArch）。
2. tilingkey 侧新增专用 SEL（仅按 `FORMAT_FILTER == FRACTAL_Z/C04` 门控——该头文件
   op_host 也会包含，host 侧没有 `__DAV_35_FAMILY__` 宏，不能用它拦截），
   `SetTilingKey()` 只对该 key clamp 内核不消费且会被 `ReSetTilingKeyPara` 改写的
   `weightTiling`，并 pin `smallWeight`。
3. kernel 侧在重构后的 `small_case_opt` 架构下新增第四个 L1 策略模块
   `small_case_opt/weight_partload/`（Pipeline + Processor），从 `conv2dv2`/`extend_conv2d`
   入口按 tilingkey 编译期分派；fmap 载入策略做成模板参数 `FmapLoadMode`
   （FULL/SPLIT/FULL_TO_SPLIT），与 weight partload 特性交叉，一个 Processor 覆盖原三个
   策略的场景；M/HW 空间迭代复用共享的 `MScheme`/`HwScheme`。
4. weight 块按 `(K 块, N tile)` 重载并双缓冲预取（尊重 tiling 预留的 BL1 ping-pong）；
   FM 在 SPLIT/FULL_TO_SPLIT 下双缓冲预取，形成 GM→L1 与 MMAD 的双流水。

覆盖范围：

| 维度 | 范围 |
|---|---|
| weight 切分方向 | K 方向（`kBL1 < 全 K`）与 N 方向（`nBL1 < singleCoreN`）同时支持 |
| 架构 | arch35 tiling 路径覆盖的 SoC（9201/9202 被 `IsSmallKernelBlocked`、5162 被 `IsArch5162` 在 `GetSmallKernelVal()` 头部早退排除；gate 不再显式判 npuArch） |
| weight 格式 | 仅 NZ（`FRACTAL_Z`）：块加载只实现 `[k1][n1][n0][k0]` 布局；C04 被 `IsSmallKernelBlocked` 拦截 |
| fmap 策略交叉 | `FmapLoadMode::FULL`（全载，对应 `FullLoadProcessor`）<br>`FmapLoadMode::SPLIT`（按 kAL1 分块，对应 `FmPartloadProcessor`）<br>`FmapLoadMode::FULL_TO_SPLIT`（全载改切分，对应 `CinSplitProcessor`） |
| 卷积类型 | `NORMAL_CONV`（单次 group 迭代）+ **opt group（OPT，含 enlarge 尾块）**；group 一律走 M 模式 group 轴循环（`MScheme::GroupIters/GroupAt`），HW 模式仅 `NORMAL_CONV`（沿用 groups==1 约定） |
| dtype | 同 dtype（fp16/bf16/fp32/int8）或 **A16W8（fp16×int8，支持多 batch）** |
| 多 batch | 支持，FM 按 batch 顺序处理 |

### A16W8 的 k0 不一致处理

tiling 的 `k0` 取自 **weight dtype**（int8 → 32），因此 `kAL1/kBL1/kL0` 恒为 32 的倍数，
而 kernel 侧 `GK0=32`、`GK0Fmap=16`。处理方式与兄弟 Processor 的尾块逻辑一致
（`SmallTraits::GK0/GK0Fmap` 按各自 dtype 推导）：

- K 循环以 fmap 侧的 `kTotalFmap`（16 对齐）驱动；
- 尾部 kL0 块：A 侧用 `kTotalFmap % kL0`（fmap 对齐），B 侧 `AlignB(…, GK0)` 向上补齐到 32；
- weight 块拷贝按 `CeilDiv(curK, GK0)` 向上取整，天然覆盖 int8 NZ 的 32 对齐 padding。

## 4. tiling 侧改动

### 4.1 `GetSmallKernelVal()`：优先决策新场景

判定顺序（weight partload 放最前，因为它与 FM 全/分块无关，两个旧 key 只覆盖 weight 全载）：

```cpp
// 1) 最高优先级：weight 不全载（kBL1 < 全 K 且/或 nBL1 < singleCoreN）
if (weightPartloadOk) {
    return CONV_SMALL_KERNEL_WEIGHT_PARTLOAD;
}
// 2) 原 FmPartload（!al1Full && bl1Full && dtypeFmPartloadOk && NZ）
// 3) 原 SMALL_KERNEL（al1Full && bl1Full）
```

`weightPartloadOk` 的组成（全部满足）：

- `!weightFull`（`kBL1 < weightKSize` 或 `nBL1 < singleCoreNSize`）
- `IsWeightNZFormat(descInfo_.weightFormat)`（仅 FRACTAL_Z）
- group 类型：`NORMAL_CONV`，或 **M 模式下的 OPT group**（3510 上所有 group 卷积都以 OPT
  fweight 到达，ORI 不支持；kernel 的 group 轴循环仅实现于 M 模式）
- dtype 对：`fMapDtype == weightDtype` **或 A16W8（fp16 × int8）**
- `kL0 > 0 && kL0 <= min(kAL1, kBL1) && min(kAL1, kBL1) % kL0 == 0 && kBL1 % kL0 == 0`
  （L0 切分不跨 weight 块 / FM 块边界）
- 有 bias / 向量 scale / relu 时 `biasFullLoadFlag == 1`、`fixpParamsFullLoadFlag == 1`
  （新 Processor 沿用整通道加载，不做 scale 分块）
- `khUb == 0 || kwUb == 0`（排除 fmap DMA 模式；专用 SEL 固定 `FmapCopyMode = LOAD3D`）

**不判 npuArch**：本文件是 arch35 tiling 实现（只有 arch35 系 SoC 会走到），且
`GetSmallKernelVal()` 头部已对 `DAV_9201/9202`（`IsSmallKernelBlocked`）与 5162
（`IsArch5162`）早退返回 `CONV_NOT_SMALL_KERNEL`，gate 内再判 arch 属重复条件。

A16W8 多 batch：`dtypePairOk` 不含 batch 条件，多 batch A16W8 直接进入 weight partload
key；kernel 侧 batch 顺序处理。已由
`ExtendConv2DTiling.run_ExtendConv2D_case_a16w8_multibatch_weight_partload_*` UT
（singleCoreBatch 4/16）验证 tiling 侧选中该 key。

### 4.1.1 新 tilingkey 值与 SEL

`common/op_kernel/arch35/conv_tilingkey.h`：

```cpp
#define CONV_SMALL_KERNEL_WEIGHT_PARTLOAD 3
```

`conv2d_v2_tilingkey.h`：`SmallKernel` 的 `ASCENDC_TPL_UINT_DECL` 值列表追加该值
（`ASCENDC_TPL_2_BW` 恰好容纳 4 个值）。普通 SEL（`CONV2D_SCALAR_OPT_SEL` 等）**不**展开新值，
新值只出现在专用 SEL，避免普通 schedule 的实例化数量膨胀 1/3。

专用 SEL（仅按 `FORMAT_FILTER == FRACTAL_Z/C04` 门控，否则空宏，非 NZ 构建零开销。
**不用 `__DAV_35_FAMILY__` 拦截**：该头文件 op_host 也会包含（`GET_TPL_TILING_KEY` /
key 校验与 host 侧 key 表生成），host 编译没有这个设备宏，用它门控会导致 host 侧
SEL 为空而 tiling 仍产出该 key）：

```cpp
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
    FmapTiling   : {FULLLOAD_AL1, ONLY_M_FULLLOAD_AL1_AL0, OTHER}   // 按 tiling 决策自然流转
    WeightTiling : {ONLY_N_FULLLOAD_BL1_BL0, OTHER}
    L1PingPong   : {ALL_CLOSE, AL1_OPEN, BL1_OPEN, ALL_OPEN}         // 按 tiling 决策自然流转
    L0PingPong   : {ALL_CLOSE, AL0_OPEN, BL0_OPEN, ALL_OPEN}
    OutputOrder  : {HW_MODE, M_MODE}
    GroupType    : {NORMAL_CONV, OPT_GROUP_CONV}   // 3510 上 group 卷积均为 OPT，无 ORI
    EnableSmallChannel/WeightUbTrans/FmapCopyMode(LOAD3D)/InnerBatch(SINGLE) : {CLOSE}
    BatchOne     : {CONV_MULTI_BATCH, CONV_ONE_BATCH}   // 自然值（tiling 侧不 pin）
    NoPad        : {CONV_HAS_PAD, CONV_NO_PAD}          // 自然值（tiling 侧不 pin）
    SmallWeight  : {0}                                  // tiling 侧 pin（kernel 不消费）
    SmallKernel  : {CONV_SMALL_KERNEL_WEIGHT_PARTLOAD}
    IsASWT       : {CONV_ASWT_DISABLE}                  // 小核 key 天然 DISABLE（ASWT 仅 9201/9202）
    ConvToL1     : {CONV_TO_L1_DISABLE}
```

key 实例数为 `FmapTiling(3) × WeightTiling(2) × L1PP(4) × L0PP(4) × OutputOrder(2) ×
GroupType(2) × BatchOne(2) × NoPad(2)` = 1536（均为 tiling 决策自然值，仅 SmallWeight
被 pin）。

### 4.2 `SetTilingKey()`：只 clamp 会被改写出 SEL 值域的维度

新 kernel 自管 L1 双缓冲与循环编排，key 维度全部按 tiling 决策自然流转；在
`ReSetTilingKeyPara()` **之后**只处理两个字段：

```cpp
if (tilingKeyPara_.smallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
    if (tilingKeyPara_.weightTiling == CONV_WEIGHT_TILING_FULLLOAD_BL1) {
        tilingKeyPara_.weightTiling = CONV_WEIGHT_TILING_OTHER;   // clamp ReSet 的 OPT-group 场景覆写
    }
    tilingKeyPara_.smallWeight = CONV_NOT_SMALL_WEIGHT;           // kernel 不消费，pin 住收窄 key 空间
}
```

**weightTiling 为什么会在 weight 不全载时决策出 FULLLOAD_BL1**（clamp 的由来）：

`GetWeightTilingVal()` 本身不会——它返回 `FULLLOAD_BL1` 的唯一分支要求
`kBL1 == weightKSize && nBL1 == singleCoreNSize`（即 weightFull），与 WP gate 的
`!weightFull` 前置条件互斥；group 卷积则直接返回 `WEIGHT_OTHER`。

FULLLOAD_BL1 来自 `ReSetTilingKeyPara()` 的 **OPT-group preload 场景改写**：

```cpp
sceneFlag  = OPT_GROUP_CONV && FmapCopyMode==LOAD3D && innerBatch==1 && hoL1==hoL0
             (HW 切分再要求 woL1==woL0);
otherFlag  = iterateMNOrder==0(M 模式) && l1PingPong==L1_PB_ALL_OPEN;
if (sceneFlag && otherFlag) {
    fmpTiling   = GetFmpTilingValForM/HWSplit(...);
    weightTiling = FULLLOAD_BL1;    // ← 无条件覆写，不复查 kBL1/nBL1 的真实满载状态
}
```

该改写是为把满足场景的 key 路由进 `CONV2D_OPT_GROUP_PRELOAD_SEL`（其值域
`WeightTiling={FULLLOAD_BL1} × L1PingPong={ALL_OPEN} × SmallKernel∈{0,1,2}`）。
当一个 **OPT group 卷积恰好又满足 weight 不全载**（M 模式 + Load3D + innerBatch=1 +
hoL1==hoL0 + L1 乒乓全开 + kBL1/nBL1 有切分）时，这段场景代码照样把 weightTiling
覆写成 FULLLOAD_BL1——但 SmallKernel=3 不在 preload SEL 的值列表里，该 key 只能落
专用 SEL，而专用 SEL 的 WeightTiling 值域是 {ONLY_N, OTHER}，不含 FULLLOAD_BL1。
不 clamp 就会产出一个无编译实例的 key。WP kernel 完全不消费 WeightTiling（weight
分块由 kBL1/nBL1 tiling 数据自管），clamp 到 OTHER 语义无损。

**不需要 pin 的维度**：

| 维度 | 原因 |
|---|---|
| `FmapTiling` / `L1PingPong` / `L0PingPong` | kernel 不消费，专用 SEL 已列全自然值域 |
| `BatchOne` / `NoPad` | 自然值 0/1 均可能（singleCoreBatch==1 / 无 pad 形状），SEL 两值都列，不改写 |
| `IsASWT` | ASWT 仅 9201/9202 使能，而 `IsSmallKernelBlocked` 已把这两个 arch 挡在所有小核 key 之外——小核 key 的 isAswt 天然 DISABLE，SEL 只列 DISABLE 即可 |
| `SmallWeight` | `GetSmallWeightVal()` 返回非 0 要求 `kBL1==weightKSize && kAL1==weightKSize && nL0==singleCoreNSize`：K 切分时第一条不成立；仅 N 切分时 `nL0 <= nBL1 < singleCoreNSize` 使第三条不成立——WP 场景自然值恒 0。pin 属双保险（kernel 不消费，pin 住可避免未来 `GetSmallWeightVal` 演化时 key 漂出 SEL 值域） |

### 4.3 tiling 字段消费映射（kernel 侧）

| tiling 字段 | kernel 内用途 |
|---|---|
| `kBL1` | weight K 块长：`k1Blk = kBL1/GK0`、`kBlkCnt = CeilDiv(fullK, kBL1)`；SPLIT 模式粒度输入 `min(kAL1, kBL1)` |
| `nBL1` | weight N 块长：`nBlk`、`nBlkCnt = CeilDiv(actualCo, nBL1)`、`nTileStep = min(nL0, nBL1)` |
| `kL0` | kl0 段长（run 内 K 细分；gate 保证整除 kBL1/kStep） |
| `nL0` | N tile 长上限（`nTileStep`） |
| `kAL1` | SPLIT 粒度输入；dispatch 侧 FmMode 判定（`kAL1 < fullK` → SPLIT） |
| `pBufferFlag` bit3 | tiling 预留的 A1 双缓冲 → `fmBufCnt`（SPLIT：1 或 2；FULL_TO_SPLIT 恒 2） |
| `pBufferFlag` bit4 | tiling 预留的 BL1 ping-pong → `wtBufCnt`（1 或 2） |
| `singleCoreCi`、`kh*kw` | K 总量：`kTotalFmap = AlignB(singleCoreCi, GK0Fmap)*khkw`（BlockScheduler） |
| `groups / groupDim / groupOpt / enlarge` | group 轴分解（`MScheme::Schedule` 内的 `ComputeGroupIterParamsTool`） |
| `cout` | GM 权重行宽 `n1Total = AlignB(groupCoutStep, GN0)/GN0`（按组/按 fweight，Process 每组重设） |
| `singleCoreCo` | `n1Start = (nIdx*singleCoreCo + nOff)/GN0` 的核 N 分片基准 |
| bias / quant / relu 系数 | 整通道加载到 L1（gate 要求 `biasFullLoadFlag`/`fixpParamsFullLoadFlag`） |

## 5. kernel 侧改动（small_case_opt 架构）

### 5.1 新 L1 策略模块 `small_case_opt/weight_partload/`

```
weight_partload_pipeline.h   WeightPartloadPipeline：入口，按 IsHwMode 选 MScheme/HwScheme，
                             模板参数追加 FmapLoadMode
weight_partload_processor.h WeightPartloadProcessor：编排 + WpState（可变状态）+
                             LoadWeightBlockTool / LoadBL0BlockTool（weight 切片专用叶子操作）
```

架构映射（重构后所有小核一致）：

| 旧实现（类继承） | 新实现（组合） |
|---|---|
| `Conv2dSmallKernelParallelism` 基类 + `InitCommon` | `BlockScheduler`+`Scheme::Schedule`（`BlockCtx` 分块结果载体） |
| `ComputeGroupIterParams/CalcActualCoForGroupIter` | `MScheme` 的 `ComputeGroupIterParamsTool` / `GroupIters/GroupAt` |
| `CalcChunkFmap(W)/LoadFmapL1Chunk/SetupLoad3DForChunk/SetFmapGmBatch` | `Scheme::ChunkFirst/Next`（`SpatialChunk`）+ `Scheme::LoadFmapWindow` + Processor 内同构 helper |
| `InitMmadParams/DoLoadAL0/LoadBiasToBT/CopyOutResult` | 共享 TileOps：`InitMmadParamsTool/LoadAL0Tool/LoadBiasToBTTool/CopyOutTool` |
| `SetupLayout` 手写偏移链 | `ComputeL1LayoutTool`（新增 `bl1BufCount` 参数支持 BL1 双缓冲，默认 1，既有调用不变） |
| 成员变量 `wBlkLoaded_` 等双缓冲状态 | `WpState` 结构体（CinState 模式），Processor 保持无状态 |

```cpp
enum class FmapLoadMode : uint8_t { FULL, SPLIT, FULL_TO_SPLIT };

template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode>
struct WeightPartloadProcessor { ... };

template <typename FmapT, ..., bool IsHwMode, FmapLoadMode FmMode, typename TilingData>
struct WeightPartloadPipeline { ... };   // 入口：BlockScheduler -> Processor
```

`FmapLoadMode` 与既有三个策略的 fmap 载入一一对应：

| FmMode | 语义 | 对应策略 | FM L1 缓冲 |
|---|---|---|---|
| `FULL` | kAL1 覆盖全 K，每个空间块加载一次 | `FullLoadProcessor` | 1 份 |
| `SPLIT` | kAL1 < 全 K，按 `min(kAL1, kBL1)` 分块 | `FmPartloadProcessor` | 依 `pBufferFlag bit3`：2 份 ping-pong / 1 份串行预取 |
| `FULL_TO_SPLIT` | 名义全载，主动对半切 Cin | `CinSplitProcessor` | 2 份 ping-pong（两半块恒不超全载预留） |

`conv2dv2`/`extend_conv2d` 入口分派（`if constexpr (SmallKernel ==
CONV_SMALL_KERNEL_WEIGHT_PARTLOAD)` + 内层 `if constexpr (weightFormat == FRACTAL_Z)`，
无 arch 宏拦截，见 §5.6），运行期按 tiling 数据选 FmMode（与 `InitState` 的粒度计算
保持一致）：

- `kAL1 < fullK(fmap 口径)` → `SPLIT`；
- 名义全载且 M 模式且 Cin 足够对半 → `FULL_TO_SPLIT`——判定条件与
  `CONV_SMALL_KERNEL` 分支路由 `CinSplitPipeline` 的 `isParallelism` 完全同构
  （1x1 时 `cinAligned >= 4*GK0`，否则 `>= 2*GK0`，`cinAligned/GK0` 均按 **weight k0**
  口径），保证 dispatch 与 `InitState` 的粒度公式同源；
- 否则 `FULL`。

### 5.2 `InitState()`：粒度计算、缓冲数与 L1 布局

入口守卫（不满足直接 `state.active=false`，不产出错误结果）：
`fullK/kernelHxW/kBL1/nBL1/nL0/kL0 != 0`；SPLIT/FULL_TO_SPLIT 粒度非 0 且
`kStep < fullK`。

粒度计算（三种 FmMode 的 FM 块覆盖长度 `kStep` 与通道数 `cinL1`）：

```cpp
// FULL：kAL1 覆盖全 K，FM 单缓冲，每个空间块整块驻留
kStep  = fullK;                                 // fullK = blockCtx.kTotalFmap
cinL1  = AlignB(singleCoreCi, GK0Fmap);

// SPLIT：tiling 自身分块（kAL1 < fullK），块长取 weight 块/FM 块的较小者，
//        对齐 GK0Fmap 后回乘（对齐造成的增量 <= GK0Fmap-1，不影响 gate 的 kL0 整除）
kStepRaw = min(kAL1, kBL1);
cinL1    = AlignB(kStepRaw / kernelHxW, GK0Fmap);
kStep    = cinL1 * kernelHxW;

// FULL_TO_SPLIT：名义全载（kAL1 >= fullK），主动对半切分；半量按 **weight k0（GK0）**
//        对齐（镜像 CinSplitProcessor::InitState），保证 chunk 边界恒落在 weight k0 行上
//        （A16W8 的 GK0=32 是 fmap k0=16 的 2 倍，仅按 16 对齐会使 K-run 起点在 weight
//        块内的行号出现半行，L0B 切片寻址错位）
halfCin     = AlignB(cinAligned / 2, GK0);        // cinAligned = AlignB(singleCoreCi, GK0)
cinL1       = halfCin;
kStep       = cinL1 * kernelHxW;
```

weight 块粒度（与 FmMode 无关）：

```cpp
k1Blk     = kBL1 / GK0;                       // 单块 k1 行数（kBL1 恒为 GK0 倍数）
kBlkCnt   = CeilDiv(fullK, kBL1);              // K 块数
nBlk      = nBL1;                              // N 块长（元素）
nTileStep = min(nL0, nBL1);                    // 单次 Mmad 的 N（N 尾块只搬实际通道）
n1Tile    = AlignB(nTileStep, GN0) / GN0;
```

缓冲数与 L1 布局（`ComputeL1LayoutTool(tiling, fmBufCnt, al1ElemPerBuf, bl1ElemCount, wtBufCnt)`）：

```text
[FM buf × fmBufCnt][weight buf × wtBufCnt][bias][scale0][reluW0][scale1][reluW1]
fmBufCnt  = FULL ? 1 : (SPLIT 依 pBufferFlag bit3 ? 2 : 1) | FULL_TO_SPLIT ? 2
wtBufCnt  = pBufferFlag bit4 ? 2 : 1           // 尊重 tiling 的 BL1 ping-pong 预留
FM 单缓冲大小 = FULL: 整块窗口（ResolveBlockWindow 的 curHi×orgWin×cinL1）
              | SPLIT/FULL_TO_SPLIT: maxHiL1×orgWin×cinL1（Scheme::MaxChunkHoSpan 推导，一个 chunk 窗口）
weight 单缓冲  = bl1ElemCount = k1Blk × n1Tile × GN0 × GK0（按最大 N tile 预留）
bias/scale 偏移在 weight 区后逐项 32B 对齐排布（沿用共享工具）
```

布局超 `TOTAL_L1_SIZE` 时的降级链：`wtBufCnt 2→1`（放弃 weight 预取）重算一次；
仍超则 `state.active=false`。FM 双缓冲不降级（`2*kStep` 由粒度公式保证不超预留；
SPLIT 未预留 A1 DB 时 `fmBufCnt=1` 串行预取，等价于上游 `76c39f062` 给 fm_partload
补的 al1 no db 行为）。

### 5.3 循环结构与双缓冲状态机

```text
for groupIter in Scheme::GroupIters:                # NORMAL:1 次；HW:1 次平凡组；
                                                    # OPT:每次 1 个打包 fweight（enlarge 尾块由
                                                    # GroupAt 的 actualCo 处理）
    GroupPlan(g) → blockCtx.actualCo / groupCoutOff / groupChanOff 更新
    SetupGmTool：fmapGm（batch 0 + 组通道偏移）/ filterGm（组块基址）/ bias/scale/输出 GM
    state.n1Total = AlignB(groupCoutStep, GN0)/GN0  # 每组重设（镜像 CinSplitProcessor）
    Wait<EVT_GROUP_BIAS_DONE>（hasBias）→ LoadBiasScaleL1Tool → Set/Wait<MTE2_FIX>(0)
    for batchIdx in [0, singleCoreBatch):
        setupFmapGmBatch + Scheme::ChunkFirst/Next 空间块迭代:
            if (FULL)  LoadFmChunk(0)：异步发整块 FM 装载（Set<MTE2_MTE1>，置 pending）
            else       fmChunkLoaded[0/1] = INVALID（空间块切换，FM 缓存失效）
            for nBlk in [0, CeilDiv(actualCo, nBL1)):
              for nTile in [0, curNBlk) step nTileStep:
                cl0 / InitMmadParams(chunk.curMAlign, n1Tile*GN0)
                wBlkLoaded[0/1] = INVALID                     # N tile 切换，weight 缓存失效
                for kBlk in [0, kBlkCnt):
                    wbuf = kBlk % wtBufCnt
                    if (wBlkLoaded[wbuf] != kBlk):            # 未命中：装载
                        Wait<MTE1_MTE2>(WEv(wbuf)); LoadWeightBlockTo(...)
                        Set<MTE2_MTE1>(WEv(wbuf)); wBlkLoaded[wbuf]=kBlk; wPending[wbuf]=true
                    if (wtBufCnt==2 && kBlk+1<kBlkCnt && 未命中):   # 预取下一 weight 块
                        Wait<MTE1_MTE2>(WEv((kBlk+1)&1)); LoadWeightBlockTo(kBlk+1, ...)
                        Set<MTE2_MTE1>(WEv((kBlk+1)&1));  ...
                    while (kCur < kEnd):                     # K run = 块 ∩ chunk
                        fmChunk = kCur / kStep; runEnd = min(chunkEnd, kEnd)
                        if (!FULL && fmChunkLoaded[fbuf]!=fmChunk):   # 未命中：装载 + 预取下一 chunk
                            Wait<MTE1_MTE2>(FmEv(fbuf)); LoadFmChunk(fmChunk); ...
                        if (fmBufCnt==2 && runEnd<fullK): 预取 runEnd/kStep 处的 chunk
                        if (fmPending[fbuf]) { Wait<MTE2_MTE1>(FmEv(fbuf)); ... }   # 消费
                        if (wPending[wbuf]) { Wait<MTE2_MTE1>(WEv(wbuf));  ... }
                        RunKRange(al1[fbuf], bl1[wbuf], …, relKOff, runEnd-kCur, …)
                        if (runEnd==chunkEnd) { Set<MTE1_MTE2>(FmEv(fbuf)); fmChunkLoaded[fbuf]=INVALID; }
                        if (runEnd==kEnd)     { Set<MTE1_MTE2>(WEv(wbuf));  wBlkLoaded[wbuf]=INVALID;  }
                        kCur = runEnd
            CopyOut（DoCopyOut<OutputT,0> + dual <Output1T,1>）
    if (hasBias) Set<EVT_GROUP_BIAS_DONE>            # 组末释放 bias L1（MTE1 排空后点火）
```

与旧实现的编排差异（均为重构后的统一行为）：group 轴在最外层、batch 在其内
（旧实现 batch 在外层，bias/scale 需按 batch×group 重复重载；新结构每组只重载一次，
weight/FM 跨 batch 本来就不可复用）；bias/scale/relu 的 L1 装载从「首个 tile 内」
上移到 group 级（`LoadBiasScaleL1Tool`），事件协议与兄弟 Processor 完全一致。

双缓冲状态（`WpState`，id 即缓冲下标）：

- `fmChunkLoaded[2] / wBlkLoaded[2]`：该 buffer 当前驻留的 FM chunk 号 / weight 块号，
  `WP_INVALID_IDX` 表示空闲或过期；
- `fmPending[2] / wPending[2]`：装载已发出（`Set<MTE2_MTE1>` 已做）但尚未被
  `Wait<MTE2_MTE1>` 消费过——保证每次装载的完成标志只被消费一次；
- `biasL1Waited`（每组复位）：`EVT_BIAS_DONE` 的首次消费标记；
- `btUsed`：BT 首写后，后续覆写前需 `M_MTE1` 同步上一个 Mmad。

单个缓冲的生命周期（事件严格配对）：

```text
空闲 --Wait<MTE1_MTE2>--> 装载(DataCopy/L1搬运) --Set<MTE2_MTE1>--> 已装载[pending]
已装载 --Wait<MTE2_MTE1>(首次消费)--> 计算中（RunKRange 的 Mmad 读 BL1/AL1）
计算中 --最后一个 kl0 的 Wait<MTE1_M> 确认 L0 装载完成后--> Set<MTE1_MTE2> --> 空闲
```

失效规则（防止错误复用）：

- weight：**每个 N tile 开始时整体失效**（weight 切片依赖 `(kBlk, nOff, curN)` + 组上下文）；
  跨 kBlk 由 `wBlkLoaded` 命中判断自然衔接；
- FM：**每个空间块开始时失效**（窗口变化）；SPLIT/FULL_TO_SPLIT 下同空间块内跨 N tile、
  跨 kBlk 复用（chunk 序号在 K 上单调，`fmChunkLoaded` 命中即免搬）；
  FULL 模式 `fbuf` 恒 0，每个空间块装载一次、首个 tile 首个 run 消费。

释放时机（`Set<MTE1_MTE2>`）：`RunKRange` 返回后由调用方发出——此时该 run 最后一个
kl0 已 `Wait<MTE1_M>`（Mmad 已排队，A1/B1→A2/B2 的 MTE1 搬运已完成），覆写安全。
FM 在 `runEnd == chunkEnd`（chunk 用尽）、weight 在 `runEnd == kEnd`（块用尽）时释放。

`operator()` 开头对每个用到的 flag `Set<MTE1_MTE2>`（初始空闲），结尾各 `Wait` 一次
（结束时所有缓冲均处于已释放态）。FULL 模式 FM 只用 FM0 的装载方向
（每空间块 1 set / 首 tile 1 wait），不占释放方向。

### 5.4 weight 分块搬运指令配置详解（与重构前一致）

weight 每次只搬「一个 K 块 × 当前 Mmad 的 N tile」的切片，两级搬运：

```text
GM --DataCopy(MTE2)--> BL1 --LoadData(LTE, MTE1)--> BL0/L0B --Mmad--> L0C
```

#### 5.4.1 GM 权重布局（FRACTAL_Z）与切片坐标

FRACTAL_Z 权重在 GM 上按 `[k1][n1][n0][k0]` 分形排布：

- `n0 = GN0 = 16`（Mmad 的 N 单元）；`k0 = GK0 = C0_SIZE / sizeof(weightType)`
  （fp16/bf16=16、int8=32、fp32=8）；
- 一个分形 tile（`(k1, n1)`）= `GN0 × GK0` 个元素 = **恒 512B**（`tileBytes`），
  即 16 个 32B 拷贝块；
- 一个 k1「行」= `n1Total` 个连续 tile；`(k1, n1)` 的元素偏移 =
  `(k1 × n1Total + n1) × GN0 × GK0`。

`LoadWeightBlockTool` 内的坐标计算：

```cpp
// 组上下文（SetupGmTool 每组重设 filterGm 基址；Process 每组重设 state.n1Total）：
n1PerGroup      = AlignB(groupCoutStep, GN0) / GN0;  // 本组/fweight 权重块的 n1 行宽
//   NORMAL: groupCoutStep = cout；OPT: = coutOpt

// 切片坐标（组块内）：
k1Start         = kOff / GK0;          // 本 K 块起始 k1 行号（kOff = kBlk*kBL1，恒 GK0 对齐）
n1Start         = (nIdx * singleCoreCo + nOff) / GN0; // 本 N tile 在组块内的 n1 起点
srcGmOff        = (k1Start * n1Total + n1Start) * GN0 * GK0;
```

NORMAL_CONV 时 `singleGroupIter == 1`、`groupIdx == 0`，`weightOffset` 恒 0，退化为无组寻址。

#### 5.4.2 GM→L1：`DataCopy`（`DataCopyParams`）

```cpp
k1Block = CeilDiv(curK, GK0);                       // 本块要搬的 k1 行数（尾块向上取整）
blkLen  = n1Tile * tileBytes / 32;                  // = n1Tile * 16 个 32B 块
srcGap  = (n1Total - n1Tile) * tileBytes / 32;       // = (n1Total - n1Tile) * 16
DataCopyParams cp(k1Block, blkLen, srcGap, /*dstGap=*/0);
DataCopy(bl1, filterGm[srcGmOff], cp);
```

| 字段 | 取值 | 说明 |
|---|---|---|
| `blockCount` | `k1Block = CeilDiv(curK, GK0)` | 中间块 = `k1Blk`（整块）；尾块向上取整，**整行搬入含 padding**（A16W8 见 5.4.4） |
| `blockLen` | `n1Tile × 16`（32B 块） | 每行搬本 N tile 的 `n1Tile` 个连续分形；`n1Tile = AlignB(curN, GN0)/GN0`，N 尾块只搬实际通道 |
| `srcGap` | `(n1Total − n1Tile) × 16` | 行与行之间跳过本核 N 分片之外的 tile |
| `dstGap` | `0` | BL1 目标按 `[k1Block][n1Tile][GN0][GK0]` 连续紧凑排布 |

目标侧：`bl1` 取 `TPosition::B1` 上 `l1.bl1OffBytes + wbuf × bl1BufBytes` 处，
容量 `bl1ElemCount = k1Blk × n1Tile × GN0 × GK0`（按**最大** N tile 预留）；
单次实际搬入量 `k1Block × n1Tile ≤ k1Blk × n1Tile` 恒成立（`curK ≤ kBL1`、
`curN ≤ nTileStep`），不会越界。

与共享 `LoadWeightL1Tool`（整块驻留版）的差异：

| | 共享工具（BL1 驻留整核全量 weight） | 本实现（BL1 只驻留单块单 tile 切片） |
|---|---|---|
| `blockCount` | `k1Total`（全 K） | `k1Block`（单 K 块） |
| `blockLen` | `n1PerCore × 16`（整核 N） | `n1Tile × 16`（本 N tile） |
| `srcGap` | `(n1Total − n1PerCore) × 16` | `(n1Total − n1Tile) × 16` |
| 调用频次 | 每次 group 迭代 1 次 | 每个 `(N tile, K 块)` 1 次（tile 内预取 +1） |

`nDim == 1` 且 `n1Tile == n1Total` 时 `srcGap = 0`，退化为一段连续拷贝。

#### 5.4.3 L1→L0B：`LoadData`（`Load2DBitModeParam`）

`LoadBL0BlockTool`（`RunKRange` 的 kl0 循环内每 `kL0` 段调用一次）：

```cpp
kStep = CeilDiv(curK, GK0);    // 本 kL0 段覆盖的 k1 行数
mStep = n1Tile;                // 装载 n1Tile 个 n1 分形
SetMStartPosition(0);           // N 索引在切片内从 0 起
SetKStartPosition((bRelKOff + kOff) / GK0); // 本段在 K 块内的 k1 行号
//   bRelKOff = run 起点相对 weight 块的偏移（chunk 边界落在块内部时非 0，
//   kStep 恒为 weight-k0 倍数保证其整除 GK0）；kOff = kl0Iter × kL0
SetMStep(mStep);               // = n1Tile
SetKStep(kStep);
SetSrcStride(n1Tile);          // BL1 内 k1 行距 = 切片行宽（个分形）
SetDstStride(mStep);           // BL0 内行距（紧凑 [KStep][n1Tile] 布局）
SetIfTranspose(false);         // NZ 布局无需转置
```

与共享 `LoadBL0Tool` 的差异**只有两个字段**，均源于 BL1 布局从 `[k1][整核 N]`
收窄为 `[k1][本 tile N]`：

| 字段 | 共享工具（BL1 驻留整核 N） | 本实现（BL1 只驻留本 N tile） |
|---|---|---|
| `MStartPosition` | `nOff / GN0`（核内绝对 n1 索引） | `0`（切片内相对索引） |
| `SrcStride` | `n1PerCore`（整核行宽） | `n1Tile`（切片行宽） |

其余字段语义与共享工具完全一致：`KStartPosition` 同为本段 k1 行号；
`KStep = CeilDiv(curK, GK0)` 对尾段向上取整（`curK = AlignB(curKAL0, GK0)`，见 5.4.4）。

fmap 侧 A1→A2 的 `LoadAL0Tool`（`Load3DBitModeParam`）**完全复用不动**：
K 偏移传块内相对 `relKOff + kl0Iter × kL0`（FULL 模式即绝对偏移），通道宽度等由
`SetupLoad3DForChunk(…, AlignB(curCinOri, GK0Fmap))` 配置（`SetChannelSize` 等），
与 weight 切片互不干扰。

#### 5.4.4 A16W8 尾块对齐（fmap 16 / weight 32）

tiling 的 `k0` 取自 **weight dtype**（int8 → 32），fmap 侧 `GK0Fmap = 16`，
B 侧粒度是 A 侧 2 倍。K 循环由 `kTotalFmap`（fmap 口径）驱动，B 侧三级全部向上取整到 32：

```cpp
// RunKRange：最后一个 run 的最后一段（尾长直接由本 run 几何推出——兄弟 Processor 的
// kTotalFmap % kL0 形式要求 run 起点落在 kL0 格点上，而 FULL_TO_SPLIT 的 chunk 边界只
// 保证 weight-k0 对齐，kLen - kOff 在两种情况下都正确）
curKAL0   = kLen - kOff;              // A 侧：真实剩余尾长（16 的倍数）
curKInner = AlignB(curKAL0, GK0);      // B 侧：向上补齐到 32
loadAl0_(al1, al0, relKOff + kOff, curKAL0, ctx);      // Load3D 读 16 对齐尾长
loadBl0Block_(bl0, bl1, kOff, curKInner, n1Tile);      // KStep = CeilDiv(对齐值, GK0)
Mmad(cl0, al0, bl0, /*k=*/curKAL0);                    // Mmad.k 用 fmap 口径
```

数值例（`ci=48, 1x1, fp16 fmap × int8 weight`）：
`kTotalFmap = 48`、`kTotal = 64`、`kBL1 = 32`（`k1Blk = 1`、`kBlkCnt = 2`）：

- 块 0：`kOff=0, curK=32` → `k1Block = 1`，GM 搬 k1 行 0（K[0,32)）；
- 块 1：`kOff=32, curK=16` → `k1Block = CeilDiv(16,32) = 1`，**仍整行搬入**
  （K[32,64)，其中 K[48,64) 是 int8 NZ 的 32 对齐 padding）；
- 块 1 的 kl0 段：`curKAL0 = 48 % 32 = 16`（A 侧 Load3D 只读 16 个 K），
  `curKInner = AlignB(16,32) = 32`（B 侧 `KStep=1` 整行装载、`KStartPosition=0`），
  `Mmad.k = 16`——padding 不参与累加，结果正确。

### 5.5 事件 id（全部 ≤ 7；不同 pipe 对的同 id 是独立 flag）

| id | pipe 对 | 用途 |
|---|---|---|
| 0/1 | `M_MTE1` | L0A/L0B ping-pong（`M_MTE1` 重挂 / `MTE1_M` 握手） |
| 1/2 | `MTE2_MTE1` / `MTE1_MTE2` | FM buffer 0/1 装载完成 / 释放（复用 `EVT_FMAP_BUF0/1`） |
| 3/4 | `MTE2_MTE1` / `MTE1_MTE2` | weight buffer 0/1 装载完成 / 释放（`EVT_WP_W0/W1`） |
| 5 | `MTE2_MTE1` | bias L1 装载（`EVT_BIAS_DONE`，`LoadBiasScaleL1Tool` 挂） |
| 5 | `M_MTE1` | BT 覆写同步（`LoadBiasToBTTool` 内部，仅 `nL0 < nBL1` 时） |
| 6 | `M_MTE1` | BT 复用同步（`EVT_WP_BT_SYNC`）：weight 分块使 BT 在 `nL0 >= nBL1` 时也逐 `nBL1` 块重载，工具内部同步覆盖不到，Processor 在每次复用前额外排空 M |
| 7 | `MTE1_MTE2` | bias L1 所有权令牌（`EVT_GROUP_BIAS_DONE`）：入口 Set →
  每组 `LoadBiasScaleL1Tool` 前 Wait（hasBias）→ 组末 Set（该组全部 MTE1 bias 读完成后
  点火）→ 下一组 Wait … → 结尾 Wait 收尾；`!hasBias` 时入口 Set + 结尾 Wait 自平衡 |

配平规则与兄弟 Processor 一致：每个用到的 flag 在 `operator()` 开头 Set（初始空闲）、
结尾 Wait 一次；加载→`Set<MTE2_MTE1>`→首次消费 `Wait`→用尽→`Set<MTE1_MTE2>`→下次加载前
`Wait`，结束时所有 buffer 均处于已释放状态。FULL 模式 FM 只用 FM0 的装载方向
（每空间块 1 set、首 tile 1 wait），不占用释放方向，故不 arm/drain FM 标志。

### 5.6 分派

`conv2d_v2.cpp` / `extend_conv2d.cpp` 入口（`CONV2D_V2_ASWT_FULL_MN_DISPATCH()` 之后）。
**不加 `__DAV_35_FAMILY__` 拦截**——tiling gate 与专用 SEL 都不按 arch 门控，凡能实例化
该 key 的构建就必须编到对应分派分支（否则 SmallKernel=3 的 key 会跌进 else 的大核路径）；
格式限制由内层 `if constexpr (weightFormat == FRACTAL_Z)` 承担：

```cpp
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
        if constexpr (weightFormat == ConvFormat::FRACTAL_Z) {
            // 运行期按 tiling 数据选 FmapLoadMode（与 InitState 的粒度计算保持一致）：
            //   kAL1 < fullK(fmap 口径)                          -> SPLIT
            //   名义全载 + M 模式 + cinAligned(weight k0 口径)够半 -> FULL_TO_SPLIT
            //       （判定与 CONV_SMALL_KERNEL 分支路由 CinSplitPipeline 的
            //         isParallelism 条件同构：1x1 要求 >= 4*GK0，否则 >= 2*GK0）
            //   否则                                             -> FULL
        }
    } else if constexpr (SmallKernel == CONV_SMALL_KERNEL_FM_PARTLOAD) { ... }   // 原样
    else if constexpr (SmallKernel == CONV_SMALL_KERNEL) { ... }                 // 原样（含 isParallelism）
```

非 NZ 构建不实例化 `SmallKernel=3` 的 key（专用 SEL 为空宏、host gate 不返回该值），
新模板零编译开销；legacy key 的分派代码**完全未改动**（回归零风险）。

## 6. 实现取舍

1. **weight 按 (K 块, N tile) 重载**：K 累加要求 K 在最内层，N tile 数 > 1 时同一 K 块会在
   每个 tile 重复搬运一次（K 方向切分的固有代价）；tile 内已做 `kBlk+1` 预取隐藏延迟。
2. **多 batch 逐 batch 处理 FM**：不做 batch 双缓冲；重构后的统一编排把 group 轴提到
   batch 外，bias/scale 每组只重载一次（旧实现按 batch×group 重载）。
3. **weight 双缓冲尊重 tiling 预留**：`pBufferFlag` 未预留 BL1 ping-pong 时退化为
   单缓冲 + 无预取（正确性优先）；SPLIT 的 FM 同理尊重 A1 DB bit，未预留时单缓冲串行。
4. **group 只在 M 模式实现**：HW 模式沿用 HwScheme「groups==1」平凡组；C04 / weight UB /
   非 35 架构不放开。
5. **BT 复用同步**：`LoadBiasToBTTool` 内部仅在 `nL0 < nBL1` 时同步，本策略在
   `nL0 >= nBL1 && nBL1 < actualCo` 时也逐块重载 BT，故 Processor 在 `btUsed` 后每次覆写前
   追加 `M_MTE1` 排空（与工具内部同步叠加无害）。

## 7. 本次落地改动（重构后架构）

| 文件 | 改动 |
|---|---|
| `conv/common/op_kernel/arch35/conv_tilingkey.h` | 新增 `CONV_SMALL_KERNEL_WEIGHT_PARTLOAD 3`（共用 key 值定义） |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | `GetSmallKernelVal()` 顶部新增优先 gate（NZ / dtype 对含 A16W8 / kL0 整除 / bias-fixp 全载 / Load3D，不判 npuArch——arch 范围由 arch35 tiling 目录 + 函数头部 9201/9202、5162 早退保证），返回新 key 值；`SetTilingKey()` 只 clamp `weightTiling` 的 FULLLOAD_BL1 场景覆写并 pin `smallWeight` |
| `op_kernel/arch35/conv2d_v2_tilingkey.h` | `SmallKernel` DECL 追加新值；新增仅按 NZ 格式门控的专用 SEL（不用 `__DAV_35_FAMILY__`——op_host 也包含此头且无该宏）并注册进实例化列表 |
| `op_kernel/arch35/small_case_opt/conv2d_small_kernel_tile_ops.h` | `ComputeL1LayoutTool` 新增 `bl1BufCount` 参数（默认 1，既有调用零影响），支持 BL1 双缓冲布局 |
| `op_kernel/arch35/small_case_opt/weight_partload/weight_partload_processor.h` | 新 L1 策略：`FmapLoadMode{FULL,SPLIT,FULL_TO_SPLIT}` 特性交叉 + weight/FM 双缓冲流水 + `WpState` + `LoadWeightBlockTool`/`LoadBL0BlockTool` |
| `op_kernel/arch35/small_case_opt/weight_partload/weight_partload_pipeline.h` | 入口：Scheme 选择 + `BlockScheduler` + Processor 组装 |
| `op_kernel/conv2d_v2.cpp` / `extend_conv2d/op_kernel/extend_conv2d.cpp` | 入口新增 `SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD` 编译期分派 + FmMode 运行期选择；legacy 分支保持原样 |
| `conv/extend_conv2d/tests/ut/op_host/test_extend_conv2d_tiling.cpp` | A16W8 多 batch weight-partload tiling UT（K 切 / N 切 / 小空间块） |
| `docs/SmallKernelWeightPartload.md` | 本文档 |

## 8. 验证计划

1. 编译（设备侧 ccec）：`build.sh --opkernel --soc=ascend950 --ops=conv2d_v2`；
   注意 binary 预编列表当前只含 NCHW/HWCN 权重组合，FRACTAL_Z 走运行时 JIT，
   完整 ccec 验证需真机首跑或补充 binary 配置。
2. tiling UT：`run_ExtendConv2D_case_a16w8_multibatch_weight_partload_*`
   （K 切：ci 大 co 小；N 切：co 大 ci 小；两者同时；multi-batch singleCoreBatch 4/16），
   校验 `GetSmallKernelVal` 返回 3 与 tilingkey 落在专用 SEL。
3. kernel UT：CPU-SIMT 的 `mad` 不支持 int8/bf16 混合，A16W8/int8 用例只能在设备侧跑；
   UT 构建验证非 35 编译（无 `__DAV_35_FAMILY__`）不受影响。
4. ST：`tests/st/arch35/ttk_kernel_conv2dv2_st.csv` 增加用例，对比 base kernel 精度与耗时。

## 9. 验证结果（本环境，迁移后）

- tiling TU：按构建系统真实参数（`ophost_nn_tiling_obj` 的 DEFINES/INCLUDES）对
  `conv2d_v2_base_tiling_tilingkey.cpp` 做 `-fsyntax-only`，返回 0。
- tiling UT（真实构建 + 运行）：`build.sh -u --ophost --ops=extend_conv2d --soc=ascend950
  --ut_mode=fast` → `nn_op_host_ut` 全量 **520/520 PASSED**（29 个 suite），其中本特性
  3 个用例全过：
  `run_ExtendConv2D_case_a16w8_multibatch_weight_partload_{k_split,n_split,k_split_small_spatial}`
  ——断言 smallKernel 位段 == 3、key 落在专用 SEL 值域、singleCoreBatch > 1、
  kBL1 < weightKSize 或 nBL1 < singleCoreCo。
- kernel UT TU（`test_conv2d_v2.cpp` / `test_extend_conv2d.cpp`，真实 UT 参数）：
  与 pristine upstream 逐字节同错误集——仅剩 `conv_common_func_arch35.h:163` 的
  `float16_t`/`clipMaxHalf` 2 个**既有环境性错误**（上游 `0fc301c67` 5162 适配引入，
  本地 CANN 9.2 头文件在 3510 解析路径未声明 `float16_t`；pristine FETCH_HEAD 复现
  完全一致），本改动零新增错误。
- 新模板独立实例化矩阵（UT 参数 + `-D__DAV_35_FAMILY__ -DCANN_ASC_ENABLE_FIX_SHIFT
  -fpermissive`，22 个实例：fp16/bf16/A16W8/int8/fp32 × NHWC/NCHW/混合 in-out ×
  M/HW 模式 × FULL/SPLIT/FULL_TO_SPLIT 三个 FmMode）：错误集与上游对照 TU
  （`FmPartloadPipeline`/`FullLoadPipeline` 同 dtype 集实例化）**完全一致**——仅剩
  CANN SIMT 头文件的既有缺口（`mad` 不支持 int32-L0C/int8 混合、Fixpipe dtype 断言），
  均出自共享工具链而非本模块；`weight_partload` 两个新文件零告警
  （`-Wall -Wextra` 下 43 条告警全部位于上游共享 `tile_ops`/`spatial_scheme`）。
- 非 35 UT 构建（不带 `__DAV_35_FAMILY__`，即 `opkernel_conv2d_v2` 的真实形态）：
  矩阵仅余 2 个 A16W8/int8 的 SIMT `mad` 既有错误（设备侧专用 dtype 路径），
  fp16/bf16/fp32 组合零错误。
- 设备侧验证（smallcasedemo_merged 验证工程，Atlas A5 / dav-3510 真机）：
  kernel 与 ops-nn 同源（`small_case_opt/weight_partload/` 逐字节同步），ASC 设备编译
  两个 TU（INT8 带 `__DAV_35_FAMILY__`、FP16 不带）均通过；新增 12 个 weight-partload
  专用 case（tiling 手工构造 kBL1/kAL1/nBL1/pBufferFlag 分块组合）全部 PASS：

  | case | 覆盖点 | 结果 |
  |---|---|---|
  | INT8 21 | M 模式 K 切 + FULL fm + weight 双缓冲（int32 L0C + 向量量化 + scale） | 0/65536 位精确一致 |
  | INT8 22 | M 模式 N 切（nBL1=128<nL0×2，2 块×2 tile，BT 逐 tile 重载） | 0/65536 位精确一致 |
  | INT8 23 | SPLIT fm，chunk 边界落 weight 块内部（K-run 交集 + bRelKOff） | 0/65536 位精确一致 |
  | FP16 17 | M 模式 K 切 FULL fm，weight 双缓冲预取 | 容差内（fp16 累加序舍入） |
  | FP16 18 | M 模式 N 切（2 块×2 tile） | 容差内 |
  | FP16 19 | SPLIT fm 块内 chunk 边界（K-run 交集） | 容差内 |
  | FP16 20 | HW 模式 K 切 | 容差内 |
  | FP16 21 | FULL_TO_SPLIT（主动对半切 Cin） | 容差内 |
  | FP16 22 | 3x3 + pad K 切（khkw 折叠 + Load3D padList） | 容差内 |
  | FP16 23 | SPLIT fm 单缓冲（AL1 DB off，串行重载） | 容差内 |
  | FP16 24 | SPLIT fm 全串行（FM/weight 均无双缓冲） | 容差内 |
  | FP16 25 | NHWC in/out M 模式 K 切（格式轴覆盖） | 容差内 |

  该验证同时发现并修复一处真机才暴露的缺陷：K-run 起点落在 weight 块内部时，
  L0B 装载的 `KStartPosition` 缺少块内相对偏移 `bRelKOff = kCur - kBlkOff`
  （SPLIT 模式 `kStep < kBL1` 时触发；FULL/FTS 的 run 恒从块起点开始故不受影响），
  修复后 INT8 23 / FP16 19 由大面积错值转为精确/容差内通过。
- 既有回归（demo 工程 `run_all_cases.sh` 全量）：**33/33 PASS**（19 INT8 + 14 FP16，
  fullload / cin-split / fm-partload / HW / inner-batch / N-split / no-bias 全路径），
  确认 `ComputeL1LayoutTool` 的 `bl1BufCount` 缺省参数与入口分派改动对既有策略零影响。
- 设备侧 ccec 全量编译（ops-nn 仓内 `build.sh --opkernel --soc=ascend950
  --ops=conv2d_v2,extend_conv2d`）：**遗留项**——demo 工程已验证同源 kernel 的
  ASC 设备编译与真机数值正确性，ops-nn 仓内全量 op 编译建议在独立环境补跑。

## 9. 风险与对策

| 风险 | 对策 |
|---|---|
| key 组合无编译实例 | 专用 SEL（仅 35+NZ 注册新值）+ `SetTilingKey()` 固定未使用维度；tiling UT 差集校验 |
| `kAL1` 与 `kBL1` 粒度不整除导致 L0 跨块 | K run 取块交集；gate 保证 `kL0` 同时整除 `kAL1`/`kBL1` |
| A16W8 尾块 k0 不一致（fmap 16 / weight 32） | K 循环按 `kTotalFmap` 驱动，weight 拷贝 `CeilDiv(…, GK0)` 补齐，镜像兄弟 Processor 尾块逻辑；ST 覆盖 `ci%32!=0` 用例 |
| group 寻址错组 / enlarge 尾块越界 | 组基址/行宽/输出偏移全部由 `MScheme` 的 group 工具派生（`GroupAt`/`SetupGmTool`）；尾 fweight 的 N padding 由 `n1Total`（coutOpt 对齐）覆盖；ST 覆盖 group=48/96（enlarge 尾）用例 |
| bias L1 跨组覆写竞争 | `EVT_GROUP_BIAS_DONE` 令牌环：组末在 MTE1 排空后 Set，下一组装载前 Wait；HW 模式平凡组同样自平衡 |
| BT 逐 `nBL1` 块重载未同步 | Processor 侧 `EVT_WP_BT_SYNC`（`M_MTE1`）在每次 BT 复用前排空上一个 Mmad |
| 大 shape 下性能回退 | 与 base kernel 对比；必要时把 weight 块粒度对齐 `nBL1` 减少重复搬运 |
| 不适用 arch 误选该 key | gate 不判 npuArch，但 arch 范围天然收敛：本 tiling 属 arch35 目录（仅 arch35 系 SoC 使用），且 `GetSmallKernelVal()` 头部已对 9201/9202（`IsSmallKernelBlocked`）与 5162（`IsArch5162`）早退；分派分支无 arch 拦截，凡实例化该 key 的构建必有对应 kernel |
| 重构跟进漂移 | FmMode 判定与 `InitState` 粒度公式、`CONV2D_SCALAR_OPT_SEL` 值列表需保持同步；tiling UT + SEL 断言兜底 |
