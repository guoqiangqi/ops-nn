# Conv2DV2 SmallKernel 支持 Weight 不全载 L1 方案

## 1. 背景与现状

`conv2d_v2` 在 arch35 上除常规 kernel 外还有三个 SmallKernel 实现，由 tilingkey 的
`SmallKernel` 字段分派（`op_kernel/conv2d_v2.cpp:108-151`）：

| tilingkey 值 | kernel 类 | 现有能力 |
|---|---|---|
| `CONV_SMALL_KERNEL_FM_PARTLOAD` | `Conv2dSmallKernelFmPartload` | FM 按 Cin 切块；weight 一次性全载 BL1 |
| `CONV_SMALL_KERNEL` | `Conv2dSmallKernel` | FM 全载 AL1；weight 全载 BL1 |
| `CONV_SMALL_KERNEL` | `Conv2dSmallKernelParallelism` | 继承前者，Cin 再切分做 ping-pong；weight 仍按全 K×全 N 预留 BL1 |

三个类的共同前提是 **weight 必须整块驻留 L1**：

- `Conv2dSmallKernel`：`bl1ElemCount_ = k1Total_*n1PerCore_*GN0*GK0`（`conv2d_small_kernel.h:614`），
  `LoadWeightL1()`（`:790`）一次搬入，`DoLoadBL0()`（`:1103`）以 `srcStride = n1PerCore_` 直接寻址整块 BL1。
- `Conv2dSmallKernelParallelism`：`SetupL1SplitLayout()`（`conv2d_small_kernel_parallelism.h:197`）
  仍按全量 weight 预留 BL1，`LoadWeightL1Block()`（`:585`）只是把当前 Cin 块写到全量 BL1 的对应 K 偏移。
- `Conv2dSmallKernelFmPartload`：`LoadWeightL1Full()`（`conv2d_small_kernel_fm_partload.h:127`）一次性全载，
  后续 `loadWeight=false`（`:296`、`:364`）。

## 2. tiling 决策路径（复核结论）

SmallKernel 不是由常规 tiling 算法选择，而是 **打 tilingkey 时反查 tilingData 的满载标志**：

```
DoOpTiling()/DoLibApiTiling()            conv2d_v2_base_tiling.cpp:490, :526
  -> SetTilingKey()                      conv2d_v2_base_tiling_tilingkey.cpp:392
       -> GetGroupTypeVal/FmpTiling/WeightTiling/... 
       -> tilingKeyPara_.smallKernel = GetSmallKernelVal()      :411
       -> ReSetTilingKeyPara()                                  :412
       -> GET_TPL_TILING_KEY(... SmallKernel)                    :414/:421
```

`GetSmallKernelVal()`（`:169`）的判定要素：

1. `IsSmallKernelBlocked()`（`:244`）一票否决：`DAV_9201/9202`、不连续输入、weight UB trans、
   C04、`innerBatch > 1`、`pad > kernel`、A16W8 且 `singleCoreBatch > 1`。
2. 计算 `fmpKSize = weightKSize = ci1*kh*kw*k0`（C04 为 `AlignB(C04_CIN_SIZE*kh*kw, k0)`）、
   `singleCoreNSize = AlignB(CeilDiv(co/group, nDim), n0)`。
3. 四个满载标志：`kAL1Fullload`、`kBL1Fullload`、`nL1Fullload`、`mL1Fullload`
   （M 模式 `mL1 = singleCoreHo <= hoL1`，HW 模式 `hoL1/woL1` 均满载）。
   `bl1Fullload = kBL1Fullload && nL1Fullload`，`al1Fullload` 见 `:197-206`。
4. 分支：
   - `!al1Full && bl1Full`（NZ 且 dtype ∈ {fp16*fp16, int8*int8, fp16*int8}）→ `CONV_SMALL_KERNEL_FM_PARTLOAD`
   - `al1Full && bl1Full`（NZ）→ `CONV_SMALL_KERNEL`
   - `al1Full && bl1Full`（NCHW weight）→ `CONV_SMALL_KERNEL`，额外要求 M 模式、
     `nodeType=="Conv2DV2"`、NORMAL_CONV、dtype 一致、`singleCoreBatch==1`、`nL0==nBL1`

上游算法侧本来就会产出「FM 全载 + weight 不全载」：`ConvTilingAlgorithmMmode::SetL1TilingRes()`
（`common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_Mmode.cpp:733`）在 `FULL_LOAD_AL1`
模式下令 `mAL1` 取满、`kBL1/nBL1` 取区间值；`FULL_LOAD_BL1`/`ALL_FULL_LOAD` 才取满
`kBL1/nBL1`。`NONE_FULL_LOAD` 模式下两者都可切分。因此新增能力不需要改 tiling 算法，
只需放宽 `GetSmallKernelVal()` 的 `bl1Fullload` 前置条件，并在 kernel 侧补齐分块重载。

tilingkey 侧（复核后的关键结论）：

- **NZ 权重**：`CONV2D_SCALAR_OPT_SEL`（`common/op_kernel/arch35/conv_tilingkey.h:89-95`）在普通
  schedule 的每个 SEL 中已展开 `SmallKernel ∈ {0,1,2}`，但这些 SEL 对
  `FmapTiling/WeightTiling/L1PingPong/L0PingPong/OutputOrder/IterOrder` 的约束是固定的，
  新判定产生的组合（例如 `FULLLOAD_AL1 + OTHER + IterOrder=MITER_FIRST`）并不一定存在。
- **非 NZ 权重**：`CONV2D_SMALL_KERNEL_NCHW_SEL()`（`op_kernel/arch35/conv2d_v2_tilingkey.h:65-83`）
  把 `FmapTiling=FULLLOAD_AL1 / WeightTiling=FULLLOAD_BL1 / OutputOrder=M_MODE / SmallKernel=CONV_SMALL_KERNEL`
  写死，weight 部分载的组合完全没有实例。

结论：需要新增一组专用的 SEL，并把该路径下**内核不使用的 key 维度固定**，避免 key 空间膨胀。

## 3. 方案总览

1. tiling 侧给 SmallKernel 新增独立 tilingkey 值 `CONV_SMALL_KERNEL_WEIGHT_PARTLOAD(3)`，
   **优先决策**（先于 FmPartload / 全载 SmallKernel 判定），只对 NZ 权重 + dav-35 family 返回。
2. tilingkey 侧新增专用 SEL（仅 `__DAV_35_FAMILY__` + FRACTAL_Z 构建注册该值），
   `SetTilingKey()` 对该 key 固定内核不消费的维度，key 空间仅 8 个组合。
3. kernel 侧新写 weight partload 专用模板 `Conv2dSmallKernelWeightPartload`，从 `conv2dv2`/
   `extend_conv2d` 入口按 tilingkey 编译期分派；fmap 载入策略做成模板参数 `WpFmLoadMode`
   （FULL/SPLIT/FULL_TO_SPLIT，命名与 part_load_weight 设计一致），与 weight partload 特性交叉，
   一个模板覆盖原三个类的场景。
4. weight 块按 `(K 块, N tile)` 重载并双缓冲预取（尊重 tiling 预留的 BL1 ping-pong）；
   FM 在 SPLIT/FULL_TO_SPLIT 下双缓冲预取，形成 GM→L1 与 MMAD 的双流水。

覆盖范围：

| 维度 | 范围 |
|---|---|
| weight 切分方向 | K 方向（`kBL1 < 全 K`）与 N 方向（`nBL1 < singleCoreN`）同时支持 |
| 架构 | 仅 `__DAV_35_FAMILY__`（host 侧 gate：`DAV_3510 / DAV_5102`） |
| weight 格式 | 仅 NZ（`FRACTAL_Z`）：块加载只实现 `[k1][n1][n0][k0]` 布局；C04 被 `IsSmallKernelBlocked` 拦截 |
| fmap 策略交叉 | `WpFmLoadMode::FULL`（全载，对应原 `Conv2dSmallKernel`）<br>`WpFmLoadMode::SPLIT`（按 kAL1 分块，对应原 `FmPartload`）<br>`WpFmLoadMode::FULL_TO_SPLIT`（全载改切分，对应原 `Parallelism`） |
| 卷积类型 | `NORMAL_CONV`（单次 group 迭代）+ **opt group（OPT，含 enlarge 尾块）**——3510 上所有 group 卷积都以 OPT fweight 形式到达，ORI group 不支持；group 一律走 M 模式 group 轴循环，HW 模式仅 `NORMAL_CONV`（沿用 groups==1 约定） |
| dtype | 同 dtype（fp16/bf16/fp32/int8）或 **A16W8（fp16×int8，支持多 batch）**——上游 `80f6f02f6` 已删除 `IsSmallKernelBlocked` 的 A16W8 单 batch 限制，`weightPartloadOk` 不含 batch 条件，batch 由 kernel 的顺序 batch 循环处理 |
| 多 batch | 支持，FM 按 batch 顺序处理 |

### A16W8 的 k0 不一致处理

tiling 的 `cubeInfo.k0` 取自 **weight dtype**（int8 → 32），因此 `kAL1/kBL1/kL0` 恒为 32 的倍数，
而 kernel 侧 `GK0=32`、`GK0Fmap=16`。处理方式与 `Conv2dSmallKernel::MmadAccumulateTile` 一致：

- K 循环以 fmap 侧的 `kTotalFmap_`（16 对齐）驱动；
- 尾部 kL0 块：A 侧用 `kTotalFmap_ % kL0`（fmap 对齐），B 侧 `AlignB(…, GK0)` 向上补齐到 32；
- weight 块拷贝按 `CeilDiv(curK, GK0)` 向上取整，天然覆盖 int8 NZ 的 32 对齐 padding
  （如 ci=48 时 weight 实际占 K[0,64)，K 循环到 48 即可覆盖全部有效块）。

## 4. tiling 侧改动

### 4.1 `GetSmallKernelVal()`：优先决策新场景

判定顺序（weight partload 放最前，因为它与 FM 全/分块无关，两个旧 key 只覆盖 weight 全载）：

```cpp
// 1) 最高优先级：weight 不全载（kBL1 < 全 K 且/或 nBL1 < singleCoreN）
if (weightPartloadOk) {
    smallKernelAl1Full_ = al1Fullload;      // 供 SetTilingKey pin FmapTiling
    return CONV_SMALL_KERNEL_WEIGHT_PARTLOAD;
}
// 2) 原 FmPartload（!al1Full && bl1Full && dtypeFmPartloadOk && NZ）
// 3) 原 SMALL_KERNEL（al1Full && bl1Full）
```

`weightPartloadOk` 的组成（全部满足）：

- `!weightFull`（`kBL1 < weightKSize` 或 `nBL1 < singleCoreNSize`）
- `npuArch == DAV_3510 || DAV_5102`（与 kernel 侧 `__DAV_35_FAMILY__` 对应）
- `IsWeightNZFormat(descInfo_.weightFormat)`（仅 FRACTAL_Z）
- group 类型：`NORMAL_CONV`，或 **M 模式下的 OPT group**（3510 上所有 group 卷积都以 OPT fweight
  到达，ORI 不支持；kernel 的 group 轴循环仅实现于 M 模式，HW 模式沿用基类「groups==1」约定）；
  OPT_SIMPLIFIED 因其要求 weight 全载被自然排除
- dtype 对：`fMapDtype == weightDtype` **或 A16W8（fp16 × int8）**
- `kL0 > 0 && kL0 <= min(kAL1, kBL1) && min(kAL1, kBL1) % kL0 == 0 && kBL1 % kL0 == 0`
  （L0 切分不跨 weight 块 / FM 块边界）
- 有 bias / 向量 scale / relu 时 `biasFullLoadFlag == 1`、`fixpParamsFullLoadFlag == 1`
  （新类沿用整通道加载，不做 scale 分块）
- `khUb == 0 || kwUb == 0`（排除 fmap DMA 模式；专用 SEL 固定 `FmapCopyMode = LOAD3D`）

A16W8 多 batch：上游 `80f6f02f6` 已删除 `IsSmallKernelBlocked` 中的
`singleCoreBatch > 1 && fp16×int8` 拦截，本 gate（`dtypePairOk`）不含 batch 条件，
多 batch A16W8 直接进入 weight partload key；kernel 侧 batch 顺序处理，
A16W8 特有逻辑（`fixShiftVal` Mmad、K 尾块 16/32 对齐、DEQF16/REQ8 copyout）均在
继承的共享代码/`RunKRange` 中，与本模板的 batch 循环正交。已由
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

专用 SEL（仅 `__DAV_35_FAMILY__` 且 `FORMAT_FILTER == FRACTAL_Z/C04` 时非空，否则空宏，
非 NZ / 非 35 构建零开销）：

```cpp
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
    FmapTiling   : {FULLLOAD_AL1, ONLY_M_FULLLOAD_AL1_AL0, OTHER}   // 按 tiling 决策自然流转
    WeightTiling : {ONLY_N_FULLLOAD_BL1_BL0, OTHER}
    L1PingPong   : {ALL_CLOSE, AL1_OPEN, BL1_OPEN, ALL_OPEN}         // 按 tiling 决策自然流转
    L0PingPong   : {ALL_CLOSE, AL0_OPEN, BL0_OPEN, ALL_OPEN}
    OutputOrder  : {HW_MODE, M_MODE}
    IterOrder    : {MITER_FIRST, NITER_FIRST}
    GroupType    : {NORMAL_CONV, OPT_GROUP_CONV}   // 3510 上 group 卷积均为 OPT，无 ORI
    EnableSmallChannel/WeightUbTrans/FmapCopyMode(LOAD3D)/InnerBatch(SINGLE)/DisContinuous : {CLOSE}
    BatchOne/NoPad/SmallWeight : {0}
    SmallKernel   : {CONV_SMALL_KERNEL_WEIGHT_PARTLOAD}
    IsASWT        : {CONV_ASWT_DISABLE}
```

共 `FmapTiling(3) × WeightTiling(2) × L1PP(4) × L0PP(4) × OutputOrder(2) × GroupType(2)`
= 384 个 key 实例（upstream `fe954de05` 已把 IterOrder/DisContinuous 移出 key，改运行时读取；
FmapTiling/WeightTiling/L1PP/L0PP 均为 tiling 决策自然值，不 pin）。

### 4.2 `SetTilingKey()`：pin 未消费维度

新 kernel 自管 L1 双缓冲与循环编排，不消费下列 key 维度；在
`ReSetTilingKeyPara()`（会把 `weightTiling==ONLY_N` 回落成 `OTHER`、并可能改写
`fmpTiling`）**之后**统一 pin，保证 key 一定落在专用 SEL：

```cpp
if (tilingKeyPara_.smallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
    tilingKeyPara_.fmpTiling    = smallKernelAl1Full_ ? CONV_FMAP_TILING_FULLLOAD_AL1 : CONV_FMAP_TILING_OTHER;
    tilingKeyPara_.weightTiling = CONV_WEIGHT_TILING_OTHER;
    tilingKeyPara_.l1PingPong   = CONV_L1_PINGPONG_ALL_CLOSE;
    tilingKeyPara_.l0PingPong   = CONV_L0_PINGPONG_ALL_CLOSE;
    tilingKeyPara_.batchOne     = CONV_MULTI_BATCH;       // 0
    tilingKeyPara_.noPad        = CONV_HAS_PAD;           // 0
    tilingKeyPara_.smallWeight  = CONV_NOT_SMALL_WEIGHT;  // 0
    tilingKeyPara_.isAswt       = CONV_ASWT_DISABLE;      // ASWT 与 small kernel 互斥
}
```

| pin 维度 | 值 | kernel 内的实际语义 |
|---|---|---|
| `FmapTiling` | **不 pin**（自然值：FULLLOAD_AL1 / ONLY_M / OTHER） | kernel 不消费；dispatch 按 tiling 数据运行期判定 FmMode |
| `WeightTiling` | **不 pin**（自然值：ONLY_N / OTHER） | 不消费；仅 clamp `ReSetTilingKeyPara` group-conv 场景写入的 `FULLLOAD_BL1`（SEL 未含） |
| `L1PingPong` | **不 pin**（自然值 0-3） | weight/FM 双缓冲由 `pBufferFlag` 位推导，不读 key |
| `L0PingPong` | **不 pin**（自然值 0-3） | L0A/L0B 乒乓由 `l0Pingpong_` 计数器管理 |
| `BatchOne` / `NoPad` / `SmallWeight` | `0` | 不消费 |
| `IsASWT` | `DISABLE` | `CalcASWTStrategy()` 本就要求 `GetSmallKernelVal()==NOT_SMALL`，二者互斥 |

自由维度为 `FmapTiling(3) × WeightTiling(2) × L1PP(4) × L0PP(4) × OutputOrder(2) × GroupType(2)`。

### 4.3 tiling 字段消费映射（kernel 侧）

| tiling 字段 | kernel 内用途 |
|---|---|
| `kBL1` | weight K 块长：`k1Blk_ = kBL1/GK0`、`kBlkCnt_ = CeilDiv(fullK, kBL1)`；SPLIT 模式粒度输入 `min(kAL1, kBL1)` |
| `nBL1` | weight N 块长：`nBlk_`、`nBlkCnt_ = CeilDiv(actualCo_, nBL1)`、`nTileStep_ = min(nL0, nBL1)` |
| `kL0` | kl0 段长（run 内 K 细分；gate 保证整除 kBL1/kStep） |
| `nL0` | N tile 长上限（`nTileStep_`） |
| `kAL1` | SPLIT 粒度输入；dispatch 侧 FmMode 判定（`kAL1 < fullK` → SPLIT） |
| `pBufferFlag` bit4 | tiling 预留的 BL1 ping-pong → `wtBufCnt_`（1 或 2） |
| `singleCoreCi`、`kh*kw` | K 总量：`kTotalFmap_ = AlignB(singleCoreCi, GK0Fmap)*khkw`、`kTotal_ = AlignB(singleCoreCi, GK0)*khkw` |
| `groups / groupDim / groupOpt / enlarge` | group 轴分解（继承 `ComputeGroupIterParams`）：`singleGroupIter_`、`groupBlockStride_`、`groupCinStep_/groupCoutStep_`（NORMAL 时 = cin/cout） |
| `cout` | GM 权重行宽 `n1Total_ = AlignB(groupCoutStep_, GN0)/GN0`（按组/按 fweight，Process 每组重设） |
| `singleCoreCo` | `n1Start = (nIdx_*singleCoreCo + nOff)/GN0` 的核 N 分片基准 |
| `cin`（`singleCoreCi`） | `CalcFmChunk` 的 FM 分块通道数（FM 侧，继承） |
| bias / quant / relu 系数 | 整通道加载到 L1（gate 要求 `biasFullLoadFlag`/`fixpParamsFullLoadFlag`） |

## 5. kernel 侧改动

### 5.1 新模板 `Conv2dSmallKernelWeightPartload`

`op_kernel/arch35/conv2d_small_kernel_weight_partload.h` 整体用 `#if defined(__DAV_35_FAMILY__)`
包裹（非 35 family 该头为空）。继承 `Conv2dSmallKernelParallelism<..., ConvFormat::FRACTAL_Z,
IsHwMode>`，复用其 `InitCommon / CalcChunkFmap(W) / LoadFmapL1Chunk / SetupLoad3DForChunk /
SetFmapGmBatch / InitMmadParams / LoadBiasScaleL1 / LoadBiasToBT / DoLoadAL0 / CopyOutResult`：

```cpp
enum class WpFmLoadMode : uint8_t { FULL, SPLIT, FULL_TO_SPLIT };

template <typename FmapType, typename weightType, typename biasType, typename out0Type,
          typename out1Type = half, bool isNHWCin = false, bool isNHWCout = false,
          bool IsHwMode = false, WpFmLoadMode FmMode = WpFmLoadMode::FULL>
class Conv2dSmallKernelWeightPartload
    : public Conv2dSmallKernelParallelism<..., ConvFormat::FRACTAL_Z, IsHwMode> { ... };
```

`WpFmLoadMode` 与既有三个类的 fmap 策略一一对应：

| FmMode | 语义 | 对应原类 | FM L1 缓冲 |
|---|---|---|---|
| `FULL` | kAL1 覆盖全 K，每个空间块加载一次 | `Conv2dSmallKernel` | 1 份 |
| `SPLIT` | kAL1 < 全 K，按 `min(kAL1, kBL1)` 分块 | `Conv2dSmallKernelFmPartload` | 2 份 ping-pong |
| `FULL_TO_SPLIT` | 名义全载，主动对半切 Cin | `Conv2dSmallKernelParallelism` | 2 份 ping-pong |

`conv2dv2` 入口分派（`__DAV_35_FAMILY__` + `if constexpr (SmallKernel ==
CONV_SMALL_KERNEL_WEIGHT_PARTLOAD)` + `if constexpr (weightFormat == FRACTAL_Z)`），
运行期按 tiling 数据选 FmMode（与 `Init()` 的粒度计算保持一致）：

- `kAL1 < fullK(fmap 口径)` → `SPLIT`；
- 名义全载且 M 模式且 `cinFullFmap` 足够对半（1x1 时 `>= 4*GK0Fmap`，否则 `>= 2*GK0Fmap`）→
  `FULL_TO_SPLIT`（半量按 fmap 口径向下对齐，保证 `2*kStep_` 不超 tiling 全载预留）；
- 否则 `FULL`。

为此 `Conv2dSmallKernelParallelism` 增加了 `ConvFormat WeightFmt = ConvFormat::FRACTAL_Z`
模板参数并透传基类（默认值不变，既有调用行为不变）。

### 5.2 `Init()`：粒度计算、缓冲数与 L1 布局

入口守卫（不满足直接 `coreActive_=false`，不产出错误结果）：
`fullK/kernelHxW/kBL1/nBL1/nL0/kL0 != 0`；SPLIT/FULL_TO_SPLIT 粒度非 0 且
`kStep_ < fullK`（SPLIT 半量 `*kernelHxW < fullK`）；`k1Blk_/kBlkCnt_/nTileStep_ != 0`。

粒度计算（三种 FmMode 的 FM 块覆盖长度 `kStep_` 与通道数 `cinL1_`）：

```cpp
// FULL：kAL1 覆盖全 K，FM 单缓冲整块驻留
kStep_  = fullK;                                        // fullK = kTotalFmap_
cinL1_  = AlignB(singleCoreCi, GK0Fmap);                // FM 整窗口通道数

// SPLIT：tiling 自身分块（kAL1 < fullK），块长取 weight 块/FM 块的较小者，
//        对齐 GK0Fmap 后回乘（对齐造成的增量 <= GK0Fmap-1，不影响 gate 的 kL0 整除）
kStepRaw = min(kAL1, kBL1);
cinL1_    = AlignB(kStepRaw / kernelHxW, GK0Fmap);
kStep_    = cinL1_ * kernelHxW;

// FULL_TO_SPLIT：名义全载（kAL1 >= fullK），主动对半切分；半量按 fmap 口径向下对齐，
//        保证 2*kStep_ <= fullK 不超 tiling 的全载预留
cinFullFmap = AlignB(singleCoreCi, GK0Fmap);
halfCin     = cinFullFmap / 2 / GK0Fmap * GK0Fmap;       // floor 对齐
cinL1_      = halfCin;
kStep_      = cinL1_ * kernelHxW;
```

weight 块粒度（与 FmMode 无关）：

```cpp
k1Blk_     = kBL1 / GK0;                       // 单块 k1 行数（kBL1 恒为 GK0 倍数）
kBlkCnt_   = CeilDiv(fullK, kBL1);              // K 块数
nBlk_      = nBL1;                              // N 块长（元素）
nBlkCnt_   = CeilDiv(actualCo_, nBl1);          // N 块数（actualCo_ 为尾核实际 N）
nTileStep_ = min(nL0, nBlk_);                   // 单次 Mmad 的 N（N 尾块只搬实际通道）
n1Tile_    = AlignB(nTileStep_, GN0) / GN0;
```

缓冲数与 L1 布局（`SetupLayout()`）：

```text
[FM buf × fmBufCnt_][weight buf × wtBufCnt_][bias][scale0][reluW0][scale1][reluW1]
fmBufCnt_  = FULL ? 1 : 2                         // SPLIT/FULL_TO_SPLIT 双缓冲
wtBufCnt_  = (pBufferFlag >> 4) & 1 ? 2 : 1        // 尊重 tiling 的 BL1 ping-pong 预留
FM 单缓冲大小 = FULL: 本空间块整窗口（curHi×curWi×cinL1_）
              | SPLIT/FULL_TO_SPLIT: maxHiL1×orgWin_×cinL1_（一个 chunk 窗口）
weight 单缓冲  = bl1ElemCount_ = k1Blk_ × n1Tile_ × GN0 × GK0（按最大 N tile 预留）
bias/scale 偏移在 weight 区后逐项 32B 对齐排布（沿用基类公式）
```

布局超 `TOTAL_L1_SIZE` 时的降级链：`wtBufCnt_ 2→1`（放弃 weight 预取）重算一次；
仍超则 `coreActive_=false`。FM 双缓冲不降级（`2*kStep_` 由粒度公式保证不超预留）。

### 5.3 循环结构与双缓冲状态机

```text
for batch:
  if (HW 模式):  groups==1 —— filterGm_ 基址=n1Total_=AlignB(cout)/16、curGroupCoutOff_=0
  else (M 模式):
    for groupIter in [0, singleGroupIter_):        # NORMAL:1 次；ORI:每次 1 个原始 group；
                                                   # OPT:每次 1 个打包 fweight（enlarge 尾块由
                                                   # CalcActualCoForGroupIter 处理）
        curActualCo = CalcActualCoForGroupIter(groupIter); 跳过 INVALID
        curGroupCoutOff_ = (groupIdx_*groupBlockStride_ + groupIter) * groupCoutStep_
        SetFmapGmBatch(x, batch, groupChanOff)      # groupChanOff = … * groupCinStep_
        filterGm_ = filter + (…)*k1Total_*n1PerGroup*GN0*GK0;  n1Total_ = n1PerGroup
        needLoadBias = true                         # 每组重载 bias/scale/relu
        for 空间块 mOff step hoL0_:
            …（下述 tile 循环）
        Set<MTE1_MTE2>(EVT_GROUP_BIAS_DONE)         # 组末释放 bias L1（MTE1 读全完成后再点火）
  for 空间块（HW 模式 hoOff × woOff 直接执行）:
      CalcChunkFmap / CalcChunkFmapW 得到本块 FM 窗口（curHi/hiLoadOff/curWi/wiLoadOff/…）
      if (FULL)  LoadFmChunk(0)：异步发整块 FM 装载（Set<MTE2_MTE1>(id2)，置 pending）
      else       fmChunkLoaded_[0/1] = INVALID（空间块切换，FM 缓存失效）
      for nBlk in [0, nBlkCnt_):
        for nTile in [0, curNBlk) step nTileStep_:
            cl0 / MmadParams(curMAlign, n1Tile*GN0)
            if (needLoadBias) LoadBiasScaleL1 + Set/Wait<MTE2_FIX>(0)     // 仅首个 tile
            wBlkLoaded_[0/1] = INVALID                                     // N tile 切换，weight 缓存失效
            for kBlk in [0, kBlkCnt_):
                wbuf = kBlk % wtBufCnt_
                if (wBlkLoaded_[wbuf] != kBlk):                            // 未命中：装载
                    Wait<MTE1_MTE2>(WEv(wbuf));  LoadWeightBlock(kBlk, wbuf)
                    Set<MTE2_MTE1>(WEv(wbuf));   wBlkLoaded_[wbuf]=kBlk; wPending_[wbuf]=true
                if (wtBufCnt_==2 && kBlk+1<kBlkCnt_ && wBlkLoaded_[(kBlk+1)&1]!=kBlk+1):
                    Wait<MTE1_MTE2>(WEv((kBlk+1)&1));  LoadWeightBlock(kBlk+1, (kBlk+1)&1)
                    Set<MTE2_MTE1>(WEv((kBlk+1)&1));   …                   // 预取下一 weight 块
                while (kCur < kEnd):                                       // K run = 块 ∩ chunk
                    fmChunk = kCur / kStep_;  runEnd = min(kEnd, (fmChunk+1)*kStep_)
                    if (!FULL && fmChunkLoaded_[fbuf]!=fmChunk):           // 未命中：装载 + 预取下一 chunk
                        Wait<MTE1_MTE2>(FmEv(fbuf)); LoadFmChunk(fmChunk); …
                    if (fmPending_[fbuf]) { Wait<MTE2_MTE1>(FmEv(fbuf)); fmPending_[fbuf]=false; }  // 消费
                    if (wPending_[wbuf])  { Wait<MTE2_MTE1>(WEv(wbuf));  wPending_[wbuf]=false;  }
                    RunKRange(al1[fbuf], bl1[wbuf], …, relKOff, runEnd-kCur, …)
                    if (runEnd==chunkEnd) { Set<MTE1_MTE2>(FmEv(fbuf)); fmChunkLoaded_[fbuf]=INVALID; }
                    if (runEnd==kEnd)     { Set<MTE1_MTE2>(WEv(wbuf));  wBlkLoaded_[wbuf]=INVALID;  }
                    kCur = runEnd
            CopyOutResult(cl0, …)
```

双缓冲状态变量（每类缓冲两个，id 即缓冲下标）：

- `wBlkLoaded_[2] / fmChunkLoaded_[2]`：该 buffer 当前驻留的 weight 块号 / FM chunk 号，
  `WP_INVALID_IDX` 表示空闲或过期；
- `wPending_[2] / fmPending_[2]`：装载已发出（`Set<MTE2_MTE1>` 已做）但尚未被
  `Wait<MTE2_MTE1>` 消费过——保证每次装载的完成标志只被消费一次。

单个缓冲的生命周期（事件严格配对）：

```text
空闲 --Wait<MTE1_MTE2>--> 装载(DataCopy/L1搬运) --Set<MTE2_MTE1>--> 已装载[pending]
已装载 --Wait<MTE2_MTE1>(首次消费)--> 计算中（RunKRange 的 Mmad 读 BL1/AL1）
计算中 --最后一个 kl0 的 Wait<MTE1_M> 确认 L0 装载完成后--> Set<MTE1_MTE2> --> 空闲
```

失效规则（防止错误复用）：

- weight：**每个 N tile 开始时整体失效**（weight 切片依赖 `(kBlk, nOff, curN)` + 组上下文，
  N tile / group 迭代变化即失效）；跨 kBlk 由 `wBlkLoaded_` 命中判断自然衔接；
- FM：**每个空间块开始时失效**（窗口变化）；SPLIT/FULL_TO_SPLIT 下同空间块内跨 N tile、
  跨 kBlk 复用（chunk 序号在 K 上单调，`fmChunkLoaded_` 命中即免搬）；
  FULL 模式 `fbuf` 恒 0，每个空间块装载一次、首个 tile 首个 run 消费。

释放时机（`Set<MTE1_MTE2>`）：`RunKRange` 返回后由调用方发出——此时该 run 最后一个
kl0 已 `Wait<MTE1_M>(ev)`（Mmad 已排队，A1/B1→A2/B2 的 MTE1 搬运已完成），覆写安全。
FM 在 `runEnd == chunkEnd`（chunk 用尽）、weight 在 `runEnd == kEnd`（块用尽）时释放。

`Process` 开头对每个用到的 flag `Set<MTE1_MTE2>`（初始空闲），结尾各 `Wait` 一次
（结束时所有缓冲均处于已释放态：初始 set + 末次 release set 各余一次计数）。
FULL 模式 FM 只用 id2 的装载方向（每空间块 1 set / 首 tile 1 wait），不占释放方向。

### 5.4 weight 分块搬运指令配置详解

weight 每次只搬「一个 K 块 × 当前 Mmad 的 N tile」的切片，两级搬运：

```text
GM --DataCopy(MTE2)--> BL1 --LoadData(LTE, MTE1)--> BL0/L0B --Mmad--> L0C
```

#### 5.4.1 GM 权重布局（FRACTAL_Z）与切片坐标

FRACTAL_Z 权重在 GM 上按 `[k1][n1][n0][k0]` 分形排布：

- `n0 = GN0 = 16`（Mmad 的 N 单元）；`k0 = GK0 = C0_SIZE / sizeof(weightType)`
  （fp16/bf16=16、int8=32、fp32=8）；
- 一个分形 tile（`(k1, n1)`）= `GN0 × GK0` 个元素 = **恒 512B**（`tileBytes`），
  即 16 个 32B 拷贝块——`GK0` 与 dtype 无关地满足 `GK0 × sizeof(T) = C0_SIZE/16`；
- 一个 k1「行」= `n1Total` 个连续 tile；`(k1, n1)` 的元素偏移 =
  `(k1 × n1Total + n1) × GN0 × GK0`。

`LoadWeightBlock()` 内的坐标计算（逐项与代码对应）：

```cpp
// 组上下文（Process 的 group 轴循环每组重设，镜像 Parallelism::ProcessMMode）：
n1PerGroup      = AlignB(groupCoutStep_, GN0) / GN0;  // 本组/fweight 权重块的 n1 行宽
                  //   NORMAL: groupCoutStep_ = cout；ORI: = cout/groups；OPT: = coutOpt
weightOneIterNz = k1Total_ * n1PerGroup * GN0 * GK0;  // 单个组/fweight 块的元素数
weightOffset    = (groupIdx_ * groupBlockStride_ + groupIter) * weightOneIterNz;
filterGm_       = filter + weightOffset;               // 组块基址（成员，按组重设）
n1Total_        = n1PerGroup;                          // 行宽随组更新（成员）

// 切片坐标（组块内）：
k1Start         = kOff / GK0;          // 本 K 块起始 k1 行号（kOff = kBlk*kBL1，恒 GK0 对齐）
n1Start         = (nIdx_ * singleCoreCo + nOff) / GN0; // 本 N tile 在组块内的 n1 起点
srcGmOff        = (k1Start * n1Total_ + n1Start) * GN0 * GK0;
```

NORMAL_CONV 时 `singleGroupIter_ == 1`、`groupIdx_ == 0`，`weightOffset` 恒 0，退化为无组寻址。

其中 `k1Total_ = CeilDiv(kTotal_, GK0)`（weight 口径的全 K 行数，
`kTotal_ = AlignB(singleCoreCi, GK0) * kh * kw`）；`nOff` 是 N tile 在核内的全局偏移
（`nBlkStart + nTileOff`，恒为 GN0 倍数，故 `n1Start` 恒整数）。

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
| `blockCount` | `k1Block = CeilDiv(curK, GK0)` | 中间块 = `k1Blk_`（整块）；尾块向上取整，**整行搬入含 padding**（A16W8 见 5.4.4） |
| `blockLen` | `n1Tile × 16`（32B 块） | 每行搬本 N tile 的 `n1Tile` 个连续分形；`n1Tile = AlignB(curN, GN0)/GN0`，N 尾块只搬实际通道 |
| `srcGap` | `(n1Total − n1Tile) × 16` | 行与行之间跳过本核 N 分片之外的 tile |
| `dstGap` | `0` | BL1 目标按 `[k1Block][n1Tile][GN0][GK0]` 连续紧凑排布 |

目标侧：`bl1` 取 `TPosition::B1` 上 `bl1OffBytes_ + wbuf × bl1BufBytes_` 处，
容量 `bl1ElemCount_ = k1Blk_ × n1Tile_ × GN0 × GK0`（按**最大** N tile 预留）；
单次实际搬入量 `k1Block × n1Tile ≤ k1Blk_ × n1Tile_` 恒成立（`curK ≤ kBL1`、
`curN ≤ nTileStep_`），不会越界。

与基类 `Conv2dSmallKernel::LoadWeightL1`（整块驻留版）的差异：

| | 基类（BL1 驻留整核全量 weight） | 本实现（BL1 只驻留单块单 tile 切片） |
|---|---|---|
| `blockCount` | `k1Total_`（全 K） | `k1Block`（单 K 块） |
| `blockLen` | `n1PerCore_ × 16`（整核 N） | `n1Tile × 16`（本 N tile） |
| `srcGap` | `(n1Total − n1PerCore_) × 16` | `(n1Total − n1Tile) × 16` |
| 调用频次 | 每次 group 迭代 1 次 | 每个 `(N tile, K 块)` 1 次（tile 内预取 +1） |

`nDim == 1` 且 `n1Tile == n1Total` 时 `srcGap = 0`，退化为一段连续拷贝。

#### 5.4.3 L1→L0B：`LoadData`（`Load2DBitModeParam`）

`DoLoadBL0Block()`（`RunKRange` 的 kl0 循环内每 `kL0` 段调用一次）：

```cpp
kStep = CeilDiv(curK, GK0);    // 本 kL0 段覆盖的 k1 行数
mStep = n1Tile;                // 装载 n1Tile 个 n1 分形
SetMStartPosition(0);           // N 索引在切片内从 0 起
SetKStartPosition(kOff / GK0); // 本段在 K 块内的 k1 行号（kOff = kl0Iter × kL0）
SetMStep(mStep);               // = n1Tile
SetKStep(kStep);
SetSrcStride(n1Tile);          // BL1 内 k1 行距 = 切片行宽（个分形）
SetDstStride(mStep);           // BL0 内行距（紧凑 [KStep][n1Tile] 布局）
SetIfTranspose(false);         // NZ 布局无需转置
```

与基类 `Conv2dSmallKernel::DoLoadBL0` 的差异**只有两个字段**，均源于
BL1 布局从 `[k1][整核 N]` 收窄为 `[k1][本 tile N]`：

| 字段 | 基类（BL1 驻留整核 N） | 本实现（BL1 只驻留本 N tile） |
|---|---|---|
| `MStartPosition` | `nOff / GN0`（核内绝对 n1 索引） | `0`（切片内相对索引） |
| `SrcStride` | `n1PerCore_`（整核行宽） | `n1Tile`（切片行宽） |

其余字段语义与基类完全一致：`KStartPosition` 同为本段 k1 行号
（`kOff = kl0Iter × kL0`；`kL0` 为 `k0` 倍数是 tiling 生成规则保证、且基类
`DoLoadBL0` 同样依赖的前提，`kOff / GK0` 恒整数）；
`KStep = CeilDiv(curK, GK0)` 对尾段向上取整（`curK = AlignB(curKAL0, GK0)`，见 5.4.4）。

fmap 侧 A1→A2 的 `DoLoadAL0`（`Load3DBitModeParam`）**完全继承不动**：
K 偏移传块内相对 `relKOff + kl0Iter × kL0`（FULL 模式即绝对偏移），通道宽度等由
`SetupLoad3DForChunk(…, AlignB(curCinOri, GK0Fmap))` 配置（`SetChannelSize` 等），
与 weight 切片互不干扰。

#### 5.4.4 A16W8 尾块对齐（fmap 16 / weight 32）

tiling 的 `k0` 取自 **weight dtype**（int8 → 32），fmap 侧 `GK0Fmap = 16`，
B 侧粒度是 A 侧 2 倍。K 循环由 `kTotalFmap_`（fmap 口径）驱动，B 侧三级全部向上取整到 32：

```cpp
// RunKRange：最后一个 run 的最后一段
curKAL0   = kTotalFmap_ % kL0;         // A 侧：fmap 对齐尾长（16 的倍数）
curKInner = AlignB(curKAL0, GK0);      // B 侧：向上补齐到 32
DoLoadAL0(al1, al0, relKOff + kOff, curKAL0);        // Load3D 读 16 对齐尾长
DoLoadBL0Block(bl0, bl1, kOff, curKInner, n1Tile);   // KStep = CeilDiv(对齐值, GK0)
Mmad(cl0, al0, bl0, /*k=*/curKAL0);                  // Mmad.k 用 fmap 口径
```

数值例（`ci=48, 1x1, fp16 fmap × int8 weight`）：
`kTotalFmap_ = 48`、`kTotal_ = 64`、`kBL1 = 32`（`k1Blk_ = 1`、`kBlkCnt_ = 2`）：

- 块 0：`kOff=0, curK=32` → `k1Block = 1`，GM 搬 k1 行 0（K[0,32)）；
- 块 1：`kOff=32, curK=16` → `k1Block = CeilDiv(16,32) = 1`，**仍整行搬入**
  （K[32,64)，其中 K[48,64) 是 int8 NZ 的 32 对齐 padding）；
- 块 1 的 kl0 段：`curKAL0 = 48 % 32 = 16`（A 侧 Load3D 只读 16 个 K），
  `curKInner = AlignB(16,32) = 32`（B 侧 `KStep=1` 整行装载、`KStartPosition=0`），
  `Mmad.k = 16`——padding 不参与累加，结果正确。

#### 5.4.5 完整数值 walkthrough（fp16×fp16, 3x3）

设 `cin=128, kh×kw=9, cout=256, nDim=1, kBL1=384, kAL1<fullK（SPLIT）, kL0=64,
nBL1=64, nL0=32`：

```text
量纲：
  GK0 = 16（fp16），tileBytes = 16×16×2 = 512B
  fullK = kTotalFmap_ = AlignB(128,16)×9 = 1152
  kBlkCnt_ = CeilDiv(1152,384) = 3；k1Blk_ = 384/16 = 24
  n1Total = AlignB(256,16)/16 = 16
  nTileStep_ = min(32,64) = 32；n1Tile_ = 2；nBlkCnt_ = CeilDiv(256,64) = 4
  bl1ElemCount_ = 24×2×16×16 = 12288 元素（24KB/块）

取 kBlk=1、N tile（nBlk=1, nTileOff=32，即核内第 2 个 N 块的第 2 个 tile）：
  kOff = 1×384 = 384；curK = 384；k1Start = 384/16 = 24；k1Block = CeilDiv(384,16) = 24
  nOff = 1×64 + 32 = 96；curN = 32；n1Tile = AlignB(32,16)/16 = 2
  n1Start = (0×256 + 96)/16 = 6
  srcGmOff = (24×16 + 6) × 256 = 390 × 256 = 99840（元素）
  blkLen = 2×512/32 = 32；srcGap = (16−2)×512/32 = 224
  → DataCopy：24 行，每行 32 个 32B（1KB），行间跳 224 个 32B（7KB）
  → BL1 布局：[24][2][16][16]，共 24KB

该 tile 的 kl0 段（kL0=64，每 kL0 段 4 个 k1 行，kStep=CeilDiv(64,16)=4）：
  kl0Iter=0: kOff=0 → KStartPosition=0, KStep=4, SrcStride=2, MStep=2
  kl0Iter=1..5: KStartPosition=4/8/…，其余同
  （384 是 64 的倍数，本块无尾段差异）
```

### 5.5 事件 id（全部 ≤ 7；不同 pipe 对的同 id 是独立 flag）

| id | pipe 对 | 用途 |
|---|---|---|
| 0/1 | `M_MTE1` | L0A/L0B ping-pong（继承） |
| 2/3 | `MTE2_MTE1` / `MTE1_MTE2` | FM buffer 0/1 装载完成 / 释放 |
| 4 | `MTE2_MTE1` / `MTE1_MTE2` | weight buffer 0 装载完成 / 释放 |
| 4 | `M_MTE1` | bias table 覆盖前等待上一个 Mmad（与上一行不同 pipe 对，互不冲突） |
| 5 | `MTE2_MTE1` | bias L1 装载（`EVT_BIAS_DONE`，继承） |
| 6 | `MTE2_MTE1` / `MTE1_MTE2` | weight buffer 1 装载完成 / 释放 |
| 7 | `MTE1_MTE2` | bias L1 所有权令牌（`EVT_GROUP_BIAS_DONE`，继承）：Process 开头 Set →
  每组 `LoadBiasScaleL1ForGroup` Wait（装载前）→ 组末 Set（该组全部 MTE1 bias 读完成后点火）→
  下一组 Wait … → 结尾 Wait 收尾；HW 模式不 reload、不使用该令牌 |

配平规则：每个用到的 flag 在 `Process` 开头 Set（初始空闲）、结尾 Wait 一次；
加载→`Set<MTE2_MTE1>`→首次消费 `Wait`→用尽→`Set<MTE1_MTE2>`→下次加载前 `Wait`，
结束时所有 buffer 均处于已释放状态。FULL 模式 FM 只用 id2 的装载方向
（每空间块 1 set、首 tile 1 wait），不占用释放方向。

### 5.6 分派

`conv2d_v2.cpp` 入口（`CONV2D_V2_ASWT_FULL_MN_DISPATCH()` 之后）：

```cpp
#if defined(__DAV_35_FAMILY__)
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
        if constexpr (weightFormat == ConvFormat::FRACTAL_Z) {
            // 运行期按 tiling 数据选 FmMode（与 Init 的粒度计算保持一致）：
            //   kAL1 < fullK(fmap 口径)                     -> SPLIT
            //   名义全载 + M 模式 + cinFullFmap 足够对半     -> FULL_TO_SPLIT
            //   否则                                        -> FULL
        }
    } else
#endif
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_FM_PARTLOAD) { ... }   // 原样
    else if constexpr (SmallKernel == CONV_SMALL_KERNEL) { ... }          // 原样（含 isParallelism）
```

非 NZ 构建不实例化 `SmallKernel=3` 的 key（专用 SEL 为空宏、host gate 不返回该值），
新模板零编译开销；legacy key 的分派代码**完全未改动**（回归零风险）。

## 6. 实现取舍

1. **weight 按 (K 块, N tile) 重载**：K 累加要求 K 在最内层，N tile 数 > 1 时同一 K 块会在
   每个 tile 重复搬运一次（K 方向切分的固有代价）；tile 内已做 `kBlk+1` 预取隐藏延迟。
2. **多 batch 逐 batch 处理 FM**：不做 batch 双缓冲。
3. **weight 双缓冲尊重 tiling 预留**：`pBufferFlag` 未预留 BL1 ping-pong 时退化为
   单缓冲 + 无预取（正确性优先）。
4. **group 只在 M 模式实现**：HW 模式沿用基类「groups==1」约定；C04 / weight UB / 非 35
   架构不放开。
5. **group 迭代串行**：group 轴在最外层，每组的 weight/FM 切片都重新装载；组的 FM 与 weight
   均无跨组复用（与 legacy `Parallelism` 的 per-group 重载一致）。

## 7. 本次落地改动

| 文件 | 改动 |
|---|---|
| `conv/common/op_kernel/arch35/conv_tilingkey.h` | 新增 `CONV_SMALL_KERNEL_WEIGHT_PARTLOAD 3`（共用 key 值定义） |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | `GetSmallKernelVal()` 顶部新增优先 gate（35 family / NZ / dtype 对含 A16W8 / kL0 整除 / bias-fixp 全载 / Load3D），返回新 key 值；`SetTilingKey()` 对新 key 固定未使用维度（含 `isAswt`） |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling.h` | `smallKernelAl1Full_` 成员（pin `FmapTiling` 用） |
| `op_kernel/arch35/conv2d_v2_tilingkey.h` | `SmallKernel` DECL 追加新值；新增 `__DAV_35_FAMILY__` + NZ 门控的专用 SEL（8 个 key） |
| `op_kernel/arch35/conv2d_small_kernel_parallelism.h` | 新增 `WeightFmt` 模板参数（默认 `FRACTAL_Z`，透传基类；既有调用行为不变） |
| `op_kernel/arch35/conv2d_small_kernel_fm_partload.h` | 适配 `WeightFmt` 参数 |
| `op_kernel/arch35/conv2d_small_kernel_weight_partload.h` | 新模板：`WpFmLoadMode{FULL,SPLIT,FULL_TO_SPLIT}` 特性交叉 + weight/FM 双缓冲流水，整体 `#if __DAV_35_FAMILY__` |
| `op_kernel/conv2d_v2.cpp` | 入口新增 `SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD` 编译期分派 + FmMode 运行期选择；legacy 分支恢复原样 |
| `docs/SmallKernelWeightPartload.md` | 本文档 |

## 8. 验证计划

1. 编译（设备侧 ccec）：`build.sh --opkernel --soc=ascend950 --ops=conv2d_v2`；
   注意 binary 预编列表当前只含 NCHW/HWCN 权重组合，FRACTAL_Z 走运行时 JIT，
   完整 ccec 验证需真机首跑或补充 binary 配置。
2. tiling UT：`tests/ut/op_tiling` 新增 weight 部分载用例（K 切：ci 大 co 小 1x1；
   N 切：co 大 ci 小 1x1；两者同时；FM 分块 + weight 分块；A16W8 `ci%32!=0` 尾块），
   校验 `GetSmallKernelVal` 返回 3 与 tilingkey 落在专用 SEL。
3. kernel UT：CPU-SIMT 的 `mad` 不支持 int8/bf16 混合，A16W8/int8 用例只能在设备侧跑。
4. ST：`tests/st/arch35/ttk_kernel_conv2dv2_st.csv` 增加用例，对比 base kernel 精度与耗时。

## 9. 验证结果（本环境）

- tiling TU：按构建系统真实参数对 `conv2d_v2_base_tiling_tilingkey.cpp` 做 `-fsyntax-only`，
  返回 0。
- kernel UT 通道（`build.sh -u --opkernel --ops=conv2d_v2 --soc=ascend950 --ut_mode=fast
  --noexec`）：`opkernel_conv2d_v2` 目标 0 error（UT 不定义 `__DAV_35_FAMILY__`，
  该路径只验证非 35 编译不受影响）。
- 新模板独立实例化矩阵（UT 参数 + `-D__DAV_35_FAMILY__ -DCANN_ASC_ENABLE_FIX_SHIFT`，
  仅实例化 `SmallKernel=3` 的 key：M/HW 模式 × `FmapTiling{FULLLOAD_AL1,OTHER}`，
  dispatch 内部 FULL/SPLIT/FULL_TO_SPLIT 三个 FmMode 变体全部编译）：

  | dtype/format/group 组合（FRACTAL_Z 权重，GroupType ∈ {NORMAL, ORI, OPT} × M/HW × FmapTiling 两值） | 结果 |
  |---|---|
  | fp16×fp16，NHWC / NCHW in/out | 0 error |
  | bf16×bf16，NHWC in/out | 0 error |
  | **A16W8（fp16×int8），NHWC in/out** | 0 error |
  | int8×int8，NHWC in/out | 0 error |
  | 全组合 × `GroupType={ORI(1), OPT(2)}`（group 轴循环代码随之实例化） | 0 error |

  同 TU 混入 legacy key（SK=0/1/2）时出现的报错（`mad` SIMT 不支持、
  `GetPhyAddr()` host 签名、`conv2d_v2_instr_base_impl.h` int8 转换）经逐一比对
  均来自既有代码路径，与本改动无关；仅保留 SK=3 实例化后全部归零。
- 设备侧 ccec 全量编译：本环境为共享机（全量 op build 超 2 小时未完成，conv2d_v2
  任务被终止，无错误输出）；**遗留项**——合入前在独立环境跑
  `build.sh --opkernel --soc=ascend950 --ops=conv2d_v2` 或真机 JIT 首跑确认。

## 10. 风险与对策

| 风险 | 对策 |
|---|---|
| key 组合无编译实例 | 专用 SEL（仅 35+NZ 注册新值）+ `SetTilingKey()` 固定未使用维度；tiling UT 差集校验 |
| `kAL1` 与 `kBL1` 粒度不整除导致 L0 跨块 | K run 取块交集；gate 保证 `kL0` 同时整除 `kAL1`/`kBL1` |
| A16W8 尾块 k0 不一致（fmap 16 / weight 32） | K 循环按 `kTotalFmap_` 驱动，weight 拷贝 `CeilDiv(…, GK0)` 补齐，镜像 `MmadAccumulateTile` 尾块逻辑；ST 覆盖 `ci%32!=0` 用例 |
| group 寻址错组 / enlarge 尾块越界 | 组基址/行宽/输出偏移全部由 `ComputeGroupIterParams` + `CalcActualCoForGroupIter` 派生（镜像 `Parallelism::ProcessMMode`，仅 OPT fweight 路径）；尾 fweight 的 N padding 由 `n1PerGroup`（coutOpt 对齐）覆盖；ST 覆盖 group=48/96（enlarge 尾）用例 |
| bias L1 跨组覆写竞争 | `EVT_GROUP_BIAS_DONE` 令牌环：组末在 MTE1 排空后 Set，下一组装载前 Wait；HW 模式不 reload 不使用 |
| bias 分块缺失 | gate 要求 `biasFullLoadFlag/fixpParamsFullLoadFlag`；保持整通道加载 |
| 多 tile 覆盖 BT 未同步 | 覆盖前 `M_MTE1`（id4）等待上一个 Mmad |
| 大 shape 下性能回退 | 与 base kernel 对比；必要时把 weight 块粒度对齐 `nBL1` 减少重复搬运 |
| 非 35 family 误选该 key | host gate（`DAV_3510/DAV_5102`）+ kernel SEL `__DAV_35_FAMILY__` 双重隔离 |
