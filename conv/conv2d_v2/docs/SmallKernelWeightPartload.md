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
3. kernel 侧新写 weight partload 专用模板 `Conv2dSmallKernelWeightPartload`，从 `conv2dv2`
   入口按 tilingkey 编译期分派；fmap 载入策略做成模板参数 `WpFmLoadMode`
   （FULL/CHUNK/SPLIT），与 weight partload 特性交叉，一个模板覆盖原三个类的场景。
4. weight 块按 `(K 块, N tile)` 重载并双缓冲预取（尊重 tiling 预留的 BL1 ping-pong）；
   FM 在 CHUNK/SPLIT 下双缓冲预取，形成 GM→L1 与 MMAD 的双流水。

覆盖范围：

| 维度 | 范围 |
|---|---|
| weight 切分方向 | K 方向（`kBL1 < 全 K`）与 N 方向（`nBL1 < singleCoreN`）同时支持 |
| 架构 | 仅 `__DAV_35_FAMILY__`（host 侧 gate：`DAV_3510 / DAV_5102`） |
| weight 格式 | 仅 NZ（`FRACTAL_Z`）：块加载只实现 `[k1][n1][n0][k0]` 布局；C04 被 `IsSmallKernelBlocked` 拦截 |
| fmap 策略交叉 | `WpFmLoadMode::FULL`（全载，对应原 `Conv2dSmallKernel`）<br>`WpFmLoadMode::CHUNK`（按 kAL1 分块，对应原 `FmPartload`）<br>`WpFmLoadMode::SPLIT`（全载改切分，对应原 `Parallelism`） |
| 卷积类型 | 仅 `NORMAL_CONV`（group conv 后续单独放宽） |
| dtype | 同 dtype（fp16/bf16/fp32/int8）或 A16W8（fp16×int8）；A16W8 多 batch 被 `IsSmallKernelBlocked` 拦截 |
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
- `flagInfo_.convGroupType == NORMAL_CONV`
- dtype 对：`fMapDtype == weightDtype` **或 A16W8（fp16 × int8）**
- `kL0 > 0 && kL0 <= min(kAL1, kBL1) && min(kAL1, kBL1) % kL0 == 0 && kBL1 % kL0 == 0`
  （L0 切分不跨 weight 块 / FM 块边界）
- 有 bias / 向量 scale / relu 时 `biasFullLoadFlag == 1`、`fixpParamsFullLoadFlag == 1`
  （新类沿用整通道加载，不做 scale 分块）
- `khUb == 0 || kwUb == 0`（排除 fmap DMA 模式；专用 SEL 固定 `FmapCopyMode = LOAD3D`）

A16W8 多 batch 由 `IsSmallKernelBlocked` 现有规则拦截，仅单 batch 进入。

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
    FmapTiling   : {FULLLOAD_AL1, OTHER}     // 表达 FM 是否全载
    WeightTiling : {OTHER}
    L1PingPong   : {ALL_CLOSE}
    L0PingPong   : {ALL_CLOSE}
    OutputOrder  : {HW_MODE, M_MODE}
    IterOrder    : {MITER_FIRST, NITER_FIRST}
    GroupType    : {NORMAL_CONV}
    EnableSmallChannel/WeightUbTrans/FmapCopyMode(LOAD3D)/InnerBatch(SINGLE)/DisContinuous : {CLOSE}
    BatchOne/NoPad/SmallWeight : {0}
    SmallKernel   : {CONV_SMALL_KERNEL_WEIGHT_PARTLOAD}
    IsASWT        : {CONV_ASWT_DISABLE}
```

共 2×2×2 = 8 个 key 实例。

### 4.2 `SetTilingKey()`

`ReSetTilingKeyPara()` 会把 `weightTiling==ONLY_N` 回落成 `OTHER`，且发生在 `smallKernel` 赋值之后，
因此在其后追加专用调整：

```cpp
if (tilingKeyPara_.smallKernel != CONV_NOT_SMALL_KERNEL && flagInfo_.smallKernelWeightPartload) {
    // 以下维度在 weight-partload kernel 内均不使用，固定取值以压缩 key 空间
    tilingKeyPara_.fmpTiling    = smallKernelAl1Full_ ? CONV_FMAP_TILING_FULLLOAD_AL1 : CONV_FMAP_TILING_OTHER;
    tilingKeyPara_.weightTiling = CONV_WEIGHT_TILING_OTHER;
    tilingKeyPara_.l1PingPong   = CONV_L1_PINGPONG_ALL_CLOSE;   // kernel 自带单缓冲
    tilingKeyPara_.l0PingPong   = CONV_L0_PINGPONG_ALL_CLOSE;
    tilingKeyPara_.batchOne     = CONV_MULTI_BATCH;              // 0
    tilingKeyPara_.noPad        = CONV_HAS_PAD;                  // 0
    tilingKeyPara_.smallWeight  = CONV_NOT_SMALL_WEIGHT;         // 0
}
```

这样 key 只保留 `FmapTiling(2) × OutputOrder(2) × IterOrder(2) × SmallKernel(2) = 16` 个组合。

## 5. kernel 侧改动

### 5.1 新模板 `Conv2dSmallKernelWeightPartload`

`op_kernel/arch35/conv2d_small_kernel_weight_partload.h` 整体用 `#if defined(__DAV_35_FAMILY__)`
包裹（非 35 family 该头为空）。继承 `Conv2dSmallKernelParallelism<..., ConvFormat::FRACTAL_Z,
IsHwMode>`，复用其 `InitCommon / CalcChunkFmap(W) / LoadFmapL1Chunk / SetupLoad3DForChunk /
SetFmapGmBatch / InitMmadParams / LoadBiasScaleL1 / LoadBiasToBT / DoLoadAL0 / CopyOutResult`：

```cpp
enum class WpFmLoadMode : uint8_t { FULL, CHUNK, SPLIT };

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
| `CHUNK` | kAL1 < 全 K，按 `min(kAL1, kBL1)` 分块 | `Conv2dSmallKernelFmPartload` | 2 份 ping-pong |
| `SPLIT` | 名义全载，主动对半切 Cin | `Conv2dSmallKernelParallelism` | 2 份 ping-pong |

`conv2dv2` 入口分派（`__DAV_35_FAMILY__` + `if constexpr (SmallKernel ==
CONV_SMALL_KERNEL_WEIGHT_PARTLOAD)` + `if constexpr (weightFormat == FRACTAL_Z)`），
运行期按 tiling 数据选 FmMode（与 `Init()` 的粒度计算保持一致）：

- `kAL1 < fullK(fmap 口径)` → `CHUNK`；
- 名义全载且 M 模式且 `cinFullFmap` 足够对半（1x1 时 `>= 4*GK0Fmap`，否则 `>= 2*GK0Fmap`）→
  `SPLIT`（半量按 fmap 口径向下对齐，保证 `2*kStep_` 不超 tiling 全载预留）；
- 否则 `FULL`。

为此 `Conv2dSmallKernelParallelism` 增加了 `ConvFormat WeightFmt = ConvFormat::FRACTAL_Z`
模板参数并透传基类（默认值不变，既有调用行为不变）。

### 5.2 粒度与双缓冲状态

```text
kBlkCnt_   = CeilDiv(kTotalFmap_, kBL1_)                     // weight K 块数
k1Blk_     = kBL1_ / GK0
kStep_     = FULL: kTotalFmap_                                // FM L1 块覆盖的 K 长度
           | CHUNK: min(kAL1, kBL1)（cinL1_ 向上对齐 GK0Fmap 后回乘）
           | SPLIT: (cinFullFmap/2 向下对齐 GK0Fmap) * kernelHxW
nBlk_      = tiling.nBL1                        // weight N 块（元素）
nTileStep_ = min(nL0, nBlk_)                    // 单次 Mmad 的 N
fmBufCnt_  = FULL ? 1 : 2
wtBufCnt_  = (pBufferFlag >> 4) & 1 ? 2 : 1    // tiling 预留的 BL1 ping-pong
```

K 循环的最小单元是 **weight K 块与 FM 块的交集**（`K run`）：

```text
kCur = kBlkStart
while (kCur < kBlkEnd) {
    fmChunk = kCur / kStep_;
    runEnd  = min(kBlkEnd, (fmChunk + 1) * kStep_);
    // 命中则跳过加载；未命中则 Wait 释放 → 异步加载 FM 块 → 置 pending
    // 预取本 tile K 范围内的下一个 FM chunk 到另一 buffer
    RunKRange(relKOff = kCur - fmChunk * kStep_, kLen = runEnd - kCur, ...);
    // run 末按需释放：runEnd==chunkEnd 释放 FM buffer，runEnd==kEnd 释放 weight buffer
    kCur = runEnd;
}
```

`kAL1/kBL1` 不要求互相整除（`kAL1<kBL1`、`kAL1>kBL1` 均由交集 run 覆盖）；
gate 保证 `kL0` 同时整除两者，L0 tile 不跨块。weight 块按 `(K 块, N tile)` 加载，
`n1Tile = AlignB(min(nL0, nBL1), GN0)/GN0`，尾块只搬实际通道数。

L1 布局：

```text
[FM buf × fmBufCnt_][weight buf × wtBufCnt_][bias][scale0][reluW0][scale1][reluW1]
```

- FM：CHUNK/SPLIT 双缓冲（各 `maxHiL1*orgWin_*cinL1_`），`2*kStep_` 不超 tiling 为
  `kAL1`（CHUNK）或全载窗口（SPLIT）预留的预算；FULL 单缓冲、每空间块重载，
  覆写安全性由 run 内 `Wait<MTE1_M>` 的顺序保证（不占 release flag）。
- weight：尊重 tiling 的 BL1 ping-pong 预留；若布局超 `TOTAL_L1_SIZE` 先降级单缓冲再失效。
- 命中缓存跨 `(N tile)` 不复用 weight（N 范围变化），跨空间块不复用 FM（窗口变化）；
  tile 内对 weight 块 `kBlk+1` 预取、run 内对下一 FM chunk 预取，GM→L1 与 MMAD 重叠。

### 5.3 循环结构

```text
for batch:
  for 空间块（M 模式 mOff；HW 模式 hoOff × woOff）:
      CalcChunkFmap / CalcChunkFmapW 得到本块窗口
      if (FULL) 异步加载整块 FM（首个 tile 的首个 run 消费）
      else     失效两个 FM buffer 的缓存状态
      for nBlk in [0, CeilDiv(actualCo_, nBL1)):
        for nTile in [0, curNBlk) step nTileStep:
            cl0 / MmadParams(curMAlign, AlignB(curN, GN0))
            if (needLoadBias) LoadBiasScaleL1 + MTE2_FIX 同步
            失效 weight 双缓冲缓存
            for kBlk in [0, kBlkCnt_):
                未命中则加载 weight 块 kBlk；双缓冲时预取 kBlk+1
                while (K run):
                    未命中则加载 FM chunk；预取下一 chunk
                    消费 pending（加载完成 → 可读）
                    RunKRange(...)          // 末次 kl0 后由调用方释放 buffer
            CopyOutResult(...)
```

### 5.4 事件 id（全部 ≤ 7；不同 pipe 对的同 id 是独立 flag）

| id | pipe 对 | 用途 |
|---|---|---|
| 0/1 | `M_MTE1` | L0A/L0B ping-pong（继承） |
| 2/3 | `MTE2_MTE1` / `MTE1_MTE2` | FM buffer 0/1 装载完成 / 释放 |
| 4 | `MTE2_MTE1` / `MTE1_MTE2` | weight buffer 0 装载完成 / 释放 |
| 4 | `M_MTE1` | bias table 覆盖前等待上一个 Mmad（与上一行不同 pipe 对，互不冲突） |
| 5 | `MTE2_MTE1` | bias L1 装载（`EVT_BIAS_DONE`，继承） |
| 6 | `MTE2_MTE1` / `MTE1_MTE2` | weight buffer 1 装载完成 / 释放 |
| 7 | `MTE1_MTE2` | bias L1 释放（`EVT_GROUP_BIAS_DONE`，继承） |

配平规则：每个用到的 flag 在 `Process` 开头 Set（初始空闲）、结尾 Wait 一次；
加载→`Set<MTE2_MTE1>`→首次消费 `Wait`→用尽→`Set<MTE1_MTE2>`→下次加载前 `Wait`，
结束时所有 buffer 均处于已释放状态。FULL 模式 FM 只用 id2 的装载方向
（每空间块 1 set、首 tile 1 wait），不占用释放方向。

### 5.5 分派

`conv2d_v2.cpp` 入口（`CONV2D_V2_ASWT_FULL_MN_DISPATCH()` 之后）：

```cpp
#if defined(__DAV_35_FAMILY__)
    if constexpr (SmallKernel == CONV_SMALL_KERNEL_WEIGHT_PARTLOAD) {
        if constexpr (weightFormat == ConvFormat::FRACTAL_Z) {
            // 运行期按 tiling 数据选 FmMode（与 Init 的粒度计算保持一致）：
            //   kAL1 < fullK(fmap 口径)                     -> CHUNK
            //   名义全载 + M 模式 + cinFullFmap 足够对半     -> SPLIT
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
4. **group conv / C04 / weight UB / 非 35 架构不放开**。

## 7. 本次落地改动

| 文件 | 改动 |
|---|---|
| `conv/common/op_kernel/arch35/conv_tilingkey.h` | 新增 `CONV_SMALL_KERNEL_WEIGHT_PARTLOAD 3`（共用 key 值定义） |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | `GetSmallKernelVal()` 顶部新增优先 gate（35 family / NZ / dtype 对含 A16W8 / kL0 整除 / bias-fixp 全载 / Load3D），返回新 key 值；`SetTilingKey()` 对新 key 固定未使用维度（含 `isAswt`） |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling.h` | `smallKernelAl1Full_` 成员（pin `FmapTiling` 用） |
| `op_kernel/arch35/conv2d_v2_tilingkey.h` | `SmallKernel` DECL 追加新值；新增 `__DAV_35_FAMILY__` + NZ 门控的专用 SEL（8 个 key） |
| `op_kernel/arch35/conv2d_small_kernel_parallelism.h` | 新增 `WeightFmt` 模板参数（默认 `FRACTAL_Z`，透传基类；既有调用行为不变） |
| `op_kernel/arch35/conv2d_small_kernel_fm_partload.h` | 适配 `WeightFmt` 参数 |
| `op_kernel/arch35/conv2d_small_kernel_weight_partload.h` | 新模板：`WpFmLoadMode{FULL,CHUNK,SPLIT}` 特性交叉 + weight/FM 双缓冲流水，整体 `#if __DAV_35_FAMILY__` |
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
  dispatch 内部 FULL/CHUNK/SPLIT 三个 FmMode 变体全部编译）：

  | dtype/format 组合（FRACTAL_Z 权重） | 结果 |
  |---|---|
  | fp16×fp16，NHWC in/out | 0 error |
  | fp16×fp16，NCHW in/out | 0 error |
  | bf16×bf16，NHWC in/out | 0 error |
  | **A16W8（fp16×int8），NHWC / NCHW in/out** | 0 error |
  | int8×int8，NHWC in/out | 0 error |

  同 TU 混入 legacy key（SK=0/1/2）时出现的报错（`mad` SIMT 不支持、
  `GetPhyAddr()` host 签名、`conv2d_v2_instr_base_impl.h` int8 转换）经逐一比对
  均来自既有代码路径，与本改动无关；仅保留 SK=3 实例化后全部归零。
- 设备侧 ccec 全量编译：本环境为共享机（全量 op build 超 2 小时未完成，conv2d_v2
  任务被终止，无错误输出）；**遗留项**——合入前在独立环境跑
  `build.sh --opkernel --soc=ascend950 --ops=conv2d_v2` 或真机 JIT 首跑确认。
