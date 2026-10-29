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

1. tiling 侧放宽判定，区分「weight 全载 / weight 不全载（K 切、N 切、两者）」，
   新增统一的 `Conv2dSmallKernelWeightPartload`。
2. tilingkey 侧新增专用 SEL，并在 `SetTilingKey()` 中对 weight 部分载的 SmallKernel
   固定未被内核使用的维度，保证 key 一定命中实例。
3. kernel 侧新增一个类，复用 `Conv2dSmallKernelParallelism` 的 FM 分块 / Load3D /
   Fixpipe 框架，把 weight 改为「块级重载」。

覆盖范围（首版）：

| 维度 | 范围 |
|---|---|
| weight 切分方向 | K 方向（`kBL1 < 全 K`）与 N 方向（`nBL1 < singleCoreN`）同时支持 |
| 三个场景 | FM 全载 + weight 不全载（原 `Conv2dSmallKernel`/`Parallelism` 场景）<br>FM 不全载 + weight 不全载（原 `FmPartload` 场景） |
| weight 格式 | `FRACTAL_Z`（含 NZ 全场景）、`NCHW`/`HWCN`（仅 M 模式） |
| 卷积类型 | 首版仅 `NORMAL_CONV`（group conv 后续单独放宽） |
| dtype | 首版要求 `fMapDtype == weightDtype`（fp16/bf16/fp32/int8；A16W8 暂不放开，避免 fmap/weight 的 k0 不一致） |
| 多 batch | 支持，FM 按 batch 顺序重载（无 batch 双缓冲） |

## 4. tiling 侧改动

### 4.1 `GetSmallKernelVal()`

在现有 flag 基础上增加：

```cpp
bool kBL1Full = (tilingData_.get_kBL1() == weightKSize);
bool nBL1Full = (tilingData_.get_nBL1() >= singleCoreNSize);
bool weightFull = kBL1Full && nBL1Full;
```

新增/放宽的分支（顺序：先保持原分支不变，再补新分支）：

```cpp
// FM 全载 + weight 不全载：原 Conv2dSmallKernel 场景
if (!weightFull && al1Fullload && weightPartloadOk) {
    return CONV_SMALL_KERNEL;
}
// FM 不全载 + weight 不全载：原 FmPartload 场景（保留 NZ + dtype 限制）
if (!weightFull && !al1Fullload && weightPartloadOk && dtypeFmPartloadOk &&
    IsWeightNZFormat(descInfo_.weightFormat)) {
    return CONV_SMALL_KERNEL_FM_PARTLOAD;
}
```

`weightPartloadOk` 的组成（全部满足）：

- `flagInfo_.convGroupType == ConvGroupType::NORMAL_CONV`
- `descInfo_.fMapDtype == descInfo_.weightDtype`
- `kL0 > 0 && kL0 <= min(kAL1, kBL1) && min(kAL1, kBL1) % kL0 == 0 && kBL1 % kL0 == 0`
  （保证 L0 切分不会跨越 weight 块 / FM 块边界）
- `kBL1 % k0 == 0`、`nBL1 % n0 == 0`
- 有 bias / 向量 scale / 向量 relu 时要求 `biasFullLoadFlag == 1`、`fixpParamsFullLoadFlag == 1`
  （新类沿用整通道加载，不做 scale 分块）
- `khUb == 0 || kwUb == 0`：排除 fmap DMA 模式（新 SEL 固定了 `FmapCopyMode = LOAD3D`）
- NCHW weight 时沿用原有限制：M 模式、`nodeType=="Conv2DV2"`、`singleCoreBatch == 1`，
  并把 `nL0 == nBL1` 放宽为 `nL0 <= nBL1`

同时记录两个成员供 `SetTilingKey()` 使用：

```cpp
bool smallKernelWeightPartload_ = false;  // 命中新路径
bool smallKernelAl1Full_ = false;         // 命中新路径时 FM 是否全载
```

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

### 4.3 tilingkey SEL

`op_kernel/arch35/conv2d_v2_tilingkey.h` 新增（对 NZ / 非 NZ 均生效）：

```cpp
#define CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
    FmapTiling   : {FULLLOAD_AL1, OTHER}
    WeightTiling : {OTHER}
    L1PingPong   : {ALL_CLOSE}
    L0PingPong   : {ALL_CLOSE}
    OutputOrder  : {HW_MODE, M_MODE}
    IterOrder    : {MITER_FIRST, NITER_FIRST}
    GroupType    : {NORMAL_CONV}
    EnableSmallChannel : {CLOSE}
    WeightUbTrans : {CLOSE}
    FmapCopyMode  : {LOAD3D_MODE}
    InnerBatch    : {SINGLE}
    DisContinuous : {CLOSE}
    BatchOne      : {CONV_MULTI_BATCH(=0)}
    NoPad         : {CONV_HAS_PAD(=0)}
    SmallWeight   : {CONV_NOT_SMALL_WEIGHT(=0)}
    SmallKernel   : {CONV_SMALL_KERNEL, CONV_SMALL_KERNEL_FM_PARTLOAD}
```

并加入 `ASCENDC_TPL_SEL(...)`（`conv2d_v2_tilingkey.h:395` 附近）。

## 5. kernel 侧改动

### 5.1 新类 `Conv2dSmallKernelWeightPartload`

新增 `op_kernel/arch35/conv2d_small_kernel_weight_partload.h`，
继承 `Conv2dSmallKernelParallelism<..., WeightFmt, IsHwMode>`。

为此先给 `Conv2dSmallKernelParallelism` 增加一个模板参数：

```cpp
template <typename FmapType, typename weightType, typename biasType, typename out0Type, typename out1Type = half,
          bool isNHWCin = false, bool isNHWCout = false, ConvFormat WeightFmt = ConvFormat::FRACTAL_Z,
          bool IsHwMode = false>
class Conv2dSmallKernelParallelism
    : public Conv2dSmallKernel<..., WeightFmt, IsHwMode> { ... };
```

已有调用（`conv2d_v2.cpp`、`conv2d_small_kernel_fm_partload.h`）不传该参数，默认 `FRACTAL_Z`，行为不变。

复用的父类能力：`InitCommon`、`CalcChunkFmap`、`CalcChunkFmapW`、`LoadFmapL1Chunk`、
`SetupLoad3DForChunk`、`SetFmapGmBatch`、`InitMmadParams`、`LoadBiasScaleL1`、`LoadBiasToBT`、
`DoLoadAL0`、`CopyOutResult`。

新增/覆写：

- `Init()`：自行计算粒度与 L1 布局（不复用 `Parallelism::Init` 的 cin 启发式）。
- `Process()`：M / HW 空间块循环 → N 块 → N tile → K 块 → K run → `kL0` → Fixpipe。
- `LoadWeightBlock()`：按 `(kBlk, N tile)` 从 GM 加载 `FRACTAL_Z` 或 `NCHW` 权重块。
- `DoLoadBL0Block()`：`srcStride = n1Tile`、`MStartPosition = 0`、`KStartPosition = 块内偏移`。
- `RunKRange()`：块内 `kL0` 累加、bias 装载、`unitFlag` 收尾。

### 5.2 粒度与会话状态

```text
kBlkCnt_   = CeilDiv(kTotalFmap_, kBL1_)        // weight K 块数
k1Blk_     = kBL1_ / GK0
kStep_     = fmFull_ ? kTotalFmap_ : min(kAL1_, kBL1_)   // FM L1 块覆盖的 K 长度
cinL1_     = fmFull_ ? AlignB(singleCoreCi, GK0Fmap) : kStep_ / kernelHxW
nBlk_      = tiling.nBL1                        // weight N 块（元素）
nTileStep_ = min(nL0, nBlk_)                    // 单次 Mmad 的 N
```

K 循环的最小单元是 **weight K 块与 FM 块的交集**（`K run`）：

```text
kCur = kBlkStart
while (kCur < kBlkEnd) {
    fmChunk = kCur / kStep_;
    runEnd  = min(kBlkEnd, (fmChunk + 1) * kStep_);
    // fmChunk 变化时同步加载 FM 块（fmFull_ 时只在空间块开始时加载一次）
    RunKRange(relKOff = kCur - fmChunk * kStep_, kLen = runEnd - kCur, ...);
    kCur = runEnd;
}
```

这样同时覆盖 `kAL1 == kBL1`、`kAL1 < kBL1`（一个 FM 块服务多个 weight 块 / 一个 weight 块跨多个 FM 块）、
`kAL1 > kBL1` 三种关系，不要求两者互相整除。

L1 布局（首版单缓冲，无 ping-pong）：

```text
[FM 块 1 份][weight 块 1 份][bias][scale0][reluW0][scale1][reluW1]
```

`al1BufCnt_` 固定 1、weight 缓冲按**单个 N tile** 计算：
`bl1ElemCount_ = k1Blk_ * n1TileMax * GN0 * GK0`，其中
`n1TileMax = AlignB(min(nL0, nBL1), GN0) / GN0`。
即 weight 块不是按整个 `nBL1` 预留，而是按本次 Mmad 的 N tile 预留，
N 尾块(tile)只搬实际通道数。布局末尾若超过 `TOTAL_L1_SIZE` 视为 tiling 失效
（tiling 侧已按 `kAL1/kBL1` 预留，正常不会发生）。

FM 缓冲固定 1 份：
- `fmFull_` 时大小为整个 core 的 FM 窗口，每个空间块加载一次；
- 否则为 `maxHiL1 * orgWin_ * cinL1_`（`cinL1_ = kStep_ / kernelHxW`），每个 K run 按需加载。

### 5.3 循环结构

```text
for batch:
  for 空间块（M 模式 mOff；HW 模式 hoOff × woOff）:
      CalcChunkFmap / CalcChunkFmapW 得到本块窗口
      if (fmFull_) 加载整块 FM 并 SetupLoad3D 一次
      for nBlk in [0, CeilDiv(actualCo_, nBL1)):
        for nTile in [0, curNBlk) step nTileStep:
            cl0 / MmadParams(curMAlign, AlignB(curN, GN0))
            if (needLoadBias) LoadBiasScaleL1 + MTE2_FIX 同步
            for kBlk:
                同步加载 weight 块（本 tile 的 N 范围）并 set/wait MTE2_MTE1
                while (K run) { 必要时加载 FM 块; RunKRange(...); }
            CopyOutResult(...)
```

### 5.4 事件 id（复核后，全部 ≤ 7）

| event | 管道 | 用途 |
|---|---|---|
| 0 / 1 | `M_MTE1` | L0A/L0B ping-pong（继承） |
| 2 | `MTE2_MTE1` | FM 块加载完成 |
| 3 | `MTE2_MTE1` | weight 块加载完成 |
| 4 | `M_MTE1` | 覆盖 bias table 前等待上一个 Mmad |
| 5 | `MTE2_MTE1` / `M_MTE1` | bias L1 装载 / `LoadBiasToBT` 内部同步（沿用现有约定） |
| 7 | `MTE1_MTE2` | bias L1 释放（组/结尾） |

### 5.5 分派

`op_kernel/conv2d_v2.cpp` 内在 `SmallKernel == CONV_SMALL_KERNEL` 与
`SmallKernel == CONV_SMALL_KERNEL_FM_PARTLOAD` 两个分支里各加一次运行期判定：

```cpp
const uint32_t weightK0 = C0_SIZE / sizeof(DTYPE_FILTER);
const uint32_t weightFullK = AlignB(static_cast<uint32_t>(tilingData.singleCoreCi), weightK0) *
                             tilingData.kernelHxkernelW;
const bool weightPartload = (tilingData.kBL1 < weightFullK) ||
                            (tilingData.nBL1 < static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tilingData.singleCoreCo), GN0)));
```

命中则走 `Conv2dSmallKernelWeightPartload<..., weightFormat, isHw>`，否则走原类。

## 6. 首版实现的已知取舍

1. **无 ping-pong**：FM 块与 weight 块都是同步加载（load 后立即 set/wait），
   换来实现简单、无事件状态机；后续可把 weight 块改为双缓冲预取。
   当前 weight 缓冲以 Mmad 的 N tile 为单位（而不是整个 `nBL1`），因此 N tile 数 > 1 时
   同一 K 块会在每个 tile 重复搬运一次，属于后续优化点。
2. **weight 按 N tile 重载**：K 累加要求 K 在最内层，因此 weight 块在每个 `(空间块, N tile)`
   都会有一次 GM→L1 搬运；这是 K 方向切分的固有代价。
3. **多 batch 逐 batch 重载 FM**：不做 batch 双缓冲。
4. **group conv / A16W8 / C04 / weight UB 不放开**。

## 7. 本次落地改动

| 文件 | 改动 |
|---|---|
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp` | 新增 `weightPartloadOk` 判定与两个新分支；`SetTilingKey()` 中对 weight 部分载固定未使用维度 |
| `op_host/op_tiling/arch35/conv2d_v2_base_tiling.h` | 新增 `smallKernelWeightPartload_` / `smallKernelAl1Full_` |
| `op_kernel/arch35/conv2d_v2_tilingkey.h` | 新增 `CONV2D_SMALL_KERNEL_WEIGHT_PARTLOAD_SEL()` 并注册 |
| `op_kernel/arch35/conv2d_small_kernel_parallelism.h` | 新增模板参数 `WeightFmt`（默认 `FRACTAL_Z`），基类/`Base` 别名透传 |
| `op_kernel/arch35/conv2d_small_kernel_fm_partload.h` | 适配 `WeightFmt` 参数 |
| `op_kernel/arch35/conv2d_small_kernel_weight_partload.h` | 新增 `Conv2dSmallKernelWeightPartload` |
| `op_kernel/conv2d_v2.cpp` | 运行期 `weightPartload` 判定并分派到新类 |
| `docs/SmallKernelWeightPartload.md` | 本文档 |

关键实现细节（与上文设计的差异）：

- weight 块的 N 范围取 **当前 Mmad 的 N tile**（`n1Tile`），而不是整个 `nBL1`，
  减少尾块搬运；`DoLoadBL0Block` 的 `srcStride` 与 `MStartPosition` 均按 tile 计算。
- bias table 覆盖用成员 `btUsed_` 记录是否写过，写过则先 `M_MTE1` 等待上一次 Mmad
  （新增 event id 4），解决 `nL0 == nBL1` 但存在多个 N 块时 BT 复用缺同步的问题。
- `Init()` 增加了除零保护（`kBL1/nBL1/nL0/kL0/fullK` 为 0 时直接置 `coreActive_=false`）。

## 8. 验证计划

1. 编译：`ops-nn/build.sh --ops=conv2d_v2 --soc=... --opkernel`（环境内 CANN 9.2.0 自带 bisheng/ccec）。
2. tiling UT：`tests/ut/op_tiling`，新增/复用用例校验 `GetSmallKernelVal` 返回值与 tilingkey
   （日志见 `SetTilingKey()` 末尾的 `smallKernel[...]` 打印）。
   覆盖形态：
   - K 切：`ci` 大、`co` 小、`1x1`（`kBL1 < 全 K`）
   - N 切：`co` 大、`ci` 小、`1x1`（`nBL1 < singleCoreCo`）
   - 两者同时
   - FM 不全载 + weight 不全载（`NONE_FULL_LOAD`）
3. kernel UT：`tests/ut/op_kernel/test_conv2d_v2.cpp` 增加对应形状，覆盖 K 尾块、N 尾块、
   3x3 与 1x1、NCHW 与 NZ 权重。
4. ST：`tests/st/arch35/ttk_kernel_conv2dv2_st.csv` 增加用例，对比 base kernel 精度与耗时。

## 9. 验证结果

- `conv2d_v2` op_kernel 全量编译（`build.sh --opkernel --soc=ascend950 --ops=conv2d_v2`）：
  5 个 binary 配置（NCHW/HWCN × FP16/BF16/FP32/HIF8 等）全部 `end to build kernel`，无编译错误。
  由于新 SEL 展开的每个 key 都会实例化 `Conv2dSmallKernelWeightPartload`，
  该编译已覆盖全 dtype/format 组合的模板实例化。
- tiling 侧：按构建系统真实编译参数（`build/compile_commands.json`）对
  `conv2d_v2_base_tiling_tilingkey.cpp` 做 `-fsyntax-only`，返回 0。
- 待补：tiling UT（新增 weight 部分载用例）与 ST 精度/性能对比。

## 10. 风险与对策

| 风险 | 对策 |
|---|---|
| key 组合无编译实例 | 专用 SEL + `SetTilingKey()` 固定未使用维度；用 tiling UT 差集校验 |
| `kAL1` 与 `kBL1` 粒度不整除导致 L0 跨块 | K run 取块交集；gate 保证 `kL0` 同时整除 `kAL1`/`kBL1` |
| NCHW 权重块 `Dn2Nz` stride 计算错误 | 以 `n1Tile` 等比缩放 `dstNzNStride/dstNzC0Stride`；UT 覆盖 1x1/3x3 与尾块 |
| bias 分块缺失 | gate 要求 `biasFullLoadFlag/fixpParamsFullLoadFlag`；保持整通道加载 |
| 多 tile 覆盖 BT 未同步 | 覆盖前 `M_MTE1` 等待上一个 Mmad（event 4） |
| 大 shape 下性能回退 | 与 base kernel 对比；后续补 weight 块双缓冲预取 |
