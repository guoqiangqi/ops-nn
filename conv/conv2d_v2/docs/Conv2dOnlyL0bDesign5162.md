# Conv2d only_l0b 模板设计方案（Ascend 5162 · 阶段 1）

> 阶段 1 范围：普通卷积（groups=1）、单 batch、全载（fmap + weight 常驻 L1）、dtype a16w16/a8w8。
> 配套文档：`Conv2dSmallKernelPerfOpt5162.md`（优化原则与分阶段路线）。

## 1. 目标

为 5162（`__NPU_ARCH__ == 5162`，单核，L1 768KB，无 L0A/L0C，仅 L0B 16KB）新建 `only_l0b` 卷积模板，参考 arch35 `small_kernel` 系的优化手段（手工 tensor 管理、变量分层、事件表、不变量外提），不复用其 L0A/L0C 依赖代码。约束与 small_kernel 对齐：**一个方向全载 L1**。

## 2. 5162 Cube 通路基线（提炼自 PR #9914）

### 2.1 Buffer 模型

| 位置 | 容量 | 用途 | 备注 |
|---|---|---|---|
| A1 (L1) | 与 B1 共享 **512KB** 预算 | fmap 全载，NZ 布局 | ConvFix 直接读 A1，无 L0A |
| B1 (L1) | 与 A1 共享 512KB | weight 全载（FZ）+ bias/scale/relu 中转 | 5162 上 channelwise 队列也走 B1 |
| B2 (L0B) | **16KB**（乒乓 2×8KB） | weight K/N 块进给 ConvFix | 或 GM 直通（weight bypass） |
| CO1 | **256KB**（乒乓 2×128KB） | int32 累加 + OutputT 结果双视图；Fixpipe 唯一数据源 | **物理占用 L1**：768KB = 512KB(A1/B1) + 256KB(CO1)，tiling 侧 `L1_FAKE_SIZE_5162=524288` |
| C2 (BT) | 1KB | bias 进给 ConvFix bias 变体 | b16 bias ≤ 512 通道 |
| C2PIPE2GM (FB) | 2KB | vector quant scale / vector relu weight | Fixpipe 参数源，按 128B(quant)/64B(relu) 块编址 |

**容量推论**（PR tiling `CalcCL0Size` 确认）：全载判定 = fmap 窗口 + weight + channelwise ≤ 512KB；CO1 约束为 `AlignB(hoL0×woL0, m0) × AlignB(nL0, n0) × pbCL0(2) × 4B ≤ 256KB`，即**每半区 m×n ≤ 32768（int32 视图）**——M 全载仅在 `ho×wo × nL0 ≤ 32768` 时成立（如 fp16 3×3 nL0=16 时 ho×wo ≤ 2048；56×56=3136 已超界），因此 **hoL0/woL0 chunk 循环为阶段 1 必做**（见 §9-F1）。

### 2.2 指令面（CANN 9.2.0 AscendC，本地 9.0.0 无此 API）

```
// 搬运
DataCopy<Dn2NzParams/Nd2NzParams/DataCopyPad>(al1|bl1, gm, params)     // MTE2, GM→L1
LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, load2dParams) // MTE1, L1→L0B
LoadData<WeightT>(bl0, bgm[offset], bypassParams)                      // GM→L0B 直通
DataCopy<L0cT, BiasT>(biasBT, biasL1, params)                          // MTE1, L1→BT
DataCopy<ChannelWiseT>(tensorFB, tensorL1, params.postProcBufBlock)     // L1→FB

// 全局配置（标量指令，一次下发）
SetConvKernel(ConvKernelBitModeParams)            // strideW/H, kernelW/H, dilationW/H, kernelNum(N)
SetConvFMatrixStepPos(ConvFMatrixStepPosBitModeParams) // h/wStep, h/wStartPos（L0 窗口）
SetConvStridePara(ConvStrideBitModeParams)        // loop3/4DstStride
SetConvFMatrix(ConvFMatrixBitModeParams)          // h/wFmap, 四向 padding（L1 窗口）
SetConvPadding(ConvPaddingBitModeParams)          // paddingValue（a8w8 场景为 offsetx）
SetFixPipeConfig(FixPipeConfigBitModeParams)      // shiftValue, preQuantAddr, preReluAddr, restorationCtrl
SetFixPipeReluAlpha / SetFixPipeClipRelu          // scalar relu / clip

// 计算与输出
ConvFix<OutT, FmapT, WeightT>(res, a1, bl0, params)                        // 单次直出
ConvFix<OutT, FmapT, WeightT, L0cT>(res, a1, bl0, biasBT, params)          // 单次直出 + bias
ConvFix<L0cT, FmapT, WeightT, L0cT>(accum, a1, bl0, biasBT|prevAccum, params) // int32 累加
Fixpipe<OutT, OutT, config>(y, l1Res, FixpipeParamsV516)                   // CO1→GM
```

### 2.3 同步事件面

| 事件对 | 用途 |
|---|---|
| `M_MTE2` / `MTE2_M` | A1 缓冲释放/到达（K 切分场景 A1 乒乓） |
| `M_MTE1` → `MTE1_M` → `MTE1_M` → `M_MTE1` | B2 乒乓：ConvFix 用完→LoadData 覆盖→就绪→计算 |
| `M_FIX` / `FIX_M` | CO1 半区乒乓：ConvFix 写入 ↔ Fixpipe 读出 |
| `MTE1_M` | bias L1 释放（BT 搬运完成后） |

### 2.4 K/N/M 切分语义与 weight 双分支（与 arch35 的本质差异）

**5162 的实际分支场景为 `convToL1=1/2`（=0 普通 BL1 通路、=3 kh 切块均非 5162 场景；tiling 侧 `khConv` 最终重置为 `orgkH`，即 5162 不按 kernel 行切）**：

| 分支 | 含义 | tiling 触发条件（PR 实现） |
|---|---|---|
| `convToL1=2`（OPEN_WEIGHT_L1） | weight GM→B1→L0B，B1 中转分块进给 | `nBL1 > nL0` 或 `kBL1 > kL0`（B1 tile 跨多个 L0 块，staging 有复用价值）——**only_l0b 全载场景对应此分支** |
| `convToL1=1`（WEIGHT_BY_PASS） | weight 不进 L1，`LoadData<WeightT>(bl0, bgm, bypassParams)` GM→L0B 直通 | `nBL1 == nL0 && kBL1 == kL0 && khConv == kH`（B1 tile 恰为一个 L0 块，中转无意义），直通前后用 `M_MTE2/MTE2_M` 握手 |

**K 归约结构**（PR `ReduceK/ReduceOneK` 实现）：
- `kL0 = k0 × kW × kH`，其中 **`k0 = C0_SIZE / sizeof(WeightT)`（b16→16，b8→32，dtype 相关）**——单次 ConvFix 的 K 跨度 = 一个对齐 cin 块（b16 为 16 通道，b8 为 32 通道）× 完整 kernel 空间窗口；K 归约 = `CeilDiv(totalKAlignK0, kL0)` 次 ConvFix（cin 块循环，fp16 cin=64 → 4 块），int32 累加进 CO1，末次转 OutputT 写 CO1。
- A1 全程驻留：K 循环内 ConvFix 读 `al1[kAL0Iter × kL0/khkw × currentL1Hin]`（A1 内 cin 块偏移，块步长 = k0 × hiLoad×wiLoad 元素），**不重搬 A**。
- B2 供给两种形态（`isL0BFullLoadable`）：
  - B1 tile 整体 ≤ L0B：`FullLoadBL0` 一次 `LoadData<B2,B1>` 全量进 B2，K 循环内 `bl0 = wholeBl0Tensor[kIter × nL0Align × kL0]` 纯偏移推进，零搬运指令；
  - 否则逐 K 块 `LoadBL0`（B2 乒乓 2×8KB），第 i 块 ConvFix 与第 i+1 块 LoadBL0 重叠。
- 单 cin 块（cinAligned ≤ k0）时 `maxKL0Iter == 0`，走 `ReduceOneK` 单次 ConvFix 直出（含 bias 变体）。

**N 切分**：`nL0` 由 B2 容量与 kL0 联动（`kL0 × nL0 × sizeW ≤ L0B`，乒乓时半区）；`Co > nL0` 时 N tile 循环——**结构性必需**（fp16 3×3：kL0=16×9=144 → 单 buffer nL0≤56、乒乓 ≤28 即 16；1×1：kL0=16 → nL0≤256；b8 数值翻倍），阶段 1 必须支持 nL0 级 tile（nBL1 = Co 全载 B1，无 nBL1 切分）。

**M 切分**：`hoL0×woL0` 输出窗口，受 CO1 半区（m×n ≤ 32768，见 §2.1）约束；**阶段 1 包含 hoL0/woL0 chunk 循环**（A1 仍全载、无重搬，每 chunk 仅重设 `SetConvFMatrixStepPos` 步进/起点与 fixpipe W 分裂参数；PR tiling `UpdateHoWoForArch5162` 在 5162 本就按此切分）。

## 3. 与 arch35 small_kernel 的结构映射

| arch35 small_kernel | 5162 only_l0b | 说明 |
|---|---|---|
| Load3D A1→A2 (fmatrix/xt/xm 64bit 配置字) | `SetConvFMatrix/SetConvKernel/...` 全局配置 + ConvFix 直读 A1 | 配置从每块拼装变为分层配置 |
| L0A 半分乒乓 + `DoLoadAL0` | 无——A1 常驻，ConvFix 按元素偏移读 | A 侧 K 切分退化为 A1 内偏移 |
| Load2D B1→B2 | `LoadData<B2,B1>` 同型保留 | B2 从 32KB 半分缩为 8KB 半分 |
| Mmad → L0C | ConvFix → CO1（int32 累加/双视图） | bias 经 BT 由 ConvFix bias 变体承担 |
| FixpipeParamsArch3510 + fixShiftVal | FixpipeParamsV516 + `SetFixPipeConfig`（shiftValue 常量 42 + restorationCtrl） | 无 per-op fixShiftVal |
| NCHW fmap Nd2Nz / NHWC Dn2Nz | 同型（`LoadAl1Data` 参考实现） | fmatrix/padding 全局配置替代 Load3D 参数 |
| TPipe/TQue（仅通用路径） | 手工 L1 偏移布局 | small_kernel 同款手段 |

## 4. 阶段 1 功能边界

**做**：groups=1；单 batch（batch>1 顺序处理、无乒乓）；fmap 全载 A1 + weight 全载 B1（convToL1=2 语义）；K 块循环（kL0 步进，cin 块级）；N tile 循环（nL0 级）；**M chunk 循环（hoL0/woL0 级，A1 不重载）**；a16w16 / a8w8；NHWC / NCHW 输入，NHWC / NCHW 输出；FZ weight（NCHW/ND weight 走 tiling 拦截）；bias（≤512 通道）；SCALAR/VECTOR quant（DEQF16/REQS8）；SCALAR/VECTOR relu；clip（scalar）；allPad 边界（窗口全落 padding）；dualOutput 不支持（5162 PR 未开）。

**不做**：group（阶段 3）；nBL1 切分（阶段 2）；A1 K 乒乓（kAL1 切分，阶段 4）；多 batch 乒乓；disContinuous/C04（5162 关闭）；weight bypass（convToL1=1，weight 不驻留 L1 的场景，与全载约束互斥，后续阶段视需要补）；kh 切块（convToL1=3，非 5162 场景）；fp32 输出。

> 注：M chunk 循环原属阶段 2，经阶段 2 自评审（§9-F1）提前——CO1 半区约束 `m×n ≤ 32768` 使纯"M 全载"仅覆盖玩具 shape（fp16 3×3 nL0=16 时 ho×wo ≤ 2048），而 M chunk 只是外层循环（无新 buffer/事件、A1 不重载），成本远小于其带来的 shape 覆盖。

## 5. 总体设计

### 5.1 模板签名与分发

```cpp
template <typename FmapType, typename WeightType, typename BiasType,
          typename Out0Type, bool IsNHWCin, bool IsNHWCout>
class Conv2dOnlyL0b { ... };   // WeightFmt 固定 FRACTAL_Z，IsHwMode 恒 true，不设模板参
```

- 单核：无 blockIdx 分解，无 `nIdx_/singleCoreCo` 分核偏移。
- 分发：`conv2d_v2.cpp` 在 `__NPU_ARCH__ == 5162` 下按 tilingKey 的 `SmallKernel` 维新增 `CONV_ONLY_L0B` 状态分发（见 §8-D2）。

### 5.2 L1 布局（512KB 预算内手工偏移链，Init 一次生成）

```
[A1: fmap 全载 al1Bytes] [B1: weight 全载 bl1Bytes] [biasL1] [scale0L1] [relu0L1]
偏移链：AlignB(,32) 逐段咬合；SetupL1Layout 在 Init 一次算齐并缓存各段偏移。
CO1(256KB)/BT(1KB)/FB(2KB) 由框架位置分配，不占该预算。
```

### 5.3 事件分配表（constexpr，集中一处）

```
EVT_A1_DONE   = 0   // MTE2: fmap 全载完成（单缓冲，无乒乓）
EVT_B1_DONE   = 1   // MTE2: weight 全载完成
EVT_B2_BUF0/1 = 2/3 // MTE1: L0B 乒乓（K 块级，kL0 步进）
EVT_BIAS_L1   = 4   // MTE1: bias L1→BT 完成后释放 B1 bias 段
EVT_RES_BUF0/1 = 0/1 // FIX_M/M_FIX: CO1 半区乒乓（独立计数对）
```

**事件生命周期纪律**（§9-F4）：① 初始 priming——首个 `Wait<M_MTE1>(b2Ev)` 前先 `Set<MTE1_M>(b2Ev)`（对应 small_kernel `Process` 入口对 L0 事件的初始置位）；② A1 覆写同步——顺序多 batch 重载 A1 前 `Wait<M_MTE2>`（ConvFix 读完 A1）；③ 收尾 drain——kernel 退出前等齐所有 CO1 半区的 `FIX_M/M_FIX` 往返，防止在途 Fixpipe 被截断。

### 5.4 数据流

```
Init:   解析 tiling → L1 布局 → SetConvFMatrix/SetConvPadding（全局一次，A1 窗口不变）
        → LoadFmapFull(Dn2Nz, GM→A1) → LoadWeightFull(GM→B1) → LoadBiasScaleRelu(GM→B1)
M chunk: for (hoL0, woL0) in 输出空间切块:                   // CO1 半区约束，A1 不重载
          SetConvFMatrixStepPos(h/wStartPos += chunk 步进)
          N tile: for nOff in {0, nL0, ...}:                  // Co > nL0 必切
            bias L1→BT(nOff)；vector scale/relu L1→FB(nOff) + SetFixPipeConfig
            K 块循环 (kL0 步进): B1→B2 乒乓 LoadBL0 → ConvFix(int32 累加, 首块带 bias)
            末块: ConvFix(转 OutputT + PreQuant/PreRelu, 写 CO1 对侧半区)
            Fixpipe(CO1 → GM[y + chunk/nOff 偏移])            // 与下一 tile 的 LoadBL0 重叠
特例:   B1 tile ≤ L0B 时 FullLoadBL0 一次进 B2，K 循环内 bl0 纯偏移推进（零搬运指令）；
        cinAligned ≤ k0 时单次 ConvFix 直出（ReduceOneK 语义）
```

### 5.5 核心循环骨架（M chunk × N tile × K 块，热路径全局部变量）

```cpp
// 循环不变量全部外提：kTotal、kIters、kStep、尾块 cin、各 L1 偏移、fmatrix/kernel 全局配置
for (mOff = 0; mOff < hoChunks; mOff++) {         // M chunk（hoL0×woL0）
    UpdateFMatrixStepPos(mOff);                   // 仅 h/wStartPos 变化，增量下发
    for (nOff = 0; nOff < co; nOff += nL0) {      // N tile
        SetKernelNum(min(nL0, co - nOff));        // 仅 N 维变化，增量下发
        LoadBiasToBT(nOff);                       // BT 复用：仅 tile 首块
        LoadScaleReluFB(nOff);                    // vector 场景：FB 逐 tile 偏移拷 + SetFixPipeConfig
        for (kIter = 0; kIter < kIters; kIter++) {// K 归约块（kL0 = k0×kW×kH 步进）
            Wait(M_MTE1, b2Buf);                  // 等 B2 半区空闲
            LoadBL0(b2Buf, bl1, kOff = kIter*kL0, nOff); // isL0BFullLoadable 时省略，bl0 纯偏移
            Set(MTE1_M, b2Buf); Wait(MTE1_M, b2Buf); // 握手
            Wait(FIX_M, resBuf);                  // 等 CO1 半区可写（Fixpipe 已读走）
            ConvFix(accum|last, al1[kIter*cinStride], bl0(b2Buf), biasBT|prev, params);
            Set(M_FIX, resBuf);
            Set(M_MTE1, b2Buf);                   // 释放 B2
        }
        Fixpipe(y, l1Res(resBuf), v516Params(mOff, nOff)); // MTE3，W 分裂时 multi-Dn
        Set(FIX_M, resBuf);
    }
}
```

与 arch35 `MmadAccumulateTile` 的 L0 乒乓语义对应：B2 半区 = 原 A2/B2 半分乒乓合一（仅 B 侧），CO1 半区 = 原 L0C 归约 + Fixpipe 源合一。**K 块流水**：第 i 块 ConvFix 与第 i+1 块 LoadBL0 重叠（FullLoadBL0 特例则全免）；**tile 流水**：Fixpipe 与下一 N tile / M chunk 首块 LoadBL0 重叠（CO1 乒乓保证）；**M chunk 零额外开销**：A1 不重载，仅 fmatrix 步进与 fixpipe 参数更新。

### 5.6 变量分层与上下文（优化方案文档 §4.1/4.2 原则落地）

- 成员仅留：GM 句柄、tiling 指针、L1 偏移链、Init 一次量（约 15 个，small_kernel 基础版的 1/4）。
- `TileCtx` 栈上结构体（chunk 不变量：kTotal、kIters、kStep、L1 偏移、fmatrix 配置），热函数以 `const TileCtx&` 传参；tile 级变量（nOff、resBuf、b2Buf、kOff）局部标量。
- 热循环内零取模零除法（尾块值循环外预计算），无引用型 in/out 参数。

## 6. bias / quant / relu / clip 路径

| 特性 | 路径 | 下发时机 |
|---|---|---|
| bias | GM→B1 段→DataCopy→BT；ConvFix bias 变体（`BiasMatrixInitVal=false, Broadcast=true`） | Init 载 B1；每 tile 首块前载 BT（`biasFullLoadFlag` 时 L1 侧带 nOff 偏移） |
| SCALAR quant (DEQF16/REQS8 Scalar) | `convFixParams.SetPreQuantMode` + `SetFixPipeConfig(restorationCtrl)` | 末 K 块前设置；`SetFixPipeConfig` 随 FB 路径每 tile 重发 |
| VECTOR quant | scale GM→B1（全载）→FB（PRE_QUANT 块对齐 128B，**每 tile 偏移拷 nL0 通道**）+ `SetPreQuantAddr(phyAddr/128)` | 每 N tile（§9-F3） |
| SCALAR relu | `SetFixPipeReluAlpha(preValue)` | Init 一次（GM 标量读一次缓存） |
| VECTOR relu | reluWeight GM→B1（全载）→FB（PRE_RELU 块对齐 64B，每 tile 偏移拷）+ `SetPreReluAddr(phyAddr/64)` | 每 N tile |
| clip | `SetFixPipeClipRelu` + `convFixParams.SetPreClipReluMode(true)` | Init 一次 |

最后 K 块 `SetPreQuantAndReluMode` 进 convFixParams（quant/relu 在末次 ConvFix 内联，不落 Vector 路径——VL=32B 避让）。

## 7. 精度路径

| dtype | 累加 | 输出 |
|---|---|---|
| a16w16 | int32（CO1 int32 视图，K 分块累加） | 末次 ConvFix `PreQuant=DEQF16(Vector|Scalar)` + Fixpipe 直出 fp16（`SetFixPipeConfig(shiftValue=42, restorationCtrl=1)`） |
| a8w8 | int32；fmap padding 值 = offsetx（`SetConvPadding`） | 末次 ConvFix `PreQuant=REQS8(Vector|Scalar)` → int8 输出 |

无 fixShiftVal 软件路径；fp32 输出与 C04 在 tiling 侧拦截（5162 PR 已关 C04）。

## 8. 设计决策与开放问题（评审重点）

- **D1 N tile 为阶段 1 必做**：B2 16KB 使 `nL0` 上限远小于常见 Co（fp16 3×3 时 kL0=144 → 乒乓 nL0≤16、单 buffer ≤48），N tile 循环是结构性约束而非可选切分。若评审认为应归入阶段 2，阶段 1 可用 `Co ≤ nL0` 的 shape 验证通路，但 ST 覆盖面会非常窄。**建议保留在阶段 1**。
- **D1' M chunk 提前进阶段 1**（§9-F1 评审新增）：CO1 半区 `m×n ≤ 32768` 约束下纯"M 全载"仅覆盖玩具 shape；M chunk 为零额外 buffer 的外层循环，与 N tile 同性质，提前进阶段 1。
- **D2 ST 联通的最小 host 侧薄层**：PR #9914 的 tiling 走通用 convToL1=1/2 通路，不会选中 only_l0b。为使阶段 5 ST 端到端可测，需 host 侧加一个轻量判定（5162 且全载条件满足 → tilingKey `SmallKernel` 维取 `CONV_ONLY_L0B`），kernel 侧 `conv2d_v2.cpp` 按该状态分发。此为"tiling 先不管"原则下唯一必须的 host 薄层，评审确认。5162 的 `CONV2D_CONV_TO_L1_SEL` 中 SmallKernel 维现固定 `NOT_SMALL`，新增值为增量扩展，不影响 PR 既有 key（§9-F8）。
- **D3 测试 tiling 数据**：阶段 1 用 UT `tiling_def` 方式手工构造 tiling（复用 `Conv2DTilingData` 字段语义：kAL1/kBL1=nBL1/kL0/nL0/hoL0/woL0/aL1SpaceSize 等），PR 合入后由其 tiling 算法接管（`SetArch5162BufferSize` 已给 512KB 语义；`khConv` 恒为 kH，非切分维度）。
- **O2 a8w8 支持**：PR op def 当前仅注册 fp16 组合；a8w8 的 op def/tiling 侧 dtype 放开需在阶段 1 一并确认（kernel 侧按支持实现）。
- **O3 FullLoadBL0 的适用判定**：B1 tile（kBL1×nBL1×sizeW ≤ L0B）时可一次全量进 B2、K 循环纯偏移（零搬运指令、零 B2 乒乓等待）；全载场景下 `kBL1=totalK、nBL1=Co`，仅小 shape 满足（如 1×1、cin/Co 较小时）。阶段 1 实现该快路径，判定在 kernel Init 由 tiling 值推出。
- **O4 ConvFix 单次 K 跨度语义**：PR `ReduceOneK`/kl0FullLoad 路径对 `totalK > kL0` 的处理依赖 ConvFix 对 B2 内多 K 块的消费语义（`SetCin(processCin)` 与 B2 内容的关系），本地无 9.2.0 头文件无法核实——阶段 3 详细设计时对照 PR 代码与 9.2.0 API 定义逐条确认，本设计按"每 ConvFix 消费一个 kL0 块"保守建模。
- **O5 ConvFix 累加链与事件细节**：PR 在首 K 块后 `SetDependEnable(true)`、`Mad` KL0 尾块的 `Set<M_FIX>+Wait<M_FIX>` 自握手对（§9-F5/F6），语义需在阶段 3 对照 9.2 事件模型核实，禁止想当然照抄或遗漏。

## 9. 阶段 2 自评审记录

评审范围：通路正确性、事件语义、边界、容量、tiling 继承兼容性。结论：**发现 2 项 Critical（已修正入文）、2 项 Major（已修正入文）、5 项 Minor/Info（入开放问题或详细设计清单）**，文档修订后通过自评审，待用户结合实现代码复审。

| 编号 | 级别 | 发现 | 处置 |
|---|---|---|---|
| F1 | Critical | M 上界原表述 `ho×wo ≤ 32768` 错误：PR `CalcCL0Size` × `pbCL0=2` 确认每半区约束为 `AlignB(hoL0×woL0,m0)×AlignB(nL0,n0) ≤ 32768`（int32 视图），fp16 3×3 nL0=16 时 M 全载仅 ho×wo ≤ 2048，56×56 等典型 shape 全部超界 | M chunk（hoL0/woL0）提前进阶段 1（§2.1/§2.4/§4/§5 已修），原阶段 2 剩余项为 nBL1 切分 |
| F2 | Critical | k0 为 dtype 相关（`C0_SIZE/sizeof(WeightT)`：b16→16、b8→32），原文"32 通道"/"kL0=288"按 b16 应为 16 通道/kL0=144，K 块数与 nL0 上限随之修正 | §2.4 已修 |
| F3 | Major | vector quant/relu 的 FB 装载与 `SetFixPipeConfig`（preQuantAddr/preReluAddr）为**每 N tile** 重做（FB 仅装 nL0 通道、L1 偏移拷贝），非"Stage 一次" | §5.4/§6 已修 |
| F4 | Major | 事件生命周期三处缺失：初始 priming（`Set<MTE1_M>` 先于首个 `Wait<M_MTE1>`）、多 batch A1 覆写前 `Wait<M_MTE2>`、收尾对 CO1 半区 `FIX_M/M_FIX` 的 drain | §5.3 已补"事件生命周期纪律" |
| F5 | Minor | ConvFix 累加链：首块 bias 变体后 `SetDependEnable(true)` 串联后续块；末块才设 PreQuant/PreRelu | 入 O5，阶段 3 核实 |
| F6 | Minor | PR `Mad` KL0 尾块 `Set<M_FIX>+Wait<M_FIX>` 自握手对语义未明 | 入 O5，阶段 3 核实 |
| F7 | Info | allPad 边界（输出窗口全落 padding，PR `UpdateHiWiAL1` 的 `allPadFlag`）需处理，否则 A1 越界读 | 已入 §4"做"清单 |
| F8 | Info | D2 host 薄层与 PR 兼容性确认：SmallKernel 维新增值为增量 key 扩展，不改 PR 既有映射 | 无需改动 |
| F9 | Info | B2 乒乓使 nL0 容量减半（fp16 3×3：单 buffer 48 vs 乒乓 16），FullLoadBL0 与乒乓的取舍由 tiling 值驱动，kernel 侧行为与 tiling 一致即可 | 阶段 3 按 tiling 字段固化 |

## 10. 编译与验证约束

- **本地 CANN 9.0.0 无 dav_5162**（ccec 仅 3510/5102/9201/3505），ConvFix/FixpipeParamsV516 等 API 仅存在于 9.2.0：5162 代码**本地无法编译**，阶段 4 以（a）9.2.0 环境由用户/CI 编译验证、（b）本地 mc62 编译验证非 5162 守卫内的共享代码两种方式兜底。
- 无 Simulator，功能/精度/性能均真机验证（用户执行 ST，用例由本方提供）。

## 11. 后续阶段扩展点（本设计预留）

- **阶段 2（剩余项）**：nBL1 切分（超大 Co 时 B1 分块）扩展 B1 布局；weight bypass（convToL1=1）通路。
- **阶段 3（group）**：group 循环在最外层，group 双 L1 缓冲（768KB 下 512KB 预算对半分）预留 `groupPingpong` 事件对。
- **阶段 4（全载改切分）**：A1 Cin 块双缓冲（`EVT_A1_BUF0/1`）+ chunk 边界预取，对应 Parallelism 的 `ProcessCinBlocks/PrefetchNextUnit` 平移。
