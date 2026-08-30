# Conv3DDX Kernel Split（核拆分）方案分析

> 分析对象：`conv/conv3d_backprop_input_v2` arch35 路径的 kernel split 模板（注册优先级 98）与 kernel split fullLoad 模板（97）。
> kernel split 是针对 **stride≥2 反卷积**的稀疏计算优化：把"与插零相乘"的无效乘加直接消掉。
>
> 关键文件：
> - tiling 侧：`op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.{h,cpp}`、`conv3d_backprop_input_v2_kernel_split_fullLoad_tiling.cpp`
> - kernel 侧：`op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h`、`impl/conv_bp_input_sub_func_kernelsplit_hw.h`、`impl/conv_bp_sub_func_load_gm_to_l1a.h`（A1 的 kernelSplit 分支）、`impl/conv_bp_input_sub_func_load_l1_to_l0.h`（B2 的 kernelSplit 分支）
> - 块级：`op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h`
> 前置阅读：[Conv3DDX 内积模板实现分析](conv3ddx_inner_product_analysis.md)（kernel split 直接继承内积模板）

---

## 1. 动机：stride≥2 时内积模板的浪费

反卷积 `dx[i] = Σ_k dedy[o] × w[k]` 中，`i + pad = o*stride + k`。当 stride=2 时：

1. **A 矩阵装载留洞**：dedy 相邻输出点对应 dx 上间隔 2 的位置，GM→L1 的 Dn2Nz 必须用 `dstNzNStride=2` 在 L1 里留洞（地址空洞代表零），MTE2 搬运带宽有效利用率 ≤ 1/stride²；
2. **MMAD 与零相乘**：K 轴 = Cout×HkWk 全长参与 MMAD，但其中 `k` 相位不匹配 `(ih+pad-k)%stride≠0` 的乘加全部是乘零——**stride=2、kernel=3 时约 4/9 的乘加无效**；
3. **Load3D pad 洪泛**：H/W 方向的反向 pad 被 stride 放大（`bpPad = Wi - (Wo-1)*stride+1 + ...`），255 的 padList 上限频繁触发降级（TILING_HK/TILING_HK_WK）。

## 2. 核心思想：按输出相位拆 kernel，等效 stride 归一

**数学等价**：`ih % strideH = r_h、iw % strideW = r_w` 的 dx 点（相位面 `(r_h, r_w)`）只与 kernel 中 `kh ≡ r_h + padUp (mod strideH)`、`kw ≡ r_w + padLeft (mod strideW)` 相位的权重相乘。把 K×K 卷积核按相位拆成 `strideH×strideW` 个子核：

```
subKernel[sh][sw] = { w[kh][kw] : kh%strideH==sh相位, kw%strideW==sw相位 }
子核尺寸 = ceil(Kh/strideH) × ceil(Kw/strideW)          // kernel3×3,stride2 → {2×2, 2×1, 1×2, 1×1}
等效 stride = 1                                          // 相位面内部相邻点的 dedy 步长恰为 1
```

于是每个相位面的计算变成 **stride=1 的普通内积**：

| 收益项 | 机制 |
|--------|------|
| MTE2 带宽 ×stride² | A1 装载无洞（`dstNzNStride=1`，`dnNum=1` 整段连续搬 `curHoSize×realWo`） |
| 无效 MMAD 消除 | K 轴 = Cout×subHkWk（≈HkWk/stride²），乘加全部有效 |
| Load3D pad 缩小 | 子核尺寸小、pad 按子核重算（`CalcSubKernelBackpadBegin/End`），不再碰 255 上限 |
| A1/B1 全载机会 | K 短了，L1 装得下整个 Cout 分形（kSCoutFullLoad） |

**代价**：每个相位面算出的 dx 是**交错的**（像素网格中每 stride×stride 取 1），必须在输出侧把 stride² 个相位块 interleave 回原始 NCDHW 排布——由 AIV 核完成（见 §5）。

> 这就是"稀疏计算优化"的本质：stride>1 的反卷积在稠密矩阵乘视角下是稀疏的（结构化稀疏 1/stride²），kernel split 把结构化稀疏转化为多个稠密小子问题。

## 3. Tiling 侧实现（Conv3DDXV2KernelSplitTiling）

### 3.1 准入链（CheckKernelSplitEnable）

```
CheckDtypeCompatibility  : groups==1（FUSE 架构允许 A16W8 group 特例）；A16W8 时置 isA16W8 标志
CheckBasicConstraints    : dilationH/W==1；filter ∈ {NCDHW, NDHWC}；pad 上下/左右对称
CheckShapeValue          : M=Hi×Wi ≥ 256 或 cout1G>1（shape 太小时拆分搬运开销不回本）
offsetX == 0             : 量化 offset 不支持
TryKernelSplitHW(256) → TryKernelSplitH(256)   // 两种拆分模式依次尝试
```

### 3.2 两种拆分模式与 KernelSplitPara（SetParamForKernelSplit）

| 参数 | KERNEL_SPLIT_HW（H+W 都拆） | KERNEL_SPLIT_H（只拆 H） |
|------|------------------------------|--------------------------|
| `curWi` | Wi（`Wi%strideW≠0` 时 +1，保证重排正确） | Wi |
| `curStrideW` | **1**（W 向洞已消除） | strideW（W 向保持原样） |
| `strideHW` | strideH×strideW | strideH |
| `maxSplitKh/maxSplitKw` | ceil(Kh/sH) / ceil(Kw/sW) | ceil(Kh/sH) / Kw |
| `splitHiWi`（新 M） | ceil(Hi/sH)×ceil(Wi/sW)（相位面尺寸） | ceil(Hi/sH)×Wi |
| `subSplitHkWkC0` | (Kh/sH)×(Kw/sW)×k0（最小子核分形） | (Kh/sH)×Kw×k0 |
| `splitHkWkC0` | maxSplitKh×maxSplitKw×k0 | maxSplitKh×Kw×k0 |

**HW 模式硬约束**（TryKernelSplitHW）：dedy/y 必须 NCDHW（UB 重排后 NCDHW→GM 要求 32B 对齐，NDHWC 无法实现）；strideH==strideW==2；kernel ∈ {1,2,3,4}×{1,2,3,4}。
**H 模式硬约束**（CheckKernelSplitHEnable）：CinG≥16、CoutG≥16、Wi≥32（32 为经验阈值：太小时转置/重排开销占优）、Kh≥strideH、Kh≤16、pad=0、filter NDHWC。

### 3.3 全载判定（IsBaseShapeFitKernelSplitHW）

用 bestBaseMN=256 估算 L1 装载（`CalFmapHForKernelSplit` 与内积版 CalFmapH 的差异：行宽用 `curWi/curStrideW`、`khDilation=(ceil(Kh/sH)-1)×dilH+1`、上限是 `ho` 而非 `hoExpand`）：

```
a1Size  = A字节 × curHo × Wo × k0 (blockSize)     → cout1A1 = availL1/2/a1Size（clamp 到 Cout1G）
b1Size  = B字节 × baseN × splitHkWkC0             → cout1B1 = (availL1 − cout1A1×a1Size)/b1Size
aBFullLoad = cout1B1 ≥ Cout1×strideHW && cout1A1 ≥ Cout1 && baseN ≥ CinG && (Dout==1 || Kd==1)
kSCoutFullLoad = aBFullLoad && groups==1 && CoutG ≤ 256   → 交给 kernel_split_fullLoad 模板（优先级 97）
```

另有 `CheckKernelSplitHW11Enable`（kernel=1×1 专项准入：M>256、能分满核、CinG/CoutG>32、shape 不至于小到无需切块等）和一组经验拒绝（`dedx_h > dedx_w || CinG > CoutG` 时 MTE2 bound 恶化）。

### 3.4 对内积模板的复用与改写

**直接继承复用**（`Conv3DDXV2KernelSplitTiling : Conv3DDXV2InnerProductTiling`）：`GetPublicShapeAttrsInfo / InitBaseMNK / AdjustBaseMNK / AdjustBaseMNCommon / CalStepK / EqualL1MatchStepMNKCore / LadderMatchStepMNK / IsHkWkAligned / CalcBL1Size / SetSingleCoreInfoCore / SetCommonTilingData` 全部复用——**kernel split 的 tiling 就是"把 kernel 换成子核、stride 换成 1、M 换成相位面"之后的内积 tiling**。

**改写点**：

| 方法 | 差异 |
|------|------|
| `GetShapeAttrsInfo` | mValue=Align(splitHiWi)、kValue=splitHkWkC0×Cout1G、lenHkWkC0=maxSplitKh×maxSplitKw×k0；enableVecTransFlag 独立判定（filter NCDHW 且 !kSCoutFullLoad 且 UB 容得下） |
| `EqualL1MatchStepMNK` | 行几何用 CalFmapHForKernelSplit；`kh==3` 时 `isNeedShrinkStepKa`（子核不一致：2×2 与 1×1 混布，cout1A1 需对齐 baseK/k0 的整数倍） |
| `LadderMatchStepMNK` | 同上，kh=3 时 stepKa/stepKb 向下对齐到 minCoutA1 的倍数 |
| `IsL1ParamsValid` | kernelHW=maxSplitKh×maxSplitKw；A1 行宽 ×curStrideW；bias/scale 按 CinG 全载尺寸 |
| `ShrinkBaseMN / ShrinkCoutA1B1 / UpdateBaseKParams / ShrinkBaseKForKernelSplit` | 全新兜底链：先降 baseM/baseN（baseK 先到 k0）→ 降 cout1A1/cout1B1（关 DB）→ baseK 必须同时整除 splitHkWkC0 和 subSplitHkWkC0（保证任一子核都能完整进 L0B） |
| `SetSingleCoreInfo` | HW：kSCnt=1（子核在核内 Iterate 轮转）；H：kSCnt=strideH（相位维度进核间切分，totalCnt×strideH）；M 方向 `singleCoreM` 对齐 splitWi 行 |
| `SetTilingCondition` | loadB2Condition 固定 B2_REVERSE_ONLY（子核不需要转置：B1 的 NZ 布局已按 Cout×HkWk 排好，逆序即可） |
| `UpdateWorkSpaceSize` | L0C 重排需要 **4 块** `hi×alignWi×baseN` 的缓冲；UB 放不下（`curL0cSize > UB`）或 `curWi%16≠0` 时 `kSUseWorkSpace=1`，workspace = curL0cSize×coreNum |
| `SetTilingData` | totalCnt 用 splitHiWi；isKernelSplitOnlyH 时 ×strideH；coreNum=min(totalCnt, 核数) |

**kernel_split_fullLoad 子模板**（kSCoutFullLoad=1 时被选中）：`InitBaseMNK` 固定 256/256、baseK=max(128/B, subSplitHkWkC0)；`AdjustBaseMNK` 重写（baseM 受 L0A×k0 上限、baseN 受 L0C 上限、耦合架构 cin≤64 时按负载均衡限 baseM）；`CalStepK` 用 `LadderMatchStepKWithFullLoad`（stepKb=ceil(kValue/baseK) 全载，stepKa 向下找 stepKb 的因子）；A1 DB 关（全载单缓冲驻留）。

### 3.5 TilingKey

`GET_TPL_TILING_KEY(loadB2Condition, kernelSplitMode, 0, true, 0)`——kernelSplitMode ∈ {KERNEL_SPLIT_HW=1, KERNEL_SPLIT_H=2} 进编译期特化。

## 4. Kernel 侧实现

### 4.1 子核描述（InitParamsForKernelSplitHW，conv3d_bp_kernel_split_func.h）

```
splitWStartIndex = padLeft % strideW;  splitHStartIndex = padUp % strideH   // 起始相位由 pad 决定
splitIndex_ = splitHStartIndex × strideW + splitWStartIndex                 // 4 个子核编号 0..3
splitWkList_[4] = {wkLeft, wkRight, wkLeft, wkRight};  wkLeft=ceil(Kw/sW), wkRight=Kw−wkLeft(=0 时取 wkLeft)
splitHkList_[4] = {hkUp, hkUp, hkDown, hkDown};        hkUp=ceil(Kh/sH),   hkDown=Kh−hkUp
splitHkWkC0List_[i] = splitHk×splitWk×k0
splitWi = ceil(Wi/strideW)                                                 // 相位面行宽
channelSize_  = min(stepKa×baseK/splitHkWk[0], AlignUpC0(singleCoreCout))  // L1 单次 Cout 通道数
CalcSubKernelPadListForKernelSplit: 每个子核独立 backprop pad
    subPadLeft[idx] = CalcSubKernelBackpadBegin(Kw, sW, bpPadLeft, idx)
                    = (subKernelSize−1) − missPointNum，missPointNum=(Kw−idx−bpPad)>>1
    奇数 Wi 的修正：特定 pad/kernel 组合下 subKernel02/13PadRight += 1
```

### 4.2 子核轮转（IterateForKernelSplit）

`Iterate()` 的每次调用内嵌子核轮转：`splitWIndex_→splitHIndex_→rearrangeW/HIndex` 依次步进（W 先 H 后），`splitIndex_ = splitHIndex_×strideW + splitWIndex_` 切换子核时联动刷新：
- `RecalcStepForKernelSplit`：`curStepKa_ = ceil(channelSize_×splitHkWk[splitIndex_]/baseK)`（子核尺寸不同 → stepK 动态变化；若 stepKb 整除则直接用 tiling 的 stepKb）
- `kIter_/tailK_/stepKaTail/stepKbTail` 重算（K 长度随子核变化）
- `load3d_.filterW/filterH` 更新为子核尺寸
- `RecalcBaseUseMForKernelSplit`：Hi%strideH≠0 时尾相位的 M 更小（`subKernelM = Hi/sH×splitWi`），避免多搬
- `UpdateHoIdxForKernelSplit`：bpPadUp=2 时子核切换 hoIdx+1；hk∈{2,4} 子核等大无需重算 curHoSize，hk=3 时重算

**B1 全载时的子核选择**（`UpdateLoadToB2ParamsKForKernelSplit`，load_l1_to_l0.h）：不重搬 B1，直接用 Load2d 的 `mStartPosition` 从 B1 全载缓存里跳到当前子核的行起点：

```
mStartPosition = ((splitHk−1)×strideH×Wk + (splitWk−1)×strideW + (splitHIndex×Wk + splitWIndex)) × blockBaseN
```

非全载时 B 的 GM offset 由块级 `CalcBlockKSOffset` 计算（`kSCoreIdx × kernelSplitStrideB_`，NDHWC 下 = Wk×Cin）。

### 4.3 A 矩阵装载（CalcLoadToA1Dn2NzParams4KernelSplit）

与内积模板的最大差异：**A1 全载、连续、无洞**：

```
dnNum=1; nValue = curHoSize × realWo;  dstNzNStride=1;  dstNzMatrixStride=0   // 一段连续 NZ
```

- `realWo` 修正：反向 pad=0 且子核 subPad<0 时跳过脏数据（woOffset 调整、realWo−−）；负 pad 场景按子核 leftCrop/rightCrop 裁剪，W 不连续时退化成逐行搬（`dnNum=curHoSize, srcDnMatrixStride=Wo`）。
- `CalcCurHoSize4KernelSplit`：最后一个 batch/depth 尾块防越界（dn2nz 的 howo 总偏移超界时收缩 curHoSize）。
- strideH 的处理：kernel split 后等效 strideH=1，但 **dedy 源行仍是隔行取的**吗？——不是。相位面 `(rh, rw)` 的第 j 行 dx 对应 dedy 第 `j + something` 行：由于子核等效 stride=1，dedy 行连续（`srcDnMatrixStride=0`），stride 的影响完全被相位面拆分吸收。

### 4.4 MMAD 与 L0C 输出（LoadL0c2OutForKernelSplitHW）

- `CalcMatrixByteSize`（HW 分支）：`aMatrixByteSize = hoSize×Wo×channelSize×A字节`（连续），B 全载时 `bMatrixByteSize = baseN×channelSize×splitHkWk×B字节`。
- MMAD 路径完全复用内积模板（`ComputeForNoTilingHWk → ComputeForKIter`），只是 K 更短、A1/B1 全载（`ComputeL0AForKernelSplit/ComputeL0BForTQueData` 的 isLoad/isFree 全载标志控制 DeQue/FreeTensor 时机：A1 在最后一个相位用完才 Free，B1 在 dk>1 时跨 dk 驻留）。
- **L0C→UB/GM 分三段对齐搬运**（`LoadL0c2OutForKernelSplitHW`）：tiling 按 splitWi 切 M 时无法保证切在完整相位行上，UB 指令又要求 16 元素（32B）对齐，所以把输出行切成 head（对齐尾巴）+ mid（整行，`dnNum=midHi` 循环）+ tail 三段，每段独立 AlignUp 后 fixpipe；`wsDstOffset = hwSize×baseUseN×rearrangeWIndex`——**每个相位块在 UB/workspace 里按 rearrangeWIndex 分格存放**，凑齐 strideW 个相位后交给 AIV interleave。

### 4.5 输出 interleave 重排（Rearrange2Gm，AIV 侧）

```
UB 相位块0 [hwSize×baseN] ─┐
                            ├─ InterleaveKernelSplitNormal(交叉) → UB out 区（双份 VF 长度）
UB 相位块1 [hwSize×baseN] ─┘
→ DataCopyPad UB→GM：mid 段 blockCount=midHi、blockLen=Wi、dstStride=Wi（隔行直写原始 NCDHW）
   head/tail 段单独搬；kernel=1×1 时第二块为全零（InterleaveKernelSplit1x1 清 VF）
```

- `kSUseWorkSpace=1` 路径（UB 放不下 4 块）：L0C → fixpipe → GM(workspace，per-core 分片) → AIV `LoadWorkSpaceDataToUb`（MTE2）→ interleave → UB→GM；A1 的计算与 AIV 的重排通过 `FLAG_MTE2_VEC_ID/FLAG_FIXP_ID` 跨核事件握手（`CrossCoreCSeitVForKS/CWaitVForKS/VSeitCForKS/VWaitCForKS`），且事件以 PIPE_FIX/PIPE_MTE2/PIPE_V 三管道区分等待类型（workspace 方案 AIV 首指令是 MTE2）。
- `Rearrange2GmForL0cToWorkSpace`：baseUseN 过大时按 `UB_SIZE/(dataLen×4B)` 分 loopIter 轮，轮间用 `MTE3_MTE2` 事件串行化。

### 4.6 主循环同步（IterateAllForKernelSplit）

```
while (Iterate):                                  // AIC: 基本块 × 子核轮转
    rearrangeWIndex==0          → CrossCoreCWaitVForKS   // 等 AIV 完成上一行相位的重排（UB 可复用）
    GetTensorC (fixpipe L0C→UB/GM)
    rearrangeWIndex==last       → CrossCoreCSeitVForKS    // 通知 AIV：凑齐 strideW 个相位块了
    (AIV) rearrangeWIndex==last → CrossCoreVWaitCForKS → VecPostProcess(Rearrange2Gm) → CrossCoreVSeitCForKS
```

即 **AIC 每算完 strideW 个相位块，AIV interleave 一行**；AIC 写 UB 与 AIV 读 UB 用双向事件乒乓。kernel=1×1 特判：`rearrangeHIndex≠0` 的基本块整块跳过（第二个相位恒零），AIV 不做 interleave 直接搬。

### 4.7 块级调度（Conv3dDxKsBlock）

- **HW 模式**：`kSCnt=1`、`kSM_ = ceil(Hi/sH)×ceil(Wi/sW)`（相位面 M），直接复用 OSW 的 `CalBasicBlockCore`；子核轮转在 `dedx_.IterateAll → IterateAllForKernelSplit` 内部完成；输出 C offset 按 `curSingleCoreM = (singleCoreM/splitWi)×strideH×Wi` 换算（相位面索引 → 原始 dx 坐标）。
- **H 模式**：`kSCnt=strideH` 进 totalCnt；`CalBasicBlockCoreForSplitH` 解码 `kSCoreIdx`，相位恢复 `kernelIdx = (kSCoreIdx + padUp%sH) % sH`；`splitBaseHk=ceil(Kh/sH)` 与 `splitTailHk=Kh/sH` 二选一注入 `SetSingleShapeParams(curSplitHk, curBackpropPadUp)`；`ReCalcMInfo`：`kSTailIdx = Hi%sH ≠ 0` 时尾相位的 mCnt 变小（`kSTailM_ = (Hi/sH)×Wi`），越界的基本块 `continue` 跳过。

## 5. 三个模板的关系图

```
InnerProduct(101)  ←  KernelSplit(98)  ←  KernelSplitFullLoad(97)
     兜底                 H/W 相位拆分          + Cout 全载（kSCoutFullLoad）
                          ↓ 复用
              InitBaseMNK/AdjustBaseMNK/CalStepK/LadderMatch/
              EqualL1MatchStepMNKCore/IsHkWkAligned/CalcBL1Size/
              SetSingleCoreInfoCore/SetCommonTilingData
```

选型顺序（优先级小者优先）：kernel_split_fullLoad → kernel_split → fullLoad → small_kernel → small_shape → inner_product。

## 6. 可复用要点（best practice 素材）

1. **适用域判定**（直接可抄的准入表）：stride≥2（HW 模式当前限 strideH=strideW=2、kernel 1~4）、dilation=1、groups=1、dedy/y=NCDHW、CinG/CoutG≥16、Wi≥12（HW）/≥32（H）、pad 对称、shape 足够大（M≥256 或 cout1G>1）。
2. **相位数学**：子核 = ceil(K/s)×ceil(K/s)，4 个（stride² 个）相位块的 splitHkList/splitWkList 十字切法；起始相位 = pad % stride；奇数 Wi 的 padRight+1 修正。
3. **每子核独立 backprop pad**（CalcSubKernelBackpadBegin/End 公式），Load3D padList 按 subPadList 填。
4. **B1 全载 + mStartPosition 选行**：子核切换不重搬 B1，用 Load2d 起点跳相位；非全载用 `kernelSplitStrideB` 平移 GM offset。
5. **A1 全载连续化**：拆分后 dstNzNStride=1/dnNum=1，MTE2 有效带宽恢复 ×stride²。
6. **输出 interleave 管线**：L0C→UB 三段对齐 fixpipe（head/mid/tail）→ 相位块按 rearrangeWIndex 分格 → AIV Interleave → DataCopyPad 隔行直写；UB 不足 4 块时走 workspace 中转（kSUseWorkSpace）。
7. **AIC↔AIV 双向事件**：`CWaitV/CSeitV/VWaitC/VSeitC` 四原语 + PIPE_FIX/PIPE_MTE2/PIPE_V 管道区分；每 strideW 个相位握手一次。
8. **baseK 双整除约束**（splitHkWkC0 与 subSplitHkWkC0 的公倍数）保证任意子核完整进 L0B；kh=3 的混合子核需 stepKa 对齐。
9. **尾相位处理**：Hi/Wi 不整除 stride 时尾相位 M 缩小（ReCalcMInfo/RecalcBaseUseMForKernelSplit）、HoIdx 补偿（bpPadUp=2）、1×1 kernel 的零相位块直接跳过。
