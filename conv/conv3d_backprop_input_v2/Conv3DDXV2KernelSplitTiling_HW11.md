# Conv3DDXV2KernelSplitTiling 1x1 Kernel Split 分支说明

本文梳理 `Conv3DBackpropInputV2` 在 arch35 上 `Conv3DDXV2KernelSplitTiling` 模板的准入逻辑，重点说明 `CheckKernelSplitHW11Enable` 对 1x1 filter 的额外限制，以及 kernel 侧 `TPL_SPLIT_KERNEL_HW` 分支的触发和实现流程。

## 代码索引

- Tiling 模板: `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.cpp`
- Tiling 模板声明: `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.h`
- arch35 kernel 入口: `op_kernel/arch35/conv3d_backprop_input_v2_arch35.h`
- kernel split block: `op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h`
- kernel split 高阶 API 扩展: `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h`
- HW split 输出重排: `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_mix.h`

## Host 侧整体准入顺序

`Conv3DDXV2KernelSplitTiling::GetShapeAttrsInfo` 先限定平台，只在 DAV_3510 或 fuse soc 场景继续，然后调用 `GetPublicShapeAttrsInfo` 收集公共 shape/attr，最后用 `CheckKernelSplitEnable` 决定 `tilingRunInfo_.enableSplitKernelFlag`。如果为 false，该模板的 `IsCapable` 会失败，调度会落到其他 tiling 模板。

`CheckKernelSplitEnable` 的准入顺序是:

1. `CheckDtypeCompatibility`
   - 非 fuse 架构只支持 `groups == 1`。
   - fuse 架构下，普通 dtype 仍要求 `groups == 1`。
   - `out_backprop=FP16` 且 `filter=INT8` 的 A16W8 只允许 `groups > 1 && enlarge == 1` 的特殊 group no-enlarge 路径。

2. `CheckBasicConstraints`
   - `dilation_h == 1 && dilation_w == 1`。
   - filter format 只支持 `NCDHW` 或 `NDHWC`。
   - pad 必须上下、左右对称，即 `pad_u == pad_d && pad_l == pad_r`。

3. `CheckShapeValue`
   - 非 A16W8 group no-enlarge 场景下，若 `dedx_h * dedx_w < 256` 且 `dedy_cout1_g == 1`，认为小 shape 拆分收益不足，不准入。

4. `offsetX`
   - `offsetX != 0` 直接不支持 kernel split。

5. 先尝试 `TryKernelSplitHW`，失败后才尝试 `TryKernelSplitH`。

## HW Split 通用准入

1x1 filter 走的是 `TryKernelSplitHW`，不是 `TryKernelSplitH`。

`TryKernelSplitHW` 的通用条件:

- `outBackpropFormat == NCDHW` 且 `yFormat == NCDHW`。代码注释说明，UB 重排后搬出 GM 时需要 32B 对齐，其他格式当前无法实现。
- `stride_h == 2 && stride_w == 2`。
- `kernel_h == kernel_w` 且 kernel size 只支持 1、2、3、4。
- 调用 `SetParamForKernelSplit(false)`，按 HW split 方式设置:
  - `splitHiWi = ceil(dedx_h / stride_h) * ceil(dedx_w / stride_w)`。
  - `maxSplitKh = ceil(kernel_h / stride_h)`。
  - `maxSplitKw = ceil(kernel_w / stride_w)`。
  - `splitHkWkC0 = maxSplitKh * maxSplitKw * c0`。
  - 如果 `dedx_w` 不能整除 `stride_w`，会把 `curWi` 加 1，用来保证后续输出重排正确。
- `CheckKernelSplitHWEnable` 进一步限制:
  - 非 A16W8 group no-enlarge 时，`cin_g == 1 && cout_g == 1 && kernel=2x2` 不准入。
  - `dedx_w` 为奇数且大于 512 不准入。
  - `IsBaseShapeFitKernelSplitHW(256)` 必须通过。
  - 通过后设置 `kernelSplitMode_ = KERNEL_SPLIT_HW`。

## 1x1 Filter 额外准入

`CheckShapeConditions` 检测到 `kernel_h == 1 && kernel_w == 1` 时，会调用 `CheckKernelSplitHW11Enable`，并强制 `kSCoutFullLoad_ = false`。因此 1x1 分支即使满足 HW split 的通用 stride/format 条件，也必须再满足下面这些经验和资源条件。

`CheckKernelSplitHW11Enable` 的条件可以归纳为:

1. 不支持 bias
   - `hasBiasFlag_ == true` 直接返回 false。

2. M 方向必须足够大
   - `mValueForCheck = dedx_h * dedx_w`。
   - `mValueForCheck <= 256` 不准入。
   - 目的: M 太小时基本块数量和计算轮次不足，拆分收益不明显。

3. 原始任务量已经能分满核
   - `nValueForCheck = dedx_cin1_g * 16`。
   - `mCnt = ceil(mValueForCheck / 256)`。
   - `nCnt = ceil(nValueForCheck / 256)`。
   - `batchDepth = batch_n * dedx_d`。
   - 若 `batchDepth * mCnt * nCnt <= coreNum_`，不准入。
   - 目的: 优化前都分不满核时，kernel split 不会带来并行收益。

4. Cin/Cout 不能太小
   - `dedx_cin_g <= 32` 或 `dedy_cout_g <= 32` 不准入。

5. L0A/L0B 能一次容纳的“小 shape”不准入
   - `kValueForCheck = dedy_cout1_g * 32 / dtypeByteL0b_`。
   - 如果 `M*K*dtypeA <= l0_ab_size` 且 `N*K*dtypeB <= l0_ab_size`，说明不需要切块即可放入 L0AB，不准入。

6. 能走 fullLoad tiling 的用例不准入
   - 当 `kernel_d <= 1 && M > N && dedx_w <= 512` 时进入 fullLoad 候选判断。
   - 如果满足 MTE2 bound 或 Fixpipe bound 阈值，并且 `K * bestBaseN * dtypeB * 2 <= l1_size`，返回 false。
   - 目的: 这类 case 更适合 fullLoad tiling 模板。

7. 经验性能限制
   - `dedx_h > dedx_w` 不准入。
   - `dedx_cin_g > dedy_cout_g` 不准入。
   - 注释说明这是避免 MTE2 bound 性能恶化的经验判断。

8. 仍要满足 `CheckShapeConditions` 后续宽度限制
   - 因为 1x1 会把 `kSCoutFullLoad_` 置 false，所以还要求:
   - `dedx_w >= 12`。
   - 若 `dedx_w <= 16`，则 `splitHiWi > 256`。

## Tiling Key 到 Kernel 分支

准入成功后，host 侧会生成 tiling key:

```cpp
GET_TPL_TILING_KEY(loadB2Condition_, kernelSplitMode_, 0, true, 0)
```

其中 `kernelSplitMode_ == KERNEL_SPLIT_HW`，对应 kernel 模板参数 `kernelSplitMode == TPL_SPLIT_KERNEL_HW`。`SetTilingCondition` 还会把 `loadB2Condition_` 固定为 `B2_REVERSE_ONLY`，即 kernel split 默认只做 B2 逆序，不走转置。

`SetTilingData` 写入:

- `conv3DDxKSTiling.kSCoutFullLoad`
- `conv3DDxKSTiling.kSUseWorkSpace`
- `params.coreNum`

`UpdateWorkSpaceSize` 只对 `KERNEL_SPLIT_HW` 生效。若输出重排所需临时空间超过 UB，或 `curWi` 不是 16 对齐，则设置:

- `usrSpaceSizeForKernelSplit_ = curL0cSize * coreNum_`
- `kSUseWorkSpace_ = 1`

workspace 会在 `GetWorkspaceSize` 中追加。

## Kernel 入口流程

`conv3d_backprop_input_v2_arch35` 的流程:

1. 取用户 workspace 和 tiling data。
2. DAV_3510 下设置 `KERNEL_TYPE_MIX_AIC_1_2`。
3. 如需初始化输出，先执行 `Conv3dDxInitOutput`。
4. AIV 标量侧如果 `enableVecTrans` 为 true，先执行 `Conv3dDxVecTranspose`，把 NCDHW filter 转成 cube 更友好的临时布局。1x1 场景 host 侧显式要求 `kernel_d * kernel_h * kernel_w != 1` 才开 `enableVecTransFlag`，所以纯 1x1 不会走这个 vec transpose。
5. 只要 `kernelSplitMode != TPL_NO_SPLIT_KERNEL`，就实例化 `Conv3dDxKsBlock`。因此 1x1 HW split 会进入 `Conv3dDxKsBlock<..., TPL_SPLIT_KERNEL_HW, ...>`。

## Conv3dDxKsBlock 初始化和分核

`Conv3dDxKsBlock::Init` 做三件关键事:

- `InitTilingData` 读取公共 tiling 和 `conv3DDxKSTiling`。
- 如果有 vec transpose，filter GM 指向 workspace；否则直接指向原始 filter。
- 如果 `kernelSplitMode == TPL_SPLIT_KERNEL_HW && kSUseWorkSpace_`，把 `l0cOutWorkspace_` 绑定到剩余 workspace，用于 L0C 输出先落 GM 再由 AIV 重排。

`InitTilingData` 内部:

- `dedx_.SetKernelSplitParams(kSCoutFullLoad, kSUseWorkSpace)`，把 host 侧两个 KS 参数传给高阶 API 上下文。
- `singleShapeM/N/Din` 来自 tiling。
- 调用 `CalBasicBlockCnt` 计算任务总数。

HW split 的分核特点:

- `kSM_ = ceil(hi / strideH) * ceil(wi / strideW)`，也就是把输出 H/W 的偶数采样平面作为 M 方向任务。
- `kSCnt = 1`，不像 H split 那样把 strideH 作为额外核间维度。
- `nCnt = ceil(cinG / singleShapeN)`。
- `totalCnt = batch * group * dinCnt * mCnt * nCnt`。

## HW Split 子 kernel 初始化

高阶 API 在 HW split 路径会调用 `InitParamsForKernelSplitHW`:

- 起始子 kernel 由 pad 决定:
  - `splitWStartIndex = padLeft % strideW`
  - `splitHStartIndex = padUp % strideH`
  - `splitIndex = splitHStartIndex * strideW + splitWStartIndex`
- 子 kernel 数固定按 strideH * strideW 组织，当前 HW split 只支持 stride=2，因此最多 4 个子 kernel。
- 对 1x1 filter:
  - `splitWkList = [1, 0, 1, 0]`
  - `splitHkList = [1, 1, 0, 0]`
  - 只有 `splitIndex = 0` 对应真实 1x1 计算；其他 lane 要么 W 为 0，要么 H 为 0。
- `splitWi = ceil(wi / strideW)`，后续输出重排用它把 compact 的偶数采样平面映射回原始 `hi * wi`。
- `channelSize_`、`coutChannelSize_` 会按当前子 kernel 的 `splitHkWkList[0]` 重新折算。

## HW Split 迭代与 1x1 特化

主计算最终进入 `IterateAll`。当 `kernelSplitMode == TPL_SPLIT_KERNEL_HW` 时，不走普通 `VecPreProcess -> GetTensorC -> VecPostProcess`，而是转到 `IterateAllForKernelSplit`。

`IterateAllForKernelSplit` 的关键行为:

- 循环调用 `Iterate`。
- `Iterate` 第一次正常计算当前子 kernel。
- 后续迭代会调用 `ProcessKernelSplitIteration`，内部通过 `IterateForKernelSplit` 推进 `splitWIndex/rearrangeWIndex/splitHIndex/rearrangeHIndex`，并刷新:
  - `splitIndex`
  - `baseUseM`
  - `curHoSize`
  - `curStepKa/curStepKb`
  - `kIter/tailK`
  - `load3d_.filterW/filterH`

1x1 的特殊点有三个:

1. `ProcessKernelSplitIteration` 中，如果 `hk == 1`，推进到下一个 rearrange lane 后直接返回 true，不再调用 `Compute`。因此只有初始真实 1x1 lane 做 cube 计算。

2. `IterateAllForKernelSplit` 中:
   - 如果 `isKernel1x1 && rearrangeHIndex != 0`，直接 continue，跳过 H 方向另一个 lane。
   - AIC 侧只有 `rearrangeWIndex == 0` 时调用 `GetTensorC`。
   - AIV 侧只在 `rearrangeWIndex == strideW - 1` 时做 `VecPostProcess`。

3. 输出 interleave 时，`InterleaveUbOutForKernelSplit` 检测 `wk == 1 && hk == 1` 后，不读取第二块真实计算结果，而是把第二个寄存器 duplicate 为 0，再执行 interleave。这样可以把只计算出的一个 W lane 和补零 lane 交叉排列，满足 stride=2 的 dx 空洞位置写回需求。

## HW Split 输出重排

HW split 的 L0C 输出不是直接按普通布局写 GM，而是走专门的重排路径:

1. `LoadL0c2OutForKernelSplitHW`
   - AIC fixpipe 从 L0C 搬到 UB，或当 `kSUseWorkSpace_ == 1` 时先搬到 GM workspace。
   - `kSUseWorkSpace_` 用于处理 UB 不够或 W 对齐不满足的场景。

2. `Rearrange2Gm`
   - 若没有 workspace，直接在 UB 中 interleave 后搬到最终输出 GM。
   - 若使用 workspace，则 `Rearrange2GmForL0cToWorkSpace` 分段把 workspace 数据搬回 UB，interleave 后再搬到最终输出 GM。

3. `LoadUbToGmForKernelSplit`
   - 根据 `curMIdx`、`splitWi`、`rearrangeHIndex`、`curNIdx`、`curDinIdx` 计算最终 `y` 的 GM offset。
   - `DataCopyUbToGmForKernelSplit` 处理 head/mid/tail 三段 W 搬运，奇数 W 时会避开补齐位置。

对于 1x1，workspace 路径也有额外优化: `LoadWorkSpaceDataToUb` 只搬一块真实数据，因为第二块会在 interleave 阶段补零。

## 一句话结论

1x1 filter 的 kernel split 分支本质上是 `stride_h = stride_w = 2` 的 HW split 特化: host 侧用 `CheckKernelSplitHW11Enable` 过滤掉小 shape、分核不足、fullLoad 更优、MTE2 bound 风险等 case；kernel 侧只计算真实的 1x1 子 kernel，然后通过 AIV interleave 补零并重排回 stride=2 的 dx 输出布局。
