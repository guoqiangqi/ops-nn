# 1x1 Kernel Split Bias 场景适配思路

本文记录 `Conv3DBackpropInputV2` arch35 `Conv3DDXV2KernelSplitTiling` 中 1x1 filter kernel split 支持 bias 的修改方案。当前先作为设计文档，不包含源码修改。

## 背景

当前 1x1 filter 走 `KERNEL_SPLIT_HW` / `TPL_SPLIT_KERNEL_HW` 分支，但 host 侧 `CheckKernelSplitHW11Enable` 明确拦截 bias:

```cpp
// 有 bias 场景暂不支持 1*1 kernel 拆分
if (hasBiasFlag_) {
    return false;
}
```

kernel 侧已有 bias 处理能力，普通有效计算路径会通过 `Compute<Intf, true>` 在第一次 MMAD 时从 BT buffer 初始化 C 矩阵；全 0/无有效计算场景也已有 `NoNeedComputeHandle -> ComputeForBias` 兜底逻辑，用零 A/B 做一次 MMAD，把 bias 写入输出 block。

1x1 kernel split 当前不支持 bias 的核心原因不是缺少 bias 基础设施，而是 1x1 特化逻辑会跳过 stride=2 产生的空洞 lane，并在输出重排时把第二个 W lane 补 0。无 bias 时这是正确的；有 bias 时这些空洞位置应补 bias。

## 现有 1x1 Kernel Split 流程

1x1 HW split 的 kernel 入口是:

- `conv3d_backprop_input_v2_arch35.h`
- `kernelSplitMode != TPL_NO_SPLIT_KERNEL`
- 实例化 `Conv3dDxKsBlock<..., TPL_SPLIT_KERNEL_HW, ...>`

HW split 初始化在 `InitParamsForKernelSplitHW` 中完成。对 `wk=1, hk=1, strideH=strideW=2`，子 kernel 列表近似为:

- `splitWkList = [1, 0, 1, 0]`
- `splitHkList = [1, 1, 0, 0]`

也就是说只有 `rearrangeHIndex=0, rearrangeWIndex=0` 对应真实 1x1 卷积计算，其余 lane 都是 stride 空洞。

当前 1x1 特化点:

1. `ProcessKernelSplitIteration`
   - 调用 `IterateForKernelSplit` 推进到下一个 lane。
   - 如果 `hk == 1`，直接 `return true`，不再调用 `Compute`。
   - 结果: 后续 W/H lane 没有 L0C 结果。

2. `IterateAllForKernelSplit`
   - `isKernel1x1 && rearrangeHIndex != 0` 时直接 `continue`。
   - AIC 侧只有 `!isKernel1x1 || rearrangeWIndex == 0` 时才 `GetTensorC`。
   - AIV 侧只在 `rearrangeWIndex == lastRearrangeW` 时 `VecPostProcess`。

3. `InterleaveUbOutForKernelSplit`
   - `wk == 1 && hk == 1` 时不读取第二块结果。
   - 直接把第二个寄存器 duplicate 为 0，再与第一块 interleave。

无 bias 时，上述逻辑把 stride=2 空洞补 0，是合理的。bias 场景下，需要把这些空洞补成 bias。

## 修改目标

适配后，1x1 kernel split 有 bias 时:

- host 侧允许 1x1 bias case 准入。
- 真实 lane `H0/W0` 保持原有 `Compute<Intf, true>`，输出 `conv + bias`。
- 空洞 lane `H0/W1`、`H1/W0`、`H1/W1` 不做真实卷积，但调用 bias-only 计算，让输出 block 为 bias。
- 输出重排不再把第二个 W lane 补 0，而是 interleave 两个已经准备好的 lane。
- 无 bias 场景保持现有行为，不引入额外计算。

## Host 侧修改思路

修改文件:

- `op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.cpp`

建议改动:

1. 删除或放开 `CheckKernelSplitHW11Enable` 中的 bias 拦截:

```cpp
// 删除:
if (hasBiasFlag_) {
    return false;
}
```

2. 保留其他 1x1 准入条件:

- `M > 256`
- 原始任务量能分满核
- `cin_g > 32 && cout_g > 32`
- L0AB 小 shape 不准入
- fullLoad 更优 case 不准入
- `dedx_h <= dedx_w`
- `dedx_cin_g <= dedy_cout_g`
- 后续 `dedx_w >= 12` 等 `CheckShapeConditions` 限制

3. 不建议为了 bias 新增 tiling key。

原因: bias 是否存在已经通过 `dedx_.Init(..., hasBias_)` 和 runtime `hasBias_` 控制；kernel 模板参数不需要区分 bias/no-bias。

## Kernel 侧修改思路

### 1. 让 1x1 空洞 lane 做 bias-only 计算

修改文件:

- `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

目标函数:

- `ProcessKernelSplitIteration`

现状:

```cpp
if (unlikely(self->ctx.tiling_->hk == 1)) {
    return true;
}
```

建议改为:

```cpp
if (unlikely(self->ctx.tiling_->hk == 1)) {
    if (unlikely(hasBias)) {
        self->ctx.needComputeFlag_ = false;
        Compute<Intf, true>(self);
    }
    return true;
}
```

含义:

- 对 1x1 的后续 lane，不做真实卷积。
- 有 bias 时显式走 `Compute` 的 no-compute 分支。
- `Compute` 发现 `needComputeFlag_ == false` 后进入 `NoNeedComputeHandle<Intf, true>`。
- `NoNeedComputeHandle` 内部调用 `ComputeForBias`，使用零 A/B 和 bias BT 初始化 L0C，生成 bias-only block。

也可以直接调用 `NoNeedComputeHandle<Intf, true>(self)`，但通过 `Compute` 入口更贴近现有流程，复用 `ComputeStart/ComputeEnd` 的封装，风险更低。

### 2. bias 场景不要跳过 H 空洞 lane

修改文件:

- `op_kernel/arch35/convolution_3d_backprop/conv3d_bp_kernel_split_func.h`

目标函数:

- `IterateAllForKernelSplit`

现状:

```cpp
if (unlikely(isKernel1x1 && self->ctx.rearrangeHIndex_ != 0)) {
    continue;
}
```

建议改为:

```cpp
if (unlikely(isKernel1x1 && !hasBias && self->ctx.rearrangeHIndex_ != 0)) {
    continue;
}
```

含义:

- 无 bias: 保持原逻辑，H 空洞直接跳过。
- 有 bias: H 空洞也需要写 bias，因此不能跳过。

### 3. bias 场景 W 空洞 lane 也要 GetTensorC

同一函数中现状:

```cpp
if (!isKernel1x1 || self->ctx.rearrangeWIndex_ == 0) {
    self->template GetTensorC<sync>(output, enAtomic);
}
```

建议改为:

```cpp
if (!isKernel1x1 || hasBias || self->ctx.rearrangeWIndex_ == 0) {
    self->template GetTensorC<sync>(output, enAtomic);
}
```

含义:

- 无 bias 1x1: 仍只保存真实 W0 lane，W1 由 vector 侧补 0。
- 有 bias 1x1: W1 lane 已通过 bias-only `Compute` 生成 L0C，需要 `GetTensorC` 保存到 UB/workspace 的第二块区域，供后续 interleave 使用。

### 4. bias 场景 interleave 不再补 0

修改文件:

- `op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_mix.h`

目标函数:

- `InterleaveUbOutForKernelSplit`

现状:

```cpp
bool kernelFlag1 = (self->ctx.tiling_->wk == 1 && self->ctx.tiling_->hk == 1);
...
if (likely(!kernelFlag1)) {
    // 读取 src0/src1 后 interleave
} else {
    // src1 duplicate 0 后 interleave
}
```

建议改为:

```cpp
bool kernelFlag1 = (self->ctx.tiling_->wk == 1 && self->ctx.tiling_->hk == 1 && !self->ctx.hasBias_);
```

含义:

- 无 bias 1x1: 继续用 zero lane。
- 有 bias 1x1: `src1` 已经由 `GetTensorC` 写入 bias-only 结果，按普通路径读取 `src0/src1` 并 interleave。

### 5. workspace 路径读取第二块的条件也要考虑 bias

同文件目标函数:

- `LoadWorkSpaceDataToUb`

现状:

```cpp
if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1) {
    // 搬第二块
}
```

建议改为:

```cpp
if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1 || self->ctx.hasBias_) {
    // 搬第二块
}
```

含义:

- 无 bias 1x1: workspace 只搬真实第一块，第二块由 vector duplicate 0。
- 有 bias 1x1: workspace 中第二块是 bias-only 结果，必须搬回 UB 参与 interleave。

## 预期执行流

以 `strideH=strideW=2, kernel=1x1, hasBias=true` 为例:

1. 第一次 `Iterate`
   - `rearrangeHIndex=0, rearrangeWIndex=0`
   - 正常 `Compute<Intf, true>`
   - `GetTensorC` 保存真实 lane: `conv + bias`

2. 第二次 `Iterate`
   - `rearrangeHIndex=0, rearrangeWIndex=1`
   - `ProcessKernelSplitIteration` 触发 bias-only `Compute`
   - `GetTensorC` 保存 W 空洞 lane: `bias`
   - AIV `VecPostProcess` interleave W0/W1，写出偶数行

3. 第三次 `Iterate`
   - `rearrangeHIndex=1, rearrangeWIndex=0`
   - bias-only `Compute`
   - `GetTensorC` 保存 H 空洞的 W0 lane: `bias`

4. 第四次 `Iterate`
   - `rearrangeHIndex=1, rearrangeWIndex=1`
   - bias-only `Compute`
   - `GetTensorC` 保存 H/W 空洞 lane: `bias`
   - AIV `VecPostProcess` interleave W0/W1，写出奇数行

最终输出:

- 原本真实反卷积采样点: `conv + bias`
- stride 插入的空洞点: `bias`

## 测试建议

### Host tiling UT

新增或调整 case，验证 1x1 + bias 能选择 kernel split:

- `kernel_h = kernel_w = 1`
- `stride_h = stride_w = 2`
- `dilation_h = dilation_w = 1`
- `pad` 上下/左右对称
- `outBackpropFormat = yFormat = NCDHW`
- `filterFormat = NCDHW` 或 `NDHWC`
- `dedx_h * dedx_w > 256`
- `batch_n * dedx_d * ceil(M/256) * ceil(N/256) > coreNum`
- `dedx_cin_g > 32`
- `dedy_cout_g > 32`
- 带 bias

期望:

- `enableSplitKernelFlag == true`
- `kernelSplitMode == KERNEL_SPLIT_HW`
- `kSCoutFullLoad == false`

### ST / 精度用例

建议至少覆盖:

1. 偶数 W/H
   - 验证真实点 `conv + bias`，空洞点 `bias`。

2. 奇数 W
   - 覆盖现有 `curWi + 1`、head/mid/tail 搬运和奇数 W 避让逻辑。

3. workspace 路径
   - 选择 `curL0cSize > ub_size` 或 `curWi % 16 != 0` 的 shape，验证 `kSUseWorkSpace=1` 时第二块 bias-only 数据能正确搬回 UB。

4. no-bias 回归
   - 同 shape 去掉 bias，确认空洞点仍为 0，性能路径不额外计算 bias-only lane。

5. filter format 覆盖
   - `NCDHW`、`NDHWC` 至少各一组。1x1 不走 vec transpose，但 filter offset 和 layout 仍应回归。

## 风险点

1. `computeBiasOnce_` 状态
   - `Iterate` 开头已有 `hasBias && !enableSplitK_` 时重置 `computeBiasOnce_ = false`。
   - bias-only lane 需要每个 lane 都重新生成 bias，依赖该重置逻辑。
   - 实现后要重点确认 `ComputeForBias` 不会因为 `computeBiasOnce_` 未复位而被跳过。

2. fullLoad bias buffer 释放
   - `IterateAll` 外层已有 `fullLoadBiasFlag_ / freeBiasFlag_` 和 `FreeBiasTensor` 逻辑。
   - 新增 bias-only lane 不应改变 bias L1 buffer 生命周期。

3. AIC/AIV 同步
   - 现有 1x1 无 bias 只在 W0 `GetTensorC`，W1 `VecPostProcess`。
   - 有 bias 后 W1 也 `GetTensorC`，需要保留 `rearrangeWIndex==0` 等待、`lastRearrangeW` set/wait 的跨核同步语义。

4. UB/workspace 双路径
   - 直接 UB 路径需要 interleave 读到第二块 bias。
   - workspace 路径需要 `LoadWorkSpaceDataToUb` 搬第二块，否则 interleave 会读到脏数据。

## 建议修改顺序

1. kernel 侧先增加 1x1 + bias 的 bias-only 计算和重排行为。
2. host 侧再放开 `CheckKernelSplitHW11Enable` 的 bias 拦截。
3. 加 host tiling UT，确认能准入。
4. 加 ST/精度用例，重点看 stride 空洞是否为 bias。
5. 回归 no-bias 1x1，确认空洞仍为 0。

## 结论

1x1 kernel split bias 适配不需要新增模板 key，也不需要新增 bias 数据通路。核心改动是: host 侧放开 1x1 bias 准入；kernel 侧在 1x1 被跳过的 H/W lane 上复用现有 `ComputeForBias` 生成 bias-only block，并让输出重排读取真实的第二 lane，而不是继续补 0。
