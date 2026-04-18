# Conv3dTranspose NCDHW UB Bias 验证方案

## 背景

当前 `conv3dtranspose` 对应的 `conv3d_backprop_input_v2` 在带 bias 的场景下，通常由外部额外拼接 `Add` 算子完成 bias 融合。

仓内虽然已有一套偏向 `5102` 的 bias 通路，基于 BT/C2 初始化 MMAD 的 `cmatrix`，但该方案与当前目标验证范围不完全匹配：

- 和 `5102` 特定实现强绑定
- 涉及 `isBiasFullLoad`、`FullLoadBias`、`LoadBiasToBT`、BT resident 生命周期等逻辑
- 在 `output_padding`、kernel split 等组合场景下，改动和验证面较大

因此本次先做一版更小、更容易验证的方案：

- 不复用 BT bias resident 方案
- 只在输出写回前做 UB 上的 bias add
- 只补 `NCDHW` 输出格式
- 只覆盖 `LoadL0c2Gm` 主路径

## 目标

实现 `conv3d_backprop_input_v2` 在 `NCDHW` 输出格式下的内置 bias 验证路径：

- bias 由 kernel 直接读取
- 在 `LoadL0c2Gm -> LoadL0c2OutForNz2Dn -> LoadL0c2GmForNz2Dn` 路径中完成 UB add
- 输出地址计算、output padding 行为、原有 GM 写回语义保持不变

## 非目标

本次不覆盖以下场景：

- `kernelSplitMode == TPL_SPLIT_KERNEL_H`
- `kernelSplitMode == TPL_SPLIT_KERNEL_HW`
- `NDHWC` 输出格式
- 复用 `BT` 初始化 bias 的方案
- full load / non-full-load bias resident 优化
- 量化场景与 scale 联合路径
- 性能最优实现

## 方案边界

### 输入约束

- 输出格式：`NCDHW`
- bias 先按一维向量处理
- bias 长度等于输出通道 `cin`
- 第一版 bias dtype 收敛为 `float`

### 代码路径

只改主路径：

1. host 侧放开 bias 输入校验
2. kernel 入口层透传 bias GM
3. `LoadL0c2GmForNz2Dn` 改为：
   - `L0C -> UB(float)`
   - `bias GM -> UB(float)`
   - UB 中按 channel 广播做 `Add<float>`
   - 若目标类型不是 `float`，则在 UB 中 `Cast`
   - `UB -> GM`

## 设计原则

### API 使用约束

遵循 `ascendc-api-best-practices`：

- GM/UB 非对齐搬运统一使用 `DataCopyPad`
- 不使用 `GlobalTensor::GetValue/SetValue`
- 广播加法使用 `BinaryRepeatParams`
- `src1RepStride = 0` 表示 bias 按 channel 广播
- 避免一次性超出 `repeatTimes <= 255` 约束

### 最小侵入

- 不改原有 `dstOffset` 计算
- 不改 output padding 相关索引逻辑
- 不改原有 splitDk workspace 语义
- 无 bias 时保持原路径不变

## 改动文件

### 1. host 输入校验

文件：

- `conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_input_context_utils.cpp`

改动：

- 去掉 `cannot support bias` 的直接拒绝
- 改为最小合法性校验：
  - bias 可为空
  - 若存在，则要求一维
  - shape 长度等于 `cin`
  - dtype 为 `float`

### 2. kernel bias 透传

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_intf_base.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

改动：

- 去掉 `SetBias`、`biasGm_`、`offsetBias_`、`CalcBiasOffset()` 的 `5102` 编译保护
- 保持按 `biasFormat != FORMAT_MAX` 控制是否启用 bias
- 不启用 BT bias resident 路径，仅保留 bias GM 透传能力

### 3. NCDHW 主路径 UB bias add

文件：

- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`

改动：

- 新增 `NCDHW` 验证版 helper：
  - `LoadBiasToUbForNz2Dn`
  - `AddBiasInUbForNz2Dn`
  - `CopyUbBiasOutToGmForNz2Dn`
- 在 `LoadL0c2GmForNz2Dn` 中新增 bias 分支：
  - 有 bias 且非 splitDk 且非 quant 时走 UB add 路径
  - 否则保持原 fixpipe 直写路径

## 关键实现说明

### UB 布局

复用现有 `vecBuf_` 作为临时 UB：

- 前半段存 `baseM * baseN` 的输出 tile
- 后半段存 `baseN` 个 bias

这样可以避免新增 resident queue/buffer 生命周期管理。

### 广播方式

输出 tile 视为 `[baseM, baseN]`：

- `baseN` 是 channel 维
- bias 向量长度为 `baseN`
- 对每一行做一次 broadcast add

### 与 output padding 的关系

本方案不修改：

- `ComputeDstOffset`
- `curDinIdx_ / curML0Idx_ / curCinStartIdx_`
- `baseUseM_ / baseUseN_`

因此 output padding 相关行为仍由原有地址逻辑决定，bias add 只是写回前的一步数值处理。

## 风险

### 1. UB 容量风险

验证版复用 `vecBuf_`，需要保证：

- `baseM * baseN * sizeof(float) + baseN * sizeof(float)` 不超过当前可用 UB 片段

若 UB 不足，需要后续再拆分 tile 或独立申请 bias UB。

### 2. repeat 参数风险

广播加 bias 使用 `BinaryRepeatParams` 时，需要按 `baseM` 和 `baseN` 分块，避免：

- `repeatTimes > 255`
- 单次 `mask` 超上限

### 3. dtype 范围

第一版 bias 只建议验证：

- `DstT = float`
- `DstT = half`
- `DstT = bfloat16_t`

`int8/fp8` 场景后续再看量化路径是否需要独立处理。

## 验证建议

优先验证以下用例：

1. `NCDHW + no output_padding + float bias`
2. `NCDHW + output_padding != 0 + float bias`
3. `NCDHW + cin tail`
4. `NCDHW + batch tail`
5. `NCDHW + Dst=float/half/bfloat16`

暂不在第一轮验证：

1. `kernelSplitH/HW`
2. `NDHWC`
3. quant/scale 路径
4. group 复杂尾块组合

## 后续演进

若该验证方案可行，下一步可以考虑：

1. 扩展到 `splitDk`
2. 扩展到 `kernelSplitH/HW`
3. 评估是否复用现有 BT bias resident 做性能优化
4. 扩展到 `NDHWC`
