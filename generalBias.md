# Conv3DTransposeV2 Bias 融合最小可落地改动清单

## 1. 目标与边界

目标：让 Conv3DTransposeV2 的 bias 融合在 arch35 可稳定落地，且不出现 host 与 kernel 双加 bias。

边界：本清单只覆盖“最小可上线改动”，不做大规模重构，不引入新的宏体系。

---

## 2. 必须改（P0）

### P0-1 仅扩展 **bias 相关** 的 5102 宏保护（不要全局替换）

> 原则：`#if (__NPU_ARCH__ == 5102)` 只能改到“确实是 bias 功能”的位置。  
> 像 cross-core 同步、vec_transpose、task type 这类架构差异逻辑不在本次改动范围。

#### 2.1 需要扩展到 `(3510 || 5102)` 的 bias 关键点

1. `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h`
- `Init` 中 `biasGm_.SetGlobalBuffer`
- `Process` / `ProcessGroup` 中 `dedx_.SetBias`
- `biasGm_`、`offsetBias_`、`CalcBiasOffset`

2. `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_intf_base.h`
- `SetBias` 接口声明与实现入口

3. `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h`
- `DECLARE_IMPL(... SetBias ...)`

4. `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`
- `DECLARE_CHECK_IMPL(SetBias)`
- `InitBiasTque`
- `IterateAll` 里的 `FullLoadBias` 与对应 `FreeTensor`
- `End` 里的 `biasL1Que_/biasBTQue_` 事件释放

5. `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_common_func.h`
- `ComputeBTBias`
- 非 full-load 路径的 `biasBTQue_.FreeTensor`
- `ComputeForKIter` 中 bias 加载调用点

6. `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`
- `MmadLocal` 的 bias BT(C2) 融合分支
- `FullLoadBias`
- `LoadBiasToBT`

7. 漏改补齐（当前方案缺失但实际会走到）
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h`
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h`

这两处也有 `biasGm_.SetGlobalBuffer` / `dedx_.SetBias` 的 5102 宏保护，必须同步扩展。

---

### P0-2 修复 Split-D 路径重复“首 Dk”判定

文件：
- `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

现状问题：
- `ComputeForNoTilingHWk` 内部固定 `bool isFirstDk = true;`
- 在 `ORDER_K + enableSplitDk_` 下，每次 iterate 都会把当前 Dk 分块当作“首 Dk”

最小修复：
- 将初始化改为：

```cpp
bool isFirstDk = (self->ctx.curDkIdx_ == 0);
```

这样 `CalcParamsMmad(kPos == 0 && isFirstDk)` 才会只在全局首个 Dk 分块触发 bias 初始化。

---

### P0-3 去掉 host 侧 double-add 风险（kernel 融合后）

1. `conv/convolution_forward/op_host/op_api/convolution.cpp`
- `Conv3DTransposeV2` launch 参数从
  - `OP_INPUT(inputSize, input, weight, nullptr, nullptr)`
- 改为
  - `OP_INPUT(inputSize, input, weight, bias, nullptr)`

2. `conv/convolution_forward/op_host/op_api/aclnn_convolution.cpp`
- 在 `ConvTransposed3dImpl::ProcessBias` 中增加“是否已由 kernel 融合 bias”的判定；
- 若已融合则跳过 `l0op::Add`，未融合保留原路径（兼容旧路径）。

> 推荐保守策略：条件跳过，不直接硬删 `Add`。

---

### P0-4 打通 Conv3DTransposeV2 arch35 dispatch（含 5102）

1. `conv/conv3d_transpose_v2/op_kernel/conv3d_transpose_v2.cpp`
- include + dispatch 条件从仅 `3510` 扩展到 `(3510 || 5102)`。

2. `conv/conv3d_transpose_v2/op_kernel/arch35/conv3d_transpose_v2_arch35.h`
- `KERNEL_TASK_TYPE_DEFAULT` 对 5102 的映射按现网策略确认后补齐。

---

## 3. 应该改（P1）

### P1-1 放开 inner product tiling 的 bias full-load SoC 限制

文件：
- `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp`

最小改法：
- `UpdateIsBiasFullLoad` 中移除 `if (!IsSocVersionFuse(context_)) { ... return; }`
- 按 BT/L1 容量继续计算 `isBiasFullLoad`

注意：
- `conv_backprop_input_context_utils.cpp` 里 `GetFusionMode` 等 `IsSocVersionFuse` 逻辑先不动，避免扩大影响面。

---

## 4. 暂不改（本轮删除项）

以下内容从本轮最小清单删除，避免引入高风险：

1. 全局替换所有 `#if (__NPU_ARCH__ == 5102)`
- 原因：会误伤架构时序/同步路径（例如 `conv3d_backprop_input_v2_vec_transpose.h`、`conv3d_bp_util.h`、`conv_bp_sub_func_mix.h`）。

2. 大范围重构 `DTYPE_BIAS` 策略
- 原因：涉及 `L0cT`、Fixpipe、量化链路，验证面过大。
- 本轮仅做“最小闭环”；类型策略作为后续专题。

3. ENLARGE group 的 bias offset 重写
- 当前先用用例验证，不在本轮直接改公式。

---

## 5. 最小验收用例（必须过）

1. 3510 + Conv3DTransposeV2 + bias（NCDHW）
- 输出与“旧路径 host add”数值一致；无双加。

2. 5102 回归 + bias
- 与改动前结果一致（回归）。

3. 无 bias 场景
- `FORMAT_BIAS == FORMAT_MAX` 路径不受影响。

4. `ORDER_K + enableSplitDk_ + bias`
- 验证 bias 仅在全局首 Dk 生效。

5. group > 1（含 kernel-split/rowc）
- 验证新增补齐文件路径不漏加 bias。

---

## 6. 实施顺序（建议）

1. 先做 P0-1 + P0-2（kernel 内闭环）
2. 再做 P0-3（host 去重）
3. 再做 P0-4（dispatch）
4. 最后做 P1-1（tiling full-load 放开）

这样每一步都可独立回归，问题定位最小化。
