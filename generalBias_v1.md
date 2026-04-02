# Conv3DTransposeV2 Bias 融合 — 文件 + 行级修改清单 (v1)

> 基于 generalBias.md P0/P1 最小可落地方案，经代码逐行核实后生成。  
> 所有行号均为当前代码实际行号。  
> 宏扩展统一格式：`#if (__NPU_ARCH__ == 5102)` → `#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102))`

---

## P0-1: 扩展 bias 相关 5102 宏保护

### 文件 1: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2.h`

共 8 处 bias 相关 guard 需要扩展。

> **勘误**: v1 原稿中 1.3–1.8 的行号有误（内容描述正确但行号互相错位），下表为经代码核实后的正确行号。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 1.1 | **L24** | `#if (__NPU_ARCH__ == 5102)` | `DTYPE_BIAS int32_t` 默认定义 | 扩展为 `(3510 \|\| 5102)`。注意 3510 下 `DTYPE_BIAS` 默认值需与 L0C 类型匹配。如果 3510 的 L0C 也是 int32_t 则与 5102 相同，否则需讨论类型策略（**本轮最小改动建议保持 int32_t，后续专题处理类型差异**） |
| 1.2 | **L103-L108** | `#if (__NPU_ARCH__ == 5102)` | `biasGm_.SetGlobalBuffer((__gm__ biasType *)bias)` — Init 阶段设置 bias GM buffer | 扩展为 `(3510 \|\| 5102)` |
| 1.3 | **L148-L152** | `#if (__NPU_ARCH__ == 5102)` | Process 非 group 路径：`dedx_.SetBias(biasGm_[offsetBias_])` | 扩展为 `(3510 \|\| 5102)` |
| 1.4 | **L180-L185** | `#if (__NPU_ARCH__ == 5102)` | ProcessGroup group 路径：计算 `offsetBias_ = nCoreIdx_ * singleCoreCin + groupIdx * cinG` 后调用 `dedx_.SetBias(biasGm_[offsetBias_])` | 扩展为 `(3510 \|\| 5102)` |
| 1.5 | **L216-L218** | `#if (__NPU_ARCH__ == 5102)` | `GlobalTensor<biasType> biasGm_` 成员声明 | 扩展为 `(3510 \|\| 5102)` |
| 1.6 | **L234-L236** | `#if (__NPU_ARCH__ == 5102)` | `uint64_t offsetBias_ = 0` 成员声明 | 扩展为 `(3510 \|\| 5102)` |
| 1.7 | **L380-L387** | `#if (__NPU_ARCH__ == 5102)` | `CalcBiasOffset()` 函数定义：`offsetBias_ = nCoreIdx_ * singleCoreCin` | 扩展为 `(3510 \|\| 5102)` |
| 1.8 | **L404-L406** | `#if (__NPU_ARCH__ == 5102)` | `CalcBlockOffset()` 中调用 `CalcBiasOffset()` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 2: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_intf_base.h`

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 2.1 | **L82-L89** | `#if (__NPU_ARCH__ == 5102)` | `SetBias()` 接口方法：调用 `Local::call(this, bias)` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 3: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_impl_base.h`

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 3.1 | **L49-L51** | `#if (__NPU_ARCH__ == 5102)` | `DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetBias, Intf)` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 4: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

共 7 处 bias 相关 guard。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 4.1 | **L26-L28** | `#if (__NPU_ARCH__ == 5102)` | `DECLARE_CHECK_IMPL(SetBias)` | 扩展为 `(3510 \|\| 5102)` |
| 4.2 | **L393-L406** | `#if (__NPU_ARCH__ == 5102)` | `InitBiasTque()` 函数定义：分配 `biasL1Que_` 和 `biasBTQue_`，大小按 `isBiasFullLoad` 决定 | 扩展为 `(3510 \|\| 5102)` |
| 4.3 | **L454-L456** | `#if (__NPU_ARCH__ == 5102)` | `InitTque()` 中调用 `InitBiasTque(self)` | 扩展为 `(3510 \|\| 5102)` |
| 4.4 | **L730-L739** | `#if (__NPU_ARCH__ == 5102)` | `SetBias` 结构体定义：`self->ctx.biasGlobal_ = bias` | 扩展为 `(3510 \|\| 5102)` |
| 4.5 | **L990-L993** | `#if (__NPU_ARCH__ == 5102)` | `IterateAll::call` 开头：`isBiasFullLoad` 时调用 `FullLoadBias<Intf>(self)` | 扩展为 `(3510 \|\| 5102)` |
| 4.6 | **L1011-L1018** | `#if (__NPU_ARCH__ == 5102)` | `IterateAll::call` 末尾：释放 `biasL1Buf_` 和 `biasBTBuf_` | 扩展为 `(3510 \|\| 5102)` |
| 4.7 | **L1099-L1104** | `#if (__NPU_ARCH__ == 5102)` | `End::call` 中：`biasL1Que_.FreeAllEvent()` + `biasBTQue_.FreeAllEvent()` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 5: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_common_func.h`

共 3 处 bias 相关 guard。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 5.1 | **L124-L132** | `#if (__NPU_ARCH__ == 5102)` | `ComputeBTBias()` 函数定义：`isBiasFullLoad` 时 return，否则 `LoadBiasToBT<Intf>(self)` | 扩展为 `(3510 \|\| 5102)` |
| 5.2 | **L185-L189** | `#if (__NPU_ARCH__ == 5102)` | `ComputeL0BForTQueData` 中：非 FullLoad 时 `biasBTQue_.FreeTensor(biasBTBuf_)` | 扩展为 `(3510 \|\| 5102)` |
| 5.3 | **L256-L258** | `#if (__NPU_ARCH__ == 5102)` | `ComputeForKIter` 中：调用 `ComputeBTBias<Intf>(self)` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 6: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/dav_v310/conv_bp_sub_func.h`

1 处核心 bias guard。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 6.1 | **L57-L73** | `#if (__NPU_ARCH__ == 5102)` | **Bias 融合核心**：`MmadLocal()` 中 `cmatrixInitVal` 判定 → `cmatrixSource=1` → `Mmad(l0c, l0a, l0b, biasBTBuf_[biasOffset], mmad_)` → `cmatrixSource=0` | 扩展为 `(3510 \|\| 5102)`。**前提**: 需确认 3510 Mmad 指令支持 4 参数（含 BT buffer）调用和 `cmatrixSource=1` 语义 |

---

### 文件 7: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_kernel_split_block.h`

2 处 bias 相关 guard（generalBias.md 指出的漏改补齐项）。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 7.1 | **L55-L59** | `#if (__NPU_ARCH__ == 5102)` | Init 阶段：`this->biasGm_.SetGlobalBuffer((__gm__ biasType *)bias)` | 扩展为 `(3510 \|\| 5102)` |
| 7.2 | **L264-L268** | `#if (__NPU_ARCH__ == 5102)` | `SetIterateParams` 中：`this->dedx_.SetBias(this->biasGm_[this->offsetBias_])` | 扩展为 `(3510 \|\| 5102)` |

---

### 文件 8: `conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h`

2 处 bias 相关 guard（generalBias.md 指出的漏改补齐项）。

| 序号 | 行号 | 当前 guard | 保护内容 | 修改描述 |
|------|------|-----------|----------|----------|
| 8.1 | **L61-L65** | `#if (__NPU_ARCH__ == 5102)` | Init 阶段：`this->biasGm_.SetGlobalBuffer((__gm__ biasType *)bias)` | 扩展为 `(3510 \|\| 5102)` |
| 8.2 | **L292-L296** | `#if (__NPU_ARCH__ == 5102)` | Process 中：`this->dedx_.SetBias(this->biasGm_[this->offsetBias_])` | 扩展为 `(3510 \|\| 5102)` |

---

## P0-2: 修复 Split-D 路径重复 bias 初始化

### 文件 9: `conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func.h`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 9.1 | **L483** | `bool isFirstDk = true;` | 改为 `bool isFirstDk = (self->ctx.curDkIdx_ == 0);` |

**问题背景**: `ComputeForNoTilingHWk` 在每次进入时都将 `isFirstDk` 硬编码为 `true`。在 `ORDER_K + enableSplitDk_` 场景下，多个 Dk 分块会触发多次 `Iterate()` → `ComputeForNoTilingHWk()`，导致每个 Dk 分块都认为自己是"首个 Dk"，从而通过 `CalcParamsMmad(kPos==0 && isFirstDk)` 重复设置 `cmatrixInitVal=1`，使 bias 被多次加载到 L0C 覆盖前序累加结果。

**修复效果**: 仅当全局 `curDkIdx_ == 0`（真正的第一个 Dk 分块）时 `isFirstDk` 才为 `true`，后续 Dk 分块 `isFirstDk=false`，`cmatrixInitVal=0`，bias 不再被重复消费。

**影响范围**: 
- 非 bias 路径：`constexpr` 判断 `format == UNSUPPORT` 直接走无 bias Mmad 分支，`cmatrixInitVal` 的值不影响（标准 Mmad 不使用 C2 初始化）
- 非 Split-D 路径（`enableSplitDk_=false`）：`curDkIdx_` 始终为 0，`isFirstDk=true`，行为与修改前完全一致
- Split-D + bias 路径：修复了重复 bias 加载的 bug

---

## P0-3: 消除 host 侧 double-add 风险

### 文件 10: `convolution_forward/op_host/op_api/convolution.cpp`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 10.1 | **L1275** | `OP_INPUT(inputSize, input, weight, nullptr, nullptr)` | 将第一个 `nullptr`（bias 位置）改为 `bias`，使 bias tensor 实际传入 Conv3DTransposeV2 kernel |

**当前代码**:
```cpp
ret = ADD_TO_LAUNCHER_LIST_AICORE(Conv3DTransposeV2,
    OP_INPUT(inputSize, input, weight, nullptr, nullptr),
    OP_OUTPUT(output), ...);
```

**修改为**:
```cpp
ret = ADD_TO_LAUNCHER_LIST_AICORE(Conv3DTransposeV2,
    OP_INPUT(inputSize, input, weight, bias, nullptr),
    OP_OUTPUT(output), ...);
```

**注意**: kernel 签名为 `(GM_ADDR input_size, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, ...)`，`bias` 为第 4 个参数，与 `OP_INPUT` 中第 4 个位置对应。

---

### 文件 11: `convolution_forward/op_host/op_api/aclnn_convolution.cpp`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 11.1 | **L4939-L4951** | `if (bias) { ... convOut = l0op::Add(convOut, bias, executor); ... }` | 在 `ConvTransposed3dImpl::ProcessBias` 方法中，增加"kernel 是否已融合 bias"的判断条件，若已融合则跳过 `l0op::Add` |

**当前代码** (L4939-L4951):
```cpp
if (bias) {
    op::Shape biasShape = bias->GetViewShape();
    int64_t biasLength = biasShape.GetDim(0);
    if (dstFormat == op::Format::FORMAT_NDHWC) {
        bias = l0op::Reshape(bias, {1, 1, 1, 1, biasLength}, executor);
    } else {
        bias = l0op::Reshape(bias, {1, biasLength, 1, 1, 1}, executor);
    }
    CHECK_RET(bias != nullptr, ACLNN_ERR_INNER_NULLPTR);
    convOut = l0op::Add(convOut, bias, executor);
    CHECK_RET(convOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
}
```

**建议修改为** (条件跳过策略):
```cpp
if (bias && !isKernelBiasFused) {
    // 仅在 kernel 未融合 bias 时做 host 侧 Add
    op::Shape biasShape = bias->GetViewShape();
    ...
    convOut = l0op::Add(convOut, bias, executor);
    ...
}
```

其中 `isKernelBiasFused` 的判定可通过以下方式之一实现：
- **(a)** 新增成员字段 `bool isKernelBiasFused_`，在 `Impl()` 中根据是否走 V2 路径设置
- **(b)** 直接在 `convolution.cpp` 中将 bias 传给 kernel 后，将传给 aclnn 层的 bias 置 nullptr（避免重复 Add）
- **(c)** 在 `ProcessBias` 中检测当前是否是通过 Conv3DTransposeV2（V2 路径）执行的

**推荐方案 (b)**：最侵入最小。在 `convolution.cpp` 中，当 bias 已传给 kernel 后，令后续 host 处理不再感知 bias。

---

## P0-4: 打通 Conv3DTransposeV2 5102 架构 dispatch

### 文件 12: `conv3d_transpose_v2/op_kernel/conv3d_transpose_v2.cpp`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 12.1 | **L17** | `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` | 扩展为 `#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) \|\| (__NPU_ARCH__ == 5102))` |
| 12.2 | **L42** | `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` | 扩展为 `#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) \|\| (__NPU_ARCH__ == 5102))` |

**当前代码** (L15-19):
```cpp
#if __CCE_AICORE__ == 310
#include "conv3d_transpose_v2_arch35_tiling_key.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/conv3d_transpose_v2_arch35.h"
#endif
```

**当前代码** (L40-44):
```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    conv3d_transpose_v2_arch35<loadB2Condition, kernelSplitMode, groupConvMode, isBasicBlockTiling,
                               loadB1Condition>(input_size, x, filter, bias, offset_w, y, workSpace, tiling);
    return;
#endif
```

---

### 文件 13: `conv3d_transpose_v2/op_kernel/arch35/conv3d_transpose_v2_arch35.h`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 13.1 | **L58-L59** | `#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 下 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)` | 增加 5102 的 `KERNEL_TASK_TYPE` 映射。需确认 5102 对应 `KERNEL_TYPE_MIX_AIC_1_1` 还是 `KERNEL_TYPE_MIX_AIC_1_2` |

**当前代码** (L56-60):
```cpp
#if defined(__DAV_310R6__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
```

**建议修改为**:
```cpp
#if defined(__DAV_310R6__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);  // 需确认具体值
#endif
```

---

## P1-1: 放开 host tiling 的 bias full-load SoC 限制

### 文件 14: `conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp`

| 序号 | 行号 | 当前代码 | 修改描述 |
|------|------|----------|----------|
| 14.1 | **L649-L651** | `if (!IsSocVersionFuse(context_)) { l1Params.isBiasFullLoad = 0U; return; }` | 移除前 3 行的 `IsSocVersionFuse` 检查，使所有 arch35 SoC 都进入 bias full-load 容量计算逻辑 |

**当前代码** (L647-L661):
```cpp
void Conv3DDXV2InnerProductTiling::UpdateIsBiasFullLoad(L1TilingParams& l1Params)
{
    if (!IsSocVersionFuse(context_)) {
        l1Params.isBiasFullLoad = 0U;
        return;
    }
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (runInfo_.dedx_cin * dtypeByteBtBuffer > BT_BUFFER_SIZE) {
        l1Params.isBiasFullLoad = 0U;
        OP_LOGD(opName_, "Bias too big, disable bias full load");
    } else {
        l1Params.isBiasFullLoad = 1U;
        OP_LOGD(opName_, "Enable bias full load");
    }
}
```

**修改为**:
```cpp
void Conv3DDXV2InnerProductTiling::UpdateIsBiasFullLoad(L1TilingParams& l1Params)
{
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (runInfo_.dedx_cin * dtypeByteBtBuffer > BT_BUFFER_SIZE) {
        l1Params.isBiasFullLoad = 0U;
        OP_LOGD(opName_, "Bias too big, disable bias full load");
    } else {
        l1Params.isBiasFullLoad = 1U;
        OP_LOGD(opName_, "Enable bias full load");
    }
}
```

---

## 不改项明细（经代码核实排除）

以下 5102 guard 经核实为**非 bias 相关**的架构差异逻辑，本轮不动。

| 文件 | 行号 | guard 内容 | 不改原因 |
|------|------|-----------|----------|
| `conv3d_backprop_input_v2.h` | L84 | `3510 \|\| 5102` 分支 | enableSplitDk 逻辑，已是双架构，非 bias |
| `conv3d_backprop_input_v2.h` | L112, L121 | `3510 \|\| 5102` 分支 | 输出初始化和 dedx Init dispatch，已是双架构 |
| `conv3d_bp_func.h` | L220, L329 | `3510 \|\| 5102` 分支 | scale buffer / UB byte size，已是双架构 |
| `conv3d_bp_common_func.h` | L24 | `3510 \|\| 5102` 分支 | B1 loading 逻辑，已是双架构 |
| `conv_bp_sub_func.h` | L418, L541 | `5102` only | ReLU 配置 `fixPipeParams.reluEn`，非 bias |
| `conv3d_dx_kernel_split_block.h` | L65 | `3510 \|\| 5102` 分支 | MixCore buffer，已是双架构 |
| `conv3d_dx_rowc_block.h` | L107 | `5102` only | Pipeline sync `TQueSync`，非 bias |
| `conv3d_bp_impl_base.h` | L31, L180 | `3510 \|\| 5102` 分支 | Init / IterateAll dispatch，已是双架构 |
| `conv3d_backprop_input_v2_init_output.h` | L21-L22, L67, L99, L113, L133 | `5102` only | L0C 数据类型 int32_t vs float（Fixpipe 输出）。与 bias 无直接关系，涉及 L0C 类型策略，归入后续 DTYPE_BIAS 专题 |

---

## 修改汇总统计

| 分类 | 文件数 | 修改点数 | 说明 |
|------|--------|----------|------|
| **P0-1** 扩展 5102 guard | 8 | 22 | 纯宏条件扩展 |
| **P0-2** Split-D 修复 | 1 | 1 | 1 行修改 |
| **P0-3** 去 host 侧 double-add | 2 | 2 | API 层 + ACLNN 层 |
| **P0-4** 打通 5102 dispatch | 2 | 3 | include + dispatch + task type |
| **P1-1** host tiling 放开 | 1 | 1 | 移除 SoC 版本检查 |
| **合计** | **14 文件** | **29 处** | |

---

## 落地前确认项

| 序号 | 问题 | 确认方 | 影响修改点 |
|------|------|--------|-----------|
| C1 | 3510 Mmad 指令是否支持 4 参数（含 BT buffer）调用 + `cmatrixSource=1` 语义？ | 硬件/ISA 文档 | 6.1 |
| C2 | 3510 下 `DTYPE_BIAS` 应为 `int32_t` 还是其他类型？ | L0C 类型规格 | 1.1 |
| C3 | 5102 的 `KERNEL_TASK_TYPE` 应为 `MIX_AIC_1_1` 还是 `MIX_AIC_1_2`？ | 现网部署配置 | 13.1 |
| C4 | host 侧消除 double-add 选用方案 (a)/(b)/(c) 中的哪个？ | 架构设计评审 | 11.1 |
| C5 | `conv3d_backprop_input_v2_init_output.h` 的 int32/float 差异是否在本轮处理？ | 本轮风险评估 | 不改项 |
