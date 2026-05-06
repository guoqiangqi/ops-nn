# conv3d_backprop_input_v2 Bias L1 空间计算需求分析

## 1. 需求分析

### 1.1 需求背景

**需求来源**：算子优化需求，基于 PR 4625 的参考实现  
**基线对齐**：参考 PR 4625 的实现方式（bias 加法逻辑调整）

**当前实现状态**：
- **Tiling 阶段**：
  - bias L1 空间计算仅在 `IsSocVersionFuse(context_)` 条件下生效（Ascend950 特定 SoC 版本）
  - 代码位置：
    - inner_product_tiling.cpp:854-865
    - kernel_split_tiling.cpp:633-657
  - biasSize 计算公式：`CeilAlign(dtypeByteBtBuffer * dedx_cin_g, 32Bytes)`
  
- **Kernel 阶段**：
  - bias 通过 `SetBias(biasGm_[offsetBias_])` 从 GM 直接设置
  - 高阶 API `Convolution3DBackprop` 内部处理 bias 的加载和加法逻辑
  - `IterateAll` 接受 `fullLoadBiasFlag_` 参数控制 bias 全加载行为
  
- **Kernel Split 模式**：
  - 当前明确禁用有 bias 场景的 kernel split
  - 代码位置：kernel_split_tiling.cpp:266-269, 302-305
  - 禁用原因：bias 处理逻辑未适配 kernel split 模式

**目标实现**：
- 将 bias 加法逻辑调整为统一在 kernel 侧执行
- 在 tiling 阶段重新计算 L1 Buffer 的空间占用，确保 bias + A矩阵 + B矩阵不超过 L1 容量
- 考虑是否重新启用 bias 场景的 kernel split

### 1.2 技术可行性分析

#### Bias 数据类型与字节大小

**当前实现**：
```cpp
// inner_product_tiling.cpp:860-861, kernel_split_tiling.cpp:646-647
uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
    ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
```

**数据类型规则**：
- 如果输入 dtype == DT_INT8（量化场景），bias dtype = DT_INT32（4 bytes）
- 否则，bias dtype = DT_FLOAT16（2 bytes）

**与 L0C 输出一致性**：
- L0C 输出通常为 FP32（4 bytes）用于累加，最终输出转换为 FP16/BF16
- bias dtype 通常与 L0C 累加结果的数据类型一致，以便加法操作

#### Bias 对齐要求

**当前实现**：
```cpp
// inner_product_tiling.cpp:863, kernel_split_tiling.cpp:649
biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, static_cast<uint64_t>(BYTE_BLOCK));
```

**对齐规则**：
- BYTE_BLOCK = 32Bytes（conv_backprop_input_context_utils.cpp:89）
- bias 在 L1 必须 32Bytes 对齐
- 对齐后的 biasSize 计算公式：`CeilAlign(dtype * cin_g, 32Bytes)`

#### Bias Shape 计算

**两种场景**：
1. **Inner Product 模式**：
   ```cpp
   // inner_product_tiling.cpp:863
   biasSize = CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin, 32Bytes);
   ```
   - 使用 `runInfo_.dedx_cin`（总输入通道数）

2. **Kernel Split 模式**：
   ```cpp
   // kernel_split_tiling.cpp:649
   biasSize = CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, 32Bytes);
   ```
   - 使用 `runInfo_.dedx_cin_g`（每个 group 的输入通道数）
   - 考虑 group convolution 场景

**关键变量**：
- `runInfo_.dedx_cin`：总输入通道数
- `runInfo_.dedx_cin_g`：每个 group 的输入通道数（`cin / groups`）
- `runInfo_.real_g`：实际 group 数

#### Full Load 决策逻辑

**当前实现**：
```cpp
// inner_product_tiling.cpp:1071-1077
if (runInfo_.dedx_cin * dtypeByteBtBuffer > BT_BUFFER_SIZE) {
    l1Params.isBiasFullLoad = 0U;
    OP_LOGD(opName_, "Bias too big, disable bias full load");
} else {
    l1Params.isBiasFullLoad = 1U;
    OP_LOGD(opName_, "Enable bias full load");
}
```

**Full Load 条件**：
- BT_BUFFER_SIZE = 4KB（conv_backprop_input_context_utils.h:27）
- 如果 `dedx_cin * dtypeByteBtBuffer <= 4KB`，则 `isBiasFullLoad = 1`（全加载）
- 否则，`isBiasFullLoad = 0`（非全加载）

**Full Load vs Non-Full Load 区别**：
- **Full Load**：bias 一次性加载到 L1，后续计算直接使用，无需重复搬运
- **Non-Full Load**：bias 分批加载，每次只加载当前计算需要的部分

#### L1 空间约束

**当前实现**：
```cpp
// inner_product_tiling.cpp:865, kernel_split_tiling.cpp:654
return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
```

**约束表达式**：
```
aL1Size + bL1Size + biasSize + scaleSize <= l1_size
```

**其中**：
- `aL1Size`：A矩阵（左矩阵，输入 fmap）在 L1 的空间占用
- `bL1Size`：B矩阵（右矩阵，filter）在 L1 的空间占用
- `biasSize`：bias 在 L1 的空间占用（32Bytes 对齐后）
- `scaleSize`：scale tensor 在 L1 的空间占用（量化场景）
- `platformInfo_.l1_size`：L1 Buffer 总容量

#### Kernel Split 模式的特殊考虑

**当前禁用逻辑**：
```cpp
// kernel_split_tiling.cpp:266-269, 302-305
// 有 bias 场景暂不支持 kernel 拆分
if (hasBiasFlag_) {
    return false;
}
```

**禁用原因分析**：
1. **Kernel Split 模式的 L1 空间计算复杂**：
   - kernel split 将 kernel 拆分成多个子 kernel
   - 每个 sub-kernel 的 L1 空间占用不同
   - bias 加载策略需要适配 kernel split 的循环结构

2. **Bias 加载时机问题**：
   - kernel split 模式下，计算分为多个阶段（按 sub-kernel 循环）
   - bias 应在每个 sub-kernel 计算后立即加法，还是最后统一加法？
   - 如果立即加法，需要多次加载 bias；如果最后加法，需要临时存储部分结果

3. **Full Load 限制**：
   - kernel split 场景下，bias 可能无法一次性 full load 到 L1
   - 需要 Non-Full Load 策略，分批加载 bias

**重新启用 Kernel Split 的可行性**：
- **技术上可行**，但需要：
  1. 调整 L1 空间计算逻辑，将 biasSize 纳入约束
  2. 设计 bias 加载策略（Full Load vs Non-Full Load）
  3. 修改 kernel 侧的 bias 加法逻辑，适配 kernel split 的循环结构
- **建议**：本次需求优先处理 inner product 模式的 bias L1 计算，kernel split 模式作为后续优化项

### 1.3 约束条件总结

| 约束项 | 值/规则 | 来源 |
|--------|---------|------|
| BT_BUFFER_SIZE | 4KB | conv_backprop_input_context_utils.h:27 |
| L1_BIAS_SIZE | 4KB | conv3d_backprop_input_v2_base_tiling.cpp:41 |
| BYTE_BLOCK | 32Bytes | conv_backprop_input_context_utils.cpp:89 |
| Bias dtype | INT32 (量化) / FP16 (非量化) | inner_product_tiling.cpp:860-861 |
| Bias shape | dedx_cin (inner product) / dedx_cin_g (kernel split) | inner_product_tiling.cpp:863, kernel_split_tiling.cpp:649 |
| Full Load 条件 | dedx_cin * dtypeByteBtBuffer <= 4KB | inner_product_tiling.cpp:1071 |
| L1 空间约束 | aL1Size + bL1Size + biasSize + scaleSize <= l1_size | inner_product_tiling.cpp:865 |

### 1.4 需要分析的问题回答

#### 问题 1：Bias 的 dtype 是什么？是否与 L0C 输出一致？

**回答**：
- Bias dtype = DT_INT32（量化场景，输入为 DT_INT8）或 DT_FLOAT16（非量化场景）
- L0C 输出通常为 FP32 用于累加，bias dtype 与 L0C 累加结果数据类型不一定一致
- 但 bias 加法操作在高阶 API 内部处理，数据类型转换由 API 内部管理

#### 问题 2：Bias 在 L1 是否需要 32Bytes 对齐？

**回答**：
- **是的**，bias 在 L1 必须 32Bytes 对齐
- 对齐后的 size 计算：`CeilAlign(dtype * cin, 32Bytes)`
- 对齐原因：硬件访存效率要求

#### 问题 3：Bias 的 size 计算公式是 `dtype * cin` 还是 `dtype * cin_g`？

**回答**：
- **Inner Product 模式**：使用 `dtype * dedx_cin`（总输入通道数）
- **Kernel Split 模式**：使用 `dtype * dedx_cin_g`（每个 group 的输入通道数）
- 原因：group convolution 场景下，每个 group 独立计算，bias 只需要加载当前 group 的部分

#### 问题 4：Bias 是否可以 full load 到 L1？

**回答**：
- **可以**，但有限制条件
- Full Load 条件：`dedx_cin * dtypeByteBtBuffer <= 4KB (BT_BUFFER_SIZE)`
- 如果超过 4KB，则必须 Non-Full Load，分批加载

#### 问题 5：如果 bias 加法移到 kernel 侧，是否可以重新启用 kernel split？

**回答**：
- **技术上可以**，但需要额外适配工作
- 需要解决的问题：
  1. Kernel split 模式的 L1 空间计算更复杂
  2. Bias 加载策略需要适配 kernel split 的多阶段循环
  3. Bias 加法时机：立即加法 vs 最后加法
- **建议**：本次需求暂不启用 kernel split 的 bias 场景，后续单独优化

---

## 2. API 验证

### 2.1 当前 API 使用情况

**高阶 API**：`Convolution3DBackprop`（来自 `lib/matmul_intf.h`）

**关键 API**：
1. **SetBias**：
   ```cpp
   // conv3d_bp_intf_base.h:82-88
   __aicore__ inline void SetBias(const GlobalTensor<BiasT> &bias)
   {
       using Local = typename Ext::SetBias;
       if constexpr (CHECK_FUN(Local, Convolution3DBackpropFunc, this, bias)) {
           Local::call(this, bias);
       }
   }
   ```
   - 参数：`GlobalTensor<BiasT>`，bias 来自 GM
   - 功能：设置 bias tensor，供后续计算使用

2. **IterateAll**：
   ```cpp
   // conv3d_bp_intf_base.h:176-182
   __aicore__ inline void IterateAll(const GlobalTensor<DstT> &output, uint8_t enAtomic = 0, 
                                     bool fullLoadBiasFlag_=false, bool freeBiasFlag_=false)
   ```
   - 参数：
     - `output`：输出 tensor
     - `enAtomic`：原子加模式
     - `fullLoadBiasFlag_`：bias 是否全加载标识
     - `freeBiasFlag_`：是否释放 bias tensor
   - 功能：执行完整计算迭代，包含 bias 加法

### 2.2 API 兼容性验证

**问题**：bias 加法移到 kernel 侧后，是否需要新的 API 支持？

**回答**：
- **不需要新的 API**，现有 `SetBias` 和 `IterateAll` API 已满足需求
- 关键在于：
  1. **Tiling 阶段**：正确计算 L1 空间占用，设置 `isBiasFullLoad` 标识
  2. **Kernel 阶段**：在调用 `IterateAll` 时，正确传递 `fullLoadBiasFlag_` 参数

**当前实现**：
```cpp
// conv3d_backprop_input_v2.h:146-150
dedx_.SetFullLoadFlag(this->tiling_->enableFullLoad);

if (hasBias_) {
    dedx_.SetBias(biasGm_[offsetBias_]);
}
```

**问题**：
- 当前传递的是 `tiling_->enableFullLoad`（全局 full load 标识）
- 应该传递 `tiling_->isBiasFullLoad`（bias 专用 full load 标识）

**修正方向**：
- Tiling 阶段正确设置 `isBiasFullLoad` 到 tiling data
- Kernel 阶段读取 `tiling_->isBiasFullLoad`，传递给 `IterateAll`

### 2.3 API 使用注意事项

1. **Bias 来源**：
   - 当前实现：`biasGm_[offsetBias_]`（从 GM 直接加载）
   - 如果改为从 L1 加载，需要：
     - 先将 bias 从 GM 搬运到 L1（使用 `DataCopy` API）
     - 创建 `LocalTensor` 表示 L1 中的 bias
     - 但当前 `SetBias` API 只接受 `GlobalTensor`，不接受 `LocalTensor`

2. **高阶 API 内部逻辑**：
   - `Convolution3DBackprop` 内部已经实现了 bias 加法逻辑
   - 包括 bias 的加载、加法、数据类型转换
   - 用户只需正确设置参数，API 内部自动处理

3. **建议方向**：
   - **不修改 API 调用方式**，保持从 GM 加载 bias
   - **重点调整 tiling 阶段的 L1 空间计算**，确保为 bias 加载预留足够空间
   - 高阶 API 内部会根据 `fullLoadBiasFlag_` 自动决定：
     - Full Load：一次性加载 bias 到内部 buffer
     - Non-Full Load：分批加载，每次只加载需要的部分

---

## 3. 架构设计

### 3.1 设计方案

#### L1 空间计算公式的修改点

**当前问题**：
- biasSize 计算只在 `IsSocVersionFuse(context_)` 条件下生效
- 非 Fuse 场景下，未将 biasSize 纳入 L1 空间约束

**修改方案**：
```cpp
// inner_product_tiling.cpp:854-868 (修改后)
uint64_t biasSize = 0;
uint64_t scaleSize = 0;
if (hasBiasFlag_) {
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    // biasL1 size需要对齐32Bytes
    biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin, static_cast<uint64_t>(BYTE_BLOCK));
}
if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
    scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin;
}
// 移除 IsSocVersionFuse 条件，统一计算
return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
```

**关键变更**：
- **移除** `IsSocVersionFuse(context_)` 条件判断
- **统一**在所有场景下计算 biasSize 并纳入 L1 空间约束
- 保持 32Bytes 对齐要求

#### Bias 加载策略的选择逻辑

**Full Load vs Non-Full Load 判定**：

```cpp
// inner_product_tiling.cpp:1067-1078 (保留现有逻辑)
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

**判定条件**：
- **Full Load**：`dedx_cin * dtypeByteBtBuffer <= 4KB`
- **Non-Full Load**：`dedx_cin * dtypeByteBtBuffer > 4KB`

**加载策略说明**：
- **Full Load**：bias 一次性加载到 L1，后续计算直接使用
- **Non-Full Load**：bias 分批加载，每次只加载当前计算需要的部分
- 加载策略由高阶 API `Convolution3DBackprop` 内部实现，用户只需正确设置 `isBiasFullLoad` 标识

#### Tiling 数据传递

**修改点**：
```cpp
// inner_product_tiling.cpp:490 (保持现有逻辑)
dxt.isBiasFullLoad = l1Params.isBiasFullLoad;
```

**TilingData 定义**：
```cpp
// conv3d_backprop_input_v2_tiling_data.h:32
uint8_t isBiasFullLoad = 1;  // 已存在字段，无需新增
```

**Kernel 侧读取**：
```cpp
// conv3d_backprop_input_v2.h (建议修改)
// 当前实现：
dedx_.SetFullLoadFlag(this->tiling_->enableFullLoad);

// 建议改为：
if (hasBias_) {
    dedx_.SetBias(biasGm_[offsetBias_]);
    // 根据 isBiasFullLoad 设置 fullLoadBiasFlag
    bool fullLoadBiasFlag = (tiling_->isBiasFullLoad == 1U);
    // 在 IterateAll 时传递
}
```

### 3.2 Tiling 逻辑调整

#### 需要修改的文件和函数

**文件 1**：`conv3d_backprop_input_v2_inner_product_tiling.cpp`

| 函数名 | 修改类型 | 修改内容 |
|--------|---------|----------|
| `IsL1ParamsValid` | 修改 | 移除 `IsSocVersionFuse` 条件，统一计算 biasSize |
| `UpdateIsBiasFullLoad` | 保持 | 保留现有的 Full Load 判定逻辑 |
| `InitL1Params` | 保持 | 调用 `UpdateIsBiasFullLoad`，已正确实现 |

**文件 2**：`conv3d_backprop_input_v2_kernel_split_tiling.cpp`

| 函数名 | 修改类型 | 修改内容 |
|--------|---------|----------|
| `CheckKernelSplitHWEnable` | 保持 | 继续禁用 bias 场景的 kernel split（line 266-269） |
| `CheckKernelSplitHEnable` | 保持 | 继续禁用 bias 场景的 kernel split（line 302-305） |
| `IsL1ParamsValid` | 修改 | 移除 `IsSocVersionFuse` 条件，统一计算 biasSize |
| `ShrinkBaseMN` | 保持 | L1 空间不足时的收缩逻辑，已正确考虑 biasSize |

**文件 3**：`conv3d_backprop_input_v2_base_tiling.cpp`

| 函数名 | 修改类型 | 修改内容 |
|--------|---------|----------|
| `SetDxTiling` | 保持 | 设置 `isBiasFullLoad` 到 tiling data（line 1046），已正确实现 |
| `CalBaseBlockTiling` | 保持 | BaseBlock tiling 模式的 bias L1 计算（line 722-723），已正确实现 |

**文件 4**：`conv3d_backprop_input_v2.h`（Kernel 侧）

| 函数名 | 修改类型 | 修改内容 |
|--------|---------|----------|
| `Process` | 修改 | 调整 `SetBias` 和 `IterateAll` 的调用方式，正确传递 `isBiasFullLoad` |

#### Kernel Split 准入条件修改建议

**当前状态**：明确禁用 bias 场景

**是否修改**：**不建议本次修改**

**原因**：
1. Kernel Split 模式的 L1 空间计算更复杂，需要额外适配
2. Bias 加载策略需要适配 kernel split 的多阶段循环结构
3. Bias 加法时机需要明确设计（立即加法 vs 最后加法）
4. 本次需求优先处理 inner product 模式，kernel split 作为后续优化项

**后续优化方向**：
- 研究 kernel split 模式的 bias 加载策略
- 设计适配 kernel split 的 L1 空间计算逻辑
- 修改 kernel 侧的 bias 加法时机

### 3.3 数据流设计

#### Bias 从 GM 到 L1 的搬运路径

**当前实现**：
```cpp
// conv3d_backprop_input_v2.h:101-104
if (bias != nullptr) {
    hasBias_ = true;
    biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
}
```

**搬运路径**：
- **用户侧**：bias 在 GM（Global Memory），通过 `SetGlobalBuffer` 设置地址
- **高阶 API 内部**：
  - 根据 `isBiasFullLoad` 标识决定加载策略
  - **Full Load**：调用内部 DataCopy API，一次性将 bias 从 GM 搬运到 L1 Buffer
  - **Non-Full Load**：在每次 Iterate 时，分批搬运当前需要的 bias 部分
- **计算阶段**：在 L0C 累加结果上，加上 L1 中的 bias

**数据流图**：
```
GM (biasGm_) ──┐
               │ (isBiasFullLoad == 1)
               │ DataCopy (一次性全加载)
               ▼
            L1 Buffer (biasLocal) ──┐
                                    │ Bias Add
                                    ▼
                                 L0C (累加结果) ──► GM (输出)
```

**关键点**：
- bias 的搬运和加法由高阶 API `Convolution3DBackprop` 内部实现
- Tiling 阶段只需正确计算 L1 空间和设置 `isBiasFullLoad` 标识
- Kernel 侧只需正确调用 `SetBias` 和 `IterateAll` API

#### L1 → L0 的 bias 使用方式

**使用方式**：
- Bias 在 L1 Buffer 中，以 `LocalTensor` 形式存储
- 在每次 `Iterate` 时，高阶 API 内部：
  1. 从 L0C Buffer 取出累加结果
  2. 从 L1 Buffer 取出对应位置的 bias
  3. 执行 bias 加法操作（数据类型转换在内部处理）
  4. 结果写回 L0C Buffer 或直接输出到 GM

**关键约束**：
- L1 Buffer 必须预留足够空间存储 bias
- Bias 必须 32Bytes 对齐
- 如果 Non-Full Load，bias 分批加载，每次只加载当前计算需要的部分

### 3.4 约束条件详细说明

#### L1 空间约束的数学表达式

**总约束**：
```
aL1Size + bL1Size + biasSize + scaleSize ≤ platformInfo_.l1_size
```

**其中各部分计算**：

1. **aL1Size（A矩阵 L1 空间）**：
   ```cpp
   uint64_t aL1Size = a1PixelNum * dtypeByteL0a_ * l1Params.al1Pbuffer;
   ```
   - `a1PixelNum`：A矩阵在 L1 的像素数
   - `dtypeByteL0a_`：A矩阵数据类型字节大小
   - `l1Params.al1Pbuffer`：A矩阵 L1 Ping-Pong Buffer 数（1 或 2）

2. **bL1Size（B矩阵 L1 空间）**：
   ```cpp
   uint64_t bL1Size = tilingRunInfo_.lenHkWkC0 * l0Params.baseN * dtypeByteL0b_ * l1Params.bl1Pbuffer;
   ```
   - `lenHkWkC0`：B矩阵的长度（考虑 kernel split）
   - `baseN`：N 维度的 base block 大小
   - `dtypeByteL0b_`：B矩阵数据类型字节大小
   - `l1Params.bl1Pbuffer`：B矩阵 L1 Ping-Pong Buffer 数

3. **biasSize（Bias L1 空间）**：
   ```cpp
   uint64_t biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin, 32Bytes);
   ```
   - `dtypeByteBtBuffer`：bias 数据类型字节大小（INT32 或 FP16）
   - `runInfo_.dedx_cin`：输入通道数（考虑 group）
   - **32Bytes 对齐**

4. **scaleSize（Scale L1 空间）**：
   ```cpp
   if (hasScaleFlag_ && runInfo_.quantMode == VECTOR_QUANT) {
       scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin;
   }
   ```
   - 仅在量化场景且 vector quant 模式下计算
   - Scale dtype = DT_INT64（8 bytes）

#### 对齐要求详解

**32Bytes 对齐原因**：
- NPU L1 Buffer 的访存粒度为 32Bytes
- 不对齐会导致：
  1. 访存效率降低（浪费带宽）
  2. 可能触发硬件异常（某些平台）

**对齐计算方法**：
```cpp
// Ops::Base::CeilAlign 定义
template<typename T>
inline T CeilAlign(T value, T align) {
    return (value + align - 1) / align * align;
}
```

**示例**：
- bias 元素数 = 64，dtype = FP16（2 bytes）
- 原始大小 = 64 * 2 = 128 bytes
- 对齐后大小 = CeilAlign(128, 32) = 128 bytes（已对齐）
- bias 元素数 = 65，dtype = FP16（2 bytes）
- 原始大小 = 65 * 2 = 130 bytes
- 对齐后大小 = CeilAlign(130, 32) = 160 bytes（32 bytes 对齐）

#### Group Convolution 场景的特殊处理

**Inner Product 模式**：
- 使用 `runInfo_.dedx_cin`（总输入通道数）
- Bias shape = [cin]
- 所有 group 共享同一份 bias（如果有 bias）

**Kernel Split 模式**（当前禁用）：
- 使用 `runInfo_.dedx_cin_g`（每个 group 的输入通道数）
- Bias shape = [cin_g]（每个 group 独立 bias）
- 如果启用，需要：
  1. 每个 group 加载独立的 bias 到 L1
  2. Bias L1 空间计算公式调整：`CeilAlign(dtype * cin_g, 32Bytes)`

**关键变量关系**：
- `runInfo_.dedx_cin`：总输入通道数
- `runInfo_.dedx_cin_g`：每个 group 的输入通道数 = `cin / groups`
- `runInfo_.real_g`：实际 group 数
- `runInfo_.groups`：用户指定的 group 数

---

## 4. 关键代码变更点

### 4.1 变更点清单

| 序号 | 文件路径 | 函数名 | 修改类型 | 修改内容概述 |
|------|----------|--------|---------|--------------|
| 1 | `conv3d_backprop_input_v2_inner_product_tiling.cpp` | `IsL1ParamsValid` | 修改 | 移除 `IsSocVersionFuse` 条件，统一计算 biasSize |
| 2 | `conv3d_backprop_input_v2_kernel_split_tiling.cpp` | `IsL1ParamsValid` | 修改 | 移除 `IsSocVersionFuse` 条件，统一计算 biasSize |
| 3 | `conv3d_backprop_input_v2.h` | `Process` | 修改 | 调整 bias full load 标识的传递方式 |

### 4.2 详细变更说明

#### 变更点 1：Inner Product 模式 L1 空间计算

**文件**：`conv3d_backprop_input_v2_inner_product_tiling.cpp`  
**函数**：`IsL1ParamsValid`  
**行号**：854-868  
**修改类型**：修改（移除条件判断）

**修改前**：
```cpp
if (IsSocVersionFuse(context_)) {
    uint64_t biasSize = 0;
    uint64_t scaleSize = 0;
    if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
        scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin;
    }
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
            ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
        // biasL1 size需要对齐32Bytes
        biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin, static_cast<uint64_t>(BYTE_BLOCK));
    }
    return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
}
return aL1Size + bL1Size <= platformInfo_.l1_size;
```

**修改后**：
```cpp
uint64_t biasSize = 0;
uint64_t scaleSize = 0;
if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
    scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin;
}
if (hasBiasFlag_) {
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    // biasL1 size需要对齐32Bytes
    biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin, static_cast<uint64_t>(BYTE_BLOCK));
}
// 移除 IsSocVersionFuse 条件，统一在所有场景下计算
return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
```

**修改原因**：
- 当前只在 Ascend950 特定 SoC 版本计算 biasSize
- 需求要求统一在所有场景下计算 bias L1 空间占用
- 确保非 Fuse 场景下也能正确预留 L1 空间给 bias

#### 变更点 2：Kernel Split 模式 L1 空间计算

**文件**：`conv3d_backprop_input_v2_kernel_split_tiling.cpp`  
**函数**：`IsL1ParamsValid`  
**行号**：633-657  
**修改类型**：修改（移除条件判断）

**修改前**：
```cpp
if (IsSocVersionFuse(context_)) {
    uint64_t biasSize = 0;
    uint64_t scaleSize = 0;
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
            ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
        // biasL1 size需要对齐32Bytes
        biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, static_cast<uint64_t>(BYTE_BLOCK));
    }
    if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
        scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin_g;
    }
    return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
}
return aL1Size + bL1Size <= platformInfo_.l1_size;
```

**修改后**：
```cpp
uint64_t biasSize = 0;
uint64_t scaleSize = 0;
if (hasBiasFlag_) {
    uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
        ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
    // biasL1 size需要对齐32Bytes
    biasSize = Ops::Base::CeilAlign(dtypeByteBtBuffer * runInfo_.dedx_cin_g, static_cast<uint64_t>(BYTE_BLOCK));
}
if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
    scaleSize = ge::GetSizeByDataType(ge::DT_INT64) * runInfo_.dedx_cin_g;
}
// 移除 IsSocVersionFuse 条件，统一计算（虽然当前禁用 bias 的 kernel split，但保持代码一致性）
return aL1Size + bL1Size + biasSize + scaleSize <= platformInfo_.l1_size;
```

**修改原因**：
- 保持与 inner product 模式的代码一致性
- 为后续启用 kernel split 的 bias 场景做准备
- 虽然 kernel split 当前禁用 bias，但 L1 计算逻辑应该统一

**注意**：
- kernel_split_tiling.cpp:266-269, 302-305 的禁用逻辑**保持不变**
- 本次需求暂不启用 bias 场景的 kernel split

#### 变更点 3：Kernel 侧 bias full load 标识传递

**文件**：`conv3d_backprop_input_v2.h`  
**函数**：`Process`  
**行号**：146-150  
**修改类型**：修改（调整参数传递）

**修改前**：
```cpp
dedx_.SetFullLoadFlag(this->tiling_->enableFullLoad);

if (hasBias_) {
    dedx_.SetBias(biasGm_[offsetBias_]);
}
```

**修改后**（建议）：
```cpp
if (hasBias_) {
    dedx_.SetBias(biasGm_[offsetBias_]);
    // 根据 isBiasFullLoad 设置 bias 的 full load 标识
    // 注意：当前 SetFullLoadFlag 是全局 full load 标识，可能需要单独的 bias full load 标识
    // 具体实现需要确认高阶 API 的支持情况
}
dedx_.SetFullLoadFlag(this->tiling_->enableFullLoad);
```

**修改原因**：
- 当前传递的是全局 `enableFullLoad` 标识
- 需求要求正确设置 bias 专用的 `isBiasFullLoad` 标识
- 高阶 API `IterateAll` 接受 `fullLoadBiasFlag_` 参数，需要在调用时正确传递

**实现建议**：
- 需要确认高阶 API 是否支持单独设置 bias full load 标识
- 如果不支持，可能需要：
  1. 在调用 `IterateAll` 时传递 `fullLoadBiasFlag_` 参数
  2. 或扩展高阶 API，支持 `SetBiasFullLoadFlag` 方法

---

## 5. 风险评估

### 5.1 精度风险

**风险等级**：低

**风险描述**：
- Bias 加法逻辑由高阶 API `Convolution3DBackprop` 内部实现
- 用户只需正确设置参数，API 内部自动处理精度和数据类型转换
- Tiling 阶段的 L1 空间计算不影响计算精度，只影响性能和空间分配

**规避措施**：
- 确保传递给高阶 API 的参数正确（`isBiasFullLoad` 标识）
- 验证测试：对比修改前后的输出精度，确保无差异
- 参考 PR 4625 的测试结果，确认精度达标

### 5.2 性能风险

**风险等级**：中

**风险描述**：
1. **L1 空间紧张**：
   - 增加 biasSize 计算，可能导致 L1 空间不足
   - 触发 L1 空间收缩逻辑（`ShrinkBaseMN`）
   - Base block 大小减小，影响计算性能

2. **Non-Full Load 性能下降**：
   - 如果 bias 超过 4KB，必须 Non-Full Load
   - Bias 分批加载，增加搬运开销
   - 可能影响整体算子性能

3. **Kernel Split 模式禁用**：
   - 有 bias 场景无法使用 kernel split 优化
   - 对某些特定 shape 的性能有影响

**规避措施**：
- 性能测试：对比修改前后的算子性能，评估性能损失
- 如果性能下降明显，考虑：
  1. 优化 L1 空间分配策略
  2. 调整 base block 大小
  3. 后续启用 kernel split 的 bias 场景
- 参考 PR 4625 的性能数据，确认性能达标

### 5.3 L1 Buffer 溢出风险

**风险等级**：高

**风险描述**：
- **核心风险**：增加 biasSize 计算，可能导致 L1 空间超限
- 触发 `IsL1ParamsValid` 返回 false，算子无法正常运行
- 可能需要：
  1. 触发 fallback 逻辑（使用 TBE tiling）
  2. 或算子直接报错，无法执行

**规避措施**：
1. **充分测试**：
   - 测试各种 shape 和 dtype 组合
   - 特别测试 L1 空间紧张的边界场景
   - 确认 `ShrinkBaseMN` 逻辑能正确处理 L1 空间不足

2. **Fallback 逻辑**：
   - 如果 L1 空间不足，触发 fallback，使用 TBE tiling
   - 确认 fallback 逻辑正确执行（base_tiling.cpp 中已有实现）

3. **日志和告警**：
   - 在 `IsL1ParamsValid` 返回 false 时，输出详细日志
   - 包括：aL1Size, bL1Size, biasSize, scaleSize, l1_size
   - 方便问题定位

4. **参考 PR 4625**：
   - PR 4625 应该已经处理了 L1 空间溢出问题
   - 从 PR 中学习如何规避风险

### 5.4 综合风险评估

| 风险项 | 风险等级 | 规避措施 | 验证方法 |
|--------|---------|----------|----------|
| 精度风险 | 低 | 确保参数正确，参考 PR 测试 | 精度对比测试 |
| 性能风险 | 中 | 性能测试，优化策略调整 | 性能对比测试 |
| L1 Buffer 溢出 | 高 | 充分测试，Fallback 逻辑，日志告警 | 边界场景测试，压力测试 |

### 5.5 风险规避验证清单

| 序号 | 验证项 | 验证方法 | 预期结果 |
|------|--------|----------|----------|
| 1 | 精度验证 | 对比修改前后输出精度 | rtol/atol 达标 |
| 2 | 性能验证 | 对比修改前后算子性能 | 性能损失 < 10% |
| 3 | L1 空间验证 | 测试 L1 紧张场景 | 正确触发 ShrinkBaseMN 或 Fallback |
| 4 | 边界场景验证 | 测试各种 shape/dtype 组合 | 无报错，无卡死 |
| 5 | Kernel Split 禁用验证 | 测试 bias 场景的 kernel split | 确认正确禁用 |

---

## 6. 附录

### 6.1 关键常量定义

```cpp
// conv_backprop_input_context_utils.h:27
constexpr uint64_t BT_BUFFER_SIZE = static_cast<uint64_t>(4 * 1024);    // Bias Buffer size

// conv3d_backprop_input_v2_base_tiling.cpp:41
constexpr uint64_t L1_BIAS_SIZE = static_cast<uint64_t>(4 * 1024);

// conv_backprop_input_context_utils.cpp:89
const int32_t BYTE_BLOCK = 32;
```

### 6.2 相关文件路径

```
/home/hxh/code/ops-nn/conv/conv3d_backprop_input_v2/
├── op_host/op_tiling/
│   ├── arch35/
│   │   ├── conv3d_backprop_input_v2_inner_product_tiling.cpp  (主要修改)
│   │   ├── conv3d_backprop_input_v2_kernel_split_tiling.cpp   (主要修改)
│   │   ├── conv3d_backprop_input_v2_base_tiling.cpp           (保持)
│   │   └── conv3d_backprop_input_v2_inner_product_tiling.h    (参考)
│   └── common/
│       └── conv_backprop_input_context_utils.cpp               (常量定义)
│       └── conv_backprop_input_context_utils.h                 (常量定义)
├── op_kernel/arch35/
│   ├── conv3d_backprop_input_v2.h                              (主要修改)
│   ├── conv3d_backprop_input_v2_arch35.h                       (参考)
│   └── conv3d_backprop_input_v2/
│       ├── conv3d_backprop_input_v2_tiling_data.h              (TilingData 定义)
│       ├── conv3d_backprop_input_v2.h                          (Kernel 实现)
│       ├── conv3d_bp_input.h                                   (高阶 API 注册)
│       └── convolution_3d_backprop/
│           └── conv3d_bp_intf_base.h                           (高阶 API 接口)
```

### 6.3 参考资料

- **参考 PR**: https://gitcode.com/cann/ops-nn-dev/pull/4625
- **关键代码位置**:
  - Bias L1 计算: inner_product_tiling.cpp:854-865, kernel_split_tiling.cpp:633-657
  - Full Load 判定: inner_product_tiling.cpp:1071-1077
  - Kernel Split 禁用: kernel_split_tiling.cpp:266-269, 302-305
  - Kernel 侧使用: conv3d_backprop_input_v2.h:101-104, 148-150

---

## 7. 结论

### 7.1 可行性结论

**总体结论**：需求可行，风险可控

**关键要点**：
1. **技术上可行**：bias L1 空间计算逻辑调整清晰，现有 API 支持完整
2. **实现路径明确**：移除 `IsSocVersionFuse` 条件，统一计算 biasSize
3. **风险可控**：通过充分测试和 Fallback 逻辑规避风险
4. **建议分阶段实施**：
   - Phase 1：调整 inner product 模式的 bias L1 计算
   - Phase 2：调整 kernel 侧的 bias full load 标识传递
   - Phase 3：后续优化 kernel split 的 bias 场景支持

### 7.2 实施建议

**优先级排序**：
1. **高优先级**：修改 inner product 模式的 L1 空间计算（IsL1ParamsValid）
2. **中优先级**：调整 kernel 侧的 bias full load 标识传递
3. **低优先级**：后续研究 kernel split 的 bias 场景支持

**测试重点**：
1. 精度测试：确保修改后精度达标
2. 性能测试：评估性能影响，必要时优化
3. 边界测试：测试 L1 空间紧张的极端场景
4. Fallback 测试：确认 L1 空间不足时正确 fallback

**交付标准**：
1. 所有测试通过（精度、性能、边界、Fallback）
2. 参考测试结果与 PR 4625 一致
3. 日志输出完整，方便问题定位
4. 文档更新：更新算子设计文档，说明 bias L1 计算逻辑

---

**文档生成时间**: 2026-05-06  
**文档版本**: v1.0  
**文档状态**: 需求分析完成，待确认后进入设计阶段