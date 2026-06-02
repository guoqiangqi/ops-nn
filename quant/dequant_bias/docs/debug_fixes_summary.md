# DequantBias 算子 Bug 修复总结

## 1. StoreDist 宏使用错误

**问题**：fp16/bf16 输出使用了 `DIST_PACK4_B32`，该宏仅适用于 8bit 类型。

**修复**：改为 `DIST_PACK_B32`。

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`

---

## 2. DTYPE_BIAS 编译期多态化

**问题**：`DTYPE_BIAS` 是预处理器宏，框架在二进制 kernel 匹配时无法区分 bias 的不同 dtype，导致选错 kernel 变体。

**修复**：将 `dtypeBias` 加入 `ASCENDC_TPL_ARGS_DECL` 作为 TPL 模板参数（2 bits, 4 值: float/half/bfloat/int），新增 `BiasTypeSelector` 模板特质在 apt entry 中做类型映射。

**涉及文件**：
- `op_kernel/arch35/dequant_bias_tiling_key_arch35.h` — 新增 `dtypeBias` 声明
- `op_kernel/dequant_bias_apt.cpp` — 新增 `BiasTypeSelector` 模板
- `op_kernel/arch35/dequant_bias_tiling_data_arch35.h` — 新增 `TPL_BIAS_*` 宏
- `op_host/dequant_bias_tiling_arch35.cpp` — 新增 `dtypeBiasId` 计算和 `SEL_PARAM` 传入

---

## 3. TPL 宏命名冲突

**问题**：`TPL_BIAS_FP32/FP16/BF16/INT32` 中 NAME 后缀被框架解析为类型大小，触发 `"There is duplicated number in ASCENDC_TPL_DECL_UINT" [32,16,16,32]` 错误。

**修复**：重命名为 `TPL_BIAS_FLOAT/HALF/BFLOAT/INT`。

**涉及文件**：`op_kernel/arch35/dequant_bias_tiling_data_arch35.h`

---

## 4. TPL_BIAS_* 宏定义位置

**问题**：`tiling_key_arch35.h` 不包含 `tiling_data_arch35.h`，导致 `ASCENDC_TPL_UINT_DECL` 引用的宏未定义。

**修复**：将 `TPL_BIAS_*` 宏定义直接加入 `tiling_key_arch35.h`。

**涉及文件**：`op_kernel/arch35/dequant_bias_tiling_key_arch35.h`

---

## 5. NDMA 32B 对齐方案（Align16）

**问题**：X 使用 `DataCopyPad` 搬入时，blockLen 如果非 32B 对齐硬件会补到 32B。WS/AS/Bias 用 `MultiCopy` 的 `loopSize[0] = paramLen`（非 32B 补齐），导致 X 的 gap 内有垃圾数据，且 WS/AS/X 的 UB 行布局不一致，计算时产生错位。

**修复**：统一使用 16 元素对齐（`Align16`），使所有 tensor 在 UB 中行跨距一致：
- X 搬入：`dstStride = (Align16(curLen) - padding32B) / 32`（32B 为单位）
- WS/Bias 搬入：`loopDstStride[1] = Align16(paramLen)`
- AS 搬入：`loopDstStride[1] = Align16(paramLen)`，`loopSize[0] = Align16(paramLen)`
- Y 搬出：`srcStride = (Align16(curLen) - padding32B) / 32`
- Compute：`totalCount = nRows * Align16(curLen)`
- Init 缓存分配：`tb = baseN * Align16(baseLen)`

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`

---

## 6. ReplicateRows gap 零填充

**问题**：WS/Bias 的 ReplicateRows 用 `loopDstStride[1] = Align16(paramLen)` 在 UB 中跨行对齐，但 gap 区域未初始化，Compute 处理到 gap 位置时产生垃圾值。

**修复**：新增 `loopRpSize[0] = Align16(paramLen) - paramLen`，硬件自动用 0 填充 gap。padding 只作用于 dim0（列方向），不影响行穿越。使用 `constValue = 0` 初始化 MultiCopyParams。

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`

---

## 7. DataCopyExtParams stride 单位错误

**问题**：`DataCopyExtParams` 中 stride 对应 local tensor 时单位为 **32B**，非 byte。`CopyInX.dstStride` 和 `CopyOutY.srcStride` 直接用 byte 计算了错误值。

**修复**：改为 32B 单位：
```cpp
int64_t padBytes = ((curLen * elemSize + 31) / 32) * 32;
stride32B = (Align16(curLen) * elemSize - padBytes) / 32;
```
fp16/bf16（2B）场景下结果恒为 0，int32 场景下当 `curLen % 16 < 8` 时 stride = 1，否则 = 0。

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`

---

## 8. CopyInX/CopyOutY 缺失 batch 行偏移

**问题**：当 `baseN < M` 时 Process 循环分多 batch 处理数据，但 `CopyInX` 始终读 `xGm_[0]`、`CopyOutY` 始终写 `yGm_[0]`，导致：
- batch 0 正确写入 y[0..baseN-1]
- batch 1 读取 x[0..baseN-1]（非 x[baseN..2*baseN-1]），结果覆盖写回 y[0..baseN-1]
- y[baseN..M-1] 从未被写入，保持垃圾值

**修复**：为 `CopyInX` 和 `CopyOutY` 新增 `rowOff` 参数：
- `xGm_[rowOff * tiling_.dim1 + colOff]`
- `yGm_[rowOff * tiling_.dim1 + colOff]`

Process 循环中传 `batch` 作为 `rowOff`。

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`

---

## 9. Cast<float, float> 冗余操作

**问题**：ws=fp32 路径下 kernel 代码执行 `Cast<float, float>(vregWSF32, vregWS, mask)`，在 ascend950 上该操作引入运行时问题。

**修复**：通过 `if constexpr (std::is_same_v<DTYPE_WS, float>)` 分支跳过 ws=fp32 时的 Cast，直接 `DataCopy<float, DIST_NORM>`。

**涉及文件**：`op_kernel/arch35/dequant_bias_kernel.h`
