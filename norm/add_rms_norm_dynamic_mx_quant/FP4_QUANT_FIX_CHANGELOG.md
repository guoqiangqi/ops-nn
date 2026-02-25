# add_rms_norm_dynamic_mx_quant FP4 量化路径修正

## 修改背景
add_rms_norm_dynamic_mx_quant 是 AddRmsNorm + MX 量化的融合算子。对比原始参考算子
dynamic_mx_quant（tail_axis 路径），发现 FP4 量化部分存在 6 处实现差异，会导致
量化精度偏差。本次修改将 FP4 量化路径完全对齐至原始 dynamic_mx_quant tail_axis
实现。

## 差异根因分析
原始 dynamic_mx_quant 包含 4+ 种实现路径（tail_axis、not_tail_axis、
optimize_fp16、optimize_high_perf）。本算子的 FP4 量化代码在生成时混用了多条路径
的模式：FP32 域乘法来自 optimize_fp16 路径，CalcElement 手动量化来自 not_tail_axis
路径，但 E2M1 指数提取被简化，数据排列使用 Pack+Or 而非 Interleave。正确的参考
路径应为 tail_axis（BF16 域处理 + 硬件 Cast 指令完成 FP4 量化）。

## 修改清单

### 1. 新增 FP16Convert 函数（vfFP16Convert）
- **问题**: 缺少 fp16 输入在 RINT 舍入模式下的尾数预处理
- **影响**: fp16->bf16 转换时，特定尾数范围的值舍入结果不正确
- **修改**: 新增 vfFP16Convert<U>() 函数，对齐原始 FP16Convert 逻辑
- **参考**: dynamic_mx_quant_tail_axis.h:209-237

### 2. 重写 vfComputeDataFP4（E2M1/E1M2 量化路径）
- **问题**: 使用 FP32 域手动 CalcElement 逻辑（And->ShiftRight->Truncate），
  E2M1 指数提取被简化为仅 Truncate，丢失了指数缩放还原步骤
- **影响**: E2M1 量化值不正确，特别是指数较大的值
- **修改**: 移除手动 CalcElement 逻辑，改用 BF16 域乘法 + 硬件 Cast<fp4, bf16>
  指令（与原始 tail_axis 一致），硬件指令自动处理 E2M1/E1M2 舍入
- **参考**: dynamic_mx_quant_tail_axis.h:440-510

### 3. 修正 CastTrait SatMode（SAT -> UNKNOWN）
- **问题**: BF16->FP4 Cast 使用 SatMode::SAT，原始使用 SatMode::UNKNOWN
- **影响**: 溢出行为不一致
- **修改**: traitBf16ToFp4SatRint -> traitBf16ToFp4，SatMode 改为 UNKNOWN
- **参考**: dynamic_mx_quant_tail_axis.h:463-465

### 4. 修正数据排列模式（Pack+Or -> Interleave）
- **问题**: 使用 Pack<LOWEST>/Pack<HIGHEST> + Or 合并偶数/奇数位置数据，
  然后单次 Cast + 单次 DataCopy；原始使用 Interleave + 两次 Cast + 两次 DataCopy
- **影响**: 数据排列顺序可能不一致
- **修改**: 改用 Interleave(x0, x1, x0, x1) + 两次 Cast + 两次 DataCopy
- **参考**: dynamic_mx_quant_tail_axis.h:489-506

### 5. 修正 vfComputeScale 比较操作（LT -> LE）
- **问题**: expLowerBound 比较使用 Compare<LT>，原始使用 Compare<LE>
- **影响**: 功能等价（边界值处 Select 结果相同），但为一致性修正
- **修改**: Compare<uint16_t, CMPMODE::LT> -> Compare<uint16_t, CMPMODE::LE>
- **参考**: dynamic_mx_quant_tail_axis.h:622

### 6. 清理无用常量
- 移除仅在旧 CalcElement 逻辑中使用的常量：FP32_BIAS, FP32_BIAS_NEG, NEG_ONE,
  FOUR, ONE_FOURTH, NEG_ZERO, FP32_EXP_BIAS
- 新增 FP16Convert 所需常量：SPECIAL_VALUE_E2M1(0x00ff),
  SPECIAL_VALUE_E1M2(0x007f), NEW_MANTISSA(0x0008)

## 修改文件
- `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_common.h`
  （唯一修改文件，其余文件无需变更）

## 参考文件
- `ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h`
- `ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_common.h`

## 验证
- [x] 编译通过（ascend950）
- [ ] 精度测试通过（如有 TTK 用例）

---

## FP16→FP4 FP32 域优化路径（2026-02-25）

### 背景

上一轮修改（见"修改清单"第 1 节）引入了 `vfFP16Convert<U>()` 函数，在 BF16 域对 FP16 输入做尾数预处理，再经 BF16 域乘法 + 硬件 `Cast<fp4, bf16>` 完成量化。该方案对齐的是 `dynamic_mx_quant_tail_axis.h` 的 BF16 域路径。

然而，`dynamic_mx_quant_tail_axis_optimize_fp16.h` 中针对 FP16 输入单独实现了一套 **FP32 域路径**（`ComputeFP4FromHalf`，lines 782-825），精度更高、更接近 FP32 舍入语义。本次修改将 `vfComputeDataFP4` 的 FP16 分支升级至该 FP32 域路径，与优化版参考实现对齐。

### 修改内容

#### 1. 删除 `vfFP16Convert<U>()` 及其常量

- 删除 `vfFP16Convert<U>()` 函数（原用于 BF16 域尾数预处理）
- 同步删除仅由该函数使用的三个常量：
  - `SPECIAL_VALUE_E2M1`（0x00ff）
  - `SPECIAL_VALUE_E1M2`（0x007f）
  - `NEW_MANTISSA`（0x0008）
- **参考**: `dynamic_mx_quant_tail_axis_optimize_fp16.h` 不含此函数，FP16 直接转 FP32 处理

#### 2. 新增 `vfComputeFP4FromHalf<U>()` 函数（`__simd_callee__`）

- 在 FP32 域完成 FP4 量化的舍入归一化：
  - 接收 FP32 张量（Layout 0/1），执行 Round-toward-nearest 舍入
  - 调用 `Sub`、`Add`、`Muls` 等 FP32 指令归一化小数部分
- 签名：`void vfComputeFP4FromHalf(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src0, ...)`
- **参考**: `dynamic_mx_quant_tail_axis_optimize_fp16.h:782-825`（`ComputeFP4FromHalf`）

#### 3. 重写 `vfComputeDataFP4` FP16 分支

原 FP16 分支（BF16 域）：
```
fp16 → Cast(BF16) → Muls(invScale, BF16) → vfFP16Convert → Cast(fp4, BF16, UNKNOWN) → Pack(LOWEST) → Interleave → Cast(bf16→fp4)
```

新 FP16 分支（FP32 域）：
```
fp16 → Cast(FP32, Layout0) + Cast(FP32, Layout1)
     → Mul(FP32, invScale)
     → vfComputeFP4FromHalf(Layout0) + vfComputeFP4FromHalf(Layout1)
     → Cast(FP32→BF16, NO_SAT, Layout0) + Cast(FP32→BF16, NO_SAT, Layout1)
     → Pack(LOWEST, Layout0) + Pack(LOWEST, Layout1)
     → Interleave(Layout0 + Layout1)
     → Cast(BF16→FP4)
```

- FP16→FP32 采用双 Layout 展开（Layout0 处理偶数索引，Layout1 处理奇数索引），与参考实现一致
- FP32→BF16 使用 `NO_SAT` 模式，避免溢出饱和干扰后续 FP4 Cast
- **参考**: `dynamic_mx_quant_tail_axis_optimize_fp16.h:472-514`（`ComputeData` FP16 分支）

#### 4. `vfComputeDataFP4` 签名新增 `int64_t roundMode` 参数

- 原签名：`void vfComputeDataFP4(LocalTensor<U> dst, LocalTensor<U> src0, float invScale, ...)`
- 新签名：`void vfComputeDataFP4(LocalTensor<U> dst, LocalTensor<U> src0, float invScale, int64_t roundMode, ...)`
- `roundMode` 当前未在函数体内使用（FP4 Cast 固定使用 RINT），新增参数仅为与调用侧接口对齐，便于后续扩展
- BF16 分支（`if constexpr (!std::is_same_v<U, half>)`）保持不变

### 修改文件

- `op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_common.h`
  （唯一修改文件，与上一轮相同）

### 参考文件

- `ops-nn/quant/dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_optimize_fp16.h`
  - `ComputeFP4FromHalf`：lines 782-825
  - `ComputeData` FP16 分支：lines 472-514

### 验证

- [x] 编译通过（ascend950，`bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_dynamic_mx_quant`）
- [x] cannsim 仿真通过：BF16 输入 + DST_TYPE=40（FP4 E2M1）→ 无 kernel 错误
- [x] cannsim 仿真通过：BF16 输入 + DST_TYPE=36（FP8 E4M3）→ 无 kernel 错误（回归验证）
- [ ] FP16 输入 + DST_TYPE=40（FP4 E2M1）精度验证 → 需构建 FP16 输入测试用例（待完成）
- [ ] FP4 金参脚本（`golden_add_rms_norm_dynamic_mx_quant.py` FP4 分支）→ 待实现
