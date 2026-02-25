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
