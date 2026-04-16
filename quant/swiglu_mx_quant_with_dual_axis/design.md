# SwigluGroupedMxQuantWithDualAxis 算子设计

## 基本信息
- 算子名: swiglu_mx_quant_with_dual_axis
- 类名: SwigluGroupedMxQuantWithDualAxis
- 类别: quant
- 目标 repo: ops-nn
- 目标 SoC: ascend950
- kernel_mode: regbase

## Spec 修订说明

spec.json 标注为新算子（无 _def.cpp）。接口设计基于参考算子 `dynamic_mx_quant_with_dual_axis` 和 `grouped_dynamic_mx_quant` 推断。与 `dynamic_mx_quant_with_dual_axis` 的核心差异：
1. 输入 x 的 shape 为 `[M, 2N]`（而非 `[M, N]`），需先做 SwiGLU 激活
2. 新增 `group_index` 输入（int64，cumsum 模式，控制分组量化边界）
3. SwiGLU 后结果 `[M, N]` 作为双轴量化的输入（复用一份 SwiGLU 结果）

## 编程范式: regbase

选择理由: spec.json 指定 target_soc = ascend950, paradigm = regbase。ascend950 使用 arch35 架构的 MicroAPI 命令式编程（RegTensor + __VEC_SCOPE__），参考 `api_reference.md` §1-§9。

## 计算流程

### 总体流程（三阶段融合）

```
输入 x [M, 2N] → SwiGLU → swiglu_result [M, N]
                                 ↓
                    ┌────────────┴────────────┐
                    ↓                          ↓
          MX Quant axis=-1              MX Quant axis=-2
          (列方向 blocksize=32)         (行方向 blocksize=32)
                    ↓                          ↓
              y1 [M, N]                   y2 [M, N]
              mx_quant1 [M, N/32]         mx_quant2 [M/32, N]
```

### 分块计算流程

采用 **基本块** 为单位处理：基本块大小为 `splitBlockH × blockW`（行 × 列），其中 `blockW = 256`（SwiGLU 结果维度），对应输入 x 的 `splitBlockH × 512` 切片。

每个基本块的处理流程：
1. **CopyIn**: 从 GM 搬入 x 的 `splitBlockH × (2 * blockW)` 切片到 UB（包含左半和右半）
2. **SwiGLU 计算**: 对 UB 中的数据执行 SwiGLU 激活
3. **Scale 计算 (axis=-1)**: 对 SwiGLU 结果沿列方向每 32 个元素计算 MX scale
4. **Scale 计算 (axis=-2)**: 对 SwiGLU 结果沿行方向每 32 个元素计算 MX scale
5. **量化值计算 (y1)**: 用 axis=-1 的 1/scale 乘以 SwiGLU 结果，Cast 到目标 dtype
6. **量化值计算 (y2)**: 用 axis=-2 的 1/scale 乘以 SwiGLU 结果，Cast 到目标 dtype
7. **CopyOut**: 将 y1, mx_quant1, y2, mx_quant2 分别搬回 GM

### regbase 设计（ascend950）

#### SwiGLU 计算（__VEC_SCOPE__ 内）

```
对每一行的 2*blockW 个 bf16/fp16 元素:
  1. DataCopy(DIST_DINTLV_B16): 交织加载得到 x_left, x_right（各 blockW 个元素）
  2. Cast<float, xDtype, CAST_B16_TO_B32_ZERO>: x_right → fp32
  3. Cast<float, xDtype, CAST_B16_TO_B32_ONE>:  x_right → fp32（奇偶分离）
  4. Muls(fp32, fp32, -1.0f):  -x_right
  5. Exp(fp32, fp32):  exp(-x_right)
  6. Adds(fp32, fp32, 1.0f):  1 + exp(-x_right)
  7. Reciprocal(fp32, fp32):  sigmoid = 1 / (1 + exp(-x_right))
  8. Cast<float, xDtype, CAST_B16_TO_B32_ZERO>: x_right → fp32（原始值）
  9. Mul(fp32, x_right_fp32, sigmoid):  silu(x_right) = x_right * sigmoid(x_right)
  10. Cast<float, xDtype, CAST_B16_TO_B32_ZERO>: x_left → fp32
  11. Mul(fp32, x_left_fp32, silu_result):  y = x_left * silu(x_right)
  12. Cast<xDtype, float, CAST_B32_TO_B16>: fp32 → bf16/fp16
  13. StoreDist 到 UB 的 SwiGLU 结果缓冲区
```

**SwiGLU 的 MicroAPI 指令验证**（全部在白名单内）：
- `DataCopy`（DIST_DINTLV_B16）: 白名单 §6
- `Cast<float, xDtype>`: 白名单 §6
- `Muls(dst, src, -1.0f)`: 白名单 §6（替代不存在的 Neg）
- `Exp`: 白名单 §6
- `Adds`: 白名单 §6
- `Reciprocal`: 白名单 §6
- `Mul`: 白名单 §6

#### MX Scale 计算（axis=-1，列方向）

复用参考算子 `dynamic_mx_quant_with_dual_axis` 的 `ComputeScaleOcp` 模式：

```
对每行的 blockW 个 bf16/fp16 元素:
  1. DIST_DINTLV_B16 加载 → x0, x1（奇偶交织分离）
  2. And 提取指数位（expMask）
  3. 处理 fp16→bf16 转换（仅 fp16 输入）
  4. Max(x0Exp, x1Exp): 相邻两个元素取最大指数
  5. ReduceMaxWithDataBlock: 16 个元素 reduce 到 1 个 → 每 32 元素的最大指数
  6. 特殊值处理: Compare + Select 处理 NaN/Inf/Zero/Subnormal
  7. Sub(maxExp, yMaxExp): 减去目标格式的 elem_emax
  8. ShiftRights(7): BF16 指数位移到低 8 位 → E8M0 scale
  9. Pack<uint8_t>: 打包存储 scale
  10. Sub(biasE8M0, expMaxDim1): 计算 1/scale（反转指数）
```

#### MX Scale 计算（axis=-2，行方向）

与 axis=-1 类似，但跨行累积最大指数：

```
在行循环中:
  1. 逐行加载并提取指数位
  2. Max 累积行方向每列位置的最大指数（expMax1Dim2, expMax2Dim2）
循环结束后:
  3. 对累积的最大指数做特殊值处理
  4. 计算 E8M0 scale 和 1/scale
  5. Interleave 交织搬出（因为交织加载导致奇偶分离）
```

#### 量化值计算（y1, axis=-1）

```
FP8 路径:
  1. DIST_DINTLV_B16 加载 SwiGLU 结果
  2. DIST_E2B_B16 加载 1/scale（按 blocksize 扩展到每个元素）
  3. Cast to fp32（奇偶分离处理）
  4. Mul(data_fp32, invScale_fp32): 缩放
  5. Interleave 还原顺序
  6. Cast<yDtype, float, castTraitFp32toYdtype>: 饱和截断到目标 fp8 格式
  7. Pack + DIST_PACK4_B32 搬出

FP4 路径:
  类似 FP8，额外调用 ComputeFP4FromHalf 做位级处理
```

#### 量化值计算（y2, axis=-2）

```
  1. DIST_NORM 加载 SwiGLU 结果（逐行）
  2. DIST_NORM 加载该列位置的 1/scale
  3. Cast to fp32（奇偶分离）
  4. Mul(data_fp32, invScale_fp32)
  5. Cast 到目标 dtype
  6. Pack + 搬出
```

### 分组（Grouped）处理

group_index 为 cumsum 模式的 int64 数组，表示每个 group 的行数累积和。

**group_axis 语义澄清**（对齐 spec.json）：
- spec.json 中 `step2_mx_quant_axis_neg1` 的 `group_axis=0` 表示：axis=-1 量化时，分组边界沿行方向（dim=0）划分，即不同 group 的行独立计算各自的 axis=-1 scale
- spec.json 中 `step3_mx_quant_axis_neg2` 的 `group_axis=1` 表示：axis=-2 量化时，分组边界仍沿行方向划分（group_index 本身是行累计和），`group_axis=1` 的含义是"分组作用于量化轴的正交方向"——因为 axis=-2 是行方向量化，其正交方向（列方向, dim=1）上的分组即按行边界限定哪些行参与同一组 scale 计算
- 实际效果：无论 axis=-1 还是 axis=-2，group_index 始终将 M 行划分为若干 group，每个 group 内的行共享 scale 计算边界，不同 group 的行不能混合

**分组影响**：
- axis=-1（列方向量化）：同一 group 内的行独立计算每行的 scale（每行每 32 列一个 scale），group 边界影响 tiling 分块（不跨 group 切分行）
- axis=-2（行方向量化）：同一 group 内的行共享 axis=-2 方向的 scale 计算边界（每 32 行每列一个 scale），不同 group 的行不能混合计算 axis=-2 的 scale

**实现策略**：
1. Host 侧 tiling 读取 group_index，确定每个 group 的起始行和行数
2. 基本块切分时确保不跨 group 边界：splitBlockH 按 group 大小约束，若 group 行数 < splitBlockH 则缩小
3. Kernel 侧不直接读取 group_index，由 tiling 预计算好每个基本块的 group 归属和有效行数
4. 如果 group 内行数不是 32 的倍数，axis=-2 的 scale 尾部需要 pad 处理

**替代实现策略（简化版）**：
1. Kernel 侧在 Init 时将 group_index 从 GM 搬入 UB（group 数通常很少，1D 小数组）
2. 在 Process 循环中检查当前基本块行范围是否跨 group 边界，若跨则拆分处理
3. axis=-2 scale 累积时按 group 边界清零重新开始

推荐使用简化版，因为 group 数通常较少，kernel 侧读取 group_index 的开销可以忽略。

## 数值格式说明

### 涉及的数据格式

| 格式 | 位布局 [S:E:M] | Bias | 最大值 | 最小非零 | 特殊值 |
|------|----------------|------|--------|----------|--------|
| bf16 | [1:8:7] | 127 | 3.39e38 | 9.18e-41 | INF=0x7F80, NaN=0x7FXX (X!=0) |
| fp16 | [1:5:10] | 15 | 65504 | 5.96e-8 | INF=0x7C00, NaN=0x7CXX (X!=0) |
| fp8_e4m3fn | [1:4:3] | 7 | 448 | 2^-9 = 1.953e-3 | 无 INF, NaN=0xFF |
| fp8_e5m2 | [1:5:2] | 15 | 57344 | 2^-16 = 1.526e-5 | INF=0x7C, NaN=0x7D/7E/7F |
| fp4_e2m1 | [1:2:1] | 1 | 6.0 | 0.5 | 无 INF/NaN (saturate) |
| fp4_e1m2 | [1:1:2] | 0 | 1.75 | 0.25 | 无 INF/NaN (saturate) |
| fp8_e8m0 | [0:8:0] | 127 | 2^127 | 2^-127 | NaN=0xFF |

### 关键常量标注

| 常量名 | 值 (hex) | 含义 | 推导 |
|--------|----------|------|------|
| `EXP_MASK_BF16` | `0x7f80` | BF16 指数位掩码 | BF16 格式 [1:8:7]，指数位在 bit14-bit7，掩码 = 0111 1111 1000 0000 |
| `EXP_MASK_FP16` | `0x7c00` | FP16 指数位掩码 | FP16 格式 [1:5:10]，指数位在 bit14-bit10，掩码 = 0111 1100 0000 0000 |
| `BF16_EXP_BIAS` | `0x7f00` | BF16 指数偏移值左移 7 位 | bias=127=0x7F，左移 7 位 = 0x7F00（在 BF16 指数位位置） |
| `NAN_CUSTOMIZATION` | `0x7f81` | 自定义 NaN 值（BF16 格式） | 指数全 1 + 尾数非零 = NaN |
| `NAN_FOR_FP8_E8M0` | `0x00ff` | E8M0 的 NaN | 8 位全 1 = 0xFF，在 uint16 低 8 位 = 0x00FF |
| `FP8_E4M3_MAX_EXP` | `0x0400` | E4M3 的 elem_emax 右移 7 位（BF16 格式） | E4M3 emax=8, BF16 表示: (8+127)<<7 - 127<<7 = 8<<7 = 0x0400 |
| `FP8_E5M2_MAX_EXP` | `0x0780` | E5M2 的 elem_emax 右移 7 位（BF16 格式） | E5M2 emax=15, 15<<7 = 0x0780 |
| `FP4_E2M1_BF16_MAX_EXP` | `0x0100` | E2M1 的 elem_emax 右移 7 位（BF16 格式） | E2M1 emax=2, 2<<7 = 0x0100 |
| `SPECIAL_EXP_THRESHOLD` | `0x0040` | subnormal 特殊处理阈值 | 当 1/scale 的指数 = biasE8M0 时需特殊处理，0x0040 = 64 << 0 位 |
| `FP8_E5M2_MAX` | `0x37924925` | 1/57344 的 fp32 表示 | E5M2 最大值 57344, invMax = 1/57344 ≈ 1.7476e-5 |
| `FP8_E4M3_MAX` | `0x3b124925` | 1/448 的 fp32 表示 | E4M3 最大值 448, invMax = 1/448 ≈ 2.2321e-3 |
| `SHR_NUM_FOR_BF16` | 7 | BF16 指数位右移至低 8 位的位数 | BF16 尾数位宽 = 7 |
| `MAX_EXP_FOR_FP32` | `0x7f800000` | FP32 指数位掩码 | FP32 格式 [1:8:23]，指数位 bit30-bit23 |
| `NEG_ZERO` | `0x80000000` | FP32 负零 | 符号位 = 1，其余全 0 |

### 量化算法推导（MX Quant, OCP scale_alg=0, max_abs）

**数学定义**：
```
对 blocksize=32 个元素 x[0..31]:
  shared_exp = floor(log2(max(|x[0]|, ..., |x[31]|))) - elem_emax
  scale = 2^shared_exp  (E8M0 编码)
  inv_scale = 2^(-shared_exp)
  y[i] = Cast_to_target(x[i] * inv_scale)
```

**位操作推导（BF16 输入）**：
1. **提取指数**: `And(x, EXP_MASK_BF16)` → 保留指数位，清零符号和尾数 = 取 |x| 的 2 的幂近似
2. **交织取最大**: `DIST_DINTLV_B16` 将相邻两个 bf16 分离到 x0/x1，`Max(x0Exp, x1Exp)` 取每对的最大指数
3. **Block reduce**: `ReduceMaxWithDataBlock` 在 16 个元素上做 reduce → 每 32 个元素的最大指数
4. **减去 elem_emax**: `Sub(maxExp, yMaxExp)` → shared_exp（BF16 指数位格式）
5. **转为 E8M0**: `ShiftRights(7)` 右移 7 位（BF16 尾数宽度）→ 8 位 E8M0 编码
6. **Pack 到 uint8**: `Pack<uint8_t, uint16_t>` 截取低 8 位
7. **计算 1/scale**: `Sub(biasE8M0, shared_exp)` → 指数取反（反转 2 的幂）

**特殊值处理**：
- NaN/Inf: 指数 = EXP_MASK → scale = E8M0 NaN (0xFF)
- Zero: 指数 = 0 → scale = 0, inv_scale = 0
- Subnormal: 指数 <= elem_emax → 视为极小值，scale 强制为 2^0

### 端到端数值示例

输入: bf16 值 `[1.5, 3.0, 0.5, -2.0, ...]`（32 个元素的一个 block）

1. **提取指数**: `1.5 → exp=127 → 0x3F80`, `3.0 → exp=128 → 0x4000`, `0.5 → exp=126 → 0x3F00`, `-2.0 → exp=128 → 0x4000`
2. **最大指数**: max = 0x4000 (对应 2^1 = 2.0 的指数)
3. **减去 E5M2 elem_emax**: 0x4000 - 0x0780 = 0x3880
4. **右移 7**: 0x3880 >> 7 = 0x71 = 113
5. **E8M0 scale**: 0x71, 对应 2^(113-127) = 2^(-14)
6. **1/scale**: 0x7F00 - 0x3880 = 0x4680, 对应 BF16 2^14
7. **量化**: 1.5 * 2^14 = 24576 → Cast to fp8_e5m2 → 饱和 (>57344 时) 或直接转换
8. **输出**: y = cast_fp8(24576), scale = 0x71

### 类型转换管线

1. **BF16 → FP32**（计算精度提升）: 使用 `castTraitXdtypetoFp32Zero` (RegLayout::ZERO, MaskMergeMode::ZEROING)，DIST_UNPACK_B16 自动拆分奇偶位元素
   - 原因: BF16 仅 7 位尾数，直接做乘法/比较精度不足
   - Layout0（ZERO）取偶数位元素，Layout1（ONE）取奇数位元素

2. **FP16 → BF16**（中间转换）: 使用 `castTraitHalf2BF16` (RoundMode::CAST_TRUNC)
   - 原因: MX 量化的 scale 计算基于 BF16 的指数格式（8 位指数，直接对应 E8M0），FP16 只有 5 位指数需要先转 BF16
   - TRUNC 舍入: 避免向上进位导致指数变化

3. **FP32 → yDtype**（最终量化输出）: 使用 `castTraitFp32toYdtype` (SatMode::SAT, RoundMode 由 round_mode attr 控制)
   - SAT（饱和）: FP8/FP4 值域极小，溢出必须饱和截断
   - RINT（默认）: 四舍五入到最近偶数，最小化量化误差
   - 不能直接 BF16→FP8: 硬件 Cast 路径 BF16→FP32→FP8，中间 FP32 保证精度

4. **BF16 → FP4**（FP4 特殊路径）: 使用 `castTraitBF16toFp4` (SatMode::SAT)
   - 原因: FP4 仅有 4 位，需要 BF16 作为中间格式（因为 Cast 指令直接支持 BF16→FP4）

## 性能策略

### SwiGLU + 量化融合

- SwiGLU 结果在 UB 中保留一份，供两路量化（axis=-1 和 axis=-2）共用
- 不需要将 SwiGLU 中间结果写回 GM 再读回
- 这要求 UB 能同时容纳：输入 x 切片 + SwiGLU 结果 + scale 缓冲 + 输出缓冲

### 基本块大小

- blockW = 256（列方向，SwiGLU 结果维度），对应输入 x 的 512 个元素
- splitBlockH = groupPerUb * blockSize * 2（行方向），由 UB 容量动态计算
- blockSize = 32（MX 量化的 block size）

### UB 内存预算

UB 总容量: 248 KB (ascend950, 参考 hardware_spec.md §3.1)

单个基本块的 UB 占用（Double Buffer × 2）:
- inQueue (x 输入): splitBlockH × 2 × blockW × sizeof(xDtype) = splitBlockH × 1024 bytes (bf16)
- SwiGLU 中间结果（复用 inQueue 空间或单独缓冲）: splitBlockH × blockW × sizeof(xDtype) = splitBlockH × 512 bytes
- outQueue1 (y1): splitBlockH × blockW × sizeof(uint8_t) = splitBlockH × 256 bytes
- outQueue2 (y2): splitBlockH × blockW × sizeof(uint8_t) = splitBlockH × 256 bytes
- mxScaleQueue1: splitBlockH × ceil(blockW/32) × sizeof(uint8_t) = splitBlockH × 8 bytes
- mxScaleQueue2: ceil(splitBlockH/32) × blockW × sizeof(uint8_t) ≈ blockW × 几行
- mxScale1ReciprocalBuf: splitBlockH × UBBlockSize = splitBlockH × 32 bytes
- mxScale2ReciprocalBuf: 类似 scale2

**groupPerUb 计算公式**:
```
perGroup = blockSize * 2 * (
    blockW * sizeof(xDtype) * 2  +  // 输入 x（含 SwiGLU 的双倍宽度）
    blockW * 1                    +  // y1 output
    blockW * 1                    +  // y2 output
    ceil(blockW/32) * 1           +  // scale1
    blockW * 2 / (blockSize * 2)  +  // scale2（近似）
    ceil(blockW/32) * 2           +  // scale1 reciprocal
    blockW * 2 / (blockSize * 2)     // scale2 reciprocal（近似）
)
ubAvailable = (248KB - 1024) / 2  // double buffer，预留 1KB
groupPerUb = ubAvailable / perGroup
splitBlockH = groupPerUb * blockSize * 2
```

### 尾部对齐填充策略

- 当 N 不是 blockW=256 的倍数时，尾列块的有效列数 < blockW
- 使用 `DataCopyPad` 搬入时自动右侧填 0（rightPadding 参数），确保 UB 中列对齐到 32 字节
- axis=-1 scale 计算时，尾部 block 的有效元素不足 32 个时，填充的 0 不影响 Max 计算（0 的指数最小）
- axis=-2 scale 计算时，当 group 内行数不是 32 的倍数，尾行 block 需 pad（参考 `dynamic_mx_quant_with_dual_axis` 的 `dimNeg2IsOdd` 处理）

### SPR 控制（溢出模式）

- FP8/FP4 量化需要关闭浮点饱和模式: `SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0)`
- 在 `_apt.cpp` kernel 入口保存原始值，kernel 退出时恢复
- 在 `_regbase.h` 的 Init 中关闭饱和
- 使用 `#if (__NPU_ARCH__ == 3510)` 条件编译保护
  - **宏值确认**：ascend950 arch35 的 `__NPU_ARCH__` 正确宏值为 **3510**。知识文档 `api_reference.md` §SPR 记录的 3101 为旧版本记录，以参考算子实际代码为准（`dynamic_mx_quant_with_dual_axis.cpp` L54/L66、`dynamic_mx_quant_with_dual_axis_base.h` L960 均使用 3510）

### Buffer 策略

- inQueue: depth=2 (Double Buffer)，使 MTE2 和 VEC 重叠
- outQueue1, outQueue2: depth=2 (Double Buffer)，使 VEC 和 MTE3 重叠
- mxScaleQueue1, mxScaleQueue2: depth=2 (Double Buffer)
- mxScale1ReciprocalBuf, mxScale2ReciprocalBuf: TBuf<VECCALC>（不需要 double buffer，计算中复用）

### 参考实现

- 架构参考: `/mnt/workspace/cheng-ziyang2/code/ops-nn/quant/dynamic_mx_quant_with_dual_axis/`（双轴 MX 量化的完整实现，文件结构、API 用法、scale 计算）
- 分组参考: `/mnt/workspace/cheng-ziyang2/code/ops-nn/quant/grouped_dynamic_mx_quant/`（group_index 处理模式）

## Tiling 策略

### 框架

手写 tiling（custom），不使用 ElewiseBaseTiling。参考 `dynamic_mx_quant_with_dual_axis_tiling.cpp`。

### Tiling 数据结构

```
struct SwigluGroupedMxQuantWithDualAxisTilingData {
    int64_t totalCoreNum;           // 平台总核数
    int64_t usedCoreNum;            // 实际使用核数
    int64_t roundMode;              // 舍入模式 (rint=4, round=0, floor=1)
    int64_t dstType;                // 输出 y 的量化类型 (ge::DT_FLOAT8_E5M2=35 等)
    int64_t scaleAlg;               // scale 算法 (0=max_abs)
    int64_t blockSize;              // MX blocksize=32
    int64_t dim0;                   // batch 维度乘积（前 M-2 维，本算子固定=1）
    int64_t dimM;                   // M（输入 x 的行数）
    int64_t dimN;                   // N（SwiGLU 结果的列数 = x 列数 / 2）
    int64_t blockW;                 // 列方向基本块宽度=256
    int64_t splitBlockH;            // 行方向基本块高度（由 UB 容量动态计算）
    int64_t dimMSplitBlockNum;      // M 方向切分基本块数
    int64_t dimNBlockNum;           // N 方向切分基本块数
    int64_t dimMTail;               // M 方向尾块行数
    int64_t dimNTail;               // N 方向尾块列数
    int64_t blockPerHeadCore;       // 正常核处理的 task 数
    int64_t blockPerTailCore;       // 尾核处理的 task 数
    int64_t headCoreNum;            // 正常核数
    int64_t dimMIsOdd;              // M 方向 scale block 数是否为奇数
    int64_t dimNIsOdd;              // N 方向 scale block 数是否为奇数
    int64_t dimNIsPad;              // N 是否需要 32 对齐 pad
    int64_t numGroups;              // group 数量
    int64_t blockCountPerBatch;     // 每个 batch 的总基本块数
    int64_t scale1ColCountPerBatch; // 每个 batch 的 axis=-1 scale 列数
    int64_t scale2RowCountPerBatch; // 每个 batch 的 axis=-2 scale 行数
};
```

注意: group_index 通过 GM_ADDR 直接传入 kernel，kernel 在 Init 时搬入 UB。

### TilingKey 方案

使用 ASCENDC_TPL_ARGS_DECL 模板参数选择机制（参考 `dynamic_mx_quant_with_dual_axis_struct.h`）：

| TPL 参数 | 枚举值 | 说明 |
|----------|--------|------|
| mode | TPL_MODE_0=0 | 预留模式扩展 |
| roundMode | TPL_RINT=4, TPL_ROUND=0, TPL_FLOOR=1 | 舍入模式 |
| scaleAlg | TPL_SCALE_ALG_0=0 | Scale 算法 |

TilingKey 由 `GET_TPL_TILING_KEY(mode_, roundMode_, scaleAlg_)` 自动生成。

### 属性校验（Host Tiling 阶段）

**FP8 round_mode 校验**（参考 pitfalls_dtype.md §24）：
- 当 `dstType` 为 `fp8_e4m3fn` 或 `fp8_e5m2` 时，Ascend950 的 vcvt f32→f8 指令**仅支持 ROUND_R（rint）**，使用其他 RoundMode（round/floor）会触发 static_assert 编译错误
- Host tiling 必须在 SetTilingKey 之前校验：
  ```
  if (isFp8DstType && roundMode != ROUND_MODE_RINT) {
      OP_LOGE(context, "FP8 output (e4m3fn/e5m2) only supports round_mode='rint' on Ascend950");
      return ge::GRAPH_FAILED;
  }
  ```
- FP4 输出（fp4_e2m1/fp4_e1m2）不受此限制，支持 rint/floor/round

### Workspace

```
size_t workspaceSize = platform.GetLibApiWorkSpaceSize();
```

### BlockDim

```
usedCoreNum = min(totalCoreNum, totalTaskNum)
totalTaskNum = dim0 * dimMSplitBlockNum * dimNBlockNum
```

## 内存估算

以 bf16 输入、fp8_e5m2 输出为例，blockW=256, splitBlockH=64:

| Buffer | 大小 | 说明 |
|--------|------|------|
| inQueue | 2 × 64 × 512 × 2 = 128 KB | Double buffer, splitBlockH × 2*blockW × sizeof(bf16) |
| outQueue1 (y1) | 2 × 64 × 256 × 1 = 32 KB | Double buffer, splitBlockH × blockW × sizeof(uint8) |
| outQueue2 (y2) | 2 × 64 × 256 × 1 = 32 KB | 同上 |
| mxScaleQueue1 | 2 × 64 × 32 = 4 KB | Double buffer, splitBlockH × UBBlockSize |
| mxScaleQueue2 | 2 × 2 × 256 = 1 KB | Double buffer, ceil(64/64)*2 × blockW |
| mxScale1RecipBuf | 64 × 32 = 2 KB | splitBlockH × UBBlockSize |
| mxScale2RecipBuf | 2 × 256 × 2 = 1 KB | scale2 reciprocal |
| **总计** | ≈ 200 KB | < 248 KB UB 容量 |

注: 上述估算较紧张，实际 groupPerUb 可能为 1（splitBlockH=64），需根据实际 UB 可用大小精确计算。若不够，减小 groupPerUb 或 blockW。

## Dtype 分发

| 输入 dtype | 输出 y dtype | 计算类型 | TilingKey |
|------------|-------------|---------|-----------|
| bf16 | fp8_e4m3fn | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| bf16 | fp8_e5m2 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| bf16 | fp4_e2m1 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| bf16 | fp4_e1m2 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| fp16 | fp8_e4m3fn | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| fp16 | fp8_e5m2 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| fp16 | fp4_e2m1 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |
| fp16 | fp4_e1m2 | float (fp32 提升) | GET_TPL_TILING_KEY(0, 4, 0) |

所有 dtype 组合使用相同的模板参数选择机制，由编译时 DTYPE_X, DTYPE_Y1, DTYPE_Y2 宏自动分发。TilingKey 仅区分 roundMode 和 scaleAlg。

## 文件清单

```
ops-nn/quant/swiglu_mx_quant_with_dual_axis/
├── CMakeLists.txt                                          — Phase 1 构建配置
├── README.md                                               — 算子文档
├── op_host/
│   ├── swiglu_mx_quant_with_dual_axis_def.cpp     — Phase 1 算子定义
│   ├── swiglu_mx_quant_with_dual_axis_infershape.cpp — Phase 1 Shape 推导
│   ├── swiglu_mx_quant_with_dual_axis_tiling.h    — Phase 1 Tiling 类声明
│   └── swiglu_mx_quant_with_dual_axis_tiling.cpp  — Phase 1 Tiling 策略实现
├── op_kernel/
│   ├── swiglu_mx_quant_with_dual_axis.cpp         — Phase 1 Kernel 入口 (_apt.cpp 等价)
│   └── arch35/
│       ├── swiglu_mx_quant_with_dual_axis_struct.h    — Phase 1 TPL 模板参数声明
│       ├── swiglu_mx_quant_with_dual_axis_tilingdata.h — Phase 1 TilingData 结构体
│       └── swiglu_mx_quant_with_dual_axis_regbase.h   — Phase 2 Kernel 计算实现
└── examples/
    └── test_aclnn_swiglu_mx_quant_with_dual_axis.cpp — 使用示例
```

**文件命名说明**：
- 参考算子 `dynamic_mx_quant_with_dual_axis` 不使用 `_apt.cpp` 后缀，kernel 入口直接命名为 `dynamic_mx_quant_with_dual_axis.cpp`。本算子沿用此风格。
- tiling 文件不在 arch35/ 子目录下（参考算子风格），但 _def.cpp 中 opFile.value 不需要 `_apt` 后缀（参考 `dynamic_mx_quant_with_dual_axis_def.cpp` 中未设置 opFile.value，使用默认值）。
- tilingdata.h 和 struct.h 放在 `op_kernel/arch35/` 下（参考算子风格）。

**CMakeLists.txt 格式说明**（ops-nn repo，参考 pitfalls_structure.md §20）：

本算子 CMakeLists.txt 位于算子根目录（非 op_host/ 子目录），使用 `add_modules_sources` 格式（ops-nn 专用，不使用 ops-math 的 `add_all_modules_sources`）。参考 `dynamic_mx_quant_with_dual_axis/CMakeLists.txt`：

```cmake
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE swiglu_mx_quant_with_dual_axis
    ACLNNTYPE aclnn)
```

关键参数说明：
- `HOSTNAME ${OPHOST_NAME}`：链接到 ophost 库
- `MODE PRIVATE`：私有链接
- `DIR ${CMAKE_CURRENT_SOURCE_DIR}`：算子根目录
- `OPTYPE`：算子名称（必须与 _def.cpp 中的算子注册名一致）
- `ACLNNTYPE aclnn`：自动生成 aclnn 接口（不使用 `aclnn_exclude`）
- 不需要显式指定 `COMPUTE_UNIT`/`TILING_DIR`（由上方 set 变量通过 CMake 作用域传递；部分算子如 `grouped_dynamic_mx_quant` 显式传递 `COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}`，两种写法均可）

## 参考算子
- `dynamic_mx_quant_with_dual_axis`: 核心复用——双轴 MX 量化的完整 scale 计算（ComputeScaleOcp）、量化值计算（ComputeY1ToFP8/FP4, ComputeY2ToFP8/FP4）、tiling 分块策略、TilingData 结构、UB buffer 管理模式
- `grouped_dynamic_mx_quant`: 分组复用——group_index 的 cumsum 处理、分组边界管理、group_list_type 属性设计

## Phase 1: Host + Skeleton

### 1.1 Tiling 策略详解

**Tiling 类**：`SwigluGroupedMxQuantWithDualAxisTiling`（参考 `DynamicMxQuantWithDualAxisTiling`）

**TilingData 字段清单**（完整）：

| 字段 | 类型 | 用途 |
|------|------|------|
| totalCoreNum | int64_t | 平台总核数 (GetCoreNumAiv()) |
| usedCoreNum | int64_t | 实际使用核数 |
| roundMode | int64_t | 舍入模式枚举值 |
| dstType | int64_t | 输出量化类型的 ge::DataType 值 |
| scaleAlg | int64_t | Scale 算法 (0=max_abs) |
| blockSize | int64_t | MX block size = 32 |
| dim0 | int64_t | batch 维积（本算子固定=1） |
| dimM | int64_t | 输入行数 M |
| dimN | int64_t | SwiGLU 结果列数 N = x.shape[1] / 2 |
| blockW | int64_t | 列方向基本块宽 = 256 |
| splitBlockH | int64_t | 行方向基本块高（动态计算） |
| dimMSplitBlockNum | int64_t | M 方向切分块数 |
| dimNBlockNum | int64_t | N 方向切分块数 |
| dimMTail | int64_t | M 方向尾块行数 |
| dimNTail | int64_t | N 方向尾块列数 |
| blockPerHeadCore | int64_t | 正常核 task 数 |
| blockPerTailCore | int64_t | 尾核 task 数 |
| headCoreNum | int64_t | 正常核数 |
| dimMIsOdd | int64_t | M 方向 scale block 数是否奇数 |
| dimNIsOdd | int64_t | N 方向 scale block 数是否奇数 |
| dimNIsPad | int64_t | N 是否需要 32 对齐 |
| numGroups | int64_t | group 数量 |
| blockCountPerBatch | int64_t | 每 batch 总基本块数 |
| scale1ColCountPerBatch | int64_t | 每 batch axis=-1 scale 列数 |
| scale2RowCountPerBatch | int64_t | 每 batch axis=-2 scale 行数 |

**TilingKey 定义**：使用 ASCENDC_TPL_ARGS_DECL 宏定义模板参数组合。

**Workspace 大小**: `platform.GetLibApiWorkSpaceSize()`（参考算子用法）

### 1.2 Kernel 骨架

**kernel 入口签名** (`swiglu_mx_quant_with_dual_axis.cpp`):
```
template <uint64_t mode, uint64_t roundMode, uint64_t scaleAlg>
__global__ __aicore__ void swiglu_mx_quant_with_dual_axis(
    GM_ADDR x, GM_ADDR group_index,
    GM_ADDR y1, GM_ADDR mx_quant1,
    GM_ADDR y2, GM_ADDR mx_quant2,
    GM_ADDR workspace, GM_ADDR tiling)
```

**KERNEL_TASK_TYPE**: `KERNEL_TYPE_MIX_AIV_1_0`（与参考算子一致，混合 AIV 模式）

**_struct.h 完整定义**:
```
namespace SwigluGroupedMxQuantWithDualAxisOp {
ASCENDC_TPL_ARGS_DECL(
    SwigluGroupedMxQuantWithDualAxis,
    ASCENDC_TPL_UINT_DECL(mode, 1, ASCENDC_TPL_UI_LIST, TPL_MODE_0),
    ASCENDC_TPL_UINT_DECL(roundMode, 3, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
    ASCENDC_TPL_UINT_DECL(scaleAlg, 1, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, TPL_MODE_0),
    ASCENDC_TPL_UINT_SEL(roundMode, ASCENDC_TPL_UI_LIST, TPL_RINT, TPL_ROUND, TPL_FLOOR),
    ASCENDC_TPL_UINT_SEL(scaleAlg, ASCENDC_TPL_UI_LIST, TPL_SCALE_ALG_0)));
}
```

**_regbase.h 类声明**:
```
namespace SwigluGroupedMxQuantWithDualAxis {
template <typename xDtype, typename y1Dtype, typename y2Dtype, RoundMode roundMode, uint64_t scaleAlg>
class SwigluGroupedMxQuantWithDualAxisBase {
public:
    __aicore__ inline SwigluGroupedMxQuantWithDualAxisBase(
        const SwigluGroupedMxQuantWithDualAxisTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR groupIndex,
        GM_ADDR y1, GM_ADDR mxScale1, GM_ADDR y2, GM_ADDR mxScale2);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void ProcessOneLoop(...);
    __aicore__ inline void CopyIn(...);
    __aicore__ inline void ComputeSwiglu(...);     // SwiGLU 激活
    __aicore__ inline void ComputeScaleOcp(...);   // Scale 计算（复用参考）
    __aicore__ inline void ComputeY1ToFP8(...);    // axis=-1 FP8 量化
    __aicore__ inline void ComputeY1ToFP4(...);    // axis=-1 FP4 量化
    __aicore__ inline void ComputeY2ToFP8(...);    // axis=-2 FP8 量化
    __aicore__ inline void ComputeY2ToFP4(...);    // axis=-2 FP4 量化
    __aicore__ inline void ComputeFP4FromHalf(...); // FP4 位级处理
    __aicore__ inline void CopyOut(...);

    // CastTrait（参考 dynamic_mx_quant_with_dual_axis）
    static constexpr CastTrait castTraitXdtypetoFp32Zero = {...};
    static constexpr CastTrait castTraitXdtypetoFp32One = {...};
    static constexpr CastTrait castTraitHalf2BF16 = {...};
    static constexpr CastTrait castTraitBF16toFp4 = {...};
    static constexpr CastTrait castTraitFp32toBF16 = {...};
    static constexpr CastTrait castTraitFp32toYdtype = {...};

    // 成员变量
    const SwigluGroupedMxQuantWithDualAxisTilingData* tilingData_;
    TPipe* pipe_;
    TQue<QuePosition::VECIN, 2> inQueue;        // 输入 x 的 double buffer
    TQue<QuePosition::VECOUT, 2> outQueue1;      // y1 输出
    TQue<QuePosition::VECOUT, 2> outQueue2;      // y2 输出
    TQue<QuePosition::VECOUT, 2> mxScaleQueue1;  // scale1 输出
    TQue<QuePosition::VECOUT, 2> mxScaleQueue2;  // scale2 输出
    TBuf<TPosition::VECCALC> swigluBuf;          // SwiGLU 中间结果
    TBuf<TPosition::VECCALC> mxScale1ReciprocalBuf;
    TBuf<TPosition::VECCALC> mxScale2ReciprocalBuf;
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<uint8_t> yGm1_, yGm2_;
    GlobalTensor<uint8_t> mxScaleGm1_, mxScaleGm2_;
    // ... tiling 参数缓存
};
}
```

### 1.3 Phase 1 编译验证要点

- 预期编译产物: `swiglu_mx_quant_with_dual_axis.o`（arch35 kernel binary）
- 已知风险点:
  1. `KERNEL_TYPE_MIX_AIV_1_0` 需确认在 ascend950 上可用（参考算子已验证）
  2. `#include "ascendc/host_api/tiling/template_argument.h"` 路径需确认
  3. group_index 的 int64 类型在 kernel 侧需用 `int64_t` 而非 `ge::DataType`
  4. CMakeLists.txt 不需要 TILING_DIR="arch35"（参考算子未设置）

## Phase 2: Kernel Implementation

### 2.1 计算逻辑

**数据流**:
```
GM[x, 2N] --MTE2--> UB[inQueue]
  → SwiGLU (VEC) → UB[swigluBuf, N]
    → ComputeScaleOcp (VEC) → UB[mxScale1/2Queue, recipBuf]
    → ComputeY1 (VEC) → UB[outQueue1]
    → ComputeY2 (VEC) → UB[outQueue2]
      --MTE3--> GM[y1, y2, mxScale1, mxScale2]
```

**MicroAPI 调用序列（SwiGLU 部分）**:
1. `DataCopy<xDtype, DIST_DINTLV_B16>` — 交织加载 x_left, x_right
2. `Cast<float, xDtype, castTraitZero/One>` — 提升到 fp32
3. `Muls(fp32, fp32, -1.0f)` — 取负（silu 中的 -x）
4. `Exp(fp32, fp32)` — exp(-x)
5. `Adds(fp32, fp32, 1.0f)` — 1 + exp(-x)
6. `Reciprocal(fp32, fp32)` — sigmoid = 1/(1+exp(-x))
7. `Mul(fp32, x_right_fp32, sigmoid)` — silu = x * sigmoid
8. `Mul(fp32, x_left_fp32, silu)` — swiglu = x_left * silu(x_right)
9. `Cast<xDtype, float, castTraitB32toB16>` — 回转 bf16/fp16
10. `DataCopy` 到 swigluBuf

**MX 量化部分**: 完全复用 `dynamic_mx_quant_with_dual_axis_base.h` 的 ComputeScaleOcp / ComputeY1ToFP8 / ComputeY2ToFP8 模式。

### 2.2 实现细节

**__VEC_SCOPE__ 内禁止访问类成员变量**（参考 pitfalls_api.md §25a.5）：

`__VEC_SCOPE__` block 内部不能通过隐式 `this->` 访问类成员变量（tilingData_、pipe_、inQueue、swigluBuf 等），否则编译器无法优化 VF 内部流水，可能产生寄存器溢出。

**预加载策略**：在进入 `__VEC_SCOPE__` 之前，将所有需要在 VF block 内使用的 tiling 参数和状态提取到局部变量：

```
// 在 ProcessOneLoop / ComputeSwiglu 等函数中，__VEC_SCOPE__ 之前：
uint32_t blockW = static_cast<uint32_t>(tilingData_->blockW);
uint32_t splitBlockH = static_cast<uint32_t>(tilingData_->splitBlockH);
uint32_t dimN = static_cast<uint32_t>(tilingData_->dimN);
uint32_t blockSize = static_cast<uint32_t>(tilingData_->blockSize);
// ... 其他频繁使用的 tiling 参数

__VEC_SCOPE__ {
    // 此处只使用上面的局部变量，不访问 tilingData_->xxx
    DoSomething(blockW, splitBlockH, dimN);
}
```

**辅助计算函数声明为 __simd_callee__**：ComputeScaleOcp、ComputeY1ToFP8、ComputeY2ToFP8 等辅助函数应声明为 `__simd_callee__`，通过参数传递局部变量，而非通过 `this->` 访问成员。这样它们会被内联到调用者的 VF block 中，不产生额外调度开销（参考 pitfalls_api.md §25a.2 第 3 条）。

**regbase __VEC_SCOPE__ 内的 RegTensor 使用**:
- SwiGLU 阶段需要约 6-8 个 fp32 RegTensor（x_left_fp32, x_right_fp32, neg_x, exp_result, sigmoid, silu, swiglu_result + 临时）
- MX scale 阶段复用参考算子的寄存器分配（约 20 个 RegTensor）
- 量化值阶段复用参考算子的寄存器分配

**多 dtype 分支处理**:
- `IsSameType<xDtype, half>::value` → FP16 输入需额外 Cast 到 BF16 再提取指数
- `IsSameType<y1Dtype, fp8_e4m3fn_t>::value` vs `fp8_e5m2_t` → 不同 elem_emax 常量
- `IsSameType<y1Dtype, fp4x2_e2m1_t>::value` → FP4 路径调用 ComputeFP4FromHalf

**边界条件处理**:
- 尾列块: dimNTail < blockW 时使用 DataCopyPad 右 padding
- 尾行块: dimMTail < splitBlockH 时 CopyIn 的行数为 dimMTail
- 奇数 scale block: dimMIsOdd/dimNIsOdd 时额外 pad 行/列使 scale 对齐
- Group 边界: 当基本块跨 group 时拆分处理（kernel 侧检查 group_index）

## Smoke Test（M1 验证用）
- dtype: bf16 输入, fp8_e5m2 输出
- shape: x=[64, 512] (M=64, 2N=512, N=256), group_index=[64] (单 group)
- 预期行为: 对 x 做 SwiGLU 得到 [64, 256] 结果，双轴 MX 量化输出 y1=[64,256] (fp8_e5m2), mx_quant1=[64,8] (e8m0), y2=[64,256] (fp8_e5m2), mx_quant2=[2,256] (e8m0)
