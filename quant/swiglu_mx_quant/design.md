# SwigluMxQuant 算子设计

## 基本信息
- 算子名: swiglu_mx_quant
- 类名: SwigluMxQuant
- 类别: quant
- 目标 repo: ops-nn

## 编程范式: regbase
选择理由: spec.json 指定 target_soc = ascend950，paradigm = regbase。ascend950 使用 regbase 命令式 MicroAPI（arch35 架构）。

## 算子概述

SwigluMxQuant 是 SwiGLU 激活 + MX（MicroScaling）动态量化的融合算子。输入 x 沿 activate_dim 维度对半拆分为 gate 和 up 两部分，执行 SiLU(gate) * up（即 SwiGLU 激活），然后对结果沿 axis 维度执行 block-wise MX 量化，输出量化后的 y（fp4/fp8）和 MX scale（fp8_e8m0）。

## 计算流程

### SwiGLU + DynamicMxQuant 复用架构

计算逻辑拆分为 SwiGLU 前处理 + DynamicMxQuant 复用两部分：

```
Input x (fp16/bf16)
  |
  +-- CopyIn: 沿 activate_dim 拆分为 gate 和 up，搬入 inQueue
  |
  +-- Compute 函数内:
  |   |
  |   +-- [SwiGLU VF] — SwiGLU 计算，结果写回 inLocal（覆盖原始数据）
  |   |     gate_fp32 = Cast(gate, fp32)
  |   |     up_fp32 = Cast(up, fp32)
  |   |     swiglu_fp32 = (gate_fp32 / (1 + Exp(-gate_fp32))) * up_fp32
  |   |     存储 fp32 结果到 inLocal（T=bf16 时直接 DataCopy fp32 到 UB）
  |   |
  |   +-- [DynamicMxQuant Compute] — 直接复用 dynamic_mx_quant 的 Compute 实现
  |         输入: inLocal 中的 SwiGLU fp32/bf16 结果
  |         ComputeMaxExp → ComputeScale → ComputeData
  |         输出: outLocal (量化数据), mxScaleLocal (scale)
  |
  +-- CopyOut: outLocal → GM(y), mxScaleLocal → GM(mxscale)
```

**架构设计要点**：
1. **MxQuant VF 100% 复用 DynamicMxQuant 代码**：直接复制 `dynamic_mx_quant_tail_axis.h`（FP4）和 `dynamic_mx_quant_tail_axis_fp8.h`（FP8）到本算子目录，不做任何修改。这些类已经过充分验证，包含完整的 ComputeMaxExp/ComputeScale/ComputeData/DeletePadData 实现。
2. **SwiGLU VF 是唯一新写的代码**：参考 `dequant_swiglu_quant` 的 SwiGLU 实现模式，在 regbase MicroAPI 中实现 SiLU(gate)*up 计算。
3. **数据流衔接**：SwiGLU VF 的输出直接写入 DynamicMxQuant 期望的 inLocal buffer 中，无需额外的 buffer 传递。SwiGLU 输出格式（fp32 或 bf16）与 DynamicMxQuant 的输入类型 T 匹配。
4. **group_index 不存在时**：SwigluMxQuant 的 regbase 类负责 CopyIn/CopyOut/Process 循环，Compute 内部串行调用 SwiGLU VF + DynamicMxQuant Compute 序列。DynamicMxQuant 的 Init/Process/CopyIn/CopyOut 不直接使用，仅复用其 Compute 内部的 VF 函数。

**复用文件清单**：
| 文件 | 来源 | 用途 |
|------|------|------|
| `dynamic_mx_quant_tail_axis.h` | DynamicMxQuant | FP4 MxQuant（ComputeMaxExp + ComputeScale + ComputeData） |
| `dynamic_mx_quant_tail_axis_fp8.h` | DynamicMxQuant | FP8 MxQuant（含 cuBLAS scale_alg=1 路径） |
| `dynamic_mx_quant_common.h` | DynamicMxQuant | MxQuant 常量定义 |
| `dynamic_mx_quant_post.h` | DynamicMxQuant | odd-scale 后处理 |

### SwiGLU VF（SwiGLU 激活向量函数）

**参考实现**：`dequant_swiglu_quant_dynamic_not_full_vf.h`

**功能**：计算 SiLU(gate) * up，输出 FP32 结果到 UB。

**设计要点**：
- 输入：gate 和 up 的 fp16/bf16 数据，位于 inLocal（CopyIn 搬入）
- 输出：SwiGLU 结果，**始终以 bfloat16 类型保存到 UB**
- 计算在 FP32 域进行，最终 Cast 回 BF16 后存入 UB
- 每次处理 sizePerRepeat = VecLen / sizeof(float) = 64 个元素

**内部计算流程**：
```
for each repeat:
    1. DataCopy<T, DIST_UNPACK_B16>(vregGate, gateAddr)     // 加载 gate (bf16/fp16 → 寄存器)
    2. DataCopy<T, DIST_UNPACK_B16>(vregUp, upAddr)         // 加载 up
    3. Cast<float, T>(gateFp32, vregGate, mask)              // 提升到 FP32
    4. Cast<float, T>(upFp32, vregUp, mask)
    5. Muls(negGate, gateFp32, -1.0)                         // -gate
    6. Exp(expNeg, negGate)                                   // e^(-gate)
    7. Adds(denom, expNeg, 1.0)                               // 1 + e^(-gate)
    8. Div(siluGate, gateFp32, denom)                         // SiLU(gate) = gate/(1+e^(-gate))
    9. Mul(result, siluGate, upFp32)                          // SwiGLU = SiLU(gate) * up
   10. Cast<bf16, float>(bf16Result, result, mask)            // FP32 → BF16
   11. DataCopy<bf16, DIST_PACK_B32>(bf16DstAddr, bf16Result, mask) // 存 BF16 到 UB
```

> **注意**：SwiGLU 的计算结果始终在 UB 中保存为 bfloat16 类型。后续 DynamicMxQuant 的 Compute 从 UB 读取 bfloat16 数据进行 MX 量化，类型 T=bfloat16_t。

### MxQuant：直接复用 DynamicMxQuant

**复用方式**：直接复制 `dynamic_mx_quant_tail_axis.h`（FP4 路径）和 `dynamic_mx_quant_tail_axis_fp8.h`（FP8 路径）到本算子目录，**不做任何修改**。

这两个类包含完整的 MX 量化实现：
- `ComputeMaxExp`：提取 BF16 指数域 → ReduceMax
- `ComputeScale`：计算 shared exponent + halfScale（含 OCP 和 cuBLAS 两种算法）
- `ComputeData`：halfScale 广播乘 → Cast 到 FP4/FP8
- `DeletePadData`：尾块 padding 数据删除
- 完整的 buffer 管理（maxExpBuffer_, maxhalfScaleBuffer_, outBuffer_）

SwigluMxQuant 的 regbase Compute 中，SwiGLU 结果准备好后，直接构造与 DynamicMxQuant Compute 相同的调用序列。

### 数据拆分策略

#### swiglu_mode 参数

`swiglu_mode` 控制 SwiGLU 的数据拆分方式：

**swiglu_mode = 0（左右拆分，默认）**：
沿 activate_dim 维度将输入对半拆分为左半（A）和右半（B）。默认情况下 A=gate, B=up：
```
result = SiLU(A) * B = (A * sigmoid(A)) * B
```
当 `activate_left = True` 时，交换 A/B 角色：
```
A = x[..., 0:H]  → up（不激活）
B = x[..., H:2H] → gate（经 SiLU 激活）
result = A * SiLU(B)
```
当 `activate_left = False`（默认）时：
```
A = x[..., 0:H]  → gate（经 SiLU 激活）
B = x[..., H:2H] → up（不激活）
result = SiLU(A) * B
```

**swiglu_mode = 1（奇偶拆分，变体 SwiGLU）**：
按奇偶下标拆分：偶数位为 x_glu，奇数位为 x_linear。使用 clamp_limit、glu_alpha、glu_bias 参数：
```
x_glu    = clamp(x[..., 0::2], 0, clamp_limit)        # 偶数位，clamp 到 [0, clamp_limit]
x_linear = clamp(x[..., 1::2], -clamp_limit, clamp_limit)  # 奇数位，clamp 到 [-clamp_limit, clamp_limit]
out_glu  = x_glu * sigmoid(glu_alpha * x_glu)          # 带 alpha 的 Swish
result   = out_glu * (x_linear + glu_bias)              # 乘以 (线性部分 + bias)
```
> 注：swiglu_mode=1 时 `activate_left` 参数不生效。

#### activate_left 参数

仅在 `swiglu_mode = 0` 时生效。控制左右拆分后哪一半作为 gate（经 SiLU 激活），哪一半作为 up（直通）。

| activate_left | gate 侧 | up 侧 | 计算公式 |
|:---:|:---:|:---:|:---|
| False（默认） | 左半 x[..., 0:H] | 右半 x[..., H:2H] | SiLU(left) * right |
| True | 右半 x[..., H:2H] | 左半 x[..., 0:H] | left * SiLU(right) |

> 实现方式：CopyIn 阶段交换 gate/up 的 GM 偏移即可，VF1 逻辑不变。

### group_index 与 group_mode

#### 功能概述

`group_index` 是可选的 1D 整数张量，用于将输入行（preAxisSize 方向）划分为若干 group，每个 group 独立进行 MX scale 计算。这使得不同 group 的数据范围互不影响 scale 精度。

功能类似 `grouped_dynamic_mx_quant` 算子中的 `group` 参数。

#### group_mode 语义

`group_mode` 控制 `group_index` 中数值的解释方式：

**group_mode = 0（count 模式）**：
`group_index[i]` 表示第 i 个 group 包含的**行数**。
```
例：group_index = [5, 7, 8]
  group 0: rows 0~4   (5 行)
  group 1: rows 5~11  (7 行)
  group 2: rows 12~19 (8 行)
```
Kernel 内需要前缀和转换：`cumsum[i] = sum(group_index[0:i+1])`

**group_mode = 1（cumsum 模式）**：
`group_index[i]` 表示前 i+1 个 group 的**累计行数**（即第 i 个 group 的结束行索引）。
```
例：group_index = [5, 12, 20]
  group 0: rows 0~4   (5 行)
  group 1: rows 5~11  (7 行)
  group 2: rows 12~19 (8 行)
```
Kernel 可直接使用，无需转换。

#### 对 MX 量化的影响

- 每个 group 的行**独立计算** MX scale（shared exponent），group 边界处 scale 不跨组
- 输出 mxscale 的行维度与输入行一一对应，但 group 划分确保量化精度在组内最优
- 当 `group_index = nullptr` 时，所有行视为同一个 group，退化为无 group 模式

#### Tiling 影响

当存在 group_index 时：
- 单核处理（或按 group 分核），确保每个 group 的行连续处理
- `ProcessWithGroupIndex()` 路径：外层循环 group，内层循环 group 内的行批次
- group_index 从 GM 读取到 groupIndexGm_，按需获取各 group 的行范围

### scale_alg 参数

`scale_alg` 控制 MX 量化中 shared exponent 的计算算法：

**scale_alg = 0（OCP，默认）**：
遵循 OCP Microscaling 规范，直接在 BF16 指数域操作：
1. 提取 BF16 指数域：`exp = bf16_bits & 0x7F80`
2. 取 block 内最大指数：`maxExp = max(exp_i)`
3. Clamp：`maxExp = max(maxExp, dstTypeMaxExp)`
4. 计算 scale：`scale_e8m0 = (maxExp - dstTypeMaxExp) >> 7`

**scale_alg = 1（cuBLAS）**：
使用 cuBLAS 兼容的归一化方式，在 FP32 域操作：
1. 取绝对值并乘以 `inv_dtype_max`（E4M3: 1/448, E5M2: 1/57344）
2. 在 FP32 域提取指数和尾数
3. 使用尾数参与舍入决策（条件更复杂）
4. 两种算法在大多数情况下结果相同，但在边界值附近可能有 ±1 差异

> 当前 kernel 中 scale_alg 通过 tiling 传入，VF2 内部按 scaleAlg_ 分支到不同的 ComputeMaxExp/ComputeScale 实现。

### 数据拆分布局

**activate_dim = -1（最后维）**：输入 x 的最后维大小为 2H，沿该维拆分为前半 gate[..., 0:H] 和后半 up[..., H:2H]。在内存中 gate 和 up 数据是连续交替排列的（gate_row 紧接 up_row），可通过偏移访问。SwiGLU 输出最后维大小为 H。

**activate_dim = -2（倒数第二维）**：输入 x 的倒数第二维大小为 2M，拆分为 gate[..., 0:M, :] 和 up[..., M:2M, :]。gate 和 up 各占连续的 M 行。SwiGLU 输出倒数第二维大小为 M。

### regbase 数据流总结（SwiGLU + DynamicMxQuant 复用架构）

```
GM --DataCopyPad--> UB(inQueue) [fp16/bf16 gate+up 输入]
  |
  Compute 函数内:
  |
  +--- inLocal = inQueue.DeQue<T>()
  |    提取 gate/up 地址 (inLocal 的前半/后半)
  |
  +--- [SwiGLU VF]: 从 inLocal 读 gate/up，计算 SiLU(gate)*up
  |     __VEC_SCOPE__ {
  |       DIST_UNPACK_B16 加载 gate/up
  |       Cast → FP32 计算 SiLU → Mul
  |       Cast FP32→BF16 → DIST_PACK_B32 存 BF16 到 UB
  |     }
  |     输出: UB 中存放 SwiGLU 的 bfloat16 结果
  |
  +--- [DynamicMxQuant VF 序列]: 直接复用已验证代码
  |     srcAddr = inLocal.GetPhyAddr()  // SwiGLU 结果
  |     maxExpBuffer_, maxhalfScaleBuffer_ = VECCALC buffers
  |     mxScaleLocal = mxScaleQueue_.AllocTensor<uint16_t>()
  |     outLocal = outQueue_.AllocTensor<int8_t>()
  |
  |     ComputeMaxExp(srcAddr, maxExpAddr, totalCount, loopNum)
  |     ComputeScale(maxExpAddr, mxScaleAddr, halfScaleAddr, totalScale, loopNumScale)
  |     ComputeData(srcAddr, halfScaleAddr, outAddr, totalCount, loopNum)
  |     [if pad: DeletePadData]
  |
  +--- inQueue.FreeTensor(inLocal)
  |    outQueue.EnQue(outLocal)
  |    mxScaleQueue.EnQue(mxScaleLocal)
  |
CopyOut:
  DataCopyPad: UB(outQueue) --> GM(y)
  DataCopyPad: UB(mxScaleQueue) --> GM(mxscale) / workspace
```

**关键变更**：
- 不再使用独立的 swigluBuffer_，SwiGLU 结果直接写回 inLocal
- MxQuant 的 maxExpBuffer_ 和 maxhalfScaleBuffer_ 作为独立的 VECCALC buffer 分配（与 DynamicMxQuant 一致）
- mxScaleQueue_ 使用 `AllocTensor<uint16_t>`（与 DynamicMxQuant 一致）
- outBuffer_ 用于 pad 场景的 DeletePadData（与 DynamicMxQuant 一致）

## 数值格式说明

### 涉及的数据格式

| 格式 | 位布局 [S:E:M] | Bias | 最大值 | 最小非零正值 | 特殊值 |
|------|----------------|------|--------|-------------|--------|
| FP16 | [1:5:10] | 15 | 65504 | 2^-24 | INF=0x7c00, NAN=0x7c01+ |
| BF16 | [1:8:7] | 127 | ~3.39e38 | 2^-133 | INF=0x7f80, NAN=0x7f81+ |
| FP32 | [1:8:23] | 127 | ~3.40e38 | 2^-149 | INF=0x7f800000 |
| FP4_E2M1 | [0:2:1] | 1 | 6.0 | 0.5 | 无 INF/NAN |
| FP4_E1M2 | [0:1:2] | 0 | 1.75 | 0.25 | 无 INF/NAN |
| FP8_E4M3FN | [1:4:3] | 7 | 448 | 2^-9 | NAN=0x7f |
| FP8_E5M2 | [1:5:2] | 15 | 57344 | 2^-16 | INF=0x7c, NAN=0x7d+ |
| FP8_E8M0 | [1:8:0] | 127 | 2^127 | 2^-127 | NAN=0xFF |

### 关键常量标注

| 常量名 | 值 (hex) | 含义 | 推导 |
|--------|----------|------|------|
| `BF16_EMASK_AND_INF_VAL` (MAX_EXP_FOR_BF16) | `0x7f80` | BF16 指数域掩码 / INF 值 | BF16 格式 [S:E:M]=[1:8:7]，指数占 bit14-bit7，掩码 = 0111_1111_1000_0000 = 0x7f80 |
| `BF16_NAN_VAL` (NAN_CUSTOMIZATION) | `0x7f81` | BF16 自定义 NAN 值 | 指数全1 + 尾数非零 = 0x7f80 + 0x01 = 0x7f81 |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E4M3` (FP8_E4M3_MAX_EXP) | `0x0400` | E4M3 最大指数在 BF16 指数域中的表示 | E4M3 emax=8, 对应 BF16 biased exp = 8+127 = 135 = 0x87, 右移7位后为 0x87<<0 存于指数域 = 0x0400（BF16 指数域位移后） |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E5M2` (FP8_E5M2_MAX_EXP) | `0x0780` | E5M2 最大指数在 BF16 指数域中的表示 | E5M2 emax=15, biased exp = 15+127 = 142 = 0x8E, 指数域表示 = 0x0780 |
| `BF16_EXP_BIAS` | `0x7f00` | BF16 指数偏移 127 在指数域的表示 | 127 << 7 = 0x3F80...取 BF16 位域 = 0x7F00（即 bias=127 左移到指数位置） |
| `BF16_EXP_INVSUB` (由 BF16_EXP_BIAS - sharedExp 计算) | 动态 | invScale 的 BF16 指数编码 | invScale = 2^(-sharedExp_unbiased)，对应 BF16 biased exp = 127 - sharedExp_unbiased |
| `BF16_EXP_SHR_BITS` (SHR_NUM_FOR_BF16) | `7` | BF16 指数域右移位数 | BF16 = [1:8:7]，尾数 7 位，指数需右移 7 位提取 |
| `FP8_E8M0_NAN_VAL` (MAX_EXP_FOR_FP8) | `0x00FF` | E8M0 格式 NAN 标记 | E8M0 无尾数，指数全1 = 0xFF = NAN |
| `FP8_E8M0_SPECIAL_MIN` | `0x0000` | E8M0 格式零表示 | 输入全零时 scale = 0 |
| `FP4_E2M1_BF16_MAX_EXP` | `0x0100` | E2M1 最大指数对应的 BF16 指数域值 | E2M1 emax=2, biased=2+127=129=0x81, 指数域 0x0100（参考 dynamic_mx_quant） |
| `FP4_E1M2_MAX_EXP` | `0x0000` | E1M2 最大指数对应的 BF16 指数域值 | E1M2 emax=0, biased=0+127=127=0x7F, 计算中实际用 0x0000（特殊处理） |
| `SPECIAL_EXP_THRESHOLD` | `0x0040` | 特殊指数阈值 | 当 sharedExp == BF16_EXP_BIAS 时 halfScale 使用此值，对应 2^(-126)（次正规数边界） |
| `NEG_ZERO` | `0x80000000` | FP32 负零 | IEEE 754 符号位为1其余为0 |

### 量化算法推导

**MX (MicroScaling) 量化数学定义**：

对于一个 block 内的 32 个 FP32 值 {v_0, v_1, ..., v_31}：

1. **提取指数**：对每个 v_i，提取其 BF16 表示的指数域 e_i = (bf16(v_i) & 0x7F80)
2. **取最大指数**：maxExp = max(e_0, e_1, ..., e_31)
3. **计算 shared exponent**：sharedExp = maxExp - dstTypeMaxExp（FP4_E2M1: 0x0100, FP8_E4M3: 0x0400 等）
4. **编码为 e8m0 scale**：scale_e8m0 = sharedExp >> 7（右移 7 位得到 uint8 指数值）
5. **计算 invScale**：invScale_bf16 的指数域 = BF16_EXP_BIAS(0x7F00) - sharedExp（对应 2^(-sharedExp_unbiased)）
6. **量化**：q_i = Cast(bf16(v_i) * invScale_bf16, dst_type)（带 round_mode 的饱和截断）

**为什么用 microscaling**：共享指数使得 32 个元素只需一个 8-bit scale（存储开销仅 1/32），且 scale 用 e8m0 格式（纯指数，无尾数）可通过简单移位操作完成编码/解码。

### 端到端数值示例

输入 BF16 值：[1.5, -2.0, 0.5, 3.0, ...] (block 的前 4 个元素)

1. **提取指数**：
   - 1.5 (BF16 = 0x3FC0) → 指数域 = 0x3F80 & 0x7F80 = 0x3F00
   - 3.0 (BF16 = 0x4040) → 指数域 = 0x4000
   - maxExp = 0x4000（假设 block 最大值为 3.0）

2. **计算 scale（以 FP4_E2M1 为例）**：
   - sharedExp = 0x4000 - 0x0100 = 0x3F00
   - scale_e8m0 = 0x3F00 >> 7 = 0x7E = 126（unbiased = 126 - 127 = -1，即 scale = 2^(-1) = 0.5）
   - 实际 shared scale = 2^(maxExp_unbiased - dstTypeMaxExp_unbiased) = 2^(1-2) = 0.5

3. **计算 invScale**：
   - halfScale = 0x7F00 - 0x3F00 = 0x4000（对应 BF16 2.0，即 invScale = 1/0.5 = 2.0）

4. **量化**：
   - 1.5 * 2.0 = 3.0 → Cast to FP4_E2M1 → 3.0（精确表示）
   - -2.0 * 2.0 = -4.0 → Cast to FP4_E2M1 → -4.0（精确表示）

### 类型转换管线

| 步骤 | 转换 | 所属 VF | CastTrait | 原因 |
|------|------|---------|-----------|------|
| 1. 输入加载 | fp16/bf16 → RegTensor | VF1 | DIST_UNPACK_B16 | 半精度数据解包到 32 位寄存器 |
| 2. 提升 FP32 | half/bf16 → float | VF1 | CAST_BF16_FP16_TO_FP32 (RegLayout::ZERO, SAT::UNKNOWN, ZEROING) | SwiGLU 中 Exp/Div 需要 FP32 精度避免溢出 |
| 3. SwiGLU 后转 BF16 | float → bf16 | VF1 输出 | CAST_TRUNC (RegLayout::ZERO, NO_SAT, ZEROING, CAST_TRUNC) | VF1→VF2 接口：BF16 格式与 e8m0 指数域天然对齐（8 位指数），截断模式避免向上舍入改变指数 |
| 4. VF2 加载 BF16 | bf16 → 奇偶分离 | VF2 | DIST_DINTLV_B16 | 提取 BF16 指数域需要奇偶分离 |
| 5. 量化 Cast | bf16 → fp4/fp8 | VF2 | RegLayout::ZERO, SAT::UNKNOWN, ZEROING, round_mode | 最终量化输出，round_mode 由 TilingData 传入 |

**为什么不能跳过 FP32**：SwiGLU 中的 Exp(-gate) 在 fp16 精度下容易溢出（fp16 范围仅 ~65504），BF16 精度也不足以保证 Div 运算精度。

**为什么 VF1 输出 BF16（而非 FP32）**：
1. MX 量化的 e8m0 scale 基于 BF16 8-bit 指数设计，FP32 的 23-bit 尾数会导致右移位数不同（23 vs 7），BF16 路径与 e8m0 编码天然对齐
2. BF16 占 2 bytes vs FP32 占 4 bytes，中间 buffer 内存减半，可容纳更多数据
3. 统一 VF2 的输入类型为 BF16，消除了 VF2 内部对 FP16/BF16 的分支判断

## UB Buffer 分配

### Buffer 清单

设 `E = ubFactorRow * ubFactorCol * blockSize`（每次 UB 加载的元素数），`N = ubFactorRow * ubFactorCol`（每次 UB 加载的 MX block 数 = scale 数量）。

| Buffer 名称 | 类型 | 大小（字节） | DB | 用途 |
|-------------|------|-------------|------|------|
| **inQueue** | `TQue<VECIN, DB>` | `2 * align(E * sizeof(T), 32)` | 是 | CopyIn 的 x 输入（gate + up 各占一半） |
| **outQueue** | `TQue<VECOUT, DB>` | FP4: `align(E/2, vlForHalfNumber)`; FP8: `align(E, 32)` | 是 | 量化后的 y 输出 |
| **outScaleQueue** | `TQue<VECOUT, DB>` | FP4: `align(N, 32)`; FP8: `align(N * sizeof(T), 32)` | 是 | MX scale (fp8_e8m0) 输出 |
| **swigluBuffer** | `TBuf<VECCALC>` | `align(E * sizeof(bfloat16_t), 32)` | 否 | SwiGLU bf16 中间结果 |
| **maxExpBuffer** | `TBuf<VECCALC>` | `align(N * sizeof(T), 32)` | 否 | ComputeMaxExp 临时存储 |
| **maxhalfScaleBuffer** | `TBuf<VECCALC>` | `align(N * sizeof(T), 32)` | 否 | 保存 1/scale (halfScale) 结果 |

### 与 DynamicMxQuant 的对齐

- **outScaleQueue**：FP4 和 FP8 大小不同，与 `dynamic_mx_quant_tail_axis.h`（FP4）和 `dynamic_mx_quant_tail_axis_fp8.h`（FP8）的 `mxScaleQueue_` 分配保持一致
- **maxExpBuffer / maxhalfScaleBuffer**：作为独立 `TBuf<VECCALC>` 分配，与 DynamicMxQuant 的 `maxExpBuffer_` / `maxhalfScaleBuffer_` 一致。不再嵌入 swigluBuffer 中
- **swigluBuffer**：SwigluMxQuant 独有，纯存储 SwiGLU 的 bf16 中间结果，不嵌入其他数据
- **inQueue**：SwigluMxQuant 分配 2 倍大小（gate + up），DynamicMxQuant 只需 1 倍（直接输入）

### 注意事项

1. **outScaleQueue 的 AllocTensor 类型**：Compute 中使用 `AllocTensor<uint16_t>()`（与参考一致），CopyOut 中使用 `DeQue<uint8_t>()`。DIST_PACK_B16 以 uint16_t 指针步进写入，需要 uint16_t 级别的空间
2. **FP8 的 outBuffer**：DynamicMxQuant FP8 有 `outBuffer_` 用于 `DeletePadData`。当前 scope 下如果存在 pad 场景，需要额外分配此 buffer（或在 FP8 路径中添加）

## 性能策略

### Full-Load 可行性分析

- UB 预算: 248 KB = 253952 bytes（ascend950 hardware_spec.md 第 3 节）
- 对于 activate_dim=-1 场景，单行内存占用（假设最后维大小 2H）：
  - 输入 buffer: 2H * 2 bytes (fp16/bf16) = 4H bytes
  - swigluBuffer (BF16 中间结果): H * 2 bytes = 2H bytes
  - 输出 FP4 buffer: H / 2 bytes
  - mxscale buffer: ceil(H/32) bytes
  - maxExp + halfScale 缓冲: 2 * ceil(H/32) * 2 bytes
  - 合计约 6.5H + overhead bytes
- 单 buffer 约 6.5H bytes；double buffer（inQueue + outQueue + mxScaleQueue）约 13H + 2.5H(swiglu+work) bytes
- Full-Load 阈值: H <= 253952 / 15.5 ≈ 16384 → H <= ~16K 时可 full-load（单行），大多数 LLM 场景 H=4096/8192 满足
- 判定: **支持 full-load 和 non-full-load 两种路径**

**注意**：由于 VF1 输出 BF16（2 bytes）而非 FP32（4 bytes），swigluBuffer 的内存占用从 4H 降低为 2H，UB 利用率更优。

### Full-Load 路径

当单核分配的所有数据可以一次性放入 UB 时使用。tiling 预先计算 ubFactor 使得所有 block 一次加载完毕，减少循环次数。

### Non-Full-Load 路径

当数据量超出 UB 时，按基本块为粒度进行分块循环：
- axis=-1（基本块 1x256）：外层循环按 ubFactorRow 行为一批，内层循环按 ubFactorCol 个基本块（每个 256 列）为一次 UB 加载
- axis=-2（基本块 64x128）：外层循环按行方向基本块（每个 64 行），内层循环按列方向基本块（每个 128 列）
- 每次循环: CopyIn → VF1(SwiGLU) → VF2(MxQuant) → CopyOut
- 尾基本块不足完整尺寸时使用 DataCopyPad 补零

### 归约策略

本算子的归约是 block 级 ReduceMax（每 32 元素取最大指数），不是全局归约。使用 MicroAPI::ReduceMaxWithDataBlock 向量化操作，无需 for 循环 + GetValue() 标量方式。

### Double-Buffer 适用性

- 适用: 是
- 理由: 数据搬运量（MTE2/MTE3）与 Vector 计算量相当，double buffer 可以隐藏搬运延迟。参考 dynamic_mx_quant 使用 DB_BUFFER=2。
- 实现: inQueue/outQueue/mxScaleQueue 均使用 DB_BUFFER=2。

## Tiling 策略

### 框架: 手写 custom tiling

由于 SwigluMxQuant 涉及 SwiGLU 拆分 + block-wise 量化 + mxscale 输出，数据流复杂，不适合使用 ElewiseBaseTiling 或 BroadcastBaseTiling 框架，需要手写 tiling。

### 基本块（Basic Block）定义

Tiling 采用**基本块（basic block）**策略进行切分。基本块是 tiling 的最小不可分割调度单位，所有 UB 分配、多核切分、循环迭代都以基本块的整数倍为粒度。基本块的尺寸由量化轴 axis 决定：

| axis | 基本块尺寸 | 含义 | 设计理由 |
|------|-----------|------|---------|
| **-1** | **1x256**（1 行 x 256 列） | 1 行数据，256 个元素（= 8 个 MX block，每 block 32 元素） | axis=-1 时量化沿最后维执行，基本块覆盖 8 个连续 MX block，保证 ReduceMax 和 scale 计算在基本块内完整闭合。256 元素 = 256x2B(bf16) = 512B，满足 32B 对齐 |
| **-2** | **64x128**（64 行 x 128 列） | 64 行数据，每行 128 个元素 | axis=-2 时量化沿倒数第二维执行，每个 MX block 跨 32 行同一列位置。64 行 = 2 个 MX block 高度（32x2），128 列保证每行数据量适中。64x128x2B(bf16) = 16KB，适合 UB 容量 |

**基本块与 MX block 的关系**：
- MX 量化的 block_size = 32，即每 32 个元素共享一个 e8m0 scale
- axis=-1 时：基本块 1x256 包含 256/32 = 8 个 MX block（水平方向）
- axis=-2 时：基本块 64x128 包含 64/32 = 2 个 MX block（垂直方向），每个 MX block 跨 32 行

### 基于基本块的切分逻辑

#### axis=-1（基本块 1x256）

**数据视图**（SwiGLU 后的输出，最后维大小 H）：
```
总数据: [totalRows, H]
基本块: [1, 256]
```

**切分步骤**：
1. **列方向基本块数**：`numBasicBlocksCol = ceil(H / 256)`
2. **行方向基本块数**：`numBasicBlocksRow = totalRows`（每行是一个独立的基本块行）
3. **UB 容量计算**：根据 UB 预算（248KB）计算单次可容纳的基本块数量：
   - 单个基本块 UB 占用（双 VF 架构）：
     - 输入 256*2B(input) = 512B
     - swigluBuffer 256*2B(BF16 中间结果) = 512B
     - 输出 FP4: 128B, 或 FP8: 256B
     - scale: 8B + halfScale: 8B + maxExp: 8B
     - 合计约 1.2KB（FP4）/ 1.3KB（FP8）
   - Double buffer 下单基本块约 2.6KB
   - UB 可容纳约 248KB / 2.6KB ≈ 95 个基本块
   - `ubFactorRow`：UB 内一次处理的行数
   - `ubFactorCol`：UB 内一次处理的列方向基本块数
4. **多核切分**：按行维度将 totalRows 均分到各核：
   - `blockFactor = ceil(totalRows / usedCoreNum)`（每核处理的行数）
   - `tailBlockFactor`：尾核处理的行数
5. **核内循环**：每核按 `ubFactorRow` 行为一批，每批内按 `ubFactorCol` 个基本块为一次 UB 加载：
   ```
   for (rowBatch = 0; rowBatch < blockFactor; rowBatch += ubFactorRow):
       for (colBatch = 0; colBatch < numBasicBlocksCol; colBatch += ubFactorCol):
           CopyIn(rowBatch, colBatch * 256, ubFactorRow, ubFactorCol * 256)
           VF1: SwigluVF(gate, up, swigluBuffer, count)
           VF2: MxQuantVF(swigluBuffer, outQueue, mxScaleQueue, ...)
           CopyOut(quantized_data, mxscale)
   ```

#### axis=-2（基本块 64x128）

**数据视图**（SwiGLU 后的输出，倒数第二维大小 M，最后维大小 K）：
```
总数据: [M, K]
基本块: [64, 128]
```

**切分步骤**：
1. **行方向基本块数**：`numBasicBlocksRow = ceil(M / 64)`
2. **列方向基本块数**：`numBasicBlocksCol = ceil(K / 128)`
3. **UB 容量计算**：
   - 单个基本块 UB 占用（双 VF 架构）：
     - 输入 64x128x2B(input) = 16KB
     - swigluBuffer 64x128x2B(BF16) = 16KB
     - 输出 FP4: 4KB, 或 FP8: 8KB
     - scale + halfScale + maxExp: 约 0.75KB
     - 合计约 37KB（FP4）/ 41KB（FP8）
   - Double buffer 下（inQueue + outQueue + mxScaleQueue）约 53KB + 17KB(swiglu+work) = 70KB
   - UB 可容纳约 248KB / 70KB ≈ 3 个基本块（一般一次处理 1 个基本块）
   - `ubFactorRow`：UB 内一次处理的基本块行数（通常为 1，即 64 行）
   - `ubFactorCol`：UB 内一次处理的基本块列数（通常为 1，即 128 列）
4. **多核切分**：按行方向基本块数均分到各核：
   - `blockFactor = ceil(numBasicBlocksRow / usedCoreNum)`
   - 每核处理 `blockFactor` 个行方向基本块，每个基本块覆盖 64 行
5. **核内循环**：
   ```
   for (rowBlock = 0; rowBlock < blockFactor; rowBlock++):
       for (colBlock = 0; colBlock < numBasicBlocksCol; colBlock++):
           startRow = rowBlock * 64
           startCol = colBlock * 128
           actualRows = min(64, M - startRow)
           actualCols = min(128, K - startCol)
           CopyIn(startRow, startCol, actualRows, actualCols)
           VF1: SwigluVF(gate, up, swigluBuffer, count)
           VF2: MxQuantVF(swigluBuffer, outQueue, mxScaleQueue, ...)
           CopyOut(quantized_data, mxscale)
   ```

#### 尾块处理

当数据维度不能被基本块尺寸整除时，最后一个基本块为尾块：
- axis=-1：尾列基本块的实际列数 = H mod 256（若非零），不足 256 列时 pad 到 32 的倍数（MX block 对齐）
- axis=-2：尾行基本块的实际行数 = M mod 64（若非零），尾列基本块的实际列数 = K mod 128（若非零）
- 尾块使用 DataCopyPad 进行 zero padding，量化后通过 DeletePadData 去除多余数据

### TilingKey 编码方案

采用四位数编码，参考 dynamic_mx_quant 的设计：

```
千位: 输入 dtype
  1 = fp16
  2 = bf16

百位: 输出 dtype (dst_type)
  0 = FP4_E2M1 (dst_type=40)
  1 = FP4_E1M2 (dst_type=41)
  2 = FP8_E4M3FN (dst_type=36)
  3 = FP8_E5M2 (dst_type=35)

十位: axis + activate_dim 组合策略
  0 = activate_dim=-1, axis=-1 (尾轴全融合, 最常见)
  1 = activate_dim=-1, axis=-2 (尾轴激活, 非尾轴量化)
  2 = activate_dim=-2, axis=-1 (非尾轴激活, 尾轴量化)
  3 = activate_dim=-2, axis=-2 (非尾轴全融合)

个位: scale 奇偶 + full-load 标志
  0 = 偶数 scale 场景（无需 post 操作）+ non-full-load
  1 = 奇数 scale 场景（需 post 操作）+ non-full-load
  4 = full-load 路径
  5 = full-load + 奇数 scale
```

### 完整 TilingKey 表（核心组合，共 8 个注册 kernel）

由于 spec.json 定义 8 种 kernel 注册组合（2 输入 dtype * 4 输出 dtype），每种组合内根据运行时 axis/activate_dim 选择不同策略。每个注册 kernel 编译时固定 input_dtype 和 output_dtype，运行时由 tiling 选择策略路径。

**首批实现的 TilingKey（覆盖最常见场景 activate_dim=-1, axis=-1）**：

| TilingKey | 输入 | 输出 | 策略 | 说明 |
|-----------|------|------|------|------|
| 1000 | fp16 | FP4_E2M1 | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 1004 | fp16 | FP4_E2M1 | actdim=-1,axis=-1,full-load | 全加载路径 |
| 1001 | fp16 | FP4_E2M1 | actdim=-1,axis=-1,odd-scale | 奇数 scale 需 post |
| 1100 | fp16 | FP4_E1M2 | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 1104 | fp16 | FP4_E1M2 | actdim=-1,axis=-1,full-load | 全加载路径 |
| 1200 | fp16 | FP8_E4M3FN | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 1204 | fp16 | FP8_E4M3FN | actdim=-1,axis=-1,full-load | 全加载路径 |
| 1300 | fp16 | FP8_E5M2 | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 1304 | fp16 | FP8_E5M2 | actdim=-1,axis=-1,full-load | 全加载路径 |
| 2000 | bf16 | FP4_E2M1 | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 2004 | bf16 | FP4_E2M1 | actdim=-1,axis=-1,full-load | 全加载路径 |
| 2001 | bf16 | FP4_E2M1 | actdim=-1,axis=-1,odd-scale | 奇数 scale 需 post |
| 2100 | bf16 | FP4_E1M2 | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 2200 | bf16 | FP8_E4M3FN | actdim=-1,axis=-1,non-full-load | 标准路径 |
| 2300 | bf16 | FP8_E5M2 | actdim=-1,axis=-1,non-full-load | 标准路径 |

**扩展 TilingKey（activate_dim=-2 或 axis=-2 场景）**：

| TilingKey | 策略 | 说明 |
|-----------|------|------|
| X0X0 | actdim=-1, axis=-1 | 尾轴全融合（上表已列） |
| X0X1 | actdim=-1, axis=-2 | 尾轴激活 + 非尾轴量化 |
| X0X2 | actdim=-2, axis=-1 | 非尾轴激活 + 尾轴量化 |
| X0X3 | actdim=-2, axis=-2 | 非尾轴全融合 |

（X 表示千位和百位按上表，十位和个位组合。完整表过大，实现时按需展开。）

### TilingData 结构体

```cpp
namespace SwigluMxQuantNs {
struct SwigluMxQuantTilingData {
    int64_t totalCoreNum;         // 总核数
    int64_t usedCoreNum;          // 实际使用核数
    int64_t blockFactor;          // 单核处理的基本块批次数（行方向）
    int64_t tailBlockFactor;      // 尾核处理的基本块批次数

    // 基本块参数
    int64_t basicBlockRows;       // 基本块行数: axis=-1 时为 1, axis=-2 时为 64
    int64_t basicBlockCols;       // 基本块列数: axis=-1 时为 256, axis=-2 时为 128
    int64_t numBasicBlocksRow;    // 行方向基本块总数
    int64_t numBasicBlocksCol;    // 列方向基本块总数

    // UB 容量参数（以基本块为单位）
    int64_t ubFactorRow;          // UB 单次处理的行数（axis=-1 时为行数，axis=-2 时为基本块行数x64）
    int64_t ubFactorCol;          // UB 单次处理的列方向基本块数
    int64_t tailUbFactorRow;      // 尾循环处理行数
    int64_t tailUbFactorCol;      // 尾循环处理列方向基本块数

    int64_t activateDim;          // -1 或 -2
    int64_t axis;                 // 量化轴 -1 或 -2
    int64_t dstType;              // 输出类型枚举 (35/36/40/41)
    int64_t roundMode;            // 舍入模式
    int64_t scaleAlg;             // scale 算法 (0=OCP,1=cuBLAS,2=RNE)
    int64_t blockSize;            // MX block size，固定 32

    int64_t inputHalfDim;         // SwiGLU 拆分后半维大小 H
    int64_t inputFullDim;         // SwiGLU 拆分前全维大小 2H
    int64_t preAxisSize;          // 量化轴前的合并维度大小
    int64_t postAxisSize;         // 量化轴后的合并维度大小
    int64_t blockSizeNumInAxis;   // axis 轴上 MX block 数 = ceil(axis_dim/32)

    int64_t isPad;                // 尾基本块是否需要 pad（数据不满基本块尺寸）
    int64_t tailBlockSize;        // 最后一个 MX block 的实际元素数
    int64_t tailBasicBlockRows;   // 尾行基本块的实际行数（axis=-2 时 M mod 64）
    int64_t tailBasicBlockCols;   // 尾列基本块的实际列数（axis=-1 时 H mod 256, axis=-2 时 K mod 128）
    int64_t mxScaleSize;          // mxscale 数据总大小

    int64_t tilingKey;            // 当前选中的 TilingKey

    int64_t isSplitDim1;          // 是否在列方向切分（多核分担列方向基本块）
    int64_t cutNumberForDim1;     // 列方向切分份数
    int64_t dim1EachCoreForSplitDim1;  // 列方向切分后每核基本块数

    float maxDtypeValue;          // scale_alg=2 时使用
};
}
```

### Workspace

- 大小: 16 MB（16777216 bytes）
- 用途: 奇数 scale 场景的 post 处理中间缓冲（将 scale 从 workspace 拷回 mxscale GM）

### BlockDim

通过 platform.GetCoreNumAiv() 获取可用 Vector Core 数（ascend950 = 64），然后根据数据量计算 usedCoreNum：
- axis=-1 时：`usedCoreNum = min(totalRows, coreNum)`（按行维度并行，每行含若干 1x256 基本块）
- axis=-2 时：`usedCoreNum = min(numBasicBlocksRow, coreNum)`（按行方向基本块数并行，每个基本块覆盖 64 行）
- 通过 context->SetBlockDim(usedCoreNum) 设置

## 内存估算（双 VF 架构）

以 activate_dim=-1, H=4096, fp16 输入, FP4_E2M1 输出为例：

### 输入 Buffer（double buffer, inQueue）
- 单次加载: ubFactorRow * ubFactorCol * basicBlockCols * sizeof(fp16)
- 典型（axis=-1）: 4 行 * 16 基本块 * 256 * 2 = 32768 bytes = 32 KB
- Double buffer: 64 KB

### SwiGLU 中间 Buffer（VECCALC, swigluBuffer）
- VF1 输出 BF16 存储空间: ubFactorRow * ubFactorCol * basicBlockCols * sizeof(bf16)
- 典型: 4 * 16 * 256 * 2 = 32768 bytes = 32 KB
- 单 buffer（不需要 double buffer，VF1 写完 VF2 立即读取）: 32 KB

### 输出 Buffer（double buffer, outQueue）
- 量化后 FP4: 4 * 16 * 256 / 2 = 8192 bytes = 8 KB
- Double buffer: 16 KB

### MxScale Buffer（double buffer, mxScaleQueue）
- 每行 ceil(4096/32) = 128 个 scale，每个 1 byte
- 4 行 * 128 = 512 bytes，对齐后 1 KB
- Double buffer: 2 KB

### 工作 Buffer（VECCALC）
- maxExpBuffer: 4 * 128 * 2 = 1 KB
- halfScaleBuffer: 4 * 128 * 2 = 1 KB
- outBuffer (用于 pad 场景): 8 KB

### 总计估算
- 约 64 + 32 + 16 + 2 + 10 = 124 KB
- UB 预算 248 KB，余量充足（余量 ~124 KB）

**与旧设计对比**：旧设计 swigluBuffer 用 FP32（4 bytes/元素）= 64 KB；新设计用 BF16（2 bytes/元素）= 32 KB，节省 32 KB UB 空间。

## activate_dim 两种情况的内存布局和计算策略

### activate_dim = -1（最后维拆分）

**内存布局**：
```
输入 x shape: [..., 2H]
内存连续排列: row0[gate_0..gate_H-1, up_0..up_H-1], row1[...], ...
```

**拆分方式**：每行数据的前半为 gate，后半为 up。加载一整行后，gate 和 up 可通过 offset = H 直接定位。

**计算策略（双 VF）**：
1. DataCopyPad 加载一行 2H 个 fp16/bf16 元素到 UB（inQueue）
2. gate = inLocal[row, 0:H], up = inLocal[row, H:2H]
3. VF1: SwigluVF(gate, up, swigluBuffer, H) — 输出 H 个 BF16 到 swigluBuffer
4. VF2: MxQuantVF(swigluBuffer, outQueue, mxScaleQueue, ...) — 输出 y 和 mxscale
5. CopyOut y 和 mxscale 到 GM

**优势**：gate 和 up 在同一行内存中连续，只需一次 DataCopy。

### activate_dim = -2（倒数第二维拆分）

**内存布局**：
```
输入 x shape: [..., 2M, K]
内存排列: gate_row0[K], gate_row1[K], ..., gate_rowM-1[K], up_row0[K], ..., up_rowM-1[K]
```

**拆分方式**：前 M 行为 gate，后 M 行为 up。gate 和 up 在 GM 中间隔 M*K 个元素。

**计算策略（双 VF）**：
1. 需要两次 DataCopy：分别加载 gate 的第 i 行和 up 的第 i 行（偏移 = M * K * sizeof(T)）
2. 或者一次加载 2M 行，在 UB 中通过偏移取 gate/up
3. VF1: SwigluVF(gate, up, swigluBuffer, K) — 输出 K 个 BF16 到 swigluBuffer
4. VF2: MxQuantVF(swigluBuffer, outQueue, mxScaleQueue, ...)
5. CopyOut

**关键差异**：gate 和 up 不在同一内存段，需要更复杂的地址计算。tiling 需传入 inputFullDim 和 inputHalfDim 供 kernel 计算偏移。

## mxscale Shape 计算详解

mxscale 的 shape 计算是本算子最复杂的部分，必须严格按 IR 原型公式：

**输入**：
- act_shape = SwiGLU 后的输出形状（输入 x 的 activate_dim 维度减半）
- axis_idx = axis（若 axis < 0 则 axis_idx = axis + rank(act_shape)）
- blockSize = 32

**计算步骤**：

1. **轴维压缩**：`mxscale.shape[axis_idx] = ceil(act_shape[axis_idx] / blockSize)`
   - 例: act_shape=[B, 4096], axis=-1 → mxscale.shape=[B, ceil(4096/32)]=[B, 128]

2. **末维打包**：`mxscale.shape[-1] = (mxscale.shape[-1] + 1) // 2`
   - 例: mxscale.shape=[B, 128] → mxscale.shape=[B, 64]
   - 这是因为 fp8_e8m0 按 2 个一组紧凑打包（每 2 个 scale 存入 1 字节的实部/虚部）

3. **追加 [2]**：`mxscale.shape = mxscale.shape + [2]`
   - 例: mxscale.shape=[B, 64] → mxscale.shape=[B, 64, 2]
   - 末尾维度 2 用于存储实部/虚部（奇偶 scale 分开存储）

**示例**：
- 输入 x.shape = [4, 8192], activate_dim=-1
- act_shape = [4, 4096]（最后维减半）
- axis=-1, axis_idx=1
- Step 1: mxscale.shape = [4, ceil(4096/32)] = [4, 128]
- Step 2: mxscale.shape[-1] = (128+1)//2 = 64 → [4, 64]
- Step 3: 追加 [2] → [4, 64, 2]

**奇数 scale 场景**：当 ceil(axis_dim/blockSize) 为奇数时（如 axis_dim=96, blocks=3），(3+1)//2=2 但实际有 3 个 scale（2 个打包 + 1 个单独），需要 post 处理将第 3 个 scale 搬运到正确位置。对应 TilingKey 个位为 1 的路径。

## Dtype 分发

| 输入 dtype | 输出 dtype | dst_type | 计算类型 | TilingKey 千位 | TilingKey 百位 |
|-----------|-----------|----------|---------|---------------|---------------|
| fp16 | FP4_E2M1 | 40 | fp32→bf16→fp4 | 1 | 0 |
| fp16 | FP4_E1M2 | 41 | fp32→bf16→fp4 | 1 | 1 |
| fp16 | FP8_E4M3FN | 36 | fp32→bf16→fp8 | 1 | 2 |
| fp16 | FP8_E5M2 | 35 | fp32→bf16→fp8 | 1 | 3 |
| bf16 | FP4_E2M1 | 40 | fp32→bf16→fp4 | 2 | 0 |
| bf16 | FP4_E1M2 | 41 | fp32→bf16→fp4 | 2 | 1 |
| bf16 | FP8_E4M3FN | 36 | fp32→bf16→fp8 | 2 | 2 |
| bf16 | FP8_E5M2 | 35 | fp32→bf16→fp8 | 2 | 3 |

**FP4 vs FP8 量化路径差异（均在 VF2 内部处理）**：
- FP4 路径: BF16 → 提取指数/计算 scale → Mul(invScale) → Cast<FP4, BF16, castTrait> → Pack(DIST_PACK4_B32)
- FP8 路径: BF16 → 提取指数/计算 scale → Cast FP32 → Mul(invScale_fp32) → Cast<FP8, float, castTrait> → Pack(DIST_PACK_B16)

FP8 路径需要额外 Cast 回 FP32 再乘 invScale，因为 FP8 Cast 需要从 FP32 输入。参考 dynamic_mx_quant_not_tail_axis_fp8.h。

**注意**：由于 VF1 统一输出 BF16，VF2 的输入始终为 BF16，不再区分原始输入是 fp16 还是 bf16。这简化了 VF2 的模板参数。

## 文件清单

### Phase 1: Host + Skeleton

| 文件 | Phase | 说明 |
|------|-------|------|
| `op_host/swiglu_mx_quant_def.cpp` | P1 | 算子定义（Input/Output/Attr/AddConfig） |
| `op_host/swiglu_mx_quant_infershape.cpp` | P1 | Shape 推导（自定义：activate_dim 维度减半 + mxscale shape） |
| `op_host/arch35/swiglu_mx_quant_tiling_arch35.h` | P1 | Tiling 类声明 + CompileInfo 结构 |
| `op_host/arch35/swiglu_mx_quant_tiling_arch35.cpp` | P1 | Tiling 策略实现 |
| `op_kernel/swiglu_mx_quant_struct.h` | P1 | TilingData 结构体定义 |
| `op_kernel/swiglu_mx_quant_apt.cpp` | P1 | 核函数入口 + TILING_KEY_IS 分派 |
| `op_kernel/arch35/swiglu_mx_quant_regbase.h` | P1(骨架) | Kernel 主类声明（调度 VF1/VF2 的 Compute 框架） |

### Phase 2: Kernel Implementation

| 文件 | Phase | 说明 |
|------|-------|------|
| `op_kernel/arch35/swiglu_mx_quant_regbase.h` | P2(填充) | 完整 kernel 调度逻辑（CopyIn → VF1 → VF2 → CopyOut） |
| `op_kernel/arch35/swiglu_mx_quant_swiglu_vf.h` | P2 | **VF1: SwiGLU 向量函数**（独立文件，可复用） |
| `op_kernel/arch35/swiglu_mx_quant_mxquant_vf.h` | P2 | **VF2: MxQuant 向量函数**（独立文件，可复用） |
| `op_kernel/arch35/swiglu_mx_quant_common.h` | P2 | MX 量化通用常量和工具函数（BF16_EMASK 等常量定义） |
| `op_kernel/arch35/swiglu_mx_quant_fp8.h` | P2 | FP8 量化专用路径（VF2 内 FP8 分支实现） |
| `op_kernel/arch35/swiglu_mx_quant_post.h` | P2 | 奇数 scale post 处理 |

### 配置和辅助文件

| 文件 | 说明 |
|------|------|
| `CMakeLists.txt` | 构建配置（add_modules_sources, COMPUTE_UNIT=ascend950, TILING_DIR=arch35） |
| `README.md` | 算子文档 |

### 文件清单变更说明（相对旧设计）

| 变更类型 | 文件 | 说明 |
|---------|------|------|
| **新增** | `swiglu_mx_quant_swiglu_vf.h` | VF1 独立文件，封装 SwiGLU 激活计算 |
| **新增** | `swiglu_mx_quant_mxquant_vf.h` | VF2 独立文件，封装 MX 量化计算 |
| 保留 | `swiglu_mx_quant_regbase.h` | 改为调度框架，不再包含 VF 实现细节 |
| 保留 | `swiglu_mx_quant_common.h` | 常量定义不变 |
| 保留 | `swiglu_mx_quant_fp8.h` | FP8 路径实现，被 VF2 引用 |
| 保留 | `swiglu_mx_quant_post.h` | 奇数 scale post 处理不变 |

## 参考算子

- **dynamic_mx_quant**: 复用 MX 量化核心逻辑（ComputeMaxExp/ComputeScale/ComputeData 三步流程）、TilingKey 编码方案（千位=input_dtype, 百位=output_dtype）、TilingData 结构字段设计、奇数 scale post 处理模式。
- **dequant_swiglu_quant**: 复用 SwiGLU 计算模式（Muls(-1)->Exp->Adds(1)->Div->Mul 五步实现 SiLU*up）、**VF 函数拆分模式**（DequantAndSwiGlu 作为独立 VF、CalculateReduceMax/QuantAndCast 作为独立 VF），VF 通过 UB 缓冲解耦的架构范式。

## Phase 1: Host + Skeleton

### 1.1 Tiling 策略详解

**Tiling 类型**：手写 custom tiling（不使用 ElewiseBaseTiling/BroadcastBaseTiling），基于基本块（basic block）切分。

**基本块策略**：
- axis=-1：基本块 1x256（1 行 x 256 列 = 8 个 MX block）
- axis=-2：基本块 64x128（64 行 x 128 列 = 2 个 MX block 高度）
- 所有 UB 分配、多核切分、循环迭代均以基本块整数倍为粒度
- Host tiling 计算 `numBasicBlocksRow`、`numBasicBlocksCol`、`ubFactorRow`、`ubFactorCol` 等参数

**UB 预算分配（双 VF 架构）**：
Host tiling 在计算 ubFactor 时，需考虑 swigluBuffer 的 BF16 中间存储空间：
```
totalUbPerBasicBlock =
    inputSize (basicBlockCols * sizeof(T))              // inQueue
  + swigluSize (basicBlockCols * sizeof(bfloat16_t))    // swigluBuffer (BF16)
  + outputSize (basicBlockCols * outputElemSize)         // outQueue
  + scaleSize (ceil(basicBlockCols/32) * sizeof(uint8_t)) // mxScaleQueue
  + workSize (maxExp + halfScale + outBuffer)            // VECCALC
```

**TilingData 结构体字段清单**：见上方"TilingData 结构体"节（完整含类型和用途，包含 `basicBlockRows`、`basicBlockCols`、`numBasicBlocksRow`、`numBasicBlocksCol`、`tailBasicBlockRows`、`tailBasicBlockCols` 等基本块相关字段）。

**TilingKey 定义**：

```cpp
// 千位: 1=fp16, 2=bf16
// 百位: 0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2
// 十位: 0=actdim-1+axis-1, 1=actdim-1+axis-2, 2=actdim-2+axis-1, 3=actdim-2+axis-2
// 个位: 0=标准, 1=odd-scale, 4=full-load, 5=full-load+odd-scale
constexpr uint64_t TILING_KEY_FP16_FP4E2M1_LAST_LAST = 1000;
constexpr uint64_t TILING_KEY_FP16_FP4E2M1_LAST_LAST_FULL = 1004;
constexpr uint64_t TILING_KEY_FP16_FP4E2M1_LAST_LAST_ODD = 1001;
// ... 类推所有组合
constexpr uint64_t TILING_KEY_BF16_FP8E5M2_NLAST_NLAST = 2330;
```

**Workspace 大小**：16777216 bytes (16 MB)

### 1.2 Kernel 骨架

**_apt.cpp 入口签名**：
```cpp
extern "C" __global__ __aicore__ void swiglu_mx_quant(
    GM_ADDR x, GM_ADDR group_index, GM_ADDR y, GM_ADDR mxscale,
    GM_ADDR workspace, GM_ADDR tiling)
```

注意：group_index 是 OPTIONAL 输入。传入时按 group_mode 解释（0=count 模式，1=cumsum 模式），每个 group 的行独立计算 MX scale。不传入时所有行视为同一 group。

**_struct.h 完整定义**：
```cpp
namespace SwigluMxQuantNs {
struct SwigluMxQuantTilingData {
    // 核心分片参数
    int64_t totalCoreNum;
    int64_t usedCoreNum;
    int64_t blockFactor;
    int64_t tailBlockFactor;
    // 基本块参数
    int64_t basicBlockRows;       // 基本块行数: axis=-1 时为 1, axis=-2 时为 64
    int64_t basicBlockCols;       // 基本块列数: axis=-1 时为 256, axis=-2 时为 128
    int64_t numBasicBlocksRow;    // 行方向基本块总数
    int64_t numBasicBlocksCol;    // 列方向基本块总数
    // UB 容量参数
    int64_t ubFactorRow;
    int64_t ubFactorCol;
    int64_t tailUbFactorRow;
    int64_t tailUbFactorCol;
    // 算子参数
    int64_t activateDim;
    int64_t axis;
    int64_t dstType;
    int64_t roundMode;
    int64_t scaleAlg;
    int64_t blockSize;
    // Shape 信息
    int64_t inputHalfDim;
    int64_t inputFullDim;
    int64_t preAxisSize;
    int64_t postAxisSize;
    int64_t blockSizeNumInAxis;
    // Padding / 尾块
    int64_t isPad;
    int64_t tailBlockSize;
    int64_t tailBasicBlockRows;
    int64_t tailBasicBlockCols;
    int64_t mxScaleSize;
    // TilingKey
    int64_t tilingKey;
    // Dim1 切分
    int64_t isSplitDim1;
    int64_t cutNumberForDim1;
    int64_t dim1EachCoreForSplitDim1;
    // Reserved
    float maxDtypeValue;
};
}
```

**_regbase.h 类声明（骨架，双 VF 架构）**：
```cpp
#include "swiglu_mx_quant_common.h"
#include "swiglu_mx_quant_swiglu_vf.h"
#include "swiglu_mx_quant_mxquant_vf.h"

template <typename T, typename U>
class SwigluMxQuantRegbase {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale,
                                 GM_ADDR workspace,
                                 const SwigluMxQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t dim0Idx, int64_t dim1Idx,
                                   int64_t factorDim0, int64_t factorDim1, int64_t isPad);
    __aicore__ inline void CopyOut(int64_t dim0Idx, int64_t dim1Idx,
                                    int64_t factorDim0, int64_t factorDim1, int64_t isPad);
    template <RoundMode toBf16Mode, RoundMode roundMode>
    __aicore__ inline void Compute(int64_t factorDim0, int64_t factorDim1, int64_t isPad);

    __aicore__ inline void ParseTilingData(const SwigluMxQuantTilingData* td);

    // Pipeline 对象
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    TQue<QuePosition::VECOUT, 2> mxScaleQueue_;
    TBuf<QuePosition::VECCALC> swigluBuffer_;    // VF1 输出 / VF2 输入（BF16 中间结果）
    TBuf<QuePosition::VECCALC> maxExpBuffer_;     // VF2 工作 buffer
    TBuf<QuePosition::VECCALC> halfScaleBuffer_;  // VF2 工作 buffer
    TBuf<QuePosition::VECCALC> outBuffer_;        // VF2 pad 场景工作 buffer

    // GM Tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> workspaceGm_;

    // Tiling 参数（从 TilingData 解析）
    int64_t totalCoreNum_, usedCoreNum_;
    int64_t activateDim_, axis_;
    int64_t dstType_, roundMode_, blockSize_;
    int64_t inputHalfDim_, inputFullDim_;
    int64_t ubFactorDim0_, ubFactorDim1_;
    int64_t blockFactor_, tailBlockFactor_;
    int64_t isPad_, tailBlockSize_;
    int64_t blockIdx_;
    uint32_t vlForHalfNumber_;
    uint16_t elementAfterReduce_;
    uint16_t f4Emax_;
};
```

**Compute 方法调度 VF1 和 VF2 的伪代码**：
```cpp
template <RoundMode toBf16Mode, RoundMode roundMode>
void Compute(int64_t factorDim0, int64_t factorDim1, int64_t isPad) {
    auto inLocal = inQueue_.DeQue<T>();
    auto outLocal = outQueue_.AllocTensor<int8_t>();
    auto mxScaleLocal = mxScaleQueue_.AllocTensor<uint8_t>();
    auto swigluLocal = swigluBuffer_.Get<bfloat16_t>();
    auto maxExpLocal = maxExpBuffer_.Get<uint16_t>();
    auto halfScaleLocal = halfScaleBuffer_.Get<uint16_t>();

    // 计算 gate/up 地址
    __ubuf__ T* gateAddr = inLocal.GetAddress();
    __ubuf__ T* upAddr = gateAddr + inputHalfDim_;  // activate_dim=-1
    uint32_t count = factorDim0 * factorDim1 * basicBlockCols_;

    // VF1: SwiGLU → BF16 中间结果
    SwigluVF<T, IsFloat16, IsBfloat16>(gateAddr, upAddr, swigluLocal, count);

    // VF2: MxQuant (BF16 → fp4/fp8 + scale)
    MxQuantVF<U, toBf16Mode, roundMode>(
        swigluLocal, outLocal, mxScaleLocal,
        maxExpLocal, halfScaleLocal,
        count, f4Emax_, dstType_);

    outQueue_.EnQue(outLocal);
    mxScaleQueue_.EnQue(mxScaleLocal);
    inQueue_.FreeTensor(inLocal);
}
```

### 1.3 Phase 1 编译验证要点

**预期编译产物**：
- `swiglu_mx_quant_apt.o`（对应 8 个 kernel 注册组合，编译时实例化）

**已知风险点**：
- _struct.h 使用 plain struct（非 BEGIN_TILING_DATA_DEF 宏），因为 ops-nn 的 regbase 模式下 kernel 和 host 共享同一个 struct。
- group_index GM_ADDR 参数在 _apt.cpp 签名中保留但不传入 kernel 类。
- CMakeLists.txt 必须使用 `add_modules_sources`（ops-nn 仓库），不能用 `add_all_modules_sources`（ops-math 专用）。
- KERNEL_TASK_TYPE 使用 `KERNEL_TYPE_MIX_AIV_1_0`（参考 dynamic_mx_quant），不是 `KERNEL_TYPE_AIV_ONLY`。
- 需要在 kernel 入口设置 overflow mode：`SetCtrlSpr<60, 60>(0)`。
- VF1 和 VF2 各自在独立的 `__VEC_SCOPE__` 中执行，确保寄存器作用域隔离。

## Phase 2: Kernel Implementation

### 2.1 计算逻辑（双 VF 架构）

**数据流描述**：

```
输入 x (fp16/bf16) [batch, 2H] (activate_dim=-1 示例)
  |
DataCopyPad → UB inQueue (2H * ubFactorDim0 行)
  |
  +--- gate = inLocal[row, 0:H]
  +--- up   = inLocal[row, H:2H]
  |
  === VF1: SwigluVF (swiglu_mx_quant_swiglu_vf.h) ===
  __VEC_SCOPE__ {
    Load gate → DIST_UNPACK_B16 → Cast<float, T>
    Load up   → DIST_UNPACK_B16 → Cast<float, T>
    Muls(negGate, gate, -1.0)
    Exp(expNeg, negGate)
    Adds(denom, expNeg, 1.0)
    Div(siluGate, gate, denom)           // SiLU(gate)
    Mul(swigluFp32, siluGate, up)        // SwiGLU
    Cast<bf16, float, CAST_TRUNC>(swigluBf16, swigluFp32)
    Pack → DataCopy → swigluBuffer (BF16)
  }
  |
  === VF2: MxQuantVF (swiglu_mx_quant_mxquant_vf.h) ===
  __VEC_SCOPE__ {
    ComputeMaxExp:
      Load BF16 from swigluBuffer (DIST_DINTLV_B16)
      And(0x7f80) → Max → ReduceMaxWithDataBlock → maxExpBuffer

    ComputeScale:
      maxExp → clamp → Sub(dstTypeMaxExp) → ShiftRight(7) → e8m0 scale
      BF16_EXP_BIAS - sharedExp → halfScale
      特殊值 Select → mxScaleQueue + halfScaleBuffer

    ComputeData:
      Load BF16 (DIST_DINTLV_B16) → E2B_B16 halfScale
      Mul(data, halfScale) → Interleave
      FP4: Cast<FP4, BF16> → Pack(DIST_PACK4_B32) → outQueue
      FP8: Cast<float, BF16> → Mul(invScale_fp32) → Cast<FP8, float> → Pack → outQueue
  }
  |
DataCopyPad: outQueue → GM(y)
DataCopyPad: mxScaleQueue → GM(mxscale) / workspace
```

### 2.2 实现细节

**VF1（swiglu_mx_quant_swiglu_vf.h）RegTensor 使用**：

独立 `__VEC_SCOPE__` 内约 10 个 RegTensor：
- `vregGate` (RegTensor<T>): gate 半精度输入
- `vregUp` (RegTensor<T>): up 半精度输入
- `gateFp32`, `upFp32` (RegTensor<float>): FP32 提升
- `negGate`, `expNeg`, `denom`, `siluGate` (RegTensor<float>): SiLU 中间变量
- `swigluFp32` (RegTensor<float>): SwiGLU 结果
- `swigluBf16` (RegTensor<bfloat16_t>): BF16 输出
- `mask`, `tailMask` (MaskReg): 掩码

**VF2（swiglu_mx_quant_mxquant_vf.h）RegTensor 使用**：

独立 `__VEC_SCOPE__` 内约 8 个 RegTensor + 3 个 MaskReg：
- `vdExp0`, `vdExp1` (RegTensor<uint16_t>): 奇偶分离数据
- `vdExpExtract0/1` (RegTensor<uint16_t>): 提取的指数
- `vdMaxExp` (RegTensor<uint16_t>): 归约后最大指数
- `expMask` (RegTensor<uint16_t>): 常量 0x7f80
- `scaleMask`, `cmpResult`, `zeroMask` (MaskReg): 条件掩码

**VF 独立性保证**：
- VF1 和 VF2 各自在独立的 `__VEC_SCOPE__` 中执行
- VF1 的 RegTensor 生命周期在其 VEC_SCOPE 结束时释放，不与 VF2 冲突
- 两个 VF 仅通过 swigluBuffer（UB 地址）传递数据，无寄存器级耦合
- 每个 VF 函数可以独立编译测试

**多 dtype 分支处理**：
- VF1 内部根据模板参数 IsFloat16/IsBfloat16 选择加载方式（DIST_UNPACK_B16），输出统一为 BF16
- VF2 输入固定为 BF16，不再区分原始输入类型。FP4 和 FP8 的输出路径差异在 VF2 内部通过 dstType 分支处理
- FP8 路径引用 swiglu_mx_quant_fp8.h 中的专用实现

**边界条件处理**：
- isPad=1 时，最后一个 block 不足 32 元素，DataCopyPad 加 zero padding，VF2 量化后通过 DeletePadData 去除 pad 数据
- 奇数 scale 场景（个位=1），主计算完成后需调用 DynamicMxQuantPost 将 workspace 中的 scale 搬到 mxscale GM 正确位置
- blockIdx >= usedCoreNum 的核直接 return
