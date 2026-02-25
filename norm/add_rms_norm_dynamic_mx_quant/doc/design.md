# AddRmsNormDynamicMxQuant 算子设计

## 实现约束（Important）

在阅读本设计文档前，请先了解以下硬件和实现约束：

### 平台约束
- **仅支持 Ascend950**（ascend950 SoC，arch35 指令集）。不能在 ascend910b 上运行。
  - 原因：本算子依赖 arch35 指令集提供的 VF（Vector-Float）硬件指令来执行 MX 量化（vfComputeMaxExp / vfComputeScale / vfComputeData）。这些 VF 指令是 Ascend950 特有的，ascend910b 的指令集中没有对应实现，因此无法在 ascend910b 上编译或运行。
- 编程范式为 **regbase**（MicroAPI 命令式编程），非传统 Pipeline 范式。
  - 原因：regbase 范式是 Ascend950 (arch35) 的标准编程模型，通过寄存器级别的命令式 API 直接控制硬件流水线，提供比传统 Pipeline 范式更细粒度的调度能力，适合本算子多遍遍历 + VF 量化的复杂控制流。

### 数据类型约束
- **输入 dtype**：bf16、fp16、fp32（x1/x2/gamma/beta 必须同 dtype）
  - 原因：RMSNorm 计算中 x1、x2、gamma 参与乘加运算，混合 dtype 会引入额外的类型转换开销且增加实现复杂度。统一输入 dtype 可以简化 buffer 分配和计算流水线。
- **输出量化 dtype**：FP4_E2M1 (40)、FP4_E1M2 (41)、FP8_E4M3FN (36)、FP8_E5M2 (35)
  - 原因：这 4 种类型是 OCP MX（Microscaling）标准定义的量化目标格式，也是 Ascend950 VF 硬件指令原生支持的量化输出类型。
- **mxscale dtype**：始终为 FP8_E8M0 (37)
  - 原因：MX 标准规定 scale 因子使用 E8M0 格式（8-bit 纯指数，无尾数），每个 scale 值表示 2^exponent。这是 MX 规范的硬性要求，非设计选择。
- **输出 x（残差）dtype**：与输入 x1 相同
  - 原因：残差输出 x = x1 + x2 仅做加法，不涉及量化，保持原始精度传递给下游层（如 attention 模块的残差连接）。

### 量化算法约束
- `quant_alg=0`（标准 MX floor-log2）：适用于 FP4 和 FP8 所有输出类型
- `quant_alg=1`（ceil exponent）：**仅适用于 FP8**（E4M3FN / E5M2），FP4 + quant_alg=1 不合法
  - 原因：quant_alg=1 的 ceil exponent 算法通过 `amax(block) / amax(DType)` 计算 scale，然后对指数向上取整以防止量化溢出。该算法的 VF 实现路径（vfComputeScale 的 ceil 变体）仅针对 FP8 做了硬件适配。FP4 的值域极小（E2M1 最大值仅为 6.0），ceil exponent 会导致大量值被量化到零，实际精度不可接受，因此 MX 规范中也不推荐 FP4 使用此算法。
  - 参考来源：
    1. **dynamic_mx_quant 算子 README**（`ops-nn/quant/dynamic_mx_quant/README.md:16`）：明确描述 `scale_alg` 仅在 `dst_type 为 FLOAT8_E4M3FN、FLOAT8_E5M2 时` 生效，FP4 输出类型不涉及 scale_alg 选择。
    2. **dynamic_mx_quant tiling 校验代码**（`ops-nn/quant/dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp:214-215`）：`scaleAlg == 1 && Y_SUPPORT_DTYPE_FP4_SET.count(yDtype) != 0` 时直接报错 `"When y's data type is FLOAT4_E2M1/FLOAT4_E1M2, scaleAlg must be set to 0."`
    3. **dynamic_mx_quant optimize tiling 校验代码**（`ops-nn/quant/dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_optimize_tiling_arch35.cpp:477-478`）：同样的校验逻辑。

### 舍入模式约束（round_mode）
- **FP8 输出**：仅支持 `"rint"`。
  - 原因：Ascend950 硬件的 `vcvt f32→f8` 指令只实现了 `ROUND_R`（最近偶数舍入）一种舍入模式，这是硬件限制而非软件选择。Host 侧 tiling 阶段对 FP8 + 非 rint 直接报错拒绝，避免运行时产生未定义行为。
- **FP4 输出**：当前硬编码使用 `"rint"` 模式（`CAST_RINT`）。
  - FP4 量化通过软件实现的 `Cast<bf16→fp4, traitBf16ToFp4>`（SatMode::UNKNOWN）完成，最终 Cast 阶段固定使用 RINT 舍入。在此之前已在 FP32 域或 BF16 域完成了精度预处理（`vfComputeFP4FromHalf` / BF16 乘法），使得最终 Cast 阶段的舍入行为可预期且精度足够，不需要再通过 round_mode 属性切换 CastTrait。
  - **FP16 输入时走 FP32 域优化路径**：fp16→fp32(Layout0/Layout1) → 乘 invScale(fp32) → `vfComputeFP4FromHalf`（在 FP32 域完成指数提取与舍入归一化）→ fp32→bf16(NO_SAT) → Cast bf16→fp4。该路径对齐 `dynamic_mx_quant` 的 `optimize_fp16` 实现，精度优于直接在 BF16 域处理的基础路径，因为省去了 fp16→bf16 的中间精度损失。
  - **BF16 输入时走 BF16 域路径**：BF16 乘 invScale → Interleave → Cast bf16→fp4，沿用原有实现，无精度损失风险。

### normOut 中间结果约束
- **normOut 始终存储为 bf16**，无论输入 T 是什么类型。
  - 原因：下游 VF 量化函数通过 `DIST_DINTLV_B16` 指令加载数据，该指令要求输入为 16-bit 格式。使用 fp32 存储 normOut 会导致 VF 加载指令无法正确解析数据布局。最终输出为 fp4/fp8，精度远低于 bf16，因此 bf16 中转不损失最终精度。同时 bf16 相比 fp32 节省一半 UB 空间，有利于提高 full-load 模式的适用范围。

### Shape 约束
- **FP4 输出时 hidden_size 必须为偶数**
  - 原因：fp4x2 pack 格式每字节存储 2 个 FP4 值（高 4 位 + 低 4 位）。奇数长度的最后一个元素无法单独写入一个完整字节，硬件不支持半字节寻址。
- **MX block size 固定为 32**
  - 原因：这是 OCP MX（Microscaling）标准规定的块大小——每 32 个元素共享一个 E8M0 scale 因子。Ascend950 的 VF 量化硬件指令也是按 32 元素为一组设计的，不可配置为其他值。
- **beta（可选输入）**：与 gamma 同 shape、同 dtype。若提供，在 RMSNorm 后、量化前加到归一化结果上
  - 原因：beta 是 LayerNorm/RMSNorm 的标准偏置参数。与 gamma 同 shape 是因为两者都作用于 hidden_size 维度的逐元素操作；同 dtype 是为了避免混合精度运算的额外开销。

### 多核分发
- 按行维度均分到 AIV 核（Ascend950 有 64 个 AIV 核），列方向不跨核

---

## 1. 基本信息
- 算子名: add_rms_norm_dynamic_mx_quant
- 类名: AddRmsNormDynamicMxQuant
- 类别: norm
- 目标 repo: ops-nn
- 目标路径: `/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/`

## 2. 编程范式: regbase (ascend950)

选择理由：spec.json 中 `target_soc = ["ascend950"]`，`paradigm = "regbase"`。使用 regbase 命令式 MicroAPI 在 arch35 目录结构下实现。

## 3. 计算流程

### 3.1 整体数据流

```
输入: x1[batch..., H], x2[batch..., H], gamma[H], beta[H](可选)
属性: epsilon, dst_type, quant_alg, round_mode

Step 1: 残差相加
    x = x1 + x2   (fp32 中间结果保留，T 类型写出到 xOut)

Step 2: RMS 归一化 + Beta
    rms = sqrt(mean(x^2) + epsilon)
    y_norm = gamma * x / rms [+ beta]   (normOut 始终存为 bf16)

Step 3: MX 量化
    对 y_norm 按 blocksize=32 分组:
      - 计算每组的 scale（quant_alg=0: floor-log2; quant_alg=1: ceil exponent）
      - 量化到目标类型（FP4 E2M1/E1M2 或 FP8 E4M3FN/E5M2）
      - 写出 y（量化值）和 mxscale（FP8_E8M0 格式）

输出: y[batch..., H], mxscale[batch..., scale_dim], x[batch..., H]
```

### 3.2 Full-Load 路径（hidden_size 放入 UB）

整行一次性加载到 UB，单遍完成 Add + RmsNorm + MxQuant：

```
CopyIn(x1, x2, gamma, [beta])
  -> VEC_SCOPE: x1+x2 -> xFp32(fp32), xOut(T)
  -> CopyOut(xOut)
  -> VEC_SCOPE: SquareReduceSum(xFp32) -> rstd
  -> VEC_SCOPE: CalculateRstd (Newton-Raphson 1/sqrt)
  -> VEC_SCOPE: normOut = gamma * x * rstd [+ beta] -> bf16
  -> VF: vfComputeMaxExp / vfComputeScale / vfComputeData (MXFP8/MXFP4 量化)
  -> CopyOut(y, mxscale)
```

### 3.3 Recompute 路径（hidden_size 超过 UB）

两遍遍历（recompute 策略）：

```
Pass 1: 计算 sum(x^2)
  for each column tile:
    CopyIn(x1_tile, x2_tile)
    add_out = x1 + x2
    sq = add_out^2
    ReduceSum(sq) -> tile_sum
    Inter-tile binary-add accumulation -> global_sum
  rstd = 1/sqrt(global_sum * avgFactor + epsilon)

Pass 2: Normalize + Quantize
  for each column tile:
    CopyIn(x1_tile, x2_tile, gamma_tile, [beta_tile])
    add_out = x1 + x2  (recompute)
    CopyOut(xOut_tile)
    normOut = gamma * add_out * rstd [+ beta] -> bf16
    MxQuant(normOut) -> y_tile, mxscale_tile
    CopyOut(y_tile, mxscale_tile)
```

## 4. 数值格式说明

### 4.1 涉及的数据格式

| 格式 | 位布局 [S:E:M] | Bias | 最大值 | 最小非零正值 | 特殊值 |
|------|----------------|------|--------|-------------|--------|
| BF16 | [1:8:7] | 127 | 3.39e+38 | 1.18e-38 (normal) | Inf=0x7f80, NaN=0x7f81+ |
| FP16 | [1:5:10] | 15 | 65504 | 6.10e-5 (normal) | Inf=0x7c00, NaN=0x7c01+ |
| FP8_E4M3FN | [1:4:3] | 7 | 448 | 0.015625 | NaN=0x7f, 无 Inf |
| FP8_E5M2 | [1:5:2] | 15 | 57344 | 0.0000610352 | Inf=0x7c, NaN=0x7d+ |
| FP8_E8M0 | [0:8:0] | 127 | 2^127 | 2^-127 | NaN=0xff |
| FP4_E2M1 | [1:2:1] | 1 | 6.0 | 0.5 | 无 Inf/NaN |
| FP4_E1M2 | [1:1:2] | 0 | 1.75 | 0.25 | 无 Inf/NaN |

### 4.2 关键常量标注

| 常量名 | 值 (hex) | 含义 | 推导 |
|--------|----------|------|------|
| `BF16_EMASK_AND_INF_VAL` | `0x7f80` | BF16 指数域掩码（也是 BF16 正无穷值）| BF16 = [S:E8:M7], 指数域 = bit[14:7], mask = 0_11111111_0000000 = 0x7f80 |
| `FP16_EMASK_AND_INF_VAL` | `0x7c00` | FP16 指数域掩码（也是 FP16 正无穷值）| FP16 = [S:E5:M10], 指数域 = bit[14:10], mask = 0_11111_0000000000 = 0x7c00 |
| `BF16_NAN_VAL` | `0x7f81` | BF16 的 NaN 标记值 | 指数全 1 + 尾数非零 = 0x7f80 + 0x01 = 0x7f81 |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E4M3` | `0x0400` | E4M3FN 的 emax 在 BF16 指数域的下界 | emax(E4M3FN) = 8, BF16 bias=127, 编码=(8+127)<<7 = 135<<7 = 0x4380; 右移 7 位后实际比较值 = 0x0400 (floor-log2 偏移后的 BF16 指数) |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E5M2` | `0x0780` | E5M2 的 emax 在 BF16 指数域的下界 | emax(E5M2) = 15, 类似计算 |
| `FP8_E8M0_NAN_VAL` | `0x00ff` | E8M0 格式的 NaN 值 | E8M0 全 8 位指数全 1 = 0xff |
| `FP8_E8M0_SPECIAL_MIN` | `0x0040` | E8M0 特殊最小指数值 | bias=127 时 2^(-64) 的编码 = 127-64=63, 但此为边界条件处理标记 |
| `BF16_EXP_SHR_BITS` | `7` (int) | BF16 指数右移位数 | BF16 指数从 bit7 开始，右移 7 位将指数值移到低位 |
| `BF16_EXP_INVSUB` | `0x7f00` | 用于计算 invScale 的减数 | 将 BF16 指数域 bias*2 编码 = (127<<7) + (127<<7) - 实际 sharedExp 编码 → invScale = 2^(-sharedExp)，故 invSub = bias<<(E_bits-1) 的补码 |
| `FP4_E2M1_MAX_EXP` | `0x0100` | FP4 E2M1 的 emax 在 BF16 指数域的编码 | emax(E2M1) = 2, (2+127)<<7 >> 7 = 129 >> 7 位后比较 = 在 BF16 指数段 = 0x0100 |
| `FP4_E1M2_MAX_EXP` | `0x0000` | FP4 E1M2 的 emax 在 BF16 指数域的编码 | emax(E1M2) = 0 |

### 4.3 量化算法推导

#### 4.3.1 quant_alg=0（标准 MX floor-log2）

**数学定义**：
```
对每个 blocksize=32 的数据块 V = {v_0, v_1, ..., v_31}:
  amax = max(|v_i|)
  shared_exp = floor(log2(amax)) - emax(dst_type)
  scale = 2^shared_exp
  invScale = 2^(-shared_exp) = 1/scale
  v_quant_i = Cast_to_dst(v_i * invScale)
  mxscale = encode_e8m0(shared_exp)
```

**位操作实现步骤（对应 VF 函数）**：

1. **vfComputeMaxExp**：提取每个元素的 BF16/FP16 指数，取每 32 个元素的最大指数
   - 加载数据，de-interleave 为奇偶分离的两组
   - `And(exp, data, emask)` 提取指数域
   - 对 FP16 输入：先检查 NaN/Inf，再 Cast 到 BF16 后提取指数
   - `Max(maxExp, exp0, exp1)` 取两组的逐元素最大值
   - `ReduceMaxWithDataBlock` 在每 32 元素内取最大

2. **vfComputeScale**：从 maxExp 计算 mxScale(E8M0) 和 invScale(BF16)
   - `Compare + Select` 将过小指数钳位到 expLowerBound
   - `Sub(sharedExp, maxExp, expLowerBound)` 计算共享指数偏移
   - `ShiftRights(mxScale, sharedExp, 7)` 右移 7 位得到 E8M0 编码
   - 特殊值处理：maxExp==Inf → NaN_E8M0; maxExp==0 → 0
   - `Sub(invScale, invSub, sharedExp)` 计算 invScale 的 BF16 编码
   - 特殊值处理：Inf → NaN_BF16; zero → 0; invSub==sharedExp → specialMin

3. **vfComputeData**：用 invScale 缩放并量化到 FP8
   - 加载数据，de-interleave
   - 加载 invScale 并 broadcast 到 32 元素
   - `Mul(data, data, invScale)` 缩放
   - BF16 输入：先 Cast 到 FP32 (Layout0/1 分别处理奇偶位)，乘 invScale，再 Interleave 合并
   - FP16 输入：类似，先 Cast FP16→BF16→FP32，乘 invScale
   - `Cast<U, float, SAT+RINT>` 量化到 FP8（饱和 + 最近偶数舍入）
   - `StoreDist::DIST_PACK4_B32` 将 4 个 FP8 值打包写出

**FP4 量化差异**（vfComputeData 的 FP4 变体）：

FP4 量化在 invScale 乘法后增加额外步骤：
- 对 E2M1：提取指数，计算额外缩放因子将值归一化到 E2M1 范围，`Truncate` 舍入后还原
- 对 E1M2：`Muls(y, data, 4.0)`, `Truncate`, `Muls(y, y, 0.25)` 实现 2 位尾数的量化
- 最终通过 `Cast<fp4x2_t, bfloat16_t>` 打包为 4-bit 对格式（每 byte 存 2 个 FP4 值）
- FP4 输出的 y tensor 的字节数 = 元素数 / 2

**FP4 的 mxscale shape 规则**：
- FP4 时 scale shape 末尾追加维度 2：`[batch..., ceil(ceil(H/32)/2), 2]`
- 这是因为 FP4 pack 后每 32 个输入元素产生 16 bytes，scale 按 32 元素分组但以 2-scale 为单位存储

#### 4.3.2 quant_alg=1（Ceil exponent，仅 FP8）

**数学定义**：
```
  amax_block = max(|v_i|) in block
  S = amax_block / amax(DstType)   // amax(E4M3FN)=448, amax(E5M2)=57344
  E_float = log2(S)
  E_int = floor(E_float)
  mantissa = E_float - E_int
  if (mantissa > 0):
      E_int = E_int + 1            // ceil 操作
  scale = 2^E_int
  invScale = 1/scale
```

**位操作实现差异**：
- 计算 `S = amax / dtype_max` 使用 `Mul(amax, invDtypeMax)` 其中 invDtypeMax 为常量
  - `FP8_E4M3_INV_MAX = 1/448 ≈ 0.002232`
  - `FP8_E5M2_INV_MAX = 1/57344 ≈ 0.000017439`
- 提取 FP32 格式的 S 的指数和尾数：`And(exp, S_int, MAN_MASK_FP32)` 检查尾数是否非零
- 尾数非零则指数+1（ceil 操作）
- 编码为 E8M0 格式并计算 invScale

**约束**：quant_alg=1 仅适用于 FP8（E4M3FN/E5M2），不适用于 FP4。

### 4.4 端到端数值示例

**示例：BF16 输入 [1.5, -3.0, 2.25, 0.5, ...] (32 元素), dst_type=E4M3FN, quant_alg=0**

1. **输入 BF16 值**：1.5 = 0x3FC0, -3.0 = 0xC040, 2.25 = 0x4010, 0.5 = 0x3F00
2. **提取指数**：And(0x3FC0, 0x7F80) = 0x3F80 (exp=127, 即 2^0)
   - 1.5 → exp=0x3F80, -3.0 → exp=0x4040→0x4000(after And)→0x4080... 实际 BF16(-3.0)=0xC040, And 0x7F80 = 0x4000
   - 取绝对值指数：|-3.0| 指数域 = 0x4000 (BF16 中 3.0 = exp=128=0x80<<7=0x4000)
3. **MaxExp across block**：max(0x3F80, 0x4040, 0x4010, 0x3F00, ...) = 0x4040 (对应 |3.0| 的指数)
4. **ComputeScale**：
   - expLowerBound(E4M3) = 0x0400
   - Compare: 0x4040 >= 0x0400, 无需钳位
   - sharedExp = 0x4040 - 0x0400 = 0x3C40
   - mxScale = sharedExp >> 7 = 0x0078 = 120 → E8M0 编码值 120 → 表示 2^(120-127) = 2^(-7)
   - invScale(BF16) = invSub - sharedExp = 0x7F00 - 0x3C40 = 0x42C0 → BF16 值 ≈ 2^7 = 128
5. **QuantizeData**：
   - 1.5 * 128 = 192 → Cast to E4M3FN: 192 → clamp to max 448, 192 fits → encode
   - -3.0 * 128 = -384 → E4M3FN: -384 → encode

### 4.5 类型转换管线

| 阶段 | 转换 | CastTrait | 原因 |
|------|------|-----------|------|
| 加载输入 | BF16→FP32 | `castTraitB162B32: Layout=ZERO/ONE` | BF16/FP16 精度不够做累加和 RmsNorm 计算 |
| 加载输入 | FP16→BF16→FP32 | `traitFP16ToBF16` + `castTraitB162B32` | FP16 需先转 BF16 再转 FP32（无直接 FP16→FP32 Cast with Layout） |
| 写残差 | FP32→BF16/FP16 | `castTraitB322B16` | 输出 xOut 需与输入同 dtype |
| 写归一化 | FP32→BF16/FP16 | `castTraitB322B16` | normOut 暂存为 T 类型供量化使用 |
| invScale 乘法 | BF16(invScale)→FP32 | `traitB16ToB32Layout0` | 量化时 invScale 存为 BF16，乘法在 FP32 精度进行 |
| 量化输出 | FP32→FP8(E4M3/E5M2) | `traitB32ToB8Layout0: SAT+RINT` | 饱和截断 + 最近偶数舍入，避免量化溢出 |
| FP4 量化 | FP32→BF16→FP4 | `Cast<fp4x2_t, bfloat16_t, SAT+RINT>` | FP4 无法直接从 FP32 转换，需经 BF16 中转 |

**Layout0 vs Layout1**：BF16→FP32 的 Cast 在 regbase 中将一个 RegTensor 的奇偶元素分离到两个 FP32 RegTensor（因为 BF16 16-bit 到 FP32 32-bit 扩展后需要 2 倍寄存器空间）。Layout0 取偶数位元素，Layout1 取奇数位元素。计算完成后用 `Interleave` 将它们重新交错合并。

## 5. TilingKey 方案

### 5.1 TilingKey 编码（12 个 key）

| TilingKey | 模式 | 目标类型 | quant_alg | 说明 |
|-----------|------|---------|-----------|------|
| 1000 | full_load | FP4_E2M1 | 0 | FP4 仅支持 alg=0 |
| 1001 | full_load | FP4_E1M2 | 0 | FP4 仅支持 alg=0 |
| 1002 | full_load | FP8_E4M3FN | 0 | 标准 floor-log2 |
| 1003 | full_load | FP8_E5M2 | 0 | 标准 floor-log2 |
| 1004 | full_load | FP8_E4M3FN | 1 | Ceil exponent |
| 1005 | full_load | FP8_E5M2 | 1 | Ceil exponent |
| 2000 | recompute | FP4_E2M1 | 0 | |
| 2001 | recompute | FP4_E1M2 | 0 | |
| 2002 | recompute | FP8_E4M3FN | 0 | |
| 2003 | recompute | FP8_E5M2 | 0 | |
| 2004 | recompute | FP8_E4M3FN | 1 | |
| 2005 | recompute | FP8_E5M2 | 1 | |

### 5.2 TilingKey 分发逻辑

Tiling 端决策：
1. 根据 UB 容量判断 full_load（1xxx）或 recompute（2xxx）
2. 根据 `dst_type` 属性判断目标类型（+0/+1/+2/+3）
3. 根据 `quant_alg` 属性判断缩放算法（FP8 时 +0 或 +2）

注意：输入 dtype（BF16/FP16）不需要额外 TilingKey 区分，因为在 _apt.cpp 中通过 `DTYPE_X1` 编译时宏分发。

## 6. TilingData 结构

### 6.1 FullLoad TilingData

```cpp
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantFullLoadTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);         // 总行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);          // hidden_size
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);     // 对齐后的列数
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);     // 每核行数
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);       // 每批行数（UB 容量决定）
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);  // 二叉归约分裂点
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);        // ceil(numCol / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);   // scaleNum 对齐到偶数
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);          // 1.0 / numCol
TILING_DATA_FIELD_DEF(int64_t, dstType);          // 目标量化类型编码
TILING_DATA_FIELD_DEF(int64_t, quantAlg);         // 量化算法（0=floor-log2, 1=ceil-exp）
TILING_DATA_FIELD_DEF(uint64_t, isFp4);           // 是否为 FP4 输出（影响 y 字节数和 scale shape）
TILING_DATA_FIELD_DEF(int64_t, roundMode);        // 舍入模式（0=rint, 1=floor, 2=round）
TILING_DATA_FIELD_DEF(uint64_t, hasBeta);         // 是否有可选 beta 输入
END_TILING_DATA_DEF;
```

### 6.2 Recompute TilingData

```cpp
BEGIN_TILING_DATA_DEF(AddRmsNormDynamicMxQuantRecomputeTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);            // 总行数
TILING_DATA_FIELD_DEF(uint64_t, numN);            // hidden_size
TILING_DATA_FIELD_DEF(uint64_t, baseM);           // 每批行数
TILING_DATA_FIELD_DEF(uint64_t, baseN);           // 每 tile 列数（32 的倍数）
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);        // 每核行数
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);       // 最后一核行数
TILING_DATA_FIELD_DEF(uint64_t, nUbLoops);        // 列方向 tile 数
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);  // UB 内二叉归约分裂点
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);      // UB 间 power-of-2 分裂
TILING_DATA_FIELD_DEF(uint64_t, mainFoldCount);   // 折叠主块数
TILING_DATA_FIELD_DEF(uint64_t, foldTail);        // 折叠尾部元素数
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);        // ceil(numN / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);   // scaleNum 对齐到偶数
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);          // 1.0 / numN
TILING_DATA_FIELD_DEF(int64_t, dstType);          // 目标量化类型编码
TILING_DATA_FIELD_DEF(int64_t, quantAlg);         // 量化算法
TILING_DATA_FIELD_DEF(uint64_t, isFp4);           // FP4 标记
TILING_DATA_FIELD_DEF(int64_t, roundMode);        // 舍入模式
TILING_DATA_FIELD_DEF(uint64_t, hasBeta);         // 是否有可选 beta 输入
END_TILING_DATA_DEF;
```

### 6.3 Kernel 侧 TilingData（plain struct）

Kernel 侧不使用 `BEGIN_TILING_DATA_DEF` 宏，使用与上述字段完全对应的 plain C struct（在 `_struct.h` 中定义），通过 `GET_TILING_DATA_WITH_STRUCT` 读取。对于 full_load 和 recompute 分别定义独立的 struct。

## 7. Tiling 策略

### 7.1 Full-Load 条件

当 hidden_size 的所有 buffer 总和能放入 UB 时选择 full_load 模式。计算方式：

```
Per-row cost (FP8) =
    numColAlign * sizeof(T) * 2 * 2     // x1 + x2 双缓冲
  + numColAlign * sizeof(T) * 2         // xOut 双缓冲
  + numColAlign * 1 * 2                 // y (FP8 1字节) 双缓冲
  + mxscaleBufSize * 2                   // mxscale 双缓冲
  + numColAlign * sizeof(float)         // fp32 中间
  + numColAlign * sizeof(T)             // normOut
  + sizeof(float)                       // rstd

Per-row cost (FP4) =
    numColAlign * sizeof(T) * 2 * 2     // x1 + x2 双缓冲
  + numColAlign * sizeof(T) * 2         // xOut 双缓冲
  + numColAlign / 2 * 2                 // y (FP4, 半字节pack) 双缓冲
  + mxscaleBufSize * 2                   // mxscale 双缓冲
  + numColAlign * sizeof(float)         // fp32 中间
  + numColAlign * sizeof(T)             // normOut
  + sizeof(float)                       // rstd

Fixed cost =
    numColAlign * sizeof(T)             // gamma 单缓冲
  + numColAlign * sizeof(T) (optional)  // beta 单缓冲（有 beta 时分配）
  + maxExpBufSize                       // maxExp
  + invScaleBufSize                     // invScale
  + binAddWorkSize                      // 二叉归约工作区
```

如果 rowFactor >= 1，使用 full_load；否则使用 recompute。

### 7.2 Recompute 策略

当 full_load 不可行时，沿列方向分 tile，每 tile baseN 列（32 的倍数，尽可能大）。

- **Pass 1 折叠**：将 nUbLoops 个 tile 用 power-of-2 二叉树累加 sum(x^2)。第 r 个 tile 与第 (r+powerSplit) 个 tile 折叠（减少内存搬运次数）。
- **Inter-tile 累加**：使用 cacheBuf 存储中间和，通过 binary-tree 索引方案合并。
- **Pass 2**：重新加载每个 tile 的 x1+x2，乘 rstd 和 gamma，然后量化。

### 7.3 多核分发

按行维度（numRow）在多核间均分：
- `blockFactor = ceil(numRow / coreNum)`
- 最后一核处理剩余行

### 7.4 Workspace

16MB + 256 bytes（系统 workspace + 对齐保护）。

## 8. InferShape 设计

### 8.1 y shape

`y.shape = x1.shape`（dtype 不同，由 dst_type 决定）

注意：对于 FP4 输出，虽然每个元素只占 4 bit，但在存储层面 FP4 使用 `fp4x2` 打包格式（2 个 FP4 值打包到 1 byte），因此 **y 的 shape 报告为与 x1 相同**，但实际存储字节数为 x1 的一半。这与 dynamic_mx_quant 的行为一致。

### 8.2 mxscale shape

**FP8 输出**：
```
mxscale.shape = x1.shape[:-1] + [ceil_align(ceil(hidden_size / 32), 2)]
```

**FP4 输出**：
```
mxscale.shape = x1.shape[:-1] + [ceil(ceil(hidden_size / 32) / 2), 2]
```
即末尾追加维度 2。这与 dynamic_mx_quant 的 mxscale shape 规则一致。

### 8.3 x shape

`x.shape = x1.shape`，`x.dtype = x1.dtype`

### 8.4 InferDataType

根据 `dst_type` 属性动态设置输出 dtype：
- y: `dst_type` 对应的 FP4/FP8 类型
- mxscale: 固定 `DT_FLOAT8_E8M0`
- x: 与 x1 相同

支持的 dst_type 值：
- 40 = `DT_FLOAT4_E2M1`
- 41 = `DT_FLOAT4_E1M2`
- 36 = `DT_FLOAT8_E4M3FN`
- 35 = `DT_FLOAT8_E5M2`

## 9. Dtype 分发

| 输入 dtype | 输出 dtype | quant_alg | TilingKey (full/recompute) | 说明 |
|-----------|-----------|-----------|---------------------------|------|
| bf16/fp16/fp32 | FP4_E2M1 | 0 | 1000/2000 | 通过 DTYPE_X1 宏区分 |
| bf16/fp16/fp32 | FP4_E1M2 | 0 | 1001/2001 | |
| bf16/fp16/fp32 | FP8_E4M3FN | 0 | 1002/2002 | |
| bf16/fp16/fp32 | FP8_E5M2 | 0 | 1003/2003 | |
| bf16/fp16/fp32 | FP8_E4M3FN | 1 | 1004/2004 | |
| bf16/fp16/fp32 | FP8_E5M2 | 1 | 1005/2005 | |

输入 dtype 的 BF16/FP16/FP32 区分由编译时宏 `DTYPE_X1` 处理，不需要额外的 TilingKey。

## 10. 内存估算

### 10.1 ascend950 UB 规格

- UB 大小：248 KB = 253952 bytes
- VL (fp32)：64 elements (256 bytes / 4)
- Block 大小：32 bytes

### 10.2 Full-Load 模式（BF16, hidden_size=4096, FP8 输出）

| Buffer | 大小 | 说明 |
|--------|------|------|
| x1 (双缓冲) | 4096 * 2 * 2 = 16384 B | BF16, double buffer |
| x2 (双缓冲) | 16384 B | |
| gamma | 4096 * 2 = 8192 B | 单缓冲 |
| xOut (双缓冲) | 16384 B | |
| y (双缓冲) | 4096 * 1 * 2 = 8192 B | FP8, 1 byte/elem |
| mxscale (双缓冲) | ceil_align(128, 32) * 2 = 256 B | 128 scales, align to 32B |
| fp32 中间 | 4096 * 4 = 16384 B | |
| normOut | 4096 * 2 = 8192 B | BF16 |
| maxExp | ceil_align(128*2, 32) = 256 B | uint16 |
| invScale | 256 B | uint16 |
| rstd | 8 B (per row) | float |
| binAdd work | ~4096 B | |
| **总计** | ~94908 B ≈ 93 KB | < 248 KB，可 full_load |

hidden_size=4096 在 BF16 FP8 路径下可 full_load，rowFactor 约为 1-2 行。

### 10.3 Full-Load 模式（BF16, hidden_size=4096, FP4 输出）

FP4 输出时 y buffer 更小（每元素 0.5 字节），但 scale 的 shape 改变不大。总内存占用略低于 FP8 路径。

## 11. Kernel 模板参数

_apt.cpp 中的 TilingKey 分发决定两个模板参数：
- `T = DTYPE_X1`（编译时宏，bf16 或 fp16）
- `U`：输出量化类型
  - FP4 路径：`fp4x2_e2m1_t` 或 `fp4x2_e1m2_t`
  - FP8 路径：`fp8_e4m3fn_t` 或 `fp8_e5m2_t`
- `ScaleAlg`：scale 算法模板参数（0 或 1），可用 bool 模板或 if 分支

### 11.1 _apt.cpp 分发结构

```cpp
extern "C" __global__ __aicore__ void add_rms_norm_dynamic_mx_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mxscale, GM_ADDR x,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;

    // Full-Load FP4 paths
    if (TILING_KEY_IS(1000)) {
        // full_load + FP4_E2M1 + quant_alg=0
        GET_TILING_DATA_WITH_STRUCT(FullLoadTilingData, td, tiling);
        KernelFullLoad<DTYPE_X1, fp4x2_e2m1_t, false> op(&pipe);
        op.Init(x1, x2, gamma, beta, y, mxscale, x, &td);
        op.Process();
    } else if (TILING_KEY_IS(1001)) {
        // full_load + FP4_E1M2 + quant_alg=0
        ...
    }
    // Full-Load FP8 paths (quant_alg=0)
    else if (TILING_KEY_IS(1002)) { ... KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t, false> ... }
    else if (TILING_KEY_IS(1003)) { ... KernelFullLoad<DTYPE_X1, fp8_e5m2_t, false> ... }
    // Full-Load FP8 paths (quant_alg=1)
    else if (TILING_KEY_IS(1004)) { ... KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t, true> ... }
    else if (TILING_KEY_IS(1005)) { ... KernelFullLoad<DTYPE_X1, fp8_e5m2_t, true> ... }
    // Recompute paths (same pattern with 2000-2005)
    ...
}
```

第三个模板参数 `bool CeilExponent` 控制 quant_alg=1 路径。

## 12. FP4 量化路径详解

### 12.1 FP4 Pack 格式

FP4 在硬件中使用 `fp4x2_e2m1_t` 或 `fp4x2_e1m2_t` 类型，每个值占 4 bit，两个值打包为 1 byte。因此：
- y tensor 的**存储字节数** = `numElements / 2`
- 但**逻辑 shape** 仍报告为与 x1 相同

### 12.2 FP4 vfComputeData 差异

对 FP4 量化，vfComputeData 的流程在 invScale 乘法后增加：

**E2M1 路径**：
```
1. 提取 FP32 的指数域
2. exp = ShiftRight(And(x_int, MAN_MASK), 23) - 127
3. exp = max(exp, 0) - 1
4. scale_factor = 2^(-exp)
5. y = x * scale_factor
6. Truncate(y, RINT)  // 到 1-bit mantissa 精度
7. y = y * 2^exp      // 还原 scale
```

**E1M2 路径**：
```
1. y = x * 4.0        // 左移 2 位（E1M2 有 2-bit mantissa）
2. Truncate(y, RINT)   // 舍入到整数
3. y = y * 0.25        // 右移 2 位还原
```

最终通过 `Cast<fp4x2_t, bfloat16_t>` 将 BF16 值量化并打包为 FP4 对。

### 12.3 FP4 的 quant_alg 约束

FP4 输出 **仅支持 quant_alg=0**（标准 MX floor-log2）。Tiling 端需验证此约束，quant_alg=1 仅对 FP8 类型可用。

### 12.4 FP4 的 expLowerBound

| FP4 类型 | emax | expLowerBound (BF16 域) |
|----------|------|------------------------|
| E2M1 | 2 | `0x0100` = FP4_E2M1_BF16_MAX_EXP |
| E1M2 | 0 | `0x0000` = FP4_E1M2_MAX_EXP |

这些值在 vfComputeScale 中用作 expLowerBound 参数。

## 13. _def.cpp 设计

### 13.1 Input/Output dtype 组合

需要定义 **12 种 dtype 组合**（3 input dtype x 4 output dtype）：

```cpp
// Input dtype list (12 entries, 每种 input dtype 对应 4 种 output)
static const std::vector<ge::DataType> xDataType = {
    ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT
};

// Output y dtype list
static const std::vector<ge::DataType> yDataType = {
    DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2,  // bf16
    DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2,  // fp16
    DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2   // fp32
};

// Output mxscale dtype: always E8M0
static const std::vector<ge::DataType> mxscaleDataType(12, ge::DT_FLOAT8_E8M0);

// Format: all ND
static const std::vector<ge::Format> formatList(12, ge::FORMAT_ND);
```

### 13.2 Attrs

```cpp
this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);
this->Attr("dst_type").AttrType(OPTIONAL).Int(40);          // 40 = DT_FLOAT4_E2M1
this->Attr("quant_alg").AttrType(OPTIONAL).Int(0);          // 0 = floor-log2, 1 = ceil-exp
this->Attr("round_mode").AttrType(OPTIONAL).String("rint"); // "rint", "floor", "round"
```

Attr 顺序（用于 GetAttrPointer index）：
- Index 0: epsilon (Float)
- Index 1: dst_type (Int)
- Index 2: quant_alg (Int)
- Index 3: round_mode (String)

### 13.3 AddConfig

```cpp
OpAICoreConfig config950;
// ... 12-entry dtype lists for inputs/outputs (3 input dtype x 4 output dtype) ...
// Input: x1, x2, gamma (required), beta (optional) — all use xDataType
// Output: y (yDataType), mxscale (mxscaleDataType), x (xDataType)
config950.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "add_rms_norm_dynamic_mx_quant_apt");
this->AICore().AddConfig("ascend950", config950);
```

## 14. 文件清单

```
ops-nn/norm/add_rms_norm_dynamic_mx_quant/
├── CMakeLists.txt                                          — 构建配置
├── op_host/
│   ├── CMakeLists.txt                                      — Host 侧构建（add_modules_sources）
│   ├── add_rms_norm_dynamic_mx_quant_def.cpp               — 算子定义（12 种 dtype 组合）
│   ├── add_rms_norm_dynamic_mx_quant_infershape.cpp        — Shape/DataType 推导
│   ├── add_rms_norm_dynamic_mx_quant_tiling.h              — TilingData 定义 + TilingKey 常量
│   └── add_rms_norm_dynamic_mx_quant_tiling_arch35.cpp     — Tiling 策略实现
├── op_kernel/
│   ├── add_rms_norm_dynamic_mx_quant_apt.cpp               — 核函数入口（12 个 TilingKey 分发）
│   ├── add_rms_norm_dynamic_mx_quant_struct.h              — Kernel 侧 TilingData plain struct
│   └── arch35/
│       ├── add_rms_norm_dynamic_mx_quant_regbase_common.h  — 公共常量 + VF 量化函数
│       ├── add_rms_norm_dynamic_mx_quant_regbase_full_load.h  — Full-load kernel
│       └── add_rms_norm_dynamic_mx_quant_regbase_recompute.h  — Recompute kernel
├── examples/
│   └── test_aclnn_add_rms_norm_dynamic_mx_quant.cpp        — aclnn 接口示例
└── doc/
    ├── spec.json                                           — 需求规格
    ├── design.md                                           — 设计文档（本文件）
    ├── implementation.md                                   — 实现文档（Tiling + Kernel 详解）
    ├── validation_report.md                                — 验证报告
    └── precision_report.json                               — cannsim 精度测试结果
```

### 14.1 CMakeLists.txt（op_host/）

```cmake
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE add_rms_norm_dynamic_mx_quant ACLNNTYPE aclnn COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE
    DEPENDENCIES norm_common rms_norm)
```

## 15. 参考算子复用分析

### 15.1 dynamic_mx_quant（量化参考）

**复用模式**：
- FP4 量化的 CalcElement 函数逻辑（E2M1/E1M2 的指数提取+舍入+还原）
- FP4 pack 格式（fp4x2_e2m1_t / fp4x2_e1m2_t）
- quant_alg=1 的 ceil exponent 算法（amax/dtype_max → ceil(log2) → 编码 E8M0）
- FP4 的 expLowerBound 常量（E2M1: 0x0100, E1M2: 0x0000）
- ODD_SCALE 场景处理（FP4 scale 数量为奇数时需要 post 处理）

**需适配**：
- dynamic_mx_quant 是独立算子（只做量化），需将其量化逻辑内嵌到 Add+RmsNorm 流水线的 Step 3
- dynamic_mx_quant 支持任意 axis 量化，本算子固定为尾轴（hidden_size 方向）
- dynamic_mx_quant 的 TilingKey 编码方案（千/百/十/个位数）不复用，使用本算子自己的简化编码
- quant_alg=1 的 VF 实现需从 dynamic_mx_quant_not_tail_axis_fp8.h 中提取核心逻辑

## 16. 关键设计决策与约束

1. **FP4 时 hidden_size 必须为偶数**：因为 fp4x2 pack 格式每 byte 存 2 个值
2. **FP4 时 quant_alg 仅支持 0**：Tiling 端必须校验，quant_alg=1 + FP4 → 报错
3. **FP8 时 round_mode 仅支持 rint**：Ascend950 硬件 vcvt f32→f8 仅支持 ROUND_R。Tiling 端校验，FP8 + 非 rint → 报错
4. **blocksize 固定为 32**：MX 标准块大小，不可配置
5. **normOut 始终存为 bf16**：无论输入 T 类型如何。VF 量化函数通过 DIST_DINTLV_B16 加载，要求 16-bit 数据。输出 fp4/fp8 精度远低于 bf16，不损失最终精度
6. **FP4 的 ODD_SCALE 场景**：当 ceil(hidden_size/32) 为奇数时，FP4 的 scale 存储需要特殊处理（补齐到偶数）。本设计通过 scaleNumAlign = ceil_align(scaleNum, 2) 统一处理
7. **VF 函数不在 DAG 白名单中**：量化的核心函数使用 `__simd_vf__` 而非 DAG 框架，这是正确的设计选择，因为 VF 函数提供了更细粒度的数据布局控制（de-interleave, pack, unalign 等）
8. **Kernel 模板参数设计**：`KernelFullLoad<T, U, CeilExp>` 和 `KernelRecompute<T, U, CeilExp>` 使用三个模板参数，其中 CeilExp 是 bool 类型控制 quant_alg=1 路径
9. **beta 在 fp32 精度下加到归一化结果上**：beta 在 normOut 存为 bf16 之前的 fp32 域相加，最大化精度
