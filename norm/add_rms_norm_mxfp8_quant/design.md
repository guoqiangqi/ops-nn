# AddRmsNormMxfp8Quant 算子设计

## 1. 基本信息

- **算子名**: `add_rms_norm_mxfp8_quant`
- **类名**: `AddRmsNormMxfp8Quant`
- **类别**: `norm`
- **目标 repo**: `ops-nn`
- **目标平台**: ascend950
- **命名空间**: `AddRmsNormMxfp8Quant`

### 算子语义

```
add_out = x1 + x2
rms = sqrt(mean(add_out^2) + epsilon)
norm_out = gamma * add_out / rms
y_quant, y_scale = mxfp8_quantize(norm_out, block_size=32)
```

输出：
- `y`：MXFP8 量化后的 norm_out（fp8_e4m3fn 或 fp8_e5m2）
- `y_scale`：每 32 个元素共享的 float8_e8m0 scale
- `x`：add_out 残差输出（与 x1 同 dtype）

### 接口定义

| 参数 | 方向 | dtype | shape | 说明 |
|------|------|-------|-------|------|
| x1 | Input(REQUIRED) | bf16/fp16 | [batch, ..., hidden_size] | 当前层输入 |
| x2 | Input(REQUIRED) | bf16/fp16 | [batch, ..., hidden_size] | 上一层残差 |
| gamma | Input(REQUIRED) | bf16/fp16 | [hidden_size] | RmsNorm 权重 |
| y | Output(REQUIRED) | fp8_e4m3fn/fp8_e5m2 | [batch, ..., hidden_size] | 量化后 norm 输出 |
| y_scale | Output(REQUIRED) | float8_e8m0 | [batch, ..., ceil_align(ceil(H/32),2)] | MXFP8 scale |
| x | Output(REQUIRED) | bf16/fp16 | [batch, ..., hidden_size] | 残差输出 add_out |

属性：
- `epsilon`：Float，默认 1e-6
- `dst_type`：Int，默认 `ge::DT_FLOAT8_E4M3FN`，支持 `ge::DT_FLOAT8_E5M2`

## 2. 编程范式: regbase (ascend950/arch35)

**选择理由**：spec.json 中 `target_soc = ["ascend950"]`，`paradigm = "regbase"`。ascend950 平台必须使用 regbase 范式。

regbase 范式特征：
- `__VEC_SCOPE__` 内使用 `RegTensor<T>` / `MaskReg` 操作
- `DataCopy` + `LoadDist` / `StoreDist` 进行数据搬运
- `Cast<DstT, SrcT, CastTrait>` 进行类型转换
- MicroAPI 指令（Add, Mul, Div, Sqrt, ReduceSum 等）

## 3. 计算流程

### 3.1 总体流程（full-load 模式）

```
CopyIn(x1, x2, gamma)
  |
  v
Pass 1: Add + SquareReduceSum
  add_out = x1 + x2            -- 保留 fp32 中间结果
  CopyOut(add_out -> x_out GM) -- 写出残差
  sum_sq = ReduceSum(add_out^2)
  |
  v
Rstd 计算
  rstd = 1 / sqrt(sum_sq / hidden_size + epsilon)
  |
  v
Pass 2: RmsNorm + MXFP8 Quant（在同一遍中完成）
  norm_out = gamma * add_out * rstd
  (norm_out 为 BF16/FP16)
  |
  v
  MXFP8 量化：
    Step 6a: maxExp = max_per_32(extract_exp(norm_out))
    Step 6b: scale, invScale = compute_scale(maxExp)
    Step 6c: y_quant = Cast_to_fp8(norm_out * invScale)
  |
  v
CopyOut(y_quant -> y GM, scale -> y_scale GM)
```

### 3.2 总体流程（non-full-load / recompute 模式）

当 hidden_size 超过 UB 容量时，需要分片处理：

```
Pass 1: 逐片计算 sum(add_out^2)
  for each tile of hidden_size:
    CopyIn(x1_tile, x2_tile)
    add_out_tile = x1_tile + x2_tile (fp32)
    sum_sq_partial = ReduceSum(add_out_tile^2)
    累加到 sum_sq_total
  |
  v
Rstd 计算
  rstd = 1 / sqrt(sum_sq_total / hidden_size + epsilon)
  |
  v
Pass 2: 逐片计算 RmsNorm + Quant + CopyOut
  for each tile of hidden_size:
    CopyIn(x1_tile, x2_tile, gamma_tile)  -- 重新加载（recompute 策略）
    add_out_tile = x1_tile + x2_tile (fp32)
    CopyOut(add_out_tile -> x_out GM)     -- 写出残差
    norm_out_tile = gamma_tile * add_out_tile * rstd (-> bf16)
    MXFP8 量化 norm_out_tile:
      maxExp, scale, invScale, y_quant
    CopyOut(y_quant -> y GM, scale -> y_scale GM)
```

**关键设计决策**：
- 采用 **recompute 策略**（参考 `rms_norm_quant_v2_regbase_recompute.h`），而非 split_d + 存储中间 fp32 到 workspace
- Pass 1 只计算 sum(x^2)，不保存 add_out 到 GM（减少 GM 写带宽）
- Pass 2 **重新加载 x1, x2** 并重新计算 add_out，然后做 RmsNorm + Quant
- 原因：recompute 的计算开销远小于将 fp32 add_out 写入/读取 GM 的带宽开销

### 3.3 Add 阶段详细设计

```
输入：x1_buf (T), x2_buf (T)
输出：add_out_fp32 (float), add_out_T (T, 用于 CopyOut)

__VEC_SCOPE__ {
    RegTensor<float> x1Reg, x2Reg, addOutReg;
    RegTensor<T> tReg;
    MaskReg pregLoop;

    for (i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<float>(sreg);
        // Load x1
        if T != float:
            DataCopy<T, LoadDist::DIST_UNPACK_B16>(tReg, x1Addr + offset);
            Cast<float, T, castTraitB162B32>(x1Reg, tReg, pregLoop);
        else:
            DataCopy(x1Reg, x1Addr + offset);

        // Load x2 (same pattern)
        LoadTensorForDtypeTIn<T>(x2Addr, x2Reg, pregLoop, offset);

        // Add
        Add(addOutReg, x1Reg, x2Reg, pregLoop);

        // Store fp32 intermediate
        DataCopy<float, StoreDist::DIST_NORM_B32>(fp32Buf + offset, addOutReg, pregLoop);

        // Store T for CopyOut to GM (residual output)
        StoreTensorForDtypeTOut<T>(xOutAddr, addOutReg, pregLoop, offset);
    }
}
```

### 3.4 SquareReduceSum 阶段详细设计

对 fp32 中间结果计算 `sum(x^2)`，使用二分累加策略（参考 add_rms_norm_regbase.h）。

```
__VEC_SCOPE__ {
    RegTensor<float> x, vMean;
    MaskReg pregLoop, pregOne;

    if (hidden_size <= VL_FP32):
        // 单次 ReduceSum
        pregLoop = UpdateMask<float>(hidden_size);
        DataCopy(x, fp32Buf);
        Mul(x, x, x, pregLoop);
        ReduceSum(vMean, x, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, vMean, pregOne);

    else if (hidden_size <= 2 * VL_FP32):
        // 两段 fold + ReduceSum

    else:
        // 通用二分累加（binAddQuotient 策略）
}
```

### 3.5 Rstd 计算详细设计

使用牛顿迭代法计算 `1/sqrt(x)`（参考 add_rms_norm_regbase.h 的 CalculateRstd）：

```
var = sum_sq * avgFactor + epsilon    // avgFactor = 1/hidden_size
r = 1 / var
y = sqrt(r)                           // y ≈ 1/sqrt(var)
// Newton-Raphson refinement:
t = -0.5 * var * y
t1 = 1.5 + t * y
rstd = y * t1
// Second refinement step...
// Special cases: var == inf -> rstd = 0, var == 0 -> rstd = inf
```

### 3.6 RmsNorm (CalculateY) 详细设计

```
__VEC_SCOPE__ {
    RegTensor<float> xReg, gammaReg, rstdReg, normReg;
    RegTensor<T> tReg;

    DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rowIdx);

    for (i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<float>(sreg);
        // Load fp32 add_out
        DataCopy(xReg, fp32Buf + offset);
        // Load gamma
        LoadTensorForDtypeTIn<T>(gammaAddr, gammaReg, pregLoop, offset);
        // norm_out = x * rstd * gamma
        Mul(normReg, xReg, rstdReg, pregLoop);
        Mul(normReg, normReg, gammaReg, pregLoop);
        // Store norm_out as T (bf16/fp16) for MXFP8 quant input
        StoreTensorForDtypeTOut<T>(normOutAddr, normReg, pregLoop, offset);
    }
}
```

## 4. 数值格式说明

### 4.1 涉及的数据格式

| 格式 | 位布局 [S:E:M] | Bias | 最大值 | 最小非零正值 | 特殊值 |
|------|----------------|------|--------|-------------|--------|
| bfloat16 (bf16) | [1:8:7] | 127 | ~3.39e38 | ~1.18e-38 (normal) | Inf=0x7f80, NaN=0x7f81+ |
| float16 (fp16) | [1:5:10] | 15 | 65504 | ~6.10e-5 (normal) | Inf=0x7c00, NaN=0x7c01+ |
| fp8_e4m3fn | [1:4:3] | 7 | 448 | 2^-9=0.00195 | 无 Inf, NaN=0x7f |
| fp8_e5m2 | [1:5:2] | 15 | 57344 | 2^-16=1.53e-5 | Inf=0x7c, NaN=0x7d+ |
| float8_e8m0 | [0:8:0] | 127 | 2^127 | 2^-127 | NaN=0xFF, Zero=0x00 |

### 4.2 关键常量标注表

| 常量名 | 值 (hex) | 含义 | 推导 |
|--------|----------|------|------|
| `BF16_EMASK_AND_INF_VAL` | `0x7f80` | BF16 指数位掩码 / BF16 的 +Inf 值 | BF16 位布局 [1:8:7]，指数位占 bit14~bit7，掩码为 `0111_1111_1000_0000` = 0x7f80。当 E=0xFF, M=0 时为 Inf，与掩码值相同 |
| `BF16_NAN_VAL` | `0x7f81` | BF16 的一个 NaN 表示值 | E=0xFF (全1), M=0x01 (非零) => NaN。`0111_1111_1000_0001` = 0x7f81 |
| `FP16_EMASK_AND_INF_VAL` | `0x7c00` | FP16 指数位掩码 / FP16 的 +Inf 值 | FP16 位布局 [1:5:10]，指数位占 bit14~bit10，掩码为 `0111_1100_0000_0000` = 0x7c00 |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E4M3` | `0x0400` | E4M3 量化时 maxExp 的下界（对应 BF16 指数位值） | E4M3 的 bias=7，最大指数=8-1=7（因为 E4M3 无 Inf）。能表示的最大值=448=1.75*2^8。量化时 invScale 将数据缩放到 E4M3 可表示范围。BF16 bias=127，所以 BF16 指数位 E 对应实际指数 E-127。E4M3 可表示的最大正常指数对应 BF16 的 E=127+8=135=0x87，对应 BF16 指数位值 0x87<<7=0x4380。但此处 LOWER_BOUND=0x0400 对应 BF16 指数 E=8，实际指数=8-127=-119。这是为了确保量化 scale 不会过小导致溢出。0x0400 = `0000_0100_0000_0000`，BF16 指数 = 0x08 << 7 中的 0x08，即 `00001000`=8。此下界保证 sharedExp = maxExp - lowerBound >= 0 |
| `LOWER_BOUND_OF_MAX_EXP_FOR_E5M2` | `0x0780` | E5M2 量化时 maxExp 的下界 | E5M2 bias=15，最大指数=15。0x0780 = `0000_0111_1000_0000`，BF16 指数 = 0x0F=15，实际指数=15-127=-112。E5M2 范围更大，所以下界更高 |
| `BF16_EXP_SHR_BITS` | `7` | BF16 指数位右移到低 8 位的位数 | BF16 中指数占 bit14~bit7，提取后 And 得到的值（如 0x4200）需要右移 7 位才能得到纯指数值（如 0x84=132） |
| `BF16_EXP_INVSUB` | `0x7f00` | 用于计算 invScale 的常量 | invScale = BF16_EXP_INVSUB - sharedExp。0x7f00 对应 BF16 表示的 2^(0x7f00>>7 - 127) = 2^(0xFE-127) = 2^127。invScale = 2^127 / 2^sharedExp = 2^(127-sharedExp)，这就是 1/realScale 的 BF16 表示 |
| `FP8_E8M0_NAN_VAL` | `0x00ff` | float8_e8m0 的 NaN 值（以 uint16 低 8 位存储） | E8M0 格式：8 位全为指数，无符号位和尾数位。0xFF (全1) 表示 NaN |
| `FP8_E8M0_SPECIAL_MIN` | `0x0040` | E8M0 的特殊最小值，用于 invScale==0 时替代 | 0x40=64 (decimal)。当 invSub == sharedExp（即 invScale 的 BF16 表示为 0，对应实际 invScale=0）时，使用此最小值替代，避免量化结果全为 0 |

### 4.3 MXFP8 量化算法逐步推导

#### 4.3.1 数学定义

MXFP8（Microscaling FP8）量化将浮点数据分组（每组 32 个元素），每组共享一个指数 scale。

数学公式：
```
对于第 k 组（共 32 个元素 x[32k..32k+31]）：
  shared_exp = max(extract_exponent(x[i]) for i in group) - exp_lower_bound
  real_scale = 2^shared_exp
  mx_scale = encode_e8m0(shared_exp)
  inv_scale = 1 / real_scale = 2^(-shared_exp)
  y_quant[i] = saturated_cast_to_fp8(x[i] * inv_scale)
```

#### 4.3.2 为什么选择 Microscaling

传统 per-tensor 量化使用一个全局 scale，精度损失大。MXFP8 以 32 个元素为一组共享一个 8-bit scale (float8_e8m0)，存储开销仅增加 1/32=3.125%，但能大幅提升量化精度，因为每组数据范围更窄。

#### 4.3.3 算法三步骤详解

**Step 1: vfComputeMaxExp - 提取每组最大指数**

输入：norm_out (bf16/fp16)，元素数 N
输出：maxExp (uint16)，每 32 个元素一个

```
对于 bf16 输入：
  1. 双搬入：DataCopy<T, DIST_DINTLV_B16>(x0, x1, addr, vlForT*2)
     x0 存奇数位元素，x1 存偶数位元素

  2. 提取指数位：
     And(exp0, (uint16&)x0, BF16_EMASK_AND_INF_VAL, mask0)
     And(exp1, (uint16&)x1, BF16_EMASK_AND_INF_VAL, mask1)
     // 对于 bf16: 0x7f80 掩码提取 bit14~bit7（指数位）
     // 结果：exp 保留了指数位的原始位置（bit14~bit7），低 7 位为 0

  3. 两两取 max：
     Max(maxExp, exp0, exp1, mask0)
     // 每 2 个相邻元素取 max

  4. 每 32B 块内取 max：
     ReduceMaxWithDataBlock(maxExp, maxExp, maskAllB16)
     // 对于 bf16 (2B/elem)，一个 32B 块 = 16 个元素
     // 经过步骤 3 已是每 2 元素一个 max
     // 所以 ReduceMaxWithDataBlock 后每 32 元素有一个 max

  5. 非对齐搬出：
     DataCopyUnAlign(maxExpOutAddr, maxExp, uReg, numVRegBlocks)

对于 fp16 输入：
  额外步骤：先检测 fp16 inf/nan，转为 bf16 后再提取指数，
  对 fp16 inf/nan 位置的 exp 替换为 bf16 的 inf 值 (0x7f80)
```

**Step 2: vfComputeScale - 从 maxExp 计算 mxScale 和 invScale**

输入：maxExp (uint16)
输出：mxScale (uint16, 低 8 位为 float8_e8m0), invScale (uint16, 实际为 bf16)

```
  1. 下界截断：
     Compare<uint16, LT>(maskLowExp, maxExp, expLowerBound, maskValid)
     Select(maxExp, expLowerBound, maxExp, maskLowExp)
     // 如果 maxExp < expLowerBound，截断到 expLowerBound
     // 对 E4M3: expLowerBound = 0x0400
     // 对 E5M2: expLowerBound = 0x0780

  2. 计算 sharedExp：
     Sub(sharedExp, maxExp, expLowerBound, maskValid)
     // sharedExp = maxExp - expLowerBound
     // 这保证了 sharedExp >= 0

  3. 计算 mxScale (float8_e8m0)：
     ShiftRights(mxScale, sharedExp, BF16_EXP_SHR_BITS=7, maskValid)
     // mxScale = sharedExp >> 7
     // BF16 指数位在 bit14~bit7，右移 7 位后放到 bit7~bit0
     // 这就是 float8_e8m0 的二进制表示

  4. 特殊值处理 - mxScale：
     // maxExp 为 inf (0x7f80) 时：mxScale = NaN (0x00ff)
     Compare<uint16, EQ>(maskInfBF16, maxExp, BF16_EMASK_AND_INF_VAL, maskValid)
     Select(mxScale, FP8_E8M0_NAN_VAL, mxScale, maskInfBF16)

     // maxExp 为 0 时：mxScale = 0
     Compare<uint16, EQ>(maskZero, maxExp, 0, maskValid)
     Select(mxScale, 0, mxScale, maskZero)

  5. 搬出 mxScale（每个 uint16 只取低 8 位）：
     DataCopy<uint16, DIST_PACK_B16>(mxScaleOutAddr, mxScale, vlForT/2, maskLoop)

  6. 计算 invScale (bf16)：
     Sub(invScale, BF16_EXP_INVSUB, sharedExp, maskValid)
     // invScale = 0x7f00 - sharedExp
     // 数学意义：0x7f00 作为 bf16 = 2^(0xFE-127) = 2^127
     //           sharedExp 对应 2^(sharedExp>>7 - 127 + expLowerBound_shift)
     //           invScale 作为 bf16 = 2^(0x7f00_exp - sharedExp_exp)
     //           即 1/realScale

  7. 特殊值处理 - invScale：
     // maxExp 为 inf：invScale = NaN_BF16 (0x7f81)
     Select(invScale, BF16_NAN_VAL, invScale, maskInfBF16)
     // maxExp 为 0：invScale = 0
     Select(invScale, 0, invScale, maskZero)
     // invScale == 0 (即 invSub == sharedExp)：invScale = FP8_E8M0_SPECIAL_MIN
     Compare<uint16, EQ>(maskSpecialMin, BF16_EXP_INVSUB, sharedExp, maskValid)
     Select(invScale, FP8_E8M0_SPECIAL_MIN, invScale, maskSpecialMin)

  8. 搬出 invScale (bf16 as uint16)：
     DataCopy<uint16>(invScaleOutAddr, invScale, vlForT, maskLoop)
```

**Step 3: vfComputeData - 量化 x * invScale -> fp8**

输入：norm_out (bf16/fp16), invScale (bf16 as uint16)
输出：xQuant (fp8_e4m3fn 或 fp8_e5m2)

```
对于 bf16 输入（直接乘法）：
  1. 双搬入 x：
     DataCopy<T, DIST_DINTLV_B16>(x0, x1, xAddr, vlForT*2)
     // x0: 奇数位, x1: 偶数位

  2. 搬入 invScale（每元素广播到 32B）：
     DataCopy<uint16, DIST_E2B_B16>(invScale, invScaleAddr, numVRegBlocks)
     // 每个 invScale 重复 16 次（32B / 2B = 16 个 bf16 元素）

  3. bf16 乘法：
     Mul(x0, x0, (T&)invScale, maskAllB16)
     Mul(x1, x1, (T&)invScale, maskAllB16)
     // bf16 * bf16，每 16 个 x 对应一个 invScale
     // 由于双搬入分奇偶，实际每 32 个原始元素共享一个 invScale

  4. 恢复顺序：
     Interleave(x0, x1, x0, x1)

  5. 转为 fp32 再转 fp8：
     Cast<float, T, traitB16ToB32Layout0>(x0FP32L0, x0, maskAllB16)
     Cast<float, T, traitB16ToB32Layout1>(x0FP32L1, x0, maskAllB16)
     Interleave(x0FP32L0, x0FP32L1, x0FP32L0, x0FP32L1)
     Cast<U, float, traitB32ToB8Layout0>(xQuant0, x0FP32L0, mask)
     Cast<U, float, traitB32ToB8Layout0>(xQuant1, x0FP32L1, mask)
     // 同样处理 x1 部分

  6. 搬出 fp8 结果：
     DataCopy<int8_t, DIST_PACK4_B32>(xQuantOutAddr, xQuant, 64, mask)

对于 fp16 输入（需要先转 fp32）：
  1. 双搬入 + invScale 搬入同上
  2. invScale bf16 -> fp32：
     Cast<float, bf16, traitB16ToB32Layout0>(invScaleFP32, invScale, maskAllB16)
  3. x fp16 -> fp32（奇偶分离）：
     Cast<float, T, traitB16ToB32Layout0>(x0FP32L0, x0, maskAllB16)
     Cast<float, T, traitB16ToB32Layout1>(x0FP32L1, x0, maskAllB16)
  4. fp32 乘法：
     Mul(x0FP32L0, x0FP32L0, invScaleFP32, maskAllB32)
     Mul(x0FP32L1, x0FP32L1, invScaleFP32, maskAllB32)
  5. 恢复顺序 + Cast fp8 + 搬出（同 bf16 路径）
```

### 4.4 端到端数值示例

假设输入为 BF16，目标类型 fp8_e4m3fn，一组 32 个元素的 norm_out：

**给定**：norm_out[0..31] 中最大绝对值为 12.5

1. **提取 BF16 指数位**：
   - 12.5 的 bf16 表示：`0x4148`（符号=0, 指数=0x82=130, 尾数=0x48）
   - 实际指数 = 130 - 127 = 3，即 12.5 = 1.5625 * 2^3
   - 提取指数位：`0x4148 & 0x7f80 = 0x4100`（指数字段值 = 0x82 << 7）
   - 等等，更准确地：12.5 = `0 10000010 1001000` in bf16 = `0x4148`
   - `0x4148 & 0x7f80 = 0x4100`

2. **maxExp = 0x4100**（假设这是组内最大指数）

3. **下界检查**：
   - E4M3 的 expLowerBound = 0x0400
   - 0x4100 > 0x0400，不需要截断

4. **计算 sharedExp**：
   - sharedExp = 0x4100 - 0x0400 = 0x3D00

5. **计算 mxScale (float8_e8m0)**：
   - mxScale = 0x3D00 >> 7 = 0x7A = 122 (decimal)
   - float8_e8m0 中 122 表示 2^(122-127) = 2^(-5)
   - 但这是 shared exp scale，实际 realScale = 2^(sharedExp_actual)
   - sharedExp 存储的是 BF16 指数位偏移值，sharedExp_actual = (sharedExp >> 7) = 0x7A=122
   - E8M0 的 bias = 127，所以 mxScale 代表 2^(122-127) = 2^(-5)

6. **计算 invScale (bf16)**：
   - invScale = 0x7f00 - 0x3D00 = 0x4200
   - 0x4200 作为 bf16：指数 = 0x4200 >> 7 = 0x84 = 132，实际指数 = 132 - 127 = 5
   - invScale = 2^5 = 32.0
   - 验证：realScale = 2^(-5) = 1/32，invScale = 32.0 = 1/realScale

7. **量化数据**：
   - xQuant[0] = cast_fp8_e4m3(12.5 * 32.0) = cast_fp8_e4m3(400.0)
   - fp8_e4m3 最大值 = 448，400.0 < 448，可正常表示
   - xQuant[0] = fp8_e4m3(400.0) = 最接近的 fp8 值

### 4.5 类型转换管线说明

**为什么不能直接 BF16/FP16 -> FP8：**
- BF16 -> FP8 没有直接的硬件 Cast 指令
- 必须经过 BF16 -> FP32 -> FP8 的两步 Cast
- FP16 同理：FP16 -> FP32 -> FP8

**Cast 路径和 CastTrait 说明：**

| Cast | CastTrait | Layout | SatMode | RoundMode | 说明 |
|------|-----------|--------|---------|-----------|------|
| BF16 -> FP32 | `castTraitB162B32` | Layout0/1 | UNKNOWN | UNKNOWN | 无损扩展，Layout0 取奇数位元素，Layout1 取偶数位元素 |
| FP16 -> BF16 | `traitFP16ToBF16` | UNKNOWN | UNKNOWN | CAST_TRUNC | 等宽转换，截断精度 |
| FP32 -> FP8 | `traitB32ToB8Layout0` | Layout0 | SAT | CAST_RINT | 4字节->1字节，饱和截断+四舍五入 |
| FP32 -> BF16 | `castTraitB322B16` | Layout0 | NO_SAT | CAST_ODD/RINT | 4字节->2字节 |

**Layout0/Layout1 含义：**
- RegTensor 中的元素以 "interleaved" 形式存储（奇偶交织）
- `traitB16ToB32Layout0`：提取 RegTensor 中**奇数位**（index 0, 2, 4, ...）元素并扩展为 32 位
- `traitB16ToB32Layout1`：提取 RegTensor 中**偶数位**（index 1, 3, 5, ...）元素并扩展为 32 位
- 使用后需要 `Interleave` 恢复原始顺序

**SAT（饱和）模式**：
- `SAT`：超出目标类型范围时饱和到最大/最小值（FP8 量化必须使用）
- `NO_SAT`：不饱和，超出范围为未定义行为

**RINT（四舍五入）模式**：
- 量化时使用 CAST_RINT，确保最近舍入

## 5. Tiling 策略

### 5.1 总体策略

采用**手写 custom tiling**，不使用 ElewiseBaseTiling（因为 RmsNorm 是 reduction 算子）。

参考 add_rms_norm_tiling_arch35.cpp 的模式：
- 将数据视为 `[numRow, numCol]`，其中 numCol = hidden_size
- 沿行维度分到多个核（blockFactor = ceil(numRow / coreNum)）
- 沿列维度判断是否 full-load

### 5.2 TilingKey 方案

| TilingKey | 含义 | 触发条件 |
|-----------|------|----------|
| 1000 | Full-load + E4M3 | hidden_size 可全部放入 UB 且 dst_type == E4M3 |
| 1001 | Full-load + E5M2 | hidden_size 可全部放入 UB 且 dst_type == E5M2 |
| 2000 | Recompute + E4M3 | hidden_size 超过 UB 且 dst_type == E4M3 |
| 2001 | Recompute + E5M2 | hidden_size 超过 UB 且 dst_type == E5M2 |

**注意**：E4M3 和 E5M2 需要不同的 TilingKey，因为 MXFP8 量化中 `expLowerBound` 不同（0x0400 vs 0x0780），需要在编译时确定以选择正确的模板参数。

### 5.3 Full-load 判断

参考 add_rms_norm 的 full-load 判断逻辑：

```
UB 可用空间 = ubSize - UB_RESERVE (约 5KB 用于 rstd/work buffer)

Full-load 所需空间（每行）：
  x1_buf:      numColAlign * sizeof(T) * DOUBLE_BUFFER * rowFactor
  x2_buf:      numColAlign * sizeof(T) * DOUBLE_BUFFER * rowFactor
  gamma_buf:   numColAlign * sizeof(T) * 1
  y_out_buf:   numColAlign * sizeof(fp8) * DOUBLE_BUFFER * rowFactor
  x_out_buf:   numColAlign * sizeof(T) * DOUBLE_BUFFER * rowFactor
  fp32_buf:    numColAlign * sizeof(float) * rowFactor   (中间计算)
  norm_out_buf: numColAlign * sizeof(T) * rowFactor      (量化输入)
  maxExp_buf:  scaleAlign * sizeof(uint16) * rowFactor
  invScale_buf: scaleAlign * sizeof(uint16) * rowFactor
  mxScale_buf: scaleAlign * sizeof(uint8) * rowFactor
  rstd_buf:    rowFactor * sizeof(float)
  binAdd_buf:  binAddBufferOneline * sizeof(float) * rowFactor
  work_buf:    V_LENGTH * sizeof(float)

if (所需空间 <= UB 可用空间):
    mode = Full-load (TilingKey 1000/1001)
else:
    mode = Recompute (TilingKey 2000/2001)
```

### 5.4 Recompute 模式 Tiling

参考 rms_norm_quant_v2 的 recompute tiling：

```
输入参数：
  numM = 总行数
  numN = hidden_size (列数)
  coreNum = AI Core 数量

核间分行：
  mPerCore = ceil(numM / coreNum)
  mLastCore = numM - (coreNum - 1) * mPerCore

核内分列（确定 baseN_）：
  baseN_ = 最大能放入 UB 的列数（需对齐到 32 的倍数，MX_BLOCK_SIZE）
  约束：
    - baseN_ 必须是 32（MX_BLOCK_SIZE）的倍数
    - 需要的 UB 空间：
      x_buf:       baseN_ * sizeof(T) * 2 (double buffer)
      xFold_buf:   baseN_ * sizeof(T) * 2
      gamma_buf:   baseN_ * sizeof(T) * 2
      y_buf:       baseN_ * sizeof(fp8) * 2
      mxScale_buf: (baseN_/32) * sizeof(uint8) * 2
      fp32_tmp:    baseN_ * sizeof(float)
      maxExp_buf:  (baseN_/32) * sizeof(uint16)
      invScale_buf: (baseN_/32) * sizeof(uint16)
      rstd_buf, cache_buf, binAdd_buf: fixed small

  nUbLoops = ceil(numN / baseN_)
  powerSplit: UB 间二分累加分界点
```

### 5.5 分片对齐约束

- **MXFP8 对齐**：每个分片大小必须是 32（MX_BLOCK_SIZE）的倍数
- **UB 对齐**：所有 UB buffer 地址和大小必须 32B 对齐
- **Scale 对齐**：scale 数量 = ceil(hidden_size/32)，向上对齐到偶数（MXFP8 存储要求）
- **最后一个分片**：可能不足 32 的倍数，需要 padding 到 32 对齐

### 5.6 Workspace

```
size_t workspace = 16 * 1024 * 1024;  // 16MB standard
```

### 5.7 BlockDim

```
blockDim = ceil(numRow / blockFactor);
// blockFactor = ceil(numRow / coreNum)
```

## 6. UB 内存规划

### 6.1 ascend950 UB 参数

- UB 总容量：248 KB = 253952 Bytes
- VL (Vector Register Length)：256 Bytes
- VL_FP32 = 256 / 4 = 64 elements
- BLOCK_SIZE = 32 Bytes

### 6.2 Full-load 模式 Buffer 布局

假设 hidden_size=H, T=bf16 (2B), rowFactor=1：

| Buffer | 类型 | 大小(elements) | 大小(bytes) | 来源 |
|--------|------|---------------|-------------|------|
| inQueueX1 | TQue(VECIN, 2) | H_align | H_align*2*2 | x1 输入 |
| inQueueX2 | TQue(VECIN, 2) | H_align | H_align*2*2 | x2 输入 |
| inQueueGamma | TQue(VECIN, 1) | H_align | H_align*2 | gamma 输入 |
| outQueueY | TQue(VECOUT, 2) | H_align | H_align*1*2 | fp8 量化输出 |
| outQueueYScale | TQue(VECOUT, 2) | S_align | S_align*1*2 | e8m0 scale 输出 |
| outQueueX | TQue(VECOUT, 2) | H_align | H_align*2*2 | 残差输出 |
| xFp32Buf | TBuf(VECCALC) | H_align | H_align*4 | fp32 中间结果 |
| normOutBuf | TBuf(VECCALC) | H_align | H_align*2 | norm 输出(T) |
| maxExpBuf | TBuf(VECCALC) | S_align | S_align*2 | maxExp 临时 |
| invScaleBuf | TBuf(VECCALC) | S_align | S_align*2 | invScale 临时 |
| rstdBuf | TBuf(VECCALC) | VL_FP32 | 256 | rstd 值 |
| binAddBuf | TBuf(VECCALC) | varies | ~1KB | 二分累加工作区 |

其中 H_align = CeilAlign(H * sizeof(T), 32) / sizeof(T)，S_align = CeilAlign(ceil(H/32), 2)

### 6.3 Recompute 模式 Buffer 布局

与 full-load 类似，但 H_align 替换为 baseN_（单次处理的列数）。

### 6.4 Buffer 复用策略

- `xFp32Buf` 在 Pass 1（sum_sq 计算）和 Pass 2（RmsNorm）中复用
- `normOutBuf` 仅在 Pass 2 的 MXFP8 quant 阶段使用
- `maxExpBuf` 和 `invScaleBuf` 仅在 MXFP8 quant 阶段使用
- Recompute 模式下，Pass 1 的 x_buf 可与 Pass 2 的 x_buf 共用（同一个 TQue）

## 7. Dtype 分发

| 输入 dtype | 量化目标 | 计算精度 | TilingKey (full/recompute) | MXFP8 expLowerBound |
|-----------|---------|---------|--------------------------|---------------------|
| bf16 | fp8_e4m3fn | float | 1000 / 2000 | 0x0400 |
| fp16 | fp8_e4m3fn | float | 1000 / 2000 | 0x0400 |
| bf16 | fp8_e5m2 | float | 1001 / 2001 | 0x0780 |
| fp16 | fp8_e5m2 | float | 1001 / 2001 | 0x0780 |

**def.cpp 中的 dtype 组合**（ascend950 config）：

```
输入 x1/x2/gamma: {bf16, bf16, fp16, fp16}
输出 y:           {fp8_e4m3fn, fp8_e5m2, fp8_e4m3fn, fp8_e5m2}
输出 y_scale:     {float8_e8m0, float8_e8m0, float8_e8m0, float8_e8m0}
输出 x:           {bf16, bf16, fp16, fp16}
```

kernel 中通过 `DTYPE_X1` 确定输入类型 T，通过 `dst_type` 属性 + TilingKey 确定目标 FP8 类型 U。

apt.cpp 分发逻辑：
```cpp
if (TILING_KEY_IS(1000)) {
    // Full-load + E4M3
    KernelFullLoad<DTYPE_X1, fp8_e4m3fn_t> op(&pipe);
    op.Init(...); op.Process();
} else if (TILING_KEY_IS(1001)) {
    // Full-load + E5M2
    KernelFullLoad<DTYPE_X1, fp8_e5m2_t> op(&pipe);
    op.Init(...); op.Process();
} else if (TILING_KEY_IS(2000)) {
    // Recompute + E4M3
    KernelRecompute<DTYPE_X1, fp8_e4m3fn_t> op(&pipe);
    op.Init(...); op.Process();
} else if (TILING_KEY_IS(2001)) {
    // Recompute + E5M2
    KernelRecompute<DTYPE_X1, fp8_e5m2_t> op(&pipe);
    op.Init(...); op.Process();
}
```

## 8. 文件清单

```
ops-nn/norm/add_rms_norm_mxfp8_quant/
├── CMakeLists.txt                                      # 构建配置（子目录遍历模式）
├── op_host/
│   ├── CMakeLists.txt                                  # add_modules_sources(... OPTYPE add_rms_norm_mxfp8_quant ...)
│   ├── add_rms_norm_mxfp8_quant_def.cpp               # 算子定义（输入/输出/属性/ascend950 config）
│   ├── add_rms_norm_mxfp8_quant_infershape.cpp         # Shape 推导（y=x1_shape, y_scale=scale_shape, x=x1_shape）
│   ├── add_rms_norm_mxfp8_quant_tiling.h               # TilingData 定义 + CompileInfo 结构
│   └── add_rms_norm_mxfp8_quant_tiling_arch35.cpp      # Tiling 策略实现（full-load/recompute 判断）
├── op_kernel/
│   ├── add_rms_norm_mxfp8_quant_apt.cpp                # 核函数入口 + TilingKey 分发
│   └── arch35/
│       ├── add_rms_norm_mxfp8_quant_regbase_common.h   # 公共函数：Load/Store/Cast helpers, MXFP8 常量
│       ├── add_rms_norm_mxfp8_quant_regbase_full_load.h # Full-load kernel 实现
│       └── add_rms_norm_mxfp8_quant_regbase_recompute.h # Recompute kernel 实现（non-full-load）
└── tests/
    └── ut/
        └── op_host_test/
            └── add_rms_norm_mxfp8_quant_tiling_test.cpp # Tiling 单元测试
```

### 文件职责详解

| 文件 | 职责 |
|------|------|
| `_def.cpp` | 声明 3 个 Input (x1/x2/gamma) + 3 个 Output (y/y_scale/x) + 2 个 Attr (epsilon/dst_type)，配置 ascend950 AddConfig，opFile.value = "add_rms_norm_mxfp8_quant_apt" |
| `_infershape.cpp` | y_shape = x1_shape, x_shape = x1_shape, y_scale_shape = [batch, ..., ceil_align(ceil(H/32), 2)] |
| `_tiling.h` | 定义 FullLoadTilingData 和 RecomputeTilingData 结构（BEGIN_TILING_DATA_DEF 宏），CompileInfo 结构 |
| `_tiling_arch35.cpp` | 运行时 tiling：计算 numRow/numCol，判断 full-load/recompute，计算 baseN/powerSplit/binAddQuotient，设置 TilingKey 和 BlockDim |
| `_apt.cpp` | 核函数入口，按 TilingKey 分发到 4 种 kernel（full-load/recompute x E4M3/E5M2） |
| `_regbase_common.h` | MXFP8 常量定义，LoadTensorForDtypeTIn/StoreTensorForDtypeTOut 模板函数，CastTrait 定义 |
| `_regbase_full_load.h` | Full-load kernel：CopyIn → Add → SquareReduceSum → Rstd → RmsNorm → MXFP8 Quant → CopyOut |
| `_regbase_recompute.h` | Recompute kernel：Pass1(逐片 sum_sq 累加) → Rstd → Pass2(逐片 Add+RmsNorm+Quant+CopyOut) |

## 9. TilingData 结构定义

### 9.1 Full-load TilingData

```cpp
BEGIN_TILING_DATA_DEF(AddRmsNormMxfp8QuantFullLoadTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);        // 总行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);         // hidden_size（列数）
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);    // 对齐后的列数
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);    // 每核处理的行数
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);      // UB 内同时处理的行数
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient); // 二分累加分界点
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);       // scale 数量 = ceil(numCol/32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);  // scale 数量对齐到偶数
TILING_DATA_FIELD_DEF(float, epsilon);           // epsilon 属性
TILING_DATA_FIELD_DEF(float, avgFactor);         // 1.0 / numCol
END_TILING_DATA_DEF;
```

### 9.2 Recompute TilingData

```cpp
BEGIN_TILING_DATA_DEF(AddRmsNormMxfp8QuantRecomputeTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numM);           // 总行数
TILING_DATA_FIELD_DEF(uint64_t, numN);           // hidden_size
TILING_DATA_FIELD_DEF(uint64_t, baseM);          // 每次处理的行数
TILING_DATA_FIELD_DEF(uint64_t, baseN);          // 每次处理的列数（32 的倍数）
TILING_DATA_FIELD_DEF(uint64_t, mPerCore);       // 每核处理的行数
TILING_DATA_FIELD_DEF(uint64_t, mLastCore);      // 最后一核处理的行数
TILING_DATA_FIELD_DEF(uint64_t, nUbLoops);       // 列方向循环次数
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient); // UB 内二分累加分界点
TILING_DATA_FIELD_DEF(uint64_t, powerSplit);     // UB 间二分累加 2 的幂
TILING_DATA_FIELD_DEF(uint64_t, mainFoldCount);  // UB 间 fold 的完整块数
TILING_DATA_FIELD_DEF(uint64_t, foldTail);       // UB 间 fold 的尾部元素数
TILING_DATA_FIELD_DEF(uint64_t, scaleNum);       // ceil(numN / 32)
TILING_DATA_FIELD_DEF(uint64_t, scaleNumAlign);  // scale 数量对齐到偶数
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);
END_TILING_DATA_DEF;
```

## 10. 参考算子复用模式

### 10.1 add_rms_norm（核心参考）

**复用内容**：
- `KernelAddRmsNormRegBase`：full-load 模式的 Add + SquareReduceSum + Rstd + CalculateY 流程
- `KernelAddRmsNormRegBaseSplitD`：non-full-load 的两遍扫描策略
- `add_rms_norm_regbase_common.h`：`LoadTensorForDtypeTIn`, `StoreTensorForDtypeTOut` 模板函数
- `add_rms_norm_tiling_arch35.cpp`：Tiling 判断逻辑（full-load vs split_d 切换）
- `add_rms_norm_tiling.h`：TilingData 定义模式
- TilingKey 模式：1000 (full-load) / 2000 (split_d)

**差异**：
- 输出不同：add_rms_norm 输出 y (T) + rstd (float) + x (T)；本算子输出 y (fp8) + y_scale (e8m0) + x (T)
- CalculateY 后需要额外的 MXFP8 量化步骤
- 不需要输出 rstd

### 10.2 rms_norm_quant_v2（recompute 策略参考）

**复用内容**：
- `RmsNormQuantV2RegbaseRecompute`：recompute 策略的两遍扫描流程（先累加 sum_sq，再逐片计算 Y）
- `ComputeOneLineXSquareSum`：UB 间二分累加（cache + powerSplit 策略）
- `CalculateRstd`：牛顿迭代法计算 1/sqrt(x)
- `CalculateSquareReduceSum`：UB 内二分累加
- `FoldBlockVF`：两片数据的折叠平方求和
- CastTrait 定义（`castTraitFp322Fp8` 等）

**差异**：
- rms_norm_quant_v2 无 Add 步骤，输入只有 x
- rms_norm_quant_v2 使用 per-tensor scale 量化（scales 输入），本算子使用 MXFP8 block-wise scale（自动计算）
- 本算子需要在 RmsNorm 之后插入 MXFP8 量化三步骤

### 10.3 moe_v3_gather_mxfp8_quant.h（MXFP8 量化算法参考）

**完整复用**：
- `vfComputeMaxExp`：提取每 32 元素最大指数（VF_CALL 函数）
- `vfComputeScale`：从 maxExp 计算 mxScale 和 invScale
- `vfComputeData`：x * invScale 后 Cast 为 fp8
- 所有 MXFP8 常量（MX_BLOCK_SIZE, BF16_EMASK_AND_INF_VAL 等）

**适配点**：
- 原实现中 x 直接从 GM 加载，本算子中 x 来自 RmsNorm 的计算结果（已在 UB 中）
- 需要调整 VF_CALL 的输入地址为 UB 内的 normOutBuf
- scale 输出的 CopyOut 需要处理 y_scale 的 shape（[batch, ..., ceil_align(ceil(H/32), 2)]）

### 10.4 add_rms_norm_quant（def.cpp 参考）

**复用内容**：
- def.cpp 中 ascend950 config 的多 dtype 组合声明模式（fp8_e4m3fn / fp8_e5m2 输出类型）
- `dst_type` 属性的声明方式
- regbase config 的 `ExtendCfgInfo("opFile.value", "xxx_apt")` 模式
