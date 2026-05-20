# FakeQuantWithMinMaxArgs / Gradient NPU Kernel 计算公式（伪代码版）

> 适用范围：Ascend950 arch35，覆盖正向算子与梯度算子。
> 本文档以**通用伪代码**形式提取 kernel 端 Compute 的完整算法，并在每个非平凡决策处注明 **为什么这么做**。
> 伪代码不绑定 Ascend C 具体 API，用 `load / store / clip / select / cast / vector-broadcast` 等抽象操作描述；移植到其它向量化平台（CUDA、x86 SIMD、RISC-V Vector 等）思路一致。
> Tiling/分核/UB 切分等 host 端逻辑不在本文档范围内。

---

## 0. 算子定义

| 算子 | 输入 | 输出 | 属性 |
|------|------|------|------|
| **FakeQuantWithMinMaxArgs** | `x: fp32` | `y: fp32`（与 `x` 同 shape）| `min: float = -6.0`, `max: float = 6.0`, `num_bits: int = 8`, `narrow_range: bool = false` |
| **FakeQuantWithMinMaxArgsGradient** | `gradients: fp32, x: fp32`（同 shape）| `y: fp32`（与 `x` 同 shape）| 同上 |

**数学定义**（对齐 TensorFlow `tf.quantization.fake_quant_with_min_max_args`）：

```
Forward:  y      = dequant(quant(clip(x, nudgedMin, nudgedMax)))
Gradient: dy/dx  = 1 当 nudgedMin <= x <= nudgedMax，否则 0
          y      = gradients * dy/dx
```

---

## 1. Kernel 依赖的预计算标量

下列标量由 host 通过 TilingData 下发，kernel **直接读取**，不在 kernel 内计算：

| 字段 | 含义 | Forward | Gradient |
|------|------|---------|----------|
| `nudgedMin` | 浮点下界（量化后能精确反量化的最小值） | ✓ | ✓ |
| `nudgedMax` | 浮点上界 | ✓ | ✓ |
| `scale` | 反量化比例 = `(max-min)/(qMax-qMin)` | ✓ | ✗ |
| `scaleInv` | 量化比例 = `(qMax-qMin)/(max-min)`（**必须 re-divide，不能用 1/scale**） | ✓ | ✗ |
| `quantZero` | 整数零点 = `floor(-nudgedMin*scaleInv + 0.5)`（fp32 精确表示的小整数） | ✓ | ✗ |

**为什么 `scaleInv` 必须是 re-divide 而不是 `1/scale`？**
两者数学上等价，但 fp32 bit-pattern 不一定一致（差 1 ULP），在 scheme A 单舍入路径下会触发 `floor(.+0.5)` 边界翻转，产生 1 个量化步的偏差。
反例：`num_bits=4, narrow_range=true, min=-2, max=2`：
- `scale = 4/14`，`1/scale = 3.49999988 (0x405FFFFF)`
- `(qMax-qMin)/(max-min) = 14/4 = 3.5 (0x40600000)` ← 差 1 ULP
TF Eigen 用的就是 re-divide，必须照搬。

**为什么 kernel 需要 `quantZero`？**
TF 的 round 公式是 `floor(scaled - quantZero + 0.5)`，预算 `quantZero` 让 kernel 端可以把"减零点 + 四舍五入"融合成一次 `floor(scaled + roundBias)`，少一次浮点运算。

---

## 1.1 Host 端 Nudge 算法（精度敏感点，必读）

> 第 1 节的预计算标量必须由 host 端按 **TF Eigen `Nudge()`** 算法生成。下面列出所有精度敏感细节——任意一处偏离都会在 narrow_range / 非整除参数 / 半步边界 case 触发整步偏差，导致 BIN_GOLD 比对从 100% 掉到 ~87.5% 量级。

### 1.1.1 TF Eigen 原始公式（参考 `tensorflow/core/kernels/fake_quant_ops_functor.h`）

```pseudocode
function Nudge(fMin, fMax, numBits, narrowRange):
    qMin              ← narrowRange ? 1.0f : 0.0f
    qMax              ← (1 << numBits) - 1                  # 浮点
    scale             ← (fMax - fMin) / (qMax - qMin)
    scaleInv          ← (qMax - qMin) / (fMax - fMin)        # ← re-divide，不能用 1/scale
    zeroPointFromMin  ← qMin - fMin / scale                  # ← 除法，不能写成 qMin - fMin * scaleInv
    if   zeroPointFromMin <= qMin: nudgedZeroPoint ← qMin   # ← 闭区间，含等号
    elif zeroPointFromMin >= qMax: nudgedZeroPoint ← qMax   # ← 闭区间，含等号
    else:                          nudgedZeroPoint ← round(zeroPointFromMin)   # ← std::round (round-half-away)
    nudgedMin         ← (qMin - nudgedZeroPoint) * scale
    nudgedMax         ← (qMax - nudgedZeroPoint) * scale
    quantZero         ← floor(-nudgedMin * scaleInv + 0.5f)  # ← 必须基于 nudgedMin 重算，不能直接复用 nudgedZeroPoint
    return nudgedMin, nudgedMax, scale, scaleInv, quantZero
```

### 1.1.2 精度敏感点一览

| # | 字段 | ✅ 正确写法 | ❌ 易错写法 | 触发条件 | 后果 |
|---|------|------------|------------|----------|------|
| **H1** | `scaleInv` | `(qMax - qMin) / (fMax - fMin)` | `1.0f / scale` | `(fMax-fMin)` 不是 `(qMax-qMin)` 整除倍数（如 g097: min=-2,max=2,num_bits=4,narrow_range=true） | 1 ULP → scheme A 下放大成 1 个量化步偏差 |
| **H2** | `zeroPointFromMin` | `qMin - fMin / scale` （**除法**） | `qMin - fMin * scaleInv` （**乘法**） | 同上 H1 触发条件 | 半步边界翻转，整张图整体偏 1 步 |
| **H3** | `nudgedZeroPoint` 取整 | `std::round(zeroPointFromMin)` （round-half-away） | `std::floor(zeroPointFromMin + 0.5f)` （round-half-up） | `zeroPointFromMin` 落在负半步边界（`= k - 0.5, k<0`） | 负半步差 1，整张图整体偏 1 步 |
| **H4** | `nudgedZeroPoint` clip 边界 | `<= qMin` / `>= qMax` （**闭区间**） | `< qMin` / `> qMax` （**开区间**） | `fMin == 0` 或 `fMax == 0`（zero-point 恰好压到边界） | 整步偏差 |
| **H5** | **`quantZero`** | **`floor(-nudgedMin * scaleInv + 0.5f)`** | **直接 = `nudgedZeroPoint`** | **narrow_range=true 必触发**（`qMin=1` 时两者严格差 1）；narrow_range=false 时仍可能 1 ULP 翻转 | **整张图 q_offset 整体偏 1 步** |

### 1.1.3 为什么 H5 不能直接复用 `nudgedZeroPoint`

数学上 `-nudgedMin * scaleInv = (nudgedZeroPoint - qMin) * scale * scaleInv ≈ nudgedZeroPoint - qMin`。

- **narrow_range = false（qMin = 0）**：两者数值通常相同，但 `scale * scaleInv` 不一定严格 = 1（1 ULP 差），`floor(. + 0.5)` 在边界处会翻转 → 部分 case 偏 1 步。
- **narrow_range = true（qMin = 1）**：两者**严格相差 1**（`nudgedZeroPoint - 1` vs `nudgedZeroPoint`），整张图 100% 偏 1 步——必修。

kernel 端 `roundBias = 0.5 - quantZero`，再做 `floor(scaled + roundBias)`；只要 `quantZero` 偏 1，整张张量的 `q_offset` 就整体偏 1，反量化结果 `q_offset * scale` 也整体偏一格。

### 1.1.4 验证用例

| 用例 | 参数 | 易错写法的失效模式 |
|------|------|-------------------|
| g097 | min=-2, max=2, num_bits=4, narrow_range=**true** | H1/H2/H5 任一错位 → BIN_GOLD ≈ 87.5%，差值恒 -1 step |
| zero-edge | min=0, max=6, num_bits=8, narrow_range=false | H4 用开区间 → zero-point 压到 qMin 边界时偏差 |
| neg-halfstep | 构造 `zeroPointFromMin = -0.5` | H3 用 `floor(.+0.5)` 得 0，而 `std::round` 得 -1（round-half-away），整张图偏 1 步 |

---

## 2. 伪代码记法约定

为避免绑定 Ascend C 具体 API，本文档采用如下**通用向量化伪代码**记法：

| 记法 | 含义 |
|------|------|
| `v ← load(addr)` | 从内存向向量寄存器装入一段元素（长度 `VL`） |
| `store(addr, v)` | 把向量寄存器写回内存 |
| `v ← broadcast(scalar)` | 把标量复制到向量寄存器的每个 lane |
| `v ← v1 op v2` 或 `v ← v op scalar` | 元素级算术（`op ∈ {+,-,*,/}`），单舍入 |
| `m ← v1 cmp v2` 或 `m ← v cmp scalar` | 元素级比较（`cmp ∈ {<,<=,>,>=,==,!=}`），结果是位掩码 `m`，每 lane 1 bit |
| `v ← select(then, else, m)` | 按掩码挑选：`m=1` 取 `then` 的 lane，`m=0` 取 `else` 的 lane |
| `v ← cast_to_int_floor(v)` | 浮点 → 整数（向下取整：`floor`） |
| `v ← cast_to_float(v)` | 整数 → 浮点 |
| `for each VL-chunk of dataCount` | 把 `dataCount` 个元素分成长度 `VL` 的块循环处理，末块用 `tailMask` 屏蔽多余 lane |

`VL` = 向量寄存器一次能容纳的 fp32 个数（平台相关；Ascend950 上由 `VECTOR_REG_WIDTH / 4` 决定）。

---

## 3. Kernel Compute 伪代码

### 3.1 Forward Compute（**核心 6 步流水**）

```pseudocode
function Compute_Forward(dataCount):
    # ---- 标量预处理（每次 Compute 调用一次）----
    negNudgedMin ← -nudgedMin                # scheme A 用 x + (-nudgedMin) 实现 x - nudgedMin
    roundBias    ← 0.5 - quantZero           # TF round: floor(scaled + (0.5 - quantZero))

    # 把 nudgedMin / nudgedMax 广播到向量寄存器（作为 select 的"另一通道"）
    vNMin ← broadcast(nudgedMin)
    vNMax ← broadcast(nudgedMax)

    for each VL-chunk of dataCount:
        tailMask ← mask covering valid lanes in this chunk

        # === Step 0: 载入 x ===
        vX ← load(xAddr + chunk_offset)

        # === Step 1: NaN 检测（必须在任何浮点运算之前）===
        nanMask ← (vX != vX)
        # 为什么用 x != x 检测 NaN？
        #   IEEE 754 规定 NaN 与任何值（含自己）比较都为 false，所以 x != x 仅在 NaN 时为 true。
        # 为什么必须在 clamp 与量化之前抓 mask？
        #   ① 后面 cast_to_int_floor 会把 NaN 静默转成整数 0，NaN 信息丢失。
        #   ② 加/乘可能把 signaling NaN 静默化为 quiet NaN（payload 改变），
        #      要保留原始 NaN bit pattern 必须从 vX 直接抓。

        # === Step 2: 双侧 clamp（保持 NaN 不被替换）===
        gtMask    ← (vX > nudgedMax)
        vClamped  ← select(vNMax, vX,       gtMask)        # x > nudgedMax → nudgedMax，否则 x
        ltMask    ← (vClamped < nudgedMin)
        vClamped  ← select(vNMin, vClamped, ltMask)        # 再做下界 clamp
        # 为什么用 > / < + select，不用 min/max 指令？
        #   硬件 min/max 在 NaN 输入时行为未定（不同实现可能返回 NaN 或非 NaN 操作数）。
        #   用 > / < 比较则 NaN 永远返回 false，select 走 else 分支保留原值 (vX)，
        #   等价于 TF 的 cwiseMin/cwiseMax 在 NaN 时透传输入。

        # === Step 3: scheme A 输入路径（先平移再乘）===
        vShifted ← vClamped + negNudgedMin                  # shifted = clamped - nudgedMin
        vScaled  ← vShifted * scaleInv                      # scaled  = shifted * scaleInv
        # 为什么 scheme A 优于 scheme B？
        #   scheme B 是 scaled = clamped*scaleInv + (-nudgedMin*scaleInv)，
        #   两个乘法先各自舍入再相加（双舍入），在 x = nudgedMin 等半步边界
        #   会比单舍入多 1 个量化步偏差。
        #   TF Eigen 用的就是单舍入的 (clamped - nudged_min) * inv_scale，必须照搬。

        # === Step 4: TF 风格 round = floor(scaled - quantZero + 0.5)，融合到一次 floor ===
        vBiased  ← vScaled + roundBias                      # biased = scaled + (0.5 - quantZero)
        vInt     ← cast_to_int_floor(vBiased)               # floor 取整 → 整数
        vQOffset ← cast_to_float(vInt)                      # 回到 fp32 域
        # 为什么不直接用硬件 round-half-away？
        #   TF 的 round 写法是 floor(.+0.5)，即 round-half-up（toward +∞）。
        #   而 round-half-away 是远离 0。
        #   两者在负半步边界 scaled = quantZero - 0.5 时分别给出 quantZero-1 和 quantZero，
        #   差 1 个量化步。复现 TF 必须用 floor + 偏置，不能用硬件 round-half-away。
        # 为什么 fp32 → int → fp32 而不是直接浮点 floor？
        #   ① 大多数平台上整数 cast 比浮点 floor 行为更稳定可控（明确的舍入模式）；
        #   ② 中间用整数表示 q_offset 自然是整数，下一步直接乘 scale 不会有累积误差；
        #   ③ q_offset 范围 = [quantMin - quantZero, quantMax - quantZero]，
        #      最大 num_bits=16 时仍远在 int32 量级内（不会溢出）。

        # === Step 5: 紧凑反量化 y = q_offset * scale ===
        vY ← vQOffset * scale
        # 为什么不写 y = q * scale + nudgedMin（看起来更直观）？
        #   等价表达，但 q*scale + nudgedMin 是"大数 + 大数"加法，
        #   在 |y| 接近 max(|min|,|max|) 处会有 1 ULP 抖动。
        #   q_offset * scale 单舍入直接得到 (q - quantZero) * scale，结果更干净。
        #   TF 的写法就是 q_offset * nudged_scale，照搬。

        # === Step 6: NaN 透传（恢复原始 bit pattern）===
        vY ← select(vX, vY, nanMask)                        # nanMask=1 → vX，否则 vY
        # 为什么从 vX 而不是某个 NaN 常量？
        #   保留输入 NaN 的 payload（IEEE 754 允许的 23 位载荷），更符合 TF 语义，
        #   ttk binary 比对要求 NaN 位 bit 模式可不同但必须仍是 NaN，
        #   从 vX 透传是最直接的方式。

        # === Step 7: 存出 ===
        store(outAddr + chunk_offset, vY, tailMask)
```

#### Forward 完备性表（含 NaN/Inf 边界）

| 输入 x | nanMask | 比较结果 | clamp 输出 | 最终 y | 与 TF 一致 |
|--------|---------|---------|-----------|--------|-----------|
| 范围内有限值 | 0 | 都 false | x | 量化值 | ✓ |
| x > nudgedMax | 0 | gt=true | nudgedMax | 量化值（饱和到正端）| ✓ |
| x < nudgedMin | 0 | lt=true | nudgedMin | 量化值（饱和到负端）| ✓ |
| +Inf | 0 | gt=true | nudgedMax | 量化值（正饱和）| ✓ |
| -Inf | 0 | lt=true | nudgedMin | 量化值（负饱和）| ✓ |
| NaN | 1 | 全 false | NaN（未替换）| **vX 的 NaN** | ✓ |

### 3.2 Gradient Compute（**乘法形式，IEEE 754 自然传播 NaN**）

```pseudocode
function Compute_Gradient(dataCount):
    # 预先广播 0.0 / 1.0 到向量寄存器，作为 select 的两个通道
    vZero ← broadcast(0.0)
    vOne  ← broadcast(1.0)

    for each VL-chunk of dataCount:
        tailMask ← mask covering valid lanes in this chunk

        # === Step 0: 载入 grad 与 x ===
        vG ← load(gradAddr + chunk_offset)
        vX ← load(xAddr    + chunk_offset)

        # === Step 1: 构造 0/1 浮点 mask = (nudgedMin <= x <= nudgedMax) ? 1.0 : 0.0 ===
        geMask ← (vX >= nudgedMin)
        vMask  ← select(vOne,  vZero, geMask)              # 第一步：GE 通过得 1.0
        leMask ← (vX <= nudgedMax)
        vMask  ← select(vMask, vZero, leMask)              # 第二步：与 LE 取交（不通过则 0）
        # 为什么用浮点 0/1 而不是位掩码？
        #   下一步要做"乘法门控"，浮点 0/1 直接参与乘法即可，避免 mask → fp32 的额外转换。
        # 为什么 NaN x 自然得 mask=0？
        #   IEEE 754: NaN 与任何值的 >= / <= 比较都返回 false，所以 NaN 输入自然走 0 通道。

        # === Step 2: 乘法门控 y = gradients * mask ===
        vOut ← vG * vMask
        # 为什么用乘法而不是 select(grad, 0, gateMask)？
        #   IEEE 754: NaN * 0 = NaN, NaN * 1 = NaN，乘法天然传播 NaN。
        #   而 select 在 mask=0 时直接取 0 通道，会把 NaN grad 屏蔽掉。
        #   TF 的写法就是 backprops = gradients * between_nudged_min_max，必须照搬。

        # === Step 3: 直接存出（不再做 NaN 透传，乘法已经处理所有 NaN 场景）===
        store(outAddr + chunk_offset, vOut, tailMask)
```

#### Gradient 完备性表（含 NaN 边界）

| x | grad | mask = (x∈[nMin,nMax]) | y = grad × mask | 与 TF 一致 |
|---|------|----------------------|----------------|-----------|
| 范围内有限值 | 有限 | 1 | grad | ✓ |
| 范围内有限值 | NaN | 1 | NaN | ✓ |
| 越界有限值 | 有限 | 0 | 0 | ✓ |
| 越界有限值 | **NaN** | 0 | **NaN × 0 = NaN** | ✓ |
| NaN | 有限 | 0 | **grad × 0 = 0** | ✓ |
| NaN | NaN | 0 | NaN × 0 = NaN | ✓ |

**关键差异（与 forward 对比）**：
- forward 在 NaN x 时输出 **NaN（透传 x）**，gradient 在 NaN x 时输出 **0 或 NaN（取决于 grad 是否 NaN）**。
- 所以**绝对不能**把 forward 的"末尾从 vX 透传 NaN"套到 gradient 上，会让"NaN x + 有限 grad"错误输出 NaN。

---

## 4. 工程关键决策小结

| 决策 | 选择 | 替代方案 | 为什么不选替代 |
|------|------|---------|---------------|
| **scaleInv 来源** | `(qmax - qmin) / (max - min)` re-divide（host 预算） | `1 / scale` 倒数 | 两者 fp32 bit 可能差 1 ULP，scheme A 下放大成 1 个量化步偏差 |
| **量化输入路径** | scheme A: `(clamped - nudgedMin) * scaleInv` | scheme B: `clamped * scaleInv + (-nudgedMin * scaleInv)` | scheme B 双舍入在 x=nudgedMin 半步边界差 1 个量化步 |
| **整数 round** | `floor(scaled - quantZero + 0.5)`（用 `roundBias` 融合）| 硬件 round-half-away + 减 quantZero | TF 用的是 round-half-up，在负半步边界与 round-half-away 差 1 个量化步 |
| **反量化** | `q_offset * scale` | `q * scale + nudgedMin` | 后者大数加法在 \|y\|≈max(\|min\|,\|max\|) 处 1 ULP 抖动 |
| **forward NaN 处理** | 预先 `x != x` 抓 mask，末尾 `select(vX, vY, nanMask)` | 不处理 | 浮点→整数 cast 把 NaN 静默成 0；不显式恢复则 NaN 位置输出 0.0，与 TF 失配 |
| **gradient 门控** | `grad * mask01`（乘法） | `select(grad, 0, gateMask)` | select 在 mask=0 时丢弃 NaN grad；TF 用乘法形式利用 NaN×0=NaN 传播 |
| **clamp 实现** | `>/< + select` | `min / max` 指令 | min/max 对 NaN 输入行为未定，可能丢失 NaN |
| **host `zeroPointFromMin`** | `qMin - fMin / scale` （除法） | `qMin - fMin * scaleInv` （乘法） | scaleInv 与 1/scale 差 1 ULP，乘法路径会在半步边界翻转（参见 H2） |
| **host `nudgedZeroPoint` 取整** | `std::round`（round-half-away） | `floor(. + 0.5)`（round-half-up） | 负半步边界两者差 1（参见 H3） |
| **host `nudgedZeroPoint` clip** | `<= qMin` / `>= qMax`（闭区间） | `< qMin` / `> qMax`（开区间） | zero-point 恰落边界时偏差（参见 H4） |
| **host `quantZero`** | `floor(-nudgedMin * scaleInv + 0.5)` | 直接复用 `nudgedZeroPoint` | narrow_range=true 严格差 1；narrow_range=false 也可能 1 ULP 翻转（参见 H5） |

---

## 5. 自检清单

复现实现完成后，逐条验证：

1. **kernel round 公式必须是 `floor(scaled + roundBias)`**，`roundBias = 0.5 - quantZero`。
   - 验证：在 `scaled = quantZero - 0.5` 处单步算，应得到 `q_offset = quantZero - 1`（不是 `quantZero`）。

2. **scheme A：先做 `shifted = clamped - nudgedMin`，再做 `scaled = shifted * scaleInv`**，不能合并成 `clamped*scaleInv + (-nudgedMin)*scaleInv`。
   - 验证：输入 `x = nudgedMin`，输出 `q_offset` 应等于 `0`（不是 `-1`）。

3. **反量化是 `y = q_offset * scale`**，不是 `y = q * scale + nudgedMin`。
   - 验证：输入 `x = max`，输出 `y` bit pattern 与 TF 完全一致。

4. **forward 必须有"`x != x` 抓 mask + 末尾从 vX 透传"**。
   - 验证：输入纯 NaN 张量，输出应仍为 NaN（bit pattern 不必同，但必须是 NaN）；若全是 0.0 则 NaN 处理缺失。

5. **gradient 必须用 `grad * mask01` 乘法门控**，不能用 select。
   - 验证：构造 `x = +1000, grad = NaN`（x 越界，grad 是 NaN），输出应为 NaN；若为 0 则用了 select。

6. **clamp 用 `>/< + select`**，不用 min/max。
   - 验证：输入 `x = NaN`，clamp 后值应仍为 NaN；若被替换为 nudgedMin 或 nudgedMax 则用错了 min/max。

7. **host `quantZero` 必须基于 `nudgedMin` 重算**，不能直接复用 `nudgedZeroPoint`。
   - 验证：`min=-2, max=2, num_bits=4, narrow_range=true`，输入 `x=0`，输出应等于 TF 参考；若整张图恒偏 1 个量化步（BIN_GOLD ≈ 87.5%），说明 quantZero 用了 nudgedZeroPoint。

8. **host `zeroPointFromMin` 用除法 `qMin - fMin / scale`，不用乘法**。
   - 验证：`min=-2, max=2, num_bits=4, narrow_range=true`，乘法写法会触发 scaleInv 与 1/scale 的 1 ULP 差并跨半步翻转。

9. **host `nudgedZeroPoint` 取整用 `std::round`**（round-half-away），不用 `floor(. + 0.5)`（round-half-up）。
   - 验证：构造 `zeroPointFromMin = -0.5`，`std::round` 得 -1，`floor(.+0.5)` 得 0，二者差 1 个量化步。

10. **host `nudgedZeroPoint` clip 用闭区间 `<= qMin` / `>= qMax`**。
    - 验证：`min=0, max=6`（zero-point 恰落 qMin 边界），开区间会进入 round 分支而非夹紧，部分 case 偏 1 步。

11. **gradient ±0 符号位保留（Ascend `Mul` 不保留负零，需位运算回灌符号位）**。

    **现象**：Ascend `Mul` 在 `(-0) × (+0)` 时输出 `+0`，丢失 IEEE 754 规定的负号位。`ops-nn_qy` 参考实现也存在同样行为。
    **触发**：gradient 算子，`grad = -0` 且 `x` 越界（`mask = +0`）。
    **整改方案**：在 §3.2 `vOut = vG * vMask` 之后，追加一次"grad 符号位 OR 回灌"，强制 `vOut` 与 `vG` 共享符号位 bit。

    **Compute_Gradient 修订步骤**：

    ```pseudocode
    # === Step 2: 乘法门控（同原 §3.2，数值结果正确，但 ±0 符号位可能丢失）===
    vOut ← vG * vMask

    # === Step 2.5: 按 fp32 bit-pattern 注入 grad 符号位 ===
    vSignG ← bitwise_and(vG,   0x80000000)   # 提取 grad 的符号位（fp32 视为 uint32）
    vOut   ← bitwise_or (vOut, vSignG)       # 把符号位回灌到 vOut
    ```

    **正确性矩阵**：

    | grad | x 是否在范围 | Mul 结果 | signG | OR 后 vOut | 期望（TF）| 一致 |
    |------|-------------|---------|-------|-----------|----------|------|
    | `+0` | 在范围 (mask=1) | `+0` | `0x00000000` | `+0` | `+0` | ✓ |
    | `-0` | 在范围 (mask=1) | `-0`（Mul 对 `-0×1` 通常保留）| `0x80000000` | `-0` | `-0` | ✓ |
    | `+0` | 越界 (mask=+0) | `+0` | `0x00000000` | `+0` | `+0` | ✓ |
    | **`-0`** | **越界 (mask=+0)** | **`+0`（硬件丢符号）** | **`0x80000000`** | **`-0`（修复）** | **`-0`** | **✓** |
    | `-1.5` | 越界 (mask=+0) | `-0`（普通×0）| `0x80000000` | `-0` | `-0` | ✓ |
    | `+1.5` | 在范围 (mask=1) | `+1.5` | `0x00000000` | `+1.5` | `+1.5` | ✓ |
    | NaN | 任意 | NaN（quiet）| `signbit(NaN)` | NaN（仍是 NaN，符号位不影响 NaN 性）| NaN | ✓ |

    **Ascend C 实现要点**：
    - 通过 `LocalTensor::ReinterpretCast<uint32_t>()` 把 fp32 张量重解释为 uint32 视图（不拷贝）。
    - 用 `And(vSignG_u32, vG_u32, 0x80000000U, calCount)` + `Or(vY_u32, vY_u32, vSignG_u32, calCount)` 完成位运算。
    - 需要额外申请一份与 `vY` 同长度的 uint32/fp32 临时 buffer 存 `vSignG`；UB 预算评估在 tiling 阶段完成（每元素 +4 字节）。
    - MicroAPI 路径：用 `RegTensor<uint32_t>` 接收 reinterpret 后的寄存器，调用 `And<uint32_t>` / `Or<uint32_t>` 即可；mask 与原 Mul 共用。

    **验证**：构造 `grad = -0.0, x = +1000.0`（x 越界），输出应为 `-0.0`（`np.signbit(y) == True`）；不修复时输出 `+0.0`。

---

## 6. 单算子最小测试参数（用于回归）

| 用例 | min | max | num_bits | narrow_range | 验证目的 |
|------|-----|-----|---------|--------------|---------|
| g173 | -6.0 | 6.0 | 8 | false | 标准 8-bit 量化，验证整除参数路径 |
| g097 | -2.0 | 2.0 | 4 | true | 非整除参数（`(max-min)` 不是 `(qmax-qmin)` 整除倍数），验证 re-divide 必要性 |
| nb=2 | -1.0 | 3.0 | 2 | false | 极少量化级数（4 级），验证小 num_bits 路径 |
| nb=16 | -100 | 100 | 16 | false | 大量化域，验证 int32 不溢出 |
| nan-in | -6 | 6 | 8 | false | 输入含 NaN，验证 NaN 透传/门控 |
| inf-in | -6 | 6 | 8 | false | 输入含 ±Inf，验证饱和到 nudgedMin/Max |
| half-step | 各种 | 各种 | 各种 | 各种 | 输入 = `nudgedMin + k*scale + 0.5*scale`，验证 round 边界 |

容差：ttk binary 比对，BIN_GOLD ≥ 100% 视为通过。
