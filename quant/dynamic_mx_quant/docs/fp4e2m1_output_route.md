# FP4_E2M1 输出完整路线

> 算子：`quant/dynamic_mx_quant`（Ascend 950 / arch35）
> 主题：输出 `y = FP4_E2M1` 时的端到端完整路线 —— 输入 → 求 max → 算 scale → cast FP4 → 输出
> 日期：2026-06-22

---

## 1. 概述

当 `dst_type = FP4_E2M1`（40）时,算子把 FP16/BF16 输入 `x` 量化为 FP4_E2M1 输出 `y`,同时输出 per-block 缩放因子 `mxscale`(E8M0)。

| 张量 | 类型 | 角色 |
|:---|:---|:---|
| x(输入) | FP16 / BF16 | 待量化数据 |
| y(输出) | **FP4_E2M1** | 量化结果(shape 同 x) |
| mxscale(输出) | E8M0 | per-block 缩放因子(2 的幂) |

**约束**:x 最后一维必须为偶数(FP4 半字节 packed);blocksize 为 32 倍数。

## 2. FP4_E2M1 格式

- **编码**:1 符号 + 2 指数 + 1 尾数
- **bias** = 1,**emax** = 2
- **码点**(非负):`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`(负侧对称)
- **最大正则数** = `1.5 × 2² = 6` → `emax_D = 2`
- **存储**:2 个 FP4 元素 packed 成 1 字节(`fp4x2_e2m1_t`)

## 3. 数学(量化与反量化)

**量化**(正向):

$$
\text{shared\_exp} = f(\max|x|, \text{scale\_alg}, \text{dst\_type\_max}) \quad // 见 §6
$$

$$
\text{scale} = 2^{\text{shared\_exp}} \;(\text{存为 E8M0}), \quad y_i = \text{cast\_fp4}(x_i / \text{scale})
$$

**反量化**(下游):

$$
x_i \approx y_i \times \text{scale} = y_i \times 2^{\text{shared\_exp}}
$$

## 4. 端到端数据流

```
x (FP16/BF16, GM)
   │
   ├─① 求 max|x| ─────────────────► maxExp/amax(UB)        [ComputeMaxExp*]
   │
   ├─② 算 shared_exp ──────────────► E8M0 scale + recipScale [ComputeScale*]
   │     shared_exp = floor/ceil(log2 max − emax_D)
   │
   ├─③ 归一化 + cast FP4 ──────────► y (FP4)                 [ComputeDataOptimize]
   │     y = cast_fp4(x × recipScale)
   │
   └─④ 输出 ──────────────────────► GM: y(FP4 packed) + mxscale(E8M0)
```

核心三阶段:**求 max → 算 scale → cast FP4**。

## 5. 阶段 ①:求 max|x|

按 scale_alg 选 3 个 max 函数之一(产出格式不同):

| scale_alg | 函数 | 产出格式 | 实现 |
|:---|:---|:---|:---|
| 0(OCP) | `ComputeMaxExp` | **指数域**(尾数清零,`(emax_x+127)<<7`) | `And(0x7f80)` + ReduceMax |
| 1(cuBLAS) | `ComputeMaxExpcuBLAS` | **amax 数值**(BF16 绝对值,含尾数) | `And(0x7fff)` + ReduceMax |
| 2(DDR) | `ComputeMaxExpDynamicDtypeRange` | **含尾数的 \|x\|**(BF16 绝对值) | `And(0x7fff)` + ReduceMax |

> OCP 只要指数(floor 用),cuBLAS/DDR 要数值(浮点除/位进位用)。三者都用 `ReduceMaxWithDataBlock` 做 per-block(32 元素)归约,产物 `elementAfterReduce_=8` 个/循环。

## 6. 阶段 ②:算 scale(5 条子路线)

详见 [`scale_alg_technical_routes.md`](./scale_alg_technical_routes.md)。FP4_E2M1(emax_D=2)下的 5 条:

| scale_alg | dst_type_max | 路线 | scale 公式 | 取整 | 实现 | 函数 |
|:---:|:---:|:---|:---|:---:|:---|:---|
| 0 | — | OCP | `2^(floor(log2 max)−2)` | floor | BF16 指数域 | `ComputeScale` |
| 1 | — | cuBLAS | `2^ceil(log2(amax/6))` | ceil | FP32 浮点 | `ComputeScalecuBLASFP4` |
| 2 | 0/6 | DDR 位运算 | `2^ceil(log2(max/6))` | ceil | addValueBit `0x3f` | `ComputeScaleDynamicDtypeRange` |
| 2 | 7 | DDR 位运算 | `2^ceil(log2(max/7))` | ceil | addValueBit `0x1f` | 同上 |
| 2 | 8~12 | DDR 浮点 | `2^ceil(log2(max/D))` | ceil | FP32 `amax×(1/D)` | `ComputeScalecuBLASFP4` |
| 2 | **4** | **4/6 自适应** | per-block 选 D=4 或 D=6 的 ceil scale | ceil | 位运算×2 + var | `ComputeScaleDdr46`×2 + `ComputeVarForCand46` + `CompareSelect46` |

所有路线产出:**E8M0 scale**(per-block 1 字节)+ **recipScale**(BF16,`1/scale = 2^(−shared_exp)`)。

**关键位运算技巧**(贯穿):
- `recipScale = 1/scale` → `Sub(scaleBias, sharedExp)` 指数取反(免除法)
- cuBLAS `amax/D` → `Mul(amax, 1/D)` 乘倒数(免除法)
- DDR `ceil(log2(max/D))` → `Add(maxExp, addValueBit)` 尾数进位(免 log+ceil)

### 6.1 数学等价证明(ceil 路线)

证明 **cuBLAS / DDR 位运算 / DDR 浮点** 三者算出相同 scale(均 = `2^ceil(log2(max/D))`)。

**设定**:`max` 与 `D` 的 BF16 归一化分解
- `max = 1.m_max × 2^e_max`(m_max = 尾数域值 ∈ [0,127],e_max = 无偏指数)
- `D = 1.m_D × 2^e_D`,`e_D = floor(log2 D) = emax_D`
- `addValueBit = 0x7F − m_D`(由 `0x7F − mant(D)` 推导)

**cuBLAS 推导**(FP32 浮点):令 `r = 1.m_max / 1.m_D ∈ [0.5, 2)`
```
S = max/D = r × 2^(e_max − e_D)
floor(log2 S) = e_max − e_D + floor(log2 r)
```
- `m_max > m_D` ⟹ r∈(1,2) ⟹ floor(log2 r)=0 ⟹ S 尾数>0 ⟹ ceil = **e_max−e_D+1**
- `m_max = m_D` ⟹ r=1 ⟹ S=2^(e_max−e_D) ⟹ 尾数=0 ⟹ 不进位 ⟹ **e_max−e_D**
- `m_max < m_D` ⟹ r∈(0.5,1) ⟹ floor(log2 r)=−1 ⟹ floor(log2 S)=e_max−e_D−1 ⟹ 尾数>0 ⟹ ceil = **e_max−e_D**

汇总:`shared_exp_cuBLAS = e_max − e_D + (1 if m_max > m_D else 0)`

**DDR 位运算推导**(`addValueBit` 进位,边界 `0x80` 的来源):

BF16 位布局(决定 `0x80` 边界):
```
bit:   15       14 .... 7       6 .... 0
      符号       指数域(8位)       尾数域(7位)
                 ↑                   ↑
               bit7 ←—— 边界 ——→ bit6
```
尾数域 7 位 `[0, 0x7F]`;`0x80 = bit7` = 尾数域上界+1 = **指数域最低位**。尾数加法 `≥ 0x80` → bit7 置位 → 进位到指数(二进制自然进位,代码靠 `Add` 硬件进位 + `And 0x7f80` 提指数域,不显式比较)。

```
carry = 1 ⟺ m_max_bits + addValueBit ≥ 0x80
      ⟺ m_max_bits + (0x7F − m_D_bits) ≥ 0x80
      ⟺ m_max_bits > m_D_bits  ⟺  m_max > m_D
shared_exp_DDR = e_max + carry − e_D = e_max − e_D + (1 if m_max > m_D else 0)
```

> addValueBit 完整推导(为什么 `0x7F − mant(D)`、各 D 值确认、数值验证)见 [`scale_alg_technical_routes.md` §4.3](./scale_alg_technical_routes.md)。

**结论**:`shared_exp_cuBLAS = shared_exp_DDR` ∎ —— 二者都 = `ceil(log2(max/D))`,仅实现不同(FP32 浮点 `Mul+>>23+1` vs BF16 位运算 `Add+And`)。**DDR 浮点(D∈8~12)** 与 cuBLAS 同实现,亦等价。

**OCP floor 的差异**:
```
shared_exp_OCP = floor(log2 max) − emax_D = e_max − e_D  （不进位）
               = ceil − (1 if m_max > m_D)
```
即当 `m_max > m_D` 时,OCP 比 ceil 少 1 → scale 小一倍 → `max/scale` 大一倍 → **可能饱和**。这是 floor vs ceil 饱和差异的数学根源。

**4/6 自适应(D=4)**:两候选 `scale_4`、`scale_6` 均用 `ComputeScaleDdr46`(ceil 位运算),分别代入 D=4、D=6,各等价于对应 cuBLAS ceil;var 选优在两个 ceil scale 间进行(非退化,见 `scale_alg_technical_routes.md` §7.4)。

**数值验证**(FP4_E2M1,emax_D=2,D=6 → e_D=2,m_D=0x40):

| max | 分解 | m_max | m_max>m_D? | ceil shared_exp | OPC shared_exp | 差 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 5 | 1.25×2² (e=2) | 0x20 | 否 | 0 | 0 | 0 |
| 7 | 1.75×2² (e=2) | 0x60 | **是** | **1** | 0 | **1** |
| 10 | 1.25×2³ (e=3) | 0x20 | 否 | 1 | 1 | 0 |
| 12 | 1.5×2³ (e=3) | 0x40 | 否 | 1 | 1 | 0 |
| 13 | 1.625×2³ (e=3) | 0x50 | **是** | **2** | 1 | **1** |

校验:max=7,`ceil(log2(7/6))=ceil(0.22)=1` ✓,`OCP floor(log2 7)−2=0` ✓ —— 差 1 导致 ceil scale=2(7/2=3.5 不饱和)、OCP scale=1(7/1=7 饱和到 6)。这正是 §10.4 的"floor 饱和 vs ceil 不饱和"的数学体现。

## 7. 阶段 ③:cast 到 FP4_E2M1(`ComputeDataOptimize` + `ComputeFP4FromHalf`)

### 7.1 归一化

```cpp
// ComputeDataOptimize (:1074-1092)
Reg::Cast<float, T>(vxf, vx, ...);                    // x → FP32
Reg::Cast<float, bfloat16_t>(recipF, recip, ...);     // recipScale BF16 → FP32
Reg::Mul(y, vxf, recipF, ...);                        // y = x × recipScale = x/scale
```

### 7.2 `ComputeFP4FromHalf` — float→FP4_E2M1 完整转换(`:1261`)

**目标**:把归一化值 y(FP32)量化到 FP4_E2M1 码点 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`(符号单独处理,先看 |y|)。

**核心思想**:FP4_E2M1 每个指数区间只有两档 `1.0` 和 `1.5`(×2^e)。把 y 乘 `2^(-(e−1))` 移到 `[2,4)` 区间(尾数舍入位对齐到整数),`Truncate` 取整即选 `{2,3}`,再乘回 `2^(e−1)` 恢复 —— 用一次"移位+整数截断"代替逐码点比较。

**完整步骤**(对应代码 `:1278-1294`):

```cpp
// 输入 Reg = y (FP32,已归一化 = x/scale)

// ── 步骤 1:提取并 clamp 指数 ──
Reg::And(exp0, Reg, MAX_EXP_FOR_FP32/*0x7F800000*/, ...);  // ① 提 FP32 指数域
Reg::ShiftRights(exp0, exp0, 23, ...);                      // ② >>23 得 biased 指数
Reg::Adds(exp0, exp0, FP32_BIAS_NEG/*−127*/, ...);          // ③ 得无偏指数 e
Reg::Maxs(exp0, exp0, 0, ...);                              // ④ max(e,0):极小/subnormal clamp
Reg::Adds(exp0, exp0, NEG_ONE/*−1*/, ...);                  // ⑤ exp0 = max(e,0)−1

// ── 步骤 2:构造 2^(−(e−1)),把 y 移到 [2,4) 整数域 ──
Reg::Muls(exp1, exp0, −1, ...);                             // ⑥ −(e−1)
Reg::Adds(exp1, exp1, 127, ...); Reg::ShiftLefts(exp1, exp1, 23, ...);  // ⑦ 构造 2^(−(e−1)) 的 FP32
Reg::Mul(Reg, Reg, exp1, ...);                              // ⑧ y' = y × 2^(−(e−1)) ∈ [2,4)

// ── 步骤 3:Truncate 取整 = 选 FP4 码点(2 或 3),再恢复指数 ──
Reg::Adds(exp0, exp0, 127, ...); Reg::ShiftLefts(exp0, exp0, 23, ...);  // ⑨ 构造 2^(e−1)(恢复用)
Reg::CompareScalar(LT, specialMask, Reg, 0, ...);           // ⑩ 记录负数(符号)
Reg::Truncate<float, roundMode>(Reg, Reg, ...);             // ⑪ 截断 y' → {2,3}
Reg::Mul(Reg, Reg, exp0, ...);                              // ⑫ ×2^(e−1) 恢复 → FP4 值

// ── 步骤 4:符号与 −0 处理 ──
Reg::CompareScalar(EQ, zeroMask, Reg, 0, ...);              // 结果是否为 0
Reg::MaskAnd(zeroMask, specialMask, zeroMask, ...);         // 负数且结果 0 → −0
Reg::MaskOr(zeroMask, negInfMask, zeroMask, ...);           // 或输入是 −0
Reg::Select((int32_t&)Reg, NEG_ZERO/*0x80000000*/, Reg, zeroMask);  // 置 −0
```

**为什么"移位到 [2,4) + Truncate"能选对码点**:

FP4_E2M1 在指数 e 的两档是 `1.0×2^e` 和 `1.5×2^e`。把 y 乘 `2^(-(e−1))`:
- `y = 1.0×2^e` → `y' = 1.0×2^e × 2^(-(e−1)) = 2`
- `y = 1.5×2^e` → `y' = 1.5×2 = 3`
- `y` 介于两者 → `y' ∈ [2,4)`,`Truncate` 取整选最近的 `{2,3}`

再乘回 `2^(e−1)` 恢复(下面详证)。

#### ⑫ 恢复的数学举证(为什么 `×2^(e−1)` 能还原 FP4 值)

**① 对称性 —— ⑧ 与 ⑫ 互逆**

```
⑧  y' = y × 2^(−(e−1))    // 移出去(÷2^(e−1))
⑫  result = T × 2^(e−1)    // 移回来(×2^(e−1))
```

⑫ 是 ⑧ 的逆运算:移位量相同(`e−1`)、方向相反 —— 故能把量化后的 y'(=T)还原到 y 原尺度。

**② 代数 —— `{2,3,4} × 2^(e−1)` 恰好是 FP4 码点**

设 `y = 1.m × 2^e`,步骤 ⑧ 得 `y' = 2(1+m) ∈ [2,4)`,⑪ `T = Truncate(y') ∈ {2,3,4}`。代入 ⑫:

| T | result = T × 2^(e−1) | 化简 | FP4 码点 |
|:---:|:---|:---|:---|
| 2 | `2 × 2^(e−1)` | `2^e` | `1.0 × 2^e` |
| 3 | `3 × 2^(e−1)` | `1.5 × 2^e` | `1.5 × 2^e` |
| 4 | `4 × 2^(e−1)` | `2^(e+1)` | `1.0 × 2^(e+1)`(进位下一指数) |

即 `{2,3,4} × 2^(e−1) = {2^e, 1.5·2^e, 2^(e+1)}` —— **正是 FP4 在指数 e 的全部码点**(含进位档)。

**③ 数值恢复举证**(各指数,rint)

| y | e | T | result = T×2^(e−1) | FP4 码点 | 对? |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 4.0 | 2 | 2 | 2×2¹ = **4.0** | 4.0 | ✓ |
| 6.0 | 2 | 3 | 3×2¹ = **6.0** | 6.0 | ✓ |
| 3.5 | 1 | 4 | 4×2⁰ = **4.0** | 4.0(进位 e=2) | ✓ |
| 1.5 | 0 | 3 | 3×2⁻¹ = **1.5** | 1.5 | ✓ |
| 1.75 | 0 | 4 | 4×2⁻¹ = **2.0** | 2.0(进位 e=1) | ✓ |

每行 result 精确落在 FP4 码点(含进位:3.5→4、1.75→2)。

**④ 为什么移位量是 `e−1`(不是 e)**

- 用 `e`:`y' = y×2^(−e) = 1.m ∈ [1,2)`,Truncate 只得 `{1}` —— 无法区分 1.0/1.5,**信息丢失**
- 用 `e−1`:`y' = 2(1+m) ∈ [2,4)`,Truncate 得 `{2,3,4}` —— 三档可区分(1.0 / 1.5 / 进位)

`2^(e−1)` 是让 FP4 的"1.0 vs 1.5 vs 进位"三档映射到整数 `{2,3,4}` 的**正确放大倍数**;⑫ 乘回同样的 `2^(e−1)` 即精确还原。

> **本质**:`ComputeFP4FromHalf` 把"浮点量化到 FP4 码点"转化为"移位到 [2,4) 整数域 → Truncate 选 {2,3,4} → 移回原尺度"。⑫ 能恢复,是因为 FP4 码点集 `{1.0, 1.5}×2^e` 在 `2^(e−1)` 尺度上**恰好是整数 `{2,3}`**(加进位 `{4}`),乘回 `2^(e−1)` 自然回到码点 —— **用整数截断代替浮点码点搜索**。

#### 指数与尾数的位级处理(FP32 `1+8+23` → FP4 `1+2+1`)

**指数(8 位 → 2 位)**:
- 提取:步骤 ①-③ 提 FP32 指数域 → `>>23` → `−127` 得无偏指数 e
- **下界 clamp**:步骤 ④ `max(e, 0)` —— subnormal/极小值(e<0)归 0,落入 FP4 的 `exp=00` 区(zero/subnormal,值 0 或 0.5)
- **上界**:不显式 clamp,由**归一化前提保证**(ceil scale 使 `y=x/scale ≤ D` ⟹ `e ≤ emax=2`)。若 y 意外 >6(如 OCP floor 饱和),由硬件 cast 的 `SatMode` 或上游保证 —— `ComputeFP4FromHalf` 本身不饱和
- FP4 指数 = `clamp(e, 0)`,通过步骤 ⑫ `×2^(e−1)` 隐式恢复

**尾数(23 位 → 1 位)**:
- FP32 尾数 M(23 位,∈[0,1))要舍入到 FP4 的 1 位(代表 0 或 0.5)
- 步骤 ⑧ 移位 `y' = 2×(1+M) = 2+2M` 把 M 放大到 `[2,4)` 整数域
- 步骤 ⑪ `Truncate(y')` 按 round_mode 舍入到 `{2,3,4}`:

| FP32 尾数 M | y'=2+2M | Truncate(rint) | FP4 尾数位 | 量化结果 |
|:---:|:---:|:---:|:---:|:---|
| [0, 0.25) | [2, 2.5) | 2 | 0 | `1.0×2^e` |
| [0.25, 0.75) | [2.5, 3.5) | 3 | 1 | `1.5×2^e` |
| [0.75, 1) | [3.5, 4) | 4 | 0(进位 e+1) | `1.0×2^(e+1)` |

- 即 **FP4 尾数 = round(2M) 的最低位**(把 M 舍入到 0.5 精度);边界 M=0.25/0.75 由 round_mode 决定(rint 选偶、round 远离 0、floor 向下)

**整体对应(FP32 e,M → FP4_E2M1 编码)**:

| FP32 指数 e | FP32 尾数 M | FP4 (exp,mant) | FP4 值 |
|:---:|:---:|:---:|:---:|
| e<0 → clamp 0,y 极小 | — | (00, 0) | **0** |
| e<0 → clamp 0,M 较大 | — | (00, 1) | **0.5**(subnormal) |
| 0 | [0, 0.25) | (01, 0) | 1.0 |
| 0 | [0.25, 0.75) | (01, 1) | 1.5 |
| 1 | [0, 0.25) | (10, 0) | 2.0 |
| 1 | [0.25, 0.75) | (10, 1) | 3.0 |
| 2 | [0, 0.25) | (11, 0) | 4.0 |
| 2 | [0.25, 0.75) | (11, 1) | 6.0 |

> M∈[0.75,1) 时 Truncate 到 4 → 进位到下一指数(e+1, mant=0),如 `e=1, M=0.8` → `y'=3.6 → 4 → 1.0×2^2 = 4`。FP4_E2M1 的 `exp=00` 是 subnormal(`0.mant×2^0`,即 0 或 0.5),`exp=01~11` 是 normal(`1.mant×2^(exp−1)`,bias=1)。

**数值例(覆盖全部 FP4 码点,rint 舍入)**:

| y(归一化) | 原始 e | exp0=clamp(e,0)−1 | y'=y×2^(−exp0) | Truncate(rint) | ×2^exp0 恢复 | FP4 码点 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.5 | −1 | −1 | 0.5×2 = **1.0** | 1 | 1×0.5 = **0.5** | 0.5 |
| 1.0 | 0 | −1 | 1.0×2 = **2.0** | 2 | 2×0.5 = **1.0** | 1 |
| 1.5 | 0 | −1 | 1.5×2 = **3.0** | 3 | 3×0.5 = **1.5** | 1.5 |
| 2.0 | 1 | 0 | 2.0×1 = **2.0** | 2 | 2×1 = **2.0** | 2 |
| 3.0 | 1 | 0 | 3.0×1 = **3.0** | 3 | 3×1 = **3.0** | 3 |
| 4.0 | 2 | 1 | 4.0×0.5 = **2.0** | 2 | 2×2 = **4.0** | 4 |
| 5.0 | 2 | 1 | 5.0×0.5 = **2.5** | 2(rint even) | 2×2 = **4.0** | 4 |
| 6.0 | 2 | 1 | 6.0×0.5 = **3.0** | 3 | 3×2 = **6.0** | 6 |

> 注:`y=0.5`(e=−1)被 ④ clamp 到 e=0(exp0=−1),y'=1.0 → 码点 0.5(正确)。`y=5.0`:y'=2.5,rint 选偶 → 2 → 码点 4;若 `round`(远离 0)则 y'→3 → 码点 6。

**round_mode 对 cast 的影响**(⑪ `Truncate<float, roundMode>`):

| round_mode | y'=2.5 的处理 | y=5.0 的 FP4 码点 |
|:---|:---|:---:|
| `rint`(CAST_RINT) | →2(偶) | 4 |
| `round`(CAST_ROUND) | →3(远离 0) | 6 |
| `floor`(CAST_FLOOR) | →2(向下) | 4 |

**符号与 −0**:⑩ `specialMask` 记录 `y<0`(负数);⑫ 恢复后若结果为 0 且原 y 为负 → 步骤 4 置 `−0`(`0x80000000`)。FP4 符号位在最终 `Pack` 时保留到输出。

**与硬件 cast 的关系**:`ComputeDataOptimize` 在 BF16 路径直接用 `Cast<U, bfloat16_t>`(硬件 cast 指令);FP16 路径先 `FP16Convert`+转 BF16 再 cast。`ComputeFP4FromHalf` 是 **FP32→FP4 的位运算实现**,用于需要 FP32 中间的场景(如自适应 var 计算里 `ComputeVarForCand46` 的反量化 `Cast<U,float>` + `Cast<float,U>`)。

### 7.3 E1M2 的不同(`:1271`)

E1M2 用 `y × 4 → Truncate → ÷4`(码点间距不同);E2M1 用指数移位(码点跨多区间)。

### 7.4 整合到 FP4 存储(Cast<U> + Pack + Store,`:1092-1138`)

`ComputeFP4FromHalf` 产出的是 **FP32 表示的 FP4 值**(值已是码点 0.5/1/1.5/...,但仍存 float 寄存器)。最后要整合成 FP4_E2M1 的 **4 位编码 + packed 字节**写 GM。

**FP16 路径整合链**(`:1092-1124`):

```cpp
// ① ComputeFP4FromHalf 产出 FP4 值(FP32 寄存器,值=码点)
ComputeFP4FromHalf<...>(vdExp0ZeroFP32);

// ② FP4 值 FP32 → BF16(降精度;因硬件 Cast<U> 只支持 BF16→FP4,无 FP32→FP4)
Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(vdExp0ZeroBF16, vdExp0ZeroFP32, ...);

// ③ Pack + Interleave 整理双搬两路布局
Reg::Pack<uint16_t, uint32_t, LOWEST>(vdExp0ZeroBF16, ...);
Reg::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, ...);    // Zero/One 两路交织
Reg::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, ...);   // vdExp0/vdExp1 两路交织

// ④ 硬件 cast:BF16 → FP4(U 类型,4 位编码)
Reg::Cast<U, bfloat16_t, castTrait>(vdExp0FP4, vdExp0ZeroBF16, ...);
```

**BF16 路径**(更简单,`:1126-1130`):起点即 BF16,无需 ComputeFP4FromHalf,直接硬件 cast:
```cpp
Reg::Mul(vdExp0, vdExp0, halfScaleForMul, ...);         // x × recipScale(归一化)
Reg::Interleave(vdExp0, vdExp1, ...);                    // 双搬交织
Reg::Cast<U, T, castTrait>(vdExp0FP4, vdExp0, ...);     // BF16 → FP4(硬件 cast,一步到位)
```

**写出 GM**(`:1133-1138`):
```cpp
// ⑤ FP4 packed 写 GM:DIST_PACK4_B32 把 4 位 FP4 编码 pack 成连续字节流
Reg::StoreAlign<int8_t, POST_MODE_UPDATE, DIST_PACK4_B32>(
    yLocalAddr, (Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, ...);
```

**为什么 FP16 路径要 FP32→BF16→FP4 两步 cast**:
- `ComputeFP4FromHalf` 必须在 FP32 域做(提指数/移位/Truncate 需 FP32 精度)
- 硬件 `Cast<U, bfloat16_t>` 是 **BF16→FP4** 的 cast 指令(架构只提供 BF16→FP4,无 FP32→FP4 直接 cast)
- 故中转 BF16(FP4 值 fits BF16 精度)再 cast。BF16 路径起点就是 BF16,省去 ComputeFP4FromHalf,直接 cast

**Cast<U, bfloat16_t> 做了什么**(硬件 cast 指令):
- 输入:BF16 表示的 FP4 值(如 1.5、3.0、6.0)
- 输出:FP4_E2M1 的 **4 位编码**(`sign(1) + exp(2) + mant(1)`)
- 即把"浮点值"编码成"FP4 位模式"(如值 1.5 → `0_01_1`,值 6.0 → `0_11_1`)

**DIST_PACK4_B32 的 pack 语义**:
- FP4 是 4 位,`fp4x2_e2m1_t` = 2 个 FP4 packed 成 1 字节
- `DIST_PACK4_B32`:把寄存器里宽类型存放的 FP4 pack 成连续 4 位流,每 32 bit 容纳 8 个 FP4(= 4 字节)
- `StoreAlign<int8_t>`:以字节粒度写 yLocal(GM),最终 y 字节数 = 元素数 / 2

**整合后输出布局**:
```
寄存器 vdExp0FP4 (FP4 值,宽类型存放,经 Cast<U> 编码成 4 位)
        ↓ DIST_PACK4_B32 pack
GM yLocal: [FP4₀ FP4₁ | FP4₂ FP4₃ | FP4₄ FP4₅ | ...]   每字节 2 个 FP4
```

> 总结:FP4 值(float)→ `Cast<U,bfloat16_t>` 编码成 4 位 → `DIST_PACK4_B32` pack 成字节流 → `StoreAlign` 写 GM。FP16 路径多了 ComputeFP4FromHalf + FP32→BF16 两步(因量化在 FP32 域),BF16 路径直接 BF16→FP4。

## 8. kernel 路径(按 axis 场景 × tilingKey 路由)

FP4_E2M1 的 scale 计算嵌在不同 kernel 路径里,由 host tiling 按 axis 形态选路:

| 场景 | 条件 | kernel 类 | tilingKey | FP4 scale 实现 |
|:---|:---|:---|:---|:---|
| **尾轴 + bs32** | axis=尾,bs=32 | `DynamicMxQuantTailAxis` | 10/11/12/13 | `Compute` 内按 scaleAlg/dstTypeMax 分流(§6 全部 5 条) |
| 非尾轴主路径 | 兜底 | `DynamicMxQuantNotTailAxis` | 100/101/110/111 | OCP/cuBLAS(按 calcMode) |
| 非尾轴小尾优化 | 非尾轴+规整 | `DynamicMxQuantNotTailAxisOptimize` | 120/121 | OCP/cuBLAS |
| 高性能小尾 | 小尾+高性能 | `DynamicMxQuantNotTailAxisOptimizeHighPerf` | 10000-19999 | 位运算(calcMode 模板) |
| 高性能大尾 | 大尾+高性能 | `DynamicMxQuantHP2000` | 20000-29999 | 位运算 |

> **dst_type_max=4(自适应)** 仅在**尾轴 + bs32** 路径实现(tilingKey 12 内 dstTypeMax==4 分支),其它路径 host 拦截报错。

### 8.1 host tiling 分流路径(`Tiling4DynamicMxQuant`,`tiling_arch35.cpp:638`)

```
GetAttr(校验 dtype/attr/scale_alg/dst_type_max)
  → CheckShape(shape 约束)
  → 平台信息(coreNumAiv, ubSize, vfLen)
  → BaseCalc(合轴 → preAxis × quantAxis × postAxis,isTailAxis,blockSizeNumInAxis)
  → [dst_type_max=4 拦截:必须 isTailAxis && blockSize==32]
  │
  ├─ IsOptForNotLastQuantAxis?  (非尾轴 && postAxis≤128 && bs=32 && groupPerUb>0)
  │    → OptimizeTiling  → tilingKey 1????(小尾) / 2????(大尾)
  │
  ├─ IsTailAxisAndBlockSize32?  (尾轴 && bs=32)
  │    → TailAxisTiling  → tilingKey 10/11/12/13
  │
  └─ else
       → DoTiling(默认主模板)  → tilingKey 100/101/110/111/120/121
```

**三分流判据**:
- `IsOptForNotLastQuantAxis`(`:574`):非尾轴 + postAxis≤128 + blockSize=32 + `groupPerUb>0`(能进 UB)→ 高性能优化
- `IsTailAxisAndBlockSize32`(`:598`):尾轴 + blockSize=32 → 尾轴负载均衡
- else:默认主模板(支持任意 shape/blockSize/pad)

**calcMode 与 tilingKey 编码**:
- calcMode 由 `SetCalcMode` 按 scaleAlg/dstTypeMax 设:0=OCP,1=cuBLAS,2=DDR位运算,3=DDR浮点,4=4/6自适应
- 尾轴 tilingKey = `10 + scaleAlg`(10-13);默认 = `100/110/120 + odd`(尾/大尾/小尾 + post 标志);优化 = `万位(1/2) + 十位(round) + 个位(calcMode)`

### 8.2 UB 使用计算公式(各路径)

**符号**:`ubSize`(平台 UB,950 ~192KB),`RESERVED_UB_SIZE = 2KB`,`N_BUFFER = 2`(双缓冲),`blockSize = 32`,`sizeof(T) = 2`(FP16/BF16)。

**① 默认主模板(`DoTiling`)**
```
maxUbAvailable = (ubSize − 2KB) / 2(DB) / 2(sizeof T) / 3(节点) / blockSize
SpliteUB:
  postAxis > maxUbAvailable → ubDim=2, ubFactor=(可用/2)*2, uo=ceil(postAxis/ubFactor)
  else → ubFactor=postAxis, ubDim=0
bufferSize = ubFactor × blockSize × postAxisSize × sizeof(T)   [in/scale/out 3 queue 共用]
总 UB ≈ 6 × bufferSize + VRegSize(maxExpBuf)
```

**② 尾轴(`TailAxisTiling`)— 精确填充**
```
per256Overhead = SLICE_256 × (in_DB + out_DB) + 8 × (maxExp + scale_DB + recipScale)
               FP4: in_DB = 4(2B×2), out_DB = 1(0.5B×2)  → 1328 B/8块
[dst_type_max=4 自适应: per256Overhead += 8×(4×2 + 4×4) = +192]   ← 已纳入(否则 UB 溢出 ~14.5%)
maxUbBlockNum = ubSize / per256Overhead × 8   (1×32 块数,8 的倍数)
  非自适应: ubSize / 1328;  自适应: ubSize / 1520
buffer(原始 5):
  inQueue(DB, maxUbBlockNum × 32 × 2B)
  outQueue(DB, maxUbBlockNum × 32 × 0.5B)     [FP4 packed]
  mxScaleQueue(DB, maxUbBlockNum × 1B)
  maxExpBuffer(maxUbBlockNum × 2B)
  recipScaleBuffer(maxUbBlockNum × 2B)
[4/6 自适应额外(已纳入 per256Overhead 的 +192):
  scale6Buffer + recip6Buffer + scale4Buffer + recip4Buffer(各 maxUbBlockNum × 2B)
  + varBuffer(4 × maxUbBlockNum × 4B)
  per 块 = 4×2(scale/recip) + 4×4(varBuffer) = 24B; per 8块 = 192B]
```

**③ 优化模板(`OptimizeTiling`)— group 粒度**
```
groupPerUb = (ubSize − 2KB) / 2(DB) / (xUb + yUb + scaleUb [+ tmpBuf + tmpScaleBuf])
  xUb     = nAlignNum × blockSize × 2(group) × 2B
  yUb     = nAlignNum × blockSize × 2 × 1B(FP4) / 2B(FP8)
  scaleUb = 2(group) × nAlignNum × 1B
  (postAxis>128 时加 tmpBuf[1/scale] + tmpScaleBuf[interleave])
```

**④ 高性能小尾(`NotTailAxisOptimizeHighPerf`)— task 粒度,3 buffer**
```
inQueue(DB,     blockNumPerTask × alignedPostAxis × blockSize × sizeof(X))
outQueue(DB,    blockNumPerTask × alignedOutputPostAxis × blockSize)   [FP4: postAxis/2]
mxScaleQueue(DB, blockNumPerTask × alignedPostAxis)
[无独立 maxExp — 寄存器内联]
```

**⑤ 高性能大尾(`HP2000`)— 5 buffer**
```
inQueue(DB,      ubRowLen × ubRowCount × sizeof(X))
mxScaleQueue(DB, ubRowLen × scaleUbRowCount)              [scaleUbRowCount = ceil(ubRowCount/2/bs)*2]
outQueue(DB,     ubRowLen × ubRowCount)
tmpBuf(          ubRowLen × scaleUbRowCount × sizeof(X))  [1/scale 中间量]
tmpScaleBuf(     = mxScaleBufferSize)                      [interleave 中间量]
```

**UB 设计规律**:
- **尾轴**:精确填充(`maxUbBlockNum` 算到恰好填满),UB 利用率最高(~90%)
- **默认/优化**:3-buffer(in/scale/out),按 `ubFactor`/`groupPerUb` 切
- **高性能大尾**:5-buffer(多 tmp/tmpScale,因 postAxis 大需 1/scale 与 interleave 中间存储)
- **所有路径** GM 带宽不变(只读 x 一次),UB 增量 <2%(自适应 varBuffer 是主要新增)

> UB 公式细节(各路径 SpliteUB/切核)见 `dynamic_mx_quant_arch_analysis.md` §5(tiling 设计)与 §11(UB 使用分析);本表是 FP4_E2M1 场景的精炼版。

## 9. 输出格式

### 9.1 y(FP4_E2M1,packed)

- 2 个 FP4 元素 packed 成 1 字节(`fp4x2_e2m1_t`)
- `ComputeDataOptimize` 末尾 `StoreAlign<DIST_PACK4_B32>` 写出
- shape 与 x 一致(元素数减半的字节)

### 9.2 mxscale(E8M0)

- per-block 1 字节(E8M0 = shared_exp + 127)
- **偶数对齐**:block 数为奇数时补零(`mxscale.shape[axis] = ceil(block数/2)×2`)
- **非尾轴交织**:两行 scale interleave(由 `DynamicMxQuantPost` 处理,tilingKey 奇数 101/111/121)
- **尾轴**:直接写回(无需 interleave,除非 block 数为奇数)

### 9.3 Scale Post(奇数 block)

dst_type_max 触发的 odd-scale(101/111/121)时,scale 先写 workspace,再由 `DynamicMxQuantPost` 单核做 interleave + 补零写回 mxscale。

## 10. 特殊处理

### 10.1 round_mode

| round_mode | 含义 | FP4 行为 | 用在哪 |
|:---|:---|:---|:---|
| `rint`(4) | 就近偶 | `.5` 选 mantissa 偶的码点 | `Truncate<float, CAST_RINT>` |
| `round`(0) | 四舍五入 | `.5` 远离 0 | `Truncate<float, CAST_ROUND>` |
| `floor`(1) | 向下 | 取小码点 | `Truncate<float, CAST_FLOOR>` |

FP4_E2M1 支持 rint/round/floor;FP8 仅 rint。

### 10.2 FP16 输入的精度补偿(`FP16Convert`)

FP16 cast 到 BF16 丢 3 位尾数。`rint` 模式下 `ComputeDataOptimize` 在 cast 前调 `FP16Convert` 对边界值预先 `| 0x0008` 补偿(§见架构文档)。

### 10.3 尾块与 pad

- blocksize 不整除 axis 时,尾块不足 blocksize → `isPad` 标记,`tailBlockSize` 记录
- pad 值视为 0,参与 max/cast 但不写出越界部分

### 10.4 INF/NaN/全零

- max|x| 是 INF/NaN → mxscale = `0xff`(E8M0 NaN 标志)
- 全零 block(M=0) → mxscale 取最小,scale 极小,y 全 0

## 11. 完整路线总图

```
┌─────────────────────────────────────────────────────────────────────┐
│ 输入 x(FP16/BF16,GM)                                                │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   │ host tiling:按 axis 形态选路    │
                   │  尾轴+bs32 / 非尾轴主 / 小尾优化 │
                   │  / 高性能小尾 / 高性能大尾      │
                   └───────────────┬───────────────┘
                                   │ kernel 分发(tilingKey)
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ ① 求 max|x|  (ComputeMaxExp* : 指数域 / amax数值 / 含尾数)           │
└──────────────────────────────────┬──────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ ② 算 shared_exp → E8M0 scale + recipScale                           │
│    scale_alg=0  → ComputeScale(floor, BF16 位运算)                   │
│    scale_alg=1  → ComputeScalecuBLASFP4(ceil, FP32 浮点)             │
│    scale_alg=2,D∈{6,7} → ComputeScaleDynamicDtypeRange(addValueBit) │
│    scale_alg=2,D∈(7,12] → cuBLAS 浮点                                │
│    scale_alg=2,D=4 → ComputeScaleDdr46×2 + var 选优(自适应)         │
└──────────────────────────────────┬──────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ ③ 归一化 + cast FP4                                                  │
│    y = x × recipScale(= x/scale)                                    │
│    ComputeFP4FromHalf: FP32 指数移位 + Truncate → FP4_E2M1 码点     │
│    (FP16 输入额外 FP16Convert 补偿)                                  │
└──────────────────────────────────┬──────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│ ④ 输出                                                               │
│    y: FP4_E2M1 packed(DIST_PACK4_B32 写 GM)                         │
│    mxscale: E8M0(奇数 block → Post 交织补零)                        │
└─────────────────────────────────────────────────────────────────────┘
```

## 12. 代码索引

| 阶段 | 函数 | 位置 |
|:---|:---|:---|
| 求 max(OCP) | `ComputeMaxExp` | `tail_axis.h:295` |
| 求 max(cuBLAS) | `ComputeMaxExpcuBLAS` | `tail_axis.h:455` |
| 求 max(DDR) | `ComputeMaxExpDynamicDtypeRange` | `tail_axis.h:395` |
| scale(OCP) | `ComputeScale` | `tail_axis.h:458` |
| scale(cuBLAS) | `ComputeScalecuBLASFP4` | `tail_axis.h:589` |
| scale(DDR) | `ComputeScaleDynamicDtypeRange` | `tail_axis.h:522` |
| scale(自适应) | `ComputeScaleDdr46` + `ComputeVarForCand46` + `CompareSelect46` | `tail_axis.h`(新增) |
| 量化主入口 | `ComputeDataOptimize` | `tail_axis.h:792` |
| FP4 cast | `ComputeFP4FromHalf` | `tail_axis.h:1261` |
| FP16 补偿 | `FP16Convert` | `tail_axis.h:1230` |
| Scale Post | `DynamicMxQuantPost` | `dynamic_mx_quant_post.h` |
| kernel 入口 | `dynamic_mx_quant` | `dynamic_mx_quant.cpp:151` |
| host tiling | `Tiling4DynamicMxQuant` | `dynamic_mx_quant_tiling_arch35.cpp:638` |

## 13. 相关文档

- [`scale_alg_technical_routes.md`](./scale_alg_technical_routes.md) — scale_alg 5 条路线的 why/what/how/误差(本文档 §6 的展开)
- [`dynamic_mx_quant_arch_analysis.md`](./dynamic_mx_quant_arch_analysis.md) — 算子整体架构(§5 tiling、§6 kernel 分支、§7 Scale Post、§11 UB)
- [`dst_type_max_4_adaptive_modification.md`](./dst_type_max_4_adaptive_modification.md) — D=4 自适应修改方案(本路线 §6 第 5 条、§8 尾轴专用)

## 14. 总结

FP4_E2M1 输出的完整路线是 **"求 max → 算 scale → cast FP4"** 三阶段:

1. **求 max**:按 scale_alg 选 3 个 max 函数(指数域/数值/含尾数)
2. **算 scale**:5 条子路线(OCP floor / cuBLAS ceil / DDR 位运算 / DDR 浮点 / 4/6 自适应),全用位运算消除除法/log
3. **cast FP4**:`ComputeFP4FromHalf` 用 FP32 指数移位 + Truncate 量化到 FP4 码点

路径选择由 host tiling 按 axis 形态(尾轴/非尾轴/大尾/小尾)+ scale_alg 决定,最终都汇聚到 `ComputeFP4FromHalf` 完成 FP4 量化。输出 y(packed FP4)+ mxscale(E8M0,偶数对齐+交织)。
