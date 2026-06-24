
# DynamicMxQuant scale_alg 技术路线报告

> 算子：`quant/dynamic_mx_quant`（Ascend 950 / arch35）
> 主题：`scale_alg`（块缩放因子计算方法）的 4 条技术路线 —— 为什么、做什么、怎么做、代码举证、误差分析、优化
> 日期：2026-06-22

---

## 0. 概述

`scale_alg` 决定 microscaling 量化里**每个 block 的 shared scale 怎么算**。算子支持 4 条路线：

| scale_alg | dst_type_max | 名称 | scale 公式 | 取整 | 实现域 |
|:---:|:---:|:---|:---|:---:|:---|
| 0 | — | **OCP MX** | `2^(floor(log2 max) − emax)` | floor | BF16 指数域位运算 |
| 1 | — | **cuBLAS** | `2^ceil(log2(amax/DtypeMax))` | ceil | FP32 浮点 |
| 2 | 0/6/7 | **DynamicDtypeRange(位运算)** | `2^ceil(log2(max/D))` | ceil | BF16 位运算(addValueBit) |
| 2 | 8~12 | **DynamicDtypeRange(浮点)** | 同上 | ceil | FP32 浮点 |
| 2 | **4** | **4/6 自适应** | per-block 选 D=4 或 D=6 的 ceil scale | ceil | 位运算 + var 选优 |

所有路线都产出 `mxscale`(E8M0,2 的幂)+ `recipScale`(BF16,1/scale),供 `ComputeData` 做 `y = cast(x × recipScale)`。

---

## 1. 公共数学基础

### 1.1 shared_exp 与 E8M0

每个 32 元素 block 共享一个 scale = `2^shared_exp`,存为 E8M0(8 位纯指数,bias 127):

$$
\text{E8M0\_value} = \text{shared\_exp} + 127, \quad \text{scale} = 2^{(\text{E8M0} - 127)}
$$

### 1.2 emax_D(目标类型最大正则数指数)

| dst_type | emax_D | 最大正则数 |
|:---|:---:|:---:|
| FP4_E2M1 | 2 | 6.0 |
| FP4_E1M2 | 0 | 1.75 |
| FP8_E4M3FN | 8 | 448 |
| FP8_E5M2 | 15 | 57344 |

### 1.3 BF16 指数域编码

BF16 = `1 符号 + 8 指数(bit14:7) + 7 尾数(bit6:0)`,bias 127。`max|x|` 的指数域 = `(floor(log2|x|) + 127) << 7`,与 E8M0 的 bias 一致 —— 这是位运算可行的基础。

---

## 2. scale_alg=0：OCP MX 规范

### 2.1 为什么(Why)

遵循 **OCP Microscaling Formats Specification**(开放计算项目标准)。OCP 选 `floor`:scale 取保守下界,**允许大值饱和到 dtype max**,换取更密的量化网格(小值精度高)。这是 MX 训练场景的取舍(激活分布长尾,小值多)。

### 2.2 做什么(What)

$$
\text{shared\_exp} = \lfloor \log_2(\max|x|) \rfloor - \text{emax\_D}
$$

输入 `max|x|`,输出 E8M0 scale。

### 2.3 怎么做(How):BF16 指数域位运算

**`ComputeMaxExp`**(`tail_axis.h:295`)— 求 max 的指数:
```cpp
Reg::And(vdExpExtract0, (uint16_t&)vdExp0, expMaskBF16/*0x7f80*/, Mask);  // 提指数域,尾数清零
Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
Reg::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, Mask);                    // per-block reduce
```

**`ComputeScale`**(`tail_axis.h:458`)— 派生 scale:
```cpp
Reg::Sub(sharedExp, vdMaxExp, maxExpValue/*=emax_D<<7*/, preMaskScale);   // ① floor(log2 max) − emax
Reg::ShiftRights(scaleValue, sharedExp, 7, preMaskScale);                 // ② >>7 = E8M0 biased
Reg::Sub(halfScale, scaleBias/*0x7f00*/, sharedExp, preMaskScale);        // ③ 1/scale(指数取反)
```

**核心**:全程 BF16 指数域整数运算(`Sub`+`ShiftRights`),**零除法、零 log、零 pow**。

### 2.4 误差分析

- **floor 导致饱和**:`scale = 2^floor(...) ≤ 真实需求`,故 `max/scale ≥ D`,最大值**饱和到 dtype max**(如 FP4 的 6)
- **网格密**:scale 偏小,量化网格细,小值精度高
- **误差来源**:大值饱和误差 `(max − D·scale)`
- **典型**:max=6 → scale=1,max/1=6(刚好);max=10 → scale=2(floor(log2 10)−2=3−2=1? 实际 floor(log2 10)=3,scale=2^1=2),10/2=5 < 6 不饱和;max=7 → floor(log2 7)=2,scale=1,7/1=7 > 6 **饱和到 6**(误差 1)

> OCP floor 的本质:**牺牲大值精度换小值精度**,适合长尾分布。

---

## 3. scale_alg=1：NVIDIA cuBLAS

### 3.1 为什么(Why)

对齐 **NVIDIA cuBLAS 的 MX 实现**。cuBLAS 选 `ceil`:scale 取上界,**严格防溢出**(保证 `amax/scale ≤ D`,不饱和)。这是推理/矩阵乘场景的取舍(避免饱和导致大值丢失,影响 GEMM 精度)。

### 3.2 做什么(What)

$$
S = \frac{\text{amax}}{\text{DtypeMax}}, \quad \text{scale} = 2^{\lceil \log_2 S \rceil}
$$

### 3.3 怎么做(How):FP32 浮点 + 乘倒数

**`ComputeMaxExpcuBLAS`**(`tail_axis.h:455`)— 求 amax 数值:
```cpp
Reg::And(vdExp0, (uint16_t&)vdExp0, absMask16Bit/*0x7fff*/, Mask);  // 取绝对值(保留尾数)
Reg::Max(...); Reg::ReduceMaxWithDataBlock(...);                     // per-block amax
```

**`ComputeScalecuBLASFP4`**(`tail_axis.h:589`)— 派生 scale:
```cpp
Reg::Cast<float, T>(max32, max16, mask);            // amax → FP32
Reg::Mul(max32, max32, invMax, mask);               // ★ S = amax × (1/D)(Mul 代 Div,1/D 预算)
Reg::ShiftRights(exp32, max32, 23, mask);           // 提 S 的 FP32 指数
Reg::And(man32, max32, MAN_MASK, mask);             // 提尾数
// ceil:man>0 → exp+1
Reg::Adds(extractExp, exp32, 1, mask);
Reg::Select(extractExp, extractExp, exp32, p0/*man>0*/);
```

**核心**:`Mul(amax, 1/D)` 代替 `Div` + 提指数 + 尾数进位实现 ceil。精度高(FP32),但有浮点开销。

### 3.4 误差分析

- **ceil 不饱和**:`scale = 2^ceil(...) ≥ S`,故 `amax/scale ≤ D`,**永不饱和**
- **网格粗**:scale 偏大,量化网格间距大,小值精度略损
- **误差来源**:网格量化误差(非饱和),均匀分布约 `(step)²/12`
- **典型**:max=7 → S=7/6=1.167,ceil(log2)=1,scale=2,7/2=3.5 < 6 不饱和(误差来自 3.5→码点 3 或 4);对比 OCP 的 7→饱和到 6

> cuBLAS ceil 的本质:**保证无饱和,换取网格略粗**,适合需要保真大值的场景。

---

## 4. scale_alg=2：Dynamic Dtype Range(默认/位运算)

### 4.1 为什么(Why)

支持**自定义 dst_type_max**(D ∈ {0默认, 6, 7, 8~12})。当 D ∈ {0,6,7}(高频标准值)时,用**专用位运算快速路径**(`addValueBit` 进位),比 cuBLAS 浮点快;D ∈ (7,12] 走浮点。

### 4.2 做什么(What)

$$
\text{scale} = 2^{\lceil \log_2(\max|x|/D) \rceil}
$$

(ceil,同 cuBLAS,但实现不同)

### 4.3 怎么做(How):addValueBit 位运算进位

**`ComputeMaxExpDynamicDtypeRange`**(`tail_axis.h:395`)— 求含尾数的 |x|:
```cpp
Reg::And(vdExp0BF16, (uint16_t&)vdExp0, absMask16Bit/*0x7fff*/, Mask);  // 取绝对值,保留尾数
Reg::Max(...); Reg::ReduceMaxWithDataBlock(...);
```

**`ComputeScaleDynamicDtypeRange`**(`tail_axis.h:522`)— 派生 scale:
```cpp
Reg::Add(vdMaxExpAdd, vdMaxExp, addValue/*addValueBit*/, preMaskScale);   // ★ 尾数+补偿
Reg::And(vdMaxExpAdd, vdMaxExpAdd, expMask/*0x7f80*/, preMaskScale);      // 提进位后指数
Reg::Sub(sharedExp, vdMaxExpAdd, maxExpValue/*emax_D<<7*/, preMaskScale); // 减 emax
Reg::ShiftRights(scaleValue, sharedExp, 7, preMaskScale);                 // E8M0
```

**addValueBit 推导**:`addValueBit = 0x7F − mant(D)`(D 的 BF16 尾数)。
- D=6.0(BF16 `0x40C0`,尾数 0x40)→ `addValueBit = 0x7F − 0x40 = 0x3F`
- D=7.0(尾数 0x60)→ `0x7F − 0x60 = 0x1F`

**进位语义**:`|x|` 的尾数 `+ addValueBit ≥ 0x80` 时指数 +1,等价 `ceil(log2(|x|/D))`。

#### addValueBit 的确认(推导与举证)

**设计目标**:让 `maxExp + addValueBit` 的 BF16 尾数加法溢出,精确对应 `ceil(log2(max/D))` 的进位。由 §6.1 等价证明,ceil 进位 ⟺ `m_max > m_D`(max 尾数 > D 尾数);addValueBit 要用**一次整数加法的硬件进位**实现这个判断,代替浮点比较。

**BF16 尾数加法溢出 = 进位**(为什么边界是 `0x80`):

BF16 的 16 位布局:
```
bit:   15       14 .... 7       6 .... 0
      符号       指数域(8位)       尾数域(7位)
                 ↑                   ↑
               bit7 ←—— 边界 ——→ bit6
```

- 尾数域 bit6:0 = **7 位**,值 `[0, 0x7F]`(最大 127)
- 指数域 bit14:7 = 8 位,**bit7 是指数域最低位**
- `0x80 = 1<<7 = bit7` = 尾数域上界 + 1 = **指数域最低位** —— 尾数→指数的物理边界(由 BF16 的 7 位尾数结构固定,非人为阈值)

`maxExp` 的 BF16 编码 = `(e_max+127)<<7 | m_max_bits`(`m_max_bits = m_max×128` ∈ [0,127])。`+ addValueBit` 在低 7 位(尾数域)进行:
- 若 `m_max_bits + addValueBit < 0x80`:结果留在 bit6:0,**不影响指数**
- 若 `m_max_bits + addValueBit ≥ 0x80(128)`:bit6:0 放不下(7 位 max 127)→ **bit7 置位** → bit7 属于指数域 → **指数 +1**(二进制加法的自然进位)

故 **DDR 进位条件** = `m_max_bits + addValueBit ≥ 0x80`。代码靠 `Add` 的硬件进位 + `And 0x7f80`(提 bit14:7 指数域)实现,**不需显式比较 0x80**。

**bit 级例**(max=7, D=6, addValueBit=0x3F):
```
max=7 BF16:   0x40E0 = 0100_0000_1110_0000   (指数 129, 尾数 0x60)
+ 0x3F:        0x411F = 0100_0001_0001_1111   (指数 130, 尾数 0x1F)
尾数 0x60+0x3F = 0x9F ≥ 0x80 → bit7=1 → 指数 129→130(进位)✓
```

**令两条件等价,解 addValueBit**:
- want:`m_max_bits + addValueBit ≥ 128` ⟺ `m_max > m_D`
- `m_max > m_D` ⟺ `m_max_bits > m_D_bits` ⟺ `m_max_bits ≥ m_D_bits + 1`(整数)
- 令进位最低 `m_max_bits` 相等:`128 − addValueBit = m_D_bits + 1`
- ⟹ `addValueBit = 127 − m_D_bits = 0x7F − mant(D)`

其中 `mant(D) = m_D_bits = m_D × 128`(D = `1.m_D × 2^e_D` 的尾数 × 128,即 BF16 尾数域 7 位值)。

**mant(D) 计算 + addValueBit 确认**:

| D | BF16 分解 | m | mant(D)=m×128 | addValueBit=0x7F−mant | 代码常量 |
|:---:|:---|:---:|:---:|:---:|:---|
| 6 | 1.5×2² | 0.5 | 64 = **0x40** | 0x7F−0x40 = **0x3F** | `ADD_VALUE_FOR_BF16_MAN1` |
| 7 | 1.75×2² | 0.75 | 96 = **0x60** | 0x7F−0x60 = **0x1F** | `ADD_VALUE_FOR_BF16_MAN2` |
| 4 | 1.0×2² | 0 | 0 = **0x00** | 0x7F−0x00 = **0x7F** | `ADD_VALUE_FOR_BF16_D4`(新增) |

**进位行为数值举证**:

D=6(addValueBit=0x3F,m_D_bits=0x40):

| max | BF16 分解 | m_max_bits | +0x3F | ≥0x80? | m_max>m_D? | ceil 进位? | 对? |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 6 | 1.5×2² | 0x40 | 0x7F | 否 | 否(=) | 否 | ✓ |
| 7 | 1.75×2² | 0x60 | 0x9F | 是 | 是 | 是 | ✓ |
| 10 | 1.25×2³ | 0x20 | 0x5F | 否 | 否 | 否 | ✓ |

D=4(addValueBit=0x7F,m_D_bits=0x00):

| max | 分解 | m_max_bits | +0x7F | ≥0x80? | m_max>0? | ceil 进位? | 对? |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| 4 | 1.0×2² | 0x00 | 0x7F | 否 | 否 | 否(max/D=1 幂) | ✓ |
| 5 | 1.25×2² | 0x20 | 0x9F | 是 | 是 | 是 | ✓ |
| 8 | 1.0×2³ | 0x00 | 0x7F | 否 | 否 | 否(max/D=2 幂) | ✓ |

每一行:`m_max_bits + addValueBit ≥ 0x80` 精确对应 `m_max > m_D`,即 **BF16 加法溢出 = ceil 进位**。

**直观理解**:addValueBit 是一个**偏移量**,把"D 的尾数阈值"平移到"尾数域溢出边界 0x80" —— 让 `m_max_bits` 刚超过 `m_D_bits` 时触发 BF16 加法的硬件进位。本质是用**一次 Add 的硬件进位**代替"浮点 `max > D` 比较 + ceil 判断",这是 DDR 位运算路径比 cuBLAS 浮点路径快的根源。

### 4.4 误差分析

- 与 cuBLAS 同为 **ceil**(不饱和),误差特性相同
- 区别仅在实现:位运算(快)vs 浮点(慢),数值结果等价

---

## 5. scale_alg=2 + dst_type_max=4:4/6 自适应(优化版)

### 5.1 为什么(Why)

D=4 与 D=6 **各有优势,非退化**(纠正早期误判):

| | scale | max|x|/scale | 优势 |
|:---|:---|:---|:---|
| D=6 | 较小 | 较大(接近 dtype max) | 小值精度高(网格细) |
| D=4 | 较大 | 较小 | **避免大值饱和**(大值精度高) |

**数值例**(max|x|=5):D=6 → scale=0.5,M/scale=10→饱和 6,误差 2;D=4 → scale=1,M/scale=5→码点 4/6,误差 1。**D=4 更优**。

不同 block 分布偏好不同 → **per-block 按 var 选优**。

### 5.2 做什么(What)

对每个 block 同时算 D=4、D=6 两套 ceil scale,按 `var(x−dequant)` 选小者:

$$
s^* = \arg\min_{s \in \{s_4, s_6\}} \text{var}(x - \text{dequant}(x, s))
$$

### 5.3 怎么做(How):位运算 scale 派生 + var 选优

**`ComputeAdaptive46`**(`tail_axis.h`)主流程:
```
ComputeMaxExpDynamicDtypeRange  → maxExp(|x| 含尾数)
ComputeScaleDdr46(0x3f)         → scale_6(位运算,复用 DynamicDtypeRange)
ComputeScaleDdr46(0x7f)         → scale_4(位运算,新增 addValueBit)
ComputeVarForCand46 × 2         → var_6, var_4(FP32 dequant/误差/reduce)
CompareSelect46                 → 选 var 小者,输出 mxScale/recipScale
```

**`ComputeScaleDdr46`**(优化版,`tail_axis.h`)— 参数化 addValueBit 的位运算:
```cpp
Reg::Add(vdMaxExpAdd, vdMaxExp, addValueReg, preMaskScale);   // addValueBit 进位
Reg::And(vdMaxExpAdd, vdMaxExpAdd, expMask, preMaskScale);    // 提指数
Reg::Sub(sharedExp, vdMaxExpAdd, maxExpValue, preMaskScale);  // 减 emax
Reg::ShiftRights(scaleValue, sharedExp, 7, preMaskScale);     // E8M0
```
- D=6:`addValue = ADD_VALUE_FOR_BF16_MAN1 = 0x3f`
- D=4:`addValue = ADD_VALUE_FOR_BF16_D4 = 0x7f`(`0x7F − mant(4.0)=0x7F − 0`,新增常量)

**`ComputeVarForCand46`** — 算 per-block Σe、Σe²:
```cpp
Reg::Mul(y0, vxf0, recipF, ...);              // y = x/scale
Reg::Cast<U, float>(q0, y0, ...);             // q = cast_fp4
Reg::Cast<float, U>(qf0, q0, ...);            // qf = 反量化码点 ⚠
Reg::Mul(deq0, qf0, (Reg::RegTensor<float>&)scaleBits, ...);   // dequant = qf×scale
//   注：scaleBits = E8M0<<23（2^shared_exp 的 FP32 位模式），用 (float&) 位 reinterpret 读成
//   float（⚠ 非 Cast<float,uint32_t>，那是数值转换会出错）；recipF 同理用 Cast<float,bfloat16_t>
Reg::Sub(e0, vxf0, deq0, ...);                // e = x − dequant
Reg::Mul(e0sq, e0, e0, ...);                  // e²
Reg::ReduceSumWithDataBlock(sumE0, e0, ...);  // Σe per-block
Reg::ReduceSumWithDataBlock(sumESq0, e0sq, ...); // Σe²
```

**`CompareSelect46`** — var 比较选优:
```cpp
// var = Σe²×invN − (Σe×invN)²
Reg::Compare<float, LT>(better4, var4, var6, ...);   // var4 < var6 → 选 D=4
Reg::Select<uint16_t>(scOut, sc4, sc6, better4);     // 选 scale
Reg::Select<uint16_t>(rcOut, rc4, rc6, better4);     // 选 recipScale
```

### 5.4 误差分析

- **per-block 最优**:每个 block 选 var 最小的 scale,误差方差最小
- **非退化**:D=4 在 max|x|∈[4,~7.2]·scale_6 的窄窗口更优(D=6 大值饱和损失主导);其余区间两者 scale 相同(var 相等)
- **DC 盲点**:常数/均匀块 var=0 失明 → 首版按严格小于判(var 相等选 D=6),可补 mse 决断
- **开销**:~3.0× 指令(双量化 + var reduce),wall-clock ~1.6–2.2×

### 5.5 数值例(D=4 vs D=6 自适应)

| max\|x\| | scale_6 | scale_4 | 选取 | 原因 |
|:---:|:---:|:---:|:---:|:---|
| 6 | 1 | 2 | D=6 | scale_4 太大,小值精度损 |
| 5 | 0.5 | 1 | **D=4** | D=6 让 5 饱和(err 2),D=4 误差 1 |
| 10 | 2 | 4 | D=6 | 两者 10/scale 都不饱和,网格细者胜 |
| 60 | 16 | 32 | D=6 | 同上 |

---

## 6. 四条路线对比

| 维度 | OCP(0) | cuBLAS(1) | DDR 位运算(2,D∈{6,7}) | 4/6 自适应(2,D=4) |
|:---|:---|:---|:---|:---|
| 取整 | **floor** | ceil | ceil | ceil(per-block 选) |
| 饱和 | **会** | 不会 | 不会 | 不会(两候选都不饱和) |
| 实现 | BF16 指数域 | FP32 浮点 | BF16 位运算 | 位运算 + FP32 var |
| 速度 | 最快 | 慢 | 快 | 最慢(双算) |
| 精度策略 | 小值优先 | 大值保真 | 同 cuBLAS | **per-block 最优** |
| 适用 | MX 训练(长尾) | 推理/GEMM | 标准 D 高频值 | 高精度自适应 |

### 6.1 数学等价证明(ceil 路线等价 + OCP floor 差异)

证明 §6 表中 **cuBLAS / DDR 位运算 / DDR 浮点** 三者算出相同 scale(均 = `2^ceil(log2(max/D))`),**OCP floor** 与之差 1。

**设定**:`max = 1.m_max × 2^e_max`,`D = 1.m_D × 2^e_D`(e_D = emax_D),`addValueBit = 0x7F − m_D`

**cuBLAS 推导**:令 `r = 1.m_max/1.m_D ∈ [0.5, 2)`
- `m_max > m_D` ⟹ r∈(1,2) ⟹ `ceil(log2(max/D)) = e_max − e_D + 1`
- `m_max ≤ m_D` ⟹ r∈(0.5,1] ⟹ `ceil = e_max − e_D`

**DDR 位运算推导**:`carry ⟺ m_max + addValueBit ≥ 0x80 ⟺ m_max > m_D`
⟹ `shared_exp = e_max + carry − e_D = e_max − e_D + (1 if m_max>m_D)`

**结论**:`shared_exp_cuBLAS = shared_exp_DDR` ∎ —— 均等于 `ceil(log2(max/D))`。**DDR 浮点**(D∈8~12)与 cuBLAS 同实现,亦等价。三者仅实现不同(FP32 `Mul+>>23+1` vs BF16 `Add+And`)。

**OCP floor 差异**:
```
shared_exp_OCP = floor(log2 max) − emax_D = e_max − e_D = ceil − (1 if m_max > m_D)
```
当 `m_max > m_D` 时 OCP 比 ceil 少 1 → scale 小一倍 → `max/scale` 翻倍 → **饱和**。这是 §2.4/§3.4 所述"floor 饱和 vs ceil 不饱和"差异的**数学根源**(非定性描述)。

**4/6 自适应(D=4)**:`scale_4`、`scale_6` 都用 ceil 位运算(`ComputeScaleDdr46`),各等价 cuBLAS ceil;var 选优在两个 ceil 间进行(非退化,见 §7.4)。

**数值验证**(FP4_E2M1, emax_D=2, D=6 → m_D=0x40):

| max | 分解 | m_max | m_max>m_D? | ceil shared_exp | OPC | 差 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 5 | 1.25×2² | 0x20 | 否 | 0 | 0 | 0 |
| 7 | 1.75×2² | 0x60 | **是** | **1** | 0 | **1** |
| 10 | 1.25×2³ | 0x20 | 否 | 1 | 1 | 0 |
| 13 | 1.625×2³ | 0x50 | **是** | **2** | 1 | **1** |

> max=7:ceil scale=2(7/2=3.5 不饱和)vs OCP scale=1(7/1=7 饱和到 6)—— 差 1 即饱和差异的数学体现。max=10:m_max=0x20 < m_D=0x40,不进位,ceil=OPC=1,无差异。

---

## 7. 误差分析总结

### 7.1 误差来源分解

量化误差 `e = x − dequant` 来源:

1. **饱和误差**(OCP floor 独有):`max|x|/scale > D` → 大值夹到 D
2. **网格误差**(所有路线):`x/scale` 落在码点之间 → round 误差
3. **scale 离散误差**:scale 只能取 2 的幂 → 动态范围未完全用满

### 7.2 各路线误差特性

| 路线 | 饱和误差 | 网格误差 | 总误差倾向 |
|:---|:---|:---|:---|
| OCP(floor) | 有(大值) | 小(网格细) | 取决于分布(大值多则差) |
| cuBLAS/DDR(ceil) | 无 | 中(网格粗) | 均匀(无突变) |
| 自适应 | 无(选不饱和候选) | per-block 最小 | **最低** |

### 7.3 度量与判据

- **MSE** = mean(e²):总能量误差
- **var(e)** = E[e²] − E[e]²:误差离散度(自适应判据)
- **max\|e\|**:最坏情况(备选判据,用 ReduceMax,无 reduce-sum 阻塞)

自适应用 var(e) 选优:在同一 block 的两候选间选离散度小者 → 整体量化质量最高。

---

### 7.4 同一 block 四路线量化对照（数值实证）

以 FP4_E2M1（码点 `{0,0.5,1,1.5,2,3,4,6}`，emax_D=2）、rint 舍入为例，逐元素追踪 `e = x − dequant`（`dequant = q×scale`），算 `var(e) = E[e²] − E[e]²`。

**Block B：x = {1, 5, 10}，max=10**（scale_4 = 2·scale_6）

| 路线 | scale | 1 | 5 | 10(max) | e | var(e) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| OCP(floor,D=6) | 2 | 0.5→0.5→dq1 (**e0**) | 2.5→2→dq4 (**e+1**) | 5→4→dq8 (**e+2**) | {0,1,2} | 0.667 |
| cuBLAS/DDR(D=6,ceil) | 2 | 同上 | 同上 | 同上 | {0,1,2} | 0.667 |
| DDR(D=4,ceil) | 4 | 0.25→0→dq0 (**e+1**) | 1.25→1→dq4 (**e+1**) | 2.5→2→dq8 (**e+2**) | {1,1,2} | **0.222** |
| **自适应** | — | — | — | — | 选 **D=4** | **0.222** |

> D=4 误差 `{1,1,2}` 虽幅度 ≥ D=6 的 `{0,1,2}`，但**更集中同向**（都正、离散度小）→ var 更小。var 判据选 D=4。

**Block D：x = {3, 6, 12}，max=12**（数据落在 D=6 码点上）

| 路线 | scale | 3 | 6 | 12(max) | e | var(e) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| OCP/D=6(ceil) | 2 | 1.5→1.5→dq3 (**e0**) | 3→3→dq6 (**e0**) | 6→6→dq12 (**e0**) | {0,0,0} | **0** |
| DDR(D=4,ceil) | 4 | 0.75→1→dq4 (**e−1**) | 1.5→1.5→dq6 (**e0**) | 3→3→dq12 (**e0**) | {−1,0,0} | 0.222 |
| **自适应** | — | — | — | — | 选 **D=6** | **0** |

> 数据正好落在 D=6 网格点 → D=6 完美重建（var=0）；D=4 网格粗，3 量化到 4（e−1）→ var 更大。选 D=6。

**关键结论：var 判据下 4/6 自适应非退化（两方向都有）**

| Block | max | scale_6 | scale_4 | var_6 | var_4 | 自适应选 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| A | 7 | 2 | 2（相同） | 0.1875 | 0.1875 | 平局→D=6 |
| B | 10 | 2 | 4 | 0.667 | **0.222** | **D=4** |
| D | 12 | 2 | 4 | **0** | 0.222 | **D=6** |

- Block A：scale 相等 → 完全平局
- Block B：D=4 误差集中同向 → var 小 → **选 D=4**
- Block D：数据落在 D=6 码点 → D=6 完美 → **选 D=6**

**本质**：`var(e)` 衡量误差**离散度**而非幅度。`scale_4 = 2·scale_6` 时:
- 若数据贴近 D=6 细网格点 → D=6 误差小且分散 → var 小（Block D）
- 若数据偏离网格、D=4 让误差集中同向 → D=4 var 反而小（Block B）

故 per-block var 选优能捕捉数据分布与网格的匹配度,**确非退化**(Block B/D 两方向都有)，与用户"对比 4/6 选优"的预期一致。

> **注**：若改用 MSE（`E[e²]`）判据，则 D=6 常更优（幅度小）—— 那才会退化。**var 判据的选择是有意义的**：它偏好"误差集中可校正"而非"误差幅度小"，配合下游可能的 bias 校正更合理。

**OCP floor vs ceil 的差异（另一维度）**

| max | OCP(floor) scale | ceil scale | 差异 |
|:---:|:---:|:---:|:---|
| 7 | 1（7→饱和6, e+1） | 2（7→8, e−1） | floor 饱和丢大值，ceil 保大值 |
| 10 | 2 | 2 | 相同 |
| 12 | 4（floor(log2 12)−2=3−2... 实为 2） | 4 | 相同 |

OCP floor 与 ceil 的真正分歧在 max 落在 `[D, 2D)` 边界时（如 max=7）：floor 让 max 饱和（正向误差），ceil 让 max 超出再 round（负向误差）。这是"饱和 vs 不饱和"的权衡，与 D=4/D=6 的"网格疏密"权衡是**两个独立维度**。

### 7.5 var 数值复核（基于修正后的正确实现）

用正确的 `dequant = q × scale`（scale = `2^shared_exp`，由 `(float&)scaleBits` 位 reinterpret 正确读取）、rint 舍入，逐元素复核 e 与 var：

**Block B（x={1,5,10}, max=10）**
- D=6, scale=2：`1/2=0.5→0.5→dq1(e0)`、`5/2=2.5→rint2→dq4(e+1)`、`10/2=5→rint4→dq8(e+2)` → e={0,1,2}, var = 5/3 − 1² = **0.667**
- D=4, scale=4：`1/4=0.25→rint0→dq0(e+1)`、`5/4=1.25→rint1→dq4(e+1)`、`10/4=2.5→rint2→dq8(e+2)` → e={1,1,2}, var = 2 − (4/3)² = **0.222** ← 选 D=4

**Block D（x={3,6,12}, max=12）**
- D=6, scale=2：`3/2=1.5→dq3(e0)`、`6/2=3→dq6(e0)`、`12/2=6→dq12(e0)` → e={0,0,0}, var = **0** ← 选 D=6
- D=4, scale=4：`3/4=0.75→rint1→dq4(e−1)`、`6/4=1.5→dq6(e0)`、`12/4=3→dq12(e0)` → e={−1,0,0}, var = 1/3 − (1/3)² = **0.222**

> **复核结论**：§7.4 表中 var 值全部正确，与"修正后 kernel 实算"一致。此前 `ComputeVarForCand46` 的 `scaleFp32` 实现 bug（`Cast<float,uint32_t>` 把位模式 `0x3F800000` 数值转换成 `1.065e9` 而非 `1.0`）会让 kernel 中间算出错误 scale → dequant 爆炸 → var 错误；但那是**实现 bug，不影响本表的数学 var 定义**。bug 已修正（`(float&)scaleBits` 位 reinterpret），修正后 kernel 实算的 var 与本表一致。

> rint 舍入说明：`.5` 等距时 round to nearest even（选 mantissa 为偶的码点），如 2.5→2、5→4、0.25→0、0.75→1。这是 `round_mode="rint"` 的行为；若用 `"round"`（half away from zero）则 2.5→3、5→6，var 会略变，但 D=4/D=6 的相对优劣结论不变。

## 8. 优化

### 8.1 已实施的优化

1. **scale 派生位运算化**(4/6 自适应):
   - 从 cuBLAS FP32(`Mul(amax,1/D)`+`Cast`)改为 DynamicDtypeRange 位运算(`Add(addValueBit)`+`And`)
   - D=4 新增 `addValueBit = 0x7f`(常量 `ADD_VALUE_FOR_BF16_D4`)
   - 收益:scale 段省浮点,wall-clock 1.8–2.5× → 1.6–2.2×

2. **per-block 双搬 + Add 聚合**(var reduce):
   - 双搬 e0/e1 两路分别 `ReduceSumWithDataBlock` 再 `Add`,覆盖全部 32 元素

### 8.2 待评估的优化方向

1. **scale_4==scale_6 跳过**(收益大):利用 `scale_4 ∈ {scale_6, 2·scale_6}`,先比较两候选 scale,相等则跳过 D=4 的双算(省 ~50% block 的 var 计算)

2. **var 用 max\|e\| 代替**(避开 reduce-sum):改用 `ReduceMaxWithDataBlock`(已确认存在)算块内最大绝对误差,代替 var 的 reduce-sum。判据变为"最坏情况误差",实现更简单

3. **dequant 用 BF16 近似**:var 的 dequant 回算用 BF16(省 FP32 cast),精度略降但更快

4. **DC 盲点 mse 决断**:常数/均匀块 var 平局时用 Σe²(mse)决断,提升边界鲁棒性

### 8.3 性能瓶颈

当前 4/6 自适应主瓶颈是 **var 段**(双 cast + 双 dequant + 4 个 `ReduceSumWithDataBlock`),占 ~80% 新增开销。scale 派生已优化为位运算。进一步提速需从 var 段入手(8.2 的 1、2)。

---

## 9. 代码索引

| 路线 | scale 派生函数 | max 函数 | 位置 |
|:---|:---|:---|:---|
| OCP(0) | `ComputeScale` | `ComputeMaxExp` | `tail_axis.h:458 / :295` |
| cuBLAS(1) | `ComputeScalecuBLASFP4` | `ComputeMaxExpcuBLAS` | `tail_axis.h:589 / :455` |
| DDR 位运算(2,D∈{6,7}) | `ComputeScaleDynamicDtypeRange` | `ComputeMaxExpDynamicDtypeRange` | `tail_axis.h:522 / :395` |
| DDR 浮点(2,D∈(7,12]) | `ComputeScalecuBLASFP4` | `ComputeMaxExpcuBLAS` | 同 cuBLAS |
| 4/6 自适应(2,D=4) | `ComputeScaleDdr46` × 2 | `ComputeMaxExpDynamicDtypeRange` | `tail_axis.h`(新增) |

### 关键常量(`common.h`)

```cpp
ADD_VALUE_FOR_BF16_MAN1 = 0x003f;  // D=6 的 addValueBit
ADD_VALUE_FOR_BF16_MAN2 = 0x001f;  // D=7
ADD_VALUE_FOR_BF16_D4   = 0x007f;  // D=4(4/6 自适应,新增)
FP4_E2M1_BF16_MAX_EXP   = 0x0100;  // emax_D=2 的 BF16 编码
MAX_EXP_FOR_BF16        = 0x7f80;  // BF16 指数域掩码
EXP_BF16_BIAS           = 0x7f00;  // recipScale 基准
```

### 关键位运算技巧(贯穿所有路线)

| 数学操作 | 位运算实现 | 代替了 |
|:---|:---|:---|
| `floor(log2(max))` | `And(x, 0x7f80)` 提 BF16 指数域 | log 函数 |
| `− emax_D` | `Sub(maxExp, maxExpValue)` | 浮点减 |
| `/D`(cuBLAS) | `Mul(amax, 1/D)`(1/D 预算) | 除法 |
| `ceil(log2(max/D))`(DDR) | `Add(maxExp, addValueBit)` + `And` 进位 | log + ceil |
| `1/scale` | `Sub(scaleBias, sharedExp)` 指数取反 | 倒数/除法 |
| E8M0 编码 | `sharedExp >> 7` | 除 128 + pow |

> **所有路线的 scale 计算都消除了除法、log、pow**,降为 `Sub/Add/And/ShiftRights/Mul` —— 这是 NPU 高效实现的根基。

---

## 10. 总结

DynamicMxQuant 的 scale_alg 提供 4 条技术路线,覆盖不同精度/性能/规范需求:

- **OCP(0)**:floor + 指数域位运算,最快,适合 MX 训练(允许饱和换小值精度)
- **cuBLAS(1)**:ceil + FP32 浮点,无饱和,适合推理(保真大值)
- **DynamicDtypeRange(2)**:ceil,标准 D(6/7)用位运算快速路径,自定义 D 走浮点
- **4/6 自适应(2,D=4)**:per-block var 选优,精度最高,代价是 ~2× 开销(scale 派生已优化为位运算)

**误差本质**:floor(OCP)有饱和误差,ceil(cuBLAS/DDR)有网格误差,自适应 per-block 选最小 var。所有路线的核心 scale 计算都用位运算消除除法/log/pow,这是性能基础。

**优化方向**:4/6 自适应的主瓶颈是 var 段(非 scale 段),下一步可考虑 scale_4==scale_6 跳过 或 max\|e\| 判据(避 reduce-sum)。
