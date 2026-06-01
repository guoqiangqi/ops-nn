# Tiling Worked Examples（§5 + §6 详细推导）

对应 `knowledge/reduce-normal-pattern-design.md` 第五章（UB 切分）与第六章（多核切分）。本文挑 4 个典型 pattern，把所有中间变量（atmp / innerAProd / aUnit / r.i_max / aBlkFactor …）从头到尾算给你看，便于核对实现。

---

## 0. 全局常量

所有例子共享：

```
coreNum            = 48
ubSize             = 192 KB = 196608 B
cacheBufUbSize     = 16 KB  = 16384 B
ubAvailable        = ubSize - cacheBufUbSize = 180224 B
blockSize          = 32 B
MAX_INNER_A_INIT   = 512 B
  ├─ fp32:  MAX_INNER_A_INIT_ELEM = 128
  └─ fp16:  MAX_INNER_A_INIT_ELEM = 256
```

算子常量（按 §5.4，骨架级别取一组保守值）：

```
DB              = 2
N_pre_reuse     = 1
N_pre_parallel  = 0
N_out           = 1
```

代入 §5.4 budget 公式后简化的两个系数：

```
bytesPerRElem  = (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) + 2 × sizeof(float)
               = fp32 → 2×4 + 8 = 16 B
               = fp16 → 2×2 + 8 = 12 B
bytesPerAOut   = N_out × sizeof(D_T)
               = fp32 → 4 B
               = fp16 → 2 B
```

UB 预算简化形式：

```
unit         = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign
aTotal       = aUbFactorAlign × innerAProdAlign
budget(unit, aTotal) = bytesPerRElem × unit + bytesPerAOut × aTotal ≤ ubAvailable
```

---

## Example 1 ── 最简：AR，fp32，A0=10000，R0=2048

`axisNum=2` → `isTailR = true`，UB 视角 = AR，最内 R 是 burst 尾轴。

### §5 UB 切分

#### Step 1：定 aSplit / aUbFactor

```
totalA       = 10000
atmp         = min(MAX_INNER_A_INIT_ELEM=128, CeilDiv(10000, 48)=209) = 128

# 5.1.2 climb
aSplit       = LastA = 0   (只有一根 A)
innerAProd   = innerAProdAlign = 1
while 条件「还有更外 A」假，循环不进
aUbFactor    = CeilDiv(128, 1) = 128, capped by axisShape[0]=10000 → 128
aUbFactorAlign = 128  (aSplit 仍在最内 A=0，但 tail R，A 不是 burst 尾轴 → 不补)
```

> 这里 `aSplit == LastA` 且 `isTailR == true`，按 §5.1.2 第二条分支：A 不是 burst 尾轴，`aUbFactorAlign = aUbFactor`。

#### Step 2：定 rSplit / rUbFactor

```
aUnit        = aUbFactorAlign × innerAProdAlign = 128 × 1 = 128
outBytes     = bytesPerAOut × aUnit = 4 × 128 = 512
r.i_max      = (180224 - 512) / (128 × 16) = 179712 / 2048 = 87.75 → 87

# 5.2b climb
rSplit       = LastR = 1
innerRProd   = innerRProdAlign = 1
while「还有更外 R」假，循环不进

# 5.2c
rUbFactor    = 87 / 1 = 87, capped by axisShape[1]=2048 → 87
# isTailR=true && rSplit==LastR && rUbFactor(87) < axisShape[rSplit](2048) → FloorAlign
rUbFactor    = FloorAlign(87, blockSize/sizeof(D_T)=8) = 80
```

#### Step 3：R 不全载（rUbFactor=80 < 2048），不进 §5.3

### §6 多核切分

```
# 6.1 选轴：从外向内，找累积 A 积 ≥ coreNum 的第一根
i=0: A0=10000 ≥ 48 ✓ → aBlkSplitAxisIdx = 0

# 6.2 算 factor
outerAProd   = 1                     (i<0 没有 A)
coreNum_eff  = max(1, 48/1) = 48
aBlkFactor   = CeilDiv(10000, 48) = 209
# aBlkSplitAxisIdx==aSplitAxisIdx（都是 0）→ 同根约束
aBlkFactor   = max(209, aUbFactor=128) = 209

usedCoreNum  = 1 × CeilDiv(10000, 209) = 48
             = min(48, 48) = 48
```

### 结果汇总

| 字段 | 值 |
|------|----|
| `isTailR` | 1 |
| `aSplitAxisIdx / rSplitAxisIdx` | 0 / 1 |
| `aUbFactor / aUbFactorAlign` | 128 / 128 |
| `rUbFactor` | 80 |
| `innerAProd / innerAProdAlign` | 1 / 1 |
| `innerRProd / innerRProdAlign` | 1 / 1 |
| `aBlkSplitAxisIdx` | 0 |
| `aBlkFactor` | 209 |
| `usedCoreNum` | 48 |
| `rLoopCntTotal` | `1 × CeilDiv(2048, 80) = 26` |

> **观察**：单 R 轴 + tail R 时，FloorAlign 让 rUbFactor 从 87→80，损失 8 元素；好处是每个 chunk 在 LastR 方向严格 block 整数倍，DataCopyPad burst 不用补尾。

---

## Example 2 ── 多轴 climbing：ARAR，fp16，A0=64，R0=4，A1=128，R1=11

`axisNum=4` → `isTailR = true`，UB 视角 = AR，最内 R=R1 是 burst 尾轴。**fp16 + R1=11 不齐**，触发最内 R 的 CeilAlign。

### §5 UB 切分

#### Step 1：定 aSplit / aUbFactor

```
totalA       = 64 × 128 = 8192
atmp         = min(256, CeilDiv(8192, 48)=171) = 171

# 5.1.2 climb（从 LastA=2 向外）
innerAProd   = innerAProdAlign = 1
aSplit       = 2  (A1)

iter 1: axisShape[2] × innerAProdAlign = 128 × 1 = 128 < 171, 还有更外 A
  # aSplit(2)==LastA(2) && !isTailR(=false)? false → else 分支（tail R 下 A 不是 burst 尾）
  innerAProdAlign *= 128 = 128
  innerAProd      *= 128 = 128
  aSplit          = 0  (A0)

iter 2: axisShape[0] × innerAProdAlign = 64 × 128 = 8192, 不 < 171 → 退出

aUbFactor      = CeilDiv(171, 128) = 2, min(2, 64) = 2
aUbFactorAlign = 2          # aSplit 已外移到 A0，按 §5.1.2「中间维度无需对齐」
innerAProd     = innerAProdAlign = 128
```

#### Step 2：定 rSplit / rUbFactor

```
aUnit        = 2 × 128 = 256
outBytes     = 2 × 256 = 512
r.i_max      = (180224 - 512) / (256 × 12) = 179712 / 3072 = 58.5 → 58

# 5.2b climb（从 LastR=3 向外）
innerRProd   = innerRProdAlign = 1
rSplit       = 3  (R1)

iter 1: axisShape[3] × innerRProdAlign = 11 × 1 = 11 ≤ 58, 还有更外 R
  # rSplit(3)==LastR(3) && isTailR(=true)? true → CeilAlign 分支
  innerRProdAlign *= CeilAlign(11, blockSize/sizeof(D_T)=16) = 16
  innerRProd      *= 11
  rSplit          = 1  (R0)

iter 2: axisShape[1] × innerRProdAlign = 4 × 16 = 64, 不 ≤ 58 → 退出

# 5.2c
rUbFactor      = 58 / 16 = 3, min(3, axisShape[1]=4) = 3
# isTailR=true && rSplit==LastR? false (rSplit=1, LastR=3) → 跳过 FloorAlign
innerRProd     = 11
innerRProdAlign = 16
```

#### Step 3：R 不全载（rUbFactor=3 < 4 且 rSplit!=最外 R），不进

### §6 多核切分

```
# 6.1 选轴
i=0: A0=64 ≥ 48 ✓ → aBlkSplitAxisIdx = 0

# 6.2 算 factor
outerAProd   = 1
coreNum_eff  = 48
aBlkFactor   = CeilDiv(64, 48) = 2
# aBlkSplitAxisIdx(0)==aSplitAxisIdx(0) → 同根
aBlkFactor   = max(2, aUbFactor=2) = 2

usedCoreNum  = 1 × CeilDiv(64, 2) = 32   # 降核：32 个核工作，16 个 idle
             = min(32, 48) = 32
```

> **观察**：A0=64 略大于 coreNum=48，CeilDiv 一定向上取整到 2，结果只用 32 核。这是 normal 模板"小 shape 降核"的典型表现。

### 结果汇总

| 字段 | 值 |
|------|----|
| `isTailR` | 1 |
| `aSplit / rSplit` | 0 / 1 |
| `aUbFactor / aUbFactorAlign` | 2 / 2 |
| `rUbFactor` | 3 |
| `innerAProd / innerAProdAlign` | 128 / 128 |
| `innerRProd / innerRProdAlign` | 11 / 16 |
| `aBlkSplit` | 0 |
| `aBlkFactor / usedCoreNum` | 2 / 32 |
| `rLoopCntTotal` | `4 × CeilDiv(4, 3) = 4 × 2 = 8` |

> **关键检查（actual vs Align）**：`innerRProd=11` 用于 CopyOut/形状语义；`innerRProdAlign=16` 用于 UB 预算/srcStride/ReduceSum srcShape 内层维度。差 5 个元素的 padding 区由 §11.1 ClearPadVf 清 0。

---

## Example 3 ── 极小尾 A + 跨轴多核：ARARA，fp16，A0=32，R0=64，A1=8，R1=64，A2=3

`axisNum=5` → `isTailR = false`，UB 视角 = RA，最内 A=A2 是 burst 尾轴。**fp16 + A2=3 比一个 block 还小**，触发 §5.1.2 的"极小尾 A"分支。

### §5 UB 切分

#### Step 1：定 aSplit / aUbFactor

```
# tail A 分支：atmp 不带多核下界
atmp         = MAX_INNER_A_INIT_ELEM = 256

# 5.1.2 climb（从 LastA=4 向外）
innerAProd   = innerAProdAlign = 1
aSplit       = 4  (A2)

iter 1: axisShape[4] × innerAProdAlign = 3 × 1 = 3 < 256, 还有更外 A
  # aSplit(4)==LastA(4) && !isTailR(=true)? true → CeilAlign 分支（极小尾 A 触发）
  innerAProdAlign *= CeilAlign(3, blockSize/sizeof(D_T)=16) = 16
  innerAProd      *= 3
  aSplit          = 2  (A1)

iter 2: axisShape[2] × innerAProdAlign = 8 × 16 = 128 < 256, 还有更外 A
  # aSplit(2)==LastA(4)? false → else 分支
  innerAProdAlign *= 8 = 128
  innerAProd      *= 8 = 24
  aSplit          = 0  (A0)

iter 3: axisShape[0] × innerAProdAlign = 32 × 128 = 4096, 不 < 256 → 退出

aUbFactor      = CeilDiv(256, 128) = 2, min(2, 32) = 2
aUbFactorAlign = 2          # aSplit 已外移到 A0
innerAProd     = 24  (= 3 × 8)
innerAProdAlign = 128 (= 16 × 8)
```

> 注意 `innerAProd ≠ innerAProdAlign`（24 vs 128）：A2 的 3 个有效元素与 13 个 padding 元素的差异，必须保留两套字段（详见 §5.4 末尾）。

#### Step 2：定 rSplit / rUbFactor

```
aUnit        = 2 × 128 = 256
outBytes     = 2 × 256 = 512
r.i_max      = (180224 - 512) / (256 × 12) = 58.5 → 58

# 5.2b climb（从 LastR=3 向外）
innerRProd   = innerRProdAlign = 1
rSplit       = 3  (R1)

iter 1: axisShape[3] × innerRProdAlign = 64 × 1 = 64, 不 ≤ 58 → 立即退出

# 5.2c
rUbFactor      = 58 / 1 = 58, min(58, 64) = 58
# isTailR=false → 跳过 FloorAlign
```

#### Step 3：R 不全载（rUbFactor=58 < 64），不进

### §6 多核切分

```
# 6.1 选轴：A0=32 < 48，A0 单独不够
i=0: A0=32 ≥ 48? false
i=2: A0 × A1 = 32 × 8 = 256 ≥ 48? true → aBlkSplitAxisIdx = 2

# 6.2 算 factor
outerAProd   = 32             (i<2 的 A 轴：A0=32)
coreNum_eff  = max(1, 48/32) = 1
aBlkFactor   = CeilDiv(8, 1) = 8
# aBlkSplitAxisIdx(2) != aSplitAxisIdx(0) → 不约束 max(., aUbFactor)

usedCoreNum  = 32 × CeilDiv(8, 8) = 32
             = min(32, 48) = 32
```

> **跨轴多核**：aBlk 切 A1，但 A0 整根都跑外层 → 每核固定一个 A0 idx + A1 上整段（这里 aBlkFactor=8 = 整根 A1）。

### 结果汇总

| 字段 | 值 |
|------|----|
| `isTailR` | 0 |
| `aSplit / rSplit` | 0 / 3 |
| `aUbFactor / aUbFactorAlign` | 2 / 2 |
| `rUbFactor` | 58 |
| `innerAProd / innerAProdAlign` | **24 / 128** |
| `innerRProd / innerRProdAlign` | 1 / 1 |
| `aBlkSplit / aBlkFactor / usedCore` | 2 / 8 / 32 |
| `rLoopCntTotal` | `64 × CeilDiv(64, 58) = 64 × 2 = 128` |

> **观察**：极小尾 A=3 fp16 时 `innerAProdAlign` 把单 A2 的 1 元素吃成 16 元素，UB 占用是真实数据的 ~5.3 倍，但 cacheBuf 只看 `aUbFactorAlign × innerAProdAlign × sizeof(float) × cacheCount`，不直接受 padding 影响。

---

## Example 4 ── R 全载 → 回头扩 A：ARA，fp32，A0=512，R0=8，A1=8

`axisNum=3` → `isTailR = false`，UB 视角 = RA。**totalR=8 很小**，会触发 §5.3 的"R 全载、扩 A"分支。

### §5 UB 切分

#### Step 1：定 aSplit / aUbFactor（初值）

```
atmp         = MAX_INNER_A_INIT_ELEM = 128

# 5.1.2 climb（从 LastA=2 向外）
innerAProd   = innerAProdAlign = 1
aSplit       = 2  (A1)

iter 1: axisShape[2] × innerAProdAlign = 8 × 1 = 8 < 128, 还有更外 A
  # aSplit==LastA && !isTailR → CeilAlign 分支
  innerAProdAlign *= CeilAlign(8, 8) = 8   # 已对齐
  innerAProd      *= 8
  aSplit          = 0

iter 2: axisShape[0] × innerAProdAlign = 512 × 8 = 4096, 不 < 128 → 退出

aUbFactor      = CeilDiv(128, 8) = 16, min(16, 512) = 16
aUbFactorAlign = 16  (aSplit 外移)
innerAProd     = innerAProdAlign = 8
```

#### Step 2：定 rSplit / rUbFactor

```
aUnit        = 16 × 8 = 128
outBytes     = 4 × 128 = 512
r.i_max      = (180224 - 512) / (128 × 16) = 179712 / 2048 = 87.75 → 87

# 5.2b
rSplit       = 1  (R0=8), 没有更外 R → 立即退出

# 5.2c
rUbFactor    = 87, min(87, 8) = 8       # 取整根 R
# rUbFactor == axisShape[rSplit] → 跳过 FloorAlign（避免被打成 0）
```

#### Step 3：R 全载、扩 A

```
# rUbFactor(8) == axisShape[rSplit=1](8) && 没有更外 R → 触发扩 A
unit         = aTotal × 8 × 1 = 8 aTotal

# §5.3 反解 atmp_new：bytesPerRElem × unit + bytesPerAOut × aTotal ≤ ubAvailable
# 16 × 8 aTotal + 4 × aTotal = 132 aTotal ≤ 180224
# aTotal ≤ 1365.3 → atmp_new = 1365
atmp_new     = min(1365, totalA=4096) = 1365

# 当前 aUbFactor × innerAProdAlign = 16 × 8 = 128 < 1365 → 重做 5.1.2
innerAProd   = innerAProdAlign = 1
aSplit       = 2

iter 1: 8 × 1 = 8 < 1365 → innerAProdAlign *= 8, aSplit = 0
iter 2: 512 × 8 = 4096, 不 < 1365 → 退出

aUbFactor      = CeilDiv(1365, 8) = 171, min(171, 512) = 171
aUbFactorAlign = 171  (按 §5.1.2「中间维度无需对齐」)
```

**Budget 复核**（必做）：

```
aTotal       = 171 × 8 = 1368
unit         = 1368 × 8 × 1 = 10944
budget       = 16 × 10944 + 4 × 1368
             = 175104 + 5472 = 180576

# 180576 > 180224，超出 352 B
```

> CeilDiv 上调会让 aTotal 比 atmp_new 多 BS-1 个元素（这里多 3 → unit 多 24 → budget 多 16×24+4×3 = 396 B 量级）。两种处理方式：
> 1. **保守**：用 `aUbFactor = FloorDiv(1365, 8) = 170`，aTotal=1360，复核 budget=179296 ≤ 180224 ✓
> 2. **激进**：按 §5.3 字面 CeilDiv，依赖 ubSize 真实余量（实际平台 ubSize 通常含安全 margin）
>
> 推荐保守方案。本例后续用 `aUbFactor = 170` 继续。

**cacheBuf 硬约束复核**（§5.3 末尾）：

```
rLoopCntTotal = 1 × CeilDiv(8, 8) = 1 → cacheCount = 1
cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float)
= 1 × 170 × 8 × 4 = 5440 B ≤ 16384 B ✓
```

### §6 多核切分

```
# 6.1 选轴
i=0: A0=512 ≥ 48 ✓ → aBlkSplitAxisIdx = 0

# 6.2 算 factor
outerAProd   = 1
coreNum_eff  = 48
aBlkFactor   = CeilDiv(512, 48) = 11
# aBlkSplit(0)==aSplit(0) → 同根：max(11, aUbFactor=170) = 170
aBlkFactor   = 170

usedCoreNum  = 1 × CeilDiv(512, 170) = 4    # 严重降核
             = min(4, 48) = 4
```

> **观察**：扩 A 让 aUbFactor 长到 170，同根约束把 aBlkFactor 也顶到 170，导致只用 4 核。这是 §5.3 扩 A 与 §6.2 多核的隐性冲突。
>
> **缓解策略**（设计文档未明写、实现可考虑）：扩 A 之前用 `max(MAX_INNER_A_INIT_ELEM/sizeof(D_T), CeilDiv(totalA, coreNum))` 作为 atmp_new 的二次上界，避免吃满 UB 后并行度归零。本例若 atmp_new 限到 CeilDiv(4096, 48)=86 ≤ 128 → 跳过扩 A，保持 aUbFactor=16、usedCore=48。哪种更优需性能测试拍板。

### 结果汇总（保守扩 A 版本）

| 字段 | 值 |
|------|----|
| `isTailR` | 0 |
| `aSplit / rSplit` | 0 / 1 |
| `aUbFactor / aUbFactorAlign` | 170 / 170 |
| `rUbFactor` | 8 (全载) |
| `innerAProd / innerAProdAlign` | 8 / 8 |
| `aBlkSplit / aBlkFactor / usedCore` | 0 / 170 / 4 |
| `rLoopCntTotal` | 1 |

> **关键**：rLoopCntTotal=1 意味着 cache tree 单层；扩 A 把 UB 余量全给 A，外层 R loop 没有，二分累加退化为「单次累加 + DoCaching」。

---

## 总结：4 个例子覆盖的规则点

| 规则点 | Ex1 (AR) | Ex2 (ARAR) | Ex3 (ARARA) | Ex4 (ARA) |
|--------|---------|------------|-------------|-----------|
| tail R / tail A | tail R | tail R | tail A | tail A |
| atmp 取多核下界 | ✓ (clamp by 128) | ✓ (clamp by 171) | — | — |
| §5.1.2 inner-A climb | 不进 | 进 1 次 | 进 2 次 | 进 1 次 |
| 极小尾 A CeilAlign | — | — | ✓ (3→16) | — |
| §5.2 inner-R climb | 不进 | 进 1 次 | 不进 | 不进 |
| tail R LastR CeilAlign | — | ✓ (11→16) | — | — |
| FloorAlign rUbFactor | ✓ (87→80) | — | — | 跳过 (R 全载) |
| §5.3 扩 A | — | — | — | ✓ |
| §6.1 同根多核 | ✓ | ✓ | — | ✓ |
| §6.1 跨轴多核 | — | — | ✓ | — |
| 降核 | — | ✓ (32/48) | ✓ (32/48) | ✓ (4/48) |

---

## 附：常见踩坑速查

1. **CeilDiv 与 UB budget 的边界**（Ex4）：§5.3 字面用 CeilDiv，aTotal 可能多出 BS-1 元素。保守用 FloorDiv 更安全。
2. **`innerAProd` vs `innerAProdAlign`**（Ex3）：24 / 128 这种 5 倍差距下，CopyOut 用 actual、UB 预算用 Align，混用必错。
3. **rUbFactor 等于整根 R 时跳过 FloorAlign**（Ex4）：fp32+R=8 时 FloorAlign(8, 8)=8 没事；fp16+R=8 时 FloorAlign(8, 16)=0，直接打零。设计文档 §5.2 已守卫 `rUbFactor < axisShape[rSplit]` 条件，必须照做。
4. **同根 aBlkFactor=max(., aUbFactor) 的副作用**（Ex4）：扩 A 后 aUbFactor 暴涨会拖死并行度。性能敏感场景需要二次约束。
5. **跨轴多核 outerAProd 的乘法效应**（Ex3）：A0=32 看似单独不够，但和 A1 联合贡献后多核就成立——遍历顺序「累积乘积」是关键。
