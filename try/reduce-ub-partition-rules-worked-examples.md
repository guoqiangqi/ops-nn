# Reduce UB Partition Worked Examples（基于 [[reduce-ub-partition-rules]] 推导）

本文按 [[reduce-ub-partition-rules]] §3.1 的两条复用判定 + §三/五 的 DB 策略，把 4 个有代表性的 pre-reduce 计算图一步步推到 UB 分配方案。配合 [[reduce-normal-pattern-design]] §5.0.1 / §5.0.3 的字段 (`N_pre_reuse / N_pre_parallel / unit / aTotal`) 使用。

---

## 0. 推导五步法

给定一段 `tmp = f(A, B, C, ...)` 的 reduce 输入计算图：

1. **画依赖图**：把 reduce 前 elewise 的所有中间变量与依赖链画出来。
2. **标生命周期**：对每个 preIn 输入，标出它"必须活着"的时间段（在哪几个 VF 之间需要保留）。判定标准：进入哪个 VF 时它的值还要被读取。
3. **识别并发 vs 串行**：
   - **并发活**：两路在同一时刻都被某个 VF 读 → 不能共享物理槽
   - **串行**：先用完释放，后用的接力进入 → 可以共享物理槽（**复用关系**）
4. **分配物理槽**：
   - 每条串行复用链 → 1 个**复用槽**，开 DB（[[reduce-ub-partition-rules]] §3.1 第三条）
   - 剩余无法接力进入复用槽的 preIn → 各占 1 个**并行槽**，不开 DB
5. **中间结果安置**：tmp1 / tmp2 这类 fp32 中间结果，借现成的 `tmpBuf` 主区或 vector reg 中转——**绝不**在 preIn 槽里 in-place（会阻止 DB 接力）。

代入 [[reduce-normal-pattern-design]] §5.0.3 公式：

```
unit   = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign
aTotal = aUbFactorAlign × innerAProdAlign

preIn 总占用 = (DB × N_pre_reuse + N_pre_parallel) × unit × sizeof(D_T)
其中 DB = 2，复用槽必开 DB，并行槽不开 DB
```

---

## Example 1：`(A+B) * (C*D)` —— 2 槽双复用

### 依赖图

```
A   B            C   D
 \ /              \ /
  +                ×
 t1                t2
   \              /
    \            /
       ×  →  tmpBuf[slot]（送 reduce）
       t4
```

### 生命周期

| 时段 | 活着的 preIn | 计算 |
|------|------------|------|
| T1 | A, B | `VF₁: t1 = A + B` → 落 tmpBuf[slot] |
| T2 | C, D | `VF₂: t2 = C × D`（reg）→ `tmpBuf[slot] *= t2` |

A、B 并发；C、D 并发；**A/B 与 C/D 串行**（T1 结束 A、B 释放，T2 才进 C、D）。

### 物理槽

| 槽 | 复用链 | DB | 理由 |
|----|-------|----|------|
| 槽 1 | A → C | ✅ | 串行复用，主链路流水 |
| 槽 2 | B → D | ✅ | 串行复用，主链路流水 |

t1 走 tmpBuf[slot]（本来就是 fp32 主+尾两份），t2 全程在 vector reg 里、跟乘法融合一个 VF 写回 tmpBuf。

### 预算

```
N_pre_reuse    = 2
N_pre_parallel = 0
preIn 总占用   = (2 × 2 + 0) × unit × sizeof(D_T) = 4 × unit × sizeof(D_T)
```

---

## Example 2：`(A*B) + (C*D)` —— 2 槽 + tmpBuf 累加

### 依赖图

```
A   B            C   D
 \ /              \ /
  ×                ×
 t1                t2
   \              /
    \            /
       +  →  tmpBuf[slot]（送 reduce）
       t4
```

最外层是加法，看似 t1、t2 都要并存（一起送入加法）。**但加法可以拆成"先把 t1 落 tmpBuf、再 += t2"**，于是 t1、t2 不需要同时活——回到与 Ex1 相同的串行结构。

### 生命周期

| 时段 | 活着的 preIn | 计算 |
|------|------------|------|
| T1 | A, B | `VF₁: tmpBuf[slot] = A × B` |
| T2 | C, D | `VF₂: tmpBuf[slot] += C × D`（融合 `Mul + Add` 一个 VF） |

A/B 与 C/D 仍串行。

### 物理槽

| 槽 | 复用链 | DB |
|----|-------|----|
| 槽 1 | A → C | ✅ |
| 槽 2 | B → D | ✅ |

### 预算

```
N_pre_reuse    = 2
N_pre_parallel = 0
preIn 总占用   = 4 × unit × sizeof(D_T)
```

**与 Ex1 字节数完全相同**——加法 vs 乘法不影响复用拓扑；真正决定结构的是"哪些路必须并发活才能算出一个中间结果"。本例靠 tmpBuf 中转把"看似并发"的 t1、t2 转成了"实际串行"的两段。

---

## Example 3：`(A+B) * ((C*D) + E)` —— 3 槽混合

### 依赖图

```
A   B        C   D
 \ /          \ /
  +            ×
 t1           t2     E
              \      /
               \    /
                 +
                 t3
   \             /
    \           /
       ×  →  tmpBuf[slot]
       t4
```

### 生命周期

| 时段 | 活着的 preIn | 计算 |
|------|------------|------|
| T1 | A, B | `VF₁: tmpBuf[slot] = A + B`（t1 落 tmpBuf） |
| T2 | C, D, E | `VF₂: regT3 = C × D + E; tmpBuf[slot] *= regT3` |

T2 阶段 **C、D、E 必须并发活**（一次 VF 算完 `(C*D)+E`），3 路同时在 UB。

A/B 释放后只剩 2 个槽可接 C/D/E 的 3 路 → 必须新开第 3 槽给 E。

### 物理槽

| 槽 | 复用链 | DB | 理由 |
|----|-------|----|------|
| 槽 1 | A → C | ✅ | 复用槽，主链路流水 |
| 槽 2 | B → D | ✅ | 复用槽，主链路流水 |
| 槽 3 | E（独占） | ❌ | 并行槽，无前置接力，DB 无收益 |

槽 3 在 T1 期间是闲置的（VF₁ 不读它），T2 进 E 用一次就走，没有"下一轮接力"可言——DB 拿不到流水重叠收益。

### 预算

```
N_pre_reuse    = 2     ← 槽 1 + 槽 2
N_pre_parallel = 1     ← 槽 3
preIn 总占用   = (2 × 2 + 1) × unit × sizeof(D_T) = 5 × unit × sizeof(D_T)
```

### 能否再省 1 槽？

理论：把 VF₂ 拆成两步——先 `regT2 = C*D` → 释放 C/D → `CopyIn E` 进槽 1 或槽 2（已空）→ `regT3 = regT2 + E` → `t4 = t1*t3`。

代价：
- VF₂ 切两段，中间插一次 MTE2 CopyIn E，**流水节奏被打碎**
- `regT2` 必须在两段 VF 间保留——vector reg 跨 VF 不保证存活，需要写回 UB 再读

**结论**：UB 紧张时可考虑，否则 +1 槽换更连贯的 VF 更划算。

---

## Example 4：SyncBatchNorm（对照例）

公式：`Σ count_all × (σ² + (μ − μ_g)²)`，4 路 preIn = `invert_std_all, count_all, mean_all, mean_broadcast`。

### 依赖图

```
invert_std_all → 1/x → x² → −ε → tmpBuf
mean_all ─┐
          ├─→ (μ−μg) → x² → += tmpBuf
mean_bc ──┘
count_all → ×= tmpBuf
```

### 生命周期

| 时段 | 活着的 preIn | 计算 |
|------|------------|------|
| T1 | invert_std_all | VF₁: `1/x → x² → −ε` → 落 tmpBuf |
| T2 | mean_all, mean_bc | VF₂: `(μ−μg)² → += tmpBuf`（**两路必须并发**） |
| T3 | count_all | VF₃: `tmpBuf ×= count_all` |

`invert_std_all` 与 `count_all` 串行（T1 → T3）；`mean_all` 与 `mean_bc` 并发（T2 内同一 VF）。

### 物理槽

| 槽 | 复用链 | DB | 理由 |
|----|-------|----|------|
| 槽 1 | invert_std_all → count_all | ✅ | 串行复用，主链路 |
| 槽 2 | mean_all（独占） | ❌ | 与 mean_bc 并发，无接力 |
| 槽 3 | mean_broadcast（独占） | ❌ | 与 mean_all 并发，无接力 |

### 预算

```
N_pre_reuse    = 1
N_pre_parallel = 2
preIn 总占用   = (2 × 1 + 2) × unit × sizeof(D_T) = 4 × unit × sizeof(D_T)
```

---

## 总结表

| 公式 | 物理槽 | N_pre_reuse | N_pre_parallel | preIn 总占用 | 关键决策 |
|------|-------|-------------|----------------|-------------|---------|
| `(A+B) * (C*D)` | 2 | 2 | 0 | `4 × unit × D_T` | A→C / B→D 双复用，都开 DB |
| `(A*B) + (C*D)` | 2 | 2 | 0 | `4 × unit × D_T` | 借 tmpBuf 累加，等价 Ex1 |
| `(A+B) * ((C*D)+E)` | 3 | 2 | 1 | `5 × unit × D_T` | E 必须并发活，独占一槽 |
| SBN `Σ cnt·(σ²+Δμ²)` | 3 | 1 | 2 | `4 × unit × D_T` | mean / mean_bc 并发占 2 槽 |

### 槽数公式

```
物理槽数 = preIn 输入数 − 可以接力的串行复用对数
```

### DB 公式

```
开 DB 的槽数 = 复用槽数（承载 ≥ 2 路串行的物理槽）
不开 DB 的槽数 = 并行槽数（仅承载 1 路）
```

---

## 推导陷阱

### 1. tmp1 / tmp2 不能 in-place 占 preIn 槽

中间结果是 fp32、preIn 槽是 D_T（可能 fp16/bf16），类型不匹配。即便 D_T=fp32，把 tmp 留在 preIn 槽会**阻止 DB 接力**——下一轮 CopyIn 没地方落。正确做法：tmp 走 tmpBuf 主区，或在 vector reg 里直接消费。

### 2. 加法 vs 乘法不影响复用拓扑

Ex1 (`+ outer`) 和 Ex2 (`× outer`) 拓扑相同——决定结构的是依赖图，不是运算符号。加法的好处只是"可分步累加"，能把"看似 t1+t2 并存"转成"先落 t1 再 += t2"。

### 3. 加法可以借 tmpBuf 累加；乘法不一定

`x + y` 拆成 `acc = x; acc += y` 是合法的；`x × y` 想拆成 `acc = x; acc *= y` 也合法，但若 y 还要先经过几层 VF 算出来，那 acc 在 y 计算期间一直占着 tmpBuf——可能挤掉别的 fp32 中间结果。Ex3 的 t1 (`A+B`) 就是先落 tmpBuf 再被 `*= regT3` 覆盖，能这么干是因为 t3 全程在 reg 里、不占 tmpBuf。

### 4. 多于 2 路的并发会逼出额外槽

Ex3 的 T2 阶段 C/D/E 三路并发，超过 Ex1/Ex2 的 2 路上限——必然多 1 个槽。**降低并发度**的常见技巧是把 VF 拆段（如 Ex3 末尾的"再省 1 槽"分析），代价是流水碎片化。一般保留并发结构、加槽更划算。

### 5. 并行槽数量看"同时活着的 preIn"，不是"参与同一 VF"

Ex3 的 E 不与 C/D 同槽不是因为它们在同一 VF 里——而是因为 E 与 C、D 在同一时段都被读。SBN 的 mean_all / mean_bc 同理。

### 6. cast 时机不影响槽数

D_T → fp32 的 cast 是 vector reg 内操作（[[Cast_regbase_detail]]），不占 UB 槽。生命周期分析按 D_T preIn 的搬入/释放节点算就行。

---

## 与其他知识的关联

- UB 五分类、DB 决策表、buffer 复用判定原则：[[reduce-ub-partition-rules]] §2 / §3 / §五
- `N_pre_reuse / N_pre_parallel / unit / aTotal` 抽象形式：[[reduce-normal-pattern-design]] §5.0.1 / §5.0.3
- tmpBuf 主+尾 2 份的 binary-accumulation 用途：[[reduce-bisection-algorithm]]
- 切分维度推导（aSplit / rSplit / aUbFactor / rUbFactor）：`tiling-worked-examples.md`（同目录，互补）
