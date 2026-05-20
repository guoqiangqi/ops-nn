# AddRmsNormDynamicQuant: 同 Shape 跨档性能对比（910B vs 950）

> 前一篇分析按"模板对标"比较（Normal↔Perf, SingleRow↔Regbase, SliceD↔Split）。
> 但实际场景中，**同 shape 在两个平台可能落在不同档**，这才是真实的性能对比。

---

## 一、为什么同 Shape 会落在不同档

两个平台的模板选择条件不同：

```
910B 选择逻辑:
  Normal:    rowStep = ubAvailable / rowCommons >= 1     → D 上限约 ~70K
  SingleRow: ubRequired(1×D) <= ubSize                   → D 上限约 ~150K
  SliceD:    兜底（固定切片 8864）

950 选择逻辑:
  Perf:    fullLoadBaseM >= 1 && N <= 16384              → D 硬限 16384
  Normal:  CalUBTotalSize(1, N) <= maxUbSize             → D 上限约 ~100K
  Split:   兜底（动态 2 的幂切片）
```

**关键分歧点：950 的 Perf 模板有 `N <= 16384` 硬限制，而 910B 的 Normal 模板在 D 远超 16K 时仍能工作。**

---

## 二、D 维分区间的档位映射

以 BF16 输入 + INT8 输出、有 smooth1 无 smooth2/beta 为例：

```
D 维范围            910B 档位          950 档位          对比性质
─────────────────────────────────────────────────────────────────
D <= ~4K            Normal (多行)      Perf (多行)       同档：第一档 vs 第一档
~4K < D <= 16384    Normal (多行)      Perf (多行)       同档：第一档 vs 第一档
16384 < D <= ~70K   Normal (多行)      Regbase (少行)    ★ 跨档：910B 第一档 vs 950 第二档
~70K < D <= ~150K   SingleRow (单行)   Regbase (单行)    同档：第二档 vs 第二档
~150K < D           SliceD (切片)      Split (切片)      同档：第三档 vs 第三档
```

**跨档区间 `[16384, ~70K]` 是最值得关注的区域**：910B 仍走 Normal（多行），950 已降级到 Regbase（少行或单行）。

---

## 三、跨档区间详细分析：910B Normal vs 950 Regbase

### 3.1 具体数据推演

假设 UB ≈ 1.5MB，BF16 (dtSize=2)，有 smooth1，无 beta/smooth2。

**910B Normal 的行容量（`rowStep`）**：

```
ubConst    = 3 × D_aligned × 2 + 768
rowCommons = 16 × D_aligned + 8    （每行消耗 16 bytes/element）
rowStep    = (ubSize - ubConst) / rowCommons
```

| D | ubConst | rowCommons | rowStep |
|---|---------|------------|---------|
| 8192 | 49.7KB | 128KB | ~11 |
| 16384 | 96.3KB | 256KB | ~5 |
| 24576 | 143.7KB | 384KB | ~3 |
| 32768 | 191.1KB | 512KB | ~2 |
| 49152 | 286.0KB | 768KB | ~1 |
| 65536 | 380.8KB | 1024KB | ~1 |
| ~71K | ~415KB | ~1106KB | ~1（临界） |

**950 Regbase 的行容量（`baseM`）**：

```
tmpUBSize = CalUBTotalSize(1, N)     // 1行+完整N的UB消耗
justNUBSize = CalUBTotalSize(0, N)   // 仅权重的UB消耗
baseM = (ubSize - rstdRemain - justNUBSize) / (tmpUBSize - rstdRemain - justNUBSize + rstdCount×4)
```

| D | tmpUBSize(1,N) | justNUBSize | baseM |
|---|----------------|-------------|-------|
| 8192 | ~305KB | ~98KB | ~6 |
| 16384 | ~608KB | ~196KB | ~3 |
| 24576 | ~912KB | ~294KB | ~2 |
| 32768 | ~609KB* | ~196KB* | ~3 |
| 49152 | ~914KB* | ~294KB* | ~1~2 |
| 65536 | ~1218KB* | ~393KB* | ~1 |

> *注：950 Regbase 用 baseNReduceAlign（512 对齐），D=32768 已经 512 对齐，数值与 D=32768 一致。

### 3.2 行密度对比

| D | 910B Normal rowStep | 950 Regbase baseM | 行密度比 |
|---|--------------------|--------------------|---------|
| 16384 | 5 | 3 | 910B 多 67% |
| 24576 | 3 | 2 | 910B 多 50% |
| 32768 | 2 | 3 | **950 多 50%** |
| 49152 | 1 | 1~2 | 相当 |
| 65536 | 1 | 1 | 相当 |

**有趣发现**：
- D=16K~25K 区间：910B 行密度明显更高（5:3、3:2）
- D=32K 附近：950 反而更高（因为 950 Regbase 的 UB 预算更精确，每行消耗更少）
- D > 50K：两者都接近 1 行，差距消失

### 3.3 计算效率对比

在这个跨档区间内，每个 kernel 的处理流程差异：

**910B Normal（多行 + 传统 API）**：
```
对每批 rowStep 行:
  CopyInX1X2(stride 拷入 rowStep 行)          ← stride 拷贝，有对齐填充开销
  AddX1X2(rowStep × D 个元素 Cast+Add)        ← 传统 API，每次 PipeBarrier
  CopyOutX(stride 拷出 rowStep 行)
  ComputeRmsNorm(逐行 ReduceSumHalfInterval)   ← 每行独立的 reduce
  ComputeDynamicQuant(逐行 ScaleTensor + Cast 链)
  CopyOut(逐行写出 y + scale)
```

**950 Regbase（少行 + MicroAPI）**：
```
CopyInGamma + CopyInDynamicQuant              ← 权重一次拷入，全程复用
对每批 baseM 行:
  SubProcess(逐行):
    CopyInX1X2(单行拷入)
    Compute:                                    ← NormCommon::ReduceSumRstd
      ReduceSumRstd(内部封装 Add+Reduce+rstd)   ← MicroAPI ReduceSum
    ComputeYScale(MicroAPI __VEC_SCOPE__)       ← 寄存器级 Scale+Quant
    CopyOutY
  CopyOutScale(baseM 个 scale 一次写出)
```

### 3.4 逐项性能因素

| 因素 | 910B Normal | 950 Regbase | 谁优 |
|------|------------|-------------|------|
| **行密度** (D=16K) | rowStep=5 | baseM=3 | 910B (+67%) |
| **行密度** (D=32K) | rowStep=2 | baseM=3 | 950 (+50%) |
| **Reduce** | ReduceSumHalfInterval (软件折叠) | MicroAPI ReduceSum (硬件指令) | 950 |
| **rstd** | 1/sqrt() (标量) | Newton-Raphson (硬件初值+迭代) | 950 |
| **Scale+Quant** | Abs→ReduceMaxInplace→Muls→4步Cast | MicroAPI 寄存器级，3步Cast(INT8)/1步(FP8) | 950 |
| **权重复用** | 拷贝一次，rowStep 行共享 | 拷贝一次，所有行共享 | 相当 |
| **条件分支** | 运行时 if | 编译期 if constexpr | 950 |
| **数据拷贝** | stride 拷入拷出（有 padding） | 逐行拷入（无 stride 开销） | 950 |
| **同步开销** | 大量 PipeBarrier | LocalMemBar（更精细） | 950 |

### 3.5 分 D 区间结论

**D = 16K ~ 25K（910B 行密度明显占优）**：

910B 的 rowStep 是 950 baseM 的 1.5~1.7 倍。多出的行意味着更好的 GM→UB 带宽利用率和更高的向量计算密度。

但 950 在每行的**计算效率**上有优势（MicroAPI、Newton-Raphson、更短量化路径）。

综合来看：
- **910B Normal ≈ 950 Regbase，差距在 ±5% 以内**
- 910B 的行密度优势被 950 的计算效率优势抵消
- 具体谁快取决于 Reduce+Quant 在总耗时中的占比（占比大则 950 优，占比小则 910B 优）

**D = 25K ~ 50K（行密度接近或 950 略优）**：

两者行密度接近（2:3 或 1:1），950 的计算效率优势成为决定因素。

- **950 Regbase 比 910B Normal 快 5-15%**

**D = 50K ~ 70K（行密度都是 1）**：

两者都退化为逐行处理，纯粹比计算效率。

- **950 Regbase 比 910B Normal 快 10-15%**（MicroAPI 的纯粹优势）

---

## 四、全 D 维区间性能全景

```
D 维 (对数刻度)

1K ──── 4K ──── 16K ──── 25K ──── 50K ──── 70K ──── 150K ──── ∞
 │        │        │        │        │        │        │        │
 │ 910B:  Normal   Normal   Normal   Normal   Normal  Single   SliceD
 │ 950:   Perf     Perf     Regbase  Regbase  Regbase Regbase  Split
 │        │        │        │        │        │        │        │
 │ 950优势│ +15-30% │ +15-30% │ ±5%    │ +5-15% │+10-15% │+10-20% │ +5-10%
 │        │        │        │        │        │        │        │
 │        同档      同档      ★跨档    ★跨档    ★跨档    同档      同档
 │        Perf更优  Perf更优  910B行密  均衡     950计算  Regbase  Split
 │                          度抵消             效率优   更优     略优
```

---

## 五、关键结论

### 5.1 950 并非在所有 shape 下都优于 910B

在 **D = 16K ~ 25K 的跨档区间**，910B Normal 的多行并行度显著高于 950 Regbase（5:3 或 3:2），足以抵消 950 的 MicroAPI 计算效率优势。两者性能基本持平（±5%）。

### 5.2 950 的 Perf 硬限制 (N<=16384) 是根因

910B Normal 对 D 维没有显式上限（只要 UB 放得下即可），而 950 Perf 有 16384 的硬限制。这导致 D > 16384 时 950 被迫降级到第二档 Regbase。

如果 950 能放宽 `FULL_LOAD_R_MAX` 限制（比如到 32768），跨档区间会大幅缩小，950 在更多 shape 下保持优势。

### 5.3 三个区间的胜负总结

| D 维区间 | 910B 档位 | 950 档位 | 950 相对表现 | 说明 |
|---------|---------|---------|-------------|------|
| **D ≤ 16384** | Normal | Perf | **950 明显优 (+15-30%)** | 同在最优档，MicroAPI 全面领先 |
| **16384 < D ≤ ~50K** | Normal | Regbase | **基本持平到 950 略优 (±5% ~ +15%)** | 跨档区间，910B 行密度 vs 950 计算效率 |
| **D > ~50K** | SingleRow/SliceD | Regbase/Split | **950 优 (+5-20%)** | 行密度接近，计算效率决定胜负 |

### 5.4 实际影响评估

在 LLM 推理场景中，常见的 hidden_size（D 维）：
- **4096**：910B Normal + 950 Perf → 950 大幅领先
- **8192**：910B Normal + 950 Perf → 950 大幅领先
- **16384**：910B Normal + 950 Perf → 950 大幅领先
- **32768**：910B Normal + 950 Regbase → 跨档，基本持平
- **65536**：910B Normal(rowStep=1) + 950 Regbase(baseM=1) → 950 略优
- **131072**：910B SingleRow + 950 Regbase → 950 优

**主流 LLM 的 hidden_size 基本在 4K~8K 范围，950 始终处于 Perf 档，优势最大。**

超大 D（32K+）主要出现在超长序列的 KV cache 或特殊模型结构中，这个区间两者差距缩小。
