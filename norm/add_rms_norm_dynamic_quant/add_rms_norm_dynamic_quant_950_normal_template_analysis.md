# AddRmsNormDynamicQuant 950 NORMAL 模板选中条件分析

## 一、问题背景

在 950 (Regbase) 平台上，`SetTilingParams()` 按优先级选择三档模板：

```
1. PERF (tilingType=2)   → 优先：全载多行，MicroAPI 二分累加
2. NORMAL (tilingType=0) → 次选：逐行处理，N 维完整不切 D
3. SPLIT (tilingType=1)  → 兜底：切 D 维 + workspace
```

前面分析全可选输入 (smoothScale1+2, beta) 时发现 NORMAL 永远不被选中。本文档从代码反推：**在什么配置和 shape 组合下 NORMAL 会被命中**。

---

## 二、分析条件

| 参数 | 值 |
|------|-----|
| 平台 | Ascend 950 (Regbase/Arch35) |
| totalCoreNum | 64 |
| maxUbSize | 253 KB = **259,072 bytes** |
| 输入 dtype | bfloat16 (dtSize = 2) |
| xDtypeAlignNum | 16 |
| xReduceAlignNum | 256 |

---

## 三、为什么模板选择只看 N，不看 M

模板选择逻辑在 `SetTilingParams()` 中：

```cpp
// 1. PERF
int64_t fullLoadBaseM = CalFullLoadBaseM(numN, tmpPower);  // 只传 numN
if (fullLoadBaseM >= 1 && numN <= FULL_LOAD_R_MAX) { ... }

// 2. NORMAL
tmpUBSize = CalUBTotalSize(1, numN);  // 只传 numN
if (tmpUBSize <= maxUbSize) { ... }

// 3. SPLIT
tmpUBSize = CalUBTotalSize(1, xReduceAlignNum, TILING_TYPE_SPILT);
if (tmpUBSize <= maxUbSize) { ... }
```

三个判断条件**都只依赖 numN**，与 numM 无关。numM 只影响：
- 分核数 `usedCoreNum`
- PERF 的 `baseM` 上限（`min(fullLoadBaseM, mPerCore)`）

因此以下分析中，M 维度不影响模板是否被选中，只列出有代表性的 (M, N) 组合。

---

## 四、PERF 与 NORMAL 的 UB 计算差异

这是理解 NORMAL 是否被选中的关键。

### 4.1 PERF 的 UB 模型 (`CalUsedSize`)

```
CalUsedSize(baseM=1):
  固定部分:
    gamma:                 A × 2              (baseNDtypeAlign, 16字节对齐)
    smoothScale1+2:        qbc × A × 2        (quantBufCnt × baseNDtypeAlign)
    beta:                  A × 2              (如果 hasBeta)
    ALIGN_SPACE:           1024

  每行部分:
    x1/x2/xout:            3 × A × 2          (baseNDtypeAlign, 16字节对齐)
    xoutTmp:               A × 4              (baseNDtypeAlign, 16字节对齐)
    y1 × 双缓冲:           B × 2              (baseNB8Align, 32字节对齐, DOUBLE_BUFFER=2)
    y1Tmp:                 C × 4              (baseNB32Align, 8字节对齐)
    y2 × 双缓冲:           B × 2              (仅 hasY2Scale2)
    Scale2 × 双缓冲:       32                 (仅 hasY2Scale2)
    xTmp:                  F × 4              (firstVcaddLength)

  行索引部分:
    rstd:                  2 × 8 × 4 = 64
    Scale1 × 双缓冲:       2 × 8 × 4 = 64
```

### 4.2 NORMAL 的 UB 模型 (`CalUBTotalSize`)

```
CalUBTotalSize(baseM=1, tilingType=NORMAL):
  固定部分:
    x1/x2/xout:            3 × R × 2          (baseNReduceAlign, 256字节对齐!)
    xoutTmp:               R × 4              (baseNReduceAlign, 256字节对齐!)
    reduceBuf:             4 × reduceSumBufLenAlign
    gamma:                 A × 2              (baseNDtypeAlign, 16字节对齐)
    smoothScale1+2:        qbc × A × 2        (baseNDtypeAlign, 16字节对齐)
    beta:                  A × 2              (如果 hasBeta)
    y1:                    B × 1              (单缓冲, 不是双缓冲)
    y1Tmp:                 C × 4
    y2:                    B × 1              (仅 hasY2Scale2)
    y2Tmp:                 C × 4              (仅 hasY2Scale2)

  行索引部分:
    rstd + scale1 + scale2: rstdCount × 8 × 4 = rstdCount × 32
```

### 4.3 关键差异对比

| 维度 | PERF | NORMAL | 影响 |
|------|------|--------|------|
| x1/x2/xout 对齐 | **16 字节** (baseNDtypeAlign) | **256 字节** (baseNReduceAlign) | NORMAL 更浪费 |
| y1 缓冲 | **双缓冲** (2×B) | **单缓冲** (1×B) | PERF 更浪费 |
| y2 缓冲 | **双缓冲** (2×B) | **单缓冲** (1×B) | PERF 更浪费 |
| Scale1 缓冲 | **双缓冲** (64) | 单份 (32) | PERF 更浪费 |
| Scale2 缓冲 | **双缓冲** (64) | 单份 (32) | PERF 更浪费 |
| xTmp | **有** (F×4) | **无** | PERF 更浪费 |
| reduceBuf | **无** | **有** (4×reduceAlign) | NORMAL 更浪费 |

**PERF 多用的部分**（NORMAL 不需要）：
```
= (B - 0)           // y1 双缓冲多出的一份
+ 32                // Scale1 双缓冲多出的一份
+ (B + 32)          // y2 + Scale2 双缓冲（仅 hasY2Scale2）
+ F × 4             // xTmp
≈ N + 544           （无 y2 时）
≈ 2N + 576          （有 y2 时）
```

**NORMAL 多用的部分**（PERF 不需要）：
```
= 10 × (R - A)      // x1/x2/xout/xoutTmp 用 256 对齐 vs 16 对齐
+ 4 × reduceAlign   // reduceBuf
≈ 10 × ~128 + ~256  （对齐跳变时）
≈ ~1536             （非跳变时接近 0）
```

---

## 五、分水岭：hasY2Scale2 决定 NORMAL 是否存在

### 5.1 无 smoothScale2 时（hasY2Scale2 = false）

PERF 双缓冲开销 ≈ N + 544（随 N 线性增长）
NORMAL 对齐浪费 ≈ ~1536（对齐跳变时脉冲式增长）

当 N 足够大时，PERF 的线性开销超过 NORMAL 的脉冲式浪费，出现 NORMAL 比 PERF 更省空间的区间。

**量化对比**（N ≈ 14,000，无 smooth 无 beta）：

| 项目 | PERF | NORMAL | 差值 |
|------|------|--------|------|
| x1/x2/xout (16对齐) | 10 × A = 142,880 | — | — |
| x1/x2/xout (256对齐) | — | 10 × R = 143,360 | NORMAL 多 480 |
| y1 双缓冲 vs 单缓冲 | 2 × B = 28,608 | B = 14,304 | PERF 多 14,304 |
| Scale1 双缓冲 | 64 | 32 | PERF 多 32 |
| xTmp | 512 | 0 | PERF 多 512 |
| reduceBuf | 0 | 256 | NORMAL 多 256 |
| **PERF 总计** | **253,696** | — | — |
| **NORMAL 总计** | — | **239,328** | — |
| **PERF - NORMAL** | — | — | **+14,368** |

**NORMAL 比 PERF 省 14,368 bytes** → 当 PERF 超限时 NORMAL 仍能放下。

### 5.2 有 smoothScale2 时（hasY2Scale2 = true）

PERF 双缓冲开销 ≈ 2N + 576（有 y2 双缓冲，多一倍）
NORMAL 对齐浪费 ≈ ~1536 + 10×(R-A) + 2B + 8C 额外

此时 NORMAL 的 y2/y2Tmp buffer 也参与 256 对齐浪费，加上 smoothScale 额外的 buffer，使得 NORMAL 的总开销**始终大于** PERF。

**量化对比**（N ≈ 14,000，smooth1+2 + beta）：

| 项目 | PERF | NORMAL | 差值 |
|------|------|--------|------|
| x1/x2/xout | 10 × 14,000 = 140,000 | 10 × 14,336 = 143,360 | NORMAL 多 3,360 |
| y1 + y2 双缓冲 | 4 × 14,000 = 56,000 | 2 × 14,000 = 28,000 | PERF 多 28,000 |
| smooth1+2 + beta | 8 × 14,000 = 112,000 | 8 × 14,000 = 112,000 | 0 |
| **PERF - NORMAL** | — | — | **-27,584** |

**PERF 比 NORMAL 省 27,584 bytes** → PERF 总是更优，NORMAL 永远不会被选中。

---

## 六、六种可选输入组合的完整扫描结果

### 扫描方法

对每种配置，扫描 N = 1 ~ 20,000，逐值判断：
1. PERF 是否通过（`fullLoadBaseM >= 1 && N <= 16384`）
2. NORMAL 是否通过（`CalUBTotalSize(1, N) ≤ 259,072`）
3. 找出 PERF 失败但 NORMAL 成功的窗口

### 结果汇总

| # | 可选输入组合 | quantBufCnt | hasY2Scale2 | hasBeta | PERF 极限 N | NORMAL 极限 N | NORMAL-only 窗口 | 窗口大小 |
|---|-------------|-------------|-------------|---------|------------|--------------|-----------------|---------|
| 1 | 无 smooth, 无 beta | 0 | false | false | 14,288 | 15,104 | **[14,289, 15,104]** | **816** |
| 2 | 仅 smoothScale1 | 1 | false | false | 12,864 | 13,568 | **[12,865, 13,568]** | **704** |
| 3 | smooth1+2, 无 beta | 2 | true | false | 10,720 | 9,920 | 无 | 0 |
| 4 | 仅 beta | 0 | false | true | 12,864 | 13,568 | **[12,865, 13,568]** | **704** |
| 5 | smooth1 + beta | 1 | false | true | 11,696 | 12,288 | **[11,697, 12,288]** | **592** |
| 6 | smooth1+2 + beta (全部) | 2 | true | true | 9,888 | 9,216 | 无 | 0 |

**规律**：
- **`hasY2Scale2 = false`**（无 smoothScale2）→ 有 NORMAL-only 窗口
- **`hasY2Scale2 = true`**（有 smoothScale2）→ 无 NORMAL-only 窗口

---

## 七、各配置的边界详情

### 7.1 无 smooth, 无 beta（窗口最大：816 个 N 值）

```
N ∈ [1, 14288]        → PERF
N ∈ [14289, 15104]    → NORMAL  ← 816 个 N 值
N ∈ [15105, +∞)       → SPLIT
```

边界值：

| N | ReduceAlign | DtypeAlign | PERF(1行) | NORMAL | 选模板 |
|---|------------|-----------|----------|--------|-------|
| 14,288 | 14,336 | 14,288 | 258,880 ✓ | 243,904 ✓ | PERF |
| **14,289** | 14,336 | 14,304 | **259,104 ✗** | 243,968 ✓ | **NORMAL** |
| 14,500 | 14,592 | 14,512 | 262,880 ✗ | 248,032 ✓ | NORMAL |
| **15,104** | 15,104 | 15,104 | 273,536 ✗ | 257,312 ✓ | **NORMAL** |
| 15,105 | 15,360 | 15,120 | 273,824 ✗ | **259,968 ✗** | **SPLIT** |

N=14,289 时 `DtypeAlign` 从 14,288 跳到 14,304（16字节对齐），PERF 超限 32 bytes。
N=15,105 时 `ReduceAlign` 从 15,104 跳到 15,360（256字节对齐），NORMAL 也超限。

### 7.2 仅 smoothScale1（窗口：704 个 N 值）

```
N ∈ [1, 12864]        → PERF
N ∈ [12865, 13568]    → NORMAL  ← 704 个 N 值
N ∈ [13569, +∞)       → SPLIT
```

边界值：

| N | PERF(1行) | NORMAL | 选模板 |
|---|----------|--------|-------|
| 12,864 | 258,944 ✓ | 246,816 ✓ | PERF |
| **12,865** | **259,264 ✗** | 246,944 ✓ | **NORMAL** |
| 13,568 | 273,024 ✗ | 258,304 ✓ | NORMAL |
| 13,569 | 273,344 ✗ | **260,992 ✗** | **SPLIT** |

### 7.3 仅 beta（窗口：704 个 N 值）

```
N ∈ [1, 12864]        → PERF
N ∈ [12865, 13568]    → NORMAL  ← 704 个 N 值
N ∈ [13569, +∞)       → SPLIT
```

与"仅 smoothScale1"完全相同的窗口。原因是 beta 和 smoothScale1 的 UB 开销结构相同（都是 1 个 `baseNDtypeAlign × dtSize` 的 buffer）。

### 7.4 smooth1 + beta（窗口：592 个 N 值）

```
N ∈ [1, 11696]        → PERF
N ∈ [11697, 12288]    → NORMAL  ← 592 个 N 值
N ∈ [12289, +∞)       → SPLIT
```

边界值：

| N | PERF(1行) | NORMAL | 选模板 |
|---|----------|--------|-------|
| 11,696 | 259,008 ✓ | 246,880 ✓ | PERF |
| **11,697** | **259,296 ✗** | 247,008 ✓ | **NORMAL** |
| 12,288 | 272,000 ✗ | 258,496 ✓ | NORMAL |
| 12,289 | 272,352 ✗ | **261,248 ✗** | **SPLIT** |

### 7.5 smooth1+2, 无 beta（无窗口）

```
N ∈ [1, 10720]        → PERF
N ∈ [10721, +∞)       → SPLIT
```

NORMAL 极限 N=9,920 < PERF 极限 N=10,720，所以 NORMAL 被完全覆盖。

### 7.6 smooth1+2 + beta（全部可选，无窗口）

```
N ∈ [1, 9888]         → PERF
N ∈ [9889, +∞)        → SPLIT
```

NORMAL 极限 N=9,216 < PERF 极限 N=9,888，NORMAL 被完全覆盖。（详见第九章分析）

---

## 八、具体 (M, N) 组合的模板选择示例

### 8.1 无 smooth 无 beta 配置下

| (M, N) | 模板 | baseM | baseN | useCore | mPerCore | 说明 |
|--------|------|-------|-------|---------|----------|------|
| (1, 14,000) | PERF | 1 | 14,000 | 1 | 1 | PERF 仍可 |
| (1, 14,289) | **NORMAL** | 大值 | 14,289 | 1 | 1 | 首次 NORMAL |
| (64, 14,500) | **NORMAL** | 大值 | 14,500 | 64 | 1 | |
| (1,024, 15,000) | **NORMAL** | 大值 | 15,000 | 64 | 16 | |
| (4,096, 15,104) | **NORMAL** | 大值 | 15,104 | 64 | 64 | NORMAL 极限 |
| (1, 15,105) | SPLIT | 1 | 8,192 | 1 | 1 | 转 SPLIT |

### 8.2 仅 smoothScale1 配置下

| (M, N) | 模板 | useCore | 说明 |
|--------|------|---------|------|
| (1, 12,864) | PERF | 1 | PERF 极限 |
| (64, 12,865) | **NORMAL** | 64 | 首次 NORMAL |
| (4,096, 13,568) | **NORMAL** | 64 | NORMAL 极限 |
| (1, 13,569) | SPLIT | 1 | 转 SPLIT |

### 8.3 全可选输入配置下（smooth1+2 + beta）

| (M, N) | 模板 | 说明 |
|--------|------|------|
| 任意 (M, N) | PERF 或 SPLIT | **NORMAL 永远不出现** |

---

## 九、窗口大小的影响因素

### 9.1 UB 大小的影响

以"无 smooth 无 beta"为例，不同 UB 大小下的窗口：

| UB 大小 | PERF 极限 | NORMAL 极限 | NORMAL-only 窗口 | 窗口大小 |
|---------|----------|------------|-----------------|---------|
| 200 KB | ~8,800 | ~9,400 | [8,801, 9,400] | ~600 |
| 253 KB | 14,288 | 15,104 | [14,289, 15,104] | **816** |
| 300 KB | ~17,200 | ~18,200 | [17,201, 18,200] | ~1,000 |
| 512 KB | >16,384 | >16,384 | **无**（PERF 受 R_MAX=16384 限制后两者同时超限） |

UB 越大，窗口越宽。但超过 512KB 时 PERF 受 `FULL_LOAD_R_MAX = 16384` 硬限制，窗口可能消失。

### 9.2 可选输入组合对窗口的压缩效应

以 UB=253KB 为基准：

```
无 smooth 无 beta:          窗口 816  (最宽)
仅 smooth1 或仅 beta:       窗口 704  (-112, 每个额外 buffer 压缩 ~112)
smooth1 + beta:             窗口 592  (-224)
smooth1+2:                  窗口 0    (hasY2Scale2 消灭窗口)
smooth1+2 + beta:           窗口 0    (hasY2Scale2 消灭窗口)
```

每个额外的 `baseNDtypeAlign × dtSize` buffer（smoothScale 或 beta）使窗口收窄约 100-120 个 N 值。而 `hasY2Scale2 = true` 直接消灭窗口。

---

## 十、代码层面的根本原因

### 10.1 PERF 和 NORMAL 使用不同的对齐粒度

```cpp
// PERF (CalFullLoadBaseM / CalUsedSize):
uint64_t baseNDtypeAlign = CeilAlign(baseN, tilingParams.xDtypeAlignNum);  // 16 字节
uint64_t baseNB8Align    = CeilAlign(baseN, static_cast<uint64_t>(BLOCK_SIZE));  // 32 字节
uint64_t baseNB32Align   = CeilAlign(baseN, static_cast<uint64_t>(B32_BLOCK_NUM));  // 8 字节

// NORMAL (CalUBTotalSize):
uint64_t baseNReduceAlign = CeilAlign(baseN, tilingParams.xReduceAlignNum);  // 256 字节!
```

x1/x2/xout 和 xoutTmp 这四个最大的 buffer：
- PERF 按 16 字节对齐：每行浪费 ≤ 15 bytes
- NORMAL 按 256 字节对齐：每行浪费 ≤ 255 bytes

这 4 个 buffer 共 10 个"单位"（6×dtypeSize + 4×float），对齐差异为 `10 × (R - A)` bytes。

### 10.2 PERF 的双缓冲是额外开销

```cpp
// PERF kernel (regbase_perf.h):
// y1 使用 DOUBLE_BUFFER=2
outQueueY1_   = DOUBLE_BUFFER × baseM × baseNB8Align × sizeof(T_Y);
outQueueScale1_ = DOUBLE_BUFFER × AlignB32(baseM) × sizeof(float);

// NORMAL kernel (regbase.h):
// y1 不使用双缓冲
outQueueY1_   = baseNB8Align × sizeof(T_Y);  // 单份
outQueueScale1_ = AlignB32(baseM) × sizeof(float);  // 单份
```

双缓冲让 PERF 的 y1 多占 `baseNB8Align` 字节。当 N 很大时（如 N=14,000），这个开销 = 14,000 bytes，远超 NORMAL 的 256 对齐浪费。

### 10.3 hasY2Scale2 翻倍了双缓冲开销

```cpp
if (tilingParams.hasY2Scale2) {
    // PERF 额外开销:
    mutilBaseM += DOUBLE_BUFFER * baseNB8Align * sizeof(int8_t);  // y2 双缓冲
    mutilBaseM += DOUBLE_BUFFER * sizeof(float);                   // Scale2 双缓冲

    // NORMAL 额外开销:
    totalSize += 1 * baseNB8Align * sizeof(int8_t);   // y2 单缓冲
    totalSize += 1 * baseNB32Align * sizeof(float);    // y2Tmp
}
```

有 y2 时：
- PERF 双缓冲开销 +N（y2 多一份）+ 32（Scale2 多一份）
- NORMAL y2Tmp 的 256 对齐浪费也增加
- 净效果：NORMAL 比 PERF 多浪费约 10N bytes，PERF 始终更优

---

## 十一、结论

### NORMAL 被选中的充要条件

```
hasY2Scale2 == false
AND
N ∈ (PERF极限, NORMAL极限]
即 PERF 因 16字节对齐跳变而超限，但 NORMAL 的 256字节对齐还没跳变
```

### 在 950 (253KB UB, bfloat16) 下的具体区间

| 可选输入 | NORMAL-only 窗口 | 典型 (M, N) |
|---------|-----------------|-------------|
| 无 smooth 无 beta | N ∈ **[14,289, 15,104]** | (1,14300), (64,14500), (4096,15104) |
| 仅 smooth1 | N ∈ **[12,865, 13,568]** | (1,13000), (64,13500), (4096,13568) |
| 仅 beta | N ∈ **[12,865, 13,568]** | (1,13000), (64,13500), (4096,13568) |
| smooth1 + beta | N ∈ **[11,697, 12,288]** | (1,12000), (64,12200), (4096,12288) |
| smooth1+2（任一 beta 状态） | **无** | — |

### 对性能的影响

NORMAL 模板在窗口内的表现：
- **优点**：不需要切 D 维，N 维完整处理，不需要 workspace
- **缺点**：逐行处理（baseM 公式估算但实际一次处理量可能小于 PERF），无双缓冲流水
- **性能排序**：PERF > NORMAL >> SPLIT

NORMAL 窗口的存在避免了在 [PERF极限, NORMAL极限] 区间直接掉到 SPLIT，是一个重要的性能缓冲区。
