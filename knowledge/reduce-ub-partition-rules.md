---
name: reduce-ub-partition-rules
description: Generic UB partitioning rules for reduce-type operators on Ascend NPU — buffer categorization, sizing, double-buffer policy, buffer reuse, and UB budget formulation. Reusable across any reduce/elewise+reduce operator.
type: reference
---

# Reduce 类算子 UB 划分通用规则（第一版）

本文沉淀 reduce 类算子（含 elewise + reduce 组合算子）在 UB 上的空间分配方法论，独立于具体算子。
适用前提：

- 数据流是 `CopyIn(pre) → 前置 elewise → ReduceSum → 后置 elewise → CopyOut`
- 沿 R 轴规约、保留 A 轴（即 RA 模式）；A=1 时退化为纯 R 场景
- 累加器形态由 `needs_bisection` 控制：true 时配合二分累加（dichotomy + 缓存树）做高精度累加，详见 [[reduce-bisection-algorithm]]；false 时 cacheBuf 退化为临时累加器

---

## 一、术语与符号

| 符号 | 含义 |
|------|------|
| R | reduce 轴大小（合轴后） |
| A | 非 reduce 轴大小（合轴后） |
| D\_T | 输入/输出原始数据类型字节数（fp16=2, bf16=2, fp32=4） |
| ComputeT | 中间计算类型字节数，固定为 fp32 = 4（精度需要） |
| r.i / a.i | UB 内 R 轴 / A 轴的切分因子（rUbFactor / aUbFactor） |
| r.o / a.o | UB 外 R 轴 / A 轴的循环次数 = `CeilDiv(R, r.i)` / `CeilDiv(A, a.i)` |
| blockSize | UB 搬运对齐粒度，通过 `GetUbBlockSize()` 获取，禁止写死 |
| cacheLineSize | cacheline 字节数，通过 `GetCacheLineSize()` 获取 |
| ubSize | 单核 UB 总字节数，通过 `GetCoreMemSize(UB)` 获取 |
| N\_pre\_reuse | preIn 复用槽路数（依赖链上互不并行的输入合并） |
| N\_pre\_parallel | preIn 并行槽路数（同时存活、必须独立分配） |
| N\_pre\_slots | preIn 物理槽总数 = `DB × N_pre_reuse + N_pre_parallel` |
| N\_post\_alive | 后置 elewise 同时存活的输入数 |
| N\_post\_extra | postIn 额外槽路数 = `max(0, N_post_alive − N_pre_slots)`，多数算子为 0 |
| N\_out | 输出 tensor 数 |

---

## 零、UB 空间分配的基础原则

UB 空间分配有几条不可违反的硬约束，所有后续切分公式都是这些原则的具体落地。**后续若发现新的硬约束（例如某类 buf 的额外对齐要求、特定硬件特性），都补到本节**。

1. **总量不超**：所有 buf 占用之和 ≤ `ubSize`
2. **每 buf 块对齐**：每个 buf 的 byte size 必须 `CeilAlign(rawBytes, blockSize)`，`blockSize` 通过 `GetUbBlockSize()` 获取，**不写死**。

后文 §四 预算公式与 §五 checklist 是这些原则的具体计算化。**新加的原则也要同步反映到那两节**。

---

## 二、UB 缓冲区分类

把 UB 上需要的内存抽象为 **五类**，每一类有固定的生命周期和复用约束。设计时先列清单，再决定是否复用、是否开 DB。

| 类别 | buffer 管理 | 用途 | 个数 | dtype | 是否 DB |
|------|------|------|------|-------|---------|
| preInBuf 复用槽 | TQue (VECIN) | reduce 前 elewise 输入（链上互不并行可合并） | N\_pre\_reuse 路 | D\_T | 开（主链路 MTE2↔V 流水） |
| preInBuf 并行槽 | TQue (VECIN) | reduce 前 elewise 输入（并行存活） | N\_pre\_parallel 路 | D\_T | 不开 |
| postInBuf | TQue (VECIN)，默认复用 preInBuf 物理槽 | reduce 后 elewise 的输入（从 GM 搬入） | 复用部分 0 路 + 超出部分 N\_post\_extra 路 | D\_T | 不开 |
| tmpBuf | TBuf (VECCALC) | 前置 elewise 的中间结果 + ReduceSum 的源/目的 | 2 份（主+尾） | ComputeT(fp32) | 不开 DB（已用主/尾配对替代） |
| cacheBuf | TBuf (VECCALC) | needs_bisection=true 做二分累加缓存树；false 做临时累加器（仅前 aTotal lane） | 1 份 | ComputeT(fp32) | 不开 DB |
| outBuf | TQue (VECOUT) | reduce 后 elewise 的结果，供 MTE3 拷出 | N\_out 路 | D\_T | 不开 DB |

设计要点：

1. **数据类型分层**：搬入/搬出按算子原始 dtype 分配；UB 内中间计算一律按 fp32（精度需求）。
2. **生命周期复用**：相同生命周期阶段且 size 兼容的 buffer 可复用同一块物理 UB。
3. **流水关键路径**：只在前置 elewise 主链路上开 DB，避免无谓占用。

---

## 三、buffer 个数与复用规则

### 3.1 preInBuf 的复用

前置 elewise 内部往往是一条链式依赖（如 `var_all_square_ε ← invert_std_all`，`mean_var ← mean_all, mean_bc`）。判断复用的两个条件：

1. 两个输入在依赖图上**没有并行关系**（不会同时活着）；
2. 复用方的物理大小 ≥ 被复用方。

经验做法：

- 把"链首输入"（最先被释放的那一路）选为**复用槽**，后续输入复用同一块 UB；
- 复用槽必须开 DB，使下一轮搬运与本轮 reduce 计算的 MTE2/vector 流水并行；
- 不能并发的多路并行输入（如 mean\_all 与 mean\_bc）各占一份，**不开 DB**。

> SyncBatchNorm 算子的例子：`count_all` 复用 `invert_std_all`（因为 `var_all_square_ε`、`mean_var_sum`、`mean_var_count` 是顺序计算的中间结果，且 `count_all` 仅在最后一步参与）。

### 3.2 postInBuf 复用 preInBuf

reduce 后阶段的输入 shape 通常退化为 `(1, A)`，远小于 reduce 前的 `(r.i, a.i)`。
**默认规则**：postInBuf 直接复用 preInBuf 的物理 UB，不重新分配。

**超出复用容量时**：当 postIn 并行存活数 `N_post_alive` 超过 preIn 物理槽数 `N_pre_slots = DB × N_pre_reuse + N_pre_parallel` 时，差额 `N_post_extra = max(0, N_post_alive − N_pre_slots)` 必须额外分配独立 buffer，每路大小 = `postReduceUbSize`，进入 §四预算公式。

### 3.3 tmpBuf 的"主+尾"两份

tmpBuf 至少 2 份，按 fp32 大小分配。两路 needs_bisection 都要 2 份，但理由不同：

- **needs_bisection=true**：二分累加 Phase A 需要主块与尾块同时驻留再做 vadd 配对
- **needs_bisection=false**：slot 0 是 Reduce src（CopyIn 数据），slot 1 是 Reduce dst（每次循环被 Reduce 覆写）；两块物理分离是 AscendC ReduceXxx 通用约束（src/dst 不可重叠）；slot 1 后续在 VF 内 Load 出来与 cacheBuf 前 aTotal lane combine

两份合并成一个 `Tbuf`，使用时按偏移取用：

```cpp
InitBuffer(tmpBuf_, tmpBufUbSize * 2);
auto buf0 = tmpBuf_.Get<float>();
auto buf1 = tmpBuf_.Get<float>()[tmpBufUbSize / sizeof(float)];
```

### 3.4 cacheBuf 大小

cacheBuf 物理上**固定 16 KB**（与 R 大小无关），**两路 needs_bisection 都分配**。语义随 `needs_bisection` 变化：

- **needs_bisection=true**：做二分累加缓存树（cacheCount 层 × aTotal lane）——本节后续硬约束、容量推导、rLoopCnt 上限表均针对此路径
- **needs_bisection=false**：做单层临时累加器（仅前 `aTotal` lane 实际用，剩余 lane 闲置），等价 cacheCount=1；本节硬约束 `cacheCount × aUbFactorAlign × sizeof(float) ≤ cacheBufUbSize` 自动 vacuous（cacheCount=1 时只占 4 KB 等价，远不到 16 KB）

**为什么 false 路径仍固定分配 16 KB**：让 §四预算公式、§六 checklist、TilingData layout 在两路完全一致；与 reduce_sum 同 UB 分配，新增 reduce 算子无需调整 host tiling。

---

以下内容（设计推导 / 硬约束 / rLoopCnt 上限表）**针对 needs_bisection=true 路径**：

设计上把 cacheBuf 看作 `MAX_INNER_A_INIT × maxCacheCount` 的乘积：

```
cacheBufUbSize = MAX_INNER_A_INIT × maxCacheCount
              = 512B           × 32
              = 16KB
```

- `MAX_INNER_A_INIT = 512B`（= 一个 cacheline）是 **A 轴在 cacheBuf 中按 fp32 存储的"初始"单层占用**，不是上限。
- `maxCacheCount = 32` 是公式中假设的上限，**实际可用层数随 a.i 字节宽度变化**（见下表）。

> 该常量与算子无关，多个 reduce 算子可共用同一字段名 `cacheBufUbSize`。

**硬约束**：缓存树每层占 `aUbFactorAlign × sizeof(float)` 字节，共 `cacheCount` 层，因此：

```
cacheCount × aUbFactorAlign × sizeof(float) ≤ cacheBufUbSize
```

这条约束是 **动态的**：`cacheCount = log₂(rLoopCnt) + 1`，随 R 切片数变化。

| 场景 | cacheCount | aUbFactorAlign 上界 |
|------|------------|---------------------|
| R 极大（rLoopCnt ≈ 2³²） | 32 | `cacheBufUbSize / (32 × 4) = 128 元素` |
| R 中等（rLoopCnt = 256） | 9 | `cacheBufUbSize / (9 × 4) ≈ 455 元素` |
| R 一次 UB 全载（rLoopCnt = 1） | 1 | `cacheBufUbSize / (1 × 4) = 4096 元素` = 整个 cacheBuf 给 A |

即：**R 越小，A 可切的上界越大**。当 R 一次 UB 全载、UB 还有余量时，A 应反过来向 `cacheBufUbSize / (cacheCount × sizeof(float))` 这个新上界扩张，把剩余 UB 用满，而不是死锁在 MAX_INNER_A_INIT。

**实际场景下的安全余量**：初始 a.i 通常取 `cacheLineSize / sizeof(D_T)`（input 视角，见 §4.2 Step 1）。代入硬约束可以反推 R 上限：

| D_T | 初始 a.i | cacheBuf 单层 | 最大 cacheCount | 对应 rLoopCnt 上限 |
|-----|----------|----------------|-----------------|---------------------|
| fp32 | 128 元素 | 512B | 32 | 2³² ≈ 4.3e9 |
| fp16/bf16 | 256 元素 | 1024B | 16 | 2¹⁶ = 65536 |

fp16/bf16 取 256 时，rLoopCnt 上限是 65536——一旦 R 真到这量级，按设计本来就该走 group 模板，所以这条约束在 normal 模板内**几乎不会被实际触发**。

### 3.5 outBuf 必须独立

输出 buffer 给 MTE3 用，不能与 MTE2 输入或 vector 临时空间耦合（否则 MTE3 与下一轮 MTE2 抢同一块 UB，破坏流水）。
单独分配，不开 DB（DB 对 MTE3 收尾基本没有收益）。

---

## 四、UB 预算公式

### 4.1 通用形式

```
ubAvailable = ubSize - cacheBufUbSize         // 先扣掉固定 16KB

要求：
  preInBufBytes + postInBufBytes + tmpBufBytes + outBufBytes ≤ ubAvailable
其中：
  preInBufBytes  = (DB × N_pre_reuse + N_pre_parallel) × preInSize     // preInSize = r.i × a.i × sizeof(D_T)
  postInBufBytes = N_post_extra × postInSize    // postInSize = a.i × sizeof(D_T)；N_post_extra=0 时本项为 0
  tmpBufBytes    = tmpUnit × 2                 // 主+尾
  outBufBytes    = N_out × outSize             // outSize = a.i × sizeof(D_T)
```

### 4.2 场景一：A ≠ 1

切块策略：先决定 a.i，再求 r.i 上界。

**Step 1** 确定 **初始** a.i（为后续最大化 r.i 留地方）：

```cpp
// 初始按一个 cacheline 装 input 元素切（input 视角，针对的是输入数据）
a.i = min(A, MAX_INNER_A_INIT / sizeof(D_T));   // fp32→128, fp16/bf16→256
aUbFactorAlign = CeilAlign(a.i, blockSize / sizeof(D_T));     // UB 行 stride 单独算
// 注意：a.i 本身不在此 CeilAlign（保留有效元素数）；aUbFactorAlign 才是 UB 占用单位
```

这只是**起点**，不是最终上界：

- 若 r.i 已经吃不下整个 R（R 大、cacheCount 接近上限），a.i 维持这个起点即可，r.i 反推出剩余 UB。
- 若 r.i ≥ R（R 一次全载，cacheCount 很小），Step 3 中 a.i 需向新的上界扩张：

  ```
  a.i.max = min(
      UB 预算反解出的 a 上界,                                 // 让 UB 用满
      cacheBufUbSize / (cacheCount × sizeof(float))         // §3.4 cacheBuf 硬约束
  )
  ```

> **为什么除 sizeof(D_T) 而不是 sizeof(float)**：切分是针对输入数据做的；fp16/bf16 用 256 元素时 cacheBuf 单层 1024B，最多 16 层（rLoopCnt 上限 65536），实际场景里 R 远到不了这个量级。把 a.i 卡到 128（fp32 视角）会让 fp16/bf16 的 UB 用不满、MTE burst 缩半，是过度防御。

  cacheCount = 1 时 cacheBuf 给出 `16KB / 4 = 4096` 个元素的上界；UB 通常先饱和，cacheBuf 约束才生效。

**Step 2** 由 UB 预算反解 r.i：以 SyncBatchNorm（N\_pre\_reuse=1, N\_pre\_parallel=2, N\_out=2, N\_post\_extra=0）为例：

> 本例 N_post_extra=0（count_sum / running_var 各自复用 preIn 槽），公式中省略 postIn 项。若算子 N_post_extra > 0，按 §4.1 通用形式补 `N_post_extra × a.i × sizeof(D_T)` 一项。

```
DB = 2
  a.i × r.i × sizeof(D_T) × DB         ← preInBuf "复用槽" (invert_std_all)
+ a.i × r.i × sizeof(D_T) × 2          ← preInBuf 并行槽 (mean_all + mean_bc)
+ a.i × r.i × sizeof(float) × 2        ← tmpBuf 主+尾
+ a.i × 2 × sizeof(D_T)                ← outBuf (1, a.i) × 2 路
≤ ubAvailable
```

**Step 3** 若 r.i ≥ R（即 R 轴一次 UB 全载），反过来用 r.i = R 求新的 a.i.new：

```cpp
a.i.new = FloorAlign(a.i.new, blockSize / sizeof(D_T));
// 注意：必须 FloorAlign，CeilAlign 会越界
```

随后基于 a.i.new 重新确定 aBlkFactor / aUbFactor。

### 4.3 场景二：A == 1（纯 R）

只剩 R 轴可切，A 轴各 buffer 实际只占 1 个元素，但仍要按 blocksize 对齐。
关键差别：outBuf 改成至少 `blockSize × N_out`（不是 `1 × sizeof(D_T)`），否则不够 MTE3 一次搬运。

> 本例同 §4.2 沿用 N_post_extra=0；若算子 N_post_extra > 0，按 §4.1 通用形式补 `N_post_extra × blockSize` 一项（A=1 时 postIn 单路至少占一个 block）。

```
DB = 2
  r.i × sizeof(D_T) × DB              ← preInBuf 复用槽
+ r.i × sizeof(D_T) × 2               ← preInBuf 并行槽
+ r.i × sizeof(float) × 2             ← tmpBuf 主+尾
+ N_out × blockSize                   ← outBuf, 每路按一个 block 占位
≤ ubAvailable
```

```cpp
r.i = FloorAlign(r.i, cacheLineSize / sizeof(D_T));   // 对齐到 VL 长度，减少拆包
```

### 4.4 落到 tilingdata 的字段

```cpp
preReduceUbSize  = CeilAlign(r.i × a.i × sizeof(D_T),  blockSize);  // 单路 preIn
postReduceUbSize = CeilAlign(a.i × sizeof(D_T),         blockSize); // 单路 postIn / outBuf
tmpBufUbSize     = CeilAlign(r.i × a.i × sizeof(float), blockSize); // 单份 tmpBuf
cacheBufUbSize   = 16 × 1024;
```

kernel 侧 InitBuffer 时直接读这些字段，无需重新算 size。

---

## 五、Double Buffer 决策表

| Buffer | 开 DB 的条件 | 不开 DB 的条件 |
|--------|--------------|----------------|
| preInBuf 主链路（被后续输入复用） | 总是开 — 为了 Phase A/B 中"算当前块 + 搬下一块"流水并行 | — |
| preInBuf 并行槽（短生命周期、不被复用） | — | 总是不开 |
| tmpBuf | — | 已用"主+尾两份"代替 DB |
| cacheBuf | — | 单写多读，无并发竞争 |
| outBuf | — | MTE3 在循环末尾，DB 不带来流水收益 |
| postInBuf | — | 一次性载入，无循环 |

经验：UB 紧张时优先砍掉 **并行槽 DB**，保留 **主链路 DB**。

---

## 六、UB 划分实操步骤（Checklist）

1. **画依赖图**：列出 reduce 前所有中间变量及其依赖链（参考算子设计中的依赖树）。
2. **分类**：按本文第二节五类把每个变量分到 preIn / postIn / tmp / cache / out。
3. **判定可复用槽**：
   - 找无并行关系的多个 preIn → 合并为一个复用槽；
   - 复用槽必开 DB。
4. **写预算不等式**：套用第 4 节的形式，代入 N\_pre / N\_post / N\_out 与 dtype。
5. **校验对齐**：所有 buffer size 最终都要 `CeilAlign(..., blockSize)`；`a.i` 要 cacheline 对齐。
6. **校验最小搬运量**：单次 UB 搬运 ≥ 2KB；否则即便核数增加，搬运效率也低。
7. **填 tilingdata**：`preReduceUbSize / postReduceUbSize / tmpBufUbSize / cacheBufUbSize`。
8. **kernel InitBuffer 用字段名而非常量**：禁止在 kernel 写死 size。

---

## 七、常见陷阱

| 陷阱 | 表现 | 修正 |
|------|------|------|
| 在 kernel 用魔法数 32 / 256 替代 blockSize / cacheLineSize | 跨芯片不可移植 | host 侧从 `GetUbBlockSize() / GetCacheLineSize()` 取，下发到 tilingdata |
| tmpBuf 只分配 1 份 | Phase A 主+尾配对时数据被覆盖 | 必须 2 份 |
| outBuf 与 preInBuf 共用 | 末轮 MTE3 与下次循环 MTE2 抢 UB | outBuf 独立分配 |
| `a.i` 用 CeilAlign 后超过 UB | r.i 计算时 UB 溢出 | R 全载分支用 FloorAlign |
| 把 `cacheBufUbSize` 当作随 R 缩放的变量 | 小 R 浪费 UB，大 R 不够用 | 固定 16KB，与 R 解耦 |
| postInBuf 重新分配独立 UB | 浪费 UB，留给 r.i 的空间变小 | 默认复用 preInBuf 的物理槽 |
| 忽略 N_post_extra 直接按"postIn 全复用 preIn"算预算 | postIn 并行存活数 > preIn 槽数时 UB 溢出 | 按 §3.2 算 N_post_extra，进 §4.1 预算公式 |
| A=1 时 outBuf 按 `1 × sizeof(D_T)` 分配 | MTE3 无法一次搬运 | 至少 `blockSize × N_out` |
| 所有 preInBuf 都开 DB | UB 占用 ×2，r.i 缩水严重 | 仅复用槽开 DB |
| `MAX_INNER_A_INIT` 当成 a.i 的**硬上界** | R 全载时 UB 用不满、A 没扩张，性能差 | `MAX_INNER_A_INIT` 仅是初始值；R 全载后 a.i 由 `cacheBufUbSize / (cacheCount × sizeof(float))` 与 UB 余量共同决定 |
| 初始 a.i 按 `sizeof(float)` 切（强行 128 元素） | fp16/bf16 下 UB 用不满、MTE burst 缩半，性能差 | 初始 a.i 按 `MAX_INNER_A_INIT / sizeof(D_T)` 切（fp32→128, fp16/bf16→256）；fp16 下 cacheBuf 单层 1024B、最多 16 层（rLoopCnt 65536），实际场景 R 不会到那么大 |

---

## 八、与其他知识的关联

- 二分累加（`tmpBuf × 2`、`cacheBuf` 大小由来）：见 [[reduce-bisection-algorithm]]
- tilingkey / tilingdata 结构：见 [[reduce-tilingkey-tilingdata]]

