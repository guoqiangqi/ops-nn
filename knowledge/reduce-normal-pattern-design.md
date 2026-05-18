---
name: reduce-normal-pattern-design
description: Generic-pattern reduce operator design (normal template) — supports AR / ARA / ARAR / ... / ARARARARA. TilingKey only distinguishes UB-inner tail (AR vs RA); axis count, shape, stride and split positions are carried by TilingData. UB partitioning follows reduce-ub-partition-rules; binary accumulation follows reduce-bisection-algorithm.
type: reference
---

# 泛化 Reduce 算子设计（Normal 模板）

本文设计一个 **支持任意 AR 交替 pattern** 的 reduce 算子骨架，只覆盖 normal 模板（多核切 A 轴；多核之间无依赖）。Group 模板（借 R 轴开多核）暂不在本文范围。

UB 大小划分见 [[reduce-ub-partition-rules]]；二分累加流程见 [[reduce-bisection-algorithm]]。

---

## 一、Pattern 与合轴前置

### 1.1 输入 pattern 规则（host 侧已经做完）

按顺序执行四步：

- **去 1 轴**（最先做）：无论 A 轴或 R 轴，size == 1 的整根轴直接删除 —— 它在所有 reduce / 搬运语义下都不影响计算，留着只会让相邻同类型轴看起来不连续，阻碍下一步合轴。

  **不变量（非空保留）**：若整张图所有轴 size 都为 1（∏shape == 1），上述删除会把轴列表清空；此时**保留 1 根占位 `A=1` 作为去 1 结果**，不允许列表为空。原因：输入只有 1 个元素时，做不做 reduce、reduce 哪几根都不影响结果，把它压扁成"一个保留维 A=1"是合法且最简的归一化；同时让后续 步骤 3 / 步骤 4 始终在非空列表上工作，"补 ARA 增广"也只剩单分支（直接前置 `[A=1, R=1]` → `ARA`），不必为空列表再挂特例。
- **合轴**：去 1 之后再合轴；连续 A 轴合并为 1 根 A 轴，连续 R 轴合并为 1 根 R 轴。
- **补 leading A 轴**：若第 0 轴是 R 轴，前置一根大小为 1 的 A 轴，保证最高轴必为 A。
- **补 ARA 增广（纯 A 退化路径）**：若上一步完成后仍无 R 轴（纯 A 场景），前置 `[A=1, R=1]`，pattern 由 `A` 变 `ARA`。这样纯 A 与正常 ARA 路径共用同一份 kernel / tilingkey / tilingdata 结构，**kernel 与 tilingkey 零改动**。

> ⚠ **"补 ARA 增广"必须前置 `[A=1, R=1]`（pattern 变 `ARA`、tail A），绝不能改为末尾补 R=1 的 `AR`**：
> - **`AR` 路径**：tail R → UB burst 尾轴是 R=1，DataCopyPad 每行只搬几个字节，MTE burst 长度塌到底，性能崩。
> - **`ARA` 路径**：tail A → UB burst 尾轴仍是原 A 维（C），MTE burst 与原生纯 A 直接搬一模一样；唯一代价是 ReduceSum / DoCaching / cacheBuf 各跑一次 identity（< 1% 开销）。
> - 后人改回 AR 形态是典型反优化，这条注释必须保留。
>
> 顺序也很重要：先去 1 再合轴，再补 leading A，最后补 ARA。

去 1 / 合轴 / 补 leading A / 补 ARA 四步执行完后，pattern 必然形如 `A R A R … A R …`，由 A 起头，A/R 严格交替，且每根轴 size ≥ 2（首部补 1 的 A、紧随其后补 1 的 R 除外）。

### 1.2 本算子支持的 pattern

| pattern | 轴数 | tail 类型 |
|---------|------|-----------|
| AR | 2 | R |
| ARA | 3 | A |
| ARAR | 4 | R |
| ARARA | 5 | A |
| ARARAR | 6 | R |
| ARARARA | 7 | A |
| ARARARAR | 8 | R |
| ARARARARA | 9 | A |

**关键观察**：因 A 起头 + 严格交替，tail 类型完全由 `axisNum` 奇偶决定：偶数轴 tail 是 R，奇数轴 tail 是 A。

---

## 二、整体思路

### 2.1 两条核心规则

1. **UB 视角只剩 AR / RA**：
   通过 `DataCopyPad`，对于一组固定的"外层 loop 变量"，GM → UB 一次性把"从某 A 轴切分点之后所有 A 轴"与"从某 R 轴切分点之后所有 R 轴"全部装入。

   **关键约定（UB 是 bundled layout，不镜像 GM 顺序）**：内层所有 A 轴聚成一段 `A_bundle`、内层所有 R 轴聚成一段 `R_bundle`，由 DataCopyPad 的 srcStride / blockCount 实现"转置"装入。bundle 的内外顺序由 pattern 尾轴类型决定：

   - **tail R**（偶数轴 pattern）：UB = `[A_bundle 在外, R_bundle 在内]`，最内 R 是 burst 尾轴，按 block 对齐 padding
   - **tail A**（奇数轴 pattern）：UB = `[R_bundle 在外, A_bundle 在内]`，最内 A 是 burst 尾轴，按 block 对齐 padding

   举例（pattern `A0R0A1R1` (ARAR)，aSplit=A1，rSplit=R0）：UB = `[A1.i, R0.i × R1_align]` —— A1 在外、R0 与 R1 聚在内、R1_align 是 burst 尾。

   装入 UB 后只看尾轴的类型：尾 R → 视为 `AR`；尾 A → 视为 `RA`。这两种情况是 ReduceSum / Add / 缓存树寻址唯一需要区分的。

2. **双切分**（A 与 R 各有 UB 切分点）：
   - 选 `aSplitAxisIdx`：某一根 A 轴在 UB 内被切成 `aUbFactor`；该 A 轴左侧（外层）的所有轴循环；右侧（内层）的所有轴**全部驻 UB**。
   - 选 `rSplitAxisIdx`：同理。
   - 两个切分点 **互相独立**，可以一个偏外、一个偏内。

### 2.2 双切分举例

pattern `A0 R0 A1 R1 A2`（ARARA，tail A），假设 `aSplitAxisIdx = 4 (A2)`，`rSplitAxisIdx = 1 (R0)`：

```
GM 视角:    A0   R0   A1   R1   A2
loop 位置:  外   外/内 外   内    外/内
                ↑(R0 被切)         ↑(A2 被切)

外层 loop 变量: A0, R0.o, A1, A2.o   (共 4 层)
UB 内含轴:     R0.i, R1, A2.i         (尾为 A, 视为 RA)
```

其中 R1（idx=3）和 A1（idx=2）相对位置：R1 在 rSplit 右侧 → 内；A1 在 aSplit 左侧 → 外。**A1 介于 R0 与 R1 之间，但因 A1 在 aSplit 左侧，所以是外层 loop。**

### 2.3 双切分的 tail 类型判定

UB 内最后一根轴的类型 = pattern 最后一根轴的类型（因为尾轴恒被包含在 UB 内 —— 否则就不是 UB 内最右）。

> 严格地说：必须保证 `max(aSplitAxisIdx, rSplitAxisIdx) ≤ axisNum-1`，且原 pattern 的最后一根轴在 UB 内。本设计中 aSplit/rSplit 的可选位置就是各 A/R 轴的位置，所以 tail 必在 UB 内。

---

## 三、TilingKey 设计

```cpp
ASCENDC_TPL_ARGS_DECL(
    ReduceNormalGeneric,
    // 尾轴是否 R 轴。1 → UB 内是 AR (尾 R)；0 → UB 内是 RA (尾 A)
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1),
    ),
);
```

只有 **1 个 bool**。

- `isTailR == 1` → 偶数轴 pattern（AR / ARAR / ARARAR / ARARARAR）
- `isTailR == 0` → 奇数轴 pattern（ARA / ARARA / ARARARA / ARARARARA）

Kernel 入口：

```cpp
template <bool isTailR>
__global__ __aicore__ void reduce_normal_generic(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
```

> 设计选择：dtype 走 `DTYPE_X` 编译期实例化，不进 tilingkey；axisNum、各轴 shape/stride、切分位置全部走 tilingdata，由 kernel 在外层 loop 之外用运行时 if/else 处理。
>
> **关于"if/else 性能影响"的权衡**：运行时 if/else 不是"零成本"——多分支会让编译器生成更多指令、增大二进制体积，进而推高 icache miss 概率，在热循环里这一点尤其敏感。本设计接受这部分代价，理由是：
> 1. axisNum 有 2~9 共 8 个取值，若全部进 tilingkey 会把二进制实例数 × 8；叠加 `isTailR` 后再 ×2 = 16 份。两种放大方式都吃 icache，需要权衡。
> 2. 与 axisNum 相关的运行时分支几乎都在 **外层 loop 之外** 的"调度代码"段（计算 offset、决定下一个迭代轴），不在 ReduceSum / DataCopyPad 的紧内循环；icache 压力相对集中。
> 3. 紧内循环（`if constexpr (isTailR)` 分发的 ReduceSum 路径）仍然编译期特化，避免热点路径上的运行时分支。
>
> 如果实测显示外层调度代码因 axisNum 分支导致 icache miss 显著（例如分支表展开后函数体超过 L1i 容量），再把 axisNum 进 tilingkey 也合理。第一版按"只 1 个 bool"起步。

---

## 四、TilingData 设计

```cpp
struct ReduceNormalGenericTilingData {
    // ─── pattern 描述 ───
    int32_t axisNum;                  // 2~9
    int64_t axisShape[9];             // 合轴后每根轴的 size
    int64_t axisStride[9];            // 每根轴的 GM stride（按 element 计）
    // axisType[i] 不需要：i 偶 → A，i 奇 → R（A 起头 + 严格交替）

    // ─── 多核切分（normal 模板：只切 A，且只切 1 根 A） ───
    int32_t aBlkSplitAxisIdx;         // 被切多核的 A 轴下标（轴位置）
    int64_t aBlkFactor;               // 每核处理的该 A 轴元素数
    int32_t usedCoreNum;              // 实际使用核数

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx;            // UB 内被切分的 A 轴下标
    int32_t rSplitAxisIdx;            // UB 内被切分的 R 轴下标
    int64_t aUbFactor;                // UB 内 A 轴切分因子（aSplit 那一根的内层段长）
    int64_t rUbFactor;                // UB 内 R 轴切分因子
    int64_t aUbFactorAlign;           // aUbFactor 对齐到 blocksize
    int64_t innerAProd;               // 实际数据元素数 = ∏ axisShape[i > aSplitAxisIdx, A 类型]（未补）
    int64_t innerAProdAlign;          // UB 占用元素数 = 最内 burst-tail A（若 aSplit < LastA）按 BS CeilAlign 后的乘积
    int64_t innerRProd;               // 实际数据元素数 = ∏ axisShape[i > rSplitAxisIdx, R 类型]（未补）
    int64_t innerRProdAlign;          // UB 占用元素数 = 最内 burst-tail R（若 isTailR 且 rSplit < LastR）按 BS CeilAlign 后的乘积

    // ─── 外层 R loop 扁平化（二分累加用一棵树） ───
    int64_t rLoopCntTotal;            // = ∏(外层 R 轴 size) × CeilDiv(axisShape[rSplitAxisIdx], rUbFactor)
                                      //  binary accumulation 的总迭代数
    // bisectionPos / bisectionTail / cacheCount 由 kernel 从 rLoopCntTotal 现算

    // ─── UB buffer 字节数（详见 reduce-ub-partition-rules）───
    int64_t preReduceUbSize;          // 单路 preIn buffer 大小，blocksize 对齐
    int64_t postReduceUbSize;         // 单路 postIn / outBuf 大小，blocksize 对齐
    int64_t tmpBufUbSize;             // 单份 tmpBuf 大小，blocksize 对齐
    int64_t cacheBufUbSize;           // 固定 16KB
};
```

### 字段说明要点

- `axisShape` / `axisStride` 用定长 9 数组，未用的位置填 1 / 0。
- `axisType[i]` 完全由位置 `i` 的奇偶决定，**不入 tilingdata**。
- `aBlkSplitAxisIdx ≤ aSplitAxisIdx`：多核切的 A 轴必须不在 UB 内切的右边（否则切分粒度颠倒）。
- `innerAProd` / `innerRProd` 是 **actual（未补）** 数据语义字段；`innerAProdAlign` / `innerRProdAlign` 是 **Align（含最内 burst-tail 轴 CeilAlign）** UB 占用字段。配对 `aUbFactor` / `aUbFactorAlign` 的命名风格；host 在 §5.1.2 / §5.2 的 climb 里并行算两套，kernel 直接读对应字段，无需现场推导（尤其切在尾轴时 actual 推不出 Align）。
- `rLoopCntTotal` 把所有外层 R loop 与内层 R UB loop **拍扁成一根线性循环**，二分累加挂一棵缓存树（详见 §七.2 与 [[reduce-bisection-algorithm]]）。
- `cacheBufUbSize` 固定 16KB；其余 UB 字段由 [[reduce-ub-partition-rules]] 推出。

---

## 五、UB 切分策略

总体三步：**(1) 先定 A 切分 → (2) 再用剩余 UB 反解 R 切分 → (3) 若 R 全载，回头扩 A**。
tail R 与 tail A 在 step 1 的 `atmp` 计算上分歧，其余共用。

### 5.0 UB 空间分配前提

§5.1–§5.4 的"切块预算反解"建立在 [[reduce-ub-partition-rules]] 定义的 UB 五分类、DB 策略与预算不等式之上，且必须遵循 [[reduce-ub-partition-rules]] §0 UB 空间分配的基础原则。本节摘出 normal 模板需要的部分，**完整规则（buffer 复用判定、DB 决策表、对齐 Checklist、常见陷阱）以 [[reduce-ub-partition-rules]] 为准**。

#### 5.0.1 UB 五分类与 DB 策略（摘要）

| 类别 | 个数 | dtype | DB | 总字节数（`unit` / `aTotal` 单位见 §5.0.3） |
|------|------|-------|----|-----------------------------------------|
| `preInBuf` 复用槽 | `N_pre_reuse` 路 | D_T | 开（主链路 MTE2/vector 流水） | `DB × N_pre_reuse × unit × sizeof(D_T)` |
| `preInBuf` 并行槽 | `N_pre_parallel` 路 | D_T | 不开 | `N_pre_parallel × unit × sizeof(D_T)` |
| `tmpBuf` | 2 份（主+尾，共用 Tbuf） | fp32 | 不开（主+尾代替 DB） | `2 × unit × sizeof(float)` |
| `cacheBuf` | 1 份 = 16 KB | fp32 | 不开 | `cacheBufUbSize = 16 × 1024`（固定） |
| `outBuf` | `N_out` 路 | D_T | 不开 | `N_out × aTotal × sizeof(D_T)` |

`postInBuf` 默认复用 `preInBuf` 物理槽、不独立分配；`postReduceUbSize ≤ preReduceUbSize` 即可。

`N_pre_reuse / N_pre_parallel / N_out` 由具体 reduce 算子的前置/后置 elewise 依赖图决定，normal 骨架视为可配置常量。

#### 5.0.2 关键容量约束

```
ubAvailable     = ubSize - cacheBufUbSize           // 先扣固定 16 KB 给缓存树
cacheBufUbSize  = 16 × 1024
```

**cacheBuf 硬约束**（每层缓存树占用累加 ≤ 总容量）：

```
cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize
其中 cacheCount = log₂(rLoopCntTotal) + 1
```

> ⚠ 与 [[reduce-ub-partition-rules]] §3.4 单 A 轴形式的差别：normal 模板下 A_bundle 含多根 A 轴，缓存树每层存的是 reduce 之后的 A_bundle 全部元素（`aUbFactorAlign × innerAProdAlign` 个 fp32），公式必须乘 `innerAProdAlign`。极小尾 A（如 fp16 + LastA=3）下两者差异显著。

**为什么 cacheBufUbSize 固定取 16KB**：硬约束 `cacheCount × MAX_INNER_A_BYTES ≤ cacheBufUbSize` 是设计该常量的出发点。`MAX_INNER_A_BYTES` 取 §5.1.1 的 `MAX_INNER_A_INIT`（cacheLineSize，Ascend950 = 512 B）；则 16 KB 可承载 `cacheCount_max = 16 × 1024 / 512 = 32` 层缓存树，对应 `rLoopCntTotal ≤ 2³² ≈ 4.3 × 10⁹`。R 真的大到能撑爆这个上限时，本来就该走 group 模板（借 R 开多核 + workspace 二次 reduce），不在 normal 模板覆盖范围。所以 16 KB 是"normal 模板 R 上限"的工程边界，写死即可。

#### 5.0.3 预算不等式（统一抽象形式）

§5.1/§5.2 "先切 A、再反解 R" 的预算基础（§5.4 给详细推导）：

```
unit   = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign   // 一路 preIn 内层 padded 元素数
aTotal = aUbFactorAlign × innerAProdAlign                            // 一路 outBuf 元素数（R 已 reduce）

  (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) × unit          // preIn 复用槽 × DB + 并行槽
+ 2 × sizeof(float) × unit                                          // tmpBuf 主+尾
+ N_out × sizeof(D_T) × aTotal                                      // outBuf
≤ ubAvailable
```

§5.2 反解 r.i 时把上式拆成两个常量：

```
bytesPerRElem = (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) + 2 × sizeof(float)
outBytes      = N_out × sizeof(D_T) × aTotal

r.i_max       = (ubAvailable - outBytes) / (aTotal × bytesPerRElem)
```

`r.i_max` 即 §5.2 Step 2a 中 R 维 padded 元素数上界。

#### 5.0.4 tilingdata 字段对照

| 字段 | 含义 | 计算 |
|------|------|------|
| `preReduceUbSize` | 单路 preIn 字节 | `CeilAlign(unit × sizeof(D_T), blockSize)` |
| `postReduceUbSize` | 单路 outBuf 字节（默认复用 preIn 物理槽） | `CeilAlign(aTotal × sizeof(D_T), blockSize)`；A=1 时至少 `N_out × blockSize` |
| `tmpBufUbSize` | 单份 tmpBuf 字节 | `CeilAlign(unit × sizeof(float), blockSize)` |
| `cacheBufUbSize` | 16 KB 常量 | — |

> Step 3（R 全载后扩 A）反解新 a 上界时一定要用 **`FloorDiv` / `FloorAlign`**，避免 CeilAlign 把 `aTotal × bytesPerRElem` 推到 ubAvailable 之上。这一点与 [[reduce-ub-partition-rules]] §4.2 Step 3 / §7 表中"R 全载分支用 FloorAlign"一致，本算子也按这条执行。

#### 5.0.5 推导实例：从 elewise 依赖图到 UB 分配

§5.0.1 把 `N_pre_reuse / N_pre_parallel / N_out` 列为"由具体算子决定"的可配置常量。本节以一个 elewise + reduce 组合算子（`SyncBatchNormGatherStatsWithCounts`）为例，演示完整的推导流程，便于其他 reduce 算子套用。

**第一步：画 reduce 前 elewise 的依赖树**

reduce 操作的输入是 `mean_var_count`，它的来源链：

```
mean_var_count                                 ← reduce 的最终输入
├── mean_var_sum                               ← σᵢ² + (μᵢ - μ_global)²
│   ├── var_all_square_ε                       ← σᵢ²（来自 invert_std_all）
│   │   └── invert_std_all                     ← preIn 路 1
│   └── mean_var = (mean_sub)²
│       ├── mean_all                           ← preIn 路 2
│       └── mean_broadcast                     ← preIn 路 3
└── count_all                                  ← preIn 路 4
```

4 路 preIn，最终结果 `mean_var_count` 是 fp32 中间值，喂给 ReduceSum。

**第二步：判定每路 preIn 是否可复用 UB 槽**

一条经验法则：**若两路 preIn 在数据流上有"先后依赖"且互不并行**，物理槽可复用；**若两路并行使用**，必须独立分配。

| preIn | 在依赖树位置 | 与谁有并行关系 | 物理槽决策 |
|-------|------------|--------------|----------|
| invert_std_all | 链路最前（输入 0） | 用完时 mean/bc 还没搬入 | 可被后续 count_all 复用 |
| mean_all | 链中（输入 0） | 与 mean_broadcast 并行（同时参与 sub） | 独立槽 |
| mean_broadcast | 链中（输入 0） | 与 mean_all 并行 | 独立槽 |
| count_all | 链路最后 | 用完时 invert_std_all 已释放 | 复用 invert_std_all 的槽 |

→ `N_pre_reuse = 1`（invert_std_all ↔ count_all 复用槽），`N_pre_parallel = 2`（mean_all + mean_broadcast 各自独立）。

**第三步：判定主链路 DB**

主链路 = "上一次 CopyIn 还没消费完，下一次 CopyIn 已经要启动"的那一路。在二分累加 Phase A 主-尾配对中，处理主块的 `mean_var_count` 时，希望同时搬运尾块的 `invert_std_all` 启动 MTE↔V 流水。但此时 invert_std_all 的物理槽已被 count_all 复用——所以 invert_std_all（即复用槽）必须开 DB（深度 2）。

| 路 | DB | 物理 buffer 数 |
|----|----|----|
| invert_std_all / count_all 复用槽 | 开 | 2 |
| mean_all | 不开 | 1 |
| mean_broadcast | 不开 | 1 |

**第四步：reduce 后 elewise 的 postIn 路数**

reduce 后还要做 elewise：用 `count_sum` 算 invert_std，用 `running_var` 算 EMA 更新。

- `count_sum`（postIn 路 1）：shape (1, A)，比 mean_all 小，**复用 mean_all 槽**
- `running_var`（postIn 路 2）：shape (1, A)，**复用 mean_broadcast 槽**

postIn 默认复用 preIn 物理槽，`postReduceUbSize ≤ preReduceUbSize` 自动满足。

**第五步：输出路数**

- `invert_std`（输出 1）：独立 outBuf，不开 DB
- `running_var_update`（输出 2）：独立 outBuf，不开 DB

→ `N_out = 2`。

**第六步：tmpBuf + cacheBuf**

- `tmpBuf`：2 份（Phase A 主+尾），fp32，不开 DB（主+尾代替 DB）
- `cacheBuf`：1 份 16 KB

**最终 UB 占用（按物理 buffer 计）**：

| buffer | 路数 × DB | dtype | 备注 |
|--------|---------|-------|------|
| 复用槽（invert_std_all / count_all） | 1 × 2 = 2 | D_T | DB |
| mean_all | 1 × 1 = 1 | D_T | |
| mean_broadcast | 1 × 1 = 1 | D_T | |
| tmpBuf | 2 | fp32 | 主+尾 |
| outBuf | 2 | D_T | invStd + rv_update |
| cacheBuf | 1 | fp32 | 16 KB |

共 **9 份物理 buffer**（preIn 4 + tmpBuf 2 + outBuf 2 + cacheBuf 1）。`N_pre_reuse=1, N_pre_parallel=2, N_out=2` 代入 §5.0.3 的预算不等式即可反解 `r.i_max`。

**如何套用到其他算子**：
1. 写出 reduce 输入的依赖树（reduce 前 elewise 计算图）
2. 标出每根 preIn 的"用完时刻"，相邻不冲突的可以共用物理槽 → `N_pre_reuse`
3. 标出同时存活的 preIn 路数 → `N_pre_parallel`
4. 主链路（驱动 MTE↔V 流水的那一路）开 DB
5. reduce 后的 postIn 默认复用 preIn 槽，只需校验 size 不超
6. 输出路数 = `N_out`，不开 DB

### 5.1 Step 1：定 `aSplitAxisIdx` 与 `aUbFactor`

#### 5.1.1 计算 `atmp`（UB 内 A 维度目标元素数）

```cpp
// 注意：除以 sizeof(D_T)，不是 sizeof(float)——切分针对的是输入数据
// MAX_INNER_A_INIT 取 platform 接口返回的 cacheLineSize（不写死 512）；
//   Ascend950 上 cacheLineSize = 512 B → fp32 → 128 个元素，fp16/bf16 → 256 个元素
//   走接口的原因：cacheLineSize 是硬件相关量，platform 升级时该常量会变。
//   host tiling 用 Ops::Base::GetCacheLineSize(context) 获取，校验非 0。
const int64_t MAX_INNER_A_INIT_ELEM = MAX_INNER_A_INIT / sizeof(D_T);

if (isTailR) {  // 偶数轴 pattern，tail 是 R
    int64_t totalA = ∏(所有 A 轴 size);
    atmp = min(MAX_INNER_A_INIT_ELEM,
               CeilDiv(totalA, coreNum));      // 下界保证多核分得动
} else {        // 奇数轴 pattern，tail 是 A
    atmp = MAX_INNER_A_INIT_ELEM;              // 多核走外层 A，不必再压低
}
```

> **关于 cacheBuf 溢出的边界**：fp16/bf16 取 256 时，cacheBuf 单层 = 256 × sizeof(float) = 1024B；16KB / 1024B = 16 层，对应 rLoopCnt 上限 2¹⁶ ≈ 65536。这个量级几乎不会触发——R 一旦真到这么大，本来就该走 group 模板。实际场景下 atmp = `cacheLineSize / sizeof(D_T)` 等价于"一个 cacheline 的 input 元素数"，足够安全。

为什么 tail R 要带 `CeilDiv(totalA, coreNum)` 下界、tail A 不需要：

- tail R 时，当前多核只能切 A 轴；如果 UB 内 A 维度太大（如 atmp=128 但 totalA=200），只能分到2个核，太少了.
- tail A 时，为了保证搬运性能burstlen不能太小。

#### 5.1.2 由 `atmp` 计算 `aSplitAxisIdx` 与 `aUbFactor`

从最内 A 轴向外找，凑出 `aUbFactor × innerAProdAlign ≈ atmp`。

**关键点（DataCopyPad 的 UB 占用语义）**：blockLen（每行有效字节数）**本身可以非 block 对齐**——GM 端按 1B 自由读取；但**在 UB 上，每行实际占用按 block 对齐**取整，剩余字节由 MTE 补 padding。举例：fp16 下 burstlen 描述 10 个元素 = 20B 有效数据，UB 上仍然占用一整个 block = 32B。

所以做 **UB 占用预算**时，每"行"（burst 尾轴方向）字节数必须用 `CeilAlign(bytes, blockSize)`；这意味着当最内 A 整根被吸进 inner bundle（这时它构成 burst 尾轴或被尾轴的对齐裹挟）时，要按 block 对齐后的大小累乘进 `innerAProdAlign`，预算才不会算少。同时并行维护 `innerAProd`（未补）记录数据真实元素数。

```cpp
innerAProd      = 1;     // actual（未补）
innerAProdAlign = 1;     // padded（含 LastA CeilAlign）
aSplit = LastAAxisIdx();                              // 从最内 A 起步
while (axisShape[aSplit] * innerAProdAlign < atmp && 还有更外 A 轴):
    if (aSplit == LastAAxisIdx() && !isTailR):
        // 最内 A 整根纳入 + tail A：LastA 是 burst 尾轴，方向必须 block 对齐
        innerAProdAlign *= CeilAlign(axisShape[aSplit], blockSize / sizeof(D_T));
        innerAProd      *= axisShape[aSplit];           // actual 不补
    else:
        // 中间 A 整根纳入；或 tail R 下 A 不是 burst 尾轴：按原大小累乘（两份相等）
        innerAProdAlign *= axisShape[aSplit];
        innerAProd      *= axisShape[aSplit];
    aSplit = 上一根 A 轴 idx;

aUbFactor = CeilDiv(atmp, innerAProdAlign);             // chunk 大小按 padded 占用算
aUbFactor = min(aUbFactor, axisShape[aSplit]);
```

> **climb condition 用 Align 的原因**：UB 实际占用 = padded 元素数；用 actual 比对会更激进地 climb，使 `aUbFactorAlign × innerAProdAlign` 撑大、Step 2 反解 r 时 r_i_max 缩水 → 性能退化（CPU 模拟实测过；不会直接 UB 越界，因为 Step 2 总以 padded 兜底，但 atmp 失去保守上限的意义）。

`aUbFactorAlign` 单独定义：
- 若 aSplit 没有外移（仍是最内 A，**切在尾轴**）：aUbFactor 就在 burst 尾轴上 → `aUbFactorAlign = CeilAlign(aUbFactor, blockSize/sizeof(D_T))`，MTE 行 padding 由这一对齐承担；此时 `innerAProd == innerAProdAlign == 1`，padding 全在 `aUbFactorAlign` 这边
- 若 aSplit 外移到更外的 A：aUbFactor 在中间维度，不必单独对齐；`aUbFactorAlign = aUbFactor`（最内 A 的对齐已经在 `innerAProdAlign` 里计入），此时 `innerAProd < innerAProdAlign`

**极小尾 A 场景**（tail A 且 axisShape[LastA] × sizeof(D_T) < blockSize，如 fp16 下 A2=3）：第一次循环就会把最内 A 对齐到一个 block；`innerAProdAlign` 直接吃下整整 `blockSize/sizeof(D_T)` 个元素的"对齐后"占用，`innerAProd` 仍是 axisShape[A2]=3。

### 5.2 Step 2：定 `rSplitAxisIdx` 与 `rUbFactor`

Step 1 已定下 `aUbFactorAlign × innerAProdAlign`（记为 `aUnit`，UB 内 A 维 **padded** 占用元素数）。先用 UB 预算反解"UB 内 R 维总元素数上界 `r.i_max`"，再从最内 R 向外走找切分点。完全镜像 §5.1.2 的 A 端逻辑——同样并行维护 `innerRProd`（actual）与 `innerRProdAlign`（padded）。

```cpp
// Step 2a：UB 预算反解 r.i_max（R 维 padded 总元素数上界）
int64_t aUnit         = aUbFactorAlign * innerAProdAlign;
int64_t outBytes      = N_out * aUnit * sizeof(D_T);                    // reduce 后只剩 A
int64_t bytesPerRElem = (DB * N_pre_reuse + N_pre_parallel) * sizeof(D_T)
                      + 2 * sizeof(float);                              // preIn 各槽 + tmpBuf 主+尾
int64_t r_i_max       = (ubAvailable - outBytes) / (aUnit * bytesPerRElem);  // 向下取整

// Step 2b：从最内 R 向外走，整根能装下就吸进 inner bundle
innerRProd      = 1;
innerRProdAlign = 1;
rSplit = LastRAxisIdx();
while (axisShape[rSplit] * innerRProdAlign <= r_i_max && 还有更外 R 轴):
    if (rSplit == LastRAxisIdx() && isTailR):
        // 最内 R 纳入 + tail R：burst 尾轴方向，UB 行按 block 对齐
        innerRProdAlign *= CeilAlign(axisShape[rSplit], blockSize / sizeof(D_T));
        innerRProd      *= axisShape[rSplit];                            // actual 不补
    else:
        innerRProdAlign *= axisShape[rSplit];
        innerRProd      *= axisShape[rSplit];                            // 中间 R 或 tail A：两份相等
    rSplit = 上一根 R 轴 idx;

// Step 2c：rUbFactor 取剩余预算除以 innerRProdAlign
rUbFactor = r_i_max / innerRProdAlign;        // 向下取整
rUbFactor = min(rUbFactor, axisShape[rSplit]);

if (isTailR && rSplit == LastRAxisIdx() && rUbFactor < axisShape[rSplit]):
    // rSplit 没外移、最内 R 就是 burst 尾轴，且 **实际在切 chunk**（rUbFactor < 整根 R）
    // 需要 FloorAlign 让每个 chunk 都按 block 整数倍走 burst
    rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
    if (rUbFactor == 0) return TILING_FAIL;   // 连一个 block 都装不下
// rUbFactor == axisShape[rSplit]（全载、单一 chunk）时跳过 FloorAlign：
//   单 chunk 不存在"chunk 之间对齐"问题，FloorAlign 反而会在 R < blockSize
//   时把 rUbFactor 打成 0（如 fp16 + R=8：FloorAlign(8, 16)=0）。
```

预算不等式的完整 5 类形式见 §5.4；`ubAvailable = ubSize - cacheBufUbSize`（先固定扣 16KB 缓存树）。postInBuf 默认复用 preIn，未单列。

几种典型走向：

- **多 R 轴（ARAR / ARARA / …）且最内 R 较小**：while 自然向外吸 R，rSplit 外移；最后 rUbFactor 落在某根更外的 R 上。
- **单 R 轴 + R 较大**：while 立即退出（没有更外 R），rSplit = 最内 R，`rUbFactor = r.i_max`。
- **所有 R 全载（rSplit 已是最外 R 且仍能装下）**：UB 还有余量 → §5.3 回头扩 A。
- **r.i_max < 1**：A 端取得过满，回 §5.1 缩 atmp 一档（如 fp16 256→128）重试。
- **tail R + 最内 R × sizeof(D_T) < blockSize**：分两种子情形：
  - **有更外 R**（rSplit 可外移）：CeilAlign 后 innerRProdAlign 已吃下一个 block，rUbFactor 由更外 R 给出。
  - **单 R 轴**（rSplit == LastR 且无更外 R）：rUbFactor 直接取整根 R（`= axisShape[rSplit]`），跳过 FloorAlign（见 Step 2c 守卫条件 `rUbFactor < axisShape[rSplit]`）。
  - 若连一个 block 都装不下、且无更外 R 兜底，tiling 返回 FAIL 交 group 模板。

> **关于 burst 尾轴对齐**（DataCopyPad 语义）：GM 侧 blockLen 可非 block 对齐，但 UB 行占用按 block 取整。所以预算里 burst 尾轴方向必须按对齐后字节计——A 端在 §5.1.2 用 `CeilAlign`，R 端在此处对最内 R 同样 `CeilAlign`，对未外移的 rUbFactor 用 `FloorAlign`（取"对齐后能装下的最大 R 元素数"）。

### 5.3 Step 3：R 全载后扩 A

若 `rUbFactor == axisShape[rSplit]` 且 rSplit 已经在最外 R（即所有 R 轴都全载进 UB），UB 还有余量，回头扩 A：

```cpp
if (rUbFactor == axisShape[rSplit] && 没有更外 R 轴):
    // R 端总占用已固定，UB 剩余空间全给 A
    // 把 r 部分代回预算，反解 aTotal = aUbFactorAlign × innerAProdAlign 的最大值
    atmp_new = SolveAFromUbBudget(rUbFactor, innerRProdAlign);
    atmp_new = min(atmp_new, ∏ 所有 A 轴 size);

    if (atmp_new > 当前 aUbFactor × innerAProdAlign):
        // 重做 5.1.2 反推 aSplit / aUbFactor，并行维护 innerAProd / innerAProdAlign
        innerAProd      = 1;
        innerAProdAlign = 1;
        aSplit = LastAAxisIdx();
        while (axisShape[aSplit] * innerAProdAlign < atmp_new && 还有更外 A 轴):
            if (aSplit == LastAAxisIdx() && !isTailR):
                innerAProdAlign *= CeilAlign(axisShape[aSplit], blockSize / sizeof(D_T));
                innerAProd      *= axisShape[aSplit];
            else:
                innerAProdAlign *= axisShape[aSplit];
                innerAProd      *= axisShape[aSplit];
            aSplit = 上一根 A 轴 idx;

        // ⚠ atmp_new 是 aTotal = aUbFactorAlign × innerAProdAlign 的预算上限。
        //   要落到合法对齐边界且不超预算，必须用 FloorDiv / FloorAlign（向下取），
        //   见 §5.0.4 / §5.2c。CeilDiv + CeilAlign 会把 aTotal × bytesPerRElem
        //   推到 ubAvailable 之上，预算瞬间塌（典型踩坑：aUbFactor=153 → CeilAlign
        //   到 160，预算多吃 (160-153)×denom 字节直接 UB 溢出）。
        aUbFactorAlign = FloorAlign(atmp_new / innerAProdAlign,
                                    blockSize / sizeof(D_T));
        if (aUbFactorAlign == 0) return TILING_FAIL;     // UB 不够装最小 1 个 block
        aUbFactor      = min(aUbFactorAlign, axisShape[aSplit]);
```

注意：
- 扩 A 时 aSplit 可能外移，`innerAProdAlign` 变大；要重新校验 cacheBuf 硬约束 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize`（见 [[reduce-ub-partition-rules]] §3.4）。但因为 rUbFactor 全载（cacheCount=1），单层上界 = cacheBufUbSize / sizeof(float) ≈ 4096 元素，A 一般够用。
- rUbFactor 不动，所以 R 的 MTE burst 不受影响。
- **`FloorAlign` 是硬要求**（§5.0.4）：`atmp_new` 是 aTotal 上限，CeilAlign 任何一步都会突破预算。这跟 §5.2c 反解 `rUbFactor` 时用 FloorAlign 同源——一切"从预算上限反推合法对齐值"的步骤都得向下取。

> **⚠ 扩 A 与多核并行度的紧张关系**：
>
> 扩 A 把 `aUbFactor` 顶到 `min(a_max_ub, ∏totalA)` 之后，若 `aBlkSplitAxisIdx == aSplitAxisIdx`（同根），§6.2 的同根约束 `aBlkFactor = max(aBlkFactor, aUbFactor)` 会把多核 factor 一并拉到同一水平，反过来压低 `usedCoreNum`。
>
> 典型情形（coreNum=56, fp32, K=8, a_max_ub ≈ 1160）：
>
> | totalA（aBlk 那根 A 维总长） | aUbFactor（扩 A 后） | aBlkFactor | usedCoreNum |
> |---|---|---|---|
> | 56 | 56 | 56 | 1 |
> | 1024 | 1024 | 1024 | 1 |
> | 4096 | 1160 | 1160 | 4 |
> | 65536 | 1160 | 1171 | 56 |
>
> 只有 `totalA ≥ coreNum × a_max_ub`（本例 fp32+K=8 时约 65K）才能用满核；中等 totalA（几百到几千）只用少数核——设计上"优先吃满 UB 一次性算完"，避免多核切碎后每核都要二次 chunk。
>
> 如果 profiling 发现中等 totalA 多核更优，可以在 §5.3 顶部对 `atmp_new` 加一道二次钳制（**非第一版必需**）：
> ```
> atmp_new = min(atmp_new, max(MAX_INNER_A_INIT_ELEM, CeilDiv(totalA, coreNum)))
> ```
> 这会把扩 A 上限压回"每核至少分到一个 cacheline 的 A"，让 usedCoreNum 不被极端拉低。

### 5.4 UB 占用反解公式（完整参考）

§5.2 给出的是反解 rUbFactor 时用到的合并形式。完整 5 类预算复用 [[reduce-ub-partition-rules]] §4.2 的 budget 不等式：UB 占用按 **对齐后** 尺寸计（DataCopyPad 会自动 padding），把"一路 preIn 的内层 UB 行元素数"记作 `unit = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign`，则：

```
DB × N_pre_reuse × unit × sizeof(D_T)                          // 复用槽 preIn
+ N_pre_parallel × unit × sizeof(D_T)                          // 并行槽 preIn
+ 2 × unit × sizeof(float)                                     // tmpBuf 主+尾
+ N_out × (aUbFactorAlign × innerAProdAlign) × sizeof(D_T)     // outBuf (reduce 后只有 A)
≤ ubAvailable
```

> 关键点：`r.i` 取 rSplit chunk 长度（= rUbFactor）；`r.i × innerRProdAlign` 是单 A 行内 R 维 padded 元素数（含最内 R 的 CeilAlign），`aUbFactorAlign × innerAProdAlign` 是 padded A 占用。这样在极小尾 A 场景（如 axisShape=3）也不会少算 padding。

注：N_pre_reuse / N_pre_parallel / N_out 由具体算子决定，泛化骨架里作为可配置常量。

> **⚠ 两套字段（`innerAProd` vs `innerAProdAlign`，`innerRProd` vs `innerRProdAlign`）的用途分工**（CPU 模拟验证中实际踩过的坑）：
> - **Align 字段（padded）** 用于：UB 占用预算 / UB 行 stride / DataCopyPad `srcStride` / `preReduceUbSize` / `tmpBufUbSize` / cacheBuf 硬约束 / **ReduceSum `srcShape` 中"内层 burst-tail bundle"维度**
> - **actual 字段（未补）** 用于：数据形状语义 / **CopyOut `blockCount`**（多轴 A_bundle 塌成单一行数）/ CopyIn 各轴 axisShape 拆分 / **ReduceSum `srcShape` 中"外层非 burst-tail bundle"维度** / 输出元素总数校验
> - **典型混淆**：fp32 + 最内 A axisShape=6 时 `innerAProdAlign` 含因子 8（CeilAlign）、`innerAProd` 含因子 6；差这 2 个元素就会让 CopyOut 多写或 ReduceSum 入参错。
> - **切在尾轴特例**（aSplit == LastA，或 isTailR && rSplit == LastR）：padding 全在 `aUbFactorAlign` / `rUbFactor` 不动而是靠 chunk 外 burst-tail 行对齐处理；此时 `innerAProd == innerAProdAlign == 1`（或 R 端同理），**actual 推不出 Align**——这就是必须存两套字段而非派生的根本原因。

---

## 六、多核切分策略（normal）

### 6.1 选 A 轴

从外向内遍历 A 轴（即下标为 0, 2, 4, ...），取**第一根**满足下式的 A 轴作为 `aBlkSplitAxisIdx`：

```
axisShape[i] × ∏(j<i, axisType[j]=A) axisShape[j]  ≥  coreNum
```

> 实操等价于：先把所有更外层的 A 轴乘起来作为基线，加上当前 A 轴后是否够 coreNum。

如果遍历完所有 A 轴仍不够 coreNum，取最里面那根 A 轴（即 `aSplitAxisIdx` 那根 A 或更外），并接受降核 —— `usedCoreNum < coreNum`，剩余核 idle。

### 6.2 计算 `aBlkFactor`

```cpp
// 外层 A 轴贡献的并行维度
int64_t outerAProd = ∏(更外层 A 轴 size);          // §6.1 已用过
int64_t coreNum_eff = max(1, coreNum / outerAProd); // 留给 aBlk 自身切的核数

aBlkFactor = CeilDiv(axisShape[aBlkSplitAxisIdx], coreNum_eff);

if (aBlkSplitAxisIdx == aSplitAxisIdx) {
    // 同根：aBlk 切完后还会在同一根上做 aUbFactor 二次切
    aBlkFactor = max(aBlkFactor, aUbFactor);       // 每核至少装一次 UB
    // ⚠ 当 §5.3 触发扩 A 后 aUbFactor 可能很大，这里的 max() 会反过来压低 usedCoreNum——
    //   完整紧张关系与缓解策略详见 §5.3 末尾警示块。
}

// 实际占用的核数 = 外层 A 多核组合数 × aBlk 切片数
usedCoreNum = outerAProd * CeilDiv(axisShape[aBlkSplitAxisIdx], aBlkFactor);
usedCoreNum = min(usedCoreNum, coreNum);           // 物理核数上限
```

**关于 GM 端对齐**：MTE / DataCopyPad 读写 GM 时 **不要求 block 对齐**，GM 上可以按 1Byte 对齐自由读写；多核写回时即使两核各占同一 32B 颗粒内的不同字节，硬件也会正确合并、不丢数据。**只有 UB 侧（行 stride、buffer 起始地址）才有对齐约束**，这部分已经由 `aUbFactorAlign` 承担（见 §5.2）。所以 aBlkFactor 不需要任何额外的 GM 对齐处理。

**blockIdx → (外层 A 多维索引, aBlk 切片号) 的映射**：

```
slicesPerOuter = CeilDiv(axisShape[aBlkSplitAxisIdx], aBlkFactor);
flatIdx = blockIdx;
aBlkSliceIdx  = flatIdx % slicesPerOuter;          // aBlk 上的切片号
outerFlat     = flatIdx / slicesPerOuter;          // 外层 A 组合的扁平 idx
// outerFlat 再按外层各 A 轴 size 反向 unravel，得到每根外层 A 的当前 idx
```

每核处理：固定一组外层 A 索引（由 `outerFlat` unravel 得到）+ aBlk 上 `[aBlkSliceIdx × aBlkFactor, (aBlkSliceIdx+1) × aBlkFactor)` 段。

### 6.3 约束

- `aBlkSplitAxisIdx ≤ aSplitAxisIdx`（多核切的 A 不能比 UB 切的 A 更内）。
- 若 `aBlkSplitAxisIdx == aSplitAxisIdx`：先按多核划分这根 A，每核再切 `aUbFactor`，每核处理 `CeilDiv(aBlkFactor, aUbFactor)` 个 UB chunk。
- 若 `aBlkSplitAxisIdx < aSplitAxisIdx`：每核处理 `aBlkFactor` 个 aBlk 元素 × ∏(aBlk 与 aSplit 之间的所有外层轴) × aSplit 完整轮次；aBlkFactor 与 aUbFactor **不需** `max` 关系。

---

## 七、外层 loop 与扁平化

### 7.1 外层 loop 顺序

嵌套结构分三层：**外层 A（含 aSplit chunk）→ 外层 R 扁平为 `rIdx`（含 rSplit chunk，见 §7.2）→ UB 内 CopyIn/Compute/ReduceSum**。
A/R **不交错嵌套**——交错会破坏"一棵缓存树 ↔ 一组 A 外层定值下的 R 累加结果"的不变量。GM offset 由 `axisStride × idx` 累加得出，与 loop 顺序无关，重排不影响访存正确性。

外层 loop 涵盖的轴：

- **A 轴 `idx ≤ aSplit`**：
  - `idx < aBlkSplit`（左侧 A）：已被多核 `outerFlat` 解码成固定 idx（§6.2），**不嵌套**循环。
  - `idx == aBlkSplit < aSplit`（aBlk 自身且不同根）：**显式枚举本核段内每个 aBlk_val ∈ [aBlkStart, aBlkEnd)**，每个 aBlk_val 单独跑一棵 cache tree——这样 cache tree 单元只含 `aUbFactorAlign × innerAProdAlign`，§5.4 预算公式中不出现 aBlkFactor 因子。
  - `aBlkSplit < idx < aSplit`（中间 A）：纯 host loop，按整根 `axisShape[idx]` 迭代。
  - `idx == aSplit`：按 `aUbFactor` 切 chunk 迭代（chunk 范围见下）。
  - `idx == aBlkSplit == aSplit`（同根）：chunk 限制在本核段 `[aBlkStart, aBlkEnd)` 内；不需要额外 aBlk_val loop。
- **R 轴 `idx ≤ rSplit`**：全部扁平进 `rIdx`，含 rSplit 自身的 `CeilDiv(axisShape[rSplit], rUbFactor)` chunk。
- **`idx > max(aSplit, rSplit)` 的轴**：全部驻 UB，由 `innerAProd / innerRProd` 表示。

伪码：

```text
// blockIdx 解码（§6.2）：
//   outerFixedIdx[]  := aBlkSplit 左侧每根外层 A 的具体 idx
//   [aBlkStart, aBlkEnd) := 本核在 aBlkSplit 那根 A 上的段

// 外层 A 嵌套：
//   - aBlkSplit != aSplit 时，先枚举 aBlk_val ∈ [aBlkStart, aBlkEnd)，每个 aBlk_val 是
//     独立 cache tree 的"外层 A 固定坐标"，等价于一根额外的"中间 A 轴"
//   - aBlkSplit == aSplit 时，aBlk 段值由后面 aChunk loop 在 aSplit 上覆盖，aBlk_val
//     退化为单次 dummy，不实际迭代
aBlkValRange = (aBlkSplit != aSplit) ? [aBlkStart, aBlkEnd) : { dummy };
for aBlk_val in aBlkValRange:
    // 中间 A 轴嵌套（按 idx 从小到大）
    for each i_A in { i | aBlkSplit < i < aSplit, axisType[i] == A }:
        for a_mid_idx[i_A] in [0, axisShape[i_A]):
            // aSplit 自身的 chunk 迭代
            aRange = (aBlkSplit == aSplit) ? [aBlkStart, aBlkEnd)
                                           : [0, axisShape[aSplit]);
            for aChunk in [0, CeilDiv(|aRange|, aUbFactor)):
                a_off = aRange.start + aChunk * aUbFactor;
                a_len = min(aUbFactor, aRange.end - a_off);

                ClearCacheTree();
                // 外层 R + rSplit chunk 扁平为 rIdx（§7.2）
                for rIdx in [0, rLoopCntTotal):
                    (r_outer_idx[], rChunk) = UnravelR(rIdx);
                    // GM offset 公式（§8.1）"外层 idx" 集合现在包含 aBlk_val
                    CopyIn  + Compute + ReduceSum + DoCaching(rIdx);

                PostElewise();
                CopyOut();   // 写回 (aBlk_val, mid A, a_off..a_off+a_len) 段 × innerAProd
```

> 退化情形：
> - 无中间 A 轴（如 AR / ARA / ARAR，aBlkSplit 与 aSplit 之间没有其他 A）：`for each i_A` 集合为空，aBlk_val loop 直接进入 aChunk loop。
> - `aBlkSplit == aSplit`（同根，常见于小 shape）：aBlk_val loop 退化（单次 dummy），`for each i_A` 集合也为空，aChunk 范围限制在本核段。
> - **`aBlkSplit < aSplit` 且 aBlkFactor > 1**（大 shape 触发）：aBlk_val loop 实际迭代 aBlkFactor 次，每次一棵独立 cache tree——这是 §5.4 cacheBuf 预算 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float)` 不乘 aBlkFactor 的前提。
> - 单 R 轴（如 AR / ARA）：`rIdx` 范围 = `CeilDiv(axisShape[rSplit], rUbFactor)`，UnravelR 只剩 rChunk 一维。

### 7.2 扁平化外层 R 给二分累加用

二分累加 [[reduce-bisection-algorithm]] 需要一个 **单一线性的 R 迭代计数 `rIdx`**：

```cpp
// 外层 R 轴循环（rSplit 左侧的所有 R 轴 + rSplit 那根 R 的 outer chunk 段）
outerR_total = ∏(R axis idx < rSplitAxisIdx) axisShape[i]
             × CeilDiv(axisShape[rSplitAxisIdx], rUbFactor);
rLoopCntTotal = outerR_total;
```

> 重要：**A 轴的外层循环不参与 rLoopCntTotal**。每跨一个 A 外层迭代，整棵缓存树要重新开始（写出当前 A 段的 reduce 结果，清缓存树）。所以缓存树是"每个 A 外层 chunk × 一棵"，复用同一块 cacheBuf。

伪码：

```cpp
for each blockIdx 分到的 A 外层 chunk: 
    for each A 外层 inner-loop 组合:
        ClearCacheTree();
        for rIdx in [0, rLoopCntTotal):
            // rIdx → (外层 R axis 多维索引, rSplit 那根 R 的 chunk idx)
            CopyIn → Compute → ReduceSum → DoCaching(rIdx)
        result = GetCacheRoot();
        // 此时 result 形状 = (a.i × innerAProd,) 一段
        PostElewise(result);
        CopyOut(result);
```

`rIdx → 多维索引` 用类似 unravel 的方式从外向内拆，stride 信息来自 tilingdata 的 axisStride。

### 7.3 缓存树算法（GetCacheID + DoCaching）

§7.2 把所有外层 R 扁平化为一根 `rIdx`，每次 ReduceSum 出来的结果按"完全二叉树缓存"的方式存入 `cacheBuf`，最终 `cacheBuf[(cacheCount - 1) × dimAAlign]` 即树根（所有 R 累加的最终结果）。详细算法骨架沉淀在 [[reduce-bisection-algorithm]]；本节给出 normal 模板用到的最小核心：`GetCacheID` 公式 + `DoCaching` 吸收逻辑 + UpdateCache VF 实现。

#### 7.3.1 `GetCacheID` 公式

```cpp
int64_t GetCacheID(int64_t idx) {
    return count_ones(idx ^ (idx + 1)) - 1;
}
```

**位运算原理**：`idx ^ (idx+1)` 把低位连续的 1 翻转为 0、最低的 0 翻转为 1，结果是"`idx+1` 进位影响的所有位"组成的 mask；其中 1 的个数 - 1 即当前 idx 应该写入的缓存层级。

cacheID 在迭代中的演化表（前 8 次）：

| idx | 二进制 | idx^(idx+1) | ones | cacheID | 含义 |
|-----|--------|------------|------|---------|------|
| 0   | 000    | 001        | 1    | 0       | 叶子层（level 0），直接覆盖写 |
| 1   | 001    | 011        | 2    | 1       | level 1：吸收 level 0 后覆盖写 |
| 2   | 010    | 001        | 1    | 0       | 新叶子层（level 0），直接覆盖写 |
| 3   | 011    | 111        | 3    | 2       | level 2：吸收 level 0 与 1 后覆盖写 |
| 4   | 100    | 001        | 1    | 0       | 新叶子层 |
| 5   | 101    | 011        | 2    | 1       | level 1：吸收 level 0 |
| 6   | 110    | 001        | 1    | 0       | 新叶子层 |
| 7   | 111    | 1111       | 4    | 3       | level 3：吸收 level 0/1/2 |

**关键规律**：每当 idx 达到 `2^k - 1`（即 `0b111...1`，k 个 1）时，会写入 level k 并吸收所有更低层；其他迭代写入低层 / 中层。这是完全二叉归约树在位运算上的等价表达。

#### 7.3.2 `DoCaching` 吸收伪码

```
DoCaching(cacheID, result):
    for j = 0 to cacheID - 1:
        result = result ⊕ cache[j]      // ⊕ = vector Add
    cache[cacheID] = result               // 覆盖写本层
```

要点：
- **先吸收所有更低层，再覆盖写本层**——吸收完后低层数据已并入本层，下次轮到这些低层时直接覆盖即可，不必清零
- `cache[i]` 在 UB 里的起点 = `cacheBuf_base + i × dimAAlign`，每层占 `dimAAlign = aUbFactorAlign × innerAProdAlign` 个 fp32
- 全部 `rLoopCntTotal` 次迭代跑完后，最高层 `cache[cacheCount - 1]` 即树根
- 每个 A 外层 chunk 进入前必须 `ClearCacheTree()` 把整个 cacheBuf 清零（避免上一 chunk 残留）

#### 7.3.3 UpdateCache VF 实现骨架

把 ReduceSum 的输出（位于 tmpBuf 前 `dimAAlign` 个 lane）写入 cacheBuf 层 `cacheID`：

```cpp
const uint32_t laneN = dimAAlign;                           // valid lane 数（reduce 后 A bundle 真实大小）
// cacheBuf 每层 stride 必须按 fp32 block 对齐（32B = 8 lane）：VF DataCopy 强制 32B 对齐起点
//   ARA 路径下 dimAAlign 已是 bsElem 倍数（fp32:8 / b16:16），levelStride == dimAAlign
//   AR  路径下 dimAAlign=1（A bundle 单元素），必须 CeilAlign 到 8 lane，否则
//     cacheBuf + cacheID*1 非 32B 对齐，HW 访问出错（典型现象：多 chunk 时 reduce 结果错乱）
constexpr uint32_t BLOCK_F32 = 32 / sizeof(float);          // = 8
const uint32_t levelStride = (laneN + BLOCK_F32 - 1) / BLOCK_F32 * BLOCK_F32;
const int32_t  levelOff = cacheID * levelStride;            // 本层在 cacheBuf 中的起点（32B 对齐）
uint32_t remaining = laneN;
uint16_t repeatTime = (laneN + VL_F32 - 1) / VL_F32;

__VEC_SCOPE__ {
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    const uint16_t cacheLvlU16 = static_cast<uint16_t>(cacheID);

    for (uint16_t i = 0; i < repeatTime; ++i) {             // A 维分段（VL_F32 = 64 lane）
        int32_t off = i * VL_F32;
        mask = AscendC::Reg::UpdateMask<float>(remaining);  // 自动递减 VL_F32

        // 1) 加载本轮 ReduceSum 结果
        AscendC::Reg::DataCopy(aReg, srcAfterReduceSum + off);

        // 2) 吸收所有低层 cache[0..cacheID-1]（用 levelStride，不是 laneN）
        for (uint16_t j = 0; j < cacheLvlU16; ++j) {
            int32_t jOff = j * levelStride + off;
            AscendC::Reg::DataCopy(bReg, cacheBuf + jOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
        }

        // 3) 覆盖写入 cache[cacheID]
        AscendC::Reg::DataCopy(cacheBuf + levelOff + off, aReg, mask);
    }
}
```

要点：
- **双层 uint16_t 循环**：外层按 A 维 VL_F32 分段，内层按 cacheID 吸收
- 内层循环次数 = `cacheID`，编译期常量为 0 时退化为"加载 + 直接写"（level 0 路径）
- `mask = UpdateMask<float>(remaining)` 自动递减；末段不足 VL_F32 时自然收窄
- 若 `dimAAlign < VL_F32`（单段处理完），外层只跑 1 次
- `cacheBuf`、`srcAfterReduceSum` 在 `__VEC_SCOPE__` 外取 `__ubuf__ float*` 缓存好（VF 内禁止访问类成员变量）
- **`levelStride` 与 `laneN` 的区别**：`laneN`=valid 数据 lane 数（决定 mask 和 repeatTime），`levelStride`=cacheBuf 每层在 fp32 lane 上的物理 stride（32B 对齐），两者只在 AR + A bundle=1 等极小 A 场景背离。同样的 `levelStride` 必须用于 PostElewise 取 root：`rootOff = (cacheCount - 1) × levelStride`

#### 7.3.4 与 `bisectionPos / bisectionTail` 的关系

主骨架 §11.2 调用 `DoCaching` 的次数 = `bisectionPos`，按 §11.0.2 数据流图拆成 Phase A（`bisectionTail` 次主-尾配对）+ Phase B（`bisectionPos - bisectionTail` 次主块独立）。每次 `DoCaching` 的 cacheID 都按 `GetCacheID(rIdx)` 取，rIdx 是配对后的索引（Phase A 用 i，Phase B 用 i）——所有 rIdx 落在 `[0, bisectionPos)` 区间内，正好填满 cacheCount = log₂(bisectionPos) + 1 层完全二叉树。

---

## 八、GM 偏移计算

### 8.1 输入起始偏移

对外层 loop 当前的多维索引 `(i0, i1, ..., i_{N-1}_outer_part)`，GM 起始 offset：

```
offset_in = Σ_{i 是外层 idx} idx_i × axisStride[i]
          + a.o_chunk × aUbFactor × axisStride[aSplitAxisIdx]
          + r.o_chunk × rUbFactor × axisStride[rSplitAxisIdx]
```

> 一次 chunk 起始 GM 地址确定后，这块 GM 数据怎么按 §2.1 rule 1 装成 bundled UB layout，详见 §8.3。

### 8.2 输出偏移与 CopyOut

#### 8.2.1 GM 输出 stride

输出 shape = 各 A 轴 size 顺序拼接（连续、紧凑），无 R 维：

```
output_strides[k_A] = ∏(更内 A 轴的 size)        // k_A 是第几根 A 轴（从外向内 0..M-1）
offset_out = Σ_{k_A} a_idx_{k_A} × output_strides[k_A]
           + a.o_chunk × aUbFactor × output_strides[ aSplit 对应的 A 轴序号 ]
```

输出在 GM 上按 A 轴维度序紧密写回，R 轴在输出中完全消失。

#### 8.2.2 UB 输出布局与 CopyOut

ReduceSum 把 R 合掉之后，UB 上保留的 A_bundle 与 CopyIn 时的结构一致。**关键不同**：**输出 GM 上没有 R 轴穿插**，纯 A 轴 dense 排列。所以**无论 A_bundle 有几根 A 轴，CopyOut 永远塌成 2D，一次 DataCopyPad 搞定**——不需要 Loop 模式、不需要 host for 拆外层。这与 §8.3 CopyIn 不对称，是 reduce 输出形态简化带来的便利。

| pattern tail | UB 输出布局 | 最内 A 是否 padded | CopyOut |
|--------------|------------|------------------|---------|
| tail R | `[A_bundle 紧密]`（A 不是 burst 尾轴）| ❌ 不 padded | 单次 DataCopyPad 紧密搬出 |
| tail A | `[A_bundle, 最内 A 按 block 对齐]` | ✅ padded | 单次 DataCopyPad；`blockLen` 取最内 A 真实字节，UB 行尾 padding 由 "blockLen 向上 32B 对齐" 的自然行间距吸收 |

**为什么 CopyOut 总能塌 2D**：
- **CopyIn**：GM 上 A/R 轴交错，bundle 转置需要分层 stride → 必须用 `blockCount + loop1Size + loop2Size`（甚至 host for）展开（§8.3）
- **CopyOut**：GM 输出 = 纯 A 轴 dense，UB A_bundle 也是 row-major dense（除最内 A padding），**所有外层 A 轴的 stride 都是 "下一层乘积"，完全连续**——多轴外层 A 一口气合并成单个 `blockCount`

**通用字段映射**（任意 K 根 A 轴的 A_bundle）：

```
blockLen   = axisShape[LastA] × sizeof(D_T)
           // 最内 A 真实字节（DataCopyPad 自动按 32B 上对齐处理行尾 padding）

blockCount = (aUbFactor × innerAProd) / axisShape[LastA]
           // 所有外层 A 轴乘积 = 总行数。innerAProd 这里是 actual（裸名）；等价于 aUbFactor × ∏(A axis idx > aSplit AND ≠ LastA, axisShape)

srcStride  = 0
           // UB 行间隔 = blockLen 向上 32B 对齐 = innerA_align × sizeof，
           //   恰好是 DataCopyPad 在 srcStride=0 时的默认行为

dstStride  = 0
           // GM 输出 dense，相邻行 GM 偏移差 = blockLen
```

**典型例 1**（pattern `A0R0A1R1A2`，aSplit=A1，A_bundle = `[aUbFactor(A1), A2]`，2 根 A 轴）：

```cpp
blockLen   = A2 × sizeof(D_T);     // 最内 A2 真实字节
blockCount = aUbFactor;             // 1 根外层 A
srcStride  = 0;                     // UB 行间隔自动 = A2_align × sizeof
dstStride  = 0;                     // GM dense
```

**典型例 2**（pattern `A0R0A1R1A2R2A3R3A4`，aSplit=A0，A_bundle = `[aUbFactor(A0), A2, A4]`，3 根 A 轴）：

```cpp
blockLen   = A4 × sizeof(D_T);     // 最内 A4 真实字节
blockCount = aUbFactor × A2;        // 外层 2 根 A 塌成一维
srcStride  = 0;                     // UB 行尾 padding 自动吸收
dstStride  = 0;                     // GM dense
```

对比 §8.3.3 CopyIn 同 pattern（5 根轴 bundle）需要 `blockLen / blockCount / loop1Size / loop2Size` 四字段 + host for 拆外层，**CopyOut 永远只需要 `blockLen + blockCount`**。

> **极小 C / 极小 A 场景**：`axisShape[LastA] × sizeof(D_T) < blockSize` 时 `blockLen` 仍填真实字节，DataCopyPad 按一个完整 block 的 UB 行间距搬出；输出 GM 上 dense 行间距 = blockLen 字节。

### 8.3 CopyIn 如何生成 bundled UB layout

CopyIn 的不变量（§2.1 rule 1）：UB 出来必须是 bundled——A 轴聚一段、R 轴聚一段。GM 上 A/R 轴交错（stride 严格递减），所以 CopyIn 通常需要 `DataCopyPad` 配合 `SetLoopModePara` / `ResetLoopModePara` 完成"转置"装入。完整 API 用法见 [[DataCopyPad_detail]]。

#### 8.3.1 字段映射规律

UB bundled layout 从最内（burst 尾轴）向外，逐根映射到 DataCopyPad / Loop 模式字段：

| UB 轴位置（从内到外） | 对应字段 | 平台支持 |
|----------------------|---------|---------|
| 第 1 根（burst 尾轴）| `blockLen`（byte，有效字节数）| 所有 |
| 第 2 根 | `blockCount` | 所有 |
| 第 3 根 | `loop1Size` | 仅 Ascend 950 |
| 第 4 根 | `loop2Size` | 仅 Ascend 950 |
| 第 5 根及更外 | **host kernel for 循环** | 所有 |

stride 字段两种语义（极易混淆）：

- `DataCopyExtParams.srcStride / dstStride`（`blockCount` 维度对应）→ **gap（尾→头）**，需要减一次 blockLen
- `LoopModeParams.loop*SrcStride / DstStride`（`loop1/2Size` 维度对应）→ **advance（头→头）**，直接用 `axisStride × sizeof(D_T)`

完整公式与 stride 单位（byte vs datablock）详见 [[DataCopyPad_detail]] §5.2~5.5。

#### 8.3.2 例 1：tail R 中等 pattern（单次搞定）

pattern `A0R0A1R1`，aSplit=A1，rSplit=R0，UB 排布 `[A1.i, R0.i, R1_align]`（3 根轴）。

Ascend 950 上单次 DataCopyPad + Loop 模式：

| 字段 | 取值 |
|------|------|
| `blockLen` | `R1 × sizeof(D_T)` 字节（burst 尾轴 = 最内 R） |
| `blockCount` | `R0.i`（rSplit chunk） |
| `loop1Size` | `A1.i`（aSplit chunk） |
| `loop2Size` | 1（未用） |

A2/A3 没有 Loop 模式时，A1.i 必须 host for 跑。

#### 8.3.3 例 2：tail A 深 pattern（host for 拆外层）

pattern `A0R0A1R1A2R2A3R3A4`，aSplit=A4，rSplit=R0，UB 排布 `[R0.i, R1, R2, R3, A4.i_align]`（5 根轴），**超出单次能力**。

Ascend 950 上把最外的 R0.i 拆出来作为 host for，剩 4 根用 Loop 模式：

```
for r0 in [0, R0.i):
    DataCopyPad:
        blockLen   = A4.i × sizeof(D_T)
        blockCount = R3
        loop1Size  = R2
        loop2Size  = R1
```

完整代码骨架（含 stride 公式、`SetLoopModePara` / `ResetLoopModePara` 调用、`baseGmOffset` 怎么算）见 [[DataCopyPad_detail]] §11.4。

A2/A3 不能用 Loop 模式时，要再加 2 层 host for（外加 R1、R2 两层），共 3 层 host for + 1 次 DataCopyPad。

#### 8.3.4 CopyOut 没有 bundled 转置问题

输出在 GM 上只剩 A 轴、连续紧凑（§8.2.1），多数情况单次 DataCopyPad 即可；tail A 且 innerAProd > 1 时按行搬运处理 padding（§8.2.2）。

---

## 九、UB buffer 布局

完全沿用 [[reduce-ub-partition-rules]] 第二节五分类：

```
preInBuf  (N_pre 路, D_T, 主链路开 DB)         // 一次 CopyIn 真实数据 a.i × innerAProd × r.i × innerRProd 元素（actual）；UB 占用按 a.i_align × innerAProdAlign × r.i × innerRProdAlign 算（padded）；
                                              //  UB 排布按 §2.1 rule 1 的 bundled layout（tail R → [A_bundle, R_bundle]，
                                              //  tail A → [R_bundle, A_bundle]），burst 尾轴方向按 block 对齐 padding 由 MTE 完成
tmpBuf    (2 份, fp32)                         // 主+尾，二分累加 Phase A 用
cacheBuf  (1 份, 16KB)                         // 单棵缓存树，每 A 外层 chunk 清零一次
outBuf    (N_out 路, D_T, 不开 DB)             // 大小 = aUbFactorAlign × innerAProdAlign（reduce 后只剩 A，需 block 对齐）
                                              //  **必须与 tmpBuf 物理分离**：AscendC ReduceSum src/dst 不支持地址重叠
                                              //  （AscendC API 通用约束）；reduce 结果写到 outBuf，不能 in-place 覆盖 tmpBuf。
```

> **burst 尾轴单位（取决于 tail 类型）**：
> - tail R：burst 尾 = 最内 R 行，单位 = `R_inner_align` 元素；UB"行"在 R bundle 内部
> - tail A：burst 尾 = 最内 A 行，单位 = `aUbFactorAlign × innerAProdAlign` 元素；UB"行"是 A bundle（按 padded 算 UB 占用）
>
> `postInBuf` 默认复用 `preInBuf` 物理槽，tilingdata 里 `postReduceUbSize ≤ preReduceUbSize` 即可。
>
> **极小尾轴提醒**：当 burst 尾轴 size × sizeof(D_T) < blockSize（如 tail A、fp16 下最内 A=3；或 tail R、fp16 下最内 R=3），有效元素数与对齐尺寸严重背离（3 vs 16）；MTE 写回时 blockLen 仍用真实字节，UB 行 stride 按对齐尺寸算。tail R 时 padding 区还会进入 ReduceSum，必须在调用前清零。

---

## 十、Tiling

### 10.0 Tiling 工程规则

**严格遵守**（这些不是 normal 模板专属，是所有 tiling 代码的工程基线）：

1. **硬件信息必须走 platform 接口，严禁写死**：
   - `coreNum` → `ascendcPlatform.GetCoreNumAiv()`
   - `ubSize` → `ascendcPlatform.GetCoreMemSize(UB, ubSize)`
   - `blockSize` → `Ops::Base::GetUbBlockSize(context)`（**不要写 32**）
   - `cacheLineSize` → `Ops::Base::GetCacheLineSize(context)`（**不要写 256/512**）
   - `vectorSize` → `Ops::Base::GetVRegSize(context)`
   - 每个返回值都要校验非 0（0 表示获取失败）

2. **shape / dtype 校验必不可少**：每个输入 shape 与算子约定（如 `(K, C)`）匹配；dtype 在支持集合内（如 fp16/bf16/fp32）。

3. **合轴逻辑必不可少**：去 1 → 合并连续同类轴 → 必要时补 1（见 §一）。即使当前算子 shape 简单，合轴函数也要写——后续 shape 扩展时复用。

4. **合轴、切分函数必须封装成独立函数**：可独立单元测试。tiling 主入口只串流程，不做内联计算。

5. **每个函数有效代码行数（除空行、注释）≤ 50 行**。超过就拆。

6. **`OP_LOGE` 必须含具体变量值**：

   ```cpp
   // ✅ OK
   OP_CHECK_IF(aPre != aPost,
               OP_LOGE(context, "A-axis mismatch: preReduce A=%ld vs postReduce A=%ld", aPre, aPost),
               return ge::GRAPH_FAILED);

   // ❌ NOT OK
   OP_CHECK_IF(aPre != aPost,
               OP_LOGE(context, "A-axis mismatch"),
               return ge::GRAPH_FAILED);
   ```

7. **tilingdata 每个字段必须 `OP_LOGI` 打印**：tiling 完成后用 INFO 级日志输出所有字段值，方便联调和精度追查。

### 10.1 Tiling Context API 速查

context 接口参考 [https://www.hiascend.com/document/detail/zh/canncommercial/850/API/basicdataapi/atlasopapi_07_00555.html](https://)。本节摘 normal 模板要用的 5 类调用。

**硬件信息**：

```cpp
auto* platformInfo = context->GetPlatformInfo();
OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

int64_t  coreNum = ascendcPlatform.GetCoreNumAiv();
uint64_t ubSize  = 0;
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

int64_t blockSize     = Ops::Base::GetUbBlockSize(context);
int64_t cacheLineSize = Ops::Base::GetCacheLineSize(context);
int64_t vectorSize    = Ops::Base::GetVRegSize(context);
```

**Shape**：

```cpp
auto inputShape = context->GetInputShape(idx);              // 按索引
OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
auto storageShape = inputShape->GetStorageShape();
auto shape = Ops::NN::OpTiling::EnsureNotScalar(storageShape); // 标量防护

int64_t rank      = shape.GetDimNum();
int64_t dim0      = shape.GetDim(0);
int64_t totalElem = shape.GetShapeSize();
```

**Dtype（→ 字节数）**：

```cpp
auto inputDesc = context->GetInputDesc(idx);
OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
ge::DataType dt   = inputDesc->GetDataType();
int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dt));
```

**Attr**：按 REG_OP 顺序索引，**不按名字**。

```cpp
auto attrs = context->GetAttrs();
OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
const float*  momentum = attrs->GetAttrPointer<float>(0);   // index 0：第一个 attr
const float*  epsilon  = attrs->GetAttrPointer<float>(1);
// 也可用便捷封装：attrs->GetFloat(0) / GetInt(0) / GetBool(0) / GetStr(0)
// 本质等价 GetAttrPointer<T>(idx)。复合类型（ContinuousVector / Tensor）只能用 GetAttrPointer<T>。
```

**Workspace / BlockDim / TilingKey**（在 tiling 末尾）：

```cpp
size_t* workspace = context->GetWorkspaceSizes(1);
OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
workspace[0] = computedWorkspaceSize;                       // normal 模板 = 0

context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
context->SetTilingKey(tilingKey);
```

### 10.2 Tiling 算法骨架

```cpp
GenericReduceTiling(context):
    GetPlatformInfo()                         // coreNum, ubSize, blockSize, cacheLineSize
    GetShapeAttrsInfo()                       // 原始 shape, dtype

    // ─── pattern 预处理（§1.1，四步顺序不可换）───
    DropSizeOneAxes();                        // 去 1：所有 size==1 的 A/R 整根删除；
                                              //   若 ∏shape==1 会清空，保留 1 根 A=1 占位
                                              //   （§1.1 步骤 1 非空保留不变量）
    FuseAxis();                               // 合轴：连续 A→1，连续 R→1
    PadLeadingOneA();                         // 补 leading A：若第 0 轴是 R，前置 size=1 的 A 轴
    PadAraIfPureA();                          // 补 ARA：若仍无 R，前置 [A=1, R=1]（§1.1 第 4 步；
                                              //   绝不能改为末尾补 R=1，否则 burst 尾轴退化）

    if (axisNum < 2 || axisNum > 9) return FAIL;

    isTailR = (axisNum % 2 == 0);

    // 1) 选 UB 切分（默认最内）
    aSplitAxisIdx = LastAAxisIdx();
    rSplitAxisIdx = LastRAxisIdx();
    // 并行维护 actual 与 Align 两套（详见 §5.1.2 / §5.2）
    innerAProd       = Prod(axisShape[i] for i > aSplitAxisIdx, A 类型);                                    // actual
    innerAProdAlign  = Prod(... with axisShape[LastA] replaced by CeilAlign(axisShape[LastA], BS) if !isTailR && aSplit < LastA);  // padded（仅 tail A 时 LastA 是 burst 尾轴）
    innerRProd       = Prod(axisShape[i] for i > rSplitAxisIdx, R 类型);                                    // actual
    innerRProdAlign  = Prod(... with axisShape[LastR] replaced by CeilAlign(axisShape[LastR], BS) if isTailR && rSplit < LastR);  // padded

    // 2) 算 aUbFactor / rUbFactor（按 tail R / tail A 分支）
    if (isTailR) {
        ComputeUbFactorTailR(...);    // Case A
    } else {
        ComputeUbFactorTailA(...);    // Case B
    }

    // 3) 多核切分（动态选 A 轴）
    PickBlockSplitAAxis();
    ComputeBlkFactor();

    // 4) 算 rLoopCntTotal、UB sizes
    rLoopCntTotal = OuterRProd() * CeilDiv(axisShape[rSplitAxisIdx], rUbFactor);
    ComputeUbSizes();                  // preReduceUbSize / postReduceUbSize / tmpBufUbSize

    // 5) 填 tilingdata、tilingkey、blockDim、workspace=0
    FillTilingData();
    SetTilingKey({isTailR});           // 唯一一个 bool
    SetBlockDim(usedCoreNum);
    SetWorkspaceSize(0);               // normal 模板 workspace = 0
```

---

## 十一、Kernel 骨架（伪码）

### 11.0 主骨架预备

#### 11.0.1 Kernel 代码规则

读主骨架伪码前，先约定一组贯穿全文的 kernel 编码规则。这些不是 reduce 算子专属，是 normal 模板下所有 kernel 代码都要遵守的硬约束：

1. **MTE2/MTE3 搬运指令统一用 `DataCopyPad`**，不用 `DataCopy`。原因：DataCopyPad 支持非 32B 对齐的 GM 端 blockLen / stride，配合 padding 处理灵活；DataCopy 的对齐限制会让外层 host for 数量爆炸。
2. **连续 vector 计算 ≥ 2 个必须合入一个 VF**：减少 UB ↔ register 来回。例如 `invert_std_all → 1/x → x² → −ε` 三步用一个 VF 实现，比拆成 3 个基础 API 性能高得多（arch35 的 regbase 设计前提）。
3. **VF 函数 6 条硬约束**（来自 [[ascendc-regbase-vf-programming]]）：
   - for 循环必须从 0 开始（不支持非 0 起始）
   - VF 内最多 4 层 for 嵌套
   - 循环控制变量必须是 `uint16_t`
   - VF 内禁止使用数组（栈上 `T arr[N]` 不行）
   - VF 内禁止访问类成员变量（在 `__VEC_SCOPE__` 外把成员赋给临时变量再用）
   - VF 内禁止运行时 `if/else`（性能差，编译期 `if constexpr` 例外）
4. **C++ 标准库走 `AscendC::` 命名空间**，不用 `std::`。支持的标准库函数清单见官方文档 "Util API → C++ 标准库"。
5. **`UpdateMask<T>(scalarValue)` 是引用传递**，函数内部自动递减 VL_T（fp32: 64，fp16/bf16: 128）；**调用后不可再手动递减**——叠加会变成每轮减 2×VL，是经典 bug。
6. **b16 (fp16/bf16) 与 fp32 在寄存器↔UB 之间往返必须配对使用 dist 模式**（默认 DIST_NORM 会读错位置）：
   - **load b16 → fp32 寄存器**：`DataCopy<T, LoadDist::DIST_UNPACK_B16>`，每次只加载 VL/2 字节（64 个 half = 128 B），把 dense b16 解包到每个 fp32 lane 的低 16 位
   - **store fp32 → b16 UB**（前置 `Cast<b16, float, RegLayout::ZERO>`）：`DataCopy<T, StoreDist::DIST_PACK_B32>`，与 UNPACK_B16 对称，把每个 fp32 lane 低 16 位的 b16 打包成 dense b16 写到 UB
   - fp32 不需要 dist 模式，普通 `DataCopy` 即可
   - 漏写 `DIST_PACK_B32` 是典型踩坑：默认 DIST_NORM 把寄存器当 dense 128-lane b16 读，把 fp32-slot 奇数 lane 的 0 混入 UB → 现象 "output[0] 对、output[1..] 全错"（详见 [[Cast_regbase_detail]] §4 / §6 表 #8）

详见 [[ascendc-regbase-vf-programming]] 与 [[Cast_regbase_detail]]。

#### 11.0.2 Phase A / Phase B 数据流图

按 [[reduce-bisection-algorithm]] 的二分累加策略，外层 R loop 拆成 Phase A（主-尾配对）+ Phase B（主块独立）。两阶段的数据流：

```
ComputeR
  ├─ Phase A (i < bisectionTail)
  │    CopyIn(rIdx=i)            → Process → tmpBuf[slot=0]
  │    CopyIn(rIdx=i+bisectionPos) → Process → tmpBuf[slot=1]
  │    MergeTmpBuf               → tmpBuf[0] = tmpBuf[0] + tmpBuf[1]
  │    (isTailR) ClearTmpBuf0TailRPadVf(validR=max(rLen_main, rLen_tail))   // §11.3 LastR pad
  │    ReduceSum(tmpBuf[0])      → tmpBuf[1] 前 dimAAlign 个 lane
  │    DoCaching(GetCacheID(i))
  │
  ├─ Phase B (bisectionTail ≤ i < bisectionPos)
  │    CopyIn(rIdx=i) → Process → tmpBuf[slot=0]
  │    (isTailR) ClearTmpBuf0TailRPadVf(validR=rLen_cur)
  │    ReduceSum(tmpBuf[0])
  │    DoCaching(GetCacheID(i))
  │
  └─ PostElewise + CopyOut
       result = cacheBuf[(cacheCount - 1) × dimAAlign]    // 取树根
       <算子特定的 reduce 后 elewise>
       DataCopyPad(result → GM)
```

关键点：
- **2 份 tmpBuf 物理 buffer**：slot 0 / slot 1，分别承载 Phase A 主块、尾块；Phase B 只用 slot 0
- **`MergeTmpBuf` 之前必须先调 `ClearChunkExtensionVf`**（§11.4，每次 `ProcessOneRChunk` 内部）把 partial chunk 的 rSplit 方向尾段填 0；否则 partial 与 full chunk 配对时会污染主块真实数据
- **Phase A 主-尾的 `validR` 必须取 max**（不能取 min），单 R 轴下主-尾 rLen 不同时取 min 会误清主块，详见 §11.3.4

#### 11.0.3 主块尾块形状一致原则

GM 上主块、尾块的真实数据长度可能不同（一个塞满 `rUbFactor`，一个只到 `rLen`，比如 partial 残量）。但 `tmpBuf` 是按 `rUbFactor` 大小分配的固定 buffer。搬运到 UB 后，**主尾两块在 UB 里占据的"形状"必须完全一致**：

- 都按 `rUbFactor` 看待（尾巴上的位置也算在内）
- 真实数据放在前 `rLen` 个位置
- 从 `rLen` 到 `rUbFactor` 的尾段必须填 0
- 行内 LastR 方向 `[R_inner, R_inner_align)` 的尾巴也必须填 0

**为什么必须形状一致**：

1. **`MergeTmpBuf` 做的是逐位置加法**（`tmpBuf[0] += tmpBuf[1]`）：两块在每个位置必须一一对应才不会错位。如果一块在某位置是真实数据、另一块在同位置是上次留下的残留，加完就污染了。
2. **`ReduceSum` 按固定大小 `srcShape={rUbFactor, aUFA}` 读**：任何位置只要存有非 0 的非有效数据，都会被加进结果。
3. **二分调度配对（Phase A 主-尾配对）**：`bisectionPos = FindNearestPower2(rLoopCntTotal)` 按 2 的幂取，未必能整除 `CeilDiv(axisShape[rSplit], rUbFactor)`（rSplit 那根 R 的 chunk 数）。主块和尾块在 rSplit 上落到的 chunk 位置可能不同——一个 full、一个 partial 的混搭天然存在，配对算法无法避开。唯一可行的方式是让两块**在 UB 里看起来一样**，配对就总是合法。

**怎么做到形状一致**：靠两步互补的填 0 操作。

| 步骤 | 负责的方向 | 填 0 范围（每个 A 入口内） | 调用时机 |
|------|-----------|--------------------------|---------|
| §11.3 `ClearPadVf` | LastR 方向（每行末尾 padding） | 每条有效 R 行的 `[R_inner, R_inner_align)` | `MergeTmpBuf` 之后、`ReduceSum` 之前（仅 tail R 调） |
| §11.4 `ClearChunkExtensionVf` | rSplit 方向（rLen 之后的尾段） | `[rLen × innerRProdAlign, rUbFactor × innerRProdAlign)` | `DataCopyPad` 之后、`MergeTmpBuf` 之前（tail R / tail A 都调） |

两步合起来后，`tmpBuf[slot]` 在整个 `[0, aBundleEntries × rUbFactor × innerRProdAlign)` 范围内只有两种内容：**真实数据 或 0**，不存在残留。partial chunk 在 UB 里和 full chunk 长得一模一样（只是后半段是 0）。

> **一句话总结**：搬到 UB 之后，partial 必须被人为补成 full 的形状，残留段必须填 0。Phase A 配对、`MergeTmpBuf`、`ReduceSum` 的正确性都依赖这条不变约束。

#### 11.0.4 A 方向 garbage 隔离机制

R 方向（rSplit + LastR）的填 0 是硬性要求，因为 reduce 沿 R 走、残留会被累加进结果。**A 方向的 garbage 则被三条独立机制天然隔离，不污染最终输出**。这里把 A 方向 garbage 的三个来源以及它们各自的隔离机制说清楚：

**A 方向 garbage 的三个来源**：

1. **aSplit partial chunk 的尾段**：aSplit 自身按 `aUbFactor` 切 chunk，最后一个 aChunk 可能不满，剩 `[aLen, aUbFactor)` 段是上轮残留
2. **aUbFactorAlign 的 align padding**（仅 aSplit == LastA 时）：`aUbFactor` 不是 `blockSize/sizeof(D_T)` 整数倍时，`aUbFactorAlign` 比 `aUbFactor` 大，多出的 `[aUbFactor, aUbFactorAlign)` 段是 buffer 分配后未触碰的残留
3. **innerAProdAlign 的 LastA align padding**（aSplit < LastA 时）：`axisShape[LastA]` 不齐 → `CeilAlign(axisShape[LastA], blockSize/sizeof(D_T))` 大于实际 → 多出位置残留

**三条隔离机制（按数据流顺序）**：

| 阶段 | 机制 | 起作用的原因 |
|------|------|-------------|
| Phase A `MergeTmpBuf` | 主-尾必同 aLen | aChunk 是外层 loop，主块与尾块在同一个 aChunk 里被 ProcessOneRChunk 处理，rIdx 不同但 aLen 必然相同。**A 方向主-尾在 UB 里的形状天然一致**，merge 没有错位风险 |
| `ReduceSum` | 沿 R 维度累加，A 各位置独立 | `Pattern::Reduce::RA` / `AR` 把 R 维度合掉、保留 A 维度。每个 A entry 各自独立做 reduce，garbage A entry 的输出只影响它自己那一行，不串到 valid A entry |
| `CopyOut` | 按 actual `aUbFactor × innerAProd` 取行 | 输出 GM 上的 A 维度只有 actual 大小，没有 padding 位置。CopyOut 按真实 A 大小逐行搬出，padding/partial garbage 的输出位置不会被读取，自然丢弃 |

**结论**：三条机制串联起来，A 方向的 garbage 在 merge、reduce、output 三个阶段都被天然隔离到 valid A entries 之外，**不需要任何主动清零**。这是和 §11.4 的本质区别——R 方向 reduce 沿 R 走，必须清；A 方向 reduce 不沿 A 走、CopyOut 按 actual 取，不用清。

> **验证**：sim 通过 `verify_a_isolation.py` 主动在 A 方向 partial / padding 段注入 garbage，验证最终输出与 numpy.sum 仍一致——若隔离机制在某条路径被破坏，verify 会暴露。

---

### 11.1 Kernel 入口注册

主骨架代码在内核类里。入口函数（host 启动的 `__global__ __aicore__`）负责：解析 tiling、按模板参数分发、调用类的 Init/Process。

**入口签名**：

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

template <bool isTailR>
__global__ __aicore__ void reduce_normal_generic(
    GM_ADDR input0, GM_ADDR input1, /* ... 算子原型中的所有输入 ... */
    GM_ADDR output0, GM_ADDR output1, /* ... 算子原型中的所有输出 ... */,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // 1) 注册 + 取 tiling
    REGISTER_TILING_DEFAULT(ReduceNormalGenericTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceNormalGenericTilingData, tilingData, tiling);

    // 2) dtype 走 DTYPE_X 编译期实例化（不进 tilingkey）
    ReduceNormalGeneric<DTYPE_INPUT0, isTailR> op;
    op.Init(input0, input1, /* ... */, output0, output1, /* ... */, &tilingData);
    op.Process();
}
```

**约定**：

- **模板参数**：与 §三 的 tilingkey 保持一致——只一个 `bool isTailR`。dtype 走 `DTYPE_X` 编译期实例化（X 是算子原型里第一个输入的名字，框架自动按 fp16/bf16/fp32 各生成一份实例）。
- **入参顺序**：算子原型中输入顺序 + 输出顺序 + **固定末尾两参 `workspace` + `tiling`**。framework 约定的两个尾部参数不能省。
- **`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT`**：固定两行，让 kernel 拿到从 GM 反序列化的 tiling struct 指针。
- **不要把 dtype 放进 tilingkey**：会让二进制实例数 × 3。让框架的 `DTYPE_X` 模板特化承担。
- **每条 pattern 分支单独编译期分发**：if `isTailR == 0` 走 ARA 路径，否则走 AR；通过 `template <bool isTailR>` 的偏特化或类内 `if constexpr` 实现。

例子（SyncBatchNormGatherStatsWithCounts，6 输入 2 输出 2 attr）：

```cpp
template <bool isTailR>
__global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_broadcast,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std, GM_ADDR running_var_update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsWithCountsTilingData, tilingData, tiling);

    SyncBatchNormGatherStatsWithCounts<DTYPE_MEAN_ALL, isTailR> op;
    op.Init(mean_all, invert_std_all, count_all, mean_broadcast,
            count_sum, running_var,
            invert_std, running_var_update, &tilingData);
    op.Process();
}
```

`DTYPE_MEAN_ALL` 由框架根据 `Input("mean_all").DataType(...)` 自动生成，三种 dtype 各编译一份。最终 binary 数 = 3 (dtype) × 2 (isTailR) = **6 份**。

---

### 11.2 主骨架伪码

```cpp
template <bool isTailR>
class ReduceNormalGeneric {
    void Init(...);
    void Process() {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= tilingData_->usedCoreNum) return;

        // blockIdx → (外层 A 多维索引, aBlk 切片号)
        int64_t slicesPerOuter = CeilDiv(axisShape[aBlk], aBlkFactor);
        int64_t aBlkSliceIdx   = blockIdx % slicesPerOuter;
        int64_t outerFlat      = blockIdx / slicesPerOuter;
        int64_t aBlkStart      = aBlkSliceIdx * aBlkFactor;
        int64_t aBlkEnd        = min(aBlkStart + aBlkFactor, axisShape[aBlk]);
        OuterAIdx outerFixedIdx = UnravelOuterA(outerFlat);  // 拆成每根外层 A 轴的具体 idx

        // 嵌套剩余外层 loop（§7.1）：
        //   ForEachRemainingOuter 内部按以下顺序枚举：
        //     (1) 当 aBlkSplit != aSplit：先 aBlk_val ∈ [aBlkStart, aBlkEnd) 显式 loop
        //         （每个 aBlk_val 是 idx 的一根固定坐标，独立 cache tree）
        //     (2) 中间 A 轴 a_mid_idx[i_A] ∈ [0, axisShape[i_A]) 嵌套
        //     (3) aChunk loop（aSplit 自身的 chunk 范围由 aBlkSplit == aSplit ? [aBlkStart, aBlkEnd) : [0, axisShape[aSplit]) 决定）
        //   `idx` 携带本轮 (aBlk_val + middle A vals + aOff + aLen)，进入 GM offset 计算
        ForEachRemainingOuter(outerFixedIdx, aBlkStart, aBlkEnd, [&](OuterIdx idx) {
            ClearCacheTree();                                    // 每个 idx 一棵独立树
            int64_t rLoopCntTotal = tilingData_->rLoopCntTotal;
            int64_t bisectionPos = FindNearestPower2(rLoopCntTotal);
            int64_t bisectionTail = rLoopCntTotal - bisectionPos;

            // Phase A：i < bisectionTail
            //   ProcessOneRChunk 内部按顺序做：
            //     1) DataCopyPad 把 GM 数据搬进 tmpBuf[slot]（前 rLen 个位置）
            //     2) 可选的 pre-elewise（算子特定计算）
            //     3) ClearChunkExtensionVf：rSplit 方向 [rLen, rUbFactor) 尾段填 0（§11.4）
            //   出了 ProcessOneRChunk 后 tmpBuf[slot] 形状 = full chunk 形状（§11.0 不变约束）
            for (int64_t i = 0; i < bisectionTail; ++i) {
                ProcessOneRChunk(idx, i,          /*slot=*/0);   // 内含 ClearChunkExtensionVf
                ProcessOneRChunk(idx, i + bisectionPos, /*slot=*/1);   // 内含 ClearChunkExtensionVf
                MergeTmpBuf();                                   // 两侧形状一致，逐位置 vadd 合法
                if constexpr (isTailR) {
                    // validR 必须用 max(rLen_main, rLen_tail)，详见 §11.3.4
                    ClearTmpBuf0TailRPad(/*validR=*/MaxRLenOfPair(i, i + bisectionPos));
                }
                ReduceSumOnTmpBuf0(isTailR);                     // srcShape={rUbFactor, aUFA} 合法
                DoCaching(GetCacheID(i));
            }
            // Phase B：i ∈ [bisectionTail, bisectionPos)
            for (int64_t i = bisectionTail; i < bisectionPos; ++i) {
                ProcessOneRChunk(idx, i, /*slot=*/0);            // 内含 ClearChunkExtensionVf
                if constexpr (isTailR) {
                    ClearTmpBuf0TailRPad(/*validR=*/RLenOfChunk(i));
                }
                ReduceSumOnTmpBuf0(isTailR);
                DoCaching(GetCacheID(i));
            }

            // 取缓存树根 → post-elewise → CopyOut
            auto result = GetCacheRoot();
            PostElewise(result);
            CopyOut(idx, result);                                // 输出 (aBlk_val, mid A, aOff..) 段
        });
    }
};
```

> **关键不变量**（`aBlkSplit != aSplit` + `aBlkFactor > 1` 时必须显式 aBlk_val loop 的原因）：
>
> cache tree 单元 = `aUbFactorAlign × innerAProdAlign` 个 fp32，配合 §5.4 预算 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize`。
> 若把 aBlk_val 段 fold 进同一棵 cache tree，单元会变成 `aBlkFactor × aUbFactorAlign × innerAProdAlign`，cacheBuf 占用乘 aBlkFactor 倍 → 大 shape（如 aBlkFactor=3）下会溢出 16KB cacheBuf。所以 aBlk_val 必须在 cache tree **外**层迭代。

`ReduceSumOnTmpBuf0(isTailR)` 用 `if constexpr` 在编译期分发：

```cpp
if constexpr (isTailR) {
    ReduceSum<float, Pattern::Reduce::RA, true>(...);   // tail R，标准 RA reduce
} else {
    ReduceSum<float, Pattern::Reduce::AR, true>(...);   // tail A，AR reduce
}
```

> 命名注意：AscendC 的 `Pattern::Reduce::RA` 表示"沿 R 轴 reduce、保留 A 轴"，与本文 UB pattern 命名"尾轴是 A→RA"是同义但角度不同 —— 关键是和算子需求一致，**沿哪根轴 reduce 取决于 UB 内 R 在内或外**。

**ReduceSum API 硬约束**（来自 `adv_api/reduce/reduce.h` 与官方 `ReduceSum-91.md`）：

| 约束 | 含义 | 在 normal 模板下的体现 |
|------|------|--------------------|
| **src / dst 地址不可重叠** | 同一 ub 起点不能既作 src 又作 dst | 本骨架用 `src = tmpBuf[0]`、`dst = tmpBuf[1]`，两块独立 TBuf |
| **sharedTmpBuffer 与 src/dst 不可重叠** | sharedTmpBuffer 是 API 内部 scratch | 若调"自动分配 sharedTmpBuffer"的重载（内部 PopStackBuffer），不需用户管；若调用提供 buffer 的重载，必须给独立 buffer |
| **不处理累加溢出** | 大数值 / 长 R 累加可能 overflow | fp16/bf16 输入必须先 Cast 到 fp32 做 reduce；中间 tmpBuf 永远是 fp32 |
| **`srcInnerPad` 参数** | true = 最内层轴数据按 32B 对齐填充 | tail R 路径必须传 `true`，且必须先调 §11.3 `ClearPadVf` 把 padding 区清 0；tail A 路径可填 `true` 也可 `false`（最内 A 是输出方向、对齐 padding 不影响 reduce 结果） |

`srcShape` 是 `uint32_t[2] = {外层维, 内层维}`，对应 UB 物理布局：

- **tail R** (UB = `[A_bundle, R_bundle]`)：`srcShape = {aUbFactorAlign × innerAProdAlign, rUbFactor × innerRProdAlign}`，Pattern = `AR`（reduce 内层 R）
- **tail A** (UB = `[R_bundle, A_bundle]`)：`srcShape = {rUbFactor × innerRProdAlign, aUbFactorAlign × innerAProdAlign}`，Pattern = `RA`（reduce 外层 R）

最内层 `srcShape[1]` 必须按 padded 算（含 LastR 或 LastA 的 CeilAlign 因子），不能按 actual——这是 `srcInnerPad=true` 的几何前提。

### 11.3 tail R 每行末尾 padding 填 0（形状一致的 LastR 方向部分）

本节负责 §11.0 不变约束的 **LastR 方向**：把每条有效 R 行尾巴 `[R_inner, R_inner_align)` 段的 DataCopyPad dummy 填 0，让每行末尾不存在残留垃圾。rSplit 方向（`[rLen, rUbFactor)` 尾段）的填 0 由 §11.4 负责，两节互补。

#### 11.3.1 为什么必须清零

tail R 时 UB 中每根最内 R 行的尾部 `[R_inner, R_inner_align)` 是 DataCopyPad 的 padding 区。这段区域：

1. **加载时是非零**：DataCopyPad 在 `blockLen + leftPadding + rightPadding` 不满 32B 对齐 + 未设 `isPad=true` 时，**默认用首元素值填充 dummy**（见 [[DataCopyPad_detail]] §6.2），不是 0、不是随机
2. **即便 CopyIn 显式 `paddingValue=0`，pre-elewise 也会破坏**：log / exp / x+1 等任何非恒等变换都会把 0 变成非 0
3. **ReduceSum 沿 R 走**：padding 区的 garbage 会被累加到合法 A 位置的 reduce 结果里 → 精度错

所以**必须在所有 pre-elewise 完成、ReduceSum 之前，把 tmpBuf 的 padding 区清零**。tail A 不需要——burst 尾轴是 A，padding 在 A 维度，CopyOut 时按行 blockLen 丢弃即可，不影响 reduce 结果。

#### 11.3.2 清零位置与行数

**两个关键尺寸定义**（贯穿 §11、§9、§12）：

| 符号 | 含义 | 取值 |
|------|------|------|
| `R_inner` | **当前 R chunk** 的有效列数（pre-padding） | `rSplit == LastR`：当前 chunk 长度（= `rUbFactor` 或最后 chunk 残量）<br>`rSplit != LastR`：`axisShape[LastR]` |
| `R_inner_align` | UB 上每行的实际占用（post-padding，fp32 元素数）| `CeilAlign(R_inner, blockSize / sizeof(D_T))` |

> ⚠ tail chunk 残量：`axisShape[LastR]` 若不是 `rUbFactor` 整数倍，最后一个 chunk 的 `R_inner` 是残量；ClearPadVf 的 `validR` 必须按 **当前 chunk 实际宽度** 传，wrapper 要在 rIdx → chunk 边界换算时给出。Phase A 主-尾配对调用本接口时（merge 之后），`validR` 取主尾 `max`，详见 §11.3.4。
>
> ⚠ 本节只处理 **每行内部的 LastR 方向尾段**；当 `rLen < rUbFactor` 时，rSplit 方向上 `[rLen, rUbFactor)` 那段未填位置的清 0 见 §11.4，两节正交、互不重叠。

清零操作发生在 **tmpBuf（fp32）** 上，但 padding 数量由**原始输入类型 InputT** 决定——CopyIn 时 DataCopyPad 按 InputT 的 block size 对每行做尾部对齐；cast b16→fp32 **元素数守恒**，所以 fp32 视图下行内有效元素数与 padding 元素数都不变，但跨 block 的分布要按 **TmpT=fp32 的 block size (BS=8)** 重新算。

- **InputT block size**：b16=16，fp32=8（用于确定 CopyIn 的行宽）
- **TmpT block size** = 8（用于 mask/StoreAlign 的块边界）
- **行宽**（fp32 元素数）`rowStride = ceil(R_inner / BS_InputT) × BS_InputT`
  - 例：b16 + R_inner=7 → rowStride=16；fp32 + R_inner=7 → rowStride=8
- **每行有效区** `[0, R_inner)`，**padding 区** `[R_inner, rowStride)`
- **跨 fp32 block 情况**：当 `InputT=b16` 且 padding 长度 ≥ 8，padding 会跨 ≥ 2 个 fp32 block
  - 例：b16 + R_inner=7 → padding `[7, 16)` 跨 fp32 block 0（lane 7）和 block 1（全块）
  - 例：b16 + R_inner=20 → padding `[20, 32)` 跨 fp32 block 2（lanes 4–7）和 block 3（全块）
- **行数** `rowCnt = aUbFactor × innerAProd × rUbFactor × (innerRProdAlign / R_inner_align)`
  （tail R 时 A 不补，`innerAProd == innerAProdAlign`；R 端的 `innerRProdAlign / R_inner_align` 让 LastR 的 CeilAlign 因子刚好抵消，剩下"非最内 R 轴"的乘积——天然给出 burst 行数）
  （UB 内除最内 R 之外所有轴的乘积，与 [[DataCopyPad_detail]] §九 中 burst 行数概念一致）

#### 11.3.3 实现策略（regbase）

按 [[ascendc-regbase-vf-programming]] 的 VF 编程规范：**标量与判断全部在 `__VEC_SCOPE__` 外算好**，VF 内只剩 uint16_t 循环 + Reg API。

```cpp
template <typename InputT, typename TmpT = float>   // tmpBuf 固定 fp32
__aicore__ inline void ClearPadVf(__ubuf__ TmpT* base,
                                   uint32_t rowCnt,
                                   uint32_t validR)         // R_inner（业务有效列数）
{
    constexpr uint32_t BS_INPUT = 32 / sizeof(InputT);      // CopyIn 对齐用：b16=16，fp32=8
    constexpr uint32_t BS_TMP   = 32 / sizeof(TmpT);        // VL 视窗下块边界用：fp32=8
    static_assert(sizeof(TmpT) >= sizeof(InputT), "TmpT must be wider or equal to InputT");

    // ─── VEC_SCOPE 外：行长、VL 视窗起点、mask 覆盖范围全部预算好 ───
    // 行长：CopyIn 按 InputT block size 对齐 → cast 元素数守恒 → fp32 视图下行长不变
    uint32_t rowStride = ((validR + BS_INPUT - 1) / BS_INPUT) * BS_INPUT;
    if (validR >= rowStride) return;                        // 无 padding，直接返回

    // VL 视窗：从最后一个含 valid 数据的 fp32 block 起点开始（必 block 对齐）
    //   一次 StoreAlign 覆盖 VL = 64 fp32 lane，足以一次性覆盖所有 padding：
    //   最大 padding 长度 = (BS_INPUT - 1) + (BS_TMP - 1) ≤ 22 lane ≪ 64 lane
    uint32_t partialBlockIdx     = validR / BS_TMP;         // VL 视窗起点对应的 fp32 block 下标
    uint32_t partialStartInBlock = validR % BS_TMP;         // 视窗内"保留"段长度（=0 时整窗清零）
    uint32_t padEnd              = rowStride - partialBlockIdx * BS_TMP;  // 视窗内 padding 结束 lane

    uint16_t rowCntU16  = static_cast<uint16_t>(rowCnt);
    int32_t  rowStrideI = static_cast<int32_t>(rowStride);
    int32_t  windowOff  = static_cast<int32_t>(partialBlockIdx * BS_TMP);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<TmpT> zeroReg;
        AscendC::Reg::Duplicate(zeroReg, TmpT(0));

        // padMask = mask(padEnd) AND NOT mask(partialStartInBlock)
        //   partialStartInBlock>0：保留 [0, start)，清 [start, padEnd)（含跨块场景）
        //   partialStartInBlock=0：退化为 mask(padEnd)，覆盖 [0, padEnd) 全部 padding
        //   超出 padEnd 的 lane → mask=0，不写过界，不污染下一行起始
        uint32_t cntEnd   = padEnd;
        uint32_t cntStart = partialStartInBlock;
        auto maskEnd   = AscendC::Reg::UpdateMask<TmpT>(cntEnd);
        auto maskStart = AscendC::Reg::UpdateMask<TmpT>(cntStart);
        auto allMask   = AscendC::Reg::CreateMask<TmpT, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg notStart, padMask;
        AscendC::Reg::Not(notStart, maskStart, allMask);
        AscendC::Reg::And(padMask, maskEnd, notStart, allMask);

        for (uint16_t row = 0; row < rowCntU16; ++row) {
            int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
            AscendC::Reg::StoreAlign(base + rowOff + windowOff, zeroReg, padMask);
        }
    }
}
```

要点：

- **双类型必需**：`InputT` 决定 CopyIn 行宽（`BS_INPUT`），`TmpT` 决定 mask/StoreAlign 块边界（`BS_TMP`）。**Cast 元素数守恒**意味着 fp32 视图下行长 = b16 视图下行长，但跨 fp32 block 数会增加（b16 + R_inner=7 → padding 跨 2 fp32 block）
- **单 store 覆盖所有 padding**：`StoreAlign` 一次写 VL=64 fp32 lane，padding 长度上限 `(BS_INPUT-1)+(BS_TMP-1) ≤ 22 lane` 远小于 VL，跨多 fp32 block 的 padding 在一个视窗里全部 mask 出来，**不需要内层 block 循环**
- **统一 mask 构造**：`mask(padEnd) AND NOT mask(partialStartInBlock)` 同时处理 aligned/非 aligned/跨块三种情形；`partialStartInBlock=0` 时 `NOT mask(0) = all`，自动退化
- **VF 规范遵循**：所有标量在 `__VEC_SCOPE__` 外，VF 内只剩单层 `uint16_t` row 循环 + Reg API，无 if/else（详见 [[ascendc-regbase-vf-programming]]）
- **mask 三段精确边界**（VL 视窗内 lane 编号）：`[0, partialStartInBlock)` 保留 valid（最内 R 尾部有效数据，被清掉就破坏 ReduceSum 结果）、`[partialStartInBlock, padEnd)` 写 0、`[padEnd, 64)` 不写过界
- **为什么走 regbase 而不是 membase `Duplicate`**：padding 起点 `R_inner` 通常**不是 block 对齐的**，membase Level 2 `Duplicate(tensor[offset], 0, count)` 在 `tensor[offset]` 非 block 对齐时不可用；regbase masked `StoreAlign` 可以精确控制 lane
- **`if constexpr (isTailR)` 编译期分发**：tail A 路径完全不生成清零代码，零运行时开销
- **base 类型固定 fp32**：tmpBuf 是 fp32（精度需要），`InputT` 仅用于推 `BS_INPUT`

#### 11.3.4 调用时机

见 §11.2 主骨架代码：在 Phase A 的 `MergeTmpBuf()` 之后、Phase B 的 `ProcessOneRChunk()` 之后，紧接 `ReduceSumOnTmpBuf0` 之前。

> 不要在 CopyIn 阶段清零（即便 DataCopyPad 支持 `paddingValue=0`）——pre-elewise 会破坏 0；只有 ReduceSum 之前清零才是真有效。

**Phase A 主尾配对时 `validR` 的取值（关键陷阱）**：

Phase A 中 `MergeTmpBuf` 之后调 `ClearPadVf`，主块 `rLen_main` 与尾块 `rLen_tail` 可能不同。必须传 `validR = max(rLen_main, rLen_tail)`。理由：

- 这一步之前 `ProcessOneRChunk` 已经通过 §11.4 把每侧的 `[rLen, rUbFactor)` 尾段清 0 了，merge 后两侧形状一致，主块的 `[rLen_tail, rLen_main)` 段（假设 main 比 tail 长）是主块的真实数据 + 0 = 真实数据。
- 单 R 轴场景（rsplit == LastR）下，若 `validR` 用 `min(rLen_main, rLen_tail)`，`ClearPadVf` 会把 `[min, R_inner_align_of_min)` 当成 padding 全清 0 —— **会误清主块的真实数据**。
- 用 `max`，清的范围是 `[max, R_inner_align_of_max)`，这一段在 merge 后确实是 0 或 padding dummy，清掉无害。
- 多 R 轴场景（rsplit ≠ LastR）下，`R_inner = axisShape[LastR]` 是常量，与 chunk 无关，main/tail 取谁都相同，无歧义。

伪码 `MaxRLenOfPair(i, j)` 在多 R 轴情况下退化为常量 `axisShape[LastR]`，单 R 轴情况下为 `max(RLenOfChunk(i), RLenOfChunk(j))`。

---

### 11.4 rSplit 方向 rLen 之后未填段的清 0（形状一致的 rSplit 方向部分）

本节负责 §11.0 不变约束的 **rSplit 方向**：当 `rLen < rUbFactor`（partial chunk）时，把 `tmpBuf[slot]` 每个 A 入口内位置 `[rLen × innerRProdAlign, rUbFactor × innerRProdAlign)` 这段全部填 0，让 partial chunk 在 UB 里和 full chunk 形状一致。LastR 方向（每行末尾 padding）的填 0 由 §11.3 负责，两节互补。

#### 11.4.1 为什么必须填 0

`tmpBuf` 是按最大 chunk 大小（`rUbFactor`）分配的 fp32 buffer。`DataCopyPad` 加载 partial chunk 时，只往每个 A 入口的前 `rLen × innerRProdAlign` 个位置写真实数据，**后面 `(rUbFactor - rLen) × innerRProdAlign` 个位置不会被 `DataCopyPad` 触及**——里头是上一次迭代或初始的残留垃圾。

如果不填 0：

1. **Phase A `MergeTmpBuf` 会污染主块的有效数据**：当主块 `rLen_main` 和尾块 `rLen_tail` 不一致时（比如主块 full、尾块 partial），merge 后 `[rLen_tail, rUbFactor)` 这段是「主块真实数据 + 尾块残留垃圾」，垃圾被加进主块的真实数据。
2. **`ReduceSum` 按 `srcShape={rUbFactor, aUFA}` 读全部位置**：把残留垃圾累加进结果，最终输出错。
3. **Phase B 单独 partial chunk 同样有问题**：即使没有 merge，`ReduceSum` 仍按 `rUbFactor` 读，残留段被一起累加进结果。

`tail R` 和 `tail A` 都需要 —— rSplit 切分发生在任何 tail 类型下，partial 残量与 `isTailR` 无关。这一点和 §11.3 的 tail R 限定不同。

> **量化验证**：sim 跑 `AR fp32 (4096, 5117) reduce=(1,)`，rUbFactor=184，末块 rLen=149。Phase A 配对 `(i=11, i+P=27)`，主块 full（184）+ 尾块 partial（149）。若 §11.4 不清零、尾段残留垃圾值 1.0，则每个输出位置多出 `(184-149)*1.0 = 35`——bug 量化可见。

#### 11.4.2 清 0 位置与范围

**几何描述**（fp32 元素视角）：

- `tmpBuf[slot]` 的逻辑布局：最外是 A bundle（共 `aBundleEntries = aUbFactorAlign × innerAProdAlign` 个 A 入口），每个 A 入口里再展开成 `rUbFactor × innerRProdAlign` 个位置。
- partial chunk 加载完后，每个 A 入口里：
  - 前 `rLen × innerRProdAlign` 个位置：真实数据（含 §11.3 要处理的每行末尾 padding）
  - 后 `(rUbFactor - rLen) × innerRProdAlign` 个位置：**残留垃圾，本节负责清 0**
- 跨 A 入口看：这些待清段不连续，每段在 A 入口内连续。A 入口之间的步长 = `rUbFactor × innerRProdAlign`。

**关键尺寸（与 §11.3.2 命名风格一致）**：

| 符号 | 含义 | 取值 |
|------|------|------|
| `aBundleEntries` | A bundle 入口总数 | `aUbFactorAlign × innerAProdAlign` |
| `extStart` | 每 A 入口内待清段起点偏移 | `rLen × innerRProdAlign` |
| `extLanes` | 每 A 入口内待清段长度（fp32 元素数） | `(rUbFactor - rLen) × innerRProdAlign` |
| `aStride` | A 入口之间的步长（fp32 元素数） | `rUbFactor × innerRProdAlign` |

> **与 §11.3 范围的关系**：§11.3 清的是每条有效 R 行内 LastR 方向 `[R_inner, R_inner_align)`，几何上是「跨 A 入口、跨 rSplit、单 R 行内」；§11.4 清的是每个 A 入口内 rSplit 方向 `[rLen, rUbFactor)` 整段（每行整行清）。两者在多 R 轴时正交、互不重叠；单 R 轴时（rsplit==LastR、innerRProdAlign=1）§11.4 的范围包含 §11.3 的范围，§11.3 调用变成 noop（清零叠加仍为 0），无害。

#### 11.4.3 实现策略（regbase）

与 §11.3.3 同风格：标量在 `__VEC_SCOPE__` 外算好，VF 内只有 `uint16_t` 循环 + Reg API。

```cpp
template <typename T = float>   // tmpBuf 固定 fp32
__aicore__ inline void ClearChunkExtensionVf(
    __ubuf__ T* base,
    uint32_t aBundleEntries,            // = aUbFactorAlign × innerAProdAlign
    uint32_t rUbFactor,
    uint32_t rLen,                      // 当前 chunk 实际 R 长度
    uint32_t innerRProdAlign)
{
    if (rLen >= rUbFactor) return;      // full chunk, 无 extension, 直接返回

    constexpr uint32_t VL = 64;         // fp32 lane per VF instruction
    uint32_t extStart = rLen * innerRProdAlign;
    uint32_t extLanes = (rUbFactor - rLen) * innerRProdAlign;
    uint32_t aStride  = rUbFactor * innerRProdAlign;
    uint32_t repPerA  = (extLanes + VL - 1) / VL;
    uint16_t aU16     = static_cast<uint16_t>(aBundleEntries);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<T> zeroReg;
        AscendC::Reg::Duplicate(zeroReg, T(0));

        for (uint16_t a = 0; a < aU16; ++a) {
            int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
            uint32_t remaining = extLanes;          // 每个 A 入口内重置
            for (uint16_t r = 0; r < repPerA; ++r) {
                int32_t rOff = static_cast<int32_t>(r) * static_cast<int32_t>(VL);
                auto mask = AscendC::Reg::UpdateMask<T>(remaining);  // 自动递减 VL_T, 末尾 mask 自然收窄
                AscendC::Reg::StoreAlign(base + aOff + extStart + rOff, zeroReg, mask);
            }
        }
    }
}
```

要点：

- **早 return**：`rLen >= rUbFactor`（full chunk）时直接返回，不消耗 VF 指令。partial chunk 才付费。
- **`UpdateMask` 自动递减**：`remaining` 引用传入，函数内部自动按 `VL_T` 递减；末尾 lane 不足 VL 时自然收窄成尾部掩码。不要手动算 `laneLeft / laneThis`，更不能手动 `remaining -= VL`（会和自动递减叠加，每轮减 2×VL_T，是经典 bug，见 [[ascendc-regbase-vf-programming]] §UpdateMask 自动递减陷阱）。
- **`remaining` 必须在每个 A 入口内重置**：外层 a loop 跨 A 入口，每个 A 入口都要从头清 `extLanes` 个 lane，所以 `remaining = extLanes` 放在外层 loop 体内（而不是 VEC_SCOPE 外）。
- **双层 uint16_t 循环**：外层枚举 A 入口（`aBundleEntries` 次），内层按 `VL` 拆段。
- **与 §11.3.3 的对偶**：§11.3.3 是「跨多行、行内偏 mask」；§11.4.3 是「跨多 A 入口、入口内分段全清」。两者都不需要 if/else，符合 VF 编程规范。
- **不依赖 InputT**：填的是 fp32 0，与 InputT 类型无关，只用 fp32 的 `BS_TMP=8` 推 VL 边界。

#### 11.4.4 调用时机

见 §11.2 主骨架代码：在 `ProcessOneRChunk` 内部，`DataCopyPad` 把 GM 数据搬完之后、`MergeTmpBuf` 之前调用。**比 §11.3 提早**：

```
ProcessOneRChunk(slot, chunkIdx):
    CopyIn → tmpBuf[slot]                                // DataCopyPad
    // optional pre-elewise (operator-specific)
    ClearChunkExtensionVf(tmpBuf[slot], ..., rLen, ...)  // §11.4 (本节)
return

[在主骨架里, ProcessOneRChunk 之后]
    MergeTmpBuf()                                        // 形状一致, 合法
    if constexpr (isTailR) ClearTmpBuf0TailRPad(...)     // §11.3 (post-merge)
    ReduceSumOnTmpBuf0(...)
```

`rLen` 在 wrapper 里现算：`rIdx` 按 §7.2 的 unravel 从外向内拆出最内那一维（即 rSplit 那根 R 的 chunk idx，记作 `c`），然后 `rLen = min(rUbFactor, axisShape[rSplit] - c × rUbFactor)`。

> **不要等到 merge 之后再清**：若放在 merge 之后，两侧的残留垃圾已经互相污染，需要在 merge 前每侧各自清干净，才能让 merge 是无损操作。

---

## 十二、边界与约束

| 项 | 约束 |
|----|------|
| `axisNum` | 2 ≤ N ≤ 9 |
| `aBlkSplitAxisIdx` | 必须是 A 轴，且 idx ≤ `aSplitAxisIdx` |
| `aSplitAxisIdx` / `rSplitAxisIdx` | 必须分别是 A / R 轴 |
| `ReduceSum` src/dst | **不支持地址重叠**（AscendC API 通用约束）；`outBuf` 与 `tmpBuf` 必须分配在 UB 不同段，详见 §九 |
| 每层 cacheBuf 占用 | `aUbFactorAlign × innerAProdAlign × sizeof(float)` ≤ `cacheBufUbSize / cacheCount`（见 [[reduce-ub-partition-rules]] §3.4） |
| cacheBuf 每层 stride 32B 对齐 | VF DataCopy 强制 32B 对齐；用 `cacheLevelStride = CeilAlign(aUbFactorAlign × innerAProdAlign, blockSize/sizeof(fp32))` 作为 stride。AR + A bundle=1 时 levelStride=8 而非 1，否则非对齐访问 → 多 chunk 场景 reduce 结果错乱。`DoCaching` / 取 root 都用 levelStride（详见 §7.3.3） |
| 极小尾 A（axisShape × sizeof(D_T) < blockSize） | `aUbFactor` = axisShape（有效数），`aUbFactorAlign` 仍为一个 block；DataCopyPad blockLen 按真实字节算，UB 行 padding 自动 |
| tail R padding 清零 | 每次 ReduceSum 之前，tmpBuf 在最内 R 方向 `[R_inner, R_inner_align)` 必须清零（pre-elewise 会破坏 CopyIn 时的 0）。tail A 不需要。详见 §11.3 |
| rSplit 方向未填段清 0 | `rLen < rUbFactor` 时，`ProcessOneRChunk` 内（`MergeTmpBuf` 之前）必须调 `ClearChunkExtensionVf`，把每个 A 入口的 `[rLen × innerRProdAlign, rUbFactor × innerRProdAlign)` 段填 0。tail R / tail A 都需要。详见 §11.4 |
| Phase A merge 后 ClearPadVf 的 validR | 必须用 `max(rLen_main, rLen_tail)`。单 R 轴下用 `min` 会误清主块真实数据，详见 §11.3.4 |
| A 方向 garbage 不需要清零 | aSplit partial 尾段 / aUbFactorAlign padding / innerAProdAlign padding 三处 A garbage 由 (a) 主-尾必同 aLen、(b) ReduceSum 沿 R 走 A 独立、(c) CopyOut 按 actual 取 三条机制联合隔离，**不需要主动清零**。详见 §11.0 "A 方向 garbage 隔离机制"，sim 主动注入验证见 verify_a_isolation.py |
| 输入 dtype | fp16 / bf16 / fp32 |
| 输出 shape | 所有 A 轴顺序拼接，连续 |
| workspace | 0（normal 模板核间无依赖） |
| 退化情况 | A 全部 = 1 时 pattern 是补 1 后的 `A=1, R, A=1, ...`，仍走本流程 |

---

## 十三、与其他知识的关联

- UB 五分类、DB 决策、cacheBuf 硬约束：见 [[reduce-ub-partition-rules]]
- 二分累加调度、缓存树、`FindNearestPower2 / GetCacheID`：见 [[reduce-bisection-algorithm]]
- Group 模板（借 R 开多核 + workspace + SyncAll）：本设计不覆盖，后续单独沉淀
