---
name: sync-batch-norm-gather-stats-design
description: SyncBatchNormGatherStatsWithCounts 算子设计（Ascend950 / arch35 / regbase VF）— 基于 reduce-normal-pattern-design 的 ARA pattern (tail A)，沿设备维度做 reduce_sum 聚合，多核切 channel 维。
type: design
---

# SyncBatchNormGatherStatsWithCounts 算子设计

**目标平台**：Ascend950（arch35）
**Kernel 编程范式**：regbase VF（`AscendC::Reg::*`，`__VEC_SCOPE__` 语义），所有 vector 计算遵循 [[ascendc-op-dev-rules]] §四 / §五 与 [[ascendc-regbase-vf-programming]]
**算子骨架**：直接套用 [[reduce-normal-pattern-design]]（normal 模板）

本设计直接套用 [[reduce-normal-pattern-design]]（normal 模板）；算子计算公式来自 `sync_batch_norm_gather_stats_with_counts_doc.md` 第三、四节。
UB 分块通用规则见 [[reduce-ub-partition-rules]]，二分累加见 [[reduce-bisection-algorithm]]，AscendC 算子开发与 regbase API 速查见 [[ascendc-op-dev-rules]]。

---

## 一、算子功能与计算公式

分布式 SyncBatchNorm 的统计量聚合阶段：把 `K` 张卡的本地 `(mean_i, 1/σᵢ, nᵢ)` 加权合并为全局 `(invert_std, running_var_update)`。

### 1.1 主公式

所有量按 channel 维度 $c$ 索引（共 $C$ 个 channel），每个 channel 独立计算：

$$
\text{invert\_std}_{c} \;=\; \frac{1}{\sqrt{\dfrac{1}{N_{c}} \displaystyle\sum_{i=1}^{K} n_{i,c} \cdot \bigl(\sigma_{i,c}^{2} + (\mu_{i,c} - \mu_{\text{global},c})^{2}\bigr) + \varepsilon}}
$$

$$
\text{running\_var\_new}_{c} \;=\; (1-m)\,\text{running\_var\_old}_{c} \;+\; m \cdot \dfrac{1}{N_{c}-1}\displaystyle\sum_{i=1}^{K} n_{i,c} \cdot \bigl(\sigma_{i,c}^{2} + (\mu_{i,c} - \mu_{\text{global},c})^{2}\bigr)
$$

其中：
- $\sigma_{i,c}^{2} = (1/\text{invert\_std\_all}_{i,c})^{2} - \varepsilon$ 是从输入 invert_std_all 恢复出的本地方差
- $N_{c} = \text{count\_sum}[c] = \sum_{i} n_{i,c}$ 是 channel $c$ 的全局样本数（**per-channel scalar，不是全局 scalar**）
- $n_{i,c} = \text{count\_all}[i, c]$ 是设备 $i$ 在 channel $c$ 的样本数
- $m$ 为 momentum

### 1.2 计算 DAG（pre-elewise → reduce → post-elewise）

```
                                  ┌── invert_std_all ─→ 1/x ─→ x² ─→ −ε ──┐
pre-elewise (沿 (K,C) 逐元素)     │                                       │
                                  │ mean_all ─┐                           │
                                  │           ├─→ (μ−μg) ─→ x² ───────────┤
                                  │ mean_bc ──┘                           ├─→ Σ ──→ weighted
                                  │                                       │
                                  │           count_all ────────────────→ × │
                                  └───────────────────────────────────────┘
                                                    │
reduce (沿 axis=0, K 设备维)                        ↓
                                            var_sum (C,)
                                                    │
post-elewise (沿 (C,))                              ↓
        ┌─ var_sum / count_sum + ε ─→ √ ─→ 1/x ─────→ invert_std       (output 1)
        │
        └─ var_sum / (count_sum-1) ─→ × m ─→ + (1-m)·running_var ─→ running_var_update (output 2)
```

---

## 二、输入输出

### 2.1 输入

| 参数 | 类型 | 说明 |
|------|------|------|
| `mean_all` | Tensor (float16/float32/bfloat16) | 各设备的本地均值，shape 为 `(N, C)`，沿 axis=0 为设备维度 |
| `invert_std_all` | Tensor (float16/float32/bfloat16) | 各设备的本地标准差倒数（1/σ），shape 同上 |
| `count_all` | Tensor (float16/float32/bfloat16) | 各设备的数据数量，shape 同上 |
| `mean_broadcast` | Tensor (float16/float32/bfloat16) | 全局均值（已广播到各设备维度），shape 同上 |
| `count_sum` | Tensor (float16/float32/bfloat16) | 所有设备数据数量之和, shape（1, C） or (C,) |
| `running_var` | Tensor (float16/float32/bfloat16) | 当前运行时方差, shape（1, C） or (C,) |
| `momentum` | float | EMA 动量系数，默认 0.01 |
| `epsilon` | float | 防零微小量，默认 0.00001 |

### 2.2 输出

| 参数 | 类型 | 说明 |
|------|------|------|
| `invert_std` | Tensor (float16/float32/bfloat16) | 全局标准差的倒数，用于后续归一化, shape（1, C） or (C,) |
| `running_var_update` | Tensor (float16/float32/bfloat16) | 更新后的运行时方差, shape（1, C） or (C,) |

### 2.3 dtype 支持

fp16 / bf16 / fp32 —— **UB 内中间计算一律 fp32**（[[reduce-ub-partition-rules]] §2）。

---

## 三、Pattern 适配

输入 shape `(K, C)`，reduce 轴 = axis 0（设备维）。按 [[reduce-normal-pattern-design]] §1.1 **去 1 → 合轴 → 补 leading A → 补 ARA** 四步预处理（**顺序不可换**）：

1. **去 1**（最先做）：size==1 的整根轴直接删除。
   - `K==1` → R 轴被删，预处理后只剩 A 轴（C）→ 触发第 4 步"补 ARA"，最终走 §3.1 ARA 路径（R=1 子情形）
   - `C==1` → A 轴被删，预处理后只剩 1 根 R 轴（K），进入下一步
2. **合轴**：仅 2 根轴（或去 1 后 1 根），无相邻同类型可合，跳过。
3. **补 leading A**：第 0 轴若是 R，前置 A=1。
4. **补 ARA**：若上一步完成后仍无 R（纯 A），前置 `[A=1, R=1]`（[[reduce-normal-pattern-design]] §1.1 第 4 步）——`K==1` 走这条。

按 `C` / `K` 取值，预处理结果分两条路径：

### 3.1 路径 A：ARA pattern（**C ≥ 2**，含 `K == 1` 子情形与 `(K=1, C=1)` 全 1 退化）

```
axis 0:  A = 1            （补的；K≥2 时由 §1.1 第 3 步补，K=1 时由第 4 步补）
axis 1:  R = K  或  R = 1  （K≥2 → 原始 R；K=1 → 第 4 步补的 R=1 占位）
axis 2:  A = C            （channel 维，保留）
```

- **axisNum = 3**，pattern = `A0R0A1`（即 ARA）
- **isTailR = false**（奇数轴，tail A）
- **UB bundled layout**：`[R_bundle 外, A_bundle 内]` = `[K.i, C.i]`（K=1 时 K.i 退化为 1），burst 尾轴 = 最内 A (C) 行
- **ReduceSum pattern**：`Pattern::Reduce::AR`（沿 R 轴 reduce、保留 A 轴；UB 内是 RA 布局，遵循 [[reduce-normal-pattern-design]] §11 if-constexpr 分发约定）
- **K=1 子情形**：`axisShape[1]=1` → `rUbFactor=1`、`rLoopCntTotal=1`、`cacheCount=1`、Phase A 空跑、Phase B 单次、ReduceSum / DoCaching 各退化为 identity（< 1% 开销）。kernel 完全无感知，零分支差异。
- **`(K=1, C=1)` 全 1 退化**：去 1 把两根轴都删掉 → 由 [[reduce-normal-pattern-design]] §1.1 步骤 1 **"非空保留"不变量**保留 `[A=1]` 占位 → 步骤 3 不触发 → 步骤 4 补 ARA 增广前置 `[A=1, R=1]` → 最终得到 `[A=1, R=1, A=1]`。同样走本路径，`axisShape={1, 1, 1}`，`usedCoreNum=1`，单 chunk 单元素，正确性与 K=1 子情形同源。

### 3.2 路径 B：AR pattern（**C = 1**，退化场景）

`C=1` 经"去 1"消解后只剩 R=K 一根轴；"补 1"前置 A=1：

```
axis 0:  A = 1       （补的）
axis 1:  R = K       （唯一一根真实轴）
```

- **axisNum = 2**，pattern = `A0R0`（即 AR）
- **isTailR = true**（偶数轴，tail R）
- **UB bundled layout**：`[A_bundle 外, R_bundle 内]` = `[A=1, K.i_align]`，burst 尾轴 = 最内 R (K) 行；最内 R 方向需 `CeilAlign(K, blockSize/sizeof(D_T))` padding
- **ReduceSum pattern**：`Pattern::Reduce::RA`（按 [[reduce-normal-pattern-design]] §11 tail R 分发）
- **多核退化**：唯一 A 轴 size=1，无法切多核 → `usedCoreNum = 1`（详见 §7.3）
- **触发 §11.1 ClearPadVf**：tail R 路径要求 LastR 方向 padding 段在 ReduceSum 前清零

> 两条路径共享同一份 Kernel 源码，差异通过 `isTailR` 模板布尔在编译期由 `if constexpr` 分发（§十一）；同份 host tiling 通过判 `axisNum` 选 `isTailR`（§十）。

---

## 四、TilingKey

**文件位置**（按 [[ascendc-op-dev-rules]] §一）：`op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h`

仅 1 个 bool（与 [[reduce-normal-pattern-design]] §三一致）：

```cpp
ASCENDC_TPL_ARGS_DECL(
    SyncBatchNormGatherStatsWithCounts,
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1),   // 0 → ARA (C≥2, tail A)；1 → AR (C=1, tail R)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1),
    ),
);
```

> `isTailR` 两个取值对应 §三 两条路径：典型 C≥2 走 `isTailR=0` (ARA)，C=1 退化路径走 `isTailR=1` (AR)。二进制实例 ×2，但每条路径在 kernel 内由 `if constexpr (isTailR)` 编译期分发，紧内循环不出现运行时分支。
>
> dtype 由框架按 REG_OP 首个输入 `mean_all` 自动命名为 `DTYPE_MEAN_ALL`，按注册的 dtype 列表（fp16 / bf16 / fp32）生成独立实例 ×3，最终二进制 = 2 × 3 = 6 份。

---

## 五、TilingData

**文件位置**：`op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h`
**Tiling 实现**：`op_host/arch35/sync_batch_norm_gather_stats_with_counts_tiling_arch35.{h,cpp}`
**Kernel 入口分发**：`op_kernel/sync_batch_norm_gather_stats_with_counts_apt.cpp`

复用 [[reduce-normal-pattern-design]] §四的字段框架，按本算子裁剪。

```cpp
struct SyncBatchNormGatherStatsWithCountsTilingData {
    // ─── pattern 描述（去 1 / 合 / 补 1 之后）───
    int32_t axisNum;                  // 3 → ARA (isTailR=0)；2 → AR (isTailR=1)
    int64_t axisShape[3];             // ARA: [1, K, C]；AR: [1, K, 1]（axisShape[2] 不使用，置 1）
    int64_t axisStride[3];            // ARA: [K*C, C, 1]；AR: [K, 1, 0]（axisStride[2] 不使用，置 0）

    // ─── 多核切分（normal 模板：切 A，且只切一根 A）───
    int32_t aBlkSplitAxisIdx;         // ARA: 2 (C 轴)；AR: 0 (A=1，退化为单核)
    int64_t aBlkFactor;               // ARA: 每核处理的 C 维元素数；AR: 恒 1
    int32_t usedCoreNum;              // ARA: ≤ coreNum；AR: 恒 1

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx;            // ARA: 2 (C)；AR: 0 (A=1)
    int32_t rSplitAxisIdx;            // 恒为 1（K 轴）
    int64_t aUbFactor;                // ARA: C 维切分因子；AR: 恒 1（A=1）
    int64_t aUbFactorAlign;           // ARA: CeilAlign(aUbFactor, BS)；AR: 1（aSplit 在补的 A=1，padding 在 R 端）
    int64_t rUbFactor;                // K 维切分因子；ARA 通常 = K 全载；AR 由 UB 预算反解
    int64_t innerAProd;               // 恒为 1（无更内 A 轴）
    int64_t innerAProdAlign;          // 恒为 1（同上；本算子 aSplit==LastA(ARA) 或 LastA 不存在(AR)）
    int64_t innerRProd;               // 恒为 1（无更内 R 轴）
    int64_t innerRProdAlign;          // ARA: 1（isTailR=0 无 CeilAlign）；AR: 1（rSplit==LastR，padding 在 rUbFactor 上）

    // ─── 外层 R loop 扁平化（二分用）───
    int64_t rLoopCntTotal;            // = CeilDiv(K, rUbFactor)

    // ─── UB buffer 字节数 ───
    int64_t preReduceUbSize;          // 单路 preIn（reuse 槽）大小
    int64_t postReduceUbSize;         // post 阶段 buffer 大小（(C_chunk,) × N_post）
    int64_t tmpBufUbSize;             // 单份 tmpBuf 大小
    int64_t cacheBufUbSize;           // 16KB

    // ─── 算子专属 attr ───
    float epsilon;
    float momentum;
};
```

> **两条路径共享同一结构体**：
> - `axisType[]` 不需要——位置奇偶决定（[[reduce-normal-pattern-design]] §四）
> - ARA / AR 字段填法见每行注释；kernel 用 `if constexpr (isTailR)` 分发即可，无需读 `axisNum` 做运行时判断
> - `innerAProd / innerAProdAlign / innerRProd / innerRProdAlign` 在本算子两条路径下**四者恒为 1**——
>   - ARA: `aSplit==LastA` 且 `rSplit==LastR`，双切尾轴，A 端 padding 全在 `aUbFactorAlign`，R 端 isTailR=false 不存在 padding
>   - AR: 只有 1 根 A（补的）和 1 根 R（K），`aSplit==LastA==0` 且 `rSplit==LastR==1`，A 端 size=1 无 padding；R 端 padding 在 `rUbFactor` 不到整 block 时由 §5.2c 的 FloorAlign / CeilAlign 处理
> - 两套冗余字段保留是为对齐 reduce-normal 通用 TilingData 结构，让 kernel 无差别引用

---

## 六、UB 切分

本节所有切分公式都遵循 [[reduce-ub-partition-rules]] §0 UB 空间分配的基础原则。§6.1 ~ §6.4 描述 **ARA 路径**（`C ≥ 2`，isTailR=0），是典型场景；§6.5 单独写 **AR 路径**（`C = 1`，isTailR=1）的退化处理。

### 6.1 阶段一：定 `aUbFactor`（ARA 路径）

按 [[reduce-normal-pattern-design]] §5.1.1（tail A 分支）：

```
atmp = MAX_INNER_A_INIT / sizeof(D_T)
     = 512 / sizeof(D_T)
     = 128 (fp32) 或 256 (fp16 / bf16)
```

§5.1.2 climb 逻辑：从最内 A（C，idx=2）起步。两种情形：

- **典型场景**（`C ≥ atmp`，如 C=1024 fp32 vs atmp=128）：condition `C × 1 < atmp` 为假，**climb 不触发**。aSplit 停在 idx=2 (`= LastA`)；`innerAProd = innerAProdAlign = 1`；padding 全在 `aUbFactorAlign` 上承担。
- **极小 C 场景**（`C < atmp`）：condition 为真，climb 触发一次：`innerAProdAlign *= CeilAlign(C, BS)`、`innerAProd *= C`，aSplit 跳到 idx=0（补的 A=1 那根）。再 climb 条件失败（无更外 A）退出。结果 aSplit=0，`innerAProdAlign = CeilAlign(C, BS)`，`innerAProd = C`，aUbFactor 落在补的 A=1 上 = 1。

**结论**（按典型 C 较大场景）：`aSplitAxisIdx = 2`，`innerAProd = innerAProdAlign = 1`，**切在尾轴**。

```
aUbFactor      = min(atmp, C)
aUbFactorAlign = CeilAlign(aUbFactor, blockSize / sizeof(D_T))
aUnit          = aUbFactorAlign × innerAProdAlign = aUbFactorAlign   // padded UB 占用
```

### 6.2 阶段二：定 `rUbFactor`

5 类 UB 占用（[[reduce-ub-partition-rules]] §2，应用到本算子）：

| 类别 | 路数 | 单路占用 | DB | 总字节数 |
|------|------|---------|----|---------|
| preInBuf 复用槽 | 1（`invert_std_all` ↔ `count_all`）| aUnit × r.i × sizeof(D_T) | ✓ | 2 × aUnit × r.i × sizeof(D_T) |
| preInBuf 并行槽 | 2（`mean_all` + `mean_broadcast`） | aUnit × r.i × sizeof(D_T) | ✗ | 2 × aUnit × r.i × sizeof(D_T) |
| tmpBuf | 2 份（主+尾，fp32） | aUnit × r.i × 4 | ✗ | 2 × aUnit × r.i × 4 |
| postInBuf（`running_var` + `count_sum`）| 2 | aUnit × sizeof(D_T) | ✗ | 复用 preInBuf 物理槽 → 0 |
| outBuf | 2（`invert_std` + `running_var_update`） | aUnit × sizeof(D_T) | ✗ | 2 × aUnit × sizeof(D_T) |
| cacheBuf | 固定 | 16KB | ✗ | 16 × 1024 |

> 复用决策（[[reduce-ub-partition-rules]] §3.1 经验做法）：
> - **复用槽**：`invert_std_all`（链首）→ `count_all`（链尾，与 `mean_var_sum` 顺序相乘）。两者无并行关系，可串行复用同一物理 UB，复用槽开 DB。
> - **并行槽**：`mean_all` 与 `mean_broadcast` 同时存活做减法，各占一份不开 DB。
> - **postInBuf**：`running_var` 与 `count_sum` 都是 `(C,)` per-channel tensor，在 reduce 后才载入，每个 chunk 只搬 `aUnit × sizeof(D_T)` 字节，远小于 preIn 槽 `(K, C_chunk)`，**两路并存仍能复用 preIn 物理 UB**（§3.2 默认规则）。post 阶段 reduce 已结束，preIn 槽已退役。

UB 预算（`ubAvailable = ubSize - 16KB - outBufBytes`）：

```
[2 × sizeof(D_T) + 2 × sizeof(D_T) + 2 × 4] × aUnit × r.i  +  2 × aUnit × sizeof(D_T)  ≤  ubAvailable

化简：
  bytesPerRElem = 4 × sizeof(D_T) + 8 = 24 (fp32) 或 16 (fp16/bf16)
  r.i_max       = (ubSize - 16KB - 2 × aUnit × sizeof(D_T)) / (aUnit × bytesPerRElem)
```

代入典型值（ubSize=248KB, aUnit=128 fp32, K=8）：
- ubAvailable_noCache = 248K - 16K - 2×128×4 = 230,400 B
- r.i_max = 230,400 / (128 × 24) = 75

所以 `rUbFactor = min(75, K)`。K 通常 ≤ 16，**`rUbFactor = K`，K 一次全载，无外层 R loop**。

### 6.3 阶段三（若 R 全载）：扩 A

R 全载（`rUbFactor == K`），按 [[reduce-normal-pattern-design]] §5.3 反过来扩 aUbFactor：

```
cacheCount = 1（因为 rLoopCntTotal = 1）
a_max_cache = cacheBufUbSize / (cacheCount × sizeof(float)) = 16K / 4 = 4096
a_max_ub    = (ubSize - 16K) / (K × bytesPerRElem + 2 × sizeof(D_T))
            = 232K / (8 × 24 + 8)               ≈ 1160   (fp32, K=8)
            = 232K / (8 × 16 + 4)               ≈ 1759   (fp16, K=8)
aUnit_new   = min(a_max_cache, a_max_ub, C)
```

⚠ **反推 aUbFactor 必须 FloorAlign 到 `bsElem` 边界**（[[reduce-normal-pattern-design]] §5.0.4 / §5.3 硬要求）：

```cpp
const int64_t aNewAlign = FloorAlign(aUnit_new, bsElem);
if (aNewAlign == 0) return;                      // UB 不够装最小 1 个 block，保守不扩
const int64_t aUbFactorNew = min(aNewAlign, C);
if (aUbFactorNew > aUbFactor) {
    aUbFactor      = aUbFactorNew;
    aUbFactorAlign = aNewAlign;                  // 已对齐，等于自身
}
```

**为什么必须 FloorAlign**：`aUnit_new` 是预算反推的 `aTotal = aUbFactorAlign × innerAProdAlign` **上限**（本算子 `innerAProdAlign==1` 所以 `aTotal == aUbFactorAlign`）。要把上限落到合法对齐边界并保持 ≤ 上限，只能向下取——CeilAlign 会把 `aUbFactorAlign` 推过 `aUnit_new`，实际 UB 占用比预算多吃 `(bsElem-1) × denom` 字节直接溢出。

**典型踩坑**：K=64, C=3200, fp32 → `aUnit_new=153`。若 `CeilAlign(153, 8) = 160`，多吃 `7 × 1544 = 10808` 字节，248 KB UB 直接超 ~9.25 KB；FloorAlign 到 152 才合法。

### 6.4 极小 C 场景（C ≥ 2 但 C × sizeof(D_T) < blockSize）

注意：**C = 1 不走这里**，它在去 1 阶段被消解为 AR 路径（§6.5）。本节专指 `2 ≤ C` 且 `C × sizeof(D_T) < blockSize`（如 fp16 + C=3、fp32 + C=2）。

- aUbFactor = C（有效元素数）
- aUbFactorAlign = blockSize / sizeof(D_T)（占一个完整 block 的元素数）
- DataCopyPad blockLen = `C × sizeof(D_T)`，UB 行 padding 自动；CopyOut 也按真实 C 字节丢 padding

此场景**仍是 tail A** (isTailR=0)，所以 padding 不会进入 ReduceSum，**不需要 §11.1 的清零**。

### 6.5 AR 路径（C = 1）的 UB 切分

C=1 经"去 1"后只剩 R=K，pattern 变 AR (axisNum=2, isTailR=1)。UB 切分套用 [[reduce-normal-pattern-design]] §5（tail R 分支），但本算子下大幅退化：

**Step 1 定 `aUbFactor`**：补的 A=1 是唯一一根 A，size 已经是 1，aSplit 必停在 idx=0。结果：

```
aSplitAxisIdx  = 0
aUbFactor      = 1
aUbFactorAlign = 1            // A 端不需要 block 对齐：burst 尾轴是 R，不是 A
innerAProd     = innerAProdAlign = 1
aUnit          = 1
```

**Step 2 定 `rUbFactor`**：UB 预算几乎全留给 K。`bytesPerRElem` 与 §6.2 公式一致（4 路 preIn + 2 路 tmpBuf）：

```
r_i_max = (ubSize - 16KB - 2 × 1 × sizeof(D_T)) / (1 × bytesPerRElem)
        ≈ 232 KB / 24    (fp32)  ≈ 9898
        ≈ 232 KB / 16    (fp16)  ≈ 14848
rUbFactor_pre = min(r_i_max, K)
```

按 [[reduce-normal-pattern-design]] §5.2c（**Issue #1 修复后版本**）：tail R + rSplit==LastR + `rUbFactor < axisShape[rSplit]` 时做 FloorAlign：

```cpp
if (rUbFactor_pre < K):
    rUbFactor = FloorAlign(rUbFactor_pre, blockSize / sizeof(D_T));
    if (rUbFactor == 0) return TILING_FAIL;   // K × sizeof(D_T) < blockSize 且无更外 R → group 模板
else:
    rUbFactor = K;                            // 全载，单一 chunk，不做 FloorAlign（§5.2c 守卫）
```

**Step 3 极小 K 场景**（fp16 + K=8、fp32 + K=4 等）：`rUbFactor = K`（全载、单 chunk），但 K × sizeof(D_T) < blockSize。CopyIn 的 burst 尾在 R 方向 padding：UB 上每"行"占 `CeilAlign(K, BS) × sizeof(D_T)` 字节，但 `K` 个元素后是 padding（DataCopyPad dummy）。`R_inner = K`，`R_inner_align = CeilAlign(K, BS)`，差值由 §11.1 的 `ClearPadVf` 处理。

---

## 七、多核切分（normal 模板）

### 7.1 选 A 轴（ARA 路径）

ARA 路径有两根 A 轴：补的 A=1（idx=0）与 C 维（idx=2）。只有 C 维 size > 1 可切多核，所以 **`aBlkSplitAxisIdx = 2`** 固定。

> 退化校验：若 `C × ∏outer_A = 1 × C = C < coreNum`，按 §7.2 取 `aBlkFactor = 1`、`usedCoreNum = C`（降核）。

### 7.2 计算 `aBlkFactor` 与 `usedCoreNum`

```cpp
// 与 reduce-normal §6.2 完全一致，特化到本算子：
//   outerA_prod = 1（aBlk 左侧只有 axis 0，size=1）
//   coreNum_eff = max(1, coreNum / 1) = coreNum
aBlkFactor   = CeilDiv(C, coreNum);

// 因为 aBlkSplitAxisIdx == aSplitAxisIdx == 2，必须保证每核至少能装一次 UB：
aBlkFactor   = max(aBlkFactor, aUbFactor);

usedCoreNum  = CeilDiv(C, aBlkFactor);   // ≤ coreNum
```

典型情况（coreNum=56，fp32，K=8；`a_max_ub ≈ 1160`，见 §6.3）：

| C | aUbFactor (扩 A 后) | aBlkFactor | usedCoreNum | 说明 |
|----|---|---|---|------|
| 8 | 8 | 8 | 1 | C ≤ atmp 且 < coreNum，单核处理 |
| 56 | 56 | 56 | 1 | 扩 A 顶到 C，UB 一次装完全部 channel，单核 |
| 1024 | 1024 | 1024 | 1 | a_max_ub > C，aUbFactor 仍顶到 C，单核 |
| 4096 | 1160 | 1160 | 4 | aUbFactor 被 a_max_ub 卡住，每核约 1160 个 channel |
| 65536 | 1160 | 1171 | 56 | C ≥ coreNum × a_max_ub，`CeilDiv(C, coreNum)` 反过来大于 aUbFactor，满核 |

> ⚠ 本算子 `aBlkSplit == aSplit`，§6.3 扩 A 会把 aUbFactor 顶到 `min(a_max_ub, C)`；之后 §7.2 第二行 `max(aBlkFactor, aUbFactor)` 会把 aBlkFactor 拉到同一水平，usedCoreNum 反过来被压。只有当 `C ≥ coreNum × a_max_ub`（fp32 K=8 约 65K）时才能用满 56 核；中等 C（几百到几千）会单核或少核运行——这是为了优先吃满 UB 一次性算完，避免多核切碎 channel 后每核都要二次 chunk。如果后续 profiling 发现中等 C 多核更优，再调 §6.3 扩 A 的上限钳制策略。

### 7.3 AR 路径（C = 1）的多核退化

AR 路径下唯一一根 A 是补的 A=1（idx=0），size=1，**无可切的多核 A 轴**。本算子是 normal 模板，不借 R 轴开多核（[[reduce-normal-pattern-design]] §六 限制）：

```cpp
aBlkSplitAxisIdx = 0;
aBlkFactor       = 1;
usedCoreNum      = 1;   // 单核处理整段 K=K 个元素的 reduce
```

C=1 时实际工作量极小（reduce K 个 fp32 值 + post-elewise 单个值），单核够用；后续若发现 K 很大需要并行，再考虑 group 模板（借 R 开多核 + workspace + SyncAll），不在本设计范围。

---

## 八、GM 偏移计算

axisStride 由 `(K, C)` 紧密排列得到（element 单位）：

```
axisStride[0] = K × C    // 补的 A=1 的 stride（实际不会用，因为 size=1）
axisStride[1] = C         // K 维
axisStride[2] = 1         // C 维
```

### 8.1 输入偏移（4 路 preIn 共用）

每核 / 每 aChunk 起始 GM 偏移（reduce-normal §8.1）：

```
offset_in(blockIdx, aChunkIdx, rChunkIdx) =
    aBlkStart × axisStride[2]           // 多核切的 C 段
  + aChunkIdx × aUbFactor × axisStride[2]   // = aChunkIdx × aUbFactor × 1
  + rChunkIdx × rUbFactor × axisStride[1]   // = rChunkIdx × rUbFactor × C
```

其中 `aBlkStart = aBlkSliceIdx × aBlkFactor`。

> **scalar 输入**（`epsilon`、`momentum`）：attr 走 tilingdata float 字段，kernel 可直接当 scalar 用，需要时用 `Muls` / `Adds` 参与 elewise；不必 CopyIn UB。
>
> **`running_var`** 和 **`count_sum`** 都是 `(C,)` per-channel tensor，每核读自己负责的 C 段：偏移 `= aBlkStart + aChunkIdx × aUbFactor`，长度 `= aLen`。这两路在 post-elewise 阶段 CopyIn 到 postInBuf（复用 preIn 物理槽，§6.2）。

### 8.2 CopyIn bundled layout

#### 8.2.1 ARA 路径（C ≥ 2，isTailR=0）

UB 内 layout = `[r.i, a.i]`（R 在外，A 在内，burst 尾 = a.i 行）。CopyIn 用 `DataCopyPad`（[[DataCopyPad_detail]] §三）：

```cpp
DataCopyExtParams params;
params.blockLen   = aUbFactor * sizeof(D_T);   // burst 尾轴 = 最内 A = aUbFactor 个元素
params.blockCount = rUbFactor;                  // K chunk 行数
params.srcStride  = (C - aUbFactor) * sizeof(D_T);   // GM 行间 gap（K 维 stride - blockLen）
params.dstStride  = 0;                          // UB 行间紧密
```

#### 8.2.2 AR 路径（C = 1，isTailR=1）

UB 内 layout = `[a.i, r.i]`（A 在外，R 在内，burst 尾 = r.i 行）。A=1 实际只有 1 行：

```cpp
DataCopyExtParams params;
params.blockLen   = rUbFactor * sizeof(D_T);   // burst 尾轴 = 最内 R = rUbFactor 个元素
params.blockCount = 1;                          // A=1，UB 上只有 1 行
params.srcStride  = 0;                          // 单行无 gap
params.dstStride  = 0;                          // UB 行间紧密
```

> AR 路径的 GM 偏移：`offset_in = rChunkIdx × rUbFactor`（因 axisStride[1]=1，C=1 紧密）。每核读 K 段，不切 channel。

> 因 ARA 只有 3 根轴，且 aBundle 只有 1 根、rBundle 只有 1 根（A 维=补的 1 不算），DataCopyPad 一次搞定，**不需要 Loop 模式**。

### 8.3 CopyOut

输出 `invert_std` / `running_var_update` 形状 `(C,)`，每核写自己的 `aBlkFactor` 段。无 padding 处理需求（输出按真实字节写）：

```cpp
DataCopyExtParams outParams;
outParams.blockLen   = aLen_actual * sizeof(D_T);   // 当前 chunk 的实际有效字节
outParams.blockCount = 1;
outParams.srcStride  = 0;
outParams.dstStride  = 0;
```

> 极小 C 场景（`aBlkFactor × sizeof(D_T) < blockSize`）由 DataCopyPad 自动按真实字节丢弃 UB 行尾 padding（[[DataCopyPad_detail]] §六）。

---

## 九、UB buffer 布局（实例化）

按 §6.2 算出的 aUnit + r.i，落到 tilingdata：

```cpp
preReduceUbSize  = CeilAlign(r.i × aUnit × sizeof(D_T), blockSize);  // 单路 preIn
postReduceUbSize = CeilAlign(aUnit × sizeof(D_T), blockSize);         // 单路 post / outBuf
tmpBufUbSize     = CeilAlign(r.i × aUnit × sizeof(float), blockSize); // 单份 tmpBuf（共 2 份 = 2 × 此值）
cacheBufUbSize   = 16 × 1024;
```

> 假设 fp32, K=8, aUnit=128（普通情形）：
> - preReduceUbSize = 8 × 128 × 4 = 4096 B
> - tmpBufUbSize = 8 × 128 × 4 = 4096 B
> - postReduceUbSize = 128 × 4 = 512 B
> - Total preIn = 复用槽（2×4096，DB）+ 并行槽（2×4096）= 16384 B
> - Total tmpBuf = 2 × 4096 = 8192 B
> - outBuf = 2 × 512 = 1024 B
> - cacheBuf = 16384 B
> - **合计 ≈ 41 KB**，远小于 232K 可用空间 → R 全载 + 扩 A 触发

---

## 十、Tiling 算法骨架

**实现位置**：`op_host/arch35/sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp`
**硬件参数**（[[ascendc-op-dev-rules]] §2.1）：`coreNum=GetCoreNumAiv()`、`ubSize=GetCoreMemSize(UB)`、`blockSize=GetUbBlockSize()`、`cacheLineSize=GetCacheLineSize()` —— **禁止写死**。

```cpp
SyncBatchNormGatherStatsWithCountsTiling(context):
    GetPlatformInfo()             // coreNum=56, ubSize=248KB, blockSize=32, cacheLineSize
    GetShapeAttrsInfo()           // (K, C), dtype

    // ─── pattern 预处理（按 [[reduce-normal-pattern-design]] §1.1 四步顺序）───
    // 去 1：K=1 → R 删；C=1 → A 删
    // 合轴：跳过（≤ 2 根真实轴）
    // 补 leading A：C=1 时由此步前置 A=1
    // 补 ARA：K=1 时由此步前置 [A=1, R=1]（详见 [[reduce-normal-pattern-design]] §1.1）
    bool isTailR = (C == 1);                    // C=1 → AR (tail R)；C≥2（含 K=1 子情形）→ ARA (tail A)

    if (!isTailR) {
        // ─── ARA 路径 (isTailR=0, axisNum=3) ───
        axisNum   = 3;
        axisShape = {1, K, C};
        axisStride = {K*C, C, 1};
        aSplitAxisIdx = 2;                          // 典型场景下停在 LastA（切尾轴）
        rSplitAxisIdx = 1;                          // 唯一一根 R，必然 = LastR
        innerAProd = innerAProdAlign = 1;
        innerRProd = innerRProdAlign = 1;           // isTailR=0，R 端无 CeilAlign

        // Step 1: 初始 a.i
        a_i = min(C, MAX_INNER_A_INIT / sizeof(D_T));
        aUbFactor      = a_i;
        aUbFactorAlign = CeilAlign(a_i, blockSize / sizeof(D_T));

        // Step 2: 反解 r.i
        bytesPerRElem = 4 × sizeof(D_T) + 8;
        ubAvailable_noCache = ubSize - 16K - 2 × aUbFactorAlign × sizeof(D_T);
        r_i_max   = ubAvailable_noCache / (aUbFactorAlign × bytesPerRElem);
        rUbFactor = min(r_i_max, K);
        // isTailR=0，§5.2c FloorAlign 不触发

        // Step 3: R 全载 → 扩 A
        if (rUbFactor == K):
            a_max_cache = 16K / (1 × 4);
            a_max_ub    = (ubSize - 16K) / (K × bytesPerRElem + 2 × sizeof(D_T));
            aUnit_new   = min(a_max_cache, a_max_ub, C);
            aUbFactor      = min(C, aUnit_new);
            aUbFactorAlign = CeilAlign(aUbFactor, blockSize / sizeof(D_T));

        // 多核切分（§7）
        aBlkSplitAxisIdx = 2;
        aBlkFactor       = max(CeilDiv(C, coreNum), aUbFactor);
        usedCoreNum      = CeilDiv(C, aBlkFactor);
    } else {
        // ─── AR 路径 (isTailR=1, axisNum=2, C=1)，§6.5 / §7.3 ───
        axisNum   = 2;
        axisShape = {1, K, 1};                      // axisShape[2] 占位，不使用
        axisStride = {K, 1, 0};
        aSplitAxisIdx = 0;                          // 补的 A=1
        rSplitAxisIdx = 1;
        aUbFactor      = aUbFactorAlign      = 1;
        innerAProd     = innerAProdAlign     = 1;
        innerRProd     = innerRProdAlign     = 1;

        // 反解 rUbFactor
        bytesPerRElem = 4 × sizeof(D_T) + 8;
        r_i_max   = (ubSize - 16K - 2 × sizeof(D_T)) / bytesPerRElem;
        rUbFactor_pre = min(r_i_max, K);
        if (rUbFactor_pre < K):                    // 不全载 → 必须 chunk-align
            rUbFactor = FloorAlign(rUbFactor_pre, blockSize / sizeof(D_T));
            if (rUbFactor == 0) return TILING_FAIL;   // K × sizeof(D_T) < blockSize 也无更外 R
        else:
            rUbFactor = K;                          // 全载，单 chunk

        // 单核
        aBlkSplitAxisIdx = 0;
        aBlkFactor       = 1;
        usedCoreNum      = 1;
    }

    // ─── 共享尾部：rLoopCntTotal、UB sizes、tilingkey ───
    rLoopCntTotal    = CeilDiv(K, rUbFactor);
    preReduceUbSize  = CeilAlign(rUbFactor × aUbFactorAlign × sizeof(D_T), blockSize);
    postReduceUbSize = CeilAlign(aUbFactorAlign × sizeof(D_T), blockSize);
    tmpBufUbSize     = CeilAlign(rUbFactor × aUbFactorAlign × sizeof(float), blockSize);
    cacheBufUbSize   = 16 × 1024;

    FillTilingData();
    SetTilingKey({isTailR});                        // 0 or 1
    SetBlockDim(usedCoreNum);
    SetWorkspaceSize(0);
```

---

## 十一、Kernel 骨架（伪码）

### 11.0 搬到 UB 后主块尾块形状必须一致

完全沿用 [[reduce-normal-pattern-design]] §11.0 的核心原则：`tmpBuf` 按 `rUbFactor` 固定大小分配，搬运到 UB 后**主块、尾块在 UB 里占据的"形状"必须完全一致**——真实数据放在前 `rLen` 个位置，`[rLen, rUbFactor)` 段必须填 0；行内 LastR 方向 `[R_inner, R_inner_align)` padding 也必须填 0。

本算子两条路径对两步清零需求**不同**：

| 步骤 | 负责方向 | ARA (isTailR=0) | AR (isTailR=1) |
|------|---------|----------------|---------------|
| §11.1 `ClearPadVf`（LastR 方向行内 padding）| 每条 R 行的 `[R_inner, R_inner_align)` | ❌ **不需要**（burst 尾在 A 维度，不进 ReduceSum）| ✅ **需要**（burst 尾在 K 维度，K × sizeof(D_T) 若 < block，CopyIn padding 区会进 ReduceSum）|
| §11.2 `ClearChunkExtensionVf`（rSplit 方向尾段）| `[rLen × innerRProdAlign, rUbFactor × innerRProdAlign)` | ✅ **需要**（与 tail 类型无关；只要 partial chunk 存在）| ✅ **需要**（同上）|

两条路径都用 `if constexpr (isTailR)` 在编译期分发，避免运行时分支：ARA 路径完全消解 `ClearPadVf` 代码，**零开销**；AR 路径只在 K × sizeof(D_T) 不是 block 倍数时实际生效。

A 方向 garbage（aSplit partial 尾段、`aUbFactorAlign` align padding、`innerAProdAlign` align padding）由三条机制天然隔离——本算子两条路径下 `innerAProd == innerAProdAlign == 1`、`aSplit == LastA`（ARA）或 A 端 size=1（AR）切尾轴；garbage 来源最多 2 类，隔离机制详见 §11.3。

---

### 11. APT 入口与主骨架

**APT 入口分发**（`op_kernel/sync_batch_norm_gather_stats_with_counts_apt.cpp`，遵循 [[ascendc-op-dev-rules]] §三）：

```cpp
// dtype 由框架按 REG_OP 首个输入 mean_all 命名为 DTYPE_MEAN_ALL，自动按 dtype 列表生成实例
// TilingKey 仅 1 个 bool isTailR（§四），展开为模板参数
template <bool isTailR>
__global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all,
    GM_ADDR mean_broadcast, GM_ADDR count_sum, GM_ADDR running_var,    // REG_OP 顺序
    GM_ADDR invert_std, GM_ADDR running_var_update,                     // outputs
    GM_ADDR workspace, GM_ADDR tiling)                                  // 固定后两位
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsWithCountsTilingData,
                                tilingData, tiling);
    SyncBatchNormGatherStatsWithCounts<DTYPE_MEAN_ALL, isTailR> op;
    op.Init(mean_all, invert_std_all, count_all, mean_broadcast,
            count_sum, running_var, invert_std, running_var_update, &tilingData);
    op.Process();
}
```

**Kernel 类主骨架**（`op_kernel/arch35/sync_batch_norm_gather_stats_with_counts.h`）：

```cpp
template <typename D_T, bool isTailR>   // 0 → ARA, 1 → AR
class SyncBatchNormGatherStatsWithCounts {
public:
    __aicore__ inline void Init(
        GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_bc,
        GM_ADDR count_sum, GM_ADDR running_var,
        GM_ADDR invert_std_out, GM_ADDR running_var_out,
        const SyncBatchNormGatherStatsWithCountsTilingData* tilingData);  // 指针, 非 GM_ADDR

    __aicore__ inline void Process() {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= tilingData_->usedCoreNum) return;

        // C 维总长度：ARA 走 axisShape[2]，AR 走 1（A=1，无 C）
        const int64_t cTotal = isTailR ? int64_t{1} : tilingData_->axisShape[2];

        int64_t aBlkStart = blockIdx * tilingData_->aBlkFactor;
        int64_t aBlkEnd   = min(aBlkStart + tilingData_->aBlkFactor, cTotal);

        // 按 aUbFactor 在 [aBlkStart, aBlkEnd) 内切 chunk
        // 本算子 aBlkSplit == aSplit（同根 C 轴），aBlk_val loop 退化为单次 dummy
        int64_t aChunkCnt = CeilDiv(aBlkEnd - aBlkStart, tilingData_->aUbFactor);
        for (int64_t aChunkIdx = 0; aChunkIdx < aChunkCnt; ++aChunkIdx) {
            int64_t aOff  = aBlkStart + aChunkIdx * tilingData_->aUbFactor;
            int64_t aLen  = min(tilingData_->aUbFactor, aBlkEnd - aOff);

            ClearCacheTree();

            int64_t rLoopCntTotal = tilingData_->rLoopCntTotal;
            int64_t bisectionPos  = FindNearestPower2(rLoopCntTotal);
            int64_t bisectionTail = rLoopCntTotal - bisectionPos;

            // ── Phase A：头尾配对 (i, i + bisectionPos) ──
            // ProcessOneRChunk 内部按顺序做：
            //   1) DataCopyPad 把 GM 数据搬进 reuseSlot/parallelSlot，运算累加到 tmpBuf[slot]
            //   2) ClearChunkExtensionVf：rSplit 方向 [rLen, rUbFactor) 尾段填 0（§11.2）
            // 出了 ProcessOneRChunk 后 tmpBuf[slot] 形状 = full chunk 形状（§11.0 不变约束）
            for (int64_t i = 0; i < bisectionTail; ++i) {
                int64_t rLenMain = ChunkRLen(i);
                int64_t rLenTail = ChunkRLen(i + bisectionPos);
                ProcessOneRChunk(aOff, aLen, i,             /*slot=*/0);   // 内含 ClearChunkExtensionVf
                ProcessOneRChunk(aOff, aLen, i + bisectionPos, /*slot=*/1);
                MergeTmpBuf();                                  // 两侧形状一致，逐位置 vadd 合法
                if constexpr (isTailR) {
                    // AR 路径：merge 后清 LastR padding；validR 用 max（§11.1.4 / [[reduce-normal-pattern-design]]）
                    ClearPadVf<D_T>(tmpBuf_[0], rowCntForClearPad(),
                                     /*validR=*/static_cast<uint32_t>(std::max(rLenMain, rLenTail)));
                }
                ReduceSumOnTmpBuf0(aLen);
                DoCaching(GetCacheID(i), aLen);
            }
            // ── Phase B：主段独立 ──
            for (int64_t i = bisectionTail; i < bisectionPos; ++i) {
                int64_t rLenCur = ChunkRLen(i);
                ProcessOneRChunk(aOff, aLen, i, /*slot=*/0);    // 内含 ClearChunkExtensionVf
                if constexpr (isTailR) {
                    ClearPadVf<D_T>(tmpBuf_[0], rowCntForClearPad(),
                                     /*validR=*/static_cast<uint32_t>(rLenCur));
                }
                ReduceSumOnTmpBuf0(aLen);
                DoCaching(GetCacheID(i), aLen);
            }

            // ── Post-elewise + CopyOut ──
            auto varSum = GetCacheRoot();                       // (aLen,) fp32
            PostElewiseAndCopyOut(aOff, aLen, varSum);
        }
    }

private:
    __aicore__ inline int64_t ChunkRLen(int64_t rChunkIdx) const {
        return min(rUbFactor_, tilingData_->axisShape[1] - rChunkIdx * rUbFactor_);
    }

    __aicore__ inline void ProcessOneRChunk(int64_t aOff, int64_t aLen,
                                             int64_t rChunkIdx, int slot) {
        // slot=0 → tmpBuf[0:tmpUnit]; slot=1 → tmpBuf[tmpUnit:2*tmpUnit]
        int64_t rOff   = rChunkIdx * rUbFactor_;
        int64_t rLen   = ChunkRLen(rChunkIdx);

        // GM 偏移：四路 preIn 都按 (K, C) 平面索引；AR (C=1) 时 axisShape[2]==1 退化
        int64_t off_kc = rOff * tilingData_->axisStride[1] + aOff;   // ARA: rOff×C + aOff；AR: rOff + 0

        // 1) invert_std_all → reuseSlot → var_all_square_ε   (MTE2 + Vector VF)
        //    DataCopyPad 参数按 §8.2 ARA / AR 分发
        CopyInPreSlot(reuseSlot_,    invertStdGm_, off_kc, rLen, aLen);
        ComputeVarSquareEpsVF(reuseSlot_, tmpBufSlot(slot),
                              /*totalElems=*/static_cast<uint32_t>(rLen * aUbFactorAlign), eps_);  // §11.5.1

        // 2) mean_all + mean_broadcast → parallelSlot → tmpBuf[slot] += (μ−μg)²
        CopyInPreSlot(parallelSlotA_, meanAllGm_, off_kc, rLen, aLen);
        CopyInPreSlot(parallelSlotB_, meanBcGm_,  off_kc, rLen, aLen);
        ComputeMeanVarAccumVF(parallelSlotA_, parallelSlotB_, tmpBufSlot(slot),
                              static_cast<uint32_t>(rLen * aUbFactorAlign));  // §11.5.2

        // 3) count_all → reuseSlot → tmpBuf[slot] *= count_all       (复用槽再次开 DB)
        CopyInPreSlot(reuseSlot_, countAllGm_, off_kc, rLen, aLen);
        ComputeMulCountAllVF(reuseSlot_, tmpBufSlot(slot),
                             static_cast<uint32_t>(rLen * aUbFactorAlign));  // §11.5.3

        // 4) rSplit 方向 [rLen, rUbFactor) 尾段填 0（§11.2 ClearChunkExtensionVf）
        //    本算子 innerRProdAlign == 1, aBundleEntries == aUbFactorAlign
        //    早 return 条件：rLen >= rUbFactor（典型场景 K 全载时必 true，零开销）
        ClearChunkExtensionVf(tmpBufSlot(slot),
                              /*aBundleEntries=*/static_cast<uint32_t>(aUbFactorAlign),
                              /*rUbFactor=*/    static_cast<uint32_t>(rUbFactor_),
                              /*rLen=*/         static_cast<uint32_t>(rLen),
                              /*innerRProdAlign=*/1);
    }

    // CopyIn 4 路 preIn：DataCopyPad 字段按 isTailR 编译期分发（§8.2）
    template <typename GmT>
    __aicore__ inline void CopyInPreSlot(__ubuf__ D_T* dstUb,
                                          AscendC::GlobalTensor<GmT> srcGm,
                                          int64_t gmOff, int64_t rLen, int64_t aLen) {
        AscendC::DataCopyExtParams params;
        if constexpr (isTailR) {
            // AR (C=1): UB = [A=1, R_inner_align]，burst 尾 = R
            params.blockCount = 1;
            params.blockLen   = static_cast<uint32_t>(rLen * sizeof(D_T));
            params.srcStride  = 0;
            params.dstStride  = 0;
        } else {
            // ARA (C≥2): UB = [R_outer, A_inner]，burst 尾 = A
            params.blockCount = static_cast<uint16_t>(rLen);
            params.blockLen   = static_cast<uint32_t>(aLen * sizeof(D_T));
            params.srcStride  = static_cast<uint32_t>((C_ - aLen) * sizeof(D_T));
            params.dstStride  = 0;
        }
        AscendC::DataCopyPad(dstUb_localTensor, srcGm[gmOff], params, /*padParams*/{});
    }

    __aicore__ inline void ReduceSumOnTmpBuf0(int64_t aLen) {
        // ReduceSum src/dst 不可重叠（[[ascendc-op-dev-rules]] §6.4）
        // srcShape 永远是 {R, A} 形式：ARA 下是 {rUbFactor, aUbFactorAlign}；AR 下 A=1
        uint32_t srcShape[] = {static_cast<uint32_t>(rUbFactor_),
                               static_cast<uint32_t>(aUbFactorAlign)};
        if constexpr (isTailR) {
            // AR (tail R)：UB 内是 AR 布局，沿 R 走 reduce → 按 [[reduce-normal-pattern-design]] §11
            //   tail R → Pattern::Reduce::RA（"R 归约保留 A"，规则一致）
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                outBufFp32_, tmpBuf_[0], srcShape, /*srcInnerPad=*/true);
        } else {
            // ARA (tail A)：UB 内是 RA 布局，沿 R 走 reduce → Pattern::Reduce::AR（与 reduce-normal §11 约定一致）
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                outBufFp32_, tmpBuf_[0], srcShape, /*srcInnerPad=*/true);
        }
        // 结果 outBufFp32_ shape：ARA = (1, aUbFactorAlign)；AR = (1, 1)
    }

    __aicore__ inline void PostElewiseAndCopyOut(int64_t aOff, int64_t aLen,
                                                   LocalTensor<float> varSum) {
        // varSum shape = (aUbFactorAlign,) fp32（VF 内按 aLen 截取有效段）
        // 1) MTE2: CopyIn count_sum → postSlotCount_  (D_T, 不开 DB，单次)
        DataCopyPadIn(postSlotCount_, countSumGm_[aOff], aLen, /*rLen=*/1, /*srcStride=*/0);

        // 2) VF: invert_std 链 + 准备 unbiased   (§11.6.1)
        //    varSum / count_sum + ε → √ → 1/x → outBufInvStdF32_
        //    varSum / (count_sum - 1)         → tmpFp32_b_    （留给下一段 EMA 用）
        ComputeInvertStdAndUnbiasedVF(varSum, postSlotCount_,
                                      outBufInvStdF32_, tmpFp32_b_,
                                      static_cast<uint32_t>(aLen), eps_);

        // 3) MTE3: cast → CopyOut invert_std （Cast 也走 regbase VF，§11.6.3）
        CastAndCopyOut(invertStdGmOut_[aOff], outBufInvStdF32_, aLen);

        // 4) MTE2: CopyIn running_var → postSlotRV_  （count_sum 已用完，可顺序复用物理槽）
        DataCopyPadIn(postSlotRV_, runningVarGm_[aOff], aLen, 1, 0);

        // 5) VF: EMA 融合     (§11.6.2)
        //    outBufRVF32_ = (1-m) × running_var + m × tmpFp32_b_
        ComputeEmaUpdateVF(postSlotRV_, tmpFp32_b_, outBufRVF32_,
                           static_cast<uint32_t>(aLen), mom_);

        // 6) MTE3: cast → CopyOut running_var_update
        CastAndCopyOut(runningVarOutGm_[aOff], outBufRVF32_, aLen);
    }

private:
    // ─── 类成员：在 Init 中从 tilingData 拷贝到局部（VF 内禁止访问 tilingData_，[[ascendc-op-dev-rules]] §4.1） ───
    const SyncBatchNormGatherStatsWithCountsTilingData* tilingData_;
    int64_t  aUbFactor_;
    int64_t  aUbFactorAlign;       // VF 外提取，传入 VF 时用 int32_t/uint32_t
    int64_t  rUbFactor_;
    int64_t  C;                     // axisShape[2]
    float    eps_;
    float    mom_;
    // GM 偏移指针（GlobalTensor<D_T>）/ UB buffer 句柄略
};
```

### 11.1 关于 tail R padding 清零（LastR 方向）

由 `if constexpr (isTailR)` 编译期分发：

- **ARA 路径 (isTailR=0)**：**不调用 `ClearPadVf`**——burst 尾轴是最内 A (C)，DataCopyPad padding 落在 A 维度，CopyOut 时按 `aLen × sizeof(D_T)` 按行丢 padding，不进 ReduceSum
- **AR 路径 (isTailR=1)**：**调用 `ClearPadVf`**——burst 尾轴是最内 R (K)，K × sizeof(D_T) 若不是 block 倍数（fp16+K=12、fp32+K=6 等），DataCopyPad 会在每行末尾留下 padding lane，pre-elewise 之后（log/exp 等任意非恒等变换）这部分变非 0，**ReduceSum 沿 R 走会把 padding 垃圾累加进结果**。`ClearPadVf` 实现完全套用 [[reduce-normal-pattern-design]] §11.1.3 的 regbase VF 代码

**调用时机**（详见主骨架伪码）：
- Phase A `MergeTmpBuf` 之后、`ReduceSum` 之前；`validR = max(rLen_main, rLen_tail)`（§11.1.4 关键陷阱）
- Phase B `ProcessOneRChunk` 之后、`ReduceSum` 之前；`validR = ChunkRLen(i)`

### 11.2 rSplit 方向 rLen 之后未填段的清 0

本算子虽然 `isTailR == false`，但 [[reduce-normal-pattern-design]] §11.2 这一节描述的 partial chunk 形状一致问题与 tail 类型**无关**——只要 rSplit 方向上存在 `rLen < rUbFactor`，就需要把 `tmpBuf[slot]` 内每个 A 入口的 `[rLen × innerRProdAlign, rUbFactor × innerRProdAlign)` 段填 0。

#### 11.2.1 本算子的几何参数

代入本算子的常量（`innerRProdAlign == 1`，`aBundleEntries == aUbFactorAlign × innerAProdAlign == aUbFactorAlign`）：

| 符号 | 含义 | 取值 |
|------|------|------|
| `aBundleEntries` | A bundle 入口总数 | `aUbFactorAlign` |
| `extStart` | 每 A 入口内待清段起点 | `rLen` |
| `extLanes` | 每 A 入口内待清段长度（fp32 元素数）| `rUbFactor - rLen` |
| `aStride` | A 入口之间步长（fp32 元素数）| `rUbFactor` |

#### 11.2.2 触发条件分析

本算子 K 维度通常较小（K ≤ 16），按 §6.3 扩 A 后 `rUbFactor = K`、`rLoopCntTotal = 1`，每次 chunk 必然 `rLen == rUbFactor`，`ClearChunkExtensionVf` 内部 `if (rLen >= rUbFactor) return;` 早 return，**零运行时开销**。

但下列场景仍会触发 partial chunk：

1. **K 很大**（罕见，但理论上允许）：`K > r_i_max`，需要切多 chunk，最末 chunk `rLen = K - (rLoopCntTotal-1) × rUbFactor < rUbFactor`
2. **§6.3 扩 A 没有把 rUbFactor 顶到 K**：边界场景下 `rUbFactor < K`

只要上述任一条件成立，`ClearChunkExtensionVf` 就必须被调用。

#### 11.2.3 实现

`ClearChunkExtensionVf` 实现完全套用 [[reduce-normal-pattern-design]] §11.2.3 的 regbase VF 代码，调用接口见主骨架伪码 `ProcessOneRChunk` 末尾。**不要**等到 `MergeTmpBuf` 之后再清——若放在 merge 之后，两侧的残留垃圾已经互相污染，需要在 merge 前每侧各自清干净，才能让 merge 是无损操作。

#### 11.2.4 Phase A merge 后 ClearPadVf 的 validR 取值（AR 路径关键陷阱）

[[reduce-normal-pattern-design]] §11.1.4 的关键陷阱在本算子 AR 路径下**真实存在**（单 R 轴，rSplit==LastR）：Phase A 主-尾配对时，`ClearPadVf` 的 `validR` 必须用 `max(rLen_main, rLen_tail)`。理由（复制自 reduce-normal）：

- merge 前 §11.2 已把每侧 `[rLen, rUbFactor)` 段清 0，merge 后两侧形状一致，主块的 `[rLen_tail, rLen_main)` 段（假设 main 长）是真实数据 + 0 = 真实数据
- 若 `validR` 用 `min`，`ClearPadVf` 会清掉 `[min, R_inner_align_of_min)` —— **会误清主块真实数据**
- 用 `max`，清的范围是 `[max, R_inner_align_of_max)`，merge 后这段是 0 或 padding dummy，清掉无害

ARA 路径 `if constexpr (isTailR)` 直接消解 ClearPadVf 调用，此陷阱不出现。

### 11.3 A 方向 garbage 隔离机制

本算子 A 方向 garbage 来源（参考 [[reduce-normal-pattern-design]] §11.0 "A 方向 garbage 隔离机制"）：

1. **aSplit partial chunk 的尾段**：C 不是 `aUbFactor` 整数倍时，最末 aChunk 的 `[aLen, aUbFactor)` 段是上轮残留
2. **`aUbFactorAlign` 的 align padding**：`aUbFactor` 不是 `blockSize/sizeof(D_T)` 整数倍时，`aUbFactorAlign > aUbFactor`，多出位置是未触碰的残留
3. ~~**`innerAProdAlign` 的 LastA align padding**~~：本算子 `aSplit == LastA`，`innerAProd == innerAProdAlign == 1`，此来源**不存在**

上述 2 个来源由三条独立机制隔离（沿数据流顺序）：

| 阶段 | 机制 | 起作用原因 |
|------|------|-----------|
| Phase A `MergeTmpBuf` | 主-尾必同 aLen | aChunk 是外层 loop，主块与尾块 ProcessOneRChunk 处理同一 aChunk，rIdx 不同但 aLen 必然相同——主-尾在 UB 里的形状天然一致 |
| `ReduceSum` | 沿 R 维度累加，A 各位置独立 | `Pattern::Reduce::AR` 把 R 维合掉、保留 A 维；garbage A 位置的输出只影响自己那一行，不串到 valid A entry |
| `CopyOut` | 按 actual `aLen × innerAProd = aLen × 1 = aLen` 取行 | 输出 GM 的 C 维只有 actual `aLen`，padding 位置不会被写入 |

**结论**：A 方向 garbage 不需要主动清零，三条机制串联保证最终输出正确。

### 11.4 关于 `count_sum` 与 `running_var` 的 CopyIn 时机

`count_sum` 和 `running_var` 都是 `(C,)` per-channel tensor（**不是 scalar**），每核负责自己的 `aBlkFactor` 段，每个 aChunk CopyIn `aLen` 个元素到 postInBuf 槽（复用 preIn 物理 UB，§6.2）。

- **CopyIn 时机**：在 reduce 树聚合完成后（`GetCacheRoot()` 之后）、post-elewise 之前。**不要**在 rIdx 循环内重复 CopyIn —— 这两路与 K 维无关，每个 aChunk 一次即可。
- **复用关系**：post 阶段 reduce 已结束，preIn 物理槽已退役，可直接复用承载 `count_sum` 与 `running_var`。两者顺序使用（先 `count_sum` 用于两次除法，再 `running_var` 用于 EMA 更新），可以**串行复用同一片物理 UB**（一槽够）或拆两槽（详见 PostElewiseAndCopyOut 实现选择）。
- **`epsilon` / `momentum`**：仍是 attr scalar，进 tilingdata 后 kernel 直接当 float 用，不占 UB。

---

### 11.5 Pre-elewise regbase VF 实现

本算子 3 段 pre-elewise 都按 [[ascendc-op-dev-rules]] §四 / §五 写成 regbase VF。

**通用约束**（贯穿 §11.5、§11.6 各 VF）：

- 所有 vector 计算必须包在 `__VEC_SCOPE__ { ... }` 内
- 循环控制必须 `uint16_t`，从 `0` 开始；最大 4 层嵌套
- VF 内禁止访问类成员 `tilingData_->xxx`，**必须**在 VF 外提取为局部 `int32_t / uint32_t / float`
- 连续 ≥ 2 个 vector 操作必须放进同一个 VF（§4.4 性能规则），减少 UB↔寄存器读写
- `Reg::UpdateMask<T>(remaining)` 自动递减 `remaining`（按 `VL_T`），调用后**不要**再手动 `remaining -= 64`

**共享常量**（每个 VF 文件头）：

```cpp
constexpr int32_t  kRepF32  = 256 / sizeof(float);   // 64 lane / repeat
constexpr uint16_t kRepF32U = static_cast<uint16_t>(kRepF32);

// b16 ↔ fp32 cast trait —— 扩位 / 缩位必须分别配置（见 [[Cast_regbase_detail]] §3）
//   - b16 → fp32（扩位，无精度损失）：sat=UNKNOWN, round=CAST_NONE
//   - fp32 → b16（缩位，精度可丢失 + 可能上溢）：sat=NO_SAT, round=CAST_RINT
//   注：RoundMode 在顶层 AscendC:: 命名空间，不在 Reg:: 下。
static constexpr AscendC::Reg::CastTrait kCastTraitB16ToF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE
};
static constexpr AscendC::Reg::CastTrait kCastTraitF32ToB16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};
constexpr bool kNeedCast = !std::is_same_v<D_T, float>;
```

#### 11.5.1 VF #1：`ComputeVarSquareEpsVF`（invert_std_all → 1/x → x² → −ε）

```cpp
template <typename D_T>
__aicore__ inline void ComputeVarSquareEpsVF(
    __ubuf__ D_T* invStdAllUb,        // input: invert_std_all (D_T), 已 DataCopyPad 进 reuseSlot
    __ubuf__ float* dstUb,             // output: tmpBuf[slot] (fp32)
    uint32_t totalElems,               // = rLen × aUbFactorAlign（VF 外预计算）
    float    eps)
{
    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> f32Reg, oneReg;
        AscendC::Reg::RegTensor<D_T>   srcReg;
        AscendC::Reg::MaskReg          maskReg;
        AscendC::Reg::Duplicate(oneReg, 1.0f);

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            // Load → fp32
            if constexpr (kNeedCast) {  // b16 → fp32：DIST_UNPACK_B16 半字加载 + Cast
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    srcReg, invStdAllUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(f32Reg, srcReg, maskReg);
            } else {
                AscendC::Reg::DataCopy(f32Reg, invStdAllUb + offset);
            }

            // 链式融合：1/x → x² → −ε
            AscendC::Reg::Div(f32Reg, oneReg, f32Reg, maskReg);          // f32Reg = 1 / x
            AscendC::Reg::Mul(f32Reg, f32Reg, f32Reg, maskReg);          // f32Reg = (1/x)²
            AscendC::Reg::Adds(f32Reg, f32Reg, -eps, maskReg);           // f32Reg -= eps

            // Store → tmpBuf[slot]
            AscendC::Reg::DataCopy(dstUb + offset, f32Reg, maskReg);
        }
    }
}
```

**要点**：4 个连续 vector 操作（Cast / Div / Mul / Adds）融合在同一 VF；遵循 [[ascendc-op-dev-rules]] §4.4。

#### 11.5.2 VF #2：`ComputeMeanVarAccumVF`（(μ − μg)² → += tmpBuf）

```cpp
template <typename D_T>
__aicore__ inline void ComputeMeanVarAccumVF(
    __ubuf__ D_T*   meanAllUb,         // input: mean_all (D_T)，parallelSlotA
    __ubuf__ D_T*   meanBcUb,          // input: mean_broadcast (D_T)，parallelSlotB
    __ubuf__ float* dstUb,             // in/out: tmpBuf[slot] (fp32)，累加目标
    uint32_t totalElems)
{
    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> meanF32, bcF32, dstF32;
        AscendC::Reg::RegTensor<D_T>   meanSrc, bcSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            // Load mean_all & mean_bc → fp32
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(meanSrc, meanAllUb + offset);
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bcSrc,   meanBcUb  + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(meanF32, meanSrc, maskReg);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(bcF32,   bcSrc,   maskReg);
            } else {
                AscendC::Reg::DataCopy(meanF32, meanAllUb + offset);
                AscendC::Reg::DataCopy(bcF32,   meanBcUb  + offset);
            }

            // diff = mean_all − mean_bc
            AscendC::Reg::Sub(meanF32, meanF32, bcF32, maskReg);
            // diff²
            AscendC::Reg::Mul(meanF32, meanF32, meanF32, maskReg);

            // Load current tmpBuf 累加目标，做 add（dst = dst + diff²）
            AscendC::Reg::DataCopy(dstF32, dstUb + offset);
            AscendC::Reg::Add(dstF32, dstF32, meanF32, maskReg);

            AscendC::Reg::DataCopy(dstUb + offset, dstF32, maskReg);
        }
    }
}
```

**要点**：6 个连续 vector 操作（2 Cast + Sub + Mul + Add）单 VF 融合；`dstUb` 读后写实现"累加"。

#### 11.5.3 VF #3：`ComputeMulCountAllVF`（×= count_all）

```cpp
template <typename D_T>
__aicore__ inline void ComputeMulCountAllVF(
    __ubuf__ D_T*   countAllUb,        // input: count_all (D_T)，reuseSlot（DB 第二轮）
    __ubuf__ float* dstUb,             // in/out: tmpBuf[slot] (fp32)
    uint32_t totalElems)
{
    uint32_t remaining = totalElems;
    uint16_t repeatTime = static_cast<uint16_t>((totalElems + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> cntF32, dstF32;
        AscendC::Reg::RegTensor<D_T>   cntSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(cntSrc, countAllUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(cntF32, cntSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntF32, countAllUb + offset);
            }

            AscendC::Reg::DataCopy(dstF32, dstUb + offset);
            AscendC::Reg::Mul(dstF32, dstF32, cntF32, maskReg);
            AscendC::Reg::DataCopy(dstUb + offset, dstF32, maskReg);
        }
    }
}
```

> 三段 pre-elewise VF 之间被 `DataCopyPad`（MTE2）打断，**不能进一步融合**——MTE 与 Vector 必须分开调度，让流水起来。但每段 VF 内部的连续 vector 操作严格遵循 §4.4 规则。

---

### 11.6 Post-elewise regbase VF 实现

post-elewise 链分两段，中间被 `DataCopyPadOut`（MTE3）与 `DataCopyPadIn`（MTE2）打断：

```
[VF 11.6.1]    invert_std 链 + 准备 unbiased
                       │
            MTE3: CopyOut invert_std
                       │
            MTE2: CopyIn running_var
                       │
[VF 11.6.2]    EMA 融合
```

#### 11.6.1 VF：`ComputeInvertStdAndUnbiasedVF`

```cpp
template <typename D_T>
__aicore__ inline void ComputeInvertStdAndUnbiasedVF(
    __ubuf__ float* varSumUb,          // input: reduce 结果 (fp32)
    __ubuf__ D_T*   countSumUb,        // input: count_sum (D_T)，postSlotCount
    __ubuf__ float* invStdF32Ub,       // output: 1/√(var/N + ε) (fp32)
    __ubuf__ float* unbiasedF32Ub,     // output: varSum/(N−1) (fp32)，留给 EMA 用
    uint32_t aLen,                     // 当前 chunk 有效 channel 数
    float    eps)
{
    uint32_t remaining = aLen;
    uint16_t repeatTime = static_cast<uint16_t>((aLen + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> varReg, cntReg, invReg, unbReg;
        AscendC::Reg::RegTensor<D_T>   cntSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            // Load varSum (fp32) 与 count_sum (D_T → fp32)
            AscendC::Reg::DataCopy(varReg, varSumUb + offset);
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(cntSrc, countSumUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(cntReg, cntSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(cntReg, countSumUb + offset);
            }

            // ── 分支 A：invert_std = 1 / √(varSum / count_sum + ε) ──
            AscendC::Reg::Div(invReg, varReg, cntReg, maskReg);          // invReg = varSum / N
            AscendC::Reg::Adds(invReg, invReg, eps, maskReg);            // invReg += eps
            AscendC::Reg::Sqrt(invReg, invReg, maskReg);                 // √
            // 1 / √x：用 oneReg / invReg；oneReg 用 Duplicate 局部初始化
            AscendC::Reg::RegTensor<float> oneReg;
            AscendC::Reg::Duplicate(oneReg, 1.0f);
            AscendC::Reg::Div(invReg, oneReg, invReg, maskReg);          // invReg = 1/√(·)
            AscendC::Reg::DataCopy(invStdF32Ub + offset, invReg, maskReg);

            // ── 分支 B：unbiased = varSum / (count_sum − 1) ──
            AscendC::Reg::Adds(cntReg, cntReg, -1.0f, maskReg);          // cntReg -= 1
            AscendC::Reg::Div(unbReg, varReg, cntReg, maskReg);
            AscendC::Reg::DataCopy(unbiasedF32Ub + offset, unbReg, maskReg);
        }
    }
}
```

**要点**：8 个连续 vector 操作（Div / Adds / Sqrt / Div / Adds / Div + Casts）融合；两个分支共享 `varReg / cntReg`，节省寄存器与 UB↔reg 往返。

#### 11.6.2 VF：`ComputeEmaUpdateVF`

```cpp
template <typename D_T>
__aicore__ inline void ComputeEmaUpdateVF(
    __ubuf__ D_T*   runningVarUb,      // input: running_var (D_T)，postSlotRV
    __ubuf__ float* unbiasedF32Ub,     // input: varSum/(N−1)，§11.6.1 输出
    __ubuf__ float* outF32Ub,          // output: 更新后的 running_var (fp32)
    uint32_t aLen,
    float    mom)
{
    const float oneMinusMom = 1.0f - mom;
    uint32_t remaining = aLen;
    uint16_t repeatTime = static_cast<uint16_t>((aLen + kRepF32U - 1) / kRepF32U);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> rvF32, unbReg, outReg;
        AscendC::Reg::RegTensor<D_T>   rvSrc;
        AscendC::Reg::MaskReg          maskReg;

        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t offset = static_cast<int32_t>(i) * kRepF32;
            maskReg = AscendC::Reg::UpdateMask<float>(remaining);

            // Load running_var → fp32
            if constexpr (kNeedCast) {
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(rvSrc, runningVarUb + offset);
                AscendC::Reg::Cast<float, D_T, kCastTraitB16ToF32>(rvF32, rvSrc, maskReg);
            } else {
                AscendC::Reg::DataCopy(rvF32, runningVarUb + offset);
            }
            AscendC::Reg::DataCopy(unbReg, unbiasedF32Ub + offset);

            // out = (1-m) * running_var + m * unbiased
            AscendC::Reg::Muls(rvF32,  rvF32,  oneMinusMom, maskReg);
            AscendC::Reg::Muls(unbReg, unbReg, mom,         maskReg);
            AscendC::Reg::Add (outReg, rvF32,  unbReg,      maskReg);

            AscendC::Reg::DataCopy(outF32Ub + offset, outReg, maskReg);
        }
    }
}
```

#### 11.6.3 `CastAndCopyOut`（fp32 → D_T → GM）

```cpp
template <typename D_T>
__aicore__ inline void CastAndCopyOut(
    AscendC::GlobalTensor<D_T> dstGm,
    __ubuf__ float* srcF32Ub,
    uint32_t aLen)
{
    // 1) regbase VF：fp32 → D_T 写入 outBuf<D_T>
    if constexpr (kNeedCast) {
        uint32_t remaining = aLen;
        uint16_t repeatTime = static_cast<uint16_t>((aLen + kRepF32U - 1) / kRepF32U);
        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<float> f32Reg;
            AscendC::Reg::RegTensor<D_T>   dstReg;
            AscendC::Reg::MaskReg          maskReg;
            for (uint16_t i = 0; i < repeatTime; ++i) {
                int32_t offset = static_cast<int32_t>(i) * kRepF32;
                maskReg = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::DataCopy(f32Reg, srcF32Ub + offset);
                AscendC::Reg::Cast<D_T, float, kCastTraitF32ToB16>(dstReg, f32Reg, maskReg);
                // ⚠ 必须用 StoreDist::DIST_PACK_B32：Cast<b16, float, RegLayout::ZERO> 把 b16
                //   结果放在每个 fp32 lane 的低 16 位，需 PACK_B32 抽出并打包成 dense b16 →
                //   与 LoadDist::DIST_UNPACK_B16 对称。默认 DIST_NORM 会读到奇数 b16 lane 的 0，
                //   表现为 output[0] 对、output[1..] 全错（参 [[Cast_regbase_detail]] §4 / §6 #8）。
                AscendC::Reg::DataCopy<D_T, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    outBufDtUb_ + offset, dstReg, maskReg);  // outBuf<D_T>
            }
        }
        DataCopyPadOut(dstGm, outBufDtUb_, aLen);   // MTE3
    } else {
        // fp32 输出直接搬，无需 Cast
        DataCopyPadOut(dstGm, srcF32Ub, aLen);
    }
}
```

> `if constexpr (kNeedCast)` 在 fp32 路径上让 Cast VF 完全被编译消解，**零运行时开销**，符合 [[ascendc-op-dev-rules]] §9.8。

---

## 十二、边界与约束

| 项 | 约束 |
|----|------|
| 目标平台 | Ascend950（arch35） |
| Kernel 编程范式 | regbase VF（`AscendC::Reg::*`），所有 vector 计算包在 `__VEC_SCOPE__` 内 |
| VF 内禁忌（[[ascendc-op-dev-rules]] §4） | 数组、`tilingData_->` 类成员、运行时 `if/else`（用 `if constexpr`）、`int32_t i` 做循环、`Reg::UpdateMask` 后手动递减 `remaining` |
| VF 嵌套层数 | ≤ 4 层（本算子最深 2 层：单层 `uint16_t i` repeat 循环）|
| MTE 搬运 | 必须 `DataCopyPad`（**禁用** `DataCopy`，[[ascendc-op-dev-rules]] §9.5） |
| ReduceSum src/dst | **不支持地址重叠**；`outBufFp32_` 与 `tmpBuf_[0]` 必须分开分配（§6.4） |
| UB 起始地址 | 32B 对齐；tiling 侧 `CeilAlign(..., blockSize)`（§7.2）|
| `K`（设备数）| ≥ 1；**K=1 走 §3.1 ARA 路径的 R=1 子情形**（由 [[reduce-normal-pattern-design]] §1.1 第 4 步"补 ARA"前置 `[A=1, R=1]`），kernel 完全不感知，开销 < 1% |
| `C`（channel）| ≥ 1；**C=1 走 §3.2 AR 退化路径**（isTailR=1，单核处理，§6.5 / §7.3） |
| pattern 路径分发 | host 按 `C` 决定 `isTailR`：C≥2 → ARA (isTailR=0，含 K=1 子情形)；C=1 → AR (isTailR=1)。Kernel 用 `if constexpr (isTailR)` 编译期分发 |
| dtype | fp16 / bf16 / fp32（kNeedCast = `!std::is_same_v<D_T, float>`）|
| `running_var` 必须存在 | 算子契约：第二个输出依赖此输入；shape `(1, C)` 或 `(C,)` per-channel |
| `count_sum` shape | 必须为 `(1, C)` 或 `(C,)` per-channel tensor（**不是 scalar**），host 校验，否则 tiling FAIL |
| K 上限 | 受 UB 预算约束（fp32 + aUnit=128 时 K ≤ 75；K 通常 ≤ 64） |
| 主块尾块形状一致原则 | `tmpBuf` 按 `rUbFactor` 固定大小看待，partial chunk 必须被人为补成 full 形状。详见 §11.0 |
| tail R padding 清零 | ARA (isTailR=0)：**不需要** `ClearPadVf`；AR (isTailR=1)：**需要**，K × sizeof(D_T) 不整 block 时实际生效。详见 §11.1 |
| rSplit 方向未填段清 0 | `rLen < rUbFactor` 时，`ProcessOneRChunk` 内必须调 `ClearChunkExtensionVf`，把每个 A 入口的 `[rLen, rUbFactor)` 段填 0（本算子 `innerRProdAlign == 1`，几何简化）。典型场景 K 全载下早 return，零开销（详见 §11.2）|
| A 方向 garbage 不需要清零 | aSplit partial 尾段 / `aUbFactorAlign` align padding 由 (a) 主-尾必同 aLen、(b) ReduceSum 沿 R 走 A 独立、(c) CopyOut 按 actual `aLen` 取 三条机制联合隔离（详见 §11.3） |
| workspace | 0（normal 模板核间无依赖） |

---

## 十三、与其他文档的关联

- pattern 适配、双切分、外层 loop、二分调度：`reduce-normal-pattern-design.md`
- UB 五分类与预算公式：`reduce-ub-partition-rules.md`
- 二分累加、缓存树、`FindNearestPower2 / GetCacheID`：`reduce-bisection-algorithm.md`
- DataCopyPad 用法（CopyIn / CopyOut 字段映射）：`DataCopyPad_detail.md`
- **AscendC 算子开发通用规则（目录结构、tiling、APT 入口、VF 规则、Regbase API 速查、ReduceSum、UB 分配、二分、陷阱、编译规范）**：`ascendc-op-dev-rules.md`（aka [[ascendc-op-dev-rules]]）
- Regbase VF 编程深度细节（`UpdateMask` 递减语义、跨 block mask、StoreAlign 等）：`ascendc-regbase-vf-programming.md`
- 算子数学公式与字段定义：`sync_batch_norm_gather_stats_with_counts_doc.md`
