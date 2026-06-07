---
name: reduce-normal-pattern-design
description: Generic-pattern reduce operator design (normal template) — supports AR / ARA / ARAR / ... / ARARARARA. TilingKey only distinguishes UB-inner tail (AR vs RA); axis count, shape, stride and split positions are carried by TilingData. UB partitioning follows reduce-ub-partition-rules; binary accumulation follows reduce-bisection-algorithm. Reducer 与几何骨架解耦——sum/mean/max/min/prod/any/all 通过抽象 reducer 接口（identity / combine / pad_value / 可选 post_op / needs_bisection）接入。
type: reference
---

# 泛化 Reduce 算子设计（Normal 模板）

本文设计一个 **支持任意 AR 交替 pattern** 的 reduce 算子骨架，只覆盖 normal 模板（多核切 A 轴；多核之间无依赖）。Group 模板（借 R 轴开多核）暂不在本文范围。

UB 大小划分见 [[reduce-ub-partition-rules]]；二分累加流程见 [[reduce-bisection-algorithm]]。

---

## 一、Pattern 与合轴前置

### 1.0 Host 与 framework 的输入契约（值依赖输入）

> 这是 §1.1 「pattern 预处理」能成立的**前提**。先讲契约、再讲算法。

#### 1.0.1 什么是"值依赖输入"

reduce 类算子的 host 端要做 pattern 预处理（§1.1 四步），核心依赖是 axes / dims / reduction_indices 这种**轴号张量**。`infershape` 要按 axes 算 output shape；`tiling` 要按 axes 给每根轴打 A/R 标记、合轴、补 ARA。**这些都需要 axes 张量的实际数值**。

framework 默认假设 host 端只读输入张量的 shape / dtype；要让 framework 把张量内容（const folding / 调度运行）也带进 `InferShape` / `Tiling` 的 context，**必须显式声明该输入是"值依赖"的**。

#### 1.0.2 三处契约（缺一不可）

| # | 位置 | 声明 |
|---|------|------|
| 1 | `op_def.cpp` 输入定义 | `this->Input("axes").ParamType(REQUIRED).ValueDepend(OPTIONAL)...` |
| 2 | `IMPL_OP_INFERSHAPE` 注册块 | `.InputsDataDependency({idx})` |
| 3 | `IMPL_OP_OPTILING` 注册块 | `.TilingInputsDataDependency({idx})` |

`idx` = 该输入在 `Input("...")` 链中的索引（从 0 开始）。例：reduce 系列里 `x` 在 0、`axes` 在 1，则三处都填 `{1}`。

`ValueDepend(OPTIONAL)` 第二参数语义：
- **OPTIONAL**（推荐）：axes 既可以是图编译期常量，也可以是运行期张量；两种情形 framework 都会把内容带进 context
- **REQUIRED**：强制 axes 是常量；非常量场景算子不可用（适合纯静态 shape 算子）

#### 1.0.3 哪些输入是值依赖

| 输入语义 | 是否值依赖 | 理由 |
|----------|----------|------|
| 主数据张量 `x` | ❌ 否 | host 端只读 shape / dtype，不读元素值 |
| 轴号张量 `axes` / `dims` / `reduction_indices` | ✅ 是 | host pattern 预处理 / output shape 推导都要按内容做决策 |
| 标量参数张量（如 mean/var/scale）| ❌ 否（一般） | shape/dtype 足够，元素值在 kernel 端用 |
| shape 描述张量（如 `reshape` 的 `target_shape`）| ✅ 是 | infershape 要按内容算输出形状 |
| 索引张量（如 `gather` 的 `indices`）| 看情况 | 若 tiling 要按索引去重 / 分桶 → 是；纯 kernel 读 → 否 |

经验法则：**问"infershape 或 tiling 阶段要不要解引用这个张量的 `GetData<T>()`？" → 是 → 值依赖**。

### 1.1 输入 pattern 规则

> **前置：空 tensor 短路（§十二）**。在下面的四步合轴之前，先扫一遍 axisShape：
> - 任一 A 轴 size == 0 → 走 EMPTY_A 分支（output 是空 tensor），不进入合轴四步
> - 任一 R 轴 size == 0 且所有 A 轴 size > 0 → 走 EMPTY_R 分支（output = `Reducer::identity` + 可选 post_op / post_elewise），不进入合轴四步
> - 否则（所有 axisShape ≥ 1）→ 进入下面的合轴四步
>
> 这样下面四步合轴的"axisShape ≥ 1"前提天然成立。空 tensor 模板的 tilingkey / tilingdata / kernel 细节详见 §十二。

**axes 归一化**：`axes=[]` 视为 **full reduce**，等价于 `axes=[0..rank-1]`——所有轴都标记为 R 轴。对标 TF / PyTorch；与 NumPy `axis=()` 的 identity 语义不同。预处理先做此替换，再走下面四步。

按顺序执行四步：

- **去 1 轴**（最先做）：无论 A 轴或 R 轴，size == 1 的整根轴直接删除 —— 它在所有 reduce / 搬运语义下都不影响计算，留着会阻碍下一步合轴。

  **不变量（非空保留）**：若整张图所有轴 size 都为 1（∏shape == 1），上述删除会把轴列表清空；此时**保留 1 根占位 `A=1` 作为去 1 结果**，不允许列表为空。原因：输入只有 1 个元素时，做不做 reduce、reduce 哪几根都不影响结果，把它压扁成"一个保留维 A=1"是合法且最简的归一化；同时让后续不必为空列表再挂特例。
- **合轴**：去 1 之后再合轴；连续 A 轴合并为 1 根 A 轴，连续 R 轴合并为 1 根 R 轴。
- **补 leading A 轴**：若第 0 轴是 R 轴，前置一根大小为 1 的 A 轴，保证最高轴必为 A。
- **补 ARA 增广（纯 A 退化路径）**：若上一步完成后仍无 R 轴（纯 A 场景），前置 `[A=1, R=1]`，pattern 由 `A` 变 `ARA`。这样纯 A 与正常 ARA 路径共用同一份 kernel / tilingkey / tilingdata 结构，**kernel 与 tilingkey 零改动**。reducer 切换时，前置 `R=1` 的 reduce = 对 1 个元素做 reduce → 结果 = 元素本身（对 sum/mean/max/min/prod/any/all 7 类 reducer 均成立），ARA 增广天然 reducer-agnostic。

> ⚠ **"补 ARA 增广"必须前置 `[A=1, R=1]`（pattern 变 `ARA`、tail A），绝不能改为末尾补 R=1 的 `AR`**：
> - **`AR` 路径**：tail R → UB burst 尾轴是 R=1，DataCopyPad 每行只搬几个字节，MTE burst 长度塌到底，性能崩。
> - **`ARA` 路径**：tail A → UB burst 尾轴仍是原 A 维（C），MTE burst 与原生纯 A 直接搬一模一样；唯一代价是 Reduce / 累加各跑一次 identity（开销很小）。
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

### 1.3 Reducer 抽象

几何骨架（去 1 / 合轴 / 双切分 / 二分缓存树 / ARA 增广 / pad 清零）与具体 reducer 解耦。任何满足下表接口的 reducer 都可套用本模板。

> **关于 `Reducer` 的代码定位**：全文 `Reducer::identity` / `Reducer::needs_bisection` / `Reducer::Reduce` / `Reducer::combine` / `Reducer::post_op` 等记号是**文档占位符**，描述"该算子应该提供什么"；**不要求在 C++ 代码里真的存在 `Reducer` 类型**。
>
> Ascend op 仓的常态是"一算子一份独立 kernel 类"，每个算子（reduce_max / reduce_sum / ...）实现 kernel 时，把文档里的占位符**直接替换**为该算子的具体常量 / API：
>
> | 占位符 | reduce_sum 算子里写成 | reduce_max 算子里写成 |
> |---|---|---|
> | `Reducer::identity` | `0.0f` | `-INFINITY` |
> | `Reducer::needs_bisection` | `true` | `false` |
> | `Reducer::is_fast_path` | `true`（纯 sum，无 pre_elewise） | `true`（pad_value=−inf=identity） |
> | `Reducer::Reduce<Pattern>(...)` | `AscendC::ReduceSum<...>(...)` | `AscendC::ReduceMax<...>(...)` |
> | `Reducer::combine(a,b)` | `a + b` | `AscendC::Max(a, b)` |
> | `if constexpr (Reducer::needs_bisection) {...} else {...}` | 只保留 `if` 分支，`else` 整段删 | 只保留 `else` 分支，`if` 整段删 |
>


**接口**：

| 接口 | 类型 | 说明 |
|------|------|------|
| `identity` | TmpT 标量 | cacheBuf 初值（两路通用）、partial chunk 待清段填充、空 R 兜底 |
| `combine(a, b)` | TmpT × TmpT → TmpT | 必须结合律 + 交换律 |
| `pad_value` | InputT 标量 | DataCopyPad 行尾 padding 填充值（= identity 在 InputT 下的表示） |
| `post_op(acc)` | TmpT → OutT (可选) | reduce 完成后逐 A entry 后处理（如 mean 的 ÷R_total） |
| `empty_r_output_value` | OutT 标量（按目标 buf dtype 取对应位模式）| **EMPTY_R 模板 reduce 输出的固化值（§十二）**，多数 reducer = identity；**mean 例外 = NaN**（空 R 时 reduce 元素数=0，`mean = 0/0 = NaN`，与 numpy 一致；固化为常量省一步 post_op 乘法）。目标 buf 由 has_post_elewise 决定：有 post-elewise 时写 fp32 tmpBuf（取 fp32 NaN / fp32 0 等），无 post-elewise 时直接写 D_T outBuf（取 D_T NaN / D_T 0 等）。|
| `needs_bisection` | bool 编译期常量 | 控制 cacheBuf 的用法：**true 做缓存树**（Phase A/B 二分累加，cacheCount 层）；**false 做临时缓存**（单一线性累加器，仅前 `aTotal` lane 实际使用） |
| `is_fast_path` | bool 编译期常量 | 算子级分类：`pre_elewise(pad_value)` 在 fp32 视图下是否等于 `identity`。**true → Fast**，DataCopyPad 写出的行 pad 区经 pre_elewise 后等价 identity，不需要 `ClearInnerBurstTailPadVf`；**false → Generic**，必须显式清。详见 §11.0.2 / §11.3 |

**已验证 reducer 一览**：

| reducer | identity | combine | pad_value | post_op | empty_r_output_value | needs_bisection | 备注 |
|---|---|---|---|---|---|---|---|
| sum  | 0 | + | 0 | — | 0 | **true**  | fp 灾难性抵消（int 走同架构） |
| mean | 0 | + | 0 | `× invRTotal` | **NaN** | **true**  | 同 sum；invRTotal 走 TilingData；空 R 直接 Duplicate NaN |
| max  | dtype::lowest()  | max  | dtype::lowest()  | — | dtype::lowest() | false | bf16/fp16 的 `−inf` 需 bit 模式直构 |
| min  | dtype::highest() | min  | dtype::highest() | — | dtype::highest() | false | 同上 |
| prod | 1 | × | 1 | — | 1 | false | fp ULP 漂移有界 Nε，naive 可接受 |
| any  | false | OR  | 0 | — | false | false | bool = uint8，BS_INPUT=32 |
| all  | true  | AND | 1 | — | true | false | 同上 |

> **needs_bisection 规则**：算子在开发时一次性指定 needs_bisection，**该算子所有 dtype 共用同一路径**（例如 sum 算子 fp32 / fp16 / int32 都设置needs_bisection=true；prod 算子 fp32 / int32 都设置needs_bisection=false）, 不做 per-dtype 分叉。


**注意事项**：

1. **fp sum / mean 累加结合律**：严格不满足，工程上认了；二分树顺序差异可能造成 ULP 级误差。max/min/prod/any/all/int sum 严格满足结合律。
2. **any/all 的 bool 存储**：CANN 中 bool = uint8 / 1B，BS_INPUT=32（不是 16/8）。

### 1.4 Infershape

详见 [[reduce-op-infershape-design]]。要点：

- axes 解析与本文 §1.1 完全一致（空 axes → `[0..rank-1]`；越界 / 重复 axes 同步报错）
- `keep_dims` OPTIONAL 时按 `op_def .Bool(default)` 兜底，不要 `OP_CHECK_NULL`
- unknown rank 透传 `SetUnknownRank`
- 空 tensor 不在 infershape 端短路（output shape 自然带 0 维，由本文 §十二 tiling / kernel 端处理）

---

## 二、整体思路

### 2.1 两条核心规则

1. **UB 视角只剩 AR / RA**：
   通过 `DataCopyPad`，对于一组固定的"外层 loop 变量"，GM → UB 一次性把"从某 A 轴切分点之后所有 A 轴"与"从某 R 轴切分点之后所有 R 轴"全部装入。

   **关键约定（UB 是 bundled layout，不镜像 GM 顺序）**：内层所有 A 轴聚成一段 `A_bundle`、内层所有 R 轴聚成一段 `R_bundle`，由 DataCopyPad 的 srcStride / blockCount 实现"转置"装入。bundle 的内外顺序由 pattern 尾轴类型决定：

   - **tail R**（偶数轴 pattern）：UB = `[A_bundle 在外, R_bundle 在内]`，最内 R 是 burst 尾轴，按 block 对齐 padding
   - **tail A**（奇数轴 pattern）：UB = `[R_bundle 在外, A_bundle 在内]`，最内 A 是 burst 尾轴，按 block 对齐 padding

   举例（pattern `A0R0A1R1` (ARAR)，aSplit=A1，rSplit=R0）：UB = `[A1.i, R0.i × R1_align]` —— A1 在外、R0 与 R1 聚在内、R1_align 是 burst 尾。

   装入 UB 后只看尾轴的类型：尾 R → 视为 `AR`；尾 A → 视为 `RA`。这两种情况是 Reduce / combine / 缓存树寻址唯一需要区分的。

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

aLoop 维度（A0, A1, A2.o 三维 fuse 进 aLoopIdx，§六）
rIdx 维度（R0.o 单维，扁平进 rLoopCntTotal，§7.2）
合计 2 层外层 loop：aLoop + rIdx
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
    // 是否走空 tensor 模板（A 有 0 或 R 有 0，详见 §十二）；为 1 时 isTailR 不读
    ASCENDC_TPL_BOOL_DECL(isEmptyTensor, 0, 1),
    // 尾轴是否 R 轴。1 → UB 内是 AR (尾 R)；0 → UB 内是 RA (尾 A)
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1),
);

ASCENDC_TPL_SEL(
    // normal 模板：两种 tail 类型
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 0),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0, 1),
    ),
    // 空 tensor 模板：isTailR 固定 0（kernel 不读）
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(isEmptyTensor, 1),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0),
    ),
);
```

共 **2 个 bool**，TPL_SEL 拆两组（normal 2 个组合 + empty 1 个组合 = 3 个 tilingkey）。

- `isEmptyTensor == 0` → 走 normal 模板（§五 ~ §11.5）
  - `isTailR == 1` → 偶数轴 pattern（AR / ARAR / ARARAR / ARARARAR）
  - `isTailR == 0` → 奇数轴 pattern（ARA / ARARA / ARARARA / ARARARARA）
- `isEmptyTensor == 1` → 走空 tensor 模板（§十二）
  - EMPTY_A / EMPTY_R 共用同一份 tilingkey 与 kernel `.h`，靠 `usedCoreNum` 在 kernel 内区分

Kernel 入口：

```cpp
template <bool isEmptyTensor, bool isTailR>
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
> 如果实测显示外层调度代码因 axisNum 分支导致 icache miss 显著，再把 axisNum 进 tilingkey 也合理。后续优化。

---

## 四、TilingData 设计

> 本节示例 struct 对所有 reduce 算子通用（包括 sum/mean/max/min/prod/any/all）。

```cpp
struct ReduceNormalGenericTilingData {
    // ─── pattern 描述 ───
    int32_t axisNum;                  // 2~9
    int64_t axisShape[9];             // 合轴后每根轴的 size
    int64_t axisStride[9];            // 每根轴的 GM stride（按 element 计）
    // axisType[i] 不需要：i 偶 → A，i 奇 → R（A 起头 + 严格交替）

    // ─── 多核切分（normal 模板：外层 A loop 全部 fuse 成一根线性计数，按 coreNum 均匀分核） ───
    int64_t aLoopCntTotal;            // ∏(outer A 整根) × aSplitChunkCnt
    int64_t aSplitChunkCnt;           // CeilDiv(axisShape[aSplitAxisIdx], aUbFactor)
    int64_t aBigCoreLoopCnt;          // 前 aBigCoreCnt 个核处理的块数（= aSmallCoreLoopCnt + 1）
    int64_t aSmallCoreLoopCnt;        // 其余核处理的块数（= aLoopCntTotal / coreNum，floor）
    int32_t aBigCoreCnt;              // 大核个数（= aLoopCntTotal % coreNum）
    int32_t usedCoreNum;              // 实际使用核数（aSmallCoreLoopCnt>0 ? coreNum : aBigCoreCnt）

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx;            // UB 内被切分的 A 轴下标
    int32_t rSplitAxisIdx;            // UB 内被切分的 R 轴下标
    int64_t aUbFactor;                // valid（A 维实际 reduce 元素数）
    int64_t aUbFactorAlign;           // padded（UB 行 stride）：aSplit==LastA && !isTailR 时 = CeilAlign(aUbFactor, BS) ；否则 = aUbFactor
    int64_t rUbFactor;                // valid（R 维实际 reduce 元素数）
    int64_t rUbFactorAlign;           // padded（UB 行 stride）：rSplit==LastR && isTailR 时 = CeilAlign(rUbFactor, BS) ；否则 = rUbFactor
    int64_t innerAProd;               // 实际数据元素数 = ∏ axisShape[i > aSplitAxisIdx, A 类型]（未补）
    int64_t innerAProdAlign;          // UB 占用元素数 = 最内 burst-tail A（若 aSplit < LastA）按 BS CeilAlign 后的乘积
    int64_t innerRProd;               // 实际数据元素数 = ∏ axisShape[i > rSplitAxisIdx, R 类型]（未补）
    int64_t innerRProdAlign;          // UB 占用元素数 = 最内 burst-tail R（若 isTailR 且 rSplit < LastR）按 BS CeilAlign 后的乘积

    // ─── 外层 R loop 扁平化 ───
    int64_t rLoopCntTotal;            // = ∏(外层 R 轴 size) × CeilDiv(axisShape[rSplitAxisIdx], rUbFactor)
                                      //  外层 R loop 总迭代数（needs_bisection=true 时同时作为二分树范围）
    // bisectionPos / bisectionTail / cacheCount 由 kernel 从 rLoopCntTotal 现算（仅 needs_bisection=true）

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
- `aLoopCntTotal` 把"所有外层 A 整根 + aSplit 的 outer chunk 数"扁平为一根线性循环，多核按它分大小核（详见 §六）；与 `rLoopCntTotal` 形成对称（一个分核、一个驱动 cache tree）。
- `aSmallCoreLoopCnt == 0` 等价于 `aLoopCntTotal < coreNum` 的稀疏情形，此时只有前 `aBigCoreCnt` 个核工作。
- `aUbFactor` / `rUbFactor` 是 **valid（实际元素数）** 字段，`aUbFactorAlign` / `rUbFactorAlign` 是 **padded（UB 行 stride）** 字段：当 split 轴本身就是 burst tail（tail-A 下 `aSplit==LastA` / tail-R 下 `rSplit==LastR`）时，valid 与 padded 可能不等（DataCopyPad 在 UB 上按 32B 取整占行），必须分别存；其它情况 split 轴是外层 chunk count，两者相等。`innerAProd` / `innerRProd`（actual）vs `innerAProdAlign` / `innerRProdAlign`（padded，含最内 burst-tail 轴 CeilAlign）是同一组对偶。所有 ×Align 字段用于"UB 占用预算 / UB 行 stride / DataCopyPad `srcStride` / ReduceSum 内层 srcShape / kernel `totalElems`"；所有 actual 字段用于"GM 步距 / valid 元素数 / partial chunk 触发条件 / ClearInnerBurstTailPadVf 清零范围"。host 在 §5.1.2 / §5.2 的 climb 里并行算两套，kernel 直接读对应字段。
- `rLoopCntTotal` 把所有外层 R loop 与内层 R UB loop **拍扁成一根线性循环**，二分累加挂一棵缓存树（详见 §七.2 与 [[reduce-bisection-algorithm]]）。
- `cacheBufUbSize` 固定 16KB；其余 UB 字段由 [[reduce-ub-partition-rules]] 推出。
- Reducer 可能要求扩展若干 TilingData 字段（如 mean 的 `float invRTotal` = 1/R_total，host 端预算好以避免 kernel 除法），由具体算子的 reducer policy 类决定；不影响通用 layout。
- **所有 reduce 算子共享同一份 TilingData layout**：`cacheBufUbSize = 16 × 1024` 在两路（needs_bisection=true / false）算子上都保留，差异只在 kernel 内 cacheBuf 的用法（缓存树 vs 临时累加器）。
- **空 tensor 模板复用同一份 layout**（详见 §十二）：host 端填以下字段，其余字段填 0、kernel 不读。

  | 字段 | EMPTY 下语义 |
  |---|---|
  | `usedCoreNum` | EMPTY_A: `0`；EMPTY_R: §12.3.3 算出 |
  | `axisShape[0]` | aTotal（合所有 A 轴）|
  | `aUbFactor` | §12.3.3 算出的实际单 chunk 大小 |
  | `aLoopCntTotal` | 总 chunk 数 = `CeilDiv(aTotal, aUbFactor)`（视 outerAProd=1、故 = aSplitChunkCnt，与 §6.1 公式同型；host 端调度信息，**kernel 不直接读**，已体现在 aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt）|
  | `aSplitChunkCnt` | 同 `aLoopCntTotal`（kernel 不读）|
  | `aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt` | §12.3.3 算出 |
  | `postReduceUbSize` | postIn / outBuf 单路字节数 |
  | `tmpBufUbSize` | fp32 单路字节数（N_tmp > 0 时）|

  字段类型与 normal 一致（不另开 struct）；kernel 通过 `aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt / aUbFactor / aTotal` 直接算 aStart/aEnd（参 §12.3.5）。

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
| `postInBuf` 额外槽 | `N_post_extra` 路 | D_T | 不开 | `N_post_extra × aTotal × sizeof(D_T)` |

- postInBuf 默认复用 preInBuf 物理槽（reduce 后 preIn 不再使用，槽可让出）。
- 设 `N_post_alive` = postIn 同时存活节点最大数；当 N_post_alive 超过 preIn 物理槽数 `N_pre_slots = DB × N_pre_reuse + N_pre_parallel` 时，差额 `N_post_extra = max(0, N_post_alive − N_pre_slots)` 必须额外申请。多数算子 N_post_extra = 0。
- 复用前提（每路）：`postReduceUbSize ≤ preReduceUbSize`，保证物理槽足够大。
- `N_pre_reuse / N_pre_parallel / N_out / N_post_extra` 由具体 reduce 算子的前置/后置 elewise 依赖图决定，normal 骨架视为可配置常量。


#### 5.0.2 关键容量约束

```
ubAvailable     = ubSize - cacheBufUbSize           // 先扣固定 16 KB
cacheBufUbSize  = 16 × 1024                          // 固定，不分 needs_bisection
```

> **`Reducer::needs_bisection` 不影响 UB 分配**——cacheBuf 在needs_bisection=true/false都固定占 16 KB。false 路径下 cacheBuf 用作临时累加器（只读写前 `aTotal` lane），§7.3 GetCacheID / DoCaching / cacheLevelStride 路径短路、§5.0.2 cacheBuf 硬约束（cacheCount > 1）vacuous，但物理 buffer 仍存在、不收回。这样 §5.0.3 预算公式、r.i_max 反解、§5.3 扩 A 上限 在两路完全一致，与 reduce_sum 同 layout。

**cacheBuf 硬约束**（每层缓存树占用累加 ≤ 总容量，**仅 needs_bisection=true 算子需要校验**）：

```
cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize
其中 cacheCount = log₂(bisectionPos) + 1 = ⌊log₂(rLoopCntTotal)⌋ + 1
     bisectionPos = FindNearestPower2(rLoopCntTotal)
```

> ⚠ 与 [[reduce-ub-partition-rules]] §3.4 单 A 轴形式的差别：normal 模板下 A_bundle 含多根 A 轴，缓存树每层存的是 reduce 之后的 A_bundle 全部元素（`aUbFactorAlign × innerAProdAlign` 个 fp32），公式必须乘 `innerAProdAlign`。极小尾 A（如 fp16 + LastA=3）下两者差异显著。

> ⚠ 精确占用：cacheBuf 每层实际占用 = `levelStride × sizeof(float)`，其中 `levelStride = CeilAlign(aUbFactorAlign × innerAProdAlign, blockSize/sizeof(float))`（见 §7.3.3）。当 `aUbFactorAlign × innerAProdAlign` 已是 fp32 BS（=8）的倍数时（常态），levelStride == aUbFactorAlign × innerAProdAlign，上式等价精确预算；仅 AR + A bundle=1 等极小 A 场景，levelStride 会向上对齐到一个 block（最多 7×4B 放大）。需要精确预算时改用 levelStride。

**为什么 cacheBufUbSize 固定取 16KB**（**仅 needs_bisection=true 算子相关**）：硬约束 `cacheCount × MAX_INNER_A_BYTES ≤ cacheBufUbSize` 是设计该常量的出发点。`MAX_INNER_A_BYTES` 取 §5.1.1 的 `MAX_INNER_A_INIT`（cacheLineSize，Ascend950 = 512 B）；则 16 KB 可承载 `cacheCount_max = 16 × 1024 / 512 = 32` 层缓存树，对应 `rLoopCntTotal ≤ 2³² ≈ 4.3 × 10⁹`。支持的单输入大小肯定超过64GB，足够覆盖所有场景。

#### 5.0.3 预算不等式（统一抽象形式）

§5.1/§5.2 "先切 A、再反解 R" 的预算基础（§5.4 给详细推导）：

```
unit   = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign   // 一路 preIn 内层 padded 元素数
aTotal = aUbFactorAlign × innerAProdAlign                            // 一路 outBuf / postIn 元素数（R 已 reduce）

  (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) × unit          // preIn 复用槽 × DB + 并行槽
+ 2 × sizeof(float) × unit                                          // tmpBuf 主+尾
+ N_out × sizeof(D_T) × aTotal                                      // outBuf
+ N_post_extra × sizeof(D_T) × aTotal                               // postIn 额外槽（多数算子为 0）
≤ ubAvailable                                                       // ubAvailable = ubSize − cacheBufUbSize
```


§5.2 反解 r.i 时把上式拆成两个常量：

```
bytesPerRElem = (DB × N_pre_reuse + N_pre_parallel) × sizeof(D_T) + 2 × sizeof(float)
aOnlyBytes    = (N_out + N_post_extra) × sizeof(D_T) × aTotal     // outBuf + postIn 额外槽合并（均为 A-only）

r.i_max       = (ubAvailable - aOnlyBytes) / (aTotal × bytesPerRElem)
```

`r.i_max` 即 §5.2 Step 2a 中 R 维 padded 元素数上界。N_post_extra 由 §5.0.5 依赖图分析得出，多数算子为 0（postIn 路数 ≤ preIn 槽数）。

#### 5.0.4 tilingdata 字段对照

| 字段 | 含义 | 计算 |
|------|------|------|
| `preReduceUbSize` | 单路 preIn 字节 | `CeilAlign(unit × sizeof(D_T), blockSize)` |
| `postReduceUbSize` | 单路 postIn / outBuf 字节（默认复用 preIn 物理槽）；若 N_post_extra > 0，额外总占用 = `N_post_extra × postReduceUbSize` | `CeilAlign(aTotal × sizeof(D_T), blockSize)`；A=1 时至少 `N_out × blockSize` |
| `tmpBufUbSize` | 单份 tmpBuf 字节 | `CeilAlign(unit × sizeof(float), blockSize)` |
| `cacheBufUbSize` | cacheBuf 字节数 | 固定 `16 × 1024 = 16 KB` |

> N_post_extra 不进 TilingData（kernel 不感知，物理 buffer TQue 声明见 §九）。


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
| count_all | 链路最后 | 使用时 invert_std_all 已释放 | 复用 invert_std_all 的槽 |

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

共 **9 份物理 buffer**（preIn 4 + tmpBuf 2 + outBuf 2 + cacheBuf 1）。本例 N_post_alive=2 ≤ N_pre_slots=4，N_post_extra=0。`N_pre_reuse=1, N_pre_parallel=2, N_out=2, N_post_extra=0` 代入 §5.0.3 的预算不等式即可反解 `r.i_max`。

**如何套用到其他算子**：
1. 写出 reduce 输入的依赖树（reduce 前 elewise 计算图）
2. 标出每根 preIn 的"用完时刻"，相邻不冲突的可以共用物理槽 → `N_pre_reuse`
3. 标出同时存活的 preIn 路数 → `N_pre_parallel`
4. 主链路（驱动 MTE↔V 流水的那一路）开 DB
5. reduce 后的 postIn 默认复用 preIn 槽，只需校验 size 不超
6. 输出路数 = `N_out`，不开 DB
7. postIn 并行存活数 `N_post_alive` 与 preIn 槽数 `N_pre_slots = DB × N_pre_reuse + N_pre_parallel` 比较，差额 `N_post_extra = max(0, N_post_alive − N_pre_slots)`（多数算子为 0）

### 5.1 Step 1：定 `aSplitAxisIdx` 与 `aUbFactor`

> 本节"几何反解"**reducer-agnostic**：公式中的"padding 占用"仅算字节数，填充值由 [[#1.3 Reducer 抽象|§1.3]] `pad_value` 决定。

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
    atmp = MAX_INNER_A_INIT_ELEM;              // tail A, 为了保证搬运性能，atmp不能再降
}
```

> **关于 cacheBuf 溢出的边界**（**仅 needs_bisection=true 算子相关**）：fp16/bf16 取 256 时，cacheBuf 单层 = 256 × sizeof(float) = 1024B；16KB / 1024B = 16 层，对应 rLoopCnt 上限 2¹⁶ ≈ 65536。这个量级几乎不会触发——R 一旦真到这么大，本来就该走 group 模板。

为什么 tail R 要带 `CeilDiv(totalA, coreNum)` 下界、tail A 不需要：

- tail R 时，aSplit 默认从 LastA 起步，`aSplitChunkCnt = CeilDiv(totalA_lastA, aUbFactor)`。若 atmp=128 但 totalA=200，aSplitChunkCnt=2 → aLoopCntTotal=2，只用 2 核。压低 atmp 为 `CeilDiv(totalA, coreNum)` 可分更多核。
- tail A 时，为了保证搬运性能burstlen不能太小。

#### 5.1.2 由 `atmp` 计算 `aSplitAxisIdx` 与 `aUbFactor`

从最内 A 轴向外移动 aSplit、每轮整根吸入 inner bundle（本文称 **climb**），凑出 `aUbFactor × innerAProdAlign ≈ atmp`。

**关键点（DataCopyPad 的 UB 占用语义）**：blockLen（每行有效字节数）**本身可以非 block 对齐**——GM 端按 1B 自由读取；但**在 UB 上，每行实际占用按 block 对齐**取整，剩余字节由 MTE 补 padding。举例：fp16 下 burstlen 描述 10 个元素 = 20B 有效数据，UB 上仍然占用一整个 block = 32B。

所以做 **UB 占用预算**时，每"行"（burst 尾轴方向）字节数必须用 `CeilAlign(bytes, blockSize)`；这意味着当最内 A 整根被吸进 inner bundle（这时它构成 burst 尾轴或被尾轴的对齐裹挟）时，要按 block 对齐后的大小累乘进 `innerAProdAlign`，预算才不会算少。同时并行维护 `innerAProd`（未补）记录数据真实元素数。

```cpp
innerAProd      = 1;     // actual（未补）
innerAProdAlign = 1;     // padded（含 LastA CeilAlign）
aSplit = LastAAxisIdx();                              // 最大偶数下标（合轴后 A 起头严格交替，偶=A，奇=R）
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

> 本节同 §5.1，"几何反解"**reducer-agnostic**；填充值由 [[#1.3 Reducer 抽象|§1.3]] `pad_value` 决定。

Step 1 已定下 `aUbFactorAlign × innerAProdAlign`（记为 `aUnit`，UB 内 A 维 **padded** 占用元素数）。先用 UB 预算反解"UB 内 R 维总元素数上界 `r.i_max`"，再从最内 R 向外走找切分点。完全镜像 §5.1.2 的 A 端逻辑——同样并行维护 `innerRProd`（actual）与 `innerRProdAlign`（padded）。

```cpp
// Step 2a：UB 预算反解 r.i_max（R 维 padded 总元素数上界）
int64_t aUnit         = aUbFactorAlign * innerAProdAlign;
int64_t aOnlyBytes    = (N_out + N_post_extra) * aUnit * sizeof(D_T);   // outBuf + postIn 额外槽（reduce 后只剩 A）
int64_t bytesPerRElem = (DB * N_pre_reuse + N_pre_parallel) * sizeof(D_T)
                      + 2 * sizeof(float);                              // preIn 各槽 + tmpBuf 主+尾
int64_t r_i_max       = (ubAvailable - aOnlyBytes) / (aUnit * bytesPerRElem);  // 向下取整

// Step 2b：从最内 R 向外走，整根能装下就吸进 inner bundle
innerRProd      = 1;
innerRProdAlign = 1;
rSplit = LastRAxisIdx();                              // 最大奇数下标（合轴后 A 起头严格交替，偶=A，奇=R）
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

// Step 2c-1: 切多 chunk 时 valid 必须 FloorAlign（让每 chunk 都按 block 走 burst）
if (isTailR && rSplit == LastRAxisIdx() && rUbFactor < axisShape[rSplit]):
    rUbFactor = FloorAlign(rUbFactor, blockSize / sizeof(D_T));
    if (rUbFactor == 0) return TILING_FAIL;   // 连一个 block 都装不下
// rUbFactor == axisShape[rSplit]（全载、单一 chunk）时跳过 FloorAlign：
//   单 chunk 不存在"chunk 之间对齐"问题，FloorAlign 反而会在 R < blockSize
//   时把 rUbFactor 打成 0（如 fp16 + R=8：FloorAlign(8, 16)=0）。

// Step 2c-2: 不论是否切 chunk，只要 rSplit 自身是 burst tail，
//   UB 行 stride 必须 padded → rUbFactorAlign 兜底；其它情况退化为 rUbFactor
if (isTailR && rSplit == LastRAxisIdx()):
    rUbFactorAlign = CeilAlign(rUbFactor, blockSize / sizeof(D_T));
else:
    rUbFactorAlign = rUbFactor;
//   FloorAlign 已生效时 CeilAlign 幂等，结果与 rUbFactor 相等；
//   真正起作用的是「全载 + 非对齐 axisShape」分支（valid != padded）。
//   遗漏此步会导致每行错位 (CeilAlign-rUbFactor) 个元素累加，详见 [[reduce-design-pitfalls]] #10。
```

预算不等式的完整 5 类形式见 §5.4；`ubAvailable = ubSize - cacheBufUbSize`（先固定扣 16KB 缓存树）。postInBuf 默认复用 preIn，未单列。

几种典型走向：

- **多 R 轴（ARAR / ARARA / …）且最内 R 较小**：while 自然向外吸 R，rSplit 外移；最后 rUbFactor 落在某根更外的 R 上。
- **单 R 轴 + R 较大**：while 立即退出（没有更外 R），rSplit = 最内 R，`rUbFactor = r.i_max`。
- **所有 R 全载（rSplit 已是最外 R 且仍能装下）**：UB 还有余量 → §5.3 回头扩 A。
- **r.i_max < 1**：A 端取得过满，回 §5.1 缩 atmp 一档（如 fp16 256→128）重试。
- **tail R + 最内 R × sizeof(D_T) < blockSize**：分两种子情形：
  - **有更外 R**（rSplit 可外移）：CeilAlign 后 innerRProdAlign 已吃下一个 block，rUbFactor 由更外 R 给出。
  - **单 R 轴**（rSplit == LastR 且无更外 R）：rUbFactor 直接取整根 R（`= axisShape[rSplit]`），跳过 FloorAlign（见 Step 2c-1 守卫条件 `rUbFactor < axisShape[rSplit]`）。
  - 若连一个 block 都装不下、且无更外 R 兜底，tiling 返回 FAIL 交 group 模板。
- **rUbFactor == axisShape[rSplit] 且 axisShape[rSplit] 非 block 倍数**（如 fp32 + R=1099）：rUbFactor 保留 valid 值 1099；Step 2c-2 把 `rUbFactorAlign = CeilAlign(1099, 8) = 1104`。kernel UB 行步距、ReduceSum 内层 srcShape、`totalElems`、`MergeTmpBufVf` 的 UB 行步距全部走 1104；valid 元素数（GM 步距、partial chunk 触发条件、清零范围）走 1099。两者必须分开用，遗漏会按行累计错位（[[reduce-design-pitfalls]] #10）。

> **关于 burst 尾轴对齐**（DataCopyPad 语义）：GM 侧 blockLen 可非 block 对齐，但 UB 行占用按 block 取整。所以预算里 burst 尾轴方向必须按对齐后字节计——A 端在 §5.1.2 用 `CeilAlign`，R 端在此处对最内 R 同样 `CeilAlign`，对未外移的 rUbFactor 用 `FloorAlign`（取"对齐后能装下的最大 R 元素数"）。

### 5.3 Step 3：R 全载后扩 A

> 本节同 §5.1 / §5.2，"几何反解"**reducer-agnostic**；填充值由 [[#1.3 Reducer 抽象|§1.3]] `pad_value` 决定。

> ⚠ 反解新 a 上界时一定要用 **`FloorDiv` / `FloorAlign`**，避免 CeilAlign 把 `aTotal × bytesPerRElem` 推到 ubAvailable 之上。这一点与 [[reduce-ub-partition-rules]] §4.2 Step 3 / §7 表中"R 全载分支用 FloorAlign"一致，本算子也按这条执行。

若 `rUbFactor == axisShape[rSplit]` 且 rSplit 已经在最外 R（即所有 R 轴都全载进 UB），UB 还有余量，回头扩 A：

```cpp
if (rUbFactor == axisShape[rSplit] && 没有更外 R 轴):
    // R 端占用已固定，将 rPaddedElems 代回 §5.0.3 不等式，对 aTotal 提公因式解上界
    //   rPaddedElems = rUbFactorAlign × innerRProdAlign
    //   coeff = rPaddedElems × ((DB×N_pre_reuse+N_pre_parallel)×sizeof(D_T) + 2×sizeof(float))
    //         + (N_out+N_post_extra)×sizeof(D_T)
    //   → aTotal ≤ ubAvailable / coeff                     // 向下取整
    atmp_new = SolveAFromUbBudget(rUbFactorAlign, innerRProdAlign); // = ubAvailable / coeff
    atmp_new = min(atmp_new, ∏ 所有 A 轴 size);
    // ★ cacheBuf 硬约束（仅 needs_bisection=true 算子需要）：R 全载即 cacheCount=1，
    //   aTotal ≤ cacheBufUbSize / sizeof(float)。不钳制会 cacheBuf 溢出（详见下方注意事项 / [[reduce-design-pitfalls]] #12）
    atmp_new = min(atmp_new, cacheBufUbSize / sizeof(float));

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

        // ⚠ atmp_new 是 aTotal = aUbFactorAlign × innerAProdAlign 的预算上限，反推
        //   aUbFactor 时**按 aSplit 位置二选一**：
        //     burst-tail（tail-A 下 aSplit==LastA / tail-R 下 rSplit==LastR）→ FloorAlign 到 bsElem
        //     非 burst-tail（中间 / 外层 A）→ 直接用原值，不 FloorAlign
        //   见下方 line 682 注意事项。
        aTotalUb = min(atmp_new / innerAProdAlign, axisShape[aSplit])
        if (aSplit == LastAAxisIdx() && !isTailR):
            // burst-tail 切分轴：FloorAlign
            aFloor = FloorAlign(aTotalUb, blockSize / sizeof(D_T))
            if (aFloor == 0) return TILING_FAIL;     // UB 不够装最小 1 个 block
            aUbFactor      = aFloor
            aUbFactorAlign = CeilAlign(aFloor, blockSize / sizeof(D_T))
        else:
            // 非 burst-tail 切分轴（中间 / 外层 A）：aUbFactor 是 chunk 计数、不进 blockLen，不 FloorAlign
            aUbFactor      = aTotalUb
            aUbFactorAlign = aTotalUb
```

注意：
- 扩 A 时 aSplit 可能外移，`innerAProdAlign` 变大。**（仅 needs_bisection=true 算子）伪码 `★` 那步必须显式钳制 `atmp_new`**：把 cacheBuf 硬约束 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize`（见 [[reduce-ub-partition-rules]] §3.4）当成 `atmp_new` 的第三条上界；R 全载 cacheCount=1 简化为 `atmp_new ≤ cacheBufUbSize / sizeof(float)`（fp32 cacheBuf=16KB 时 = 4096 lane）。**不要依赖"innerAProdAlign 一般是 1"的直觉**——tail-A 深 pattern + 小 innerA 轴（如 ARA + A1=2 → CeilAlign(2, 8)=8）下 `innerAProdAlign` 会被 BS 对齐放大若干倍，aTotal 容易冲过单层上限；不显式钳制就会 cacheBuf 溢出，写到相邻 buffer 上，多核 reduce 结果错乱（典型现象：**每核 cacheBuf 前 4096 lane 对应的输出正确、后续全错**，详见 [[reduce-design-pitfalls]] #12）。
- rUbFactor 不动，所以 R 的 MTE burst 不受影响。
- **`FloorAlign` 仅作用于 burst-tail 切分轴**（tail-A 下 `aSplit==LastA` / tail-R 下 `rSplit==LastR`），是性能优化：避免 HW `rightPadding` 慢路径、避免 padded 行多算 `padValue` lane、保持 UB row stride 与 blockLen 一致；HW `DataCopyPad` 本身不强制此约束（支持任意 blockLen + rightPadding）。**非 burst-tail 切分轴**（中间 / 外层 A）`aUbFactor` 是 chunk 计数、不进 `blockLen`，**完全不需要 FloorAlign**——直接用反推的 `aTotalUb` 即可。无条件 FloorAlign 会在 `aTotalUb < bsElem` 时（典型：`atmp_new=460 / innerAProdAlign=64 = 7 < bs=8`，源自 LastA 被吸入 innerAProdAlign 后商落入 (0, bsElem) 区间）误判 TILING_FAIL 或留下 aUbFactor / aUbFactorAlign 不自洽的 part 状态，导致 unit 暴增 → UB 溢出 → MTE 越界。
> **⚠ 扩 A 与多核并行度的紧张关系**：
>
> 扩 A 把 `aUbFactor` 顶到 `min(a_max_ub, ∏totalA)` 后，`aSplitChunkCnt = CeilDiv(axisShape[aSplit], aUbFactor)` 会被压缩；
> 当外层 A 不够多时，`aLoopCntTotal = ∏(outer A) × aSplitChunkCnt` 也随之降低，多核并行度下降。
>
> 典型情形（coreNum=56, fp32, K=8, a_max_ub ≈ 1160，单 A 轴 totalA = axisShape[aSplit]）：
>
> | totalA | aUbFactor（扩 A 后） | aSplitChunkCnt | aLoopCntTotal | usedCoreNum |
> |---|---|---|---|---|
> | 56 | 56 | 1 | 1 | 1 |
> | 1024 | 1024 | 1 | 1 | 1 |
> | 4096 | 1160 | 4 | 4 | 4 |
> | 65536 | 1160 | 57 | 57 | 56 |
>
> 只有 `totalA ≥ coreNum × a_max_ub`（本例 fp32+K=8 时约 65K）才能用满核；中等 totalA（几百到几千）只用少数核——
> **设计上"优先吃满 UB 一次性算完"，避免多核切碎后每核都要二次 chunk**。
>
> 如果 profiling 发现中等 totalA 多核更优，可以在 §5.3 顶部对 `atmp_new` 加一道二次钳制（**非第一版必需**）：
> ```
> atmp_new = min(atmp_new, max(MAX_INNER_A_INIT_ELEM, CeilDiv(totalA, coreNum)))
> ```
> 这会把扩 A 上限压回"每核至少分到一个 cacheline 的 A"，让 usedCoreNum 不被极端拉低。

### 5.4 UB 占用反解公式（完整参考）

§5.2 给出的是反解 rUbFactor 时用到的合并形式。完整 5 类预算复用 [[reduce-ub-partition-rules]] §4.2 的 budget 不等式：UB 占用按 **对齐后** 尺寸计（DataCopyPad 会自动 padding），把"一路 preIn 的内层 UB 行元素数"记作 `unit = aUbFactorAlign × innerAProdAlign × r.i × innerRProdAlign`，则：

```
DB × N_pre_reuse × unit × sizeof(D_T)                                // 复用槽 preIn
+ N_pre_parallel × unit × sizeof(D_T)                                // 并行槽 preIn
+ 2 × unit × sizeof(float)                                           // tmpBuf 主+尾
+ N_out × (aUbFactorAlign × innerAProdAlign) × sizeof(D_T)           // outBuf (reduce 后只有 A)
+ N_post_extra × (aUbFactorAlign × innerAProdAlign) × sizeof(D_T)    // postIn 额外槽（多数算子为 0）
≤ ubAvailable
```

> 关键点：`r.i` 取 rSplit chunk 长度（= rUbFactor）；`r.i × innerRProdAlign` 是单 A 行内 R 维 padded 元素数（含最内 R 的 CeilAlign），`aUbFactorAlign × innerAProdAlign` 是 padded A 占用。这样在极小尾 A 场景（如 axisShape=3）也不会少算 padding。

注：N_pre_reuse / N_pre_parallel / N_out / N_post_extra 由具体算子决定，泛化骨架里作为可配置常量。

> **⚠ 两套字段（`innerAProd` vs `innerAProdAlign`，`innerRProd` vs `innerRProdAlign`）的用途分工**（CPU 模拟验证中实际踩过的坑）：
> - **Align 字段（padded）** 用于：UB 占用预算 / UB 行 stride / DataCopyPad `srcStride` / `preReduceUbSize` / `tmpBufUbSize` / cacheBuf 硬约束 / **ReduceSum `srcShape` 中"内层 burst-tail bundle"维度**
> - **actual 字段（未补）** 用于：数据形状语义 / **CopyOut `blockCount`**（多轴 A_bundle 塌成单一行数）/ CopyIn 各轴 axisShape 拆分 / **ReduceSum `srcShape` 中"外层非 burst-tail bundle"维度** / 输出元素总数校验
> - **典型混淆**：fp32 + 最内 A axisShape=6 时 `innerAProdAlign` 含因子 8（CeilAlign）、`innerAProd` 含因子 6；差这 2 个元素就会让 CopyOut 多写或 ReduceSum 入参错。
> - **切在尾轴特例**（aSplit == LastA && !isTailR，或 isTailR && rSplit == LastR）：split 轴自身就是 burst tail，padding 由 `aUbFactorAlign` / `rUbFactorAlign` 承载（与 valid 字段 `aUbFactor` / `rUbFactor` 分别存）；此时 `innerAProd == innerAProdAlign == 1`（或 R 端同理，`innerRProd == innerRProdAlign == 1`），**actual 推不出 Align**——这就是必须双字段而非派生的根本原因。早期版本只在 A 端区分 valid/padded、R 端只有 `rUbFactor` 单字段，导致 tail-R + rSplit==LastR + 全载 + 非对齐 axisShape 场景下输出按多核分段间隔错位（详见 [[reduce-design-pitfalls]] #10）。

---

## 六、多核切分策略（normal）

外层 A loop 全部 fuse 成一根线性计数 `aLoopCntTotal`，多核按这根线性计数瓜分。所有外层 A 轴（idx < aSplitAxisIdx 的 A 类型）+ aSplit 的 outer chunk 数 都被压成 aLoop 线性空间的"维度"。

### 6.1 aLoopCntTotal

```cpp
int64_t aSplitChunkCnt = CeilDiv(axisShape[aSplitAxisIdx], aUbFactor);
int64_t outerAProd     = 1;
for (int k = 0; k < aSplitAxisIdx; k += 2)            // 只数 A 轴
    outerAProd *= axisShape[k];
int64_t aLoopCntTotal  = outerAProd * aSplitChunkCnt;
```

`aLoopCntTotal` 的线性编码（row-major，aSplit chunk 在最内）：

```
aLoopIdx = (((A_0_idx × axisShape[A_1] + A_1_idx) × ...) × axisShape[A_{m-1}] + A_{m-1}_idx) × aSplitChunkCnt + aSplitChunkIdx
```

其中 `A_0, A_1, ..., A_{m-1}` 是 aSplit 左侧的全部 A 轴（按 axis 位置外→内）。

### 6.2 大小核均衡分核

```cpp
int64_t aSmallCoreLoopCnt = aLoopCntTotal / coreNum;             // floor
int64_t aBigCoreCnt       = aLoopCntTotal % coreNum;
int64_t aBigCoreLoopCnt   = aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0);
int32_t usedCoreNum       = (aSmallCoreLoopCnt > 0) ? coreNum
                                                     : static_cast<int32_t>(aBigCoreCnt);
```

- 前 `aBigCoreCnt` 个核（blockIdx ∈ [0, aBigCoreCnt)）：处理 `aBigCoreLoopCnt` 个 aLoop
- 其余核（blockIdx ∈ [aBigCoreCnt, usedCoreNum)）：处理 `aSmallCoreLoopCnt` 个 aLoop
- blockIdx ≥ usedCoreNum 的核 idle

最大负载与最小负载相差 ≤ 1。`aLoopCntTotal % coreNum == 0` 时 `aBigCoreCnt = 0`、`aBigCoreLoopCnt == aSmallCoreLoopCnt`，所有核负载完全相等。

### 6.3 blockIdx → [aLoopStart, aLoopEnd)（kernel 端）

```cpp
int64_t aLoopStart, aLoopEnd;
if (blockIdx < aBigCoreCnt) {
    aLoopStart = blockIdx * aBigCoreLoopCnt;
    aLoopEnd   = aLoopStart + aBigCoreLoopCnt;
} else {  // 这里已通过 §11.2 入口的 if (blockIdx >= usedCoreNum) return 兜底
    aLoopStart = aBigCoreCnt * aBigCoreLoopCnt
               + (blockIdx - aBigCoreCnt) * aSmallCoreLoopCnt;
    aLoopEnd   = aLoopStart + aSmallCoreLoopCnt;
}
```

### 6.4 aLoopIdx → (各 A 轴 idx, aSplit chunk idx)

```cpp
int64_t aIdx[9] = {0};
int64_t rem = aLoopIdx;

int64_t aSplitChunkIdx = rem % aSplitChunkCnt;
rem                   /= aSplitChunkCnt;

// 从 aSplit 的左邻 A 向外侧依次拆（k 取 A 轴位置，步长 2 越过 R 轴）
for (int k = aSplitAxisIdx - 2; k >= 0; k -= 2) {
    aIdx[k]  = rem % axisShape[k];
    rem     /= axisShape[k];
}

int64_t a_off = aSplitChunkIdx * aUbFactor;
int64_t a_len = min(aUbFactor, axisShape[aSplitAxisIdx] - a_off);   // 自然覆盖尾块
```

`a_len < aUbFactor` 即"尾块"（aSplit 不被 aUbFactor 整除时最后一块 partial），处理与 §11 既有逻辑相同。

### 6.5 GM offset（合入 §8.1）

```cpp
int64_t gmBase = 0;
for (int k = 0; k < aSplitAxisIdx; k += 2)
    gmBase += aIdx[k] * axisStride[k];
gmBase += a_off * axisStride[aSplitAxisIdx];
// 加上 §8.1 外层 R loop 当前 idx 贡献
```

### 6.6 GM 端对齐

MTE / DataCopyPad 读写 GM 时**不要求 block 对齐**，GM 上可以按 1Byte 自由读写；多核写回时即使两核各占同一 32B 颗粒内的不同字节，硬件也会正确合并、不丢数据。**只有 UB 侧（行 stride、buffer 起始地址）才有对齐约束**，由 `aUbFactorAlign` 承担（见 §5.1.2）。所以 fused aLoop 切到任意位置都不需要额外 GM 对齐处理。

### 6.7 与 cache tree 的关系

每个 aLoopIdx 对应一棵独立 cache tree——外层 A 不同 idx 之间，cache tree 必须重新初始化（needs_bisection=true 时 `ClearCacheTree`（`__VEC_SCOPE__` 内 Duplicate(0.0f) + StoreAlign 清整块 cacheBuf），false 时 `InitCacheBufFlat`（Duplicate(identity) 仅覆盖前 aTotal 个 fp32 lane，剩余不动））。"一个 aLoopIdx 一棵树"是自然结构，§5.0.2 cacheBuf 硬约束 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize` 公式中不出现外层 A 因子。

---

## 七、外层 loop 与扁平化

### 7.1 外层 loop 顺序

嵌套结构两层：**aLoop（fused A 多核切分）→ 外层 R 扁平为 `rIdx`（含 rSplit chunk，见 §7.2）→ UB 内 CopyIn/Compute/Reduce**。A/R 不交错嵌套，保 cache tree 不变量；GM offset 由 `axisStride × idx` 累加得出，与 loop 顺序无关。

每个 aLoopIdx 编码一组 `(外层 A 多维 idx, aSplit chunk idx)`，多核按 §6.2 算大小核字段、§6.3 把当前核映射到 `[aLoopStart, aLoopEnd)`。Unravel 一次拿到所有外层 A 轴的当前 idx 与 aSplit chunk idx。

外层 loop 涵盖的轴：

- **A 轴 `idx ≤ aSplit`**：由 `aLoopIdx` 线性枚举，§6.4 unravel 一次给出所有外层 A 轴 idx 与 aSplit chunk idx；`a_off = aSplitChunkIdx × aUbFactor`、`a_len = min(aUbFactor, axisShape[aSplit] - a_off)` 覆盖尾块。
- **R 轴 `idx ≤ rSplit`**：全部扁平进 `rIdx`，含 rSplit 自身的 `CeilDiv(axisShape[rSplit], rUbFactor)` chunk。
- **`idx > max(aSplit, rSplit)` 的轴**：全部驻 UB，由 `innerAProd / innerRProd` 表示。

伪码（**以下展示 needs_bisection=true 路径**；false 路径外层 loop 形态相同，内层 `ClearCacheTree() / DoCaching(GetCacheID(i)) / GetCacheRoot()` 由 `InitCacheBufFlat(cacheBuf_ub_) / CacheBufFlatCombine(cacheBuf_ub_, tmpBuf[1]) / 直接读 cacheBuf_ub_[0..aTotal)` 替换，详见 §11.2）：

```text
// blockIdx → [aLoopStart, aLoopEnd)（§6.3 大小核均衡）

for aLoopIdx in [aLoopStart, aLoopEnd):
    (aIdx[], aSplitChunkIdx) = UnravelALoop(aLoopIdx);       // §6.4
    a_off = aSplitChunkIdx * aUbFactor;
    a_len = min(aUbFactor, axisShape[aSplit] - a_off);

    ClearCacheTree();                                         // 每个 aLoopIdx 一棵独立 cache tree
    // 外层 R + rSplit chunk 扁平为 rIdx（§7.2）
    for rIdx in [0, rLoopCntTotal):
        (r_outer_idx[], rChunk) = UnravelR(rIdx);
        // GM offset 公式（§8.1）"外层 idx" 集合 = aIdx[] + r_outer_idx[]
        CopyIn  + Compute + Reduce<Reducer> + DoCaching(rIdx);

    PostElewise();
    CopyOut();   // 写回 aIdx[] 各位置 × (a_off..a_off+a_len) × innerAProd
```

> 退化情形：
> - aSplit 是最外 A（如 ARARARAR 中 aSplit=A0）：外层 A 集合为空，aLoopIdx = aSplitChunkIdx，UnravelALoop 只剩一行除法。
> - aSplit 是 LastA：aSplitChunkCnt = CeilDiv(LastA, aUbFactor)，外层 A 全部进 aIdx[]。
> - aLoopCntTotal < coreNum：稀疏情形，前 aLoopCntTotal 个核各处理 1 块，剩余 idle。
> - 单 R 轴（如 AR / ARA）：`rIdx` 范围 = `CeilDiv(axisShape[rSplit], rUbFactor)`，UnravelR 只剩 rChunk 一维。

### 7.2 扁平化外层 R loop

两路 needs_bisection 都需要 **单一线性的 R 迭代计数 `rIdx`** 来遍历外层 R loop；needs_bisection=true 时它同时作为二分树范围（见 [[reduce-bisection-algorithm]]），false 时它就是简单的 for loop 上界。

```cpp
// 外层 R 轴循环（rSplit 左侧的所有 R 轴 + rSplit 那根 R 的 outer chunk 段）
outerR_total = ∏(R axis idx < rSplitAxisIdx) axisShape[i]
             × CeilDiv(axisShape[rSplitAxisIdx], rUbFactor);
rLoopCntTotal = outerR_total;
```

> **重要**：**A 方向的 aLoop 不参与 rLoopCntTotal**。每跨一个 aLoopIdx，cacheBuf 状态要重新初始化（写出当前 A 段的 reduce 结果之后）：needs_bisection=true 时是"清整棵缓存树"，needs_bisection=false 时是"把 cacheBuf 前 aTotal lane 重置为 `Reducer::identity`"。所以 cacheBuf 是"每个 aLoopIdx × 一份"，两路都复用同一块 16 KB 物理 buffer。

伪码（needs_bisection=true 路径；外层 aLoop 见 §7.1）：

```cpp
// 在 §7.1 aLoop 内（aLoopIdx ∈ [aLoopStart, aLoopEnd)，aIdx / a_off / a_len 已由 §6.4 unravel）
ClearCacheTree();
for rIdx in [0, rLoopCntTotal):
    // rIdx → (外层 R axis 多维索引, rSplit 那根 R 的 chunk idx)
    CopyIn → Compute → Reduce<Reducer> → DoCaching(rIdx)
result = GetCacheRoot();
// 此时 result 形状 = (a_len × innerAProd,) 一段
Reducer::post_op(result);
PostElewise(result);
CopyOut(result);
```

`GetCacheRoot()` = `cacheBuf + (cacheCount-1) × levelStride`，fp32，形状 `a_len × innerAProd`。

needs_bisection=false 路径见 §11.2 简化分支（cacheBuf 用作临时累加器，外层结构相同）。

`rIdx → 多维索引` 用类似 unravel 的方式从外向内拆，stride 信息来自 tilingdata 的 axisStride。

```cpp
// rIdx → (外层 R 轴多维索引, rSplit chunk idx, rLen)
// 与 §6.4 UnravelALoop 镜像：rIdx 线性编码 row-major，最内层是 rSplit chunk idx
int64_t rChunkIdx = rIdx % rSplitChunkCnt;
int64_t rem       = rIdx / rSplitChunkCnt;

// 从 rSplit 的左邻 R 向外侧依次拆（k 取 R 轴位置=奇下标，步长 2 越过 A 轴）
// 下标 0 必为 A（leading A 规则），R 轴最低下标为 1
for (int32_t k = rSplitAxisIdx - 2; k >= 1; k -= 2) {
    rOuterIdx[k] = rem % axisShape[k];
    rem         /= axisShape[k];
}

int64_t rLen = min(rUbFactor, axisShape[rSplitAxisIdx] - rChunkIdx * rUbFactor);
```

### 7.3 缓存树算法（GetCacheID + DoCaching）

> **本节内容仅 needs_bisection=true 算子适用**（缓存树算法）。false 算子下 cacheBuf 用作临时累加器，不走树寻址；累加细节见 §11.2 简化分支。

§7.2 把所有外层 R 扁平化为一根 `rIdx`，每次 Reduce 出来的结果按"完全二叉树缓存"的方式存入 `cacheBuf`，最终 `cacheBuf[(cacheCount - 1) × levelStride]` 即树根（所有 R 累加的最终结果；`levelStride = CeilAlign(dimAAlign, 8)`，详见 §7.3.3）。详细算法骨架沉淀在 [[reduce-bisection-algorithm]]；本节给出 normal 模板用到的最小核心：`GetCacheID` 公式 + `DoCaching` 吸收逻辑 + UpdateCache VF 实现。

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
- `cache[i]` 在 UB 里的起点 = `cacheBuf_base + i × levelStride`，每层占 `levelStride = CeilAlign(dimAAlign, 8)` 个 fp32（dimAAlign = aUbFactorAlign × innerAProdAlign 是 reduce 后的 valid lane 数；levelStride 用于 cacheBuf 的 32B 对齐起点，详见 §7.3.3）
- 全部 `rLoopCntTotal` 次迭代跑完后，最高层 `cache[cacheCount - 1]` 即树根
- 每个 aLoopIdx 进入前必须 `ClearCacheTree()` 把整个 cacheBuf 清零（避免上一 aLoopIdx 残留）

#### 7.3.3 UpdateCache VF 实现骨架

把 Reduce 的输出（位于 tmpBuf 前 `dimAAlign` 个 lane）写入 cacheBuf 层 `cacheID`：

```cpp
const uint32_t laneN = dimAAlign;                           // valid lane 数（reduce 后 A bundle 真实大小）
// cacheBuf 每层 stride 必须按 fp32 block 对齐（32B = 8 lane）：VF LoadAlign 强制 32B 对齐起点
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
        AscendC::Reg::LoadAlign(aReg, srcAfterReduceSum + off);

        // 2) 吸收所有低层 cache[0..cacheID-1]（用 levelStride，不是 laneN）
        for (uint16_t j = 0; j < cacheLvlU16; ++j) {
            int32_t jOff = j * levelStride + off;
            AscendC::Reg::LoadAlign(bReg, cacheBuf + jOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
        }

        // 3) 覆盖写入 cache[cacheID]
        AscendC::Reg::StoreAlign(cacheBuf + levelOff + off, aReg, mask);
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

主骨架 §11.2 调用 `DoCaching` 的次数 = `bisectionPos`，按 §11.0.3 数据流图拆成 Phase A（`bisectionTail` 次主-尾配对）+ Phase B（`bisectionPos - bisectionTail` 次主块独立）。每次 `DoCaching` 的 cacheID 都按 `GetCacheID(rIdx)` 取，rIdx 是配对后的索引（Phase A 用 i，Phase B 用 i）——所有 rIdx 落在 `[0, bisectionPos)` 区间内，正好填满 cacheCount = log₂(bisectionPos) + 1 层完全二叉树。

---

## 八、GM 偏移计算

### 8.1 输入起始偏移

对外层 loop 当前的多维索引 `(i0, i1, ..., i_{N-1}_outer_part)`，GM 起始 offset：

```
offset_in = Σ_{i 是外层 idx} idx_i × axisStride[i]
          + aSplitChunkIdx × aUbFactor × axisStride[aSplitAxisIdx]
          + r.o_chunk × rUbFactor × axisStride[rSplitAxisIdx]
```

> 一次 chunk 起始 GM 地址确定后，这块 GM 数据怎么按 §2.1 rule 1 装成 bundled UB layout，详见 §8.3。

### 8.2 输出偏移与 CopyOut

#### 8.2.1 GM 输出 stride

输出 shape = 各 A 轴 size 顺序拼接（连续、紧凑），无 R 维：

```
output_strides[k_A] = ∏(更内 A 轴的 size)        // k_A 是第几根 A 轴（从外向内 0..M-1）
offset_out = Σ_{k_A} a_idx_{k_A} × output_strides[k_A]
           + aSplitChunkIdx × aUbFactor × output_strides[ aSplit 对应的 A 轴序号 ]
```

输出在 GM 上按 A 轴维度序紧密写回，R 轴在输出中完全消失。

#### 8.2.2 UB 输出布局与 CopyOut

Reduce 把 R 合掉之后，UB 上保留的 A_bundle 与 CopyIn 时的结构一致。**关键不同**：**输出 GM 上没有 R 轴穿插**，纯 A 轴 dense 排列。所以**无论 A_bundle 有几根 A 轴，CopyOut 永远塌成 2D，一次 DataCopyPad 搞定**——不需要 Loop 模式、不需要 host for 拆外层。这与 §8.3 CopyIn 不对称，是 reduce 输出形态简化带来的便利。

| pattern tail | UB 输出布局 | innerAProdAlign vs innerAProd | CopyOut 策略 |
|---|---|---|---|
| **tail-R** | `[A_bundle 紧密]`（dense，最内 A 不 padded）| `==`（climb 走 else 分支，**不调 CeilAlign**）| **单 burst**：`blockCount=1, blockLen=aLen × innerAProd × sizeof` |
| **tail-A + aSplit==LastA** | 单根 A 轴 `[aUbFactorAlign]` | inner bundle 空（退化）| 单 burst：`blockCount=1, blockLen=aLen × sizeof` |
| **tail-A + aSplit!=LastA** | `[A_bundle, 最内 A 按 block 对齐]`（per-a0 间含 padding）| `>`（含 `CeilAlign(LastA, bsElem)` 因子）| 多 burst：`blockCount=aLen×innerAProd/LastA, blockLen=LastA×sizeof`，HW 按 32B 跨 padding |

**为什么 CopyOut 总能塌 2D**：
- **CopyIn**：GM 上 A/R 轴交错，bundle 转置需要分层 stride → 必须用 `blockCount + loop1Size + loop2Size`（甚至 host for）展开（§8.3）
- **CopyOut**：GM 输出 = 纯 A 轴 dense，UB A_bundle 也是 row-major dense（除最内 A padding），**所有外层 A 轴的 stride 都是 "下一层乘积"，完全连续**——多轴外层 A 一口气合并成单个 `blockCount`

##### 字段映射按路径拆开

CopyOut 字段映射依 `isTailR` 与 `aSplit` 位置分**三条独立路径**，**不能合并为单一通用公式**。
核心不对称：`innerAProdAlign` 在 tail-R climb 时不调 CeilAlign（== innerAProd），
在 tail-A climb 经过 LastA 时调 `CeilAlign(LastA, bsElem)`。
→ tail-R UB outBuf 是 dense，tail-A 在 aSplit!=LastA 时 per-a0 含 padding。

##### 路径 1：tail-R（isTailR=true）

```
blockLen   = aLen × innerAProd × sizeof(D_T)   // 整段字节数
blockCount = 1
srcStride  = 0      // blockCount=1 时 stride 字段失活
dstStride  = 0      // GM dense
```

UB outBuf 与 GM 输出都 dense `(a0,...,LastA)` 排列，单 burst 一次搬完。
不依赖 HW 的 32B 块间距与 UB 行间距匹配。

##### 路径 2：tail-A + aSplit == LastA（inner A bundle 空）

```
blockLen   = aLen × sizeof(D_T)
blockCount = 1
srcStride  = 0
dstStride  = 0
```

aSplit 轴本身就是唯一的 A 轴，整段搬出。

##### 路径 3：tail-A + aSplit != LastA（inner A bundle 含 LastA 与可选中间 A）

```
blockLen   = axisShape[LastA] × sizeof(D_T)
blockCount = (aUbFactor × innerAProd) / axisShape[LastA]   // 外层 A 累乘成一维
srcStride  = 0
dstStride  = 0
```

UB per-a0 entry 占 `CeilAlign(LastA, bsElem) × 中间 × sizeof` 字节 = 32B 倍数。
HW 每 burst UB 消耗 = `CeilAlign(blockLen, 32B)`，与 per-a0 间距对齐；
padding lane 被 HW 读出后丢弃（[[DataCopyPad_detail]] §6.3）。

> ⚠️ **不要把路径 3 的多 burst 公式套到 tail-R 上**：tail-R 的 `innerAProdAlign × sizeof`
> 在 `LastA × sizeof < 32B` 时不是 32B 倍数，HW 32B 跨度会把 UB 数据起点错开成 2× 步长，
> 每隔一个 a0 读到下一个 a0 的数据；后半 burst 越界读。详见 [[reduce-design-pitfalls]] CopyOut 段。

##### 典型例

##### 典型例 1（路径 1，tail-R）

pattern `A0R0A1R1`，aSplit=A0，A_bundle = `[aUbFactor(A0), A1]`：

```cpp
blockLen   = aLen * A1 * sizeof(D_T);   // 整段字节数
blockCount = 1;
srcStride  = 0;
dstStride  = 0;
```

UB outBuf：`(a0=0, a1=0..A1-1), (a0=1, a1=0..A1-1), …, (a0=aLen-1, …)` 紧密排列。

##### 典型例 2（路径 2，tail-A 单 A 轴）

pattern `A0R0A1`，aSplit=A1=LastA：

```cpp
blockLen   = aLen * sizeof(D_T);
blockCount = 1;
```

##### 典型例 3（路径 3，tail-A 多 A 轴 / 2 根）

pattern `A0R0A1R1A2`，aSplit=A0，A_bundle = `[aUbFactor(A0), A2]`：

```cpp
blockLen   = A2 * sizeof(D_T);            // LastA 真实字节
blockCount = aUbFactor;
srcStride  = 0;                            // HW 行间距 = CeilAlign(A2×sizeof, 32B) = innerAProdAlign × sizeof
dstStride  = 0;                            // GM dense
```

##### 典型例 4（路径 3，tail-A 深 pattern / 3 根）

pattern `A0R0A1R1A2R2A3R3A4`，aSplit=A0，A_bundle = `[aUbFactor(A0), A2, A4]`：

```cpp
blockLen   = A4 * sizeof(D_T);
blockCount = aUbFactor * A2;
srcStride  = 0;
dstStride  = 0;
```

对比 §8.3.3 CopyIn 同 pattern（5 根轴 bundle）需要 `blockLen / blockCount / loop1Size / loop2Size` 四字段 + host for 拆外层，**CopyOut 三条路径都只需要 `blockLen + blockCount`**。

> **极小 LastA 场景**（`axisShape[LastA] × sizeof(D_T) < blockSize`）按路径分别处理：
> - **路径 1 (tail-R)**：blockLen 已经按"整段"走 `aLen × innerAProd × sizeof`，与 LastA 大小无关，无对齐隐患。
> - **路径 2 (tail-A + aSplit==LastA)**：blockLen = `aLen × sizeof`，blockCount=1，无对齐隐患。
> - **路径 3 (tail-A + aSplit!=LastA)**：`innerAProdAlign` 已含 `CeilAlign(LastA, bsElem)` 因子，per-a0 UB 间距 ≥ 32B；HW 每 burst 按 32B 跨过 padding lane，输出 GM 仍 dense。
>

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

> ⚠ **CopyIn 硬约束**
> - K = 2：blockLen + blockCount
> - K ∈ [3, 4]：必须 `SetLoopModePara`（loop1 / loop2），禁止 host for
> - K ≥ 5：第 5 根及更外才允许 host for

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

#### 8.3.4 完整 CopyIn 调用骨架（Loop 模式 set/reset + host for）

§8.3.2 / §8.3.3 只给了字段取值；本节给出把任意 K 根 UB 轴装入的完整调用结构。核心：UB 轴从内到外排好后，前 4 根映射到 DataCopyPad + Loop 模式字段，第 5 根及更外用 host for 拆。

```cpp
// ubAxes[0..K)：BuildUBAxes 产出，out[0]=burst 尾轴（最内 stride 1），out[K-1]=UB 内最外
// 每根含 {gmIdx, ubSize(actual), paddedSize, gmStride}
void DoCopyInTile(int64_t baseGmOff, int64_t aLen, int64_t rLen, LocalTensor<D_T>& preIn) {
    UBAxisDesc ubAxes[MAX_AXIS];
    const int32_t K = BuildUBAxes(aLen, rLen, ubAxes);
    const int64_t dt = sizeof(D_T);

    // ── 第 1 根 → blockLen；行内 padding 由 paddedSize 决定 dstStride ──
    DataCopyExtParams ext;
    ext.blockLen  = ubAxes[0].ubSize * dt;                              // 有效字节

    // dummy 段处理：blockLen 不 32B 对齐时，rightPadding > 0 把 dummy 拉到 paddingValue 路径
    //   见 [[DataCopyPad_detail]] §6.2；dstStride 跳过段是 stale，下游 ClearChunkExtensionVf 清 identity
    uint32_t misalign = static_cast<uint32_t>(ext.blockLen) & 0x1Fu;
    uint8_t rPad = misalign == 0 ? 0
                 : static_cast<uint8_t>((32u - misalign) / sizeof(D_T));
    DataCopyPadExtParams<D_T> padParams{/*isPad=*/true, 0, rPad, Reducer::pad_value};

    int64_t copyPadBytes = CeilAlign(ext.blockLen, 32);                 // HW 实际占行（32B 粒度）
    ext.dstStride = (ubAxes[0].paddedSize * dt - copyPadBytes) / 32;    // partial chunk 时 > 0

    // ── 第 2 根 → blockCount；srcStride = gap(尾→头)，减一次 blockLen ──
    if (K >= 2) {
        ext.blockCount = ubAxes[1].ubSize;
        ext.srcStride  = ubAxes[1].gmStride * dt - ext.blockLen;        // gap 语义
    } else {
        ext.blockCount = 1;
        ext.srcStride  = 0;
    }

    // ── UB 每层字节步长：ubStride[0]=dt；ubStride[k]=ubStride[k-1]×paddedSize[k-1] ──
    int64_t ubStride[MAX_AXIS];
    ubStride[0] = dt;
    for (int32_t i = 1; i < K; ++i) ubStride[i] = ubStride[i-1] * ubAxes[i-1].paddedSize;

    // ── 第 3/4 根 → loop1/loop2；loop*Stride = advance(头→头)，直接 axisStride×dt ──
    LoopModeParams lp{};        // 全 0
    if (K >= 3) {
        lp.loop1Size      = ubAxes[2].ubSize;
        lp.loop1SrcStride = ubAxes[2].gmStride * dt;                    // advance 语义
        lp.loop1DstStride = ubStride[2];
        lp.loop2Size      = 1;     // ★ 哪怕外层不用也必须 ≥ 1，否则整批搬运 0 次
    }
    if (K >= 4) {
        lp.loop2Size      = ubAxes[3].ubSize;
        lp.loop2SrcStride = ubAxes[3].gmStride * dt;
        lp.loop2DstStride = ubStride[3];
    }

    const bool useLoopMode = (K >= 3);
    if (useLoopMode) SetLoopModePara(lp, DataCopyMVType::OUT_TO_UB);    // ★ 调用前 set

    // ── 第 5 根及更外 → host for 拆；K≤4 时 outerProd=1，循环一次 ──
    int64_t outerProd = 1;
    for (int32_t k = 4; k < K; ++k) outerProd *= ubAxes[k].ubSize;
    for (int64_t flat = 0; flat < outerProd; ++flat) {
        int64_t addGm = 0, addUbBytes = 0, cur = flat;
        for (int32_t k = 4; k < K; ++k) {
            int64_t ix = cur % ubAxes[k].ubSize; cur /= ubAxes[k].ubSize;
            addGm      += ix * ubAxes[k].gmStride;
            addUbBytes += ix * ubStride[k];
        }
        DataCopyPad(preIn[addUbBytes / dt], xGm[baseGmOff + addGm], ext, padParams);
    }

    if (useLoopMode) ResetLoopModePara(DataCopyMVType::OUT_TO_UB);      // ★ 调用后 reset，成对出现
}
```

要点：

- **set / reset 必须成对**：`SetLoopModePara` 改的是全局搬运状态，漏 `ResetLoopModePara` 会污染后续 DataCopyPad。仅 `K ≥ 3`（用到 Loop 模式）时才 set/reset。
- **`loop2Size` 兜底**：`K == 3` 时 loop2 不用，但必须填 `1`——填 0 会让整批搬运 0 次（HW 把 loop2Size 当外层循环计数，0 次=不搬）。
- **两种 stride 语义不可混**（§8.3.1）：`ext.srcStride`（blockCount 维）是 **gap**（尾→头，减一次 blockLen）；`lp.loop*SrcStride`（loop 维）是 **advance**（头→头，直接 `axisStride × dt`）。
- **行内 padding 走 `dstStride`**：当 split 轴是 burst 尾轴且 partial（`paddedSize > ubSize`）时 `ext.dstStride > 0`，让 UB 行宽对齐到 paddedSize；否则为 0。
- **dummy 字节走 `rightPadding`**：blockLen 不 32B 对齐时 `rPad > 0` 把 dummy 段拉到 paddingValue；dstStride 跳过段（`paddedSize × dt − CeilAlign(blockLen + rPad×dt, 32)` 字节）保持 stale，下游 ClearChunkExtensionVf（needs_bisection=true partial 时，§11.4.2）清 identity。
- **`BuildUBAxes` 中 rSplit chunk 的 paddedSize**：bisection=true 算子（缓存树）用 constant `rUbFactorAlign`（on burst tail）/ `rUbFactor`（off burst tail）；bisection=false 算子（shrunk）改为 per-iter shrunk 值，见 §11.4.3。其余 axes paddedSize 两路一致。
- 完整 stride 单位（byte vs datablock）与边界例见 [[DataCopyPad_detail]] §5.5 / §八。

#### 8.3.5 `UBAxisDesc` 结构体与 `BuildUBAxes` 实现

`BuildUBAxes` 根据 aSplit / rSplit / isTailR，从 **GM 最内层向外**构造 UB 轴列表。`out[0]` 为 burst 尾轴（UB 最内层），`out[K-1]` 为 UB 最外侧轴，返回值 `K` 是 UB 内总轴数（2 ≤ K ≤ axisNum）。

```cpp
// UBAxisDesc：UB 内单根轴的几何描述（用于 DataCopyPad 字段映射，§8.3.1）。
struct UBAxisDesc {
    int32_t gmIdx;         // 原 pattern 轴序号（0..axisNum-1），GM 偏移还原用
    int64_t ubSize;        // actual 元素数 → blockLen / blockCount / loopSize
    int64_t paddedSize;    // UB 行步距元素数 → dstStride / ubStride（burst tail 含 CeilAlign，其余 = ubSize）
    int64_t gmStride;      // GM stride（元素，来自 axisStride → srcStride / loop*SrcStride）
};

template <typename DType, bool isTailR>
__aicore__ inline int32_t BuildUBAxes(int64_t aLen, int64_t rLen, UBAxisDesc out[])
{
    int32_t k = 0;
    const int32_t lastA = LastAAxis();
    const int32_t lastR = LastRAxis();
    const int64_t bsElem = static_cast<int64_t>(32) / static_cast<int64_t>(sizeof(DType));

    if constexpr (isTailR) {
        // 内 bundle = R bundle：从 GM 最内（大 idx）向外，覆盖 rSplit..lastR
        for (int32_t i = axisNum_ - 1; i >= rSplit_; --i) {
            if (i % 2 != 1) continue;                              // 跳过 A 轴
            int64_t actual, padded;
            if (i == rSplit_) {
                actual = rLen;    padded = rUbFactorAlign_;        // split chunk
            } else if (i == lastR) {
                actual = axisShape_[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem;  // burst-tail 整根
            } else {
                actual = axisShape_[i];  padded = actual;          // 普通内层轴
            }
            out[k] = {i, actual, padded, axisStride_[i]}; ++k;
        }
        // 外 bundle = A bundle：aSplit..lastA（tail-R 下 A 轴非 burst tail，无 CeilAlign）
        for (int32_t i = axisNum_ - 1; i >= aSplit_; --i) {
            if (i % 2 != 0) continue;
            out[k] = {i,
                      (i == aSplit_) ? aLen : axisShape_[i],
                      (i == aSplit_) ? aUbFactor_ : axisShape_[i],
                      axisStride_[i]};
            ++k;
        }
    } else {
        // tail-A：内 bundle = A bundle（burst tail 可能在 LastA）
        for (int32_t i = axisNum_ - 1; i >= aSplit_; --i) {
            if (i % 2 != 0) continue;
            int64_t actual, padded;
            if (i == aSplit_) {
                actual = aLen;
                padded = (i == lastA) ? aUbFactorAlign_ : aUbFactor_; // aSplit==LastA 用 align
            } else if (i == lastA) {
                actual = axisShape_[i];
                padded = (actual + bsElem - 1) / bsElem * bsElem;     // burst-tail 整根
            } else {
                actual = axisShape_[i];  padded = actual;
            }
            out[k] = {i, actual, padded, axisStride_[i]}; ++k;
        }
        // 外 bundle = R bundle（tail-A 下 R 轴非 burst tail）
        for (int32_t i = axisNum_ - 1; i >= rSplit_; --i) {
            if (i % 2 != 1) continue;
            out[k] = {i,
                      (i == rSplit_) ? rLen : axisShape_[i],
                      (i == rSplit_) ? rUbFactorAlign_ : axisShape_[i],
                      axisStride_[i]};
            ++k;
        }
    }
    return k;
}
```

**要点**（6 条）：

1. `out[0]` 的 `gmStride` 恒 = 1——从 GM 最内轴开始构造，DataCopyPad burst 方向天然连续；无需 §8.3.4 调用方额外做轴旋转或对齐修正。
2. 内层轴按 GM 索引从大到小遍历（innermost-first），外 bundle 同样从大 idx 向外。
3. `gmIdx` 记录原 axis 序号，供 GM 偏移还原或调试日志使用。
4. **paddedSize 三态**：

   | 轴位置 | ubSize | paddedSize |
   |--------|--------|------------|
   | split 轴（i==aSplit_ / rSplit_） | aLen / rLen | `*UbFactorAlign`（在 burst tail 上）/ `*UbFactor`（不在） |
   | burst-tail 整根（i==LastA/LastR 且 i≠split） | axisShape[i] | `CeilAlign(axisShape[i], bsElem)` |
   | 其他普通内层轴 | axisShape[i] | = ubSize（无 padding） |
5. tail-R 下 UB 布局为 `[R_bundle (内), A_bundle (外)]`，tail-A 为 `[A_bundle (内), R_bundle (外)]`，与 §2.1 rule 1 一致。
6. `K = axisNum_`：UB 内轴覆盖所有 axisNum_ 根合轴后轴。

---

## 九、UB buffer 布局

完全沿用 [[reduce-ub-partition-rules]] 第二节五分类：

```
preInBuf  (TQue VECIN,   N_pre_reuse 复用槽（开 DB）+ N_pre_parallel 并行槽（不开 DB）, D_T)    // 一次 CopyIn 真实数据 a.i × innerAProd × r.i × innerRProd 元素（actual）；UB 占用按 a.i_align × innerAProdAlign × r.i × innerRProdAlign 算（padded）；
                                              //  UB 排布按 §2.1 rule 1 的 bundled layout（tail R → [A_bundle, R_bundle]，
                                              //  tail A → [R_bundle, A_bundle]），burst 尾轴方向按 block 对齐 padding 由 MTE 完成
tmpBuf    (TBuf VECCALC, 2 份, fp32)                         // needs_bisection=true：主+尾，Phase A 用
                                              // needs_bisection=false：slot 0 承载 Reduce src，slot 1 是 Reduce dst（与 cacheBuf 是两块不同 buffer）
                                              // 注：2 份成立的前提是 ReduceXxx 用 isReuseSource=true（src 被 API 当 scratch，靠下一轮 CopyIn 覆盖）。
                                              //     若需保留 src → isReuseSource=false + 独立 sharedTmpBuffer，tmpBuf 变 3 份（详见 §11.2）
cacheBuf  (TBuf VECCALC, 1 份, 16KB, fp32)                   // 两路都分配 16 KB；语义随 needs_bisection 变化：
                                              //   needs_bisection=true：bisection 缓存树（cacheCount 层 × aTotal lane，§7.3 算法）
                                              //   needs_bisection=false：临时累加器（仅前 aTotal × 4B lane 实际使用，剩余 lane 闲置）
                                              //   注：regbase RegTensor 不能跨 __VEC_SCOPE__ 持久，false 路径累加器必须落 UB（用 cacheBuf）
outBuf    (TQue VECOUT,  N_out 路, D_T, 不开 DB)             // 大小 = aUbFactorAlign × innerAProdAlign（reduce 后只剩 A，需 block 对齐）
                                              //  **必须与 tmpBuf 物理分离**：AscendC ReduceXxx src/dst 不支持地址重叠
                                              //  （AscendC API 通用约束）；reduce 结果写到 outBuf，不能 in-place 覆盖 tmpBuf。
postInBuf_extra (TQue VECIN, N_post_extra 路, D_T, 不开 DB)  // 条件性 buffer：仅当 N_post_extra > 0 时分配；
                                              //  每路大小 = postReduceUbSize（= aUbFactorAlign × innerAProdAlign × sizeof(D_T)）
                                              //  默认情形（postIn 并行存活数 ≤ preIn 槽数）N_post_extra=0，本块不存在。
                                              //  判定见 §5.0.1 / §5.0.5 第 7 步。
```

> **burst 尾轴单位（取决于 tail 类型）**：
> - tail R：burst 尾 = 最内 R 行，单位 = `R_inner_align` 元素；UB"行"在 R bundle 内部
> - tail A：burst 尾 = 最内 A 行，单位 = `aUbFactorAlign × innerAProdAlign` 元素；UB"行"是 A bundle（按 padded 算 UB 占用）
>
> `postInBuf` 默认复用 `preInBuf` 物理槽，tilingdata 里 `postReduceUbSize ≤ preReduceUbSize` 即可；并行存活数超过 preIn 槽数时走 `postInBuf_extra`（见 §5.0.1）。
>
> **极小尾轴提醒**：当 burst 尾轴 size × sizeof(D_T) < blockSize（如 tail A、fp16 下最内 A=3；或 tail R、fp16 下最内 R=3），有效元素数与对齐尺寸严重背离（3 vs 16）；MTE 写回时 blockLen 仍用真实字节，UB 行 stride 按对齐尺寸算。tail R 时 padding 区还会进入 Reduce，必须在调用前清 `Reducer::identity`。

### 9.1 Reducer 对 buffer 布局的影响

本节布局对 **7 类 reducer**（sum/mean/max/min/prod/any/all）通用，**不新增任何 buf**：

- **单阶段 reducer**（sum/max/min/prod/any/all）：post-reduce VF 内做 Cast（fp32 → D_T）+ CopyOut。
- **mean**：post-reduce VF 内额外 `vMul(vSum, invRTotal)` 一条指令，复用 outBuf 落地；`invRTotal` 走 TilingData fp32 字段（host 预算 `1.0f / R_total`，避免 kernel 除法）。
- **cacheBuf 的双重语义**（关键设计）：cacheBuf **两路都分配 16 KB**，UB layout 与 reduce_sum 完全一致；仅 kernel 内用法随 `needs_bisection` 变化：
  - `needs_bisection == true`（sum/mean）：cacheBuf 做 **bisection 缓存树**——cacheCount 层完全二叉树，每层 `aTotal` lane，由 §7.3 算法填充与读取
  - `needs_bisection == false`（max/min/prod/any/all）：cacheBuf 做 **临时累加器**——跨 R 循环持久；初始化 `cacheBuf[0..aTotal) = Reducer::identity`；每次 Reduce 把 R chunk 输出写到 tmpBuf[1]，再 `__VEC_SCOPE__` 内 Load + combine + Store 回 cacheBuf 前 `aTotal` lane；剩余 lane 闲置（不影响正确性）
- **统一 UB 分配的工程收益**：TilingData 字段、UB 偏移、§5.0.3 预算公式、`r.i_max` 反解、§5.3 扩 A 上限**在两路完全一致**，新增 reduce 算子无需调整 host tiling。代价：false 路径在 aTotal 小（如 8）时会浪费 cacheBuf 内 ~16 KB - aTotal × 4B 空间，但这部分 UB 反正被 16 KB cacheBuf 分配挂着，省不掉。
- post_op 默认 identity；mean 之外的 reducer 无 post_op 开销。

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
    GetShapeAttrsInfo()                       // 原始 shape, dtype；axes=[] 在此归一化为 axes=[0..rank-1]（§1.1 axes 归一化）

    // ─── ★ 空 tensor 短路（§1.1 前置 / §十二，必须在合轴四步之前）───
    if (∃ A 轴 axisShape == 0):
        return FillEmptyATilingData();        // usedCoreNum=0, SetBlockDim(1), tilingkey isEmptyTensor=1
    if (∃ R 轴 axisShape == 0):               // 此时所有 A 轴必 > 0
        return ComputeEmptyRTiling();         // §12.3 切分；SetBlockDim(usedCoreNum), tilingkey isEmptyTensor=1

    // ─── 以下为 NORMAL 模板（isEmptyTensor=0）───
    // pattern 预处理（§1.1，四步顺序不可换）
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

    // 3) 多核切分（fused aLoop 分核，§六）
    ComputeALoopCntTotal();           // aLoopCntTotal = outerAProd × aSplitChunkCnt
    ComputeCoreBalance();             // aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt / usedCoreNum

    // 4) 算 rLoopCntTotal、UB sizes
    rLoopCntTotal = OuterRProd() * CeilDiv(axisShape[rSplitAxisIdx], rUbFactor);
    ComputeUbSizes();                  // preReduceUbSize / postReduceUbSize / tmpBufUbSize

    // 5) 填 tilingdata、tilingkey、blockDim、workspace=0
    FillTilingData();                  // 填充tilingdata，并使用 OP_LOGI 打印tilingdata
    SetTilingKey({isEmptyTensor=0, isTailR});  // normal 路径：isEmptyTensor=0；空 tensor 路径上面已 return
    SetBlockDim(usedCoreNum);
    SetWorkspaceSize(0);               // normal 模板 workspace = 0
```

---

## 十一、Kernel 骨架（伪码）

### 11.0 主骨架预备

#### 11.0.1 Kernel 代码规则

读主骨架伪码前，先约定一组贯穿全文的 kernel 编码规则。这些不是 reduce 算子专属，是 normal 模板下所有 kernel 代码都要遵守的硬约束：

1. **MTE2/MTE3 搬运指令统一用 `DataCopyPad`**，不用 `DataCopy`。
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
   - **load b16 → fp32 寄存器**：`LoadAlign<T, LoadDist::DIST_UNPACK_B16>`，每次只加载 VL/2 字节（64 个 half = 128 B），把 dense b16 解包到每个 fp32 lane 的低 16 位
   - **store fp32 → b16 UB**（前置 `Cast<b16, float, RegLayout::ZERO>`）：`StoreAlign<T, StoreDist::DIST_PACK_B32>`，与 UNPACK_B16 对称，把每个 fp32 lane 低 16 位的 b16 打包成 dense b16 写到 UB
   - fp32 不需要 dist 模式，普通 `LoadAlign/StoreAlign` 即可
   - 漏写 `DIST_PACK_B32` 是典型踩坑：默认 DIST_NORM 把寄存器当 dense 128-lane b16 读，把 fp32-slot 奇数 lane 的 0 混入 UB → 现象 "output[0] 对、output[1..] 全错"（详见 [[Cast_regbase_detail]] §4 / §6 表 #8）

详见 [[ascendc-regbase-vf-programming]] 与 [[Cast_regbase_detail]]。

#### 11.0.2 Fast vs Generic 算子分类

按 `pre_elewise` 与 `Reducer::pad_value` 的关系分两类，影响 kernel 端是否需要清行 pad（§11.3）：

| 类别 | 判定条件 | 含义 | 举例 |
|------|---------|------|------|
| **Fast** | `pre_elewise(pad_value)` 在 fp32 视图下等于 `Reducer::identity` | DataCopyPad 写入的 pad 区经 pre_elewise 后等价 identity，Reduce 沿 R 累加无副作用 | sum、sum+square、sum+abs、max[fp] |
| **Generic** | `pre_elewise(pad_value)` ≠ `Reducer::identity` | pad 区经 pre_elewise 后非 identity，必须显式清成 identity 才能进 Reduce | sum+log、sum+exp、max[int8] |


#### 11.0.3 数据流图（按 needs_bisection 分支）

按 `Reducer::needs_bisection` 编译期分两套数据流。

**A) `needs_bisection == true`**（sum / mean）—— 按 [[reduce-bisection-algorithm]] 的二分累加策略，外层 R loop 拆成 Phase A（主-尾配对）+ Phase B（主块独立）：

```
ComputeR
  ├─ Phase A (i < bisectionTail)
  │    main 槽（slot 0）:
  │      CopyIn(rIdx=i)                → Process → tmpBuf[0]，paddedSize=rUbFactor
  │      if (rLenMain < rUbFactor) ClearChunkExtensionVf(0, rLenMain)            // §11.4.2
  │      if (Generic && rSplit == LastR && rLenMain < rUbFactor)
  │          ClearInnerBurstTailPadVf(slot=0, validR=rLenMain)                   // §11.3 head 段
  │    tail 槽（slot 1）:
  │      CopyIn(rIdx=i+bisectionPos)   → Process → tmpBuf[1]，paddedSize=rUbFactor
  │      if (rLenTail < rUbFactor) ClearChunkExtensionVf(1, rLenTail)
  │      if (Generic && rSplit == LastR && rLenTail < rUbFactor)
  │          ClearInnerBurstTailPadVf(slot=1, validR=rLenTail)
  │    MergeTmpBufVf<Reducer>()                                                  // 全段 padded UB tile
  │    if (Generic && rSplit < LastR)
  │        ClearInnerBurstTailPadVf(validR=axisShape[LastR])                     // §11.3 multi-R 行 pad
  │    Reduce<Reducer>(tmpBuf[0]) → tmpBuf[1] 前 dimAAlign 个 lane
  │    DoCaching(GetCacheID(i))
  │
  ├─ Phase B (bisectionTail ≤ i < bisectionPos)
  │    CopyIn(rIdx=i) → Process → tmpBuf[0]，paddedSize=rUbFactor
  │    if (rLen < rUbFactor) ClearChunkExtensionVf(0, rLen)
  │    if (Generic && rSplit == LastR && rLen < rUbFactor)
  │        ClearInnerBurstTailPadVf(slot=0, validR=rLen)
  │    if (Generic && rSplit < LastR)
  │        ClearInnerBurstTailPadVf(validR=axisShape[LastR])
  │    Reduce<Reducer>(tmpBuf[0])
  │    DoCaching(GetCacheID(i))
  │
  └─ Reducer::post_op + PostElewise + CopyOut
       result = cacheBuf[(cacheCount - 1) × levelStride]  // 取树根（levelStride = CeilAlign(dimAAlign, 8)，见 §7.3.3）
       Reducer::post_op(result)        // mean: × invRTotal；其他: identity
       <算子特定的 reduce 后 elewise>
       DataCopyPad(result → GM)
```

关键点：
- **2 份 tmpBuf 物理 buffer**：slot 0 / slot 1，分别承载 Phase A 主块、尾块；Phase B 只用 slot 0
- **partial chunk 处理走 §11.4.2**：rLen < rUbFactor 时 `ClearChunkExtensionVf(slot, rLen)` 把 chunk extension 段清为 identity，再走 `MergeTmpBufVf` 全段 merge
- **Generic + `rSplit == LastR`**（含单 R 轴 pattern，以及多 R 轴 climb 未外移的情形）：partial 时 ClearChunkExtensionVf 起点 32B 对齐不覆盖 head 段，head 段经 pre_elewise 后非 identity → 每 partial slot 在 ClearChunkExtensionVf 之后、MergeTmpBufVf 之前调一次 ClearInnerBurstTailPadVf（validR = rLen_of_that_slot；full chunk 自动 no-op）
- **Generic + `rSplit < LastR`**（多 R 轴 climb 已外移）：每个 chunk Reduce 前调一次 ClearInnerBurstTailPadVf 清 LastR 行 pad，validR = axisShape[LastR] 是常量（详见 §11.3）

**B) `needs_bisection == false`**（max / min / prod / any / all）—— Phase A/B 消失，**cacheBuf 仍 16 KB**（与 true 路径同 UB 分配），但**用作临时累加器**：仅前 `aTotal` lane 实际使用，剩余 lane 闲置。

```
ComputeR
  ├─ Init: cacheBuf[0..aTotal) = Reducer::identity               // 只初始化前 aTotal lane，剩余 lane 不动
  │                                                              //   （regbase RegTensor 一出 __VEC_SCOPE__ 就没了，
  │                                                              //    跨循环累加器必须落 UB，cacheBuf 正好担任此角色）
  │
  ├─ for i in [0, rLoopCntTotal):                                // 单一线性循环，无 Phase 拆分
  │    rLen = RLenOfChunk(i)
  │    paddedSize = (isTailR && rSplit == LastR) ? CeilAlign(rLen, BS_INPUT) : rLen   // §11.4.3 shrunk
  │    CopyIn(rIdx=i) → Process → tmpBuf[slot=0]（per-iter UB layout，无 extension 段）
  │    (Generic only) ClearInnerBurstTailPadVf(validR = (rSplit==LastR ? rLen : axisShape[LastR]))  // §11.3
  │    Reduce<Reducer>(tmpBuf[0], srcShape={..., paddedSize × innerRProdAlign}) → tmpBuf[1] 前 aTotal lane
  │    CacheBufFlatCombine(cacheBuf, tmpBuf[1], aTotal)         // §11.4.3.1 Load + combine + Store
  │
  └─ Reducer::post_op + PostElewise + CopyOut
       Reducer::post_op(cacheBuf[0..aTotal))   // 当前 false 路径 reducer 均无 post_op
       <算子特定的 reduce 后 elewise>
       DataCopyPad(cacheBuf[0..aTotal) → GM via outBuf)
```

`RLenOfChunk(idx)` = `min(rUbFactor, axisShape[rSplit] - (idx × rUbFactor))`。

关键点：
- **cacheBuf 物理上仍 16 KB**（与 needs_bisection=true 同 UB 分配，TilingData / 偏移计算完全一致），false 路径只读写前 `aTotal × 4B` lane
- **partial chunk 处理走 §11.4.3 shrunk paddedSize**：per-iter `paddedSize` 按真实 `rLen` 算，**UB 上不分配 extension 段、不预先填 0**
- **tmpBuf 仍 2 份**：slot 1 是 Reduce dst（每次循环被 Reduce 覆写），cacheBuf 跨循环持久
- **DoCaching / GetCacheID / FindNearestPower2 / cacheLevelStride 全部消失**（这些是缓存树寻址，false 路径不用）
- **Generic**：每个 chunk Reduce 前调 ClearInnerBurstTailPadVf 清行 pad（§11.3）；`rSplit == LastR` 下 `validR = rLen`（partial chunk 才有 chunk 末尾 pad，full chunk 退化为 no-op），`rSplit < LastR` 下 `validR = axisShape[LastR]`；Fast 算子任何情况都不调

#### 11.0.4 partial chunk 处理总览

partial chunk = 当前 R chunk 的 `rLen < rUbFactor`。两条 needs_bisection 路径处理策略：

| 路径 | 处理策略 | UB 上 extension 段 `[rLen, rUbFactor)` |
|------|---------|--------------------|
| needs_bisection=true（sum / mean）| ClearChunkExtensionVf + MergeTmpBufVf（§11.4.2）：每个 slot 在 partial 时把 chunk extension 段清为 identity，再走全段 merge | 物理存在，partial 时显式清为 identity |
| needs_bisection=false（max / min / prod / ...）| shrunk paddedSize（§11.4.3）：per-iter UB layout 按真实 `rLen` 算 | 不分配（逻辑上不属于本 iter 工作集）|

两路对外的形状不变量：**Phase A 主-尾配对的 aLen 必同**（仅 needs_bisection=true；由 aLoopIdx 是外层 loop 保证，主-尾两块在同一 aLoopIdx 内，参 §11.0.5 A 方向 garbage 隔离机制）。

行 pad（每行 LastR 末尾 `[R_inner, R_inner_align)`）的处理由 §11.3 `ClearInnerBurstTailPadVf` 单独负责，仅 **Generic + tail-R** 触发；Fast 算子任意情况都不需要。

具体 partial chunk 的几何与 VF 调用见 §11.4；UB 各 stage 数据排布见 §11.5。

#### 11.0.5 A 方向 garbage 隔离机制

R 方向（rSplit + LastR）的填 0 是硬性要求，因为 reduce 沿 R 走、残留会被累加进结果。**A 方向的 garbage 则被三条独立机制天然隔离，不污染最终输出**。这里把 A 方向 garbage 的三个来源以及它们各自的隔离机制说清楚：

**A 方向 garbage 的三个来源**：

1. **aSplit partial chunk 的尾段**：aSplit 自身按 `aUbFactor` 切 chunk，最后一个 aSplit chunk 可能不满，剩 `[aLen, aUbFactor)` 段是上轮残留
2. **aUbFactorAlign 的 align padding**（仅 aSplit == LastA 时）：`aUbFactor` 不是 `blockSize/sizeof(D_T)` 整数倍时，`aUbFactorAlign` 比 `aUbFactor` 大，多出的 `[aUbFactor, aUbFactorAlign)` 段是 buffer 分配后未触碰的残留
3. **innerAProdAlign 的 LastA align padding**（aSplit < LastA 时）：`axisShape[LastA]` 不齐 → `CeilAlign(axisShape[LastA], blockSize/sizeof(D_T))` 大于实际 → 多出位置残留

**三条隔离机制（按数据流顺序）**：

| 阶段 | 机制 | 起作用的原因 |
|------|------|-------------|
| Phase A `MergeTmpBufVf` **（仅 needs_bisection=true 路径）** | 主-尾必同 aLen | aLoopIdx 是外层 loop，主块与尾块在同一个 aLoopIdx 里被 ProcessOneRChunk 处理（aLen 由 aSplitChunkIdx 决定，同 aLoopIdx 必同 aLen），rIdx 不同但 aLen 必然相同。**A 方向主-尾在 UB 里的形状天然一致**，merge 没有错位风险。needs_bisection=false 路径无主-尾配对，此机制 vacuous |
| `Reduce` | 沿 R 维度合并，A 各位置独立 | `Pattern::Reduce::RA` / `AR` 把 R 维度合掉、保留 A 维度。每个 A entry 各自独立做 reduce，garbage A entry 的输出只影响它自己那一行，不串到 valid A entry |
| `CopyOut` | 按 actual `aUbFactor × innerAProd` 取行 | 输出 GM 上的 A 维度只有 actual 大小，没有 padding 位置。CopyOut 按真实 A 大小逐行搬出，padding/partial garbage 的输出位置不会被读取，自然丢弃 |

**结论**：三条机制串联起来，A 方向的 garbage 在 merge、reduce、output 三个阶段都被天然隔离到 valid A entries 之外，**不需要任何主动清零**。这是和 §11.3 / §11.4 的本质区别——R 方向 partial chunk（§11.4 ClearChunkExtensionVf + MergeTmpBufVf / shrunk paddedSize）与行 pad（§11.3 Generic 专用）有显式处理路径；A 方向 reduce 不沿 A 走、CopyOut 按 actual 取，三处 garbage 都被天然隔离，**任何路径都不需要主动清**。

---

### 11.1 Kernel 入口注册

主骨架代码在内核类里。入口函数（host 启动的 `__global__ __aicore__`）负责：解析 tiling、按模板参数分发、调用类的 Init/Process。

**入口签名**：

```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "<op>.h"             // normal 模板 kernel 类（原有）
#include "<op>_empty.h"       // 空 tensor 模板 kernel 类（新增，详见 §十二）

using namespace AscendC;

template <bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void reduce_normal_generic(
    GM_ADDR input0, GM_ADDR input1, /* ... 算子原型中的所有输入 ... */
    GM_ADDR output0, GM_ADDR output1, /* ... 算子原型中的所有输出 ... */,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    // 1) 注册 + 取 tiling
    REGISTER_TILING_DEFAULT(ReduceNormalGenericTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceNormalGenericTilingData, tilingData, tiling);

    // 2) dtype 走 DTYPE_X 编译期实例化（不进 tilingkey）；isEmptyTensor 编译期分发
    if constexpr (isEmptyTensor) {
        ReduceNormalGenericEmpty<DTYPE_INPUT0> op;          // empty 模板：不带 isTailR
        op.Init(input0, input1, /* ... */, output0, output1, /* ... */, &tilingData);
        op.Process();
    } else {
        ReduceNormalGeneric<DTYPE_INPUT0, isTailR> op;
        op.Init(input0, input1, /* ... */, output0, output1, /* ... */, &tilingData);
        op.Process();
    }
}
```

**约定**：

- **模板参数**：与 §三 的 tilingkey 保持一致——两个 bool（`isEmptyTensor`、`isTailR`）。dtype 走 `DTYPE_X` 编译期实例化（X 是算子原型里第一个输入的名字，框架自动按 fp16/bf16/fp32 各生成一份实例）。
- **normal vs empty 物理分文件**：normal kernel 类在 `<op>.h`，空 tensor kernel 类在 `<op>_empty.h`（详见 §十二）；入口文件同时 include 两者、按 `isEmptyTensor` 模板参数 `if constexpr` 分发。empty kernel 类**不带 `isTailR` 模板参数**（TilingKey 已固定 isTailR=0、空模板与 tail 类型无关）。
- **Reducer 不是模板参数**：每个算子的 reducer（sum / max / min / ...）在该算子 kernel 文件里**直接写死**，不通过 template 参数传递（见 §1.3 关于 Reducer 作为文档占位符的说明）。reduce_max 算子整份 kernel 都是 max-specific；不存在跨算子共享的 `template <typename Reducer, ...>` 基类。
- **入参顺序**：算子原型中输入顺序 + 输出顺序 + **固定末尾两参 `workspace` + `tiling`**。framework 约定的两个尾部参数不能省。
- **`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT`**：固定两行，让 kernel 拿到从 GM 反序列化的 tiling struct 指针。
- **不要把 dtype 放进 tilingkey**：会让二进制实例数 × 3。让框架的 `DTYPE_X` 模板特化承担。
- **每条 pattern 分支单独编译期分发**：if `isTailR == 0` 走 ARA 路径，否则走 AR；通过 `template <bool isTailR>` 的偏特化或类内 `if constexpr` 实现。

例子（SyncBatchNormGatherStatsWithCounts，6 输入 2 输出 2 attr）：

```cpp
#include "sync_batch_norm_gather_stats_with_counts.h"
#include "sync_batch_norm_gather_stats_with_counts_empty.h"

template <bool isEmptyTensor, bool isTailR>
__global__ __aicore__ void sync_batch_norm_gather_stats_with_counts(
    GM_ADDR mean_all, GM_ADDR invert_std_all, GM_ADDR count_all, GM_ADDR mean_broadcast,
    GM_ADDR count_sum, GM_ADDR running_var,
    GM_ADDR invert_std, GM_ADDR running_var_update,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SyncBatchNormGatherStatsWithCountsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsWithCountsTilingData, tilingData, tiling);

    if constexpr (isEmptyTensor) {
        SyncBatchNormGatherStatsWithCountsEmpty<DTYPE_MEAN_ALL> op;
        op.Init(mean_all, invert_std_all, count_all, mean_broadcast,
                count_sum, running_var,
                invert_std, running_var_update, &tilingData);
        op.Process();
    } else {
        SyncBatchNormGatherStatsWithCounts<DTYPE_MEAN_ALL, isTailR> op;
        op.Init(mean_all, invert_std_all, count_all, mean_broadcast,
                count_sum, running_var,
                invert_std, running_var_update, &tilingData);
        op.Process();
    }
}
```

`DTYPE_MEAN_ALL` 由框架根据 `Input("mean_all").DataType(...)` 自动生成，三种 dtype 各编译一份。最终 binary 数 = 3 (dtype) × (2 normal isTailR + 1 empty) = **9 份**（normal 6 + empty 3）。

---

### 11.2 主骨架伪码

主骨架按 `Reducer::needs_bisection` 编译期分两路。**两路共享 aLoop 调度**（§6.2 大小核字段 + §6.3 blockIdx → [aLoopStart, aLoopEnd) + §6.4 unravel），差异在内层 R loop。

> **重要提示**（见 §1.3）：下述伪码中的 `Reducer::xxx` 是**文档占位符**，类名 `OperatorKernel` 也是占位名。具体算子（reduce_max / reduce_sum / ...）实现时：
> - 类名换成算子自己的名字（如 `ReduceMaxKernel`、`SyncBatchNormGatherStatsWithCounts`）
> - 模板参数只剩 `<typename DType, bool isTailR>`（**不要把 Reducer 当成 C++ 模板参数**）
> - 所有 `Reducer::xxx` 按 §1.3 替换表替换为具体值 / API
> - `if constexpr (Reducer::needs_bisection)` 的死分支整段删（reduce_max 删 if 分支，reduce_sum 删 else 分支）
>
> 伪码下方保留 `Reducer::xxx` 写法，仅为文档同时展示两条 needs_bisection 路径。

```cpp
template <typename DType, bool isTailR>
class OperatorKernel {     // ← 占位名，每算子换成自己的类名
    void Init(...);
    void Process() {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= tilingData_->usedCoreNum) return;

        // blockIdx → [aLoopStart, aLoopEnd)（§6.3 大小核均衡）
        int64_t aLoopStart, aLoopEnd;
        if (blockIdx < aBigCoreCnt) {
            aLoopStart = blockIdx * aBigCoreLoopCnt;
            aLoopEnd   = aLoopStart + aBigCoreLoopCnt;
        } else {
            aLoopStart = aBigCoreCnt * aBigCoreLoopCnt
                       + (blockIdx - aBigCoreCnt) * aSmallCoreLoopCnt;
            aLoopEnd   = aLoopStart + aSmallCoreLoopCnt;
        }

        for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
            auto [aIdx, aSplitChunkIdx] = UnravelALoop(aLoopIdx);          // §6.4
            int64_t a_off = aSplitChunkIdx * aUbFactor;
            int64_t a_len = min(aUbFactor, axisShape[aSplitAxisIdx] - a_off);
            OuterIdx idx { aIdx, a_off, a_len };
            if constexpr (Reducer::needs_bisection) {
                // ─── A) 二分树路径（sum / mean）───
                // partial chunk 处理：ClearChunkExtensionVf + MergeTmpBufVf（§11.4.2）。
                // 每个 slot 在 partial 时显式清 chunk extension 段为 identity，再走全段 merge。
                ClearCacheTree();                                    // 每个 idx 一棵独立树
                int64_t rLoopCntTotal = tilingData_->rLoopCntTotal;
                int64_t bisectionPos  = FindNearestPower2(rLoopCntTotal);
                int64_t bisectionTail = rLoopCntTotal - bisectionPos;

                // Phase A：主-尾配对
                for (int64_t i = 0; i < bisectionTail; ++i) {
                    int64_t rLen_main = RLenOfChunk(i);
                    ProcessOneRChunk(idx, i,                 /*slot=*/0, /*paddedSize=*/rUbFactor);
                    if (rLen_main < rUbFactor) ClearChunkExtensionVf<Reducer, isTailR>(/*slot=*/0, rLen_main);

                    int64_t rLen_tail = RLenOfChunk(i + bisectionPos);
                    ProcessOneRChunk(idx, i + bisectionPos,  /*slot=*/1, /*paddedSize=*/rUbFactor);
                    if (rLen_tail < rUbFactor) ClearChunkExtensionVf<Reducer, isTailR>(/*slot=*/1, rLen_tail);

                    // Generic + rSplit == LastR：清 head 段（ClearChunkExtensionVf 不覆盖）
                    if (isTailR && rSplit == LastR && !Reducer::is_fast_path) {
                        if (rLen_main < rUbFactor) ClearInnerBurstTailPadVf<Reducer>(/*slot=*/0, /*validR=*/rLen_main);
                        if (rLen_tail < rUbFactor) ClearInnerBurstTailPadVf<Reducer>(/*slot=*/1, /*validR=*/rLen_tail);
                    }

                    // 全段 merge：dtype-agnostic / 几何-agnostic，覆盖全 padded UB tile
                    MergeTmpBufVf<Reducer>();

                    if (isTailR && /* multi-R */ rSplit != LastR && /* Generic op */ !Reducer::is_fast_path) {
                        // multi-R Generic：清 valid 行内的 LastR row pad
                        ClearInnerBurstTailPadVf<Reducer>(/*validR=*/axisShape[LastR]);
                    }
                    ReduceOnTmpBuf0<Reducer, isTailR>();                 // 派发 ReduceSum / ReduceMax / ...
                    DoCaching(GetCacheID(i));
                }
                // Phase B：单块（可能 partial，§11.4.1 informational）
                for (int64_t i = bisectionTail; i < bisectionPos; ++i) {
                    int64_t rLen = RLenOfChunk(i);
                    ProcessOneRChunk(idx, i, /*slot=*/0, /*paddedSize=*/rUbFactor);
                    if (rLen < rUbFactor) ClearChunkExtensionVf<Reducer, isTailR>(/*slot=*/0, rLen);
                    if (isTailR && rSplit == LastR && !Reducer::is_fast_path) {
                        if (rLen < rUbFactor) ClearInnerBurstTailPadVf<Reducer>(/*slot=*/0, /*validR=*/rLen);
                    }
                    if (isTailR && /* multi-R */ rSplit != LastR && /* Generic op */ !Reducer::is_fast_path) {
                        ClearInnerBurstTailPadVf<Reducer>(/*validR=*/axisShape[LastR]);
                    }
                    ReduceOnTmpBuf0<Reducer, isTailR>();
                    DoCaching(GetCacheID(i));
                }

                auto result = GetCacheRoot();
                Reducer::post_op(result);                              // mean: × invRTotal
                PostElewise(result);
                CopyOut(idx, result);

            } else {
                // ─── B) 简化路径（max / min / prod / any / all）───
                // partial chunk 处理：shrunk paddedSize（§11.4.3）。每个 chunk 按其真实 rLen 算 paddedSize，
                // UB layout 上不存在 "extension" 段。DataCopyPad params / ReduceSum srcShape per-iter 重算。
                // cacheBuf 物理上仍 16 KB（与 true 路径同 UB 分配），用作跨 R 循环持久的临时累加器（仅前 aTotal lane 实际用）；无 Phase A/B
                InitCacheBufFlat<Reducer>(cacheBuf_ub_);                        // cacheBuf_ub_[0..aTotal) = Reducer::identity
                int64_t rLoopCntTotal = tilingData_->rLoopCntTotal;

                for (int64_t i = 0; i < rLoopCntTotal; ++i) {
                    int64_t rLen = RLenOfChunk(i);
                    // shrunk paddedSize：partial chunk 按 chunk 真实大小走，无 extension 几何
                    //   rSplit == LastR：rSplit 是 burst-tail 轴，chunk 真实大小需 CeilAlign 到 BS_INPUT 边界（DataCopyPad pad 要求）
                    //   rSplit <  LastR：rSplit 是 chunk 计数轴（外层），直接 rLen
                    int64_t paddedSize = (isTailR && rSplit == LastR)
                                       ? CeilAlign(rLen, BS_INPUT)
                                       : rLen;
                    ProcessOneRChunk(idx, i, /*slot=*/0, paddedSize);
                    if constexpr (isTailR && /* Generic op */ !Reducer::is_fast_path) {
                        // rSplit <  LastR (Generic)：每 chunk 清 LastR row pad；
                        // rSplit == LastR (Generic + partial)：清 chunk 尾段 pad
                        int64_t validR = (rSplit == LastR) ? rLen : axisShape[LastR];
                        ClearInnerBurstTailPadVf<Reducer>(validR);
                    }
                    ReduceOnTmpBuf0<Reducer, isTailR>(/*srcShape={..., paddedSize × innerRProdAlign}*/);  // 写到 tmpBuf[1] 前 aTotal lane
                    CacheBufFlatCombine<Reducer>(cacheBuf_ub_, /*src=*/tmpBuf[1]);
                    //  ↑ 一个 __VEC_SCOPE__ 内：Load(cacheBuf_ub_) → combine(., tmpBuf[1]) → Store(cacheBuf_ub_)
                }

                Reducer::post_op(cacheBuf_ub_);                          // 当前 false 路径无 post_op，no-op
                PostElewise(cacheBuf_ub_);
                CopyOut(idx, cacheBuf_ub_);
            }
        }
    }
};
```

> **needs_bisection=false 路径下 cacheBuf 的用法**：
> - **物理上是同一块 cacheBuf 16 KB**（与 true 路径完全相同 UB 分配，TilingData / 偏移完全一致）。
> - **只用前 `aTotal × 4B` lane**（fp32 视图）作为跨 R 循环持久的累加器；剩余 lane 闲置（不影响正确性）。
> - **为什么必须落 UB**：regbase `RegTensor` 一出 `__VEC_SCOPE__` 就没了，跨循环累加器必须存 UB；cacheBuf 这块本来就分配的 16 KB 正好担任此角色，无需新申请 buffer。
> - 文档里 `cacheBuf[0..aTotal)` 记号表示 "cacheBuf 这块 buffer 的前 `aTotal` 个 fp32 lane"，是 false 路径累加器的所在。

> **cache tree 单元不变量**：cache tree 单元 = `aUbFactorAlign × innerAProdAlign` 个 fp32，配合 §5.0.2 cacheBuf 硬约束 `cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufUbSize`。**每个 aLoopIdx 对应一棵独立 cache tree**（外层 A 不同 idx 间 cache tree 重新初始化），cache tree 单元天然不包含跨 aLoopIdx 数据，§5.0.2 硬约束公式不出现外层 A 因子。`needs_bisection == false` 时 cacheBuf 仅做单层临时累加器，同样按 aLoopIdx 重置。

`ReduceOnTmpBuf0<isTailR>()`（每算子里实现）按 `if constexpr` 在编译期派发 Pattern；reduce 算子本身由算子作者直接写死。**伪码示意**：

```cpp
// reduce_max 算子里的实际写法（举例）
template <bool isTailR>
__aicore__ inline void ReduceMaxOnTmpBuf0(...) {
    constexpr auto Pattern = isTailR ? AscendC::Pattern::Reduce::RA
                                     : AscendC::Pattern::Reduce::AR;
    AscendC::ReduceMax<float, Pattern, /*srcInnerPad=*/true>(...);
}
// reduce_sum 算子里同位置写成 AscendC::ReduceSum<...>，其他同理
```

> 命名注意：AscendC 的 `Pattern::Reduce::RA` 表示"沿 R 轴 reduce、保留 A 轴"，与本文 UB pattern 命名"尾轴是 A→RA"是同义但角度不同 —— 关键是和算子需求一致，**沿哪根轴 reduce 取决于 UB 内 R 在内或外**。

**ReduceXxx API 硬约束**（来自 `adv_api/reduce/reduce.h`；以 `ReduceSum-91.md` 为参考实现，其他 ReduceMax / ReduceMin / ReduceProd / ReduceAny / ReduceAll 同族同约束）：

| 约束 | 含义 | 在 normal 模板下的体现 |
|------|------|--------------------|
| **src / dst 地址不可重叠** | 同一 ub 起点不能既作 src 又作 dst | 本骨架用 `src = tmpBuf[0]`、`dst = tmpBuf[1]`，两块独立 TBuf |
| **sharedTmpBuffer 与 src/dst 不可重叠** | sharedTmpBuffer 是 API 内部 scratch | 本骨架走 `isReuseSource=true` + 自动分配重载（内部 PopStackBuffer），src 即 scratch、不需用户管。若改 `isReuseSource=false` 且要保留 src，必须传一块 ≥ srcTensor 的独立 fp32 buffer（与 src/dst 不重叠）→ tmpBuf 从 2 份变 3 份 |
| **不处理累加溢出** | 大数值 / 长 R 累加可能 overflow | fp16/bf16 输入必须先 Cast 到 fp32 做 reduce；中间 tmpBuf 永远是 fp32 |
| **`srcInnerPad` 参数** | true = 最内层轴数据按 32B 对齐填充 | tail R 路径必须传 `true`；**Generic + tail R** 还需按 §11.3 决策表调 `ClearInnerBurstTailPadVf` 清行 pad（Fast 算子不调）；tail A 路径可填 `true` 也可 `false`（最内 A 是输出方向、对齐 padding 不影响 reduce 结果） |

> **`isReuseSource` 与 src 保留**：本骨架用 `isReuseSource=true`——API 把 src（tmpBuf[0]）当内部 scratch，**调用后 src 内容失效**。normal 模板下这没问题：下一轮 CopyIn → CastSquare 会重新覆盖 tmpBuf[0]，从不在 Reduce 之后复读 src。
>
> **若算子在 Reduce 之后还要复用 src**（如 reduce 结果要和原始 src 再做 elewise），必须改成 `isReuseSource=false` 并显式传入 `sharedTmpBuffer`（重载1），大小 ≥ srcTensor、dtype = fp32、且**与 src / dst 地址不重叠**。这意味着 tmpBuf 要从 2 份增加到 3 份（src / dst / sharedTmpBuffer），§四 tilingdata、§5.0.3 UB 预算、§九 layout 需同步加一份。

`srcShape` 是 `uint32_t[2] = {外层维, 内层维}`，对应 UB 物理布局：

- **tail R** (UB = `[A_bundle, R_bundle]`)：`srcShape = {aUbFactorAlign × innerAProdAlign, rUbFactorAlign × innerRProdAlign}`，Pattern = `AR`（reduce 内层 R）
- **tail A** (UB = `[R_bundle, A_bundle]`)：`srcShape = {rUbFactorAlign × innerRProdAlign, aUbFactorAlign × innerAProdAlign}`，Pattern = `RA`（reduce 外层 R）

最内层 `srcShape[1]` 必须按 padded 算（含 LastR 或 LastA 的 CeilAlign 因子），不能按 actual——这是 `srcInnerPad=true` 的几何前提。tail-R 下 `rSplit == LastR` + 非对齐 axisShape 时 `rUbFactorAlign > rUbFactor`；tail-A 下 `rUbFactorAlign == rUbFactor`，两路统一用 `rUbFactorAlign` 表达。

### 11.3 Generic 算子的内 burst-tail 行 pad 清零（`ClearInnerBurstTailPadVf`）

本节负责清除 tail-R 下 **DataCopyPad isPad 写出的"行内 pad"区**，让 `pre_elewise(pad_value) ≠ identity` 的 Generic 算子也能正确 Reduce。VF 命名 **`ClearInnerBurstTailPadVf`**。

适用范围（trigger 条件）按 path × R 几何分：

| path | R 几何 | 是否需要本 VF |
|---|---|---|
| **Fast**（`pre_elewise(pad_value) == identity`，如 sum / sum+square / sum+abs / max[fp]）| 任意 | ❌ DataCopyPad isPad 写入 pad_value 经 pre_elewise 后已等价 identity，行 pad 区天然无害 |
| **Generic** + `rSplit < LastR`（多 R 轴 climb 已外移）| 任意 chunk | ✅ 每条 valid R 行的 LastR 行尾 `[R_inner, R_inner_align)` 经 pre_elewise 后非 identity，必须清 |
| **Generic** + `rSplit == LastR` + bisection=true | partial chunk only（per slot 独立判断）| ✅ ClearChunkExtensionVf 起点 32B 对齐不覆盖 head 段 `[rLen × innerRPA, CeilAlign(...))`；该段 DataCopyPad rightPadding 填 paddingValue，经 pre_elewise 后非 identity，必须清；调用时机见 §11.3.4 |
| **Generic** + `rSplit == LastR` + bisection=false | partial chunk only | ✅ shrunk paddedSize 后 chunk 末尾 `[rLen, CeilAlign(rLen, BS_INPUT))` 是非 identity pad，需清 |

tail-A 任何 path 都不需要——burst 尾轴是 A，"行内 pad" 这个概念在 R 方向不存在；LastA 方向的 pad lane 由 CopyOut blockLen 丢弃、不入 Reduce 结果。

> 上表给出 ❌/✅ 总览；具体每行 ✅ 情形的调用时机与 `validR` 取值见 §11.3.4。

#### 11.3.1 为什么必须清零（仅 Generic）

DataCopyPad isPad 写入 `pad_value` 时，行内 `[R_inner, R_inner_align)` 段被填 `pad_value`：
- **Fast 算子**：`pre_elewise(pad_value)` 与 `Reducer::identity` 在 fp32 视图下等值（如 `square(0)=0`、`abs(0)=0`），Reduce 沿 R 累加这段 lane 等价于累加 identity，结果不变 → 不需要清
- **Generic 算子**：`pre_elewise(pad_value)` ≠ `Reducer::identity`（如 `exp(0)=1`、`log(0)=-inf`），Reduce 沿 R 累加这段非 identity lane 会污染 valid A lane 的结果 → **必须清成 `Reducer::identity`**

#### 11.3.2 清零位置与行数

**关键尺寸定义**（贯穿 §11、§9、§13）：

| 符号 | 含义 | 取值 |
|------|------|------|
| `R_inner` | **当前 chunk 在内 burst-tail 方向**的有效列数（pre-padding） | `rSplit < LastR`：`axisShape[LastR]`（每条 LastR 行；含单/多 R 但 climb 已外移）<br>`rSplit == LastR` + bisection=false partial chunk：`rLen`（chunk 真实长度；含单 R 与多 R climb 未外移）|
| `R_inner_align` | UB 上每行的实际占用（post-padding，fp32 元素数）| `CeilAlign(R_inner, blockSize / sizeof(D_T))` |

> ⚠ `rSplit == LastR` + bisection=false 下 `R_inner = rLen` per-iter 可能不同：last chunk 是 partial 时残量；其他 chunk full（此时 `R_inner == rUbFactor`，按 §11.4.3 shrunk paddedSize 会 CeilAlign 到 BS_INPUT 边界，full chunk 的 paddedSize == rUbFactor 本就 BS_INPUT 对齐 → 行 pad 为空 → ClearInnerBurstTailPadVf 退化为 no-op，由 wrapper 在调用前用 `if (R_inner < R_inner_align)` 跳过）。
>
> ⚠ `rSplit < LastR` 下 `R_inner = axisShape[LastR]` 与 chunk 无关，所有 chunk（含 full / partial）行 pad 形态一致，每次 Reduce 前都需要清。

清零操作发生在 **tmpBuf（fp32）** 上，但 padding 数量由**原始输入类型 InputT** 决定——CopyIn 时 DataCopyPad 按 InputT 的 block size 对每行做尾部对齐；cast b16→fp32 **元素数守恒**，所以 fp32 视图下行内有效元素数与 padding 元素数都不变，但跨 block 的分布要按 **TmpT=fp32 的 block size (BS=8)** 重新算。

- **InputT block size**：b16=16，fp32=8（用于确定 CopyIn 的行宽）
- **TmpT block size** = 8（用于 mask/StoreAlign 的块边界）
- **行宽**（fp32 元素数）`rowStride = ceil(R_inner / BS_InputT) × BS_InputT`
  - 例：b16 + R_inner=7 → rowStride=16；fp32 + R_inner=7 → rowStride=8
- **每行有效区** `[0, R_inner)`，**padding 区** `[R_inner, rowStride)`
- **跨 fp32 block 情况**：当 `InputT=b16` 且 padding 长度 ≥ 8，padding 会跨 ≥ 2 个 fp32 block
  - 例：b16 + R_inner=7 → padding `[7, 16)` 跨 fp32 block 0（lane 7）和 block 1（全块）
  - 例：b16 + R_inner=20 → padding `[20, 32)` 跨 fp32 block 2（lanes 4–7）和 block 3（全块）
- **行数** `rowCnt` 按 bisection / R 轴数组合：

  | 路径 | `rowCnt` 公式 |
  |------|--------------|
  | `rSplit < LastR` + bisection=true（任意 chunk）| `aUbFactorAlign × innerAProdAlign × rUbFactor × (innerRProdAlign / R_inner_align)` |
  | `rSplit < LastR` + bisection=false + partial chunk | `aUbFactorAlign × innerAProdAlign × rLen × (innerRProdAlign / R_inner_align)` |
  | `rSplit == LastR` + bisection=true + partial chunk（per slot）| `aUbFactorAlign × innerAProdAlign`（每个 A entry 一行，head pad 在 `[rLen, CeilAlign(rLen, BS_TMP))`）|
  | `rSplit == LastR` + bisection=false + partial chunk | `aUbFactorAlign × innerAProdAlign`（每个 A entry 一行，shrunk chunk 内只一段 pad）|

  公式说明：tail-R 下 A 不补，`innerAProd == innerAProdAlign`；R 端的 `innerRProdAlign / R_inner_align` 让 LastR 的 CeilAlign 因子抵消，剩下"非最内 R 轴"乘积，等于 UB 内 LastR 行总数 = burst 行数。

  > bisection=true + `rSplit < LastR` 下按 `rUbFactor` 全段清是正确处理（chunk extension 段经 §11.4.2 ClearChunkExtensionVf 已为 identity，行 pad 清叠加后仍是 identity，Reduce 读全段无副作用）；bisection=true + `rSplit == LastR` 下 partial 时 head 段在 `[rLen, CeilAlign(rLen, BS_TMP))`、full chunk 时 rLen == rUbFactor 已 FloorAlign 对齐 → rowStride == validR → VF wrapper `if (validR < rowStride)` 早 return；bisection=false 下 shrunk layout 物理上只分配 `rLen` 行的工作集，必须用 `rLen` 避免 `StoreAlign` 写过本 iter 的工作集（虽然 buffer 物理仍在，仍属"未分配语义区"）。

#### 11.3.3 实现策略（regbase）

按 [[ascendc-regbase-vf-programming]] 的 VF 编程规范：**标量与判断全部在 `__VEC_SCOPE__` 外算好**，VF 内只剩 uint16_t 循环 + Reg API。

> 以下 VF 在每个算子里独立实现；`Reducer::identity` 是 §1.3 文档占位符，写代码时替换为该算子的具体字面值（sum→`0.0f`、max→`-INFINITY` 等）。模板参数不带 Reducer。

```cpp
template <typename InputT, typename TmpT = float>   // tmpBuf 固定 fp32
__aicore__ inline void ClearInnerBurstTailPadVf(__ubuf__ TmpT* base,
                                                 uint32_t rowCnt,
                                                 uint32_t rowStride,      // UB 行步距（元素数，调用方算）
                                                 uint32_t validR)         // R_inner（业务有效列数）
{
    constexpr uint32_t BS_INPUT = 32 / sizeof(InputT);      // CopyIn 对齐用：b16=16，fp32=8
    constexpr uint32_t BS_TMP   = 32 / sizeof(TmpT);        // VL 视窗下块边界用：fp32=8
    static_assert(sizeof(TmpT) >= sizeof(InputT), "TmpT must be wider or equal to InputT");

    // ─── VEC_SCOPE 外：VL 视窗起点、mask 覆盖范围全部预算好 ───
    // rowStride 由调用方提供：
    //   Case 1 (rSplit < LastR)            : R_inner_align = CeilAlign(axisShape[LastR], BS_INPUT)
    //   Case 2 (rSplit==LastR, bisection=false partial): shrunk paddedSize = CeilAlign(rLen, BS_INPUT)
    //   Case 3 (rSplit==LastR, bisection=true  partial): rUbFactorAlign × innerRPA
    //   行内 padding 范围 = [validR, CeilAlign(validR, BS_INPUT)) ⊆ [validR, rowStride)
    if (validR >= rowStride) return;                        // 无 padding，直接返回

    // VL 视窗：从最后一个含 valid 数据的 fp32 block 起点开始（必 block 对齐）
    //   一次 StoreAlign 覆盖 VL = 64 fp32 lane，足以一次性覆盖所有 padding：
    //   最大 padding 长度 = (BS_INPUT - 1) + (BS_TMP - 1) ≤ 22 lane ≪ 64 lane
    uint32_t padEndInRow         = ((validR + BS_INPUT - 1) / BS_INPUT) * BS_INPUT;   // CeilAlign(validR, BS_INPUT)
    uint32_t partialBlockIdx     = validR / BS_TMP;         // VL 视窗起点对应的 fp32 block 下标
    uint32_t partialStartInBlock = validR % BS_TMP;         // 视窗内"保留"段长度（=0 时整窗清零）
    uint32_t padEnd              = padEndInRow - partialBlockIdx * BS_TMP;  // 视窗内 padding 结束 lane

    uint16_t rowCntU16  = static_cast<uint16_t>(rowCnt);
    int32_t  rowStrideI = static_cast<int32_t>(rowStride);
    int32_t  windowOff  = static_cast<int32_t>(partialBlockIdx * BS_TMP);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<TmpT> idReg;
        AscendC::Reg::Duplicate(idReg, static_cast<TmpT>(Reducer::identity));   // 不是 0：max→-inf, prod→1, ...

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
            AscendC::Reg::StoreAlign(base + rowOff + windowOff, idReg, padMask);
        }
    }
}
```

要点：

- **双类型必需**：`InputT` 决定 CopyIn 行宽（`BS_INPUT`），`TmpT` 决定 mask/StoreAlign 块边界（`BS_TMP`）。**Cast 元素数守恒**意味着 fp32 视图下行长 = b16 视图下行长，但跨 fp32 block 数会增加（b16 + R_inner=7 → padding 跨 2 fp32 block）
- **单 store 覆盖所有 padding**：`StoreAlign` 一次写 VL=64 fp32 lane，padding 长度上限 `(BS_INPUT-1)+(BS_TMP-1) ≤ 22 lane` 远小于 VL，跨多 fp32 block 的 padding 在一个视窗里全部 mask 出来，**不需要内层 block 循环**
- **统一 mask 构造**：`mask(padEnd) AND NOT mask(partialStartInBlock)` 同时处理 aligned/非 aligned/跨块三种情形；`partialStartInBlock=0` 时 `NOT mask(0) = all`，自动退化
- **VF 规范遵循**：所有标量在 `__VEC_SCOPE__` 外，VF 内只剩单层 `uint16_t` row 循环 + Reg API，无 if/else（详见 [[ascendc-regbase-vf-programming]]）
- **mask 三段精确边界**（VL 视窗内 lane 编号）：`[0, partialStartInBlock)` 保留 valid（最内 R 尾部有效数据，被清掉就破坏 Reduce 结果）、`[partialStartInBlock, padEnd)` 写 `Reducer::identity`、`[padEnd, 64)` 不写过界
- **为什么走 regbase 而不是 membase `Duplicate`**：padding 起点 `R_inner` 通常**不是 block 对齐的**，membase Level 2 `Duplicate(tensor[offset], 0, count)` 在 `tensor[offset]` 非 block 对齐时不可用；regbase masked `StoreAlign` 可以精确控制 lane
- **`if constexpr (isTailR)` 编译期分发**：tail A 路径完全不生成清零代码，零运行时开销
- **base 类型固定 fp32**：tmpBuf 是 fp32（精度需要），`InputT` 仅用于推 `BS_INPUT`

#### 11.3.4 调用时机

仅 **Generic 算子 + tail-R** 场景调用，按 §11.3 开头表的"是否需要本 VF"列决定具体调用点：

- **`rSplit < LastR`**（多 R 轴 climb 已外移）：每个 chunk 的 Reduce 之前调一次（bisection=true 主骨架在 Phase A `MergeTmpBufVf` 之前 + Phase B `ClearChunkExtensionVf` 之后；bisection=false 在 `ProcessOneRChunk` 之后），`validR = axisShape[LastR]`，`rowStride = R_inner_align = CeilAlign(axisShape[LastR], BS_INPUT)`，rowCnt 见 §11.3.2 表
- **`rSplit == LastR` + bisection=true**：每 partial chunk 在 `ClearChunkExtensionVf` 之后、`MergeTmpBufVf` 之前调一次（per slot 独立判断 `rLen < rUbFactor`），`validR = rLen_of_that_slot`，`rowStride = rUbFactorAlign × innerRPA`（single-R 下即 rUbFactorAlign），rowCnt = aBundle（每行一段 head pad）。原因：`ClearChunkExtensionVf` 起点 `CeilAlign(rLen × innerRPA, 8)` 不覆盖 head 段 `[rLen × innerRPA, CeilAlign(...))`；DataCopyPad rightPadding 把 head 段填 `paddingValue`，经 pre_elewise 后非 identity，必须抹回。full chunk 时 wrapper 内 `if (validR >= rowStride)` 早 return
- **`rSplit == LastR` + bisection=false partial chunk**：`ProcessOneRChunk` 之后，`validR = rLen`（当前 chunk 真实长度），`rowStride = CeilAlign(rLen, BS_INPUT)`（= shrunk paddedSize），rowCnt = aBundle

Fast 算子任何情形不需要本 VF：head 段经 pre_elewise 仍 = identity，对累加无影响。

> 不要在 CopyIn 阶段清零（即便 DataCopyPad 支持 `paddingValue=identity`）——pre-elewise 会破坏 identity；只有 Reduce 之前清零才是真有效。

> `rSplit < LastR` 下 `validR = axisShape[LastR]` 与 chunk 无关，是常量。bisection=true Phase A 中 main / tail 任何 chunk 主体大小不同也不影响（行 pad 概念只看 LastR 行尾、不看 rSplit chunk）。

#### 11.3.5 算子作者查表：本算子走 Fast 还是 Generic

新算子接入时按下表确定本算子是否需要 `ClearInnerBurstTailPadVf`。**判定核心条件**：DataCopyPad 写入 padding 区后，经过 pre_elewise 变换得到的值，在 fp32 视图下是否等于 `Reducer::identity`。

| 算子语义 | `pad_value` | `pre_elewise(pad_value)` 在 fp32 视图下 | 是否等于 `Reducer::identity` | path | 调用 `ClearInnerBurstTailPadVf`？ |
|---|---|---|---|---|---|
| sum（纯加） | 0 | 0 | 等于 0（sum.identity） | Fast | 否 |
| sum + square（EuclideanNorm） | 0 | square(0) = 0 | 等于 0 | Fast | 否 |
| sum + abs（L1Norm） | 0 | abs(0) = 0 | 等于 0 | Fast | 否 |
| sum + log | 0 | log(0) = −inf | 不等于 0 | Generic | 是（`rSplit < LastR` / `rSplit == LastR` + bisection=false partial chunk） |
| sum + exp | 0 | exp(0) = 1 | 不等于 0 | Generic | 是（同上） |
| max（InputT 可表 −inf，如 fp16 / bf16 / fp32） | −inf | −inf | 等于 max.identity | Fast | 否 |
| max（InputT 无法表 identity，如 int8） | InputT 可表的极小值（非 −inf） | 同左 | 不等于 max.identity | Generic | 是 |
| prod | 1 | f(1) 视算子而定 | 视 `f(1) == 1` 而定 | 视情况 | 视情况 |

**CopyIn 前置约束**（Fast path 才有效）：

- Fast path 算子必须 CopyIn 时 `isPad = true`，且 `paddingValue` 与 `Reducer::identity` 在 InputT 域内可表达；否则不能走 Fast。
- 严禁让 Fast path 走到「`isPad = false` 或 `leftPadding = rightPadding = 0` 且 `blockLen` 不 32B 对齐」这条 DataCopyPad 路径——dummy 会被填成 valid 数据的首元素值（参 [[DataCopyPad_detail]] §6.2 / §十二 #1），首元素值 ≠ identity，破坏 Fast path 的正确性前提。

---

### 11.4 partial chunk 几何与处理

partial chunk = 当前 chunk 的 `rLen < rUbFactor`。trigger 条件：`axisShape[rSplit]` 不是 `rUbFactor` 整数倍，最后一个 chunk 是 partial。本节描述两条 needs_bisection 路径下 partial chunk 的处理策略；具体 UB 数据排布详见 §11.5。

> **full chunk 退化形态**（即 `rLen == rUbFactor`，常态）：
> - **needs_bisection=true**：`ClearChunkExtensionVf` 用 `if (rLen < rUbFactor)` 跳过；`MergeTmpBufVf` 仍跑全段（与 partial 同形）
> - **needs_bisection=false**：`shrunk paddedSize == rUbFactor`，UB layout 占满 buffer，与 partial chunk 唯一差异是没有"末尾未分配区"
> - **两路 full chunk 下** §11.5 的 8 个场景 stage 图把 "extension 段" 视为 valid 即可；§11.3 ClearInnerBurstTailPadVf 在 wrapper 用 `if (R_inner < R_inner_align)` 跳过
>
> 一句话：**§11.4 / §11.5 描述的都是 partial chunk**；full chunk 是退化形态。

#### 11.4.1 partial chunk 在两条 needs_bisection 路径下的位置分布（informational）

**needs_bisection=true 路径** partial 分布：

- 单 R 轴 + `rLoopCntTotal` 非 2 的幂：partial 唯一出现在 `rIdx = rLoopCntTotal − 1`，落在 Phase A 某一对的 tail（`main_idx = bisectionTail − 1`）
- 单 R 轴 + `rLoopCntTotal` 是 2 的幂：`bisectionPos == rLoopCntTotal`，`bisectionTail == 0`，Phase A 空，Phase B 覆盖 `[0, rLoopCntTotal)`，partial 落在 Phase B slot 0
- multi-R 轴（∏外层R > 1）：partial 出现 ∏外层R 次（每个外层 R iteration 内的最后一个 `rChunkIdx`），main / tail / Phase B 都可能命中

⚠ 本节描述不影响 partial 处理策略：`rLen < rUbFactor` 时所有 slot 一致按 §11.4.2 处理（`ClearChunkExtensionVf` 清 chunk extension 段为 identity，再 `MergeTmpBufVf` 全段 merge），与 partial 命中位置无关。

**needs_bisection=false 路径**：

- 单循环 `i ∈ [0, rLoopCntTotal)`
- partial 在 `i = rLoopCntTotal − 1`
- shrunk paddedSize per-iter，extension 段不分配（§11.4.3）

#### 11.4.2 needs_bisection=true 的 full merge + ClearChunkExtensionVf

partial chunk 命中任意 slot（Phase A main / tail / Phase B）时，先把 slot 的 chunk extension 段清为 identity，再 `MergeTmpBufVf` 沿全 padded UB tile 加。

**slot 内布局**（partial 清零完毕后，per A entry）：

```
lane 0 .. rLen × innerRPA − 1                            →  valid（pre_elewise(x)）
lane rLen × innerRPA .. rUbFactorAlign × innerRPA − 1    →  identity（ClearChunkExtensionVf 清）
```

`ReduceSum` 沿 R 全段读 slot 0 `[0, rUbFactorAlign × innerRPA)`，identity 段对结果零贡献：

```
result[k] = Σ_{r=0..rLen−1} combine(slot[r,k])
         = chunk_sum[k]    ✓
```

**VF 几何**：

- **tail-R**：rSplit chunk extension 分散在每个 A entry 内 → 2D 循环
  - 外层 `for a_idx in [0, aBundleEntries)`，`aBundleEntries = aUbFactorAlign × innerAProdAlign`
  - 内层 `for lane in [extStart, aStride)` 步长 VL；`aStride = rUbFactorAlign × innerRPA`
  - 起点 `extStart = CeilAlign(rLen × innerRPA, BS_TMP)`（fp32 视图 BS_TMP=8）保证 StoreAlign 32B 对齐
  - 头段 `[rLen × innerRPA, extStart)` 由 DataCopyPad rightPadding 兜底（§8.3.4）
  - VF 内 2 层 `uint16_t` 循环 + Reg API，满足 [[ascendc-regbase-vf-programming]] ≤ 4 层约束

- **tail-A**：rSplit 在 UB 最外层 → 单段连续
  - `cellElems = aUbFactorAlign × innerAProdAlign × innerRProdAlign`
  - 清 `[rLen × cellElems, rUbFactor × cellElems)`，单层 1D 循环 + VL 余数 mask

##### 11.4.2.1 ClearChunkExtensionVf 伪码（tail-R / tail-A 双分支）

```cpp
template <typename T = float, bool isTailR>
__aicore__ inline void ClearChunkExtensionVf(
    __ubuf__ T* slotBase,             // tmpBuf[slot]
    uint32_t aBundleEntries,          // tail-R: aUbFactorAlign × innerAProdAlign
    uint32_t innerRPA,                // tail-R: innerRProdAlign（tail-A 视图传 1）
    uint32_t cellElems,               // tail-A: aUbFactorAlign × innerAProdAlign × innerRProdAlign（tail-R 视图传 0）
    uint32_t rUbFactor,
    uint32_t rUbFactorAlign,
    int64_t rLen)                     // 调用前已保证 rLen < rUbFactor
{
    constexpr uint32_t VL = 64;
    constexpr uint32_t BS_TMP = 8;    // 32 / sizeof(fp32)

    if constexpr (isTailR) {
        const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
        const uint32_t extStart  = (rLenInner + BS_TMP - 1) / BS_TMP * BS_TMP;
        const uint32_t aStride   = rUbFactorAlign * innerRPA;
        if (extStart >= aStride) return;
        const uint32_t extLanes  = aStride - extStart;
        const uint32_t repPerA   = (extLanes + VL - 1) / VL;
        const uint16_t aU16      = static_cast<uint16_t>(aBundleEntries);

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<T> idReg;
            AscendC::Reg::Duplicate(idReg, static_cast<T>(Reducer::identity));
            for (uint16_t a = 0; a < aU16; ++a) {
                int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
                uint32_t remaining = extLanes;
                for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                    int32_t off = aOff + static_cast<int32_t>(extStart) +
                                  static_cast<int32_t>(r) * static_cast<int32_t>(VL);
                    auto mask = AscendC::Reg::UpdateMask<T>(remaining);
                    AscendC::Reg::StoreAlign(slotBase + off, idReg, mask);
                }
            }
        }
    } else {  // tail-A
        const uint32_t startElem  = static_cast<uint32_t>(rLen) * cellElems;
        const uint32_t totalClear = (rUbFactor - static_cast<uint32_t>(rLen)) * cellElems;
        const uint32_t repCount   = (totalClear + VL - 1) / VL;

        __VEC_SCOPE__ {
            AscendC::Reg::RegTensor<T> idReg;
            AscendC::Reg::Duplicate(idReg, static_cast<T>(Reducer::identity));
            AscendC::Reg::MaskReg mask;
            uint32_t remaining = totalClear;
            for (uint16_t i = 0; i < static_cast<uint16_t>(repCount); ++i) {
                int32_t off = static_cast<int32_t>(startElem) +
                              static_cast<int32_t>(i) * static_cast<int32_t>(VL);
                mask = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::StoreAlign(slotBase + off, idReg, mask);
            }
        }
    }
}
```

##### 11.4.2.2 MergeTmpBufVf 伪码（dtype-agnostic / 几何-agnostic）

```cpp
template <typename T = float>
__aicore__ inline void MergeTmpBufVf(
    __ubuf__ T* p0,                   // tmpBuf[0]
    __ubuf__ T* p1,                   // tmpBuf[1]
    uint32_t totalElems)              // aUbFactorAlign × innerAProdAlign × rUbFactorAlign × innerRProdAlign
{
    constexpr uint32_t VL = 64;
    uint16_t repU16 = static_cast<uint16_t>((totalElems + VL - 1) / VL);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<T> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = totalElems;
        for (uint16_t i = 0; i < repU16; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(VL);
            mask = AscendC::Reg::UpdateMask<T>(remaining);
            AscendC::Reg::LoadAlign(aReg, p0 + off);
            AscendC::Reg::LoadAlign(bReg, p1 + off);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);     // 占位：Reducer::combine
            AscendC::Reg::StoreAlign(p0 + off, aReg, mask);
        }
    }
}
```

`ClearChunkExtensionVf` 按 `if constexpr (isTailR)` 编译期分支；`MergeTmpBufVf` 单一形式，不区分 tail 类型。VF 入参的几何参数（aBundleEntries / cellElems / totalElems 等）在 VF 外算好，VF 内零 `if/else`。

#### 11.4.3 needs_bisection=false 的 shrunk paddedSize

每个 chunk 独立处理时，UB layout per-iter 决定：

```
paddedSize_rSplit = (isTailR && rSplit == LastR)
                  ? CeilAlign(rLen, BS_INPUT)    // 单 R: chunk 真实大小对齐到 BS_INPUT 边界
                  : rLen                          // 多 R: rSplit 是 chunk 计数轴，直接 rLen
```

**CopyIn 走 §8.3.4 完整骨架**，仅一处不同：`BuildUBAxes` 中 rSplit chunk 那根 axis 的 paddedSize 替换为上方 shrunk 公式（bisection=true 用 constant `*UbFactor[Align]`，给 ClearChunkExtensionVf 留 extension 段；bisection=false 用 per-iter shrunk，无 extension 段）。其余字段映射、loop1/2 dispatch、host for、stride 双语义、rightPadding 全部沿用 §8.3.4。调用约定：bisection=true caller 传 `paddedSize = rUbFactor`（main / tail 都一样）；bisection=false caller 每 iter 传 `paddedSize = paddedSize_rSplit`（per-iter shrunk）。

由此衍生：

- **UB buffer**：物理仍按 max `rUbFactor × innerRProdAlign` 分配；partial chunk 只用前 `paddedSize_rSplit × innerRProdAlign` 个 lane（在最内 burst-tail 方向）。
- **UB layout 不存在 "extension" 段**——buffer 末尾 lane 在本 iter 内不被任何 DataCopyPad / pre_elewise / Reduce 写或读，"逻辑上不属于本 iter 的工作集"，**不需要 ClearChunkExtensionVf**（§11.4.2 那条路是 bisection=true 专属）。
- **Reduce srcShape**：内层维取 `paddedSize_rSplit × innerRProdAlign`（tail-R → srcShape[1]，tail-A → srcShape[0]），跟 bisection=true 的 `rUbFactorAlign × innerRProdAlign` 差一个常量替换。

**ProcessOneRChunk(paddedSize) 伪码骨架**（tail-R 视图，tail-A 对称）：

```cpp
template <bool isTailR>
__aicore__ inline void ProcessOneRChunk(
    const OuterIdx& idx, int64_t rIdx,
    int64_t slot,            // 0/1；bisection=true 区分 main/tail，bisection=false 恒 0
    int64_t paddedSize)      // 单 R+tailR: CeilAlign(rLen, BS_INPUT)；多 R: rLen；bisection=true: rUbFactor
{
    // ── CopyIn 走 §8.3.4 完整骨架 DoCopyInTile ──
    //   bisection=false 在 BuildUBAxes 中把 rSplit chunk 的 paddedSize 替换为 per-iter shrunk
    //   （bisection=true 用 constant *UbFactor[Align]）；其余字段映射 / loop1/2 / host for 不变
    DoCopyInTile(GmOffset(idx, rIdx), aLen, rLen, /*→*/ tmpBuf[slot]);

    pre_elewise(tmpBuf[slot]);              // CastSquare / CastExp / 恒等等，视算子

    // ── Reduce srcShape 按 per-iter paddedSize × innerRProdAlign 算 ──
    //    （Reduce 调用本身在 §11.2 主骨架内，这里只给 srcShape 计算示意）
    uint32_t srcShape[2];
    if constexpr (isTailR) {
        srcShape[0] = aUbFactorAlign_ * innerAProdAlign_;
        srcShape[1] = paddedSize * innerRProdAlign_;        // ← per-iter，而非固定 rUbFactorAlign
    } else {
        srcShape[0] = paddedSize * innerRProdAlign_;        // ← per-iter
        srcShape[1] = aUbFactorAlign_ * innerAProdAlign_;
    }
}
```

##### 11.4.3.1 辅助 VF：CacheBufFlatCombine

bisection=false 路径 §11.0.3 主流程里"`cacheBuf[0..aTotal) = Reducer::combine(Load(cacheBuf), Load(tmpBuf[1]))`"那一步的 VF 实现。跨 R 循环持久累加器（cacheBuf）与每轮 Reduce 输出（tmpBuf[1]）逐 lane 合并：

```cpp
template <typename T = float>
__aicore__ inline void CacheBufFlatCombine(
    __ubuf__ T* cacheBuf,     // 跨循环持久累加器
    __ubuf__ T* src,          // tmpBuf[1] 前 aTotal lane
    uint32_t aTotal)          // aUbFactorAlign × innerAProdAlign
{
    constexpr uint32_t VL = 64;
    uint32_t rep    = (aTotal + VL - 1) / VL;
    uint16_t repU16 = static_cast<uint16_t>(rep);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<T> cReg, sReg;
        AscendC::Reg::MaskReg mask;
        uint32_t remaining = aTotal;
        for (uint16_t i = 0; i < repU16; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(VL);
            mask = AscendC::Reg::UpdateMask<T>(remaining);
            AscendC::Reg::LoadAlign(cReg, cacheBuf + off);
            AscendC::Reg::LoadAlign(sReg, src + off);
            AscendC::Reg::Add(cReg, cReg, sReg, mask);     // 占位：Reducer::combine（max→Max, prod→Mul, ...）
            AscendC::Reg::StoreAlign(cacheBuf + off, cReg, mask);
        }
    }
}
```

要点：
- `aTotal = aUbFactorAlign × innerAProdAlign`（fp32 lane 数），单层 cacheBuf 内容
- 一进一出 `__VEC_SCOPE__`：Load(cacheBuf) → combine → Store(cacheBuf) 同段地址
- 结构与 `ClearChunkExtensionVf` tail-A 分支（§11.4.2.1）对称（1D 循环 + VL 余数 mask）；区别在 src/dst 是 cacheBuf 而非 tmpBuf[0]，且操作是 combine 而非 Duplicate(identity)
- bisection=true 路径不调（用缓存树寻址 + DoCaching，§7.3）

#### 11.4.4 两条优化策略的不对偶性

| 路径 | partial chunk 处理 | 关键资源 |
|---|---|---|
| needs_bisection=true | ClearChunkExtensionVf + MergeTmpBufVf | extension 显式清 + 全段 merge |
| needs_bisection=false | shrunk paddedSize | per-iter UB layout 自由度 |

needs_bisection=true **不能**用 shrunk paddedSize：Phase A 配对 merge 要求 main / tail 同 stride，主块和尾块用不同 paddedSize 会让 a_entry 起点错位。

needs_bisection=false **不需要** ClearChunkExtensionVf：无 Phase A 配对、单 slot 用 shrunk paddedSize 自身避开 extension 概念。

---

### 11.5 UB 数据排布全景（4-stage × 各场景）

本节按场景给出 4 个 stage 的 UB 内容：(1) DataCopyPad 后；(2) preReduce 后；(3) Reduce 后；(4) MTE3 CopyOut 字段。所有场景假设 fp32 视图、`BS_TMP = 8`、`VL = 64`。Generic 例子用 sum+exp（`pre_elewise = exp`，`pad_value = 0`，`exp(0) = 1 ≠ identity = 0`）。

#### 11.5.1 场景 1：tail-R + single-R + Fast + bisection=true + partial（tail 槽）

**几何**：AR (X, Y=14099) fp32 axes=[1]。rUbFactor=56（已 FloorAlign 到 BS_INPUT 边界），rChunks=252，last chunk rLen=43。Phase A pair 的 tail 槽。

`innerRProdAlign = innerAProdAlign = 1`；`aSplit = LastA = A0`；`aUbFactorAlign = aUbFactor`（per-core A 数）。

**Stage 1：DataCopyPad 后**（slot 1，per A entry 56 lane）

```
lane   0       43       48                            56
       ┌───────┬────────┬────────────────────────────┐
slot1: │ valid │ pad    │ HW skip 区（dstStride>0）  │
       │  43   │ pad=0  │  stale 残留                │
       │ lane  │ 5 lane │  8 lane                    │
       └───────┴────────┴────────────────────────────┘
                ↑        ↑
        isPad=true       未触及；只有 dstStride 跳过、不写
        填 paddingValue=0

slot0 (main, full):
lane   0                                              56
       ┌──────────────────────────────────────────────┐
       │ valid 数据 56 lane 全填                      │
       └──────────────────────────────────────────────┘
```

**Stage 2：preReduce 后**（CastSquare 或恒等；Fast 算子 `pre_elewise(0) = identity`）

```
slot1: ┌───────┬────────┬────────────────────────────┐
       │valid²│ 0² = 0 │ stale² 仍 stale            │
       │      │ ≡ identity                          │
       └──────┴────────┴────────────────────────────┘

slot0: ┌──────────────────────────────────────────────┐
       │ main² 全 valid                                │
       └──────────────────────────────────────────────┘
```

**Stage 3：ClearChunkExtensionVf(slot=1, rLen=43) + MergeTmpBufVf + Reduce 后**

ClearChunkExtensionVf 把 slot 1 lane [48, 56) 清为 identity = 0（lane [43, 48) 已由 DataCopyPad rightPadding 写为 paddingValue = 0）。MergeTmpBufVf 沿全 56 lane 加：slot 0 lane [0, 56) += slot 1 lane [0, 56)。

```
slot0 (post-merge):
lane   0          43       48                           56
       ┌──────────┬────────┬───────────────────────────┐
       │main²+tail²│main²+0│ main² + 0                 │
       │  valid    │       │                           │
       └──────────┴────────┴───────────────────────────┘
                  ↑        ↑
        slot1 [43, 48) = paddingValue=0（rPad 兜底）
        slot1 [48, 56) = identity=0（ClearChunkExtensionVf 清）
```

Reduce `srcShape = {aBundle, 56}` 沿 R 求和 → tmpBuf[1][0..aBundle)：

```
tmpBuf[1] lane k = Σ_{r=0..55} slot0[r, k]
                = main_full_sum[k] + tail_partial_sum[k]    ✓
                  （slot1 [43, 56) 段 = 0，对结果零贡献）
```

**Stage 4：MTE3 CopyOut**（aSplit = LastA = A0，§8.2.2 路径 1）：

```
blockLen   = aLen × innerAProd × sizeof(D_T) = aLen × 4
blockCount = 1
srcStride  = dstStride = 0
```

> AR pattern 是 tail-R（axisNum=2 偶数），CopyOut 路径选择**由 tail 类型决定**——无论 aSplit 在 A0 还是更内 A，tail-R 一律走 §8.2.2 路径 1（单 burst）。这里 aSplit = LastA = A0 不触发 §8.2.2 路径 2 的"tail-A + aSplit==LastA"判定。

> **本场景 rUbFactor=56 已 FloorAlign 自然命中** —— 详见 `[[reduce-design-pitfalls]]` #10：本场景的 rUbFactor 一旦改成非 BS_INPUT 倍数（如 1099 → 1104），就要靠 `rUbFactorAlign` 双字段处理 valid vs padded 行宽。

#### 11.5.2 场景 2：tail-R + single-R + Generic + bisection=true + partial（Phase A pair）

**几何**：同场景 1（AR (X, 14099) fp32 axes=[1]，rUbFactor=56，last chunk rLen=43），但算子改为 sum+exp（Generic）。`pre_elewise = exp`，`exp(0) = 1 ≠ identity = 0`。

**Stage 1：DataCopyPad 后**

main 槽（永远 full，slot 0）：

```
lane   0                                              56
       ┌──────────────────────────────────────────────┐
       │ valid 数据 56 lane 全填（无 pad、无 stale）  │
       └──────────────────────────────────────────────┘
```

tail 槽（partial，slot 1）：

```
lane   0       43       48                            56
       ┌───────┬────────┬────────────────────────────┐
       │ valid │ pad=0  │ HW skip 区（dstStride>0）  │
       │  43   │ 5 lane │  stale 8 lane              │
       └───────┴────────┴────────────────────────────┘
```

**Stage 2：preReduce 后**（CastExp）

main 槽：

```
lane   0                                              56
       ┌──────────────────────────────────────────────┐
       │ exp(valid) 全段，无 identity 之外的内容       │
       │ ← main full chunk 天然不产生任何 pad / stale │
       └──────────────────────────────────────────────┘
```

tail 槽：

```
lane   0       43       48                            56
       ┌───────┬────────┬────────────────────────────┐
       │exp(x) │exp(0)  │ exp(stale) = 不可预测       │
       │       │ = 1    │   garbage                   │
       │       │★非 id │                             │
       └───────┴────────┴────────────────────────────┘
                ↑        ↑
        非 identity（1）   完全 garbage
```

**Stage 3：ClearChunkExtensionVf(slot=1, rLen=43) + ClearInnerBurstTailPadVf(slot=1, validR=43) + MergeTmpBufVf + Reduce 后**

两步清零分别处理两段非 identity lane：

1. **ClearChunkExtensionVf(1, 43)**：起点 `CeilAlign(43 × 1, 8) = 48`，清 slot 1 lane `[48, 56)` 的 stale `exp(stale)` 为 identity = 0
2. **ClearInnerBurstTailPadVf(slot=1, validR=43)**：window 起点 `windowOff = 40`，mask 覆盖 lane `[43, 48)`，清这段 `exp(0) = 1` 为 identity = 0

之后 MergeTmpBufVf 沿全 56 lane 加：slot 0 lane `[0, 56) += slot 1 lane [0, 56)`。

```
slot 0 post-merge:
lane   0          43       48                          56
       ┌──────────┬────────┬──────────────────────────┐
       │exp(main) │exp(main)│exp(main) + 0            │
       │+exp(tail)│+ 0      │                          │
       └──────────┴────────┴──────────────────────────┘
                  ↑        ↑
        slot1 [43, 48) ClearInnerBurstTailPadVf 抹回 0
        slot1 [48, 56) ClearChunkExtensionVf 清 0
```

Reduce `srcShape = {aBundle, 56}` 沿 R 求和 → tmpBuf[1] 正确。

> ⚠ 关键：ClearChunkExtensionVf 与 ClearInnerBurstTailPadVf 的责任边界——前者负责 `[CeilAlign(rLen × innerRPA, 8), rUbFactorAlign × innerRPA)` 段（起点必 32B 对齐），后者负责 head 段 `[rLen × innerRPA, CeilAlign(...))`（per-row masked 写）。**Generic + `rSplit == LastR` + bisection=true partial 必须两个都调**；Fast 算子 head 段经 pre_elewise 仍 = identity，只需 ClearChunkExtensionVf。详见 §11.3.4。

**Stage 4：MTE3 CopyOut** —— 同场景 1（§8.2.2 路径 1）。

#### 11.5.3 场景 3：tail-R + single-R + Fast + bisection=false + partial

**几何**：单 R 轴 Fast path 用 needs_bisection=false（如 reduce_max[fp32]，但举 max 用例为简洁仍以 AR shape 演示）。AR (X, 14099) fp32 axes=[1]。rUbFactor=56，last chunk rLen=43。**shrunk paddedSize = `CeilAlign(43, BS_INPUT=8) = 48`**。

**Stage 1：DataCopyPad 后**（per A entry 48 lane，shrunk layout）

```
lane   0       43       48
       ┌───────┬────────┐
slot0: │ valid │ pad=0  │   ← 末位 8 lane [48, 56) 不分配语义；buffer 物理有但本 iter 不用
       │  43   │ 5 lane │
       └───────┴────────┘
                ↑
        isPad=true 填 paddingValue
```

**Stage 2：preReduce 后**（Fast：`pre_elewise(pad_value) = identity`）

```
slot0: ┌───────┬────────┐
       │ valid │ pad²   │
       │      │ = id   │
       └───────┴────────┘
```

**Stage 3：Reduce 后**

`srcShape = {aBundle, paddedSize_rSplit × innerRProdAlign} = {aBundle, 48}`，沿 R 求和：

```
tmpBuf[1] lane k = Σ_{r=0..47} slot0[r, k]
                = Σ valid + 5 × identity
                = chunk_sum[k]    ✓
```

**Stage 4：MTE3 CopyOut** —— 同场景 1（路径 1）。

#### 11.5.4 场景 4：tail-R + single-R + Generic + bisection=false + partial

**几何**：同场景 3 shape，算子 sum+exp。**shrunk paddedSize = 48**。

**Stage 1：DataCopyPad 后** —— 同场景 3。

**Stage 2：preReduce 后**（CastExp）

```
slot0: lane   0       43       48
       ┌───────┬────────┐
       │exp(x) │ exp(0) │
       │       │ = 1    │
       │       │ ★非id │     ← 必须清成 identity 才能进 Reduce
       └───────┴────────┘
```

**Stage 2.5：ClearInnerBurstTailPadVf**（Generic 必调，`validR = rLen = 43`）

按 §11.3.3 伪码：
- `rowStride = CeilAlign(43, 8) = 48`
- `partialBlockIdx = 43/8 = 5`，`windowOff = 5 × 8 = 40`
- `partialStartInBlock = 43 % 8 = 3`
- `padEnd = 48 − 40 = 8`
- mask = `mask(8) AND NOT mask(3)` → 覆盖窗口 lane 3..8（即 base+40+lane3..8 = 全局 lane 43..48）

VF 内对每条 row（rowCnt = aBundle）`StoreAlign(base + rowOff + 40, idReg, mask)` → 清 [43, 48) 为 identity=0。

```
slot0 清后:
       ┌───────┬────────┐
       │exp(x) │ 0      │
       │       │ ≡ id   │
       └───────┴────────┘
```

**Stage 3：Reduce 后** —— `srcShape={aBundle, 48}`，沿 R 求和：

```
tmpBuf[1] lane k = Σ exp(x) + 5 × 0 = chunk_exp_sum[k]    ✓
```

**Stage 4：MTE3 CopyOut** —— 同场景 1。

#### 11.5.5 场景 5：tail-R + multi-R + Fast + partial

**共同几何**：ARAR (A0, R0=3, A1, R1=32) fp32 axes=[1, 3]，sum+square（Fast）。`rSplit = R0`，`LastR = R1`，`innerRProdAlign = CeilAlign(32, 8) = 32`。LastR=32 已 8 对齐 → **行内无 pad**。partial chunk on R0 with rLen < rUbFactor。aSplit = A0 ≠ LastA = A1。

##### 5a：bisection=true（Phase A pair，tail 是 partial）

**Stage 1：DataCopyPad 后**

```
main 槽（永远 full，rUbFactor × 32 lane per A entry）：

R0 row 0     R0 row 1     ...  R0 row (rUbFactor-1)
┌──────────┐ ┌──────────┐      ┌──────────┐
│valid 32  │ │valid 32  │ ...  │valid 32  │       全部 rUbFactor 行 valid
└──────────┘ └──────────┘      └──────────┘

tail 槽（partial，前 rLen 行 valid + 后段 extension）：

R0 row 0     ... R0 row (rLen-1)  R0 rows [rLen, rUbFactor) (extension)
┌──────────┐     ┌──────────┐     ┌────────────────────────────────────┐
│valid 32  │ ... │valid 32  │     │ stale 32 × (rUbFactor−rLen) lane   │
└──────────┘     └──────────┘     └────────────────────────────────────┘
```

**Stage 2：CastSquare 后**

main 槽: 全 valid²。
tail 槽: 前 rLen 行 valid²；extension 行 stale² 仍 stale。

**Stage 3：ClearChunkExtensionVf + MergeTmpBufVf + Reduce**

multi-R 下 partial 可能命中 main 或 tail（§11.4.1 informational）；任一 slot partial 时调 `ClearChunkExtensionVf(slot, rLen_of_that_slot)` 清 R0 extension 行的 32 lane × (rUbFactor − rLen) 段为 identity = 0。MergeTmpBufVf 沿全 `rUbFactor × 32 × aBundle` lane 加。

```
slot 0 post-merge（per A entry）:

[0, rLen_main × 32)         [rLen_main × 32, rUbFactor × 32)
┌────────────────────────┐  ┌──────────────────────────┐
│ main² + tail²          │  │ main² (or 0 if partial)  │
│                        │  │   + tail² (or 0)         │
└────────────────────────┘  └──────────────────────────┘
                            ↑
                  ClearChunkExtensionVf 清掉的 lane = 0
```

Reduce `srcShape = {aBundle, rUbFactor × 32}` 沿 R 求和 → 结果正确（identity 段对累加零贡献）。

**Stage 4：MTE3 CopyOut**（§8.2.2 路径 1，tail-R 单 burst）：

```
blockLen   = aLen × innerAProd × sizeof = aLen × A1 × 4
blockCount = 1
srcStride  = dstStride = 0
```

##### 5b：bisection=false（shrunk paddedSize）

`shrunk paddedSize = rLen × 32`（多 R 轴不调 CeilAlign）。

**Stage 1：DataCopyPad 后**

```
per A entry: rLen × 32 lane（shrunk 不分配 extension）：

R0 row 0     R0 row 1     ...  R0 row (rLen-1)
┌──────────┐ ┌──────────┐      ┌──────────┐
│valid 32  │ │valid 32  │ ...  │valid 32  │       共 rLen 行 valid
└──────────┘ └──────────┘      └──────────┘

buffer 末尾物理空间（rUbFactor − rLen 行 × 32 lane）：不分配语义、本 iter 不读不写
```

**Stage 2：CastSquare 后** —— rLen × 32 lane 全 valid²。

**Stage 3：Reduce 后**

`srcShape = {aBundle, rLen × 32}`，沿 R 求和 → 结果对。

**Stage 4：MTE3 CopyOut** —— 同 5a。

---

> ⚠ Fast + multi-R 下，valid 行天然无非 identity 内容（LastR=32 已对齐则无行 pad；若 LastR 非对齐则行 pad 经 pre_elewise 是 identity）；5a 中 extension 行经 ClearChunkExtensionVf 清为 identity、5b 中不分配。**两路都不需要 ClearInnerBurstTailPadVf**。

> **LastR 非对齐子场景**（如 ARAR LastR=20 fp32）：valid 行有 `[20, CeilAlign(20, 8) = 24)` pad lane，DataCopyPad 填 `pad_value = 0`。Fast 算子下 `pre_elewise(0)` 仍 = identity（如 sum: `0`、sum+square: `0² = 0`、sum+abs: `|0| = 0`），Reduce 沿 R 累加这段 lane 等价于累加 identity，结果不变 → 仍不需要 ClearInnerBurstTailPadVf。仅 Generic（如 sum+exp，`exp(0) = 1 ≠ identity`）下需要，即场景 6。

#### 11.5.6 场景 6：tail-R + multi-R + Generic + partial

**共同几何**：ARAR (A0, R0=3, A1=64, R1=31) fp32 axes=[1, 3]，sum+exp（Generic）。`rSplit = R0`，`LastR = R1 = 31`，**LastR 不是 BS_INPUT 倍数 → 行内有 pad**。`innerRProdAlign = CeilAlign(31, 8) = 32`，每条 R1 行：[0, 31) valid + [31, 32) pad（DataCopyPad 按 32B 块对齐填 pad=0）。aSplit = A0 ≠ LastA = A1。

##### 6a：bisection=true（Phase A pair）

**Stage 1：DataCopyPad 后**

```
main 槽（rUbFactor × 32 lane per A entry，全 rUbFactor 行 valid）：
每条 R0 row: [0, 31) valid + [31, 32) pad=0

tail 槽（前 rLen 行 valid + 后段 extension）：
前 rLen 行: [0, 31) valid + [31, 32) pad=0
后段 (rUbFactor−rLen) 行: stale 32 lane（含 pad lane 也 stale）
```

**Stage 2：CastExp 后**

main 槽: 每行 [0, 31) = exp(x); [31, 32) = exp(0) = 1 ≠ identity → **必须清**
tail 槽: 前 rLen 行同 main 槽; extension 行 stale 仍 stale

**Stage 2.5：ClearInnerBurstTailPadVf**（Generic 必调，`validR = axisShape[LastR] = 31`）

参数推导（§11.3.3）：
- `rowStride = CeilAlign(31, BS_INPUT=8) = 32`
- `partialBlockIdx = 31/8 = 3`，`windowOff = 3 × 8 = 24`
- `partialStartInBlock = 31 % 8 = 7`
- `padEnd = 32 − 24 = 8`
- mask 覆盖 window lane [7, 8)（= 全局每行 lane 31）
- **`rowCnt = aBundle × rUbFactor`**（§11.3.2 多 R 轴 + bisection=true 公式；按全段清，extension 行的 LastR pad lane 也清为 identity，与 ClearChunkExtensionVf 清的 chunk extension 段叠加形成全段 identity 兜底）

清后每条 valid 行 lane [31] = 0 ≡ identity。

**Stage 3：ClearChunkExtensionVf + MergeTmpBufVf + Reduce**

partial slot 调 `ClearChunkExtensionVf(slot, rLen_of_that_slot)` 清 R0 extension 行（共 `aBundle × (rUbFactor − rLen) × 32` lane）为 identity = 0。MergeTmpBufVf 沿全 `rUbFactor × 32 × aBundle` lane 加。

```
slot 0 post-merge（per A entry）:

[0, rLen_main × 32)         [rLen_main × 32, rUbFactor × 32)
┌────────────────────────┐  ┌──────────────────────────┐
│ exp(main) + exp(tail)  │  │ exp(main) (or 0)         │
│                        │  │   + exp(tail) (or 0)     │
└────────────────────────┘  └──────────────────────────┘
                            ↑
                  ClearChunkExtensionVf 清掉的 lane = 0
```

Reduce `srcShape = {aBundle, rUbFactor × 32}` 沿 R 求和 → 结果正确（identity 段对累加零贡献；valid 行内 LastR pad lane 已由 Stage 2.5 清为 identity）。

**Stage 4：MTE3 CopyOut**（§8.2.2 路径 1，tail-R 单 burst）。

##### 6b：bisection=false（shrunk paddedSize）

`shrunk paddedSize = rLen × 32`（多 R 轴不调 CeilAlign）。

**Stage 1：DataCopyPad 后**

```
per A entry: rLen × 32 lane（shrunk 不分配 extension）
每条 R0 row: [0, 31) valid + [31, 32) pad=0
```

**Stage 2：CastExp 后**

每行 [0, 31) = exp(x); [31, 32) = 1 ≠ identity → **必须清**。

**Stage 2.5：ClearInnerBurstTailPadVf**（Generic 必调，`validR = axisShape[LastR] = 31`）

参数同 6a，唯一差异在 **`rowCnt = aBundle × rLen`**（§11.3.2 多 R 轴 + bisection=false partial chunk 公式；shrunk 下只有 rLen 行存在）。

**Stage 3：Reduce 后** —— `srcShape = {aBundle, rLen × 32}`，求和正确。

**Stage 4：MTE3 CopyOut** —— 同 6a。

#### 11.5.7 场景 7：tail-A + Fast + partial

**共同几何**：ARA (A0=4096, R0=3, A1=2) fp32 axes=[1]，sum+square（Fast）。axisNum=3 odd → **tail-A**。`LastA = A1`，`aSplit = A0`，`rSplit = LastR = R0`，**单 R 轴**。

UB 布局（tail-A：R 外、A 内）：`[R_bundle, A_bundle]`。`innerAProdAlign = CeilAlign(A1=2, BS=8) = 8`，per a0 entry 占 8 lane（[0, 2) valid + [2, 8) LastA pad=0）。每个 R0 slice = `aUbFactor × 8` lane（aUbFactor 个 a entry）。

partial chunk on R0：`rLen < rUbFactor`。

每个 a entry 共同结构：
```
┌──────┬───────────────┐
│valid │ LastA pad=0   │
│A1=2  │   6 lane      │
└──────┴───────────────┘
```

##### 7a：bisection=true（Phase A pair，tail 是 partial）

**Stage 1：DataCopyPad 后**

```
main 槽（rUbFactor 个 slice 全 valid，每 slice = aUbFactor × 8 lane）：
slice 0 / 1 / ... / (rUbFactor−1)：每 slice 内 aUbFactor 行上述 a entry 结构

tail 槽（前 rLen 个 slice valid + 后段 extension）：
slice 0 .. (rLen−1)：同 main 结构
slice [rLen, rUbFactor)：整段 stale（cellElems 单段连续）
```

**Stage 2：CastSquare 后**

每个 a entry：[0, 2) valid² + [2, 8) pad² = 0² = 0 = identity。
extension slice：stale² 仍 stale，由下一步 ClearChunkExtensionVf 清。

**Stage 3：ClearChunkExtensionVf + MergeTmpBufVf + Reduce**

tail slot partial 时调 `ClearChunkExtensionVf(slot=1, rLen_tail)` 走 tail-A 分支：`cellElems = aUbFactorAlign × innerAProdAlign × innerRProdAlign = aUbFactor × 8`，单段连续清 `[rLen_tail × cellElems, rUbFactor × cellElems)` 为 identity = 0。MergeTmpBufVf 全段加 `[0, rUbFactor × cellElems)`。

Reduce `Pattern = RA` 沿外 R 求和、保留内 A，`srcShape = {rUbFactor, aBundle}`：
```
out[a, lane k] = Σ_{r=0..rUbFactor-1} slot0[r, a, k]
              = Σ valid² (k ∈ [0,2)) or Σ pad²=identity (k ∈ [2,8))    ✓
              （extension slice 段 = 0，零贡献）
```

LastA pad lane（k ∈ [2, 8)）：累加 identity，停留在 padding lane，不入 valid。

**Stage 4：MTE3 CopyOut**（§8.2.2 路径 3，tail-A + aSplit ≠ LastA 多 burst）：

```
blockLen   = LastA × sizeof = 2 × 4 = 8 字节
blockCount = aLen × innerAProd / LastA = aLen × 1
srcStride  = 0     // HW UB 块间距 = CeilAlign(8, 32B) = 32B = innerAProdAlign × sizeof
dstStride  = 0     // GM dense per (a0, a1)
```

HW 每 burst 在 UB 上跨 32B = 8 lane = innerAProdAlign，刚好对齐 a entry 起点；pad lane [2, 8) 被 HW 读出后丢弃。

##### 7b：bisection=false（shrunk paddedSize）

`shrunk paddedSize = rLen`（tail-A 不满足 §11.4.3 的 `isTailR && rSplit==LastR` 条件，走 else 分支直接 rLen）。

**Stage 1：DataCopyPad 后**

```
共 rLen 个 R0 slice（不分配 extension），每 slice = aUbFactor × 8 lane（共同结构）。
```

**Stage 2：CastSquare 后** —— 每个 a entry [0, 2) valid² + [2, 8) 0² = 0 = identity。

**Stage 3：Reduce 后**

`srcShape = {rLen, aBundle}` 沿外 R 求和：
```
out[a, lane k] = Σ_{r=0..rLen-1} slot0[r, a, k]    ✓
```

**Stage 4：MTE3 CopyOut** —— 同 7a。

#### 11.5.8 场景 8：tail-A + Generic + partial

**共同几何**：同场景 7（ARA (4096, 3, 2) fp32 axes=[1]），算子改为 sum+exp（Generic）。

##### 8a：bisection=true（Phase A pair）

**Stage 1：DataCopyPad 后** —— 同 7a（main full 全 rUbFactor slice + tail partial 前 rLen slice valid + 后段 stale）。

**Stage 2：CastExp 后**

每个 a entry：[0, 2) exp(x)；[2, 8) exp(0) = 1 ≠ identity。
extension slice：stale 不动，由下一步 ClearChunkExtensionVf 清。

**Stage 3：ClearChunkExtensionVf + MergeTmpBufVf + Reduce**

tail slot partial 时调 `ClearChunkExtensionVf(slot=1, rLen_tail)` 走 tail-A 分支，单段连续清 `[rLen_tail × cellElems, rUbFactor × cellElems)` 为 identity = 0。MergeTmpBufVf 全段加。Reduce `Pattern = RA` 沿外 R 求和：

```
out[a, lane k]:
valid lane k ∈ [0, 2)：   Σ_r exp(valid)               ← 正确
pad   lane k ∈ [2, 8)：   Σ_r exp(0) = rUbFactor × 1    ← 停在 pad lane，不入 valid
（extension slice 段 = 0，零贡献）
```

**关键**：pad lane 的脏值（rUbFactor × 1）停在 LastA 维度的 pad 位置，**不进入 valid lane** [0, 2)。Reduce 沿 R 走、A 各 lane 独立、互不污染。

**Stage 4：MTE3 CopyOut**（同 7a，§8.2.2 路径 3）：HW 每 burst blockLen=8 字节、UB 跨 32B、GM 写 8 字节、pad lane 被丢弃。**GM 上不可见 pad lane 的脏值** → 输出正确。

##### 8b：bisection=false（shrunk paddedSize）

`shrunk paddedSize = rLen`（同 7b）。

**Stage 1：DataCopyPad 后** —— 共 rLen 个 slice，同 7b。

**Stage 2：CastExp 后** —— 每个 a entry [0, 2) exp(x)；[2, 8) exp(0) = 1 ≠ identity。

**Stage 3：Reduce 后** —— `srcShape = {rLen, aBundle}`：
```
valid lane k ∈ [0, 2)：   Σ_r exp(valid)            ← 正确
pad   lane k ∈ [2, 8)：   Σ_r exp(0) = rLen × 1     ← 停在 pad lane
```

**Stage 4：MTE3 CopyOut** —— 同 7a。pad lane 脏值（rLen × 1）被 HW 丢弃。

---

**结论**：tail-A + Generic 下 **`ClearInnerBurstTailPadVf` 不需要**——pad lane 在 R 方向独立累加、CopyOut blockLen 丢弃，bisection=true / false 两路同此结论，与 §11.3 开头表的"tail-A 任何 path 都不需要"一致。

---


## 十二、空 tensor 模板

输入 axisShape 中含 0 时走本模板。与 normal 模板（§五 ~ §11.5）通过 tilingkey `isEmptyTensor` 区分；同 tilingkey 下覆盖 EMPTY_A（A 有 0）与 EMPTY_R（R 有 0、A 全非 0）两个子模板，共用一份 `<op>_empty.h`，靠 `usedCoreNum` 在 kernel 内区分。

### 12.1 触发条件与分发

判定在 §1.1 合轴四步**之前**做（参 §1.1 前置说明、§10.2 Tiling 骨架顶部短路）：

| 输入几何 | 模板 | `isEmptyTensor` | `usedCoreNum` | output |
|---|---|---|---|---|
| ∃ A 轴 axisShape == 0 | EMPTY_A | 1 | **0** | 空 tensor（含 0 维）|
| ∃ R 轴 axisShape == 0 且 ∀ A 轴 axisShape > 0 | EMPTY_R | 1 | §12.3.2 切分算出的核数 | 非空，每 entry = `Reducer::identity` + 可选 post_op / post_elewise |
| 否则（所有 axisShape ≥ 1）| NORMAL | 0 | §6.2 | 见 normal 模板 |

优先级：**EMPTY_A > EMPTY_R**（A=0 时 output 必空，无论 R 是否 0）。

### 12.2 EMPTY_A 子模板

**几何**：output shape 含 0 维 → output 是空 tensor（0 元素）→ kernel 无任何输出要写。

**TilingData**：
- `usedCoreNum = 0`（kernel 早退用）
- 其余字段填 0、kernel 不读

**SetBlockDim**：**1**（框架要求 ≥ 1，不可设 0）；workspace = 0。

**Kernel**：进入即 `if (blockIdx >= usedCoreNum_) return;` 命中、零计算、零 IO（详见 §12.3.5 共用骨架，EMPTY_A 在 `usedCoreNum=0` 时退化为只跑早退）。

### 12.3 EMPTY_R 子模板

#### 12.3.1 算法语义

R 轴有 0 → reduce 沿空集合 → 每个 output entry 取 `Reducer::empty_r_output_value`（多数 reducer = `identity`，**mean 例外 = NaN**）：

| reducer | `empty_r_output_value` | 与 `identity` 关系 |
|---|---|---|
| sum | 0 | = identity |
| mean | **NaN**（与 numpy 一致：0/0=NaN）| ≠ identity（identity=0；NaN 是 post_op `× invRTotal(=1/0)` 的最终结果，empty 模板下直接固化为 NaN）|
| prod | 1 | = identity |
| max | dtype::lowest() ≈ −inf | = identity |
| min | dtype::highest() ≈ +inf | = identity |
| any | false（bool=uint8）| = identity |
| all | true | = identity |

> Kernel 实现简化：**EMPTY_R 模板直接 `Duplicate(empty_r_output_value)` 写 outBuf、跳过 post_op**（参 §12.3.5）。比 "Duplicate(identity) → × invRTotal" 少一步乘法，且 mean 不再依赖 IEEE 754 `0 × inf = NaN` 这条间接路径。

若算子带 postReduceInput，输出 = `post_elewise(empty_r_output_value, postReduceInput, ...)`，退化为纯 elewise。

#### 12.3.2 UB 分配

**A. 必备 / 可选 / 不分配 buffer**

| buffer | 分配条件 | dtype | 存活路数 | 备注 |
|---|---|---|---|---|
| `preInBuf` / `cacheBuf` | **不分配** | — | — | empty 不读 preReduceInput、无跨循环累加器；不调 `ReduceXxx` |
| `postInBuf` | 算子有 postReduceInput 时分配 | `D_T` | `N_post_alive` | 装 raw postIn |
| `outBuf` | 必备 | `D_T` | `N_out` | 装最终输出 |
| `tmpBuf` | 算子有 post-elewise 时**必须分配 ≥ 1 路** | `float` | `N_tmp` | reduce 输出（Duplicate `empty_r_output_value`）固定占 1 路；其余路按依赖图分析；语义对应 normal §九 的 tmpBuf[1] fp32 lane |

**B. tmpBuf 路数分析**（类比 §5.0.5，但起点不同）

> **与 §5.0.5 的关键差异（依赖图起点不同）**：
> - §5.0.5 分析的是 **reduce 前 elewise**（preIn elewise → reduce 的输入），起点 = `preReduceInput`，依赖树画到 reduce 的输入为止
> - §12.3.2 B 分析的是 **reduce 后 elewise**（reduce 输出 → post-elewise → outBuf），起点 = `Reducer::empty_r_output_value`（EMPTY_R 下 reduce 输出固化为这个值），依赖图从这个固化值往后画到 outBuf
>
> 两者的方法论（标存活时间 / 不冲突可复用槽 / 反推路数）一致，但 §12.3.2 B 关心的是 reduce **下游** 的 fp32 中间 buf，§5.0.5 关心的是 reduce **上游** 的 D_T preIn 槽复用。

post-elewise 链路下，tmpBuf 至少包含一路 **reduce 输出节点**——Duplicate `Reducer::empty_r_output_value` 写入此 fp32 tmpBuf，作为 post-elewise 的输入（normal 模板里 post-elewise 读的是 reduce 后的 tmpBuf[1] fp32 lane，empty 模板下这路 tmpBuf 取代之）。其余 tmpBuf 路数由依赖图分析得出。

依赖图节点（情形：有 post-elewise）：

1. **Reduce 输出节点**（必备）：Duplicate `empty_r_output_value` 写入 fp32 tmpBuf；被 post-elewise 读为 "reduce 结果"
2. **postIn → fp32 cast 节点**（仅当 cast 跨 VF 落 UB 时新增）：cast 完全融 VF（reg-level）不算节点、不占 tmpBuf
3. **fp32 elewise 中间节点**（跨 VF 持久的 fp32 中间值）

按节点存活时间分槽位 → 得到 `N_tmp ≥ 1`。

**cast 的两种情形**（决定是否新增节点 2/3）：

| 情形 | 描述 | 节点 2/3 是否占 tmpBuf |
|---|---|---|
| **(1) cast 完全融 VF** | post-elewise 单 VF 内 `Load(postIn) → reg Cast → reg 计算 → reg Cast → Store(outBuf)`，所有 fp32 中间值只在 reg 内 | 不占（仅 reduce 输出 1 路）|
| **(2) cast 落 UB** | postIn 在 UB 上 cast 到 fp32 暂存（跨 VF 复用、或 reg 不够需要 Store / Load）| 按存活分析新增若干路 |

**无 post-elewise 算子**（纯 sum/mean/max/min/prod/any/all 不带 postReduceInput）：直接 Duplicate `empty_r_output_value`（D_T 域）→ outBuf，**N_tmp = 0**（参 §12.3.5 主循环 `else` 分支）。

> 与 §5.0.5 关键差异：normal 模板下 tmpBuf 固定 2 份（ReduceXxx src/dst），cacheBuf 固定 16KB；empty 模板下 cacheBuf 不分配，tmpBuf 路数由依赖图给出（最小 1 路，对应 reduce 输出）。

**C. 推导实例（SyncBatchNorm 在 EMPTY_R 下，输入 fp16；主例选 cast 完全融 VF 情形）**

post-elewise 压成单个 VF 内 reg-level 处理：所有 fp16 → fp32 cast / fp32 计算 / fp32 → fp16 cast 都在 reg 内完成，中间 fp32 值不落 UB。tmpBuf 仅 reduce 输出占 1 路。

```text
# 节点 1：reduce 输出（Duplicate empty_r_output_value 写 fp32 tmpBuf）
reduced_value (fp32) = Duplicate(empty_r_output_value)        ← tmpBuf 路 1（必备，post-elewise 的输入之一）

# postIn（CopyIn 后在 D_T 域）
count_sum   (fp16)   = postIn[1]                              ← postInBuf 路 1
running_var (fp16)   = postIn[2]                              ← postInBuf 路 2

# 单 VF 内完成所有 cast / 计算 / cast，reg-level：
#   Load(reduced_value, count_sum, running_var) → 内部 fp32 计算 → Store(outBuf)
# fp32 中间值（count_sum_f32 / running_var_f32 / var_term / invert_std_f32 / running_var_update_f32）
# 都在 reg 内流转、不落 UB
invert_std         (fp16) = PostElewiseSingleVf(reduced_value, count_sum, ...)     ← outBuf 路 1
running_var_update (fp16) = PostElewiseSingleVf(reduced_value, running_var, ...)   ← outBuf 路 2
```

- `N_post_alive = 2`（count_sum + running_var）
- `N_out = 2`（invert_std + running_var_update）
- `N_tmp = 1`（仅 reduce 输出占 1 路；cast / fp32 中间值都在 reg 内）

> **变体（实现选 cast 落 UB）**：若 post-elewise 实现为多个 VF（如先 Cast postIn 到 fp32 暂存、再分步 elewise、最后 Cast 回 fp16），`count_sum_f32 / running_var_f32` 等需要跨 VF 复用、要落 UB。此时 `N_tmp = 3`（reduce 输出 1 路 + count_sum_f32 + running_var_f32），其余 fp32 中间值就地复用上述槽。算子作者按性能 / UB 占用权衡选 (1) 或 (2)；本节后续公式以主例 N_tmp=1 为准，变体下把 N_tmp 改成对应值即可。

**D. 按存活节点反解单 chunk a 元素数**（按字节累加，不按路数平分；先不带 64KB 上限）

每个 buf 装 `per_chunk_elems` 元素，但 dtype 不同 → 字节数不同。UB 总量约束按字节算：

```text
bytes_per_chunk_unit = N_post_alive × sizeof(D_T)
                     + N_out        × sizeof(D_T)
                     + N_tmp        × sizeof(float)        // fp32 tmpBuf；无 post-elewise 时 N_tmp = 0

ubAvailable             = ubSize                            // empty 模板不扣 cacheBuf
per_chunk_elems_natural = ubAvailable / bytes_per_chunk_unit
```

> 注：fp16 算子下 fp32 tmpBuf 字节数是 D_T buf 的 2 倍；这条决定了 `bytes_per_chunk_unit` 不能用 "路数 × 单一 dtype" 简化。
>
> **退化情形**：
> - 无 post-elewise 算子（纯 sum/max/min/prod/...）：`N_tmp = 0`，且**通常** `has_post_reduce_input = false` → `N_post_alive = 0`；公式退化为 `bytes_per_chunk_unit = N_out × sizeof(D_T)`
> - 有 post-elewise 但无 postReduceInput（少见）：`N_tmp ≥ 1`，`N_post_alive = 0`；公式退化为 `bytes_per_chunk_unit = N_out × sizeof(D_T) + N_tmp × sizeof(float)`
> - 三类路数（N_post_alive / N_out / N_tmp）各自独立按算子决定，**任意一类可为 0**，公式直接代入即可

**E. 单 buf 64KB 封顶 → `max_ub_factor`**（工程约束）

单 buf 字节数 ≤ 64KB 等价于 `per_chunk_elems ≤ 64KB / 该 buf 的 dtype size`。取所有 buf 中**最严**的（dtype 字节数最大的那种 buf）：

```text
MAX_SINGLE_UB_BYTES     = 64 * 1024
max_buf_dtype_size      = (N_tmp > 0) ? max(sizeof(D_T), sizeof(float))
                                      : sizeof(D_T)        // 无 fp32 tmpBuf 时只看 D_T
per_chunk_elems_by_64KB = MAX_SINGLE_UB_BYTES / max_buf_dtype_size

max_ub_factor = min(per_chunk_elems_natural, per_chunk_elems_by_64KB)
```

> `max_ub_factor` 仅是**上限**（由 UB 总量 / 存活路数 / 64KB / 最大 dtype 共同决定，**不依赖 aTotal / coreNum**）。**实际单 chunk 大小 `aUbFactor`** 由 §12.3.3 综合 "4KB 下界 / 优先多核 / 上限 max_ub_factor / aTotal 兜底" 算出，可能远小于 max_ub_factor。

#### 12.3.3 多核切分 + UB切分

§12.3.2 给出单 chunk 大小**上限** `max_ub_factor`；本节综合 "4KB 下界 / 优先多核 / 上限 / aTotal 兜底" 四个约束，决定**实际单 chunk 大小** `aUbFactor` 与 多核分核结果。

```text
// Step 1: 合所有 A 轴
aTotal = ∏(所有 A 轴 axisShape)                                   // > 0（EMPTY_R 触发前提）

// Step 2: 实际单 chunk 大小 aUbFactor
//   四条约束（与下面代码逐行对应）:
//     a) 4KB 下界     → 单 chunk ≥ min_a_per_core（避免过细切分调度开销超过计算）
//     b) 优先多核     → 单 chunk ≥ CeilDiv(aTotal, coreNum)（让 coreNum 核均匀分）
//     c) UB 上限       → 单 chunk ≤ max_ub_factor（来自 §12.3.2 E）
//     d) aTotal 兜底  → 单 chunk ≤ aTotal（aTotal 极小时一次搞定）
//   注：a) 与 b) 取较大值合并；c) d) 串行用 min 套住
MIN_BYTES_PER_CORE = 4096
min_a_per_core     = CeilDiv(MIN_BYTES_PER_CORE, sizeof(D_T))    // fp32→1024, fp16→2048, bool→4096

aUbFactor_natural  = max(min_a_per_core, CeilDiv(aTotal, coreNum))   // a) max b)：取较大者满足两个下界
aUbFactor          = min(aUbFactor_natural, max_ub_factor)            // c) UB 上限封顶
aUbFactor          = min(aUbFactor, aTotal)                           // d) aTotal 兜底（aTotal 极小时）

// Step 3: 总 chunk 数 = aLoopCntTotal（即每核 1 个 chunk 时的总 loop 数）
aLoopCntTotal = CeilDiv(aTotal, aUbFactor)

// Step 4: 大小核均衡（§6.2 同型，按 chunk 数分核）
aSmallCoreLoopCnt = aLoopCntTotal / coreNum                       // floor
aBigCoreCnt       = aLoopCntTotal % coreNum
aBigCoreLoopCnt   = aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0)
usedCoreNum       = (aSmallCoreLoopCnt > 0) ? coreNum : aBigCoreCnt
aSplitChunkCnt    = aLoopCntTotal                                 // empty 无 outer A，aSplitChunkCnt = aLoopCntTotal
```

**典型场景校验**（fp32, coreNum=56, max_ub_factor=16384, min_a_per_core=1024）：

| aTotal | Step 2 推导 | aUbFactor | aLoopCntTotal | usedCoreNum | 备注 |
|---|---|---|---|---|---|
| 100 | max(1024, 2)=1024 → min(., 16384)=1024 → min(., 100)=**100** | 100 | 1 | 1 | aTotal 兜底，1 核搞定 |
| 5000 | max(1024, 90)=1024 → min(., 16384)=1024 → min(., 5000)=**1024** | 1024 | 5 | 5 | 4KB 下界生效 |
| 100000 | max(1024, 1786)=1786 → min(., 16384)=1786 → min(., 100000)=**1786** | 1786 | 57 | 56 | 优先多核均衡 |
| 2000000 | max(1024, 35715)=35715 → min(., 16384)=**16384** | 16384 | 123 | 56 | max_ub_factor 封顶，每核 2~3 chunk |

> 4KB 下界、64KB 上限都**按 D_T 换算成元素数**（min_a_per_core / max_ub_factor），dtype 不同时切分粒度自动随之缩放。

#### 12.3.4 TilingData 字段映射（复用 normal struct）

| 字段 | EMPTY_R 取值 |
|---|---|
| `usedCoreNum` | §12.3.3 Step 4 |
| `aLoopCntTotal` | **`CeilDiv(aTotal, aUbFactor)`**（总 chunk 数；empty 视 outerAProd=1，与 normal §6.1 `outerAProd × aSplitChunkCnt` 同型；host 端填、**kernel 不直接读**，已体现在 aBigCoreCnt/aBigCoreLoopCnt/aSmallCoreLoopCnt）|
| `aSplitChunkCnt` | 同 `aLoopCntTotal`（empty 无 outer A，aSplitChunkCnt = aLoopCntTotal；host 端填、kernel 不读）|
| `aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt` | §12.3.3 Step 4 |
| `aUbFactor` | §12.3.3 Step 2 实际值（≤ `max_ub_factor`）|
| `axisShape[0]` | **`aTotal`**（kernel 需要用它算最后一 chunk 的 partial 长度；其余 axisShape[1..8] = 0）|
| `postReduceUbSize` | `CeilAlign(aUbFactor × sizeof(D_T), blockSize)`（postIn + outBuf 单路字节数）|
| `tmpBufUbSize` | `(N_tmp > 0) ? CeilAlign(aUbFactor × sizeof(float), blockSize) : 0`（fp32 单路字节数，kernel 端按 N_tmp 申请对应数量 TBuf）|
| 其余 (`axisNum / axisShape[1..8] / axisStride / aSplit / rSplit / aUbFactorAlign / rUbFactor / rUbFactorAlign / innerAProd* / innerRProd* / rLoopCntTotal / preReduceUbSize / cacheBufUbSize`) | 0（kernel 不读）|

> kernel 端读字段沿用 normal 模板的名字（`aUbFactor` / `aLoopCntTotal` / `axisShape[0]` 等），语义按本表理解；**不需要新增 tilingdata struct**。`aTotal` 放在 `axisShape[0]` 而不另开字段，与 normal 模板下 axisShape 是"轴 size"的语义自然兼容（empty 视为合 A 后的单 A 轴）。

#### 12.3.5 Kernel 骨架（独立 `_empty.h` 文件）

文件组织：
```
op_kernel/arch35/
├── <op>.h            ← normal 模板 kernel 类
└── <op>_empty.h      ← 空 tensor 模板 kernel 类（本节）
```

EMPTY_A + EMPTY_R **共用同一份 `<op>_empty.h`**，靠 `usedCoreNum` 区分：`usedCoreNum=0` 直接早退、`usedCoreNum>0` 走 EMPTY_R 主循环。

> **下面伪码用到的算子级编译期常量**（每个算子 kernel 类内自定义，由算子作者按业务实现填）：
> - `has_post_reduce_input` (bool)：算子原型是否含 postReduceInput（== `N_post_alive > 0`）；决定是否 CopyIn postIn
> - `has_post_elewise` (bool)：算子是否在 reduce 后做 elewise 计算（== 有 post-elewise 链路）；决定 Duplicate 写 fp32 tmpBuf 还是 D_T outBuf
>
> 两者与 `Reducer::empty_r_output_value` / `Reducer::needs_bisection` 同性质——都是算子级 `if constexpr` 常量，编译期分发死代码消除。

```cpp
// <op>_empty.h（伪码骨架；OperatorKernelEmpty 为占位名）
template <typename DType>
class OperatorKernelEmpty {     // ← 注意：不带 isTailR 模板参数
public:
    void Init(/* 算子原型所有输入/输出 */, const TilingData* td);

    void Process() {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx >= usedCoreNum_) return;        // ★ EMPTY_A: usedCoreNum=0 → 所有核早退

        // 下面仅 EMPTY_R（usedCoreNum > 0）会执行

        // blockIdx → [aStart, aEnd)（§6.3 同型 kernel 端映射，按 a 元素数 = chunk 数 × aUbFactor 切）
        int64_t aStart, aEnd;
        if (blockIdx < aBigCoreCnt_) {
            aStart = blockIdx * aBigCoreLoopCnt_ * aUbFactor_;
            aEnd   = aStart + aBigCoreLoopCnt_ * aUbFactor_;
        } else {
            aStart = aBigCoreCnt_ * aBigCoreLoopCnt_ * aUbFactor_
                   + (blockIdx - aBigCoreCnt_) * aSmallCoreLoopCnt_ * aUbFactor_;
            aEnd   = aStart + aSmallCoreLoopCnt_ * aUbFactor_;
        }
        aEnd = min(aEnd, aTotal_);                   // 防越界

        for (int64_t aOff = aStart; aOff < aEnd; aOff += aUbFactor_) {
            int64_t aLen = min(aUbFactor_, aEnd - aOff);

            if constexpr (has_post_elewise) {
                // 有 post-elewise：Duplicate empty_r_output_value 写 fp32 tmpBuf（reduce 输出语义，对应 normal tmpBuf[1]）
                DuplicateEmptyROutputVf<Reducer, /*dtype=*/float>(tmpBuf_reduce_output, aLen);

                if constexpr (has_post_reduce_input) {
                    CopyIn_post(aOff, aLen);
                }

                // post-elewise 读 tmpBuf_reduce_output（reduce 输出）+ postInBuf → 写 outBuf
                //   主例（cast 完全融 VF, N_tmp=1）：单 VF 内 reg-level cast，仅读 tmpBuf_reduce_output
                //   变体（cast 落 UB, N_tmp≥1+）：多 VF 复用 fp32 中间 tmpBuf 路（按 §12.3.2 C 变体）
                PostElewise(outBuf, tmpBuf_reduce_output, postInBuf, /* extra tmpBuf if any */, aLen);
            } else {
                // 无 post-elewise：直接 Duplicate empty_r_output_value（D_T 域）→ outBuf
                //   sum/prod/max/min/any/all → identity；mean → NaN
                DuplicateEmptyROutputVf<Reducer, /*dtype=*/D_T>(outBuf, aLen);
            }
            CopyOut(aOff, outBuf, aLen);             // GM 上 A 轴 dense
        }
    }

private:
    // tilingdata 字段（按 §12.3.4 映射读；kernel 主循环用以下字段算 aStart/aEnd 与 chunk 步进，
    // 不直接读 aLoopCntTotal——它已经体现在 aBigCoreCnt / aBigCoreLoopCnt / aSmallCoreLoopCnt 里）
    int32_t usedCoreNum_;       // = tilingData.usedCoreNum        ← 与 §四 TilingData int32_t 对齐
    int64_t aTotal_;            // = tilingData.axisShape[0]       ← aTotal 走 axisShape[0]
    int64_t aUbFactor_;         // = tilingData.aUbFactor          ← §12.3.3 Step 2 实际值
    int32_t aBigCoreCnt_;       // = tilingData.aBigCoreCnt        ← 大核个数（int32_t，与 §四 对齐）
    int64_t aBigCoreLoopCnt_;   // = tilingData.aBigCoreLoopCnt    ← 每大核 chunk 数
    int64_t aSmallCoreLoopCnt_; // = tilingData.aSmallCoreLoopCnt  ← 每小核 chunk 数
    // ... TQue 声明：postInBuf（仅 has_post_reduce_input 时声明 N_post_alive 路 D_T）
    //              outBuf（必备 N_out 路 D_T）
    //              tmpBuf（仅 has_post_elewise 时声明 N_tmp 路 fp32，含 reduce 输出固定 1 路）
};
```

要点：
- **不申请 `preInBuf / cacheBuf`**（empty 模板不读 preReduceInput、无跨循环累加器）
- **不调用 `AscendC::ReduceXxx`**：reduce 输出由 `DuplicateEmptyROutputVf` 写 `Reducer::empty_r_output_value`（多数 reducer = identity；mean = NaN）
- **Duplicate 目标 buf 由 `has_post_elewise` 决定**（`if constexpr` 分发，参主循环）：
  - 有 post-elewise → Duplicate 写 **fp32 tmpBuf**（reduce 输出语义，对应 normal §九 tmpBuf[1]）；post-elewise 读此 tmpBuf 作为输入；最后 cast 到 outBuf（由 post-elewise VF 内部完成）
  - 无 post-elewise → Duplicate 直接写 **D_T outBuf**，`N_tmp = 0`
- **fp32 tmpBuf 路数 `N_tmp` 由依赖图决定**（§12.3.2 B）：
  - 有 post-elewise 时 N_tmp ≥ 1（reduce 输出固定 1 路）
  - cast 完全融 VF（主例）→ N_tmp = 1
  - cast 落 UB（变体）→ N_tmp ≥ 1（依赖图分析新增 fp32 中间路）
- **跳过 `post_op`**：`empty_r_output_value` 已是 post_op 的最终结果（参 §1.3 表），kernel 不走 post_op 链路，省一步乘法
- **`if constexpr` 分发** `has_post_reduce_input / has_post_elewise`：纯 sum/max/min/prod 等无 postIn 无 post-elewise 算子直接走 Duplicate + CopyOut，无 CopyIn、无 tmpBuf 分配

#### 12.3.6 边界

- `aTotal == 0` 不会走到 EMPTY_R（A 全非 0 时 aTotal ≥ 1，因 ∏≥1；A 有 0 时已被 EMPTY_A 抢走）
- `usedCoreNum == 1`：单核独自处理整段，aBigCoreCnt = aBigCoreLoopCnt 退化
- mean 算子 NaN 输出与 numpy 一致；如果业务要求拒绝空 R，host 端在 §10.2 顶部判定时返回 FAIL 而非进 EMPTY_R

### 12.4 与 normal 模板的复用关系

| 共用 | 物理分离 |
|---|---|
| TilingKey 两 bool（§三）| **Kernel 类 / `.h` 文件**：`<op>.h`（normal）vs `<op>_empty.h`（empty）|
| TilingData struct layout（§四 / §12.3.4 重映射）| Kernel 类的模板参数（empty 不带 `isTailR`）|
| 入口 `__global__` 函数（一个入口、`if constexpr` 分发）| UB TQue 声明（empty 只声明 `postInBuf + outBuf`，不声明 preIn/tmpBuf/cacheBuf）|
| §6.2 大小核字段公式 + §6.3 blockIdx → [aStart, aEnd)（按 a 元素数切的简化版）| §11.2 主骨架 vs §12.3.5 简化骨架 |

### 12.5 binary 实例数

| | empty=0 (normal) | empty=1 (empty) | 总计 |
|---|---|---|---|
| 单 dtype | 2 (isTailR ∈ {0,1}) | 1 | 3 |
| 3 dtype | 6 | 3 | **9 份**（比纯 normal 多 3 份）|

---

## 十三、边界与约束

| 项 | 约束 |
|----|------|
| `axisNum` | 2 ≤ N ≤ 9 |
| `aLoopCntTotal` | = ∏(outer A 整根) × aSplitChunkCnt = ∏(outer A) × CeilDiv(axisShape[aSplit], aUbFactor)；多核分核：§6.2 字段公式 + §6.3 kernel 端映射 |
| `aSplitAxisIdx` / `rSplitAxisIdx` | 必须分别是 A / R 轴 |
| `ReduceXxx` src/dst | **不支持地址重叠**（AscendC API 通用约束，sum/max/min/prod/any/all 同族）；`outBuf` 与 `tmpBuf` 必须分配在 UB 不同段，详见 §九 |
| 每层 cacheBuf 占用 | **（仅 needs_bisection=true）** `aUbFactorAlign × innerAProdAlign × sizeof(float)` ≤ `cacheBufUbSize / cacheCount`（见 [[reduce-ub-partition-rules]] §3.4） |
| cacheBuf 每层 stride 32B 对齐 | **（仅 needs_bisection=true）** VF LoadAlign 强制 32B 对齐；用 `cacheLevelStride = CeilAlign(aUbFactorAlign × innerAProdAlign, blockSize/sizeof(fp32))` 作为 stride。AR + A bundle=1 时 levelStride=8 而非 1，否则非对齐访问 → 多 chunk 场景 reduce 结果错乱。`DoCaching` / 取 root 都用 levelStride（详见 §7.3.3） |
| 极小尾 A（axisShape × sizeof(D_T) < blockSize） | `aUbFactor` = axisShape（有效数），`aUbFactorAlign` 仍为一个 block；DataCopyPad blockLen 按真实字节算，UB 行 padding 自动 |
| tail R padding 清 identity | **仅 Generic 算子需要**（Fast 算子 `pre_elewise(pad_value) = identity`，pad 段经 pre_elewise 后已自动为 identity，不需清）。每次 Reduce 之前，tmpBuf 在最内 R 方向 `[R_inner, R_inner_align)` 必须填 `Reducer::identity`（pre-elewise 会破坏 CopyIn 时的 identity）。tail A 不需要。两条 needs_bisection 路径都需要。详见 §11.3 |
| partial chunk 处理 | `rLen < rUbFactor` 时按 needs_bisection 路径走两套方案：bisection=true 用 ClearChunkExtensionVf + MergeTmpBufVf（§11.4.2，每个 slot 在 partial 时显式清 chunk extension 段为 identity，再走全段 merge）；bisection=false 用 shrunk paddedSize（§11.4.3，per-iter UB layout 不分配 extension）。详见 §11.4 |
| `ClearInnerBurstTailPadVf` 调用条件 | **Generic + tail-R** 才调（Fast 不调，tail-A 任意 path 不调）：`rSplit < LastR` 每 chunk Reduce 前调一次，validR = `axisShape[LastR]`；`rSplit == LastR` partial chunk：bisection=true 时每 partial slot 单独调（validR = 该 slot 的 rLen），bisection=false 调 1 次（validR = rLen）。详见 §11.3.4 决策表 |
| A 方向 garbage 不需要清零 | aSplit partial 尾段 / aUbFactorAlign padding / innerAProdAlign padding 三处 A garbage 由 (a) 主-尾必同 aLen（仅 needs_bisection=true）、(b) Reduce 沿 R 走 A 独立、(c) CopyOut 按 actual 取 三条机制联合隔离，**不需要主动清零**。详见 §11.0 "A 方向 garbage 隔离机制"，sim 主动注入验证见 verify_a_isolation.py |
| 输入 dtype | fp16 / bf16 / fp32 |
| 输出 shape | 所有 A 轴顺序拼接，连续 |
| workspace | 0（normal 模板核间无依赖） |
| 退化情况 | 输入完全退化（∏shape == 1）时，§1.1 去 1 清空后保留占位 `A=1`，再触发"补 ARA 增广"前置 `[A=1, R=1]`，pattern 固定为 3 轴 ARA `[A=1, R=1, A=1]`，仍走本流程 |
| 空 tensor 行为 | A 轴 ∃ 0 → EMPTY_A（output 空 tensor、kernel 零操作、`usedCoreNum=0`、`SetBlockDim(1)`）；R 轴 ∃ 0 且 A 全非 0 → EMPTY_R（每 entry = `Reducer::identity`，可选 post_op / post_elewise）。两子模板共用 `isEmptyTensor=1` tilingkey 与同一份 `<op>_empty.h`，靠 `usedCoreNum` 区分；判定在 §1.1 合轴四步之前做。详见 §十二 |
| Reducer 接口 | 必须提供 `identity` / `combine` / `pad_value` / `needs_bisection` / `is_fast_path`；`combine` 满足结合律 + 交换律；`post_op` 可选。详见 §1.3 |
| Reducer 与几何 | 几何骨架（去 1 / 合轴 / 双切分 / ARA 增广 / pad 清零）reducer-agnostic；仅清零值、merge op、ReduceXxx API 派发三处随 reducer 变化 |
| `needs_bisection` | true: sum / mean；false: max / min / prod / any / all。**算子级常量，与 dtype 无关**。控制 cacheBuf 的用法（缓存树 vs 临时累加器）与 Phase A/B 是否启用；UB 分配在两路完全一致（cacheBuf 都是 16 KB） |
| mean 特例 | post-elewise VF 内 `× invRTotal`，**零新增 buf**（复用 outBuf）；空 R 时 0/0=NaN（与 numpy 一致），host 可选择拒绝 |
| any/all 特例 | bool=uint8，BS_INPUT=32，§5.3 FloorAlign 粒度变粗，UB 利用率略降 |
| 浮点结合律 | fp sum / mean 严格不满足；tree 顺序差异造成 ULP 级误差，工程默许 |

---

## 十四、与其他知识的关联

- UB 五分类、DB 决策、cacheBuf 硬约束：见 [[reduce-ub-partition-rules]]
- 二分累加调度、缓存树、`FindNearestPower2 / GetCacheID`：见 [[reduce-bisection-algorithm]]（**仅 needs_bisection=true 算子相关**）
- Group 模板（借 R 开多核 + workspace + SyncAll）：本设计不覆盖，后续单独沉淀
- AscendC ReduceXxx 系列 API：见 `adv_api/reduce/reduce.h`（`ReduceSum` / `ReduceMax` / `ReduceMin` / `ReduceProd` / `ReduceAny` / `ReduceAll`）
- 具体 reducer 算子设计文档建议引用本文 §1.3 接口签名，把 reducer policy 类（`identity` / `combine` / `pad_value` / `post_op` / `needs_bisection`）作为算子特化的核心扩展点
- Infershape 设计（axes 解析 / 空 axes 语义 / `keep_dims` 默认值 / `Ops::Base::ReduceDims*` helper / 与本文 §1.1 axes 处理一致的契约）：见 [[reduce-op-infershape-design]]
