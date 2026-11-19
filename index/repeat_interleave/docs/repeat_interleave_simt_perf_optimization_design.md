# RepeatInterleave SIMT 非连续路径性能优化设计

> 连续轴合并 + rank/axis 模板化

## 0. 文档信息

| 项 | 值 |
|---|---|
| 状态 | 连续轴合并 + rank 实例化已实现；axis 模板化待实施 |
| 代码基线 | `repeat_interleave_nc_single_commit`，HEAD `e38a1f1de` |
| 适用范围 | RegBase（Ascend950/350、Ascend960 A6 等）Simt 非连续路径，tiling key 301~304 |
| 关联文档 | `repeat_interleave_non_contiguous_simt_design.md`（现有实现走读） |
| 目标 | 降低 kernel 逐元素坐标计算/分支开销，缩短 SIMT 主拷贝时间 |
| 非目标 | 不改变 aclnn 接口、不改变输出语义、不改变 tiling key、不改动非 Simt 路径 |

**结论摘要**：

1. **连续轴合并**只改 tiling，kernel 零改动。它把视图的相邻连续维折叠，直接把每元素坐标除法从 `rank-1` 次降到 `mergedRank-1` 次；收益确定，风险可控，建议先做。
2. **rank/axis 模板化**只改 kernel 热循环。仅模板化 rank 可以展开循环，但 `k == axis` 判断仍在；要真正消除判断，需要 axis 模板化或分支化改写。模板化会带来代码体积和编译时间增长，建议在轴合并之后按 profiling 结果决定深度。
3. 两者互补：合并降低 rank，模板消除剩余循环/判断。推荐顺序为“轴合并 → rank 模板 → 可选 axis 模板”。

---

## 1. 背景

### 1.1 现有实现回顾

非连续路径的端到端链路：

```text
aclnn：isSupportNCNonContiguousPath → CreateView（保留 viewShape/viewStrides/viewOffset）
  ↓
tiling：RepeatInterleaveTilingKernelSimt 接管视图
  - 输出均匀切核
  - 宽度决策：totalOutSize / xSpan / M / repeats dtype → int32 或 int64
  - 前缀和路由：GM（CumSumExclusive）或 UB（本核 SIMD 扫描）
  - 下发 rank / axis / outStrides / xStrides / M / R 等
  ↓
kernel：apt 按 key 301~304 分派
  - 301/302：CumSumExclusive → SyncAll → Simt
  - 303/304：Simt（UB 扫描或标量）
  - 主拷贝：逐输出元素
      输出下标 → 行主序坐标（魔数除法）
      → repeat 轴坐标换源行（scalar 除法 / tensor 查表）
      → 与 xStrides 点积 → y[out] = x[srcOffset]
```

关键源码位置：

| 环节 | 位置 |
|---|---|
| 视图采集 | `op_host/arch35/repeat_interleave_tiling_base.cpp:131` |
| 输出切核/宽度/前缀路由 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:230` |
| 输出 strides | `op_host/arch35/repeat_interleave_tiling_simt.cpp:91` |
| workspace | `op_host/arch35/repeat_interleave_tiling_simt.cpp:52` |
| tiling data 下发 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:301` |
| 主拷贝 VF | `op_kernel/arch35/repeat_interleave_simt.h:97` |
| Simt 入口/相位 | `op_kernel/arch35/repeat_interleave_simt.h:137`、`:402` |

### 1.2 当前热点

主拷贝 VF `RepeatInterleaveSimtCopy`（`repeat_interleave_simt.h:97`）每个输出元素执行：

```text
for k = 0 .. rank-2:
    dimIdx = UintDiv(rem, outMagic[k], outShift[k])   // 魔数除法
    rem   -= dimIdx * outStrides[k]
    if (k == axis)                                    // 运行时判断
        coord = srcRow(dimIdx)
    else
        coord = dimIdx
    srcOffset += coord * xStrides[k]

末维：
    if (rank-1 == axis)                               // 运行时判断
        srcOffset += srcRow(rem) * xStrides[rank-1]
    else
        srcOffset += rem * xStrides[rank-1]

yGm[out] = xGm[srcOffset]
```

逐元素成本拆分：

| 操作 | 次数 | 说明 |
|---|---|---|
| `UintDiv` | `rank-1` | 32/64 位魔数乘加+移位；64 位更贵 |
| `dimIdx * outStride` + 减法 | `rank-1` | 坐标剥离 |
| `k == axis` 判断 | `rank-1` | 均匀分支，但仍在热循环内 |
| 末维 `rank-1 == axis` 判断 | 1 | 每个元素一次 |
| `coord * xStride` + 加法 | `rank` | 源偏移点积 |
| 标量 repeats 的 `q / r0` | 1 | 仅 scalar 路径 |
| tensor repeats 的 `srcRowTab[q]` | 1 | 仅 tensor 路径 |
| GM load / store | 1 / 1 | 通常主导延迟 |

优化机会对应两类：

- **减少循环次数/除法次数**：合并视图中的连续轴；
- **减少循环控制/判断**：按 rank（可选 axis）实例化模板。

> 注意：该 kernel 是逐元素 gather，性能通常受 GM 访问延迟/带宽约束。整数运算优化能否转化为端到端收益，必须用代表性 shape 实测；本文给出收益上界和测量方法，不预设百分比。

---

## 2. 方案一：连续轴合并

### 2.1 设计思想

`x` 是视图时，逻辑上相邻的维在 storage 中可能连续。若两个相邻维 `i`（外）和 `i+1`（内）满足：

```text
xStride[i] == xStride[i+1] * dim[i+1]
```

则可以把它们折叠成一个维：

```text
mergedDim    = dim[i] * dim[i+1]
mergedStride = xStride[i+1]
```

折叠后，源偏移的点积结果不变，但坐标分解少了一维、少了一次 `UintDiv`。由于输出是连续 Tensor，对应的输出维也按同样方式折叠，输出线性下标语义不变。

**约束**：

- repeat 轴必须保持独立，不参与合并；
- 不跨 repeat 轴合并（轴左侧只与左侧合并，右侧只与右侧合并）；
- 非 axis 的 size-1 维可直接删除（坐标恒 0，对偏移无贡献）；
- 零/负 stride 的维不参与合并（该维保留为单独维）；如需最保守，可在检测到任何非正 stride 时整体回退原始 rank，避免与 kernel 无符号 stride 寻址的边界冲突。

### 2.2 合并算法

#### 2.2.1 输入输出

输入：

- `inputShape_`：原始视图 shape，rank ∈ [1, 4]；
- `xStrides_`：原始视图 strides；
- `axis_`：原始 repeat 轴（已转正）；
- `R = yShape_[axis_]`：输出 repeat 轴长度。

输出（内部合并表示，不改变算子输出 shape）：

```cpp
struct SimtMergedView {
    int64_t rank;                              // 合并后 rank，1~4
    int64_t axis;                              // 合并后 repeat 轴下标
    int64_t dims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM];       // 合并后各维大小
    int64_t xStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM];   // 合并后源 strides
    int64_t outDims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM];    // 合并后输出维大小（axis 维为 R）
    int64_t outStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM]; // 合并后输出行主序 strides
};
```

#### 2.2.2 算法步骤

简化后的实现按“先把 axis 左右分开，再各自合并，最后拼回”三步走。

**第 1 步：分左右两段，同时丢掉非 axis 的 size-1 维**

```text
leading  = []   // axis 左侧
trailing = []   // axis 右侧

for i in [0, rank):
    if (i != axis && inputShape_[i] == 1) continue;   // size-1 对地址无贡献
    entry = {dim = inputShape_[i], stride = xStrides_[i]}
    if (i < axis) leading.push(entry)
    elif (i > axis) trailing.push(entry)
```

**第 2 步：左右两段各自做“栈式合并”**

```text
mergeAdjacent(list):
    merged = []
    for entry in list:
        if (merged 非空 && canMerge(merged.back(), entry)):
            merged.back().dim    *= entry.dim
            merged.back().stride  = entry.stride
            // 不 push entry：entry 被并进前一块
        else:
            merged.push(entry)
    return merged

canMerge(prev, cur):
    cur.dim > 0 && cur.stride > 0 && prev.stride > 0 &&
    prev.stride == cur.stride * cur.dim
```

`merged.back()` 就是“当前已经合并好的最后一块”：

- 能合并就把它变大，继续留在栈顶；
- 不能合并就让当前维入栈，成为新的栈顶。

**第 3 步：把 axis 拼回中间**

```text
entries = leading + [axisEntry] + trailing
axisIdx = leading.size()          // axis 在新列表中的下标
axisEntry = {dim = M, stride = xStrides[axis]}
```

因为左右两段从不跨 axis 合并，所以 `axisIdx` 就是左侧合并后的维数，不需要任何下标调整。

**第 4 步：生成输出维和输出 strides**

```text
rank = entries.size()
for i in [0, rank):
    outDims[i] = (i == axisIdx) ? R : entries[i].dim

outStrides[rank-1] = 1
for i = rank-2 .. 0:
    outStrides[i] = outStrides[i+1] * outDims[i+1]
```

**第 5 步：校验**

- `entries[axisIdx].dim == M`；
- `Π outDims == totalOutSize`；
- `rank ∈ [1, 4]`；
- 任一校验失败，回退原始视图表示。

#### 2.2.3 手工走一遍

以 `viewShape = (2,3,4,5)`、`xStrides = (60,20,5,1)`、`axis = 3` 为例：

```text
leading  = [(2, 60), (3, 20), (4, 5)]
trailing = []
axis     = (5, 1)
```

对 `leading` 做栈式合并：

| 步骤 | 当前维 | 栈顶 `merged.back()` | 能否合并 | 合并后的 `merged` |
|---|---|---|---|---|
| 1 | `(2, 60)` | 空 | — | `[(2, 60)]` |
| 2 | `(3, 20)` | `(2, 60)` | `60 == 20 * 3` ✅ | `[(6, 20)]` |
| 3 | `(4, 5)` | `(6, 20)` | `20 == 5 * 4` ✅ | `[(24, 5)]` |

拼回 axis：

```text
entries  = [(24, 5), (5, 1)]
axisIdx  = 1
```

如果 `R=10`，则：

```text
outDims    = [24, 10]
outStrides = [10, 1]
```

最终 kernel 看到的内部表示是：

```text
rank=2, axis=1, xStrides=(5,1), outStrides=(10,1)
```

如果中间有空洞，例如 `xStrides = (100,20,5,1)`、`axis = 2`：

```text
leading = [(2, 100), (3, 20)]   // 100 != 20*3，不能合并
axis    = (4, 5)
trailing= [(5, 1)]
```

最终 rank 仍为 4，保持原样。**能合就合，不能合就回退**。

#### 2.2.4 边界策略

| 场景 | 策略 |
|---|---|
| 非 axis 维大小为 1 | 直接删除，不参与合并 |
| axis 维大小为 1 | 保留，不删除；左右两侧不能跨它合并 |
| 任一非 axis 维 stride ≤ 0 | 不跨该维合并；该维保留为单独维 |
| 空输出（`totalOutSize == 0`） | 跳过合并，保持原始 rank/axis；kernel 整核空跑 |
| 合并后 rank > 4 | 不应发生；加断言 |
| 合并后 `Π outDims != totalOutSize` | 合并 bug；tiling 报错或回退原始 rank |
| 合并乘积溢出 int64 | 使用 int64 计算并做溢出检查；失败回退原始 rank |

> 之所以对零/负 stride 保守：当前 aclnn 门控只排除了 `stride == 0`，未排除负 stride；kernel 使用无符号域做地址计算。合并本身不会修复负 stride 的正确性问题，但为了避免引入额外变量，建议只在正 stride 块上合并。

### 2.3 正确性证明

#### 2.3.1 单次合并的偏移等价

设外维 A、内维 B，坐标分别为 `a ∈ [0, A)`、`b ∈ [0, B)`，对应 stride 为 `sA`、`sB`。若 `sA = B * sB`，定义合并坐标：

```text
c = a * B + b
```

原偏移：

```text
offset = a * sA + b * sB
       = a * (B * sB) + b * sB
       = (a * B + b) * sB
       = c * sB
```

合并后维度大小 `A * B`、stride `sB`，偏移仍为 `c * sB`。归纳到多个维的连续块，结论成立。

#### 2.3.2 输出维合并的等价

输出是连续 Tensor，行主序 strides 对相邻维天然满足：

```text
outStride[i] = outDims[i+1] * outStride[i+1]
```

因此把相邻输出维折叠成 `outDims[i] * outDims[i+1]`、stride 取 `outStride[i+1]`，任意输出线性下标对应的全局地址不变。合并后的 `outStrides` 由 `outDims` 重新按行主序计算即可。

#### 2.3.3 repeat 语义保持

- axis 维始终独立，`M`、`R`、`srcRowTab`、`repeatsCount` 全部不变；
- 非 axis 维的合并只改变坐标分解方式，不改变 repeat 轴的源行映射；
- size-1 维删除不改变输出元素数、不改变任何非零坐标；
- 因此 `y[out] = x[srcOffset]` 的映射逐元素等价。

### 2.4 Tiling 侧改造

#### 2.4.1 新增成员

`RepeatInterleaveTilingKernelSimt` 建议新增：

```cpp
int64_t simtRank_{0};
int64_t simtAxis_{0};
int64_t simtXStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
int64_t simtOutStrides_[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
int64_t repeatAxisSize_{0};   // 原始 M，合并前保存
int64_t totalRepeatSum_{0};   // 原始 R，合并前保存
```

保留 Base 的 `rank_ / axis_ / xStrides_` 作为“原始视图表示”，用于：

- `Simt::IsCapable` 的原始 rank 判断；
- `CalcUseInt64` 的原始 `xSpan`、原始 `M`；
- `CumSumTiling`、`prefixInUb` 等原始 shape 相关计算；
- 回退/调试。

`simtRank_ / simtAxis_ / simtXStrides_ / simtOutStrides_` 只用于最终 TilingData 下发。

#### 2.4.2 DoOpTiling 流程调整

现有顺序（`repeat_interleave_tiling_simt.cpp:230`）与新顺序对比：

| 步骤 | 现有 | 建议 |
|---|---|---|
| 1 | rank 防御 | 不变 |
| 2 | `ubSize_ -= DCACHE` | 不变 |
| 3 | `isRepeatScalar_` | 不变 |
| 4 | `repeatAxisDim = inputShape_[axis_]` | 改为保存 `repeatAxisSize_`，并保存 `totalRepeatSum_ = yShape_[axis_]` |
| 5 | `CalcOutStrides()` | 移到合并之后，基于 `SimtMergedView` 计算；若允许合并失败回退，需保留/重新计算原始 `outStrides_` |
| 6 | `totalOutSize_` | 不变（原始 yShape 或合并 outDims 乘积一致） |
| 7 | 输出均匀切核 | 不变 |
| 8 | `CalcUseInt64()` | 不变（必须在合并前，使用原始 xStrides） |
| 9 | `CumSumTiling()` / `isCumSumCast_` | 不变（使用原始 shape/axis） |
| 10 | prefix GM/UB 路由 | 不变（使用原始 M） |
| 11 | `mergedDim_[1] = repeatAxisDim` | 改为 `mergedDim_[1] = repeatAxisSize_` |
| 12 | — | 新增 `BuildMergedView()` + 校验 + 填 `simt*` 成员 |

关键点：

- **`M`/`R` 必须在任何 axis 重映射之前保存**；`GetWorkspaceSize`、`PostTiling`、`Dump` 都不能再用 `inputShape_.GetDim(axis_)` / `yShape_.GetDim(axis_)`。
- `CalcUseInt64` 必须在合并前完成；合并后 `inputShape_` 不再代表原始 4D 视图，`xSpan` 虽等价但没必要重新算。
- `CalcOutStrides` 改为接收 `SimtMergedView`，基于 `outDims/axis` 计算；不要在原始 `rank_/axis_` 上继续算。

#### 2.4.3 GetWorkspaceSize / PostTiling / Dump

| 位置 | 现状 | 改造 |
|---|---|---|
| `GetWorkspaceSize` (`:51`) | `inputShape_.GetDim(axis_)`、`yShape_.GetDim(axis_)` | 改用 `repeatAxisSize_`、`totalRepeatSum_` |
| `PostTiling` (`:182`) | `set_rank(rank_)`、`set_axis(axis_)`、`set_repeatAxisSize(inputShape_.GetDim(axis_))`、`set_totalRepeatSum(yShape_.GetDim(axis_))`、`set_outStrides(outStrides_)`、`set_xStrides(xStrides_)` | `set_rank(simtRank_)`、`set_axis(simtAxis_)`、`set_repeatAxisSize(repeatAxisSize_)`、`set_totalRepeatSum(totalRepeatSum_)`、`set_outStrides(simtOutStrides_)`、`set_xStrides(simtXStrides_)` |
| `DumpSimtTilingInfo` (`:222`) | 打印原始 rank/axis/strides | 同时打印原始与合并后信息，便于定位 |

`TilingData` 结构体不需要新增字段：`rank/axis/outStrides/xStrides` 字段直接承载合并后的值；`repeatAxisSize/totalRepeatSum` 语义不变。kernel 无需修改。

#### 2.4.4 建议的 helper 接口

```cpp
struct SimtMergedView {
    int64_t rank{0};
    int64_t axis{0};
    int64_t dims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM]{0};
    int64_t xStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM]{0};
    int64_t outDims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM]{0};
    int64_t outStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM]{0};
};

bool BuildSimtMergedView(const gert::Shape& inputShape,
                         const int64_t xStrides[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM],
                         int64_t axis, int64_t outputAxisSize,
                         int64_t totalOutSize, SimtMergedView& merged);
```

返回 false 时 tiling 报错（或回退原始 rank，取决于是否允许合并失败）。建议：合并是可选优化，失败时回退原始表示并继续，不阻断功能。若选择回退，需要在失败分支保留/重新计算原始 `outStrides_`，并继续使用原始 `rank_/axis_/xStrides_` 下发 TilingData。

### 2.5 Kernel 侧影响

**无代码改动**。kernel 只消费 TilingData 中的 `rank / axis / outStrides / xStrides`：

- `SimtImpl::Init` 按 `rank` 加载 strides、计算魔数；
- `RepeatInterleaveSimtCopy` 按 `rank` 循环、按 `axis` 判断；
- `repeatAxisSize / totalRepeatSum` 语义不变；
- `srcRowTab` / prefix / 切核 / workspace 全部不变。

### 2.6 收益分析

#### 2.6.1 除法次数

每元素坐标除法次数：

```text
before = rank - 1
after  = mergedRank - 1
```

典型收益：

| 场景 | 原 rank | 合并后 rank | 每元素除法 |
|---|---|---|---|
| 4D 连续视图，axis=3 | 4 | 2 | 3 → 1 |
| 4D 连续视图，axis=0 | 4 | 2 | 3 → 1 |
| 4D 连续视图，axis=1/2 | 4 | 3 | 3 → 2 |
| 4D 有间隔 stride，无相邻连续块 | 4 | 4 | 3 → 3 |
| 含多个 size-1 维 | 4 | 2 | 3 → 1 |

粗略上界：每合并掉一维，节省 1 次 `UintDiv` + 1 次乘减 + 1 次比较。按 32 位 `UintDiv` 约 3~5 条整数指令、64 位约 5~10 条估算，rank 4→2 每元素可省约 10~30 条整数指令；实际收益还要扣除流水线、分支预测和 GM 访存的影响。

#### 2.6.2 其他收益

- `outStrides/xStrides` 的有效维数减少；`Init` 的魔数预计算循环（`k+1<rank`）变短（一次性，收益小；stride 装载当前固定遍历 4 个元素，不受影响）；
- 坐标剥离的乘减、`srcOffset` 的乘加同步减少；
- 若合并后 axis 变成末维（尾部都是 size-1 维被删除），可触发 kernel 的末维 remainder 优化，减少最后一次除法；
- 不改变输出切核、workspace、前缀和路由，风险隔离。

#### 2.6.3 局限

- 合并只对“源视图在相邻维上连续”的块有效；棋盘状 stride 可能完全无法合并；
- 对 GM 带宽受限的大 Tensor，减少整数运算未必带来明显端到端收益；
- 收益上限是“除法次数减少”，不会改变每元素一次 GM load/store 的本质；
- 若后续要获得更大收益，需要在合并后的连续尾块上做 MTE 行拷贝（见 5.4）。

### 2.7 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 跨 axis 合并 | repeat 语义错误 | 合并条件显式排除 axis；单测覆盖 axis 首/中/尾 |
| axis 下标未同步 | 源行映射错误 | 删除/合并后更新 `axisIdx`；断言 `dims[axisIdx] == M` |
| size-1 axis 被删除 | 丢失 repeat 轴 | 只删除非 axis 的 size-1 维 |
| 输出维未同步合并 | outStrides 错误，写到错误地址 | 用合并后 outDims 重算 outStrides；断言乘积等于 totalOutSize |
| 零/负 stride | 合并后无符号寻址异常 | 非正 stride 不参与合并；必要时整体回退原始 rank |
| `M/R` 被 axis 重映射影响 | workspace/table 大小错误 | 合并前保存 `repeatAxisSize_/totalRepeatSum_`；所有消费点改用保存值 |
| 空输出 | 合并无意义且可能除零/负维 | `totalOutSize == 0` 时跳过合并 |
| 合并后 rank 越界 | kernel 数组越界 | 断言 rank ∈ [1,4]；失败回退原始表示 |

### 2.8 测试计划

#### 2.8.1 Tiling UT

利用 `gert::TensorV2::MutableStride()` + `TilingContextFaker().InputTensors(...)` 构造视图输入（索引类算子已有类似用法），断言 TilingData：

- `rank / axis / xStrides / outStrides` 符合预期；
- `repeatAxisSize == M`、`totalRepeatSum == R`；
- `totalOutSize`、`usedCoreNum/formerCoreOutNum/tailCoreOutNum`、tiling key 不变；
- 覆盖：
  - 4D 连续视图 axis=0/1/2/3；
  - 4D 有间隔 stride（不可合并）；
  - size-1 维在前/中/后；
  - axis 维 size=1（标量路径）；
  - rank=1/2/3；
  - 空输出；
  - int32/int64 repeats、GM/UB 路由。

#### 2.8.2 功能对拍

- 用视图构造 `x`，物化后与 `torch.repeat_interleave` 对拍；
- scalar/tensor repeats；repeats 含 0；int32/int64；BOOL；`viewOffset != 0`；
- 随机 fuzz：rank 1~4、随机 axis、随机合法 strides、随机 repeats，比较逐元素结果。

#### 2.8.3 回归

- 现有 op_api UT、op_host UT、ST 全部通过；
- 非视图/非 RegBase/rank>4/零 stride 回退路径行为不变。

---

## 3. 方案二：rank / axis 模板化

### 3.1 设计思想

`rank` 和 `axis` 当前是 TilingData 中的运行时值。主拷贝 VF 的循环边界、`k == axis` 判断、末维判断都依赖它们。若把 `rank`（以及可选的 `axis`）提升为编译期模板参数：

- 循环可以完全展开；
- `k == axis` 在展开后可被常量折叠（或改为模板递归展开彻底消除），`rank-1 == axis` 可用 `if constexpr` 彻底消失；
- 编译器可以更好地调度乘加/查表/访存。

### 3.2 设计选项

| 方案 | 模板参数 | 消除的运行时开销 | 每 class VF 实例数（估算） | 备注 |
|---|---|---|---|---|
| A | `kRank` | 循环控制、循环边界 | 4 rank × 2 scalar/table = 8 | 最小改动，axis 判断仍在 |
| B | `kRank + kAxisIsLast` | 末维判断；axis 为末维时消除循环内 axis 判断 | 4 × 2 × 2 = 16 | 覆盖常见“axis 在末尾” |
| C | `kRank + kAxis` | 循环、`k==axis`、末维判断全部编译期 | 10 组合 × 2 = 20 | 热循环最简，代码体积最大 |
| D | `kRank` + 分支化 axis | 循环控制；axis 用 select 捕获后统一修正 | 4 × 2 = 8 | 代码体积与 A 相同，需实测 select 成本 |

其中：

- 方案 A 只解决循环，不解决判断。若目标是“减少判断”，A 不够。
- 方案 C 最彻底；方案 B 是折中；方案 D 用“先按普通维累加、最后修正 axis”避免逐维分支。

### 3.3 模板签名

建议只模板化 **VF**，不模板化整个 `SimtImpl`：

```cpp
template <typename T, typename IdxT, bool kScalarRepeat, uint32_t kRank, uint32_t kAxis>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX)
inline void RepeatInterleaveSimtCopy(
    __gm__ T* xGm, __gm__ IdxT* srcRowTab, __gm__ T* yGm,
    __ubuf__ SimtUDivT<IdxT>* outStrides, __ubuf__ SimtUDivT<IdxT>* outMagic,
    __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd,
    SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift)
{
    using UDivT = SimtUDivT<IdxT>;
    static_assert(kRank >= 1 && kRank <= SIMT_MAX_DIM_NUM, "invalid rank");
    static_assert(kAxis < kRank, "invalid axis");

    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
        #pragma unroll
        for (uint32_t k = 0; k + 1 < kRank; k++) {          // kRank 为常量，展开后 k 可常量折叠
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            // kAxis 为常量；循环完全展开后该比较应被常量折叠。若需强制，
            // 可改为模板递归展开（Decompose<k>），避免依赖编译器优化。
            if (k == kAxis) {
                srcOffset += SourceRow<kScalarRepeat>(dimIdx, srcRowTab, r0Magic, r0Shift) * xStrides[k];
            } else {
                srcOffset += dimIdx * xStrides[k];
            }
        }
        if constexpr (kRank - 1 == kAxis) {
            srcOffset += SourceRow<kScalarRepeat>(rem, srcRowTab, r0Magic, r0Shift) * xStrides[kRank - 1];
        } else {
            srcOffset += rem * xStrides[kRank - 1];
        }
        yGm[out] = xGm[srcOffset];
    }
}
```

其中 `SourceRow` 是 scalar/tensor 的小辅助：

```cpp
template <bool kScalar, typename UDivT, typename IdxT>
__aicore__ inline UDivT SourceRow(UDivT q, __gm__ IdxT* tab, UDivT r0Magic, UDivT r0Shift)
{
    if constexpr (kScalar) {
        return Simt::UintDiv(q, r0Magic, r0Shift);
    } else {
        return static_cast<UDivT>(tab[q]);
    }
}
```

> 说明：`if constexpr (k == kAxis)` 不能直接用于普通循环变量（`k` 不是常量表达式）。因此设计上采用
> “`kRank` 编译期常量 + 强制展开 + 编译器常量折叠”的方式；如果实测发现编译器没有消除比较，
> 再把循环改为模板递归展开（`Decompose<k, kRank, kAxis>`）或按 axis 位置拆成多个特化。

### 3.4 分发策略

保持 tiling key 301~304 不变；在 `CopyScalar` / `CopyTable` 内部做一次 rank/axis 分发：

```cpp
template <bool kScalar>
__aicore__ inline void DispatchCopy(...)
{
    switch (rank_) {
        case 1: LaunchCopy<kScalar, 1, 0>(...); break;
        case 2:
            if (axis_ == 0) LaunchCopy<kScalar, 2, 0>(...);
            else            LaunchCopy<kScalar, 2, 1>(...);
            break;
        case 3:
            switch (axis_) {
                case 0: LaunchCopy<kScalar, 3, 0>(...); break;
                case 1: LaunchCopy<kScalar, 3, 1>(...); break;
                default: LaunchCopy<kScalar, 3, 2>(...); break;
            }
            break;
        case 4:
            switch (axis_) {
                case 0: LaunchCopy<kScalar, 4, 0>(...); break;
                case 1: LaunchCopy<kScalar, 4, 1>(...); break;
                case 2: LaunchCopy<kScalar, 4, 2>(...); break;
                default: LaunchCopy<kScalar, 4, 3>(...); break;
            }
            break;
        default:
            // tiling 已保证 rank ∈ [1,4]；此处兜底到 4/3 或直接 return
            break;
    }
}
```

`LaunchCopy` 内部调用 `asc_vf_call<RepeatInterleaveSimtCopy<T, IdxT, kScalar, kRank, kAxis>>`。

建议：

- **不要**把 rank/axis 编进 tiling key。否则 apt 的 `TILING_KEY_IS` 分支、TilingData 注册和测试矩阵都会成倍增长；而 switch 每核每 kernel 只执行一次，开销可忽略。
- 只模板化 VF；`SimtImpl::Init / Process / ScanPrefixUb / ExpandSrcRowTab` 保持运行时 rank/axis，避免类实例爆炸。
- `Init` 仍然按运行时 `rank_` 装载 strides/魔数；这是一次性开销，不需要模板化。

### 3.5 实例数与代码体积

每个编译 binary 中，`SimtImpl` 的实例数：

```text
IdxT（int32/int64） × kPrefixInUb（false/true） = 4 个 class
```

每个 class 内的 VF 实例数：

| 方案 | 每 class | 每 binary（×4） |
|---|---|---|
| A / D | 8 | 32 |
| B | 16 | 64 |
| C | 20 | 80 |

> 以上为粗略估算；实际数量取决于 `DTYPE_X`/`DTYPE_REPEATS` 是否按 binary 拆分配置，以及编译器是否复用相同实例。实施前应测：编译时间、kernel `.o`/`.so` 体积、`nm --size-sort` 中 VF 符号大小。

如果代码体积敏感：

- 先做方案 A 或 D；
- 只特化 rank 1~3，rank 4 保留运行时循环；
- 或只对“axis 在末维”做 B，其他情况走运行时 VF。

### 3.6 收益分析

| 优化点 | 方案 A | 方案 B | 方案 C | 方案 D |
|---|---|---|---|---|
| 循环控制消除 | √ | √ | √ | √ |
| 循环边界常量折叠 | √ | √ | √ | √ |
| `k == axis` 判断消除 | × | 仅 axis 末维 | √ | ×（改 select） |
| 末维判断消除 | × | √ | √ | 部分 |
| 每元素额外修正 | 无 | 无 | 无 | 一次乘减/乘加 |
| 代码体积 | 最小 | 中 | 最大 | 最小 |

- 对 rank 4、不可合并的视图，方案 C 的每元素指令数最少；
- 对合并后 rank 2~3 的常见视图，方案 A/D 的循环只有 1~2 次，收益有限，需实测；
- 如果 axis 常在末维（`repeat_interleave` 沿最后一维很常见），方案 B 的性价比通常最好；
- 所有方案都不改变内存访问模式；GM 带宽受限时收益会被掩盖。

选择建议：

| 约束/目标 | 推荐 |
|---|---|
| 先验证、代码体积敏感 | A 或 D |
| axis 大概率在末维 | B |
| 不可合并的 rank 4 视图占主导 | C |
| 不确定 | 先 A，A/B 对比后再决定是否上 C |

### 3.7 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| VF 实例膨胀 | 编译时间、二进制体积、icache | 先 A/D；测体积；必要时只特化 1~3 |
| `kAxis` 越界 | 编译错误/未定义 | `static_assert(kAxis < kRank)`；tiling 保证 axis 合法 |
| 分发遗漏 rank/axis | 走错 VF 或 default 空实现 | 覆盖全部 10 组合的 UT；default 兜底 |
| 模板参数顺序/类型 | `asc_vf_call` 编译失败 | 先做小规模编译验证；保持 `kRank/kAxis` 为 `uint32_t` |
| 运行时 switch 开销 | 每核一次 | 可忽略；不在热循环内 |
| 代码可读性 | 维护成本 | `LaunchCopy` 封装 + 注释 + 单测 |

### 3.8 测试计划

- 所有 `(rank, axis)` 组合各一例，覆盖 scalar/tensor、int32/int64、GM/UB；
- 与方案一合并后的 rank 分布联合测试；
- 编译验证：CCE ascend950/350 构建；记录编译时间、二进制体积；
- 反汇编/指令计数：对比 rank 4 axis 2 的每元素指令数；
- 性能 A/B：见第 5 节。

---

## 4. 方案组合与实施计划

### 4.1 组合关系

```text
轴合并（tiling）           rank/axis 模板（kernel）
   │                              │
   ├─ 减少 rank                   ├─ 展开剩余循环
   ├─ 减少 UintDiv 次数           ├─ 消除剩余判断
   └─ kernel 不改                 └─ 只改主拷贝 VF
```

两者互不冲突：

- 轴合并只改变 TilingData 中的 `rank/axis/outStrides/xStrides`；
- 模板只改变 VF 的编译期参数；
- 合并后的 rank/axis 直接作为模板分发依据。

| 组合 | 改动量 | 预期收益 | 风险 | 建议 |
|---|---|---|---|---|
| baseline | — | — | — | 保留为对照 |
| 仅轴合并 | tiling only，kernel 零改动 | 中~高（除法次数减少） | 中（合并正确性） | **优先实施** |
| 合并 + 方案 A/D | tiling + VF 模板 | 中（循环/部分判断） | 中（代码体积） | 第二步 |
| 合并 + 方案 B/C | tiling + VF 模板 | 中~高（判断全消） | 中~高（体积/编译时间） | 按 profiling 决定 |

### 4.2 实施阶段

| 阶段 | 内容 | 代码范围 | 风险 | 验收 |
|---|---|---|---|---|
| 0 | 基线测量 + 测试框架 | 无/测试 | 低 | 记录基线 kernel 时间、二进制体积、编译时间 |
| 1 | 连续轴合并 | `repeat_interleave_tiling_simt.{h,cpp}` | 中 | tiling UT + 功能 fuzz + 无回归 |
| 2 | rank 模板（A 或 D） | `repeat_interleave_simt.h` | 中 | 全 rank 组合正确；体积/编译可接受；有收益 |
| 3 | axis 模板（B 或 C） | `repeat_interleave_simt.h` | 中 | 目标场景有额外收益；无显著回归 |
| 4 | （可选）合并后连续尾块 MTE 行拷贝 | kernel 重构 | 高 | 单独设计评审 |

**阶段 1 实现记录**：

- 实现位置：`repeat_interleave_tiling_simt.{h,cpp}` 的 `BuildMergedView()` / `UseOriginalView()`；
- 保存原始 `repeatAxisSize_` / `totalRepeatSum_`，`GetWorkspaceSize` / `PostTiling` / `Dump` 已改用保存值；
- 合并后的 `rank/axis/xStrides/outStrides` 写入原有 TilingData 字段，kernel 未改动；
- 新增 tiling UT 8 例：axis 首/中/尾、size-1 维、删除后合并、不可合并、tensor repeats；
- 验证结果：ophost UT 37/37 通过；opkernel ascend950 构建 SUCCESS。

**阶段 2 实现记录（rank 实例化）**：

- 选择方案 A：`RepeatInterleaveSimtCopy` 增加 `uint32_t kRank` 模板参数，去掉运行时 `rank` 入参；
- `k+1<kRank` 循环边界变为编译期常量，并加 `#pragma unroll`；`rank-1` 相关末维判断也变为编译期；
- `axis` 仍保持运行时参数（本阶段不消除 `k == axis` 判断）；
- `CopyScalar` / `CopyTable` 通过 `DispatchCopy<kScalarRepeat>` 的 `switch(rank_)` 分发到 rank 1~4 的 VF 实例，switch 每核每 kernel 只执行一次；
- 只模板化 VF，`SimtImpl` 及 `Init/Process/ScanPrefixUb/ExpandSrcRowTab` 保持运行时 rank，避免类实例膨胀；
- 验证结果：opkernel ascend950 构建 SUCCESS；tiling UT 37/37 不受影响。

**阶段 1 → 2 的决策依据**：在 Phase 1 实现后，用 Dump 日志/benchmark 统计目标场景的 `mergedRank/axis` 分布：

- 如果合并后大多是 rank 1~2，方案 A/D 的收益有限，优先看是否需要 axis 判断消除（B/C）；
- 如果不可合并的 rank 4 视图占主导，方案 C 的收益最大，但需先确认代码体积可接受；
- 如果 axis 大多数在末维，方案 B 的性价比最高。

### 4.3 改动清单

| 文件 | 改动 |
|---|---|
| `op_host/arch35/repeat_interleave_tiling_simt.h` | 新增 `SimtMergedView`、`simtRank_/simtAxis_/simtXStrides_/simtOutStrides_`、`repeatAxisSize_/totalRepeatSum_`、`BuildSimtMergedView` 声明 |
| `op_host/arch35/repeat_interleave_tiling_simt.cpp` | 实现合并 helper；调整 `DoOpTiling` 顺序；`CalcOutStrides` 改为基于合并结果；`GetWorkspaceSize`/`PostTiling`/`DumpSimtTilingInfo` 改用保存的 M/R 与合并后的 rank/axis/strides |
| `op_kernel/arch35/repeat_interleave_simt.h` | VF 增加 `kRank/kAxis` 模板参数；新增 `SourceRow`、`LaunchCopy`、`DispatchCopy`；`CopyScalar`/`CopyTable` 改为分发调用；`Init` 保持运行时加载 |
| `op_host/.../tests` | 新增 tiling UT（合并结果、M/R、key 不变） |
| `tests/...` | 新增视图功能对拍/ST；覆盖 rank/axis 全组合 |
| `docs/` | 本设计文档 + benchmark 结果记录 |

**不需要改**：aclnn 接口、TilingData 结构体、tiling key 301~304、apt 分派、`CumSumExclusive`、`ScanPrefixUb`、workspace 布局。

### 4.4 验收标准（建议）

- 功能：所有现有 UT/ST 通过；新增视图用例与 PyTorch 对拍通过；
- 性能：目标 shape 上 kernel 时间有可测量提升（具体阈值待定，例如 ≥5%），其他场景无 >5% 回退；
- 体积：二进制体积/编译时间增长在团队可接受范围内（阈值待定）；
- 可维护性：合并 helper 有单测；模板分发有全组合测试；日志可定位原始/合并后表示。

### 4.5 回退策略

- 轴合并：helper 返回 false 或增加编译期开关时回退原始 rank/axis；不改变功能；
- 模板：保留运行时 VF 作为 default/fallback；若体积或性能不达标，删除模板分支即可；
- tiling key 不变，回退不影响二进制兼容。

---

## 5. Benchmark 方案

### 5.1 代表性 shape

| 编号 | viewShape | strides | axis | 预期合并 | 关注点 |
|---|---|---|---|---|---|
| B1 | (2,3,4,5) | (60,20,5,1) | 3 | rank 2 | 最大除法削减 |
| B2 | (2,3,4,5) | (60,20,5,1) | 1 | rank 3 | 中间轴 |
| B3 | (2,3,4,5) | (100,20,5,1) | 2 | rank 4 | 不可合并，模板收益 |
| B4 | (1,3,1,4) | 任意合法 | 1 | rank 2 | size-1 删除 |
| B5 | (N,) | (1,) | 0 | rank 1 | 无除法基线 |
| B6 | (A,B) | (s,1)/(1,s) | 0/1 | rank 2 | 2D |
| B7 | 小 repeats / 大 repeats | — | — | — | UB/GM 路由 |
| B8 | int32/int64 | — | — | — | 宽度差异 |

每种 shape 覆盖：

- dtype：int8、bool、float16、float32；
- repeats：scalar、tensor（含 0）；
- `totalOutSize`：小（L2 命中）、中、大（GM 带宽受限）；
- 视图来源：transpose/permute、slice、as_strided、size-1 维。

### 5.2 指标

- kernel 时间（msprof/TTK 或现有 ST 计时）；
- 有效带宽（读写字节数 / 时间）；
- 每元素指令数（反汇编/CCE dump）；
- 编译时间、二进制体积；
- 正确性：逐元素对拍。

### 5.3 A/B 方法

```text
baseline（当前 HEAD）
  vs
merge-only
  vs
merge + template A/D
  vs
merge + template B/C
```

- 同一输入 buffer、同一 warmup/重复次数；
- 取中位数，记录方差；
- 分别看“合并命中/未命中”两组，避免平均值掩盖；
- 若设备不可用，至少完成 CCE 构建、指令计数和 tiling UT；性能结论标记为“待真机验证”。

---

## 6. 开放问题

1. 轴合并是否只覆盖 aclnn 门控域（正 stride）？建议是；零/负 stride 视图保持原始 rank。
2. rank 模板先做 A/D 还是直接 B/C？取决于代码体积预算和 profiling；建议先 A/D。
3. 可接受的二进制体积/编译时间增长阈值是多少？
4. 是否有目标网络/shape 或现网性能数据？这决定合并和模板的优先级。
5. 是否需要同步改造 GE 图模式直接传入的视图（rank>4、零/负 stride）？当前仅 aclnn 路径保证物化。

---

## 7. 附录

### 7.1 合并示例

原始：

```text
viewShape = (2, 3, 4, 5)
xStrides  = (60, 20, 5, 1)
axis      = 3
R         = 8
```

合并：

```text
dim0: 2, stride 60
dim1: 3, stride 20   60 == 20 * 3 → merge dim0/dim1
dim2: 4, stride 5    20 == 5 * 4  → merge (0,1)/dim2
dim3: 5, stride 1    axis，保持独立

merged:
  rank  = 2
  axis  = 1
  dims  = (24, 5)
  xStrides = (5, 1)
  outDims  = (24, 8)
  outStrides = (8, 1)
```

原坐标 `(c0,c1,c2,c3)` → 合并坐标 `(c0*3*4 + c1*4 + c2, c3)`；源偏移 `(c0*60 + c1*20 + c2*5) = merged0 * 5`，与合并后点积一致。

### 7.2 源码索引

| 功能 | 位置 |
|---|---|
| 视图采集 | `op_host/arch35/repeat_interleave_tiling_base.cpp:131` |
| DoOpTiling | `op_host/arch35/repeat_interleave_tiling_simt.cpp:230` |
| CalcOutStrides | `op_host/arch35/repeat_interleave_tiling_simt.cpp:91` |
| CalcUseInt64 | `op_host/arch35/repeat_interleave_tiling_simt.cpp:104` |
| GetWorkspaceSize | `op_host/arch35/repeat_interleave_tiling_simt.cpp:52` |
| PostTiling | `op_host/arch35/repeat_interleave_tiling_simt.cpp:301` |
| TilingData 结构 | `op_host/arch35/repeat_interleave_tiling_simt.h:30` |
| 主拷贝 VF | `op_kernel/arch35/repeat_interleave_simt.h:97` |
| LaunchCopy | `op_kernel/arch35/repeat_interleave_simt.h:330` |
| DispatchCopy | `op_kernel/arch35/repeat_interleave_simt.h:341` |
| SimtImpl Init | `op_kernel/arch35/repeat_interleave_simt.h:183` |
| CopyScalar / CopyTable | `op_kernel/arch35/repeat_interleave_simt.h:362`、`:388` |
| Process | `op_kernel/arch35/repeat_interleave_simt.h:402` |

### 7.3 术语表

| 术语 | 含义 |
|---|---|
| 合并 rank / mergedRank | 连续轴合并后的内部 rank |
| 合并 axis / mergedAxis | 合并后 repeat 轴下标 |
| `M` / `R` | 原始 repeat 轴源行数 / 输出行数，合并前后不变 |
| `xSpan` | 视图在 storage 中的地址跨度上界，合并前后不变 |
| VF | SIMT vector function，主拷贝逐元素函数 |
| `kRank` / `kAxis` | 编译期 rank / axis 模板参数 |
| 方案 A/B/C/D | 第 3.2 节的四种模板化粒度 |
