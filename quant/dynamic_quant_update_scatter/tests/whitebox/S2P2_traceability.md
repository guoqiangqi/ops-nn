# 参数推导可追溯性报告：dynamic_quant_update_scatter (ASCEND950, npu_arch=DAV_3510)

## Group: regbase

RegBase 单模式，含两条路径：T1K1（无 smooth_scales）、T1K2（含 smooth_scales）。二者 tiling
逻辑完全一致（tilingKey 恒为 0），仅可选输入 smooth_scales 的存在性不同 —— 该存在性同时改变
kernel 模板实参（`DynamicQuantUpdateScatterRegbase<..., false/true>`）与 tiling 的 UB 每元素开销
（`ubBytesPerElement`），故必须分路径推导。

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `compileInfo->isRegbase == true` | `dynamic_quant_update_scatter_tiling.cpp:758,789` | 目标 Ascend950 `IsRegbaseSocVersion` 返回 true，进入 RegBase(arch35) 分支；A2 cache tiling 分支不可达 |
| `SetTilingKey(TILING_KEY_REGBASE=0)` | `dynamic_quant_update_scatter_tiling_arch35.cpp:354` | 无条件赋值，tilingKey 恒为 0，无 shape 相关分支 |
| `hasSmoothScales == false` (T1K1) / `== true` (T1K2) | `tiling_arch35.cpp:202-208`；kernel `dynamic_quant_update_scatter.cpp:35 / :39` | 可选输入 smooth_scales 的 absent/present，由路径区分，非 tiling key 分支 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `tilingKey == 0` | arch35.cpp:354 `SetTilingKey(TILING_KEY_REGBASE)`：常量赋值，计算链不经过任何 input_variable | 恒真（无需回溯到 param） | 无（tilingKey 为常量，不产生 param 约束） |
| `hasSmoothScales` | arch35.cpp:203-207 `GetOptionalInputShape(4) != nullptr → hasSmoothScales = true` | `hasSmoothScales == 0`（T1K1，不下发 smooth_scales）/ `== 1`（T1K2，下发 `[originalLastDim]`） | per_dtype.int8.dims.hasSmoothScales（退化取值）；constraint_note（退化原因） |
| `rank`, `axis` (C2/C3/C20) | arch35.cpp:158 `axis = *axisPtr < 0 ? rank + *axisPtr : *axisPtr`；arch35.cpp:104,159 `rank < 3 \|\| axis <= 0 \|\| axis >= rank-1 → 失败` | `rank ∈ {3,4,5}` 且 `0 < axis < rank-1`；`axisAttrNegative` 选择下发 `axis` 或 `axis-rank`，二者归一化后等价 | per_dtype.int8.dims.shape_layout（rank/axis 合法组合枚举）、dims.axisAttrNegative（取值列表）；constraint_note（约束文字） |
| `var4d.head` (arch35.cpp:116-120) | `merged.head = prod(shape[1 .. axis-1])`，共 `axis-1` 个维度槽 | `axis == 1 → var4dHead == 1`；`axis > 1 → var4dHead` 可由 `axis-1` 个维度分解 | per_dtype.int8.dims.shape_layout（互斥组合枚举）；constraint_note（约束文字） |
| `var4d.tail` (arch35.cpp:121-125) | `merged.tail = prod(shape[axis+1 .. rank-1])` = `originalLastDim * prod(shape[axis+1 .. rank-2])` | `var4dTail = originalLastDim * quantReptNum`，其中 `quantReptNum` 由 `rank-2-axis` 个维度槽分解；`axis == rank-2 → quantReptNum == 1` | per_dtype.int8.dims.shape_layout（互斥组合枚举）；constraint_note（约束文字） |
| `var4d.tail % BYTES_PER_BLOCK(32) != 0` (arch35.cpp:278) | 代入上式 `var4dTail = originalLastDim * quantReptNum` | `(originalLastDim * quantReptNum) % 32 == 0` | per_dtype.int8.dims.shape_layout（枚举时逐条满足）；constraint_note（约束文字） |
| `updates4d.tail % originalLastDim != 0` (arch35.cpp:275) | `originalLastDim = updates.dim(-1)`；`updates4d.tail = prod(updates.shape[axis+1 .. rank-1])`，末维即 originalLastDim → 整除恒成立 | 恒真（tail 按定义含 originalLastDim 因子） | constraint_note（约束文字，无需 param 约束） |
| `updates4d.head != var4d.head \|\| updates4d.tail != var4d.tail` (arch35.cpp:269) | C12（arch35.cpp:252-259）已强制 `dim != axis && dim >= 1` 上 updates 与 var 逐维相等 → merge 后 head/tail 必然相等 | 恒真（updates 的 head/tail 不是自由维度，由 var 侧同名参数派生） | constraint_note（约束文字，无需 param 约束） |
| `updates4d.batch != indicesShape.GetDim(0) \|\| updates4d.batch > var4d.batch` (arch35.cpp:265-266) | arch35.cpp:108 `merged.batch = shape.GetDim(0)` → var4d.batch = var.dim0、updates4d.batch = updates.dim0；indices 首维须等于 updates4d.batch | `indices.dim0 == updates4dBatch` 且 `updates4dBatch <= var4dBatch` | per_dtype.int8.dims.batch_layout（互斥组合枚举）；constraint_note（约束文字） |
| `updates4d.axis > var4d.axis` (arch35.cpp:272) | arch35.cpp:110 `merged.axis = shape.GetDim(axis)` → var4d.axis = var.dim[axis]、updates4d.axis = updates.dim[axis] | `updates4dAxis <= var4dAxis` | per_dtype.int8.dims.axis_layout（互斥组合枚举）；constraint_note（约束文字） |
| `varScaleElements != varElements / originalLastDim` (arch35.cpp:281-282) | C10/C11（arch35.cpp:243-250）强制 var_scale 前 rank-1 维与 var 一致、末维=1 → `varScaleElements = varElements / var.dim(-1) = varElements / originalLastDim` | 恒真（var_scale 布局自动满足） | constraint_note（约束文字，无需 param 约束） |
| `smoothScalesElements != originalLastDim` (arch35.cpp:286-287, 仅 T1K2) | smooth_scales 按 `[originalLastDim]` rank-1 构造 | `smooth_scales.elements == originalLastDim`（T1K2 布局自动满足） | constraint_note（约束文字，无需 param 约束） |
| `totalSegments % quantReptNum != 0` (arch35.cpp:297-301) | `quantReptNum = updates4d.tail / originalLastDim`；`totalSegments = updatesElements / originalLastDim = updates4dBatch·var4dHead·updates4dAxis·updates4dTail / originalLastDim` → `totalSegments / quantReptNum = updates4dBatch·var4dHead·updates4dAxis`，恒为整数 | 恒真 | constraint_note（不产生额外 param 约束） |
| `tileElements == 0` 回退分支 (arch35.cpp:312-314) | `tileElements = (ubSize - 16384) / ubBytesPerElement / 64 * 64`；ubSize=248KB=253952 → 可用 237568 字节，ubBytesPerElement 最大为 5（fp16/bf16 + int8 + smooth） → tileElements >= 47488 > 0 | 恒不满足 → **该回退分支在本平台为死代码** | constraint_note（不产生 param 约束；记为不可覆盖分支） |
| `innerLoopTimes > 1` (arch35.cpp:347) | `tileElements = min(CeilAlign(min(avail/ubBytesPerElement, originalLastDim), 64), ...)`；仅当 `originalLastDim > (237568/ubBytesPerElement)/64*64` 时 tileElements < originalLastDim → 阈值：T1K1（无 smooth，ubBytesPerElement=3）为 79168；T1K2（有 smooth，=5）为 47488 | `originalLastDim > 79168`（T1K1）/ `> 47488`（T1K2） | per_dtype.int8 第 3/4 条 entry 的 dims.shape_layout（originalLastDim=79232 / 47552 代表例）；constraint_note（预算说明） |

### 复合维度映射

本 group 的耦合维度全部采用**互斥耦合**（显式枚举合法组合），未使用确定性/约束耦合的
`compound_dims` base/derived 形式 —— 原因：`pick_dims.py` 的 `resolve_compound()` 要求 `base`
字段，无法解析互斥枚举格式；而互斥枚举经 `resolve_dim()` 的 `values` 分支透传后，与
`resolve_compound()` 产出的结构完全一致（均为 list-of-dict，由 `gen_cases` 的
`extract_entry_dims()` 展平进 case）。故互斥耦合组记录在 `dims` 下。

| path | 复合维度名 | 耦合类型 | 子维度 | 耦合关系 | 基准维 |
|------|-----------|---------|--------|---------|--------|
| `T1K1` / `T1K2` | `shape_layout` | 互斥 | `rank`, `axis`, `var4dHead`, `quantReptNum`, `originalLastDim` | `rank>=3 且 0<axis<rank-1`；`axis==1 → var4dHead==1`；`axis==rank-2 → quantReptNum==1`；`(originalLastDim*quantReptNum) % 32 == 0` | 无（枚举，共 14 组；大 originalLastDim 代表例各 1 组） |
| `T1K1` / `T1K2` | `batch_layout` | 互斥 | `indicesRank`, `updates4dBatch`, `var4dBatch` | `updates4dBatch <= var4dBatch`；`indicesRank==2 → updates4dBatch==1`；`indices.dim0 == updates4dBatch` | 无（枚举，共 10 组） |
| `T1K1` / `T1K2` | `axis_layout` | 互斥 | `var4dAxis`, `updates4dAxis` | `updates4dAxis <= var4dAxis` | 无（枚举，共 10 组） |

三个互斥组之间相互独立（任一组的合法组合与其余组的任意组合并集仍合法），故 `gen_cases` 的
`compress_per_dtype()` 独立采样不会产出非法用例。两条路径的耦合关系相同（tiling 逻辑一致）。

### constraint_note 校验

constraint_note 中出现的所有数值/条件均可在上表「写入位置 = constraint_note」的行中找到对应，
无中间变量残留：

- `hasSmoothScales 在 T1K1 恒为 0 / T1K2 恒为 1` ← hasSmoothScales 回溯（arch35.cpp:202-208）
- `rank>=3 且 0<axis<rank-1` ← rank/axis 回溯（arch35.cpp:104,159）
- `axis==1 时 var4dHead 恒为 1` ← var4d.head 回溯（arch35.cpp:116-120）
- `axis==rank-2 时 quantReptNum 恒为 1` ← var4d.tail 回溯（arch35.cpp:121-125）
- `var4dTail = originalLastDim * quantReptNum 必须 %32==0` ← var4d.tail % 32 回溯（arch35.cpp:278）
- `updates4dBatch <= var4dBatch`、`indices 首维恒等于 updates4dBatch` ← updates4d.batch 回溯（arch35.cpp:265-266）
- `updates4dAxis <= var4dAxis` ← updates4d.axis 回溯（arch35.cpp:272）
- `indicesRank==2 时强制 updates4dBatch==1` ← S2P1_operator_model.json indices 的「重复索引·语义」设计约束（非 tiling 约束，为保证 golden 可确定比对而收紧）
- `indices 值域` ← S2P1_operator_model.json indices 的「控制量·值域」（kernel regbase.h:97-118 `GetOutputOffset` 无越界检查）
- `axisAttrNegative` ← 负 axis 归一化回溯（arch35.cpp:158）
- `reduce∈{update,none,空串}` ← 源码 attr 约束 C1（arch35.cpp:152），无内部变量
- `var_scale_dtype 恒为 float32`、`var_dtype 恒为 int8` ← 源码 dtype 组合约束 C7（arch35.cpp:220-222），无内部变量
- `元素数预算` 中的 `64 * 2048 * 256 = 33,554,432`、`min = 32`、`varElements <= 158,464` ← 由 shape_layout / batch_layout / axis_layout 三表的 hi 值直接计算（Step 4 跨层级元素数校验），无内部变量

### 覆盖缺口与预算说明

| 项 | 结论 |
|----|------|
| `tileElements == 0` 回退分支（arch35.cpp:312-314） | **本平台死代码**，UB=248KB 下 tileElements >= 47488，恒不为 0。无法用任何合法 shape 触发，不生成用例 |
| `innerLoopTimes > 1` 多轮内层循环（arch35.cpp:347） | 仅当 `originalLastDim > 79168`（T1K1）/ `> 47488`（T1K2）时可达。按下发方预算约束「只保留 1-2 条代表例」，各保留 1 条 entry（originalLastDim=79232 / 47552），并将 `var4dBatch/var4dHead/quantReptNum` 钉为 1、`var4dAxis` 钉为 2、`indices_dtype` 钉为 int32、`axisAttrNegative` 钉为 0、`reduce` 钉为 update，仅保留 `updates_dtype`（fp16/bf16）两个取值 → **每条 path 恰好 2 条代表例，合计 4 条**。varElements <= 158,464（约 155KB），远低于 2^31 上限，单条上板耗时可忽略 |
| A2 cache tiling 分支（tiling.cpp:763-776） | `isRegbase==true` 时不可达，且对应 A2 kernel 已由 S2P0_source_scope.md 排除，不枚举 |
| 输出元素数 > 2^31 的超大用例 | 已排除：常规 entry 的 varElements 上界为 33,554,432 ≈ 2^25 |
