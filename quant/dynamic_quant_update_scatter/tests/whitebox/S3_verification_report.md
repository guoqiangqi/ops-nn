---
op_name: dynamic_quant_update_scatter
platform: DAV_3510 (ASCEND950)
status: fail
checks_total: 5
checks_pass: 2
checks_fail: 1
checks_warn: 2
---

# 交叉验证报告：dynamic_quant_update_scatter

## 总览

| 项目 | 值 |
|------|---|
| 算子 | dynamic_quant_update_scatter |
| 平台 | ASCEND950 (npu_arch=DAV_3510, soc_version=ASCEND950) |
| 全局状态 | **fail** |
| 检查项总数 | 5 |
| pass 项数 | 2 |
| fail 项数 | 1 |
| warn 项数 | 2 |

## 检查结果

| ID | 检查名 | 状态 | 验证通过率 |
|----|--------|:----:|:----------:|
| A1 | source_reference_validity | ⚠️ pass_with_warnings | 55/55 |
| B1 | interface_factual_check | ⚠️ pass_with_warnings | 13/13 |
| D1 | traceability_factual_check | ✅ pass | 18/18 |
| D2 | schema_compliance | ❌ fail | — |
| D3 | gen_cases_script_semantic | ✅ pass | — |

## 各项详情

### A1: source_reference_validity — ⚠️ pass_with_warnings

**验证通过率**：55/55（1 项 variables warn）

| 子项 | 状态 | v/t | 说明 |
|------|------|-----|------|
| A1.1 | pass | 6/6 | tiling 4/4；kernel 2/2 |
| A1.2 | pass | 9/9 | boundary_check warn: 0 |
| A1.3 | pass | 2/2（12/12 指令） | |
| A1.4 | warn | 38/38 | variables warn: 1 |

**A1.1 source 行号（6/6）**：两条 path 的 source 为三段式（`tiling.cpp:758 → tiling_arch35.cpp:354 → kernel:L_k`），tiling 侧两个位置均逐一核实：

- `dynamic_quant_update_scatter_tiling.cpp:758` = `if (compileInfo != nullptr && compileInfo->isRegbase) {` — 分支逻辑，pass
- `dynamic_quant_update_scatter_tiling_arch35.cpp:354` = `context->SetTilingKey(TILING_KEY_REGBASE);` — set_tilingKey，pass
- kernel 侧：`S2P0_file_manifest.json` 声明 kernel `pattern=C`、`total_key_count=0`，`op_kernel/arch35/dynamic_quant_update_scatter.cpp` 中不存在任何 `TILING_KEY_IS(...)` 宏。A1.1 kernel 侧规则以 `TILING_KEY_IS` 块为边界前提，pattern=C 下无该结构；实际核对为：T1K1 声称 kernel:35-38 → L35 `if (smoothScales == nullptr) {`、L36-38 为模板实例化 + Init + Process；T1K2 声称 kernel:39-42 → L39 `} else {`、L40-42 为模板实例化 + Init + Process。两条 range 均落在 kernel 入口函数 `dynamic_quant_update_scatter`（L23-44）的 dispatch 区间内，pass。

**A1.2 conditions（9/9，boundary_check warn: 0）**：

- T1K1（3 条）：`compileInfo->isRegbase == true` → tiling.cpp:758 ✓；`inputs.hasSmoothScales == false` → arch35.cpp:74 字段定义 + L203-207 赋值 ✓；`smoothScales == nullptr` → kernel:35 ✓
- T1K2（6 条）：`isRegbase == true` ✓；`hasSmoothScales == true` → arch35.cpp:207 ✓；`smoothScales != nullptr` → kernel:39 else 分支 ✓；`smoothScalesShape.GetDimNum() == 1` → arch35.cpp:286 `!= 1`（取反后一致）✓；`smoothScalesElements == originalLastDim` → arch35.cpp:287 `!=`（取反后一致）✓；`smoothDesc->GetDataType() == updatesDtype` → arch35.cpp:230 `!=`（取反后一致）✓
- 无 `boundary_check` 类型 condition。

**A1.3 key_instructions（2/2 path，12/12 指令）**：

- T1K1 声称 `DynamicQuantUpdateScatterRegbase<DTYPE_INDICES, DTYPE_UPDATES, false>` → kernel:36 完全一致（类名、3 个模板参数、固定参数位 `false`）
- T1K2 声称 `DynamicQuantUpdateScatterRegbase<DTYPE_INDICES, DTYPE_UPDATES, true>` → kernel:40 完全一致
- 其余指令 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`(L28)、`REGISTER_TILING_DEFAULT(DynamicQuantUpdateScatterRegbaseTilingData)`(L29)、`GET_TILING_DATA_WITH_STRUCT(...)`(L34)、`op.Init(var, varScale, indices, updates, smoothScales, &tilingData)`(L37/L41)、`op.Process()`(L38/L42) 全部在入口函数内命中。

**A1.4 source_constraints（38/38，variables warn: 1）**：

C1-C38 的 `source_location` 文件映射全部成功（C1/C2 → `manifest.tiling.file_list[0]`；C3-C36 → `file_list[2]`；C37/C38 → `manifest.kernel.file_list[0]`），行号 ±3 内均有代码，`source_expr` 全部字面匹配。抽验命名常量取值：`UB_RESERVED_BYTES = 16 * 1024`(arch35.cpp:45)、`BYTES_PER_BLOCK = 32`(L43)、`VECTOR_LENGTH_FP32 = 64`(L44)、`WORKSPACE_BYTES = 32 * 1024 * 1024`(L46)、`TILING_KEY_REGBASE = 0`(L47)，均与 C3/C24/C32/C35/C36 的 semantics 声称一致。

variables warn 1 项：见 W1。

---

### B1: interface_factual_check — ⚠️ pass_with_warnings

**验证通过率**：13/13（1 项 warn）

| 子项 | 状态 | v/t | 说明 |
|------|------|-----|------|
| B1.1 | pass | 5/5 | |
| B1.2 | pass | 2/2 | sync_with warn: 0 |
| B1.3 | pass | 2/2 | aclnn 独有 warn: 0 |
| B1.4 | pass | 2/2 | |
| B1.5 | pass | 2/2 | |
| B1.6 | warn | — | operator_model 无 aiconfig 字段 |
| B1.7 | pass | — | |

**B1.1 inputs（5/5）**：`_def.cpp` 全部为直接列表形式，去重后集合比对：

| input | _def.cpp DataType | operator_model | 结论 |
|-------|------------------|---------------|:----:|
| var (L22-24) | {INT8×4} | ["int8"] | ✓ |
| var_scale (L27-29) | {DT_FLOAT×4} | ["float32"] | ✓ |
| indices (L32-34) | {INT32, INT32, INT64, INT64} | ["int32","int64"] | ✓ |
| updates (L37-39) | {FLOAT16, BF16, FLOAT16, BF16} | ["float16","bfloat16"] | ✓ |
| smooth_scales (L42-44) | {FLOAT16, BF16, FLOAT16, BF16} | {sync_with:"updates"} | ✓ |

注册名 5/5 一致。smooth_scales 的 dtype 列表与 updates 逐列相同，且 `tiling_arch35.cpp:230` 强制 `smoothDesc->GetDataType() == updatesDtype`，`sync_with:"updates"` 与源码一致。`GetKirinCoreConfig()`(L90-135) 中的 kirinx90/kirin9030 专属 dtype 覆写不适用于 ascend950 config，未计入。

**B1.2 outputs（2/2，sync_with warn: 0）**：

- `var`：`_def.cpp:47` `Output("var")` 存在；`_infershape.cpp:63-64` `input_var_dtype = context->GetInputDataType(0); context->SetOutputDataType(0, input_var_dtype);`，input 0 即 var，无附加约束 → pass
- `var_scale`：`{fixed:"float32"}` → `_infershape.cpp:65` `context->SetOutputDataType(1, ge::DT_FLOAT);`，无条件分支 → pass

**B1.3 attributes（2/2，aclnn 独有 warn: 0）**：

- `reduce`：`_def.cpp:57` `this->Attr("reduce").AttrType(REQUIRED).String();` → model `type: "string"`、`default: null`（REQUIRED 无默认值）→ pass
- `axis`：`_def.cpp:58` `this->Attr("axis").AttrType(OPTIONAL).Int(0);` → model `type: "int"`、`default: 0` → pass
- operator_model 无多出属性。

**B1.4 dtype 约束验证（2/2）**：Step A Grep `_def.cpp` 的 `OP_CHECK_DTYPE_NOT_SUPPORT` / `OP_CHECK_DTYPE_NOT_MATCH` → 0 命中。Step B Read `_infershape.cpp` 的 `DynamicQuantUpdateScatterInferDataType`(L57-68)：无 `OP_CHECK_IF(... == ge::DT_*)` 枚举集、无 `{ge::DT_*, ...}` 数组，仅 `SetOutputDataType` 两处命中 → 提取到 output0 = input0 dtype（int8）、output1 = `DT_FLOAT`（float32），与 operator_model outputs 的 `sync_with:"var"` / `fixed:"float32"` 一致 → pass。

**B1.5 outputs.shape（2/2）**：两个 output 的 `rule` 均为 `same_as_input`。

- `var`：`shape.source` = infershape:36-41 → L40 `*varOutputShape = *varShape;`，`shape.input` = "var" 对应 `GetInputShape(0)`(L26)，无 `SetDim` 覆写（Grep `SetDim` 在 `_infershape.cpp` 中 0 命中）→ pass
- `var_scale`：source = infershape:43-48 → L47 `*varScaleOutputShape = *varScaleShape;`，`shape.input` = "var_scale" 对应 `GetInputShape(1)`(L28) → pass
- 调查发现：L36-38 / L43-45 存在 `Ops::Base::IsUnknownRank` 分支调用 `SetUnknownRank`，非 `SetDim` 覆写。

**B1.6 platform（warn）**：`_def.cpp` AddConfig 平台列表 = ascend910b(L67)、ascend910_93(L68)、kirinx90(L71)、kirin9030(L72)、ascend950(L86)。operator_model `platform` = "ASCEND950 (npu_arch=DAV_3510, ...)"，与 `AddConfig("ascend950", aicore_config950)` 对应，非完全不匹配。operator_model 无 `aiconfig` 字段 → warn（见 W2）。ascend950 config 的 capability flags 实测为：DynamicCompileStaticFlag(true)、DynamicFormatFlag(**false**)、DynamicRankSupportFlag(true)、DynamicShapeSupportFlag(true)、NeedCheckSupportFlag(false)、PrecisionReduceFlag(true)。

**B1.7 结构完整性（pass）**：

- `inputs[*].rank`：5/5 均有 rank 字段（var `{min:3,max:8}`、var_scale `{sync_with:"var"}`、indices `{min:1,max:2}`、updates `{sync_with:"var"}`、smooth_scales `{min:1,max:1}`）。`_infershape.cpp` 中 `GetDimNum()` 0 命中，无可比对值 → 不比对。
- `inputs[*].shape.constraints`：`_infershape.cpp` 中无 shape 相关 `OP_CHECK_IF`（仅 `OP_CHECK_NULL_WITH_CONTEXT`），无可核对项；各条 constraint 引用的 `tiling_arch35.cpp` 行号已在 A1.4 中逐条查证一致。
- `torch_npu_api_exposure`：字段存在，值为 `null` → pass。

---

### D1: traceability_factual_check — ✅ pass

**验证通过率**：18/18（触发条件表 3 行 + 内部变量推导表 15 行）

**D1.1 触发条件表（3/3）**：

| 条件 | 声称位置 | 源码核实 |
|------|---------|---------|
| `compileInfo->isRegbase == true` | tiling.cpp:758,789 | L758 `if (compileInfo != nullptr && compileInfo->isRegbase) {`；L789 `compileInfoPtr->isRegbase = Ops::NN::OpTiling::IsRegbaseSocVersion(context);` ✓ |
| `SetTilingKey(TILING_KEY_REGBASE=0)` | arch35.cpp:354 | L354 `context->SetTilingKey(TILING_KEY_REGBASE);`，L47 `constexpr uint64_t TILING_KEY_REGBASE = 0;` ✓ |
| `hasSmoothScales == false/true` | arch35.cpp:202-208；kernel:35/:39 | L202 `GetOptionalInputShape(INDEX_SMOOTH_SCALES)`、L203 `if (smoothShape != nullptr)`、L207 `inputs.hasSmoothScales = true;`；kernel L35 `if`/L39 `else` ✓ |

**D1.2 内部变量推导表（15/15）**：逐行核实计算链首个源码引用，最大行号偏移 **1 行**（第 2 行声称 arch35.cpp:203-207，`GetOptionalInputShape` 实际位于 L202），≤5 行阈值内 → pass。其余 14 行行号精确命中，抽验：

- `merged.head = prod(shape[1..axis-1])` → L116-119 `for (int64_t i = 1; i < axis; ++i) { SafeMul(merged.head, shape.GetDim(i), merged.head) }` ✓
- `merged.tail` → L121-125 `for (int64_t i = axis + 1; i < rank; ++i)` ✓
- `merged.batch = shape.GetDim(0)` → L108 ✓；`merged.axis = shape.GetDim(axis)` → L110 ✓
- `axis = *axisPtr < 0 ? rank + *axisPtr : *axisPtr` → L158 ✓
- `quantReptNum` / `totalSegments` → L297/L298 ✓；`innerLoopTimes = CeilDiv(originalLastDim, tileElements)` → L347 ✓
- tileElements 计算链 → L310 `(inputs.ubSize - UB_RESERVED_BYTES) / ubBytesPerElement` + L311 `tileElements / VECTOR_LENGTH_FP32 * VECTOR_LENGTH_FP32` ✓（该 `/64*64` 步骤在 traceability 计算链中出现，与源码一致）

**调查发现（不改变判定）**：traceability.md 内部变量推导表和「constraint_note 校验」节引用的约束编号与 `S2P1_path_list.json` 的 `source_constraints` 编号不对应 —— 例如 traceability 写 "`rank`, `axis` (C2/C3/C20)"，而 path_list 中 axis 归一化为 C5、axis 范围为 C6、MergeTo4D rank/axis 为 C19；traceability 写 "C12（arch35.cpp:252-259）"，path_list 中该位置为 C17；traceability 写 "C10/C11（arch35.cpp:243-250）"，path_list 中为 C15/C16；traceability 写 "C1（arch35.cpp:152）"，path_list 中为 C4；traceability 写 "C7（arch35.cpp:220-222）"，path_list 中为 C12。两份文件所引用的**行号全部正确**，差异仅在编号标签。D1 规则仅校验计算链行号与变量名，此项不在其判定范围内，故不改变 D1 = pass。

---

### D2: schema_compliance — ❌ fail

**顶层字段**：`platform`(string) ✓ · `platform_cores`(int, 72) ✓ · `tiling_keys`(int[], [0]) ✓ · `dtype_tensors`(array[object]，4 项均含 `tensor`+`param`) ✓ · `groups`(array) ✓

**Group 字段**：`id`("regbase") ✓ · `mode`(string) ✓ · `per_dtype`(dict) ✓ · `constraint_note`(string) ✓ · `group_dims` 省略（可选） ✓

**禁止字段**：`t` / `coverage` / `thresholds` / `anchor_dim` / `per_value` / `alignment` / `constraints`(JSON) / `low_configs` / `desc_rules` — 任意层级均 0 命中 ✓

**维度取值格式**：`hasSmoothScales` `[0]`/`[1]`、`var_scale_dtype` `["float32"]` 为 1 元素 flat 数组 ✓；`indices_dtype` / `updates_dtype` / `reduce` / `axisAttrNegative` 为 flat value 数组 ✓；`shape_layout` / `batch_layout` / `axis_layout` 为 list[dict]（multi-key）✓

**constraint_note 一致性**：引用数值均可在 traceability 表中找到对应，无 warn。抽验：`64 * 2048 * 256 = 33,554,432` 算术成立；`min = 1*1*32*1 = 32` 成立；`varElements <= 158,464` = 第 3 条 entry 的 `1 * 1 * 2 * 79232` = 158,464 成立；14 组 shape_layout 的 `(originalLastDim * quantReptNum) % 32 == 0` 逐条成立；10 组 batch_layout 的 `updates4dBatch <= var4dBatch` 与 `indicesRank==2 → updates4dBatch==1` 逐条成立；10 组 axis_layout 的 `updates4dAxis <= var4dAxis` 逐条成立。

**fail 项**：`per_dtype["int8"]` 数组长度不等于该 group 内 reachable path 数量 → 见 F1。

---

### D3: gen_cases_script_semantic — ✅ pass

**D3.1 语法 + JSON 加载 + `_a` 计算 + `_default_cap` 公式**：`python3 -m py_compile S2P2_gen_cases.py` 返回 0；`import random`(L19) + `random.seed(42)`(L27) 均存在于 Section 1 之前的顶层；`json.load`(L39) 从 `S2P2_param_def.json`(L35 `PARAM_DEF_PATH`) 加载；`DTYPE_PARAM = _param_def["dtype_tensors"][0]["param"]`(L41) → "var_dtype"；`_a` 由 L43-46 运行时遍历所有 group × 所有 dtype 的 entry 累加（本例 = 4，无硬编码）；`_default_cap = max(min(10, 100 // _a), 1)`(L48) 与规则公式逐字符一致 → pass

**D3.2 extract 函数正确性**：`extract_entry_dims`(L112-126) — `ENTRY_RESERVED = {"path", "key"}`(L58) 跳过保留字段；`isinstance(value[0], dict)` → `dim_dicts[field] = value` 直接使用(L122-123)；flat array → `[{field: v} for v in value]`(L124-125)。`extract_group_dims`(L129-135) — 读 `group.get("group_dims", {})`，list 字段 → `[{field: v} for v in value]` → pass

**D3.3 工具函数正确性**：`compress_per_dtype`(L61-80) — `while len(results) < cap` 循环生成 cap 个组合，`rng.choice(dim_dicts[name])` 每维度独立随机选值，`rng = random.Random(base_seed)` 由 `zlib.crc32(str(sorted(names)))` 固定，`seen` 集合去重，`max_iter = cap * 30` 使可选值不足 cap 时以实际为准。`compress_group_pool`(L83-101) — `len(dim_dicts) == 1` 直接返回；多维度按 `crc32(name)` 独立 seed shuffle + `min_len` 同位配对。`shuffled_pool`(L104-109) — `random.Random(seed)` 打乱 `base[:]` 副本并返回 `(p, 0)` → pass

**D3.4 生成循环完整性 + seed 唯一性**：L144 遍历 `_param_def["groups"]`；L148-154 `extract_group_dims` → `compress_group_pool`（无 group_dims 时 `pool_base = [{}]`，L151-152）→ `shuffled_pool`；L156-157 遍历 `_group["per_dtype"]` 每个 dtype 的每个 entry；L160-161 `extract_entry_dims` → `compress_per_dtype`；L163-167 每个组合从 pool 抽 1 项；L164-165 池耗尽时 `shuffled_pool(pool_base, _seed)` 用相同 seed 重新打乱。seed 唯一性：L146 `_seed = (group_idx + 1) * 100`，按 group 索引派生，两两不同（本例仅 1 个 group，seed=100）→ pass

**D3.5 case dict 结构**：L168-175 组装 `{"_group": gid, DTYPE_PARAM: dtype_name, "path": entry_path, "key": entry_key, **_p, **gp}` — `_group` 取 `_group["id"]`(L145)、`DTYPE_PARAM` 键值为 dtype 名称、`path`(str) 取 `_entry["path"]`、`key`(int) 取 `_entry["key"]`，`**_p` 来自 `compress_per_dtype`、`**gp` 来自 pool → pass

**D3.6 路径覆盖可达性（2/2）**：静态分析脚本逻辑（未运行脚本）：L156-157 的双层循环遍历 `group["per_dtype"]["int8"]` 的全部 4 条 entry，entry 的 `path` 字段取值集合 = {T1K1, T1K2}。`S2P1_path_list.json` 中 `reachability == "reachable"` 的路径为 T1K1、T1K2，均被 per_dtype 条目引用 → 脚本逻辑上均可达 → pass

---

## Issues（共 3 项）

### ❌ Fail（1 项）

#### F1: schema_compliance

- **问题**：`S2P2_param_def.json` 中 `groups[0].per_dtype["int8"]` 的数组长度与该 group 内 `reachability == "reachable"` 的 path 数量不相等
- **期望值**：数组长度 = 2（`S2P1_path_list.json` 中 group `regbase` 下 reachable 的 path 为 T1K1、T1K2，共 2 条）
- **实际值**：数组长度 = 4。四条 entry 的 `path` 字段依次为 `T1K1`(param_def.json:30)、`T1K2`(:234)、`T1K1`(:438)、`T1K2`(:470) —— T1K1 与 T1K2 各占 2 条。第 3、4 条的 `shape_layout` 分别为单组 `originalLastDim=79232` 与 `originalLastDim=47552`，其余维度退化为单值。`S2P2_traceability.md:79`「覆盖缺口与预算说明」记载："各保留 1 条 entry（originalLastDim=79232 / 47552）……每条 path 恰好 2 条代表例，合计 4 条"，用于覆盖 `innerLoopTimes > 1`（arch35.cpp:347）边界
- **位置**：`tests/whitebox/S2P2_param_def.json:28-501`（`per_dtype.int8` 数组）；对应路径声明 `tests/whitebox/S2P1_path_list.json:4-156`

### ⚠️ Warn（2 项）

#### W1: source_reference_validity

- **问题**：`S2P1_path_list.json` 的 `source_constraints[C17]`（path_list.json:325-334）`variables` 列出 `axis`，但该项未出现在 `source_expr` 文本 `inputs.updatesShape.GetDim(dim) != inputs.varShape.GetDim(dim)` 中，也不是其中子表达式的语义等价写法（A1.4 variables 不自洽）。
- **调查发现**：`axis` 在源码 `tiling_arch35.cpp:253` `if (static_cast<int64_t>(dim) == axis) { continue; }` 处使用，位于 C17 所在 for 循环体内、`source_location` 声称的 L256 之前。

#### W2: interface_factual_check

- **问题**：`S2P1_operator_model.json` 无 `aiconfig` 字段，无法与 `_def.cpp:77-86` 中 `aicore_config950` 的 capability flags 比对（B1.6）。
