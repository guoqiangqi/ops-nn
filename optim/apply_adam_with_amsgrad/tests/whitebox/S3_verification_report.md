---
op_name: apply_adam_with_amsgrad
platform: DAV_3510 (ASCEND950)
status: pass_with_warnings
checks_total: 5
checks_pass: 2
checks_fail: 0
checks_warn: 3
---

# 交叉验证报告：apply_adam_with_amsgrad

## 总览

| 项目 | 值 |
|------|---|
| 算子 | apply_adam_with_amsgrad |
| 平台 | DAV_3510 / ASCEND950 (core_count=72, ub_size=248KB) |
| 全局状态 | **pass_with_warnings** |
| 检查项总数 | 5 |
| pass 项数 | 2 |
| fail 项数 | 0 |
| warn 项数 | 3 |

## 检查结果

| ID | 检查名 | 状态 | 验证通过率 |
|----|--------|:----:|:----------:|
| A1 | source_reference_validity | ⚠️ pass_with_warnings | 49/49 |
| B1 | interface_factual_check | ⚠️ pass_with_warnings | 14/14 |
| D1 | traceability_factual_check | ✅ pass | 24/24 |
| D2 | schema_compliance | ⚠️ warn | — |
| D3 | gen_cases_script_semantic | ✅ pass | — |

---

## 各项详情

### A1: source_reference_validity — ⚠️ pass_with_warnings

**验证通过率**：49/49

仅校验 `reachability == "reachable"` 的 5 条路径（T1K1 / T3K1 / T3K2 / T4K1 / T4K2）。T2K1 / T2K2 判为 dead，按规则不纳入 A1 计数（dead 判定的独立复算见下方「附：主 Agent 指定核实项」）。

| 子项 | 状态 | verified/total | 备注 |
|------|------|---------------|------|
| A1.1 | pass | 5/5 | tiling: 5/5; kernel: 5/5 |
| A1.2 | pass | 13/13 | boundary_check warn: 0 |
| A1.3 | pass | 5/5 | |
| A1.4 | warn | 26/26 | variables warn: 1 |

**A1.1 source 行号（5/5）**

| path | tiling source | 源码实际 | kernel source | 源码实际 |
|------|--------------|---------|--------------|---------|
| T1K1 | tiling_arch35.cpp:193-195 | L190 `if (totalNum == 0) {`（±3 窗口内） | kernel.cpp:43-45 → kernel.h:231-233 | L43 单模板实例化；L231 `if (blockLength_ == 0) {` |
| T3K1 | tiling_arch35.cpp:202-213 | L210 `if (ubFactor > tiling->blockFactor) {` | kernel.h:234-240, 256-292 | L234 loopCount；L256 VF repeat 循环 |
| T3K2 | tiling_arch35.cpp:202-213 | 同上 | kernel.h:115-119, 234-240 | L115-118 denom 保护；L119 lrT_ |
| T4K1 | tiling_arch35.cpp:202-213 | 同上 | kernel.h:234-240, 256-292 | 同 T3K1 |
| T4K2 | tiling_arch35.cpp:202-213 | 同上 | kernel.h:115-119, 234-240 | 同 T3K2 |

kernel 侧块归属检查的执行方式：本 kernel 中不存在任何 `TILING_KEY_IS(...)` 块。分发经 `ASCENDC_TPL_SEL_PARAM(context, APPLY_ADAM_WITH_AMSGRAD_TPL_SCH_MODE_0)`（tiling_arch35.cpp:246）+ `ASCENDC_TPL_ARGS_DECL`（tiling_key.h:30-32）实现，kernel 入口为单模板实例化 `NsApplyAdamWithAmsgrad::ApplyAdamWithAmsgrad<DTYPE_VAR> op;`（apply_adam_with_amsgrad.cpp:43）。块归属检查针对该唯一实例化块执行，5/5 路径的 kernel 行号均落在由该入口调用的 `Init`/`Process`/`Compute` 函数体内。此替代方式记为 W7。

**A1.2 conditions（13/13，boundary_check warn: 0）**

- `totalNum == 0`（T1K1）→ tiling_arch35.cpp:190 直接命中。
- `totalNum > 0`（T3/T4，共 4 条）→ L190 `if (totalNum == 0)` 取反，符合「运算符取反」规则。
- `ubFactor > blockFactor`（T3K1/T3K2）→ L210 直接命中。
- `ubFactor <= blockFactor`（T4K1/T4K2）→ L210 取反命中。
- `denom != 0.0` / `denom == 0.0`（T3K1/T3K2/T4K1/T4K2，共 4 条）→ kernel.h:116 `if (denom == 0.0f) {`，正向/取反命中。

`denom` 条件的验证位置说明：A1.2 规则默认 conditions 落在 tiling 源码 ±15 行窗口内；`denom` 在 tiling 源码中不出现，其真实位置为各 path 的 `source` 字段显式引用的 kernel.h:115-119。验证按该引用位置执行，条件在所引位置属实。

reachable 路径的 conditions 中无 `boundary_check` 条目（仅 dead 的 T2K1/T2K2 含 `"boundary_check": "ubFactor <= 0"`），故 boundary_check warn 数为 0。

**A1.3 key_instructions（5/5）**

| 声称 | 源码位置 |
|------|---------|
| `ApplyAdamWithAmsgrad<float>::Init` | apply_adam_with_amsgrad.cpp:43-44（`ApplyAdamWithAmsgrad<DTYPE_VAR> op; op.Init(...)`，模板参数数量 1 一致，DTYPE_VAR 为 dtype 占位） |
| `context->SetBlockDim(1)` | tiling_arch35.cpp:243 `context->SetBlockDim(usedCoreNum)`；L193 `return 1` 使 T1K1 下 usedCoreNum=1 |
| `CalcBlockTiling: blockFactor=0, ubFactor=0, return 1` | tiling_arch35.cpp:191-193 |
| `asc_vf_call<ApplyAdamWithAmsgradVF<float>>` | kernel.h:184 `asc_vf_call<ApplyAdamWithAmsgradVF<T>>(` |
| `CopyIn: DataCopyPad x5` | kernel.h:154-158（5 次） |
| `CopyOut: DataCopyPad x4` | kernel.h:216-220（4 次：varOutGm_ + mGm_/vGm_/vhatGm_） |
| `ApplyAdamWithAmsgradVF<float>: LoadAlign/Sub/Muls/Add/Mul/Max/Sqrt/Adds/Div/StoreAlign` | kernel.h:260-291，10 个 API 全部命中 |
| `Process: loopCount == 1 / > 1` | kernel.h:234-236 |

**A1.4 source_constraints（26/26 source_expr + source_location；variables warn: 1）**

C1-C26 全部逐条比对，source_location 文件映射全部成功（C1-C14 → manifest.tiling.file_list[0]；C15 → tiling_key.h（P1）；C16-C26 → manifest.kernel.file_list[1]），行号 ±3 内均有对应代码，source_expr 全部字面匹配。抽验记录：

| ID | 声称位置 | 源码实际 | 结论 |
|----|---------|---------|------|
| C8 | tiling_arch35.cpp:41 | `constexpr int64_t FP32_BYTES_PER_ELEM = 72;` | 一致 |
| C9 | tiling_arch35.cpp:200 | `int64_t alignElems = ubBlockSize / typeSize;` | 一致 |
| C12 | tiling_arch35.cpp:207-209 | `if (ubFactor <= 0) { ubFactor = alignElems; }` | 一致 |
| C13 | tiling_arch35.cpp:210-212 | `if (ubFactor > tiling->blockFactor) { ubFactor = tiling->blockFactor; }` | 一致 |
| C15 | tiling_key.h:28 | `#define APPLY_ADAM_WITH_AMSGRAD_TPL_SCH_MODE_0 0` | 一致 |
| C19 | kernel.h:115-118 | `float denom = 1.0f - td->beta1Power; if (denom == 0.0f) { denom = 1.0f; }` | 一致 |
| C25 | kernel.h:282-286 | `Sqrt/Adds/Muls/Div/Sub` 五条，顺序与声称一致 | 一致 |

variables 自洽性：25/26 条的 variables 每项均出现在 source_expr 文本中或为其子表达式的等价写法（C14/C15 的 `schMode` ← `..._TPL_SCH_MODE_0`，按等价写法接受）。C7 的 `consistencyIdx` 不在其 source_expr 文本中 → warn（W1）。

---

### B1: interface_factual_check — ⚠️ pass_with_warnings

**验证通过率**：14/14

| 子项 | 状态 | verified/total | 备注 |
|------|------|---------------|------|
| B1.1 | pass | 11/11 | |
| B1.2 | warn | 1/1 | 非注册端口条目 warn: 3；sync_with warn: 1 |
| B1.3 | pass | 1/1 | aclnn 独有 warn: 0 |
| B1.4 | warn | — | 两层 Grep 均无命中 |
| B1.5 | pass | 1/1 | |
| B1.6 | warn | — | 平台一致；无 aiconfig 字段 |
| B1.7 | pass | — | |

**B1.1 inputs（11/11）**

`_def.cpp` L33-106 注册 11 个 Input，顺序为 var / m / v / vhat / beta1_power / beta2_power / lr / beta1 / beta2 / epsilon / grad，与 operator_model `inputs[]` 的名称与顺序逐条一致。dtype：`_def.cpp` 每个 Input 均为直接列表 `.DataType({ge::DT_FLOAT})`；operator_model 中 var 为 `{values: ["float32"]}`，其余 10 个为 `{sync_with: "var"}`，解析后集合均为 {float32}，与 `_def.cpp` 一致。

**B1.2 outputs（注册端口 1/1；warn 4 项）**

`_def.cpp` L109-114 仅注册 1 个 Output：`Output("var").DataType({ge::DT_FLOAT})`。operator_model `outputs[]` 含 4 条：

- `var`（`is_registered_port: true`, `port_index: 0`）→ 名称与 `_def.cpp` 的 Output 注册名一致，dtype 写法为 `{sync_with: "var"}`。
- `m` / `v` / `vhat`（`is_registered_port: false`, `port_index: null`, `inplace: true`）→ 这 3 个名称未在 `_def.cpp` 中以 `Output()` 注册 → W2。

`{sync_with: "var"}` 的三点规则中，(1) `var` 在 `_def.cpp` 中存在 ✅；(2) 要求 `_infershape` 的 `InferDtype*` 函数以 var.dtype 推导 output dtype —— `_infershape.cpp` 中不存在任何 `InferDtype*` / `InferDataType*` 函数（全文件仅 `InferShape4ApplyAdamWithAmsgrad` 一个函数，L28-43）→ 该点无法按规则核实 → W3。调查发现：`_def.cpp` L111 将 Output("var") 的 dtype 固定为 `{ge::DT_FLOAT}`，与 Input("var") 的 `{ge::DT_FLOAT}`（L35）相同。

**B1.3 attributes（1/1）**

`_def.cpp` L117：`this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);`
operator_model：`{name: "use_locking", type: "bool", default: false, source: "apply_adam_with_amsgrad_def.cpp:117"}` → 名称/类型/默认值/行号全部一致。aclnn 独有属性 0 个。

**B1.4 dtype 约束验证（warn）**

- Step A：Grep `_def.cpp` 的 `OP_CHECK_DTYPE_NOT_SUPPORT` / `OP_CHECK_DTYPE_NOT_MATCH` → 0 命中。
- Step B：`_infershape.cpp` 中无 `InferDtype*` / `InferDataType*` 函数，无 `OP_CHECK_IF(... == ge::DT_*)`，无 `SetOutputDataType` → 0 命中。

两层均无命中 → warn（W4）。调查发现（不改变判定）：dtype 约束以另两处形式存在 —— `_def.cpp` 各端口的 `.DataType({ge::DT_FLOAT})`，以及 tiling_arch35.cpp:119-122 的 `*dataType != ge::DT_FLOAT → GRAPH_FAILED` 与 L129-132 的 m/v/vhat/grad 同 dtype 校验。两者均与 operator_model 的 float32 单值一致。

**B1.5 outputs.shape（1/1）**

output `var`：`rule: "same_as_input"`, `input: "var"`, `source: "apply_adam_with_amsgrad_infershape.cpp:31-40"`。源码 L31 `GetInputShape(0)`（即 var），L40 `*outputShape = *inputShape;`，无 `SetDim` 覆写，行号范围覆盖推导逻辑 → pass。

m/v/vhat 三条的 `shape.source` 指向 `_def.cpp:19` 与 `kernel.h:218/219/220`，不属 `_infershape` 推导。核对结果：`_def.cpp` L19 为注释「输出 (1): var（m / v / vhat 通过 inplace 语义随输入 GM 地址更新，无显式输出端口）」，kernel.h:218/219/220 分别为 `DataCopyPad(mGm_/vGm_/vhatGm_[progress * ubLength_], ...)` —— 所引位置内容属实。因非注册端口，不计入 B1.5 分母。

**B1.6 platform（warn）**

`_def.cpp` L128：`this->AICore().AddConfig("ascend950", aiCoreConfig);` —— 平台列表仅 ascend950。operator_model `platform` 字段为 "DAV_3510 / ASCEND950 (Ascend950DT_9592, core_count=72, ub_size=248KB)" → 与 AddConfig 平台列表一致，非「完全不匹配」→ 不 fail。

operator_model 无 `aiconfig` 字段 → warn（W5）。`_def.cpp` L121-127 声明的 capability flags 未被比对：`DynamicCompileStaticFlag(true)`、`DynamicFormatFlag(false)`、`DynamicRankSupportFlag(true)`、`DynamicShapeSupportFlag(true)`、`NeedCheckSupportFlag(false)`、`PrecisionReduceFlag(true)`。

**B1.7 结构完整性（pass）**

- `inputs[*].rank`：11/11 均有 rank 字段（var 为 `{min:1,max:8}`，m/v/vhat/grad `sync_with: "var"`，beta1_power 为 `{min:1,max:1}`，其余 5 标量 `sync_with: "beta1_power"`）→ 无缺失。`_infershape.cpp` 中无 `GetDimNum()` 校验，无可比对值 → 不判 fail。
- `inputs[*].shape.constraints`：`_infershape.cpp` 中无 `OP_CHECK_IF`，无可核对项，未发现不一致。所引位置抽验属实：tiling_arch35.cpp:103-111（shape size 校验）、61-67（EnsureNotScalar）、def.cpp:36（`Format({ge::FORMAT_ND})`）、def.cpp:64（`.ValueDepend(REQUIRED, DependScope::TILING)`）。
- `torch_npu_api_exposure`：字段存在，值为 `null` → pass。

---

### D1: traceability_factual_check — ✅ pass

**验证通过率**：24/24

| 子项 | 状态 | verified/total |
|------|------|---------------|
| D1.1 | pass | 11/11 |
| D1.2 | pass | 13/13 |

**D1.1 触发条件表（11 行，全部命中，无行号偏差）**

| group | 条件 | 声称位置 | 源码实际 |
|-------|------|---------|---------|
| empty_tensor | `totalNum == 0` | tiling_arch35.cpp:190 | L190 `if (totalNum == 0) {` |
| empty_tensor | `blockLength_ == 0` | kernel.h:231-233 | L231 `if (blockLength_ == 0) { return; }` |
| ub_clamp_single_tile | `totalNum > 0` | tiling_arch35.cpp:190 取反 | 同上，取反 |
| ub_clamp_single_tile | `ubFactor > blockFactor` | tiling_arch35.cpp:210-212 | L210 直接命中 |
| ub_clamp_single_tile | `denom != 0.0` / `denom == 0.0` | kernel.h:115-118 | L115-118 直接命中 |
| ub_bound_multi_loop | `totalNum > 0` | tiling_arch35.cpp:190 取反 | 同上 |
| ub_bound_multi_loop | `ubFactor <= blockFactor` | tiling_arch35.cpp:210-212 不成立 | L210 取反 |
| ub_bound_multi_loop | `loopCount > 1` | kernel.h:234-240 | L234 `loopCount = (blockLength_ + ubLength_ - 1) / ubLength_` |
| ub_bound_multi_loop | `denom != 0.0` / `denom == 0.0` | kernel.h:115-118 | L115-118 直接命中 |

**D1.2 内部变量推导表（14 行，13 行含源码引用，全部命中，行号偏差 0）**

| 计算链首个源码引用 | 源码实际 | 结论 |
|------------------|---------|------|
| tiling_arch35.cpp:113（C5） | `*totalNum = varShape.GetShapeSize();` | 变量名 totalNum/varShape 命中 |
| tiling_arch35.cpp:190 | `if (totalNum == 0) {` | 命中 |
| tiling_arch35.cpp:202（C10） | `tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);` | 变量名与常量全部命中 |
| tiling_arch35.cpp:205-206 | `maxElemsByUb = FloorDiv(ubSize, bytesPerElem)`；`ubFactor = FloorAlign(maxElemsByUb, alignElems)` | 命中 |
| kernel.h:234（loopCount）+ kernel.h:105（C17） | L234 loopCount；L105 `blockLength_ = (remainder > td->blockFactor) ? ...` | 命中 |
| kernel.h:115（C19） | `float denom = 1.0f - td->beta1Power;` | 命中 |
| kernel.h:115-118（C19） | denom 除零保护 4 行 | 命中 |

第 3 行「（上界，非源码约束）totalNum <= 1000000」依据为上板时间预算，无源码引用，不计入分母。

平台常量代入表（S2P2_traceability.md L7-15）独立复算：ubSize=248×1024=253952 ✓；FP32_BYTES_PER_ELEM=72（tiling_arch35.cpp:41）✓；alignElems=32/4=8（tiling_arch35.cpp:200）✓；`FloorAlign(FloorDiv(253952,72),8)` = `FloorAlign(3527,8)` = **3520** ✓。

---

### D2: schema_compliance — ⚠️ warn

**顶层字段**：`platform`(string) ✅ · `platform_cores`(int=72) ✅ · `tiling_keys`(int[]=[0]) ✅ · `dtype_tensors`(`[{tensor:"var", param:"var_dtype"}]`) ✅ · `groups`(array，3 个) ✅ —— 全部必填字段齐备且类型正确。

**Group 字段**：3 个 group 均含 `id` / `mode` / `per_dtype` / `constraint_note` ✅。`group_dims` 全部省略（本算子无 group 级维度），符合「无 group 级维度时省略该字段」→ 不触发 10 值长度校验。

**per_dtype entry**：5 个 entry 均含 `path`(string) + `key`(int=0) ✅。每个 `per_dtype["float32"]` 的数组长度与该 group 内 reachable path 数一致：empty_tensor 1==1 ✅、ub_clamp_single_tile 2==2 ✅、ub_bound_multi_loop 2==2 ✅。维度取值格式：`beta1_power` 为 group 内路由维度（T*K1 3 值 / T*K2 1 值，元素数 ≥1）✅；`beta2_power`/`lr`/`beta1`/`beta2`/`epsilon` 均为 1 元素退化维度 ✅；`totalNum` 为 flat value 数组（empty_tensor 1 值退化、ub_clamp_single_tile 5 值、ub_bound_multi_loop 7 值）。

**禁止字段**：`t` / `coverage` / `thresholds` / `anchor_dim` / `per_value` / `alignment` / `constraints`(JSON) / `low_configs` / `desc_rules` —— 任意层级均未出现 ✅。

**跨 dtype 多样性**：仅 float32 单 dtype，无两两比较对象，不适用。

**constraint_note 一致性 → warn（W6）**：`ub_bound_multi_loop` 的 constraint_note 中出现的数值 `252865`、`253440`、`3512`、`3520`，在 S2P2_traceability.md 该 group 的触发条件表与等价推导表中「写入位置 = constraint_note」的行内找不到对应条目（该 group 的 constraint_note 校验行仅列出 `totalNum ∈ [253441, 1000000]` 与 `beta1_power`）。同时记录三项调查发现的事实：

1. constraint_note 首句为「totalNum ∈ [253441, 1000000]，下界 253441 是本 group 的精确路由阈值」，而同 group 的 `totalNum` 取值含 252865 与 253440，两值小于 253441；`mode` 字段则写为「totalNum >= 252865」。
2. S2P2_traceability.md L133 断言「全部 constraint_note ... 未残留任何内部/中间变量名（ubFactor / blockFactor / denom / maxElemsByUb / alignElems / blockLength_ / ubLength_ / loopCount 均已完成等价替换）」；`ub_bound_multi_loop` 的 constraint_note 中出现 `blockFactor`、`ubFactor`、`loopCount`、`clamp` 字样。
3. S2P2_traceability.md 该 group 的触发条件表列出 `loopCount > 1` 为 group 触发条件之一，T4K1 的 key_instructions 亦写有「Process: loopCount > 1」；252865 与 253440 两个取值的 loopCount 为 1。

「单 key 维度 5 个标量元素」的格式描述：`ub_bound_multi_loop` 的 `totalNum` 为 7 元素。事实记录：`totalNum` 在 S2P1_path_list.json 中是每条 path 的 `conditions[]` 分支判定变量（`{"var":"totalNum","op":"==","value":0}` 等），按「路由参数（决定代码分支）」类判定，元素数 ≥1 即可，故不判 fail。

**独立复算（用于核对 D2 的 totalNum 分界取值）**：以 coreNum=72、alignElems=8、ubFactor(钳位前)=3520 代入 `blockFactor = CeilAlign(CeilDiv(totalNum,72),8)`：

| totalNum | CeilDiv(·,72) | blockFactor | ubFactor>blockFactor？ | loopCount |
|---------:|-------------:|------------:|:---:|---:|
| 252864 | 3512 | 3512 | 是 → clamp（T3） | 1 |
| 252865 | 3513 | 3520 | 否 → 不 clamp（T4） | 1 |
| 253440 | 3520 | 3520 | 否 → 不 clamp（T4） | 1 |
| 253441 | 3521 | 3528 | 否 → 不 clamp（T4） | 2 |

复算结果与 param_def 的分组分界（252864 / 252865）及灰区区间 [252865, 253440] 完全一致：这两个灰区值确实满足 T4K1/T4K2 在 S2P1_path_list.json 中登记的三条 conditions（totalNum>0、ubFactor<=blockFactor、denom），其 loopCount==1 亦如主 Agent 所述。

---

### D3: gen_cases_script_semantic — ✅ pass

**D3.1 语法 + JSON 加载（pass）**：`python3 -m py_compile S2P2_gen_cases.py` 返回 0；L19 `import random` + L27 `random.seed(42)` 均在 Section 1 之前的文件顶部；L38-39 `json.load(_f)` 从 `S2P2_param_def.json`（L35 `PARAM_DEF_PATH`）加载；L41 `DTYPE_PARAM = _param_def["dtype_tensors"][0]["param"]` ✅；L43-47 `_a` 由运行时遍历所有 group × 所有 dtype 的 entry 累加（无硬编码，本 param_def 下 _a=1+2+2=5）；L48 `_default_cap = max(min(10, 100 // _a), 1)` 公式逐字符一致（本例 = max(min(10,20),1) = 10）。

**D3.2 提取函数正确性（pass）**：`extract_entry_dims`（L112-126）以 `ENTRY_RESERVED = {"path","key"}`（L58）跳过保留字段；`isinstance(value[0], dict)` 时 dict list 直接使用（L122-123）；否则 flat array → `[{field: v} for v in value]`（L124-125）。`extract_group_dims`（L129-135）读取 `group.get("group_dims", {})`，list 字段 → `[{field: v} for v in value]`。均与规则描述一致。

**D3.3 工具函数正确性（pass）**：
- `compress_per_dtype`（L61-80）：`while len(results) < cap and i < max_iter` 循环生成 cap 个组合；每维度 `rng.choice(dim_dicts[name])` 独立选值；`rng = random.Random(base_seed)`，base_seed 由 `zlib.crc32(str(sorted(names)))` 固定；`seen` 集合去重；`max_iter = cap * 30` 使可选值不足 cap 时以实际组合数为准。
- `compress_group_pool`（L83-101）：`len(dim_dicts) == 1` 时直接返回（L85-86）；多维度时各维度以 `crc32(name)` 为独立 seed shuffle，截到 `min_len` 后同位配对生成 min_len 个 combo。
- `shuffled_pool`（L104-109）：`random.Random(seed)` 独立实例；`p = base[:]` 打乱副本（不改原 list）；返回 `(p, 0)`。

**D3.4 生成循环完整性 + seed 唯一性（pass，3/3 group）**：L144 遍历 `_param_def["groups"]`；L148-154 每 group 执行 `extract_group_dims` → （非空时）`compress_group_pool` → `shuffled_pool`；L156-157 遍历 `group["per_dtype"]` 每 dtype 每 entry；L160-166 `extract_entry_dims` → `compress_per_dtype` → 每个组合从 pool 抽 1 项；L164-165 `if pos >= len(pool): pool, pos = shuffled_pool(pool_base, _seed)` 以相同 seed 重打乱。seed 唯一性：L146 `_seed = (group_idx + 1) * 100` → 100 / 200 / 300 两两不同 ✅。

**D3.5 case dict 结构（pass）**：L168-175 组装 `{"_group": gid, DTYPE_PARAM: dtype_name, "path": entry_path, "key": entry_key, **_p, **gp}` —— 4 个必含字段齐备，`_p` 来自 `compress_per_dtype`，`gp` 来自 pool，均以 `**` 解包。

**D3.6 路径覆盖可达性（pass，5/5）**：按脚本的通用循环逻辑（遍历 groups → per_dtype → entries，entry 的 `path` 字段即路径 ID）静态分析，S2P1_path_list.json 中 5 条 `reachability == "reachable"` 的路径在 param_def 中均有对应 entry：

| path | group | param_def 中的 entry |
|------|-------|---------------------|
| T1K1 | empty_tensor | `per_dtype.float32[0].path == "T1K1"` |
| T3K1 | ub_clamp_single_tile | `per_dtype.float32[0].path == "T3K1"` |
| T3K2 | ub_clamp_single_tile | `per_dtype.float32[1].path == "T3K2"` |
| T4K1 | ub_bound_multi_loop | `per_dtype.float32[0].path == "T4K1"` |
| T4K2 | ub_bound_multi_loop | `per_dtype.float32[1].path == "T4K2"` |

dead 的 T2K1 / T2K2 在 param_def 中无 entry，与其 `reachability == "dead"` 一致。

---

## 附：主 Agent 指定核实项（独立复核结果）

**1. scout_k.py 对 `op_kernel/apply_adam_with_amsgrad.cpp` 的误判修正 —— 修正正确**

独立核实的事实：(a) 该文件头注释 L13 为「ApplyAdamWithAmsgrad kernel 入口（arch35 / DAV_3510）」；(b) L22 `#include "arch35/apply_adam_with_amsgrad_kernel.h"`；(c) `op_kernel/` 下仅此一个 `.cpp` 文件，`arch35/` 子目录中只有 3 个 `.h`（kernel.h / tiling_data.h / tiling_key.h），无其他 kernel 入口；(d) 其 `__global__ __aicore__ void apply_adam_with_amsgrad(...)` 的 14 参数签名与 `_def.cpp` 的 11 输入 + 1 输出 + workspace + tiling 严格对应；(e) 文件中无任何 Ascend910B/arch32 相关标识或条件编译。结论：该文件确为目标平台唯一 kernel 入口，恢复为 P0 正确；S2P0_scout_k.json（`key_count: 1`、`cross_validation.match: true`）与 S2P0_file_manifest.json（`kernel.total_key_count: 1`、`excluded: []`）已与之一致。

同时记录一项残留不一致（W9）：S2P1_path_list.json 的 `completeness_checklist.dispatch_coverage.evidence` 写有「全部 7 条路径均映射到唯一 key schMode=0；orphan_keys = 空集，**无 dead 路径**」，而同文件 `paths[]` 中 T2K1 与 T2K2 的 `reachability` 字段值为 `"dead"`。

**2. T2K1/T2K2 dead 判定 —— 复算成立**

独立复算 `FloorAlign(FloorDiv(248*1024, 72), 8)`：248×1024 = 253952；253952 ÷ 72 = 3527.11… → FloorDiv = **3527**（校验：3527×72 = 253944 ≤ 253952 < 3528×72 = 254016）；FloorAlign(3527, 8) = 8×440 = **3520**（校验：3527 ÷ 8 = 440.875 → floor 440）。3520 > 0，故 tiling_arch35.cpp:207 的 `if (ubFactor <= 0)` 恒为假，C12 兜底分支在本平台不可达。进入该分支需 `FloorAlign(FloorDiv(ubSize,72),8) <= 0` ⟺ `FloorDiv(ubSize,72) < 8` ⟺ `ubSize < 576`，而 tiling_arch35.cpp:77（C3）已拦截 `ubSize == 0`。dead_reason 的数值与推导与源码一致。

**3. ub_bound_multi_loop 灰区边界值 252865 / 253440 —— 复算与主 Agent 一致**

见 D2 节复算表。两值满足 T4 的 path conditions（不 clamp）且 loopCount==1，与该 group 其余取值（loopCount>1）行为不同，属实。相关的文档不一致已记入 W6。

**4. beta1_power == 1.0 的 K2 除零保护分支 —— kernel.h:115-118 确有该保护**

源码原文（op_kernel/arch35/apply_adam_with_amsgrad_kernel.h，`ApplyAdamWithAmsgrad<T>::Init` 内）：

```
115	    float denom = 1.0f - td->beta1Power;
116	    if (denom == 0.0f) {
117	        denom = 1.0f;
118	    }
119	    lrT_ = td->lr * sqrt(1.0f - td->beta2Power) / denom;
```

行号与内容与 C19/C20 声称完全一致。`beta1Power` 来源为 tiling_arch35.cpp:163 `tiling->beta1Power = ReadScalarTensor(context, IDX_BETA1_POWER);`，且 `_def.cpp` L59-65 对 beta1_power 声明 `.ValueDepend(REQUIRED, DependScope::TILING)`，即该值由用户输入经 host tiling 读出，beta1_power == 1.0 时 denom 被替换为 1.0，属用户可控的可达分支。

---

## Issues（共 9 项）

### ❌ Fail（0 项）

无。

### ⚠️ Warn（9 项）

#### W1: source_reference_validity (A1.4)

- **问题**：C7 的 `variables` 含 `consistencyIdx`，该标识符未出现在其 `source_expr` 文本中（source_expr 为 tiling_arch35.cpp:129-132 的 `OP_CHECK_IF(desc->GetDataType() != *dataType, ...)`，其中出现的循环变量为 `idx`）。`consistencyIdx` 定义在 L125、遍历于 L126，均在 source_expr 声称的行范围之外。

#### W2: interface_factual_check (B1.2)

- **问题**：operator_model `outputs[]` 含 4 条，`_def.cpp` L109-114 仅注册 1 个 `Output("var")`。m / v / vhat 三条未在 `_def.cpp` 中注册为输出端口。
- **调查发现**：这 3 条自身标注 `is_registered_port: false`、`port_index: null`、`inplace: true`，且 note 写明「禁止写入 TTK 的 output_* 字段」；同文件 `registered_output_port_count` 为 1。其 shape.source 所引的 kernel.h:218/219/220 为 `DataCopyPad(mGm_/vGm_/vhatGm_[...], ...)`，写回输入 GM 的代码属实。

#### W3: interface_factual_check (B1.2)

- **问题**：output `var` 的 dtype 写法为 `{sync_with: "var"}`，但 `_infershape.cpp` 中不存在 `InferDtype*` / `InferDataType*` 函数，sync_with 规则第 (2) 点（「`_infershape` 中 `InferDtype*` 函数以 {x}.dtype 推导 output dtype」）无对应源码可核实。
- **调查发现**：`_infershape.cpp` 全文件仅含 `InferShape4ApplyAdamWithAmsgrad`（L28-43）与 `IMPL_OP_INFERSHAPE`（L45），无 dtype 推导注册。`_def.cpp` L111 将 Output("var") dtype 固定为 `{ge::DT_FLOAT}`，与 Input("var") L35 的 `{ge::DT_FLOAT}` 相同。

#### W4: interface_factual_check (B1.4)

- **问题**：dtype 约束两层 Grep 均无命中 —— `_def.cpp` 中无 `OP_CHECK_DTYPE_NOT_SUPPORT` / `OP_CHECK_DTYPE_NOT_MATCH`，`_infershape.cpp` 中无 `InferDtype*` 函数、无 `OP_CHECK_IF(... == ge::DT_*)`、无 `SetOutputDataType`。
- **调查发现**：dtype 约束以 `_def.cpp` 各端口 `.DataType({ge::DT_FLOAT})` 及 tiling_arch35.cpp:119-122 / 129-132 的运行期校验形式存在，两者与 operator_model 的 float32 单值一致。

#### W5: interface_factual_check (B1.6)

- **问题**：operator_model 无 `aiconfig` 字段，`_def.cpp` L121-127 的 6 个 capability flags 未被比对：`DynamicCompileStaticFlag(true)` / `DynamicFormatFlag(false)` / `DynamicRankSupportFlag(true)` / `DynamicShapeSupportFlag(true)` / `NeedCheckSupportFlag(false)` / `PrecisionReduceFlag(true)`。

#### W6: schema_compliance (D2)

- **问题**：`ub_bound_multi_loop` 的 constraint_note 中出现的数值 252865 / 253440 / 3512 / 3520 在 S2P2_traceability.md 该 group 的「写入位置 = constraint_note」行中无对应条目。另有三处文档内不一致：(1) constraint_note 首句「totalNum ∈ [253441, 1000000]」与该 group 实际取值含 252865、253440 及 `mode` 字段的「totalNum >= 252865」不一致；(2) S2P2_traceability.md L133 断言 constraint_note「未残留任何内部/中间变量名（含 blockFactor / ubFactor / loopCount）」，而该 constraint_note 中出现 blockFactor / ubFactor / loopCount / clamp；(3) S2P2_traceability.md 该 group 触发条件表列出 `loopCount > 1`、T4K1 key_instructions 写有「Process: loopCount > 1」，而 252865 / 253440 两值的 loopCount 为 1。
- **调查发现**：独立复算确认 252865 与 253440 满足 T4K1/T4K2 在 S2P1_path_list.json 中登记的全部 conditions（totalNum>0、ubFactor<=blockFactor、denom），复算表见 D2 节；不一致仅存在于 traceability 的推导表/断言与 constraint_note 文字之间。

#### W7: source_reference_validity (A1.1)

- **问题**：本 kernel 中不存在任何 `TILING_KEY_IS(...)` 块，A1.1 kernel 侧「须在某个 TILING_KEY_IS 块内」的块归属检查无字面对象。分发经 `ASCENDC_TPL_SEL_PARAM`（tiling_arch35.cpp:246）+ `ASCENDC_TPL_ARGS_DECL`（tiling_key.h:30-32）实现，kernel 入口为单模板实例化（apply_adam_with_amsgrad.cpp:43）。检查针对该唯一实例化块执行，5/5 路径的 kernel 行号均落在其调用的函数体内。

#### W8: traceability_factual_check (D1.2)

- **问题**：S2P2_traceability.md L110 引用 `golden_plugin.py:40-43`（「复刻同样保护，两侧一致不会假失败」），算子目录下不存在名为 `golden_plugin.py` 的文件。
- **调查发现**：`tests/whitebox/` 下存在 `_stale_golden_plugin_0715.bak`，其 L40-43 为 `denom = 1.0 - beta1_power` / `if denom == 0.0:` / `denom = 1.0` / `lr_t = np.float32(...)`，内容与所引一致；该文件 L55 定义 `__golden__`。按 D1.2 规则只校验「计算链」列首个源码引用（该行为 kernel.h:115-118，已命中），故不改变 D1 判定。beta1_power=1.0 取值（T3K2 / T4K2 共 2 个 entry）在 param_def 中依赖该 golden 侧保护成立。

#### W9: source_reference_validity (相关产物一致性)

- **问题**：S2P1_path_list.json 的 `completeness_checklist.dispatch_coverage.evidence` 第 3 条写有「全部 7 条路径均映射到唯一 key schMode=0；orphan_keys = 空集，无 dead 路径」，而同文件 `paths[]` 中 T2K1 与 T2K2 的 `reachability` 字段值为 `"dead"`（并附有 `dead_reason`）。
