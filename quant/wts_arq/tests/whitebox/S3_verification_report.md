---
op_name: wts_arq
platform: DAV_3510 / ASCEND950 (Ascend950DT, core_count=72, ub_size=248KB)
status: pass_with_warnings
checks_total: 5
checks_pass: 4
checks_fail: 0
checks_warn: 1
---

# 交叉验证报告：wts_arq

## 总览

| 项目 | 值 |
|------|---|
| 算子 | wts_arq |
| 平台 | DAV_3510 / ASCEND950 |
| 全局状态 | **pass_with_warnings** |
| 检查项总数 | 5 |
| pass 项数 | 4 |
| fail 项数 | 0 |
| warn 项数 | 1 |

## 检查结果

| ID | 检查名 | 状态 | 验证通过率 |
|----|--------|:----:|:----------:|
| A1 | source_reference_validity | ✅ pass | 46/46 |
| B1 | interface_factual_check | ⚠️ pass_with_warnings | 11/11 |
| D1 | traceability_factual_check | ✅ pass | 35/35 |
| D2 | schema_compliance | ✅ pass | — |
| D3 | gen_cases_script_semantic | ✅ pass | — |

## 各项详情

### A1: source_reference_validity — ✅ pass

**验证通过率**：46/46（A1.1 20/20 + A1.2 10/10 + A1.4 16/16；A1.3 10/10 签名比对计入下方）

- **A1.1 source 行号**：10/10 reachable 路径通过（tiling 侧 10/10，kernel 侧 10/10）。
  - tiling 侧：每条 source 的多段位置均在 ±3 内含分支逻辑。抽查事实：L437 `if (isEmpty) {`、L151 `if (shapeLen == 1) {`、L468 `if (!isOneDim && collapse.hasBroadcast) {`、L479 `if (lastAxisNotBroadcast && hasOuterBroadcast && collapse.dims[last] * typeSize >= dcacheHalf)`、L481 `} else if (typeSize == 2 && ... % 32 == 0) {`、L483-484 `} else { brcMode = WTS_ARQ_BRC_NDDMA;`、L489-490 schMode 三元决策、L538 `if (shapeLen <= WTS_ARQ_RANK_4) {`、L542 RANK_8 分支。
  - kernel 侧：本算子为 **C_constexpr pattern（0 条 TILING_KEY）**，kernel 中不存在 `TILING_KEY_IS(...)` 块；实际 dispatch 结构为 `if constexpr (RANK == WTS_ARQ_RANK_4) { L29-33 } else { L34-38 }`（wts_arq.cpp）。按规则中"块"的对应物处理：所有声称的 K1 行号（29-33）落在 RANK==4 分支块内、K2 行号（34-38）落在 else 块内 → pass。此解释事实记录于此，供 Step 4 确认。
- **A1.2 conditions**：10/10 reachable 路径的全部 conditions 通过（无 boundary_check 项，warn 数 0）。
  - 命名常量解析：`WTS_ARQ_RANK_4 = 4`（wts_arq_tiling_key.h:24，`#define`）、`WTS_ARQ_RANK_8 = 8`（行25）、`NDDMA_MAX_DIMS = 5`（tiling L66）、`WTS_ARQ_BRC_NDDMA = 1`（wts_arq_tiling_data.h:29）、`MAX_SUPPORTED_RANK = 8`（tiling L56）。T4 的 `>= dcacheHalf` 与 L479 字面一致；T5 的 `mod_eq(32,0)` 与 L481 `% 32 == 0` 一致；T6/T7 的 `shapeLen - split.axis <=/> 5` 与 L490 三元式（含取反）一致。
- **A1.3 key_instructions**：10/10 通过。两个 dispatch 块内均存在匹配实例化：L31 `WtsArq::WtsArqKernel<DTYPE_W, WTS_ARQ_RANK_4> op;`、L36 `WtsArq::WtsArqKernel<DTYPE_W, WTS_ARQ_RANK_8> op;`，模板参数数量 2 与声称一致，固定参数位值 4/8 与宏定义值一致。key_instructions 中引用的 brcMode/schMode 常量行号全部核实：tiling_data.h:28(NONE=0)/29(NDDMA=1)/30(UB=2)/33(WITHOUT_LOOP=1)/34(WITH_LOOP=2)。
  - **调查发现（不影响判定）**：K2 系路径（T1K2/T3K2/T4K2/T5K2/T6K2/T7K2）的 key_instructions 声称 `Init (wts_arq.cpp:36)` / `Process (wts_arq.cpp:37)`；源码实际 L36 为模板实例化语句、L37 为 `op.Init(...)`、L38 为 `op.Process()`，行号偏移 1 行。K1 系声称 32/33 与实际一致。
- **A1.4 source_constraints**：16/16 通过（variables warn 数 0）。C1(L359)/C2(L338)/C3(L343)/C4(L265,L56)/C5(L270-271)/C6(L279)/C7(L286)/C8(L295)/C9(L316,L57)/C10(L246,257)/C11(L242-244,253-255)/C12(L121)/C13(L432-433)/C14(L58,L399)/C15(L428, tiling_data.h:24 kWtsArqFloatBufs=4)/C16(L538, tiling_key.h:24) 全部字面匹配，variables 均出现在 source_expr 中。

### B1: interface_factual_check — ⚠️ pass_with_warnings

**验证通过率**：11/11（3 inputs + 1 output + 2 attrs + 4 dtype 约束 + 1 output shape）

- **B1.1 inputs**：3/3。`w`/`w_min`/`w_max` 名称与 _def.cpp L27/L33/L39 注册一致；`w` dtype values [float16, float32] 与 `.DataType({ge::DT_FLOAT16, ge::DT_FLOAT})`（L29）同集合；`w_min`/`w_max` 的 `sync_with: w` 与 _def.cpp L35/L41 同 dtype 列表及 infershape L163/L170 的相等性强校验一致。
- **B1.2 outputs**：1/1。`y` 名称一致（L45）；`sync_with: w`：(1) w 在 _def.cpp 存在；(2) `InferDataTypeForWtsARQ` L178 `SetOutputDataType(OUTPUT_Y_IDX, wDtype)` 以 w.dtype 推导；(3) 无附加联合约束（L158 的 fp16/fp32 限制即 w 自身约束）→ pass，无 warn。
- **B1.3 attributes**：2/2。`num_bits` Int 默认 8（_def.cpp L52，与 operator_model source 声称 wts_arq_def.cpp:52 一致）；`offset_flag` Bool 默认 false（L53）。无 aclnn 独有属性（warn 数 0）。
- **B1.4 dtype 约束**：4/4。Step A：_def.cpp 无 `OP_CHECK_DTYPE_*`。Step B：infershape L158 `if (wDtype != ge::DT_FLOAT16 && wDtype != ge::DT_FLOAT)` 提取枚举集 {DT_FLOAT16, DT_FLOAT}，与 4 个 tensor 的 dtype 声明一致。
- **B1.5 outputs.shape**：1/1。`rule: same_as_input, input: w`，source 声称 wts_arq_infershape.cpp:147 → L147 实际为 `*yShape = *wShape;`，之后无 SetDim 覆写（L87 unknown-rank 分支同样 `*yShape = *wShape`）→ pass。
- **B1.6 platform**：⚠️ warn。_def.cpp L63 `AddConfig("ascend950", ...)` 与 operator_model platform（soc_version=ASCEND950）一致；但 operator_model **无 `aiconfig` 字段**，按规则"无该字段 → warn"（capability flags DynamicRankSupportFlag(true)/DynamicShapeSupportFlag(true) 等存在于 _def.cpp L56-61，未参与比对）。
- **B1.7 结构完整性**：pass。3 个 input 均有 rank 字段（w: min 0/max 8，与 infershape L94 `MAX_SUPPORTED_RANK=8` 校验一致）；shape.constraints 引用行号抽查全部命中（infershape L94-98/109-114/115-125/126-144/130-133、tiling L265-269/279-285/292-302/240-244、def L30-31/36-37）；`torch_npu_api_exposure` 字段存在。

### D1: traceability_factual_check — ✅ pass

**验证通过率**：35/35（D1.1 触发条件表 12/12 + D1.2 推导链表 23/23）

- **D1.1 触发条件表**：6 个 group 共 12 行，全部 ±2 内含所声称分支逻辑。empty: L533/L437-446/L538-542 ✓；brc_none_onedim: L424/L467-468 ✓；brc_ub_nlast: L470/L472-477/L479-480/L538-542 ✓；brc_ub_fp16: L481-482/L470/L479 ✓；brc_nddma_without_loop: L483-484/L489-490 ✓；brc_nddma_with_loop: L483-484/L489-490 ✓。
- **D1.2 内部变量推导表**：含源码引用的 23 行全部命中（首个引用 ±2 内有所声称变量名/赋值逻辑），无行号偏移 >5 项。覆盖：L305-315 wElems 累乘与 dim==0 归零、L536 shapeLen、L120-137/L121/L124 collapse flag 与合并、L478 dcacheHalf、L470/L472-477、L139-141 hasBroadcast、L316 元素上限、L348 typeSize、L481、L162-185 split.axis、L454-463 shrink 循环、L170-173 allFit、L452 floorElems。3 行无源码引用（"—"/"上式"/"同 without_loop"）按规则不计入。
  - **事实记录**：`GetNddmaDcacheSize=8192`（traceability 平台常量锚定声称来自 opbase platform_util.h:126-129）为读取范围外的外部符号，本次未核其定义值；path_list completeness_checklist 已将其披露为未溯源外部符号。L478 行本身（`dcacheHalf = GetNddmaDcacheSize(context) / 2`）已核实存在。

### D2: schema_compliance — ✅ pass

S2P2_param_def.json 结构合规：顶层必填字段（platform/platform_cores=72/tiling_keys=[4,8]/dtype_tensors[w→w_dtype]/groups）齐全；6 个 group 均含 id/mode/per_dtype/constraint_note；per_dtype entry 均含 path+key，路由维度为 array、compound 维度 collapsed_shape 为 list[dict]；各 group 各 dtype 的 path 集合均 ⊆ 且并集 == 该 group reachable path 集合（empty={T1K1,T1K2}、brc_none_onedim={T2K1}、brc_ub_nlast={T4K1,T4K2}、brc_ub_fp16={T5K1,T5K2} 仅 float16、brc_nddma_without_loop={T6K1,T6K2}、brc_nddma_with_loop={T7K2}）；无禁止字段；constraint_note 引用数值（13824/12480、4096B、1024、2^26、576、16*m 等）均可在 traceability 对应 group 表中找到来源行（warn 数 0）。跨 dtype 多样性：平坦维度（brc_none_onedim 的 d0）两 dtype 取值集合不重叠。

### D3: gen_cases_script_semantic — ✅ pass

- **D3.1**：`python3 -m py_compile` 返回 0；L19 `import random` + L27 `random.seed(42)` 存在；L39 `json.load` 加载 S2P2_param_def.json；L41 `DTYPE_PARAM = _param_def["dtype_tensors"][0]["param"]`；L43-46 `_a` 由遍历所有 group × dtype 的 entry 总数累加；L48 `_default_cap = max(min(10, 100 // _a), 1)` 公式正确。
- **D3.2**：`extract_entry_dims`（L112-126）跳过 path/key、dict list 直接使用、flat array → `[{field: v}]`；`extract_group_dims`（L129-135）读 `group["group_dims"]`、list → `[{field: v}]`。符合描述。
- **D3.3**：`compress_per_dtype`（L61-80）固定 seed 独立随机选值 + seen 去重 + max_iter 兜底；`compress_group_pool`（L83-101）单维度直接返回、多维度独立 shuffle 同位配对取 min_len；`shuffled_pool`（L104-109）独立 `Random(seed)` 打乱副本返回 `(p, 0)`。符合描述。
- **D3.4**：生成循环完整（L144-176）：遍历所有 group → extract_group_dims → compress_group_pool → shuffled_pool → 遍历每 dtype 每 entry → extract_entry_dims → compress_per_dtype → 每组合从 pool 取 1 项，池耗尽以相同 seed 重打乱。seed 唯一性：`seed = (group_idx + 1) * 100`，6 个 group 两两不同 → pass（10/10 环节）。
- **D3.5**：case dict 含 `_group`/`{DTYPE_PARAM=w_dtype}`/`path`/`key`，per_dtype 维度 `**_p` 解包、group 级维度 `**gp` 解包 → pass。
- **D3.6**：10/10 reachable 路径（T1K1/T1K2/T2K1/T4K1/T4K2/T5K1/T5K2/T6K1/T6K2/T7K2）均在对应 group 的 per_dtype entry 中出现，脚本逻辑上可达；dead 路径 T3K1/T3K2 正确地不出现在任何 entry 中。

---

## Issues（共 1 项）

### ❌ Fail（0 项）

（无）

### ⚠️ Warn（1 项）

#### W1: interface_factual_check (B1.6)

- **问题**：S2P1_operator_model.json 无 `aiconfig` 字段，_def.cpp L56-61 的 capability flags（DynamicCompileStaticFlag(true)、DynamicRankSupportFlag(true)、DynamicShapeSupportFlag(true)、PrecisionReduceFlag(true) 等）未参与比对；按 B1.6 规则"无该字段 → warn"。平台本身比对一致（AddConfig("ascend950") ↔ soc_version=ASCEND950）。
