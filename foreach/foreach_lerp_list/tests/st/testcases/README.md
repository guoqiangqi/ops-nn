# ForeachLerpList TTK 用例集（tests/st/testcases）

按“接口 × 层级”组织；supplement / 负向 / 非连续用例已并入对应层级主文件。

## 文件清单

| 接口 | 层级 | 文件 | 条数 | 说明 |
|---|---|---|---|---:|---|
| kernel | L0 | `ttk_kernel_foreach_lerp_list_l0_st.csv` | 63 | 原 50 + rank0/空 Tensor/大 shape 9 + rank8/list8/极值/weight=0 4 |
| kernel | L1 | `ttk_kernel_foreach_lerp_list_l1_st.csv` | 533 | 原 500 + 混合空/非空、大 shape、rank0 列表 8 + 极值/weight=0/±0/负区间 13 + 极值非退化（x1!=x2）6 + 次正规区间 3 + TensorList 长度 256 合法上界 1 + weight 符号零 2 |
| kernel | L2 | `ttk_kernel_foreach_lerp_list_l2_st.csv` | 78 | 原 50 + 负向 6 + 极值 12 + ±0 6 + 负向补充 4 |
| aclnn | L0 | `ttk_aclnn_foreach_lerp_list_l0_st.csv` | 63 | 原 50 + rank0/空 Tensor/大 shape 9 + rank8/list8/极值/weight=0 4 |
| aclnn | L1 | `ttk_aclnn_foreach_lerp_list_l1_st.csv` | 235 | 原 200 + 混合空/非空、大 shape、rank0 列表 8 + 极值 6 + weight=0 3 + ±0 6 + 负区间 2 + 非连续 4 + 列表 256 合法上界 1 + 次正规区间 3（功能层）+ weight 符号零 2 |
| aclnn | L2 | `ttk_aclnn_foreach_lerp_list_l2_st.csv` | 98 | 原 50 + 负向 12 + 非连续 8 + 极值 12 + 负向补充 2 + out 元素数更大拒绝 1 + 极值非退化（x1!=x2）6 + 次正规区间 3 + 私有格式拒绝 2 + rank3 slice/0-stride 2 |
| kernel | L2 | `ttk_kernel_foreach_lerp_list_l2_defect_supplement_st.csv` | 31 | 验证报告缺陷补充：weight 单独不一致 4 + 精确符号零 9 + NaN/Inf 12 + 中间上溢 6 |
| aclnn | L2 | `ttk_aclnn_foreach_lerp_list_l2_defect_supplement_st.csv` | 18 | 验证报告缺陷补充：out 同元素数异形 1 + weight 单独不一致 3 + 私有格式 2 + 精确符号零 3 + NaN/Inf 6 + 中间上溢 3 |
| e2e | L1 / L2 | `ttk_e2e_foreach_lerp_list_{l1,l2}_st.csv` | 195 / 48 | Torch E2E；已删除与既有行完全重复的 7 条填充用例 |
| geir | L1 | `ttk_geir_foreach_lerp_list_l1_dynamic_st.csv` | 15 | `dyn_input_shapes` 的 -1/-2；合法动态用例移至 L1，含静态 × 动态混合、`[-2]` 位于 x1、静态/-1/-2 三态混合 |
| — | — | `ttk_aclnn_foreach_lerp_list_l2_negative_expectations.json` | 17 期望 | 负向预期错误码清单 |
| — | — | `ttk_kernel_foreach_lerp_list_l2_negative_expectations.json` | 10 期望 | Kernel L2 负向 machine-readable 预期（`stage` / `expected_outcome` / `expected_code` / `invalid_condition`），由 `check_negative_expectations.py` 校验 |
| — | — | `ttk_defect_supplement_expectations.json` | 49 期望 | 缺陷补充用例的 machine-readable 预期（`fr` / `stage` / `expected_outcome` / `expected_code`） |

用例合计 1377 条。

## 本轮修订

1. 极值、精确零、严格负区间上移到 L0/L1：float32/float16/bfloat16 的 fmax/fmin（x1=x2、weight=0.5）、weight=0（y 应等于 x1）、±0.0、全负输入区间。
2. kernel 负向补充：同一 TensorList 内 dtype 不一致、x2 与 x1 rank 不一致、列表长度 257（tiling 容量上限 256）、out dtype 与 x1 不一致。
3. aclnn 负向补充：x2 与 x1 rank 不一致、out dtype 与 x1 不一致；L1 新增列表长度 256 的合法上界用例。
4. aclnn L1 非连续功能用例补齐为 4 条：全部四个张量非连续、仅 x1 与 out 非连续、仅 x1 非连续、全部非连续且带非零 storage offset。
5. GEIR 合法动态 shape 用例从 L2 移到 L1（`ttk_geir_foreach_lerp_list_l1_dynamic_st.csv`），并补充 `[-2]` 位于 x1、静态/-1/-2 三态混合各 2 条（float32/float16）。
6. E2E 删除 7 条与既有用例内容完全相同的填充行，并修正 2 条带误导性 size 标签的用例名。
7. 精度容差按 dtype 明确：float32 `(0.0005, 0.0005)`、float16 `(0.001, 0.001)`、bfloat16 `(0.004, 0.004)`（约 1 ulp）。
8. 按 ST 评审补齐可修缺口：aclnn L2 / kernel L1 各增加 6 条“极值且 x1!=x2”的非退化 lerp 用例与 3 条次正规区间用例；aclnn L2 增加 out 元素数大于 x1 的拒绝用例 `aclnnForeachLerpList_l2_neg_out_greater`，并同步 negative expectations JSON。
9. 第二轮 ST 评审修复：新增私有格式拒绝用例（`aclnnForeachLerpList_l2_neg_format_fractal_nz` / `..._fractal_z`，仅支持 ND，GetWorkspaceSize 返回 161002）、kernel L1 新增 TensorList 长度 256 合法上界（`foreach_lerp_list_l1_sup_list256_positive`）；aclnn L2 / kernel L1 的 6 条极值非退化用例改为不溢出组合（x1=max、x2=max/2、weight=0.5）；修正 kernel L0 `foreach_lerp_list_sup_l0_float32_list8` 的 list8 描述为“当前用例集上限”。
10. 第三轮 ST 评审修复：aclnn 次正规用例从 L2 上移到 L1 功能层（`aclnnForeachLerpList_l1_{float32,float16,bfloat16}_list1_subnormal`，区间与 L2 一致，L2 原 3 条保留）；aclnn L1 与 kernel L1 各补 weight 正/负零 2 条（`..._signed_zero_weight_{pos,neg}`，x1=-0.0、x2=1.0、weight=±0.0 退化常量，`remark` 标注 exploratory，符号需 `--compare binary`）；aclnn L2 补 rank≥3 asstrided slice（`aclnnForeachLerpList_l2_nc_rank3_slice`）与只读 x1 的 0-stride 展开（`aclnnForeachLerpList_l2_nc_x1_broadcast_zero_stride`）各 1 条。
11. 按验证报告（`final-report.md`）问题清单 FR-03/FR-04/FR-05/FR-06/FR-07/FR-08/FR-09 补充缺陷用例：新增 kernel `ttk_kernel_foreach_lerp_list_l2_defect_supplement_st.csv`（31 条）与 aclnn `ttk_aclnn_foreach_lerp_list_l2_defect_supplement_st.csv`（18 条），并由 `ttk_defect_supplement_expectations.json`（49 条）提供 machine-readable 预期。覆盖：weight 单独 dtype/shape/rank/listlen 不一致（kernel 4 条含 rank；aclnn 3 条为 dtype/shape/listlen）、out 同元素数不同 shape（aclnn `neg_out_same_numel_diff_shape`，kernel 输出 shape 会被 golden 替换故只能放 aclnn）、私有格式 FRACTAL_Z_3D/NC1HWC0（aclnn）、精确符号零 binary 判据（`--compare binary`）、NaN/Inf 特殊值（`input_data_ranges` 支持 `inf`/`nan` 字面值，纠正原“CSV 无法注入”的 GAP 结论）、中间上溢（x1=+max、x2=-max、weight=0.5）。

## 精度容差

| dtype | precision_tolerances | 说明 |
|---|---|---|
| float32 | `(0.0005, 0.0005)` | 约 2^-11 |
| float16 | `(0.001, 0.001)` | 约 1 ulp（2^-10） |
| bfloat16 | `(0.004, 0.004)` | 约 1 ulp（2^-8） |

## 负向用例的“预期错误码”约定

TTK CSV 没有“预期错误码”字段，`--validate` 只校验结构。本目录用两种方式标注预期：

1. **`remark` 列**：形如 `expect=161002 ACLNN_ERR_PARAM_INVALID; <说明>`。
2. **机器可读清单**：`ttk_aclnn_foreach_lerp_list_l2_negative_expectations.json`，按 `testcase_name` 给出
   `stage / expected_outcome / expected_code / code_symbol / invalid_condition`，供 `a5-exceptions` 等异常对照节点使用。

错误码（来自 `docs/aclnnForeachLerpList.md`）：
- `161001` `ACLNN_ERR_PARAM_NULLPTR`：入参列表为空指针。
- `161002` `ACLNN_ERR_PARAM_INVALID`：dtype 不支持/不一致、shape 不一致、TensorList 长度不一致、out 元素数偏小、rank>8、成员为空指针。
- `561002` `ACLNN_ERR_INNER_TILING_ERROR`：TensorList 长度超过 256。

Kernel 侧没有公开错误码，kernel L2 负向用例只写“expect rejection”并注明 `no public kernel error code`，不把 ACLNN 返回码当作 Kernel 要求。

### Kernel L2 负向期望（machine-readable）

Kernel L2 负向用例的期望以 `ttk_kernel_foreach_lerp_list_l2_negative_expectations.json` 为准（`source_csv`
指向 `ttk_kernel_foreach_lerp_list_l2_st.csv`）。该清单按 `testcase_name` 给出：

- `stage`：预期被拒绝的阶段（`tiling` / `compile`）。
- `expected_outcome`：预期结果，负向用例均为 `REJECT`；kernel 无公开错误码，故 `expected_code` 为 `null`。
- `known_gap`：已知测试构造缺口。`known_gap=true` 表示当前 CSV 无法真正构造出该非法条件，条目只记录
  缺口，既不计为通过也不计为不匹配（`gap_reason` 说明原因）。校验脚本保留该机制，但当前清单中没有
  `known_gap` 条目，所有负向条目均可实际构造并校验。

结果 CSV 的 `<mode>_precision` 若为 `INVALID_TILING`、`DYN_COMPILE_FAILURE`、`CST_COMPILE_FAILURE`、
`BINARY_MATCH_FAILURE`、`MANUAL_COMPILE_FAILURE`（见清单 `accepted_status_default`），视为符合“预期拒绝”；
`DYN_OFF` / `CST_OFF` / `BIN_OFF`、空值或缺失列表示该模式未执行，跳过检查。

校验脚本（纯标准库）：

```shell
cd /data/g00633811/workspace/code/ops-nn/foreach/foreach_lerp_list/tests/st/testcases
python3 check_negative_expectations.py \
  --manifest ttk_kernel_foreach_lerp_list_l2_negative_expectations.json \
  --result /path/to/result.csv [--modes dyn,cst,bin]
```

逐条输出 `OK/GAP/MISMATCH/MISSING` 与汇总；存在 `MISMATCH` / `MISSING` 时退出码 1，`GAP` 只告警不失败。

需要留意的条目：

- `foreach_lerp_list_l2_neg_dtype_int32`：int32 不在已注册 dtype 内，当前由 codegen（FATBIN 链接找不到
  `.o`）失败拒绝，结果为 `DYN_COMPILE_FAILURE`。属“结果符合预期、机制非显式校验”。
- `foreach_lerp_list_l2_neg_out_smaller`：已修复。arch35 tiling 校验 y 元素数必须等于 x1，out_smaller
  现于 tiling 阶段被拒绝（结果为 `INVALID_TILING`），不再是 `known_gap`。

### 空指针场景

TTK CSV 无法表达 NULL 列表指针或 NULL 成员，`161001` / 成员 `161002` 只能由 API 级 host 探针覆盖，
见 expectations JSON 的 `nullptr_cases`；不要用 `(0,)` 空 Tensor 代替空指针。

### 符号位与特殊值

`±0.0` 用例用于声明符号边界；公开文档未规定零的符号结果，`remark` 标注为 exploratory，数值容差比较下
+0.0 与 -0.0 视为相等，符号需由能区分符号位的比较方式验证。次正规数已用区间用例 `*_subnormal` 覆盖（fp32
`(1.4e-45, 1.1754944e-38)`、fp16 `(5.96e-8, 6.1035156e-5)`、bf16 `(9.18e-41, 1.1754944e-38)`），
其中 aclnn 三种 dtype 已在 L1 建立功能层覆盖（L2 同名用例保留）；weight 的正/负零由
`*_signed_zero_weight_{pos,neg}` 区分；精确符号零由补充用例 `*_binary_signed_zero_*` 在
`--compare binary` 下验证；NaN/Inf 已通过 `input_data_ranges` 的 `inf`/`nan` 字面值覆盖
（`*_special_*`），详见“报告问题清单补充用例（FR-03～FR-09）”。

## 非连续用例

位于 `ttk_aclnn_foreach_lerp_list_l2_st.csv`（`testcase_name` 含 `_nc_`）以及
`ttk_aclnn_foreach_lerp_list_l1_st.csv` 的 `_l1_nc_*`，通过
`tensor_storage_shapes` / `tensor_view_offsets` / `tensor_view_strides` 表达非连续视图。

- **rank2 正 stride**：L1 4 条（全非连续、x1+out、仅 x1、非零 offset）+ L2 8 条（全非连续、offset、
  transpose、fp16/bf16、list2、仅 out、仅 x1）。
- **rank≥3 slice / asstrided**：`aclnnForeachLerpList_l2_nc_rank3_slice`，四个张量 view `(2,3,4)`、
  storage `(2,4,6)`、stride `(24,6,1)`，验证高维异步长视图的读入与 ViewCopy 写回。
- **0-stride 展开（broadcast）**：`aclnnForeachLerpList_l2_nc_x1_broadcast_zero_stride`，仅只读输入 x1 使用
  view `(2,3)` / storage `(3,)` / stride `(0,1)`，x2/weight/out 保持 `(2,3)`、stride `(3,1)` 的显式连续视图；
  可写 out 不使用 0-stride broadcast。

## GEIR 动态 shape

`ttk_geir_foreach_lerp_list_l1_dynamic_st.csv` 在 kernel 表头基础上带 `dyn_input_shapes` 列，使用 `-1`/`-2`。

## 已知限制

- **out 与 x1 shape 严格相等（已定契约）**：公开契约要求 `out[i].shape == x1[i].shape`，aclnn `CheckShape` 使用 `OP_CHECK_SHAPE_NOT_EQUAL`，图推导同样要求严格相等。元素数偏大、偏小或 out 为空都会在 `aclnnGetWorkspaceSize` 被 `161002` 拒绝，已有负向用例覆盖：`aclnnForeachLerpList_l2_neg_out_smaller`（元素数更少）、`aclnnForeachLerpList_l2_neg_out_greater`（元素数更多，out `{2,5}` vs x1 `{2,4}`）与 `aclnnForeachLerpList_l2_neg_out_zero`（空 out）。
- kernel 侧 256 上界与 0-8 维上限已由 operator README 公开，kernel 无公开错误码，超限按 tiling 失败记录。
- int64 索引分支（单成员元素数 > 2^31）与 4GiB 逻辑字节附近容量边界无声明级用例。
- **Inf/NaN 取值（已补齐）** —— `input_data_ranges` 由 TTK 的 `shapelike_float_signed_nested` 解析器解析，支持 `inf` / `-inf` / `nan` 字面值并分别转为 `float("inf")` / `float("-inf")` / `float("nan")`，因此可直接注入特殊值。补充用例 `*_special_nan_input*`、`*_special_nan_weight*`、`*_special_inf_result*`、`*_special_inf_sub_nan*` 已覆盖 NaN 传播、Inf 结果与 Inf-Inf=NaN，原“CSV 无法注入”的 GAP 结论予以纠正。
- **GAP：1 ULP / 舍入中点定向取值** —— 无法表达原因：`input_data_ranges` 只声明区间，随机填充无法把样本精确落在相邻浮点数中点或 1 ULP 邻域，因而不能定向检验舍入方向。应改用：新增逐元素值字段或专用值注入，由 golden 精确构造 ULP 邻域输入。
- **GAP：空指针 161001/161002** —— 无法表达原因：CSV 只能描述非空 tensor，无法表达 NULL 的 TensorList 指针或 NULL 成员；`(0,)` 空 Tensor 与空指针语义不同，不能替代。应改用：API 级 host 探针（见 expectations JSON 的 `nullptr_cases`）。
- **GAP：GEIR 通路负向用例** —— 无法表达原因：GEIR CSV 无“预期拒绝 / 预期错误码”字段，`--validate` 仅校验结构，无法声明某组动态 shape 应被拒绝。应改用：扩展 GEIR CSV 的预期拒绝字段，或由图级 / API 级校验用例覆盖。

## 校验命令

```shell
cd /data/g00633811/workspace/code/ops-test-kit
python3 -m ttk kernel -i <kernel csv> --validate
python3 -m ttk aclnn  -i <aclnn csv>  --validate
python3 -m ttk geir   -i <geir csv>   --validate
```

## 报告问题清单补充用例（FR-03～FR-09）

针对 `ForeachLerpList-board-kernel-*` 验证报告问题清单中的用例缺陷条目补充用例，文件为
`ttk_kernel_foreach_lerp_list_l2_defect_supplement_st.csv`（kernel，31 条）、
`ttk_aclnn_foreach_lerp_list_l2_defect_supplement_st.csv`（aclnn，18 条），
machine-readable 预期见 `ttk_defect_supplement_expectations.json`（49 条）。

| FR | 用例名前缀 / 文件 | 判据与预期 |
|---|---|---|
| FR-03 | kernel：`foreach_lerp_list_l2_neg_out_smaller` 已可直接构造（arch35 tiling 校验 y 元素数必须等于 x1，`ttk_kernel_foreach_lerp_list_l2_st.csv`）；同元素数不同 shape 因 TTK 会按 golden shape 替换输出（见报告 `ttk.log:694`）在 kernel 侧仍不可构造，由 aclnn 承载：`aclnnForeachLerpList_l2_neg_out_smaller`（既有，元素数偏小，`ttk_aclnn_foreach_lerp_list_l2_st.csv`）与 `aclnnForeachLerpList_l2_neg_out_same_numel_diff_shape`（新增，同元素数不同 shape，aclnn 补充文件） | kernel 为 tiling `INVALID_TILING`（无公开错误码）；aclnn 为 `aclnnGetWorkspaceSize` 返回 `161002 ACLNN_ERR_PARAM_INVALID`；out 与 x1 严格同形 |
| FR-04 | `ttk_defect_supplement_expectations.json`（按 `testcase_name` 索引全部 49 条补充用例） | 提供 machine-readable 的 `stage` / `expected_outcome` / `expected_code`；`REJECT` 用例中 aclnn 为 `161002`，kernel 为 tiling 阶段拒绝且无公开错误码 |
| FR-05 | kernel：`foreach_lerp_list_l2_neg_weight_{dtype,shape,rank,listlen}_mismatch`；aclnn：`aclnnForeachLerpList_l2_neg_weight_{dtype,shape,listlen}_mismatch`（均在各自补充文件） | weight 单独与 x1/x2 的 dtype/shape/rank/listlen 不一致时拒绝；kernel 为 tiling `REJECT`（无公开错误码），aclnn 为 `161002` |
| FR-06 | aclnn：`aclnnForeachLerpList_l2_neg_format_fractal_z_3d`、`aclnnForeachLerpList_l2_neg_format_nc1hwc0` | 仅支持 ND，私有格式 `FRACTAL_Z_3D` / `NC1HWC0` 在 `aclnnGetWorkspaceSize` 返回 `161002` |
| FR-07 | kernel：`foreach_lerp_list_l2_binary_signed_zero_{x1x2_neg,weight_neg,weight_pos}_{f32,f16,bf16}`；aclnn：`aclnnForeachLerpList_l2_binary_signed_zero_weight_neg_{f32,f16,bf16}` | **必须使用 `--compare binary`**：cross_check 数值判据把 `+0.0` 与 `-0.0` 视为相等，无法验证符号位；期望 `SIGN_BIT_EQUAL` |
| FR-08 | kernel：`foreach_lerp_list_l2_special_{nan_input,nan_weight,inf_result,inf_sub_nan}_{f32,f16,bf16}`；aclnn：`aclnnForeachLerpList_l2_special_{nan_input,inf_result}_{f32,f16,bf16}` | 依赖 `input_data_ranges` 的 `inf`/`nan` 字面值支持（`shapelike_float_signed_nested` 转为 `float("inf")`/`float("nan")`）；NaN→NaN、Inf 传播、`Inf-Inf=NaN` 按数值等价比较 |
| FR-09 | kernel：`foreach_lerp_list_l2_overflow_{f32,f16,bf16}_{pos_to_neg,neg_to_pos}`；aclnn：`aclnnForeachLerpList_l2_overflow_{f32,f16,bf16}_pos_to_neg` | `x1=+max、x2=-max、weight=0.5`，`x2-x1` 上溢为 `∓inf`；按数值等价（Inf 感知）比较 |

说明：

- FR-03 中 kernel 侧 out 元素数偏小已由 arch35 tiling（y 元素数必须等于 x1）拒绝，可直接构造；同元素数不同 shape 因 TTK 会用 golden shape 替换声明输出仍无法在 kernel 侧构造，相关用例由 aclnn 承载。
- FR-04 的预期不可从 CSV 自身机检，统一由 `ttk_defect_supplement_expectations.json` 提供。
- FR-07 若使用默认 cross_check，负零会与正零判等，必须显式 `--compare binary`。
- FR-08 的 NaN/Inf 用例不再属于 GAP，其可行性依赖 `input_data_ranges` 的 `inf`/`nan` 字面值解析。
