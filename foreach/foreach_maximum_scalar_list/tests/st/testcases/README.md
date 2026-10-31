# ForeachMaximumScalarList TTK 用例集（tests/st/testcases）

本目录汇总 `operator-artifacts/cannbot-simt/ForeachMaximumScalarList/deliverables/testcase`
下的用例，按 **kernel / geir / aclnn / e2e** 四个维度整理，并按 L1/L2 分层。
全部文件均为 TTK 可直接消费的格式，且已通过对应子命令的 `--validate`。

## 文件清单

| 维度 | 层级 | 文件 | 条数 | 来源/用途 |
|---|---|---|---:|---|
| kernel | L0 | `ttk_kernel_foreach_maximum_scalar_list_l0_st.csv` | 25 | 补充：单因子核心功能/极值/次正规/符号零 |
| kernel | L1 | `ttk_kernel_foreach_maximum_scalar_list_l1_st.csv` | 148 | `03_..._blackbox_l1_tse.csv` |
| kernel | L1 | `ttk_kernel_foreach_maximum_scalar_list_l1_curated_st.csv` | 100 | `03_..._blackbox_tse.csv`（idx 0-99） |
| kernel | L1 | `ttk_kernel_foreach_maximum_scalar_list_l1_supplement_st.csv` | 35 | 补充：rank0/6/7/8、list256、大 shape、核数/轮次边界、mixed empty/non-empty |
| kernel | L2 | `ttk_kernel_foreach_maximum_scalar_list_l2_st.csv` | 240 | `03_..._blackbox_l2_tse_fix.csv` |
| kernel | L2 | `ttk_kernel_foreach_maximum_scalar_list_l2_negative_st.csv` | 12 | 补充：单因素负向（dtype/length/rank/out/format） |
| geir | L0 | `ttk_geir_foreach_maximum_scalar_list_l0_st.csv` | 25 | kernel L0 的 GEIR 动态伴生 |
| geir | L1 | `ttk_geir_foreach_maximum_scalar_list_l1_dynamic_st.csv` | 148 | `03_..._blackbox_l1_tse_geir.csv` |
| geir | L1 | `ttk_geir_foreach_maximum_scalar_list_l1_curated_dynamic_st.csv` | 100 | `03_..._blackbox_tse_geir.csv`（idx 0-99） |
| geir | L1 | `ttk_geir_foreach_maximum_scalar_list_l1_supplement_dynamic_st.csv` | 36 | kernel L1 补充的 GEIR 动态伴生（含 mixed empty/non-empty） |
| geir | L2 | `ttk_geir_foreach_maximum_scalar_list_l2_st.csv` | 240 | `03_..._l2_tse_geir.csv` |
| aclnn | L0 | `ttk_aclnn_foreach_maximum_scalar_list_l0_st.csv` | 20 | 补充：单因子核心功能/极值/次正规/符号零 |
| aclnn | L1 | `ttk_aclnn_foreach_maximum_scalar_list_l1_st.csv` | 26 | `aclnn_..._fix.csv` |
| aclnn | L1 | `ttk_aclnn_foreach_maximum_scalar_list_l1_supplement_st.csv` | 49 | 补充：rank0/5-8、list256、大 shape、double 标量、NaN/Inf/±0、非连续 |
| aclnn | L2 | `ttk_aclnn_foreach_maximum_scalar_list_l2_st.csv` | 15 | 补充：负向（161002/561002，含 out 更大） |
| e2e | L1 | `ttk_e2e_foreach_maximum_scalar_list_l1_st.csv` | 20 | `torch_..._fix.csv` |

合计 **1239** 条：kernel 560、geir 549、aclnn 110、e2e 20。

## 接口差异与用例表达

`ForeachMaximumScalarList` 的输入为 `x`（DYNAMIC TensorList）+ `scalars`，但不同链路的表达方式不同：

| 维度 | `scalars` 表达 | 说明 |
|---|---|---|
| kernel / geir | 普通输入张量，shape `(list_len,)` | `input_shapes = ((x0, x1, ...), (n,))`，dtype 为 `float32`（x 为 fp16/fp32/bf16）或 `int64`（x 为 int32） |
| aclnn | `attributes = {'scalars': [...]}` + `scalar_dtypes` | 对应 `aclScalarList` 主机侧标量列表 |
| e2e | `attributes = {'scalars': [...]}` | 对应 `torch._foreach_maximum(x, scalars)` |

kernel/geir 的 `scalars` 长度必须与 `x` 的列表长度一致，`y` 与 `x` 同形同 dtype。

## 本轮整理所做的转换

1. **TensorList dtype 嵌套修正**：`l1_tse` / `l1_tse_geir` / `l2_tse_geir` 中列表长度 > 1 的用例
   把 dtype 写成扁平形式（如 `('float16','float16','float32')`），TTK 会判为
   `CASE_FIELD_AMBIGUOUS`。统一改为按输入嵌套（如 `(('float16','float16'), 'float32')`），
   与 `l2_tse_fix` 保持一致。仅 `input_dtypes` 一列发生变化。
2. **curated 黑盒用例转 kernel/geir 格式**（`*_curated_*`）：源文件把 `scalars` 放在
   `attributes` 中且缺少 `scalars` 输入，kernel/geir 校验会报 `INPUT_COUNT_MISMATCH`。
   转换内容：
   - 由 `attributes['scalars']` 生成 `scalars` 输入张量，补全 `input_shapes` / `input_dtypes` /
     `input_formats` / `input_ori_*`（geir 另补 `dyn_input_shapes`）；
   - 标量取值写入 `input_data_ranges` 的必现值位（`(min, max, v1, v2, ...)`），保证
     NaN / ±Inf / 边界值 / ±0 等原始取值仍会出现；
   - `testcase_name` 改为 `foreach_maximum_scalar_list_bb_curated_l1_<idx>` 以避免与
     `l1_tse` 重名；`remark` 加 `[curated-blackbox]` 前缀保留原描述。
3. **aclnn / e2e 取 `_fix` 版本**：`aclnn_*_fix.csv`（补 `scalar_dtypes`）与
   `torch_*_fix.csv`（`api_name` 由 `torch._foreach_maximum.ScalarList` 改为
   `torch._foreach_maximum`）。原始未修复版本与 `*_result.csv`（含上板精度/性能列）未纳入。
4. **剔除 expand 子集**：`blackbox_tse.csv` / `blackbox_tse_geir.csv` 的 idx 200-299
   （`expand-*`）声明 `x` 列表长度与 `scalars` 长度不一致（100 条中 79 条不相等），
   违反算子“列表长度一致”契约，且与第三方 golden 语义不符，未纳入。

## 覆盖要点

- dtype：`float16` / `float32` / `bfloat16` / `int32`，`scalars` 对应 `float32` / `int64`。
- 列表长度：1/2/3/5（`l1/l2_tse`），curated 补充 4/5/8/16/32/64/128。
- shape/rank：标量 `(1,)`、rank 1~5、异构 shape 混合、零元素 `(0,)`、大 shape（`512x1024`、`100000`）。
- 数值：常规区间、极值（fp16 ±65504、fp32 ±3.4e38、bf16、int32 全范围）、±0、次正规数、`inf` / `nan`
  （`input_data_ranges` 的 `inf` / `nan` 字面值）。
- geir：带 `dyn_input_shapes` 的动态 shape（`-1` / `-2`）。

## 精度容差

CSV 中的 `precision_tolerances` 沿用来例原有取值；默认 `--compare mixed` 下实际容差由
`tests/assets/golden.py` 的 `TestSpec.tolerance` 决定：所有 dtype（fp16/fp32/bf16/int32）均使用
`binary_equal`（bit 级精确，rtol=0/atol=0），与交付 SE/MDE 的 numerical_tolerance 一致。

## 校验

```shell
cd /data/g00633811/workspace/code/ops-test-kit
python3 -m ttk kernel -i <kernel csv> --validate
python3 -m ttk geir   -i <geir csv>   --validate
python3 -m ttk aclnn  -i <aclnn csv>  --validate
python3 -m ttk e2e    -i <e2e csv>    --validate
```

本轮 16 个 CSV 文件校验结果：全部 `0 invalid`（另有 2 个负向期望 JSON）。

## 已知限制

- **kernel/GEIR 通路无法表达 per-member 混合 dtype**：kernel/GEIR 通路的 op IR 对一个动态输入（tensor list）
  只能带一个 dtype，无法表达成员间混合 dtype。因此 `ttk_kernel_..._l2_negative_st.csv` 中
  `_x_dtype_mixed`、`_x_dtype_mixed_bf16` 两条已置 `is_enabled=FALSE`，并在 remark 标注
  `[VALUES-ORACLE-007]`；混合 dtype 的拒绝由 aclnn 负向用例覆盖（源码 aclnn 与 arch35 tiling 均有 dtype 一致性校验）。
  此前 kernel 模式下的 50% mismatch 是框架构造 dtype 折叠的伪像（第二块 fp16 数据被按 bf16 读取），
  并非算子缺陷。
- **kernel 通路无法表达 out list 长度 / out dtype 的负例**：TTK 在进入 tiling 前会把输出补齐成与 `x` 相同的个数与 dtype，
  因此 `ttk_kernel_..._l2_negative_st.csv` 中 `_neg_out_list_shorter`（输出被补齐为 `tensorCount=2`，tiling 的输出个数校验
  不会触发）与 `_neg_out_dtype_mismatch`（输出被折叠成 `x` 的 dtype，tiling key=0/FLOAT，y dtype 校验不会触发）
  在 kernel 通路不可表达，两条已置 `is_enabled=FALSE` 并标注 `[VALUES-ORACLE-008]`；对应校验由算子 tiling 保证
  （输出个数校验与输出 dtype 校验），aclnn 侧亦有负向用例覆盖。
- **kernel 通路无法表达 scalars 长度不一致的负例**：TTK 在进入 tiling 前会把 `scalars` 长度归一化为 `x` 的 tensor 个数，
  因此 tiling 的 `scalars` length 校验不可达。`ttk_kernel_..._l2_negative_st.csv` 中 `_neg_scalars_len_mismatch`
  在 kernel 通路不可表达，已置 `is_enabled=FALSE` 并标注 `[VALUES-ORACLE-009]`；该负向由 aclnn 负向用例
  `aclnnForeachMaximumScalarList_l2_neg_scalars_len_mismatch` 覆盖。
- kernel/geir 无法表达 NULL 的列表指针或 NULL 成员，`161001` / 成员 `161002` 需由 API 级 host 探针覆盖。
- TTK CSV 无法声明“预期拒绝/预期错误码”，负向预期需另配 machine-readable 清单。
- curated 用例的 `scalars` 通过区间必现值注入，取值集合可保证出现，但逐元素顺序不保证与原
  `attributes` 完全一致；golden 以实际输入计算，结果判定不受影响。

## 补充用例（针对 st-review 27 条 P2 findings）

来源：`ForeachMaximumScalarList-st-review-20261028-071629/artifacts/final-report.md`。

| 补充方向 | 文件 | 对应 finding |
|---|---|---|
| L0 缺失 | `*_l0_st.csv`（kernel/geir/aclnn） | STRUCT-F5 |
| 负向用例缺失 | `ttk_kernel_..._l2_negative_st.csv`、`ttk_aclnn_..._l2_st.csv`（含 `neg_int32_float_scalars`：int32 x + float 标量 → 161002；`neg_x_dtype_mixed_bf16`：bf16/fp16 混合 dtype 负例，kernel 侧已置 `is_enabled=FALSE`，由 aclnn 覆盖，见“已知限制”） | FMT-EXC-F1/F2、STRUCT-F1/F4、ST-DTYPE-01 |
| rank 0 与 rank 5-8 | `*_l1_supplement_*.csv` 的 `_rank0_*` / `_rank5..8_*` | STRUCT-F2、shape-layout F2 |
| TensorList 长度 256 / 257 | `_list256_*` 正例、`_neg_list257` 负例 | STRUCT-F4、impl-list-length-256 |
| 大 Shape 与容量 | `_large_1m/_4m/_16m_*/_gt16m_*` | shape-layout F3 |
| 次正规数 | `_subnormal_*`（固定次正规值） | VO-01、VO-06 |
| max(+0,-0)=+0 平局 | `_signed_zero_*`；aclnn 每种 dtype（fp32/fp16/bf16）双向 ±0 组合（`_pos_neg` / `_neg_pos`） | VO-02 |
| dtype 极值固定值 | `_extreme_*`（含 `_extreme_fp32_neginf`：x 固定 `-inf`；`_extreme_bf16_negmax`：aclnn bf16 最负有限值）、`_scalar_int32_min/max` | VO-03、VO-06 |
| VO-03：DOUBLE 标量上溢 | `ttk_aclnn_..._l1_st.csv` 的 `aclnnForeachMaximumScalarList_f32_08` 的 `scalar_dtypes` 已由 float32 改为 float64，`1e308` 作为合法的 DOUBLE 标量上溢为 `+inf` 的边界见证 | VO-03 |
| 标量 NaN/±Inf/-0、DOUBLE 标量 | `_scalar_nan/inf/neginf_*`、`_double_scalar_*`（含 `_double_scalar_nan`、`_double_scalar_inf`、`_double_scalar_neginf`） | STRUCT-F3、VO-05、ST-DTYPE-02 |
| aclnn 非连续布局 | `_nc_all/_nc_x_only/_nc_out_only/_nc_offset/_nc_transpose/_nc_rank3_slice` | shape-layout F1 |
| 核数与轮次边界 | `_core_4096/8192/65536`、`_round_1024/2048`、aclnn `_core_1105/1688/2113` | impl-kernel-core-growth、impl-kernel-round-boundary、impl-aclnn-multicore |
| int64 标量越界歧义 | 既有 `bb_l1_97/99/112/114`、`bb_l2_53/55/112/114/193/195` 的 scalars 范围收窄为 int32 范围 | VO-04 |

负向预期以 machine-readable JSON 为准：
- `ttk_kernel_foreach_maximum_scalar_list_l2_negative_expectations.json`（kernel 无公开错误码，`expected_code=null`，`stage` 为 tiling/compile）
- `ttk_aclnn_foreach_maximum_scalar_list_l2_negative_expectations.json`（161002 ACLNN_ERR_PARAM_INVALID / 561002 ACLNN_ERR_INNER_TILING_ERROR）

aclnn 负例的 expected_code 以 aclnnGetWorkspaceSize 前置校验的实际拦截为准（大多为 161002）；文档声明为 561002 但实现前置返回 161002 的条目在 JSON 中以 doc_expected_code/doc_impl_conflict 标注，属算子文档与实现不一致，非用例缺陷。

aclnn `out` 必须与 x 同形；`out` 更大已作为负例 `l2_neg_out_larger` 覆盖（文档与实现统一为同形）。少于 x 仍按负例覆盖（文档 561002 / 实现前置实际 161002，见上条说明）。

非连续用例通过 `tensor_storage_shapes` / `tensor_view_offsets` / `tensor_view_strides` 表达；可写 out 不使用 0-stride broadcast。

GEIR 伴生用例已同步收窄（共 10 行）：`ttk_geir_foreach_maximum_scalar_list_l1_dynamic_st.csv` 的 `bb_l1_97/99/112/114` 与 `ttk_geir_foreach_maximum_scalar_list_l2_st.csv` 的 `bb_l2_53/55/112/114/193/195`。VO-04 的语义为“int32 输出 + int64 标量可能超出 int32 → 期望结果未由公开资料固定”，与 `x` 取值区间无关，故 kernel 侧 10 行、GEIR 侧 10 行（与 kernel 一一对应，合计 20 行）全部收窄至 int32 范围。

### 仍保留的 GAP

- **空 TensorList（x->Size()==0）**：aclnn 有早返回分支但公开文档未规定期望返回，仍无公开语义，保留 GAP，未补用例（impl-aclnn-empty-list-undefined）。
- **非 ND 格式拒绝契约**：文档未给出 kernel 侧拒绝码/阶段；仅补 1 条 FRACTAL_NZ kernel 负例并在 remark 标注无公开错误码（FMT-EXC-F4）。
- **e2e/Torch 用例**：`st-review` 仅支持 kernel/aclnn（+GEIR），e2e 20 条不在评审范围。
- **非连续 out-only（已核实）**：用例 README 曾写“写侧排除 broadcast”，aclnn 文档标注 out 支持非连续；按文档补 `nc_out_only` 正例。已核实 aclnn 支持非连续 out，重编 op_api 后 6 条 nc 用例全部 PASS（此前 FAIL 系旧 SO 导致，非算子/用例缺陷）。
- **out 更大（已解决）**：aclnn 文档已统一为“out 必须与 x 同形”，实现 `aclnn_foreach_maximum_scalar_list.cpp` 的 OP_CHECK_SHAPE_NOT_EQUAL 与文档一致；原 `l1_sup_out_larger` 正例已删除，改由负例 `l2_neg_out_larger` 覆盖（预检返回 161002），文档与实现口径统一，冲突关闭。
- **图模式（GEIR）非连续用例**：现有 geir CSV 仅有 `dyn_input_shapes` 等字段，无 `tensor_storage_shapes/tensor_view_offsets/tensor_view_strides`，TTK 无法构造非连续输入/输出；图模式的非连续支持由算子原型 `AutoContiguous` 在框架层处理，本次未做上板实证，保留 GAP。

## 第二轮补充（ForeachMaximumScalarList-st-review-20261029-005707）

来源：`ForeachMaximumScalarList-st-review-20261029-005707/artifacts/final-report.md`。本轮同时修正上一轮遗留的不可计算用例。

| 方向 | 变更 | 对应 finding |
|---|---|---|
| 标量越界修正 | kernel/geir `bb_l1_5`、`bb_l1_7`、`bb_l1_40`、`bb_l1_42`、`bb_l1_125`、`bb_l1_127`、`bb_l2_5`、`bb_l2_7`、`bb_l2_164`、`bb_l2_166` 及 aclnn `f32_08` 的 scalars 收窄到 x dtype 可表示范围（fp16 ±65504、bf16 ±3.38e38、fp32 max），remark 标注 [VALUES-ORACLE-001] | VALUES-ORACLE-001 |
| 符号零断言修正 | kernel/aclnn 7 条 `*_signed_zero_*neg_pos`/`l0_fp16_signed_zero` 的 remark 改为“平局零符号未公开定义、torch golden 返回 -0.0、tol=0 不可区分，符号保持不在验证范围” | VALUES-ORACLE-002 |
| aclnn 单成员 1024 元素 | 新增 `aclnnForeachMaximumScalarList_l1_sup_round_1024_fp32` | F-IMPL-003 |
| GEIR 未知秩解析为 rank0 | 新增 `foreach_maximum_scalar_list_l1_sup_rank0_dyn_unknown`（dyn=(-2,)，运行期 ()） | F-GEIR-UNKNOWN-RANK-RANK0 |
| aclnn out 大于 x 的 golden | `AclnnForeachMaximumScalarListSpec.golden` 支持 out 元素数大于 x 时只写前 x 个元素并返回整个 out（尾部保持调用方初值），使既有 `l1_sup_out_larger` 可计算（该正例已在“out 与 x 同形”口径统一后删除，改为负例 `l2_neg_out_larger`） | VALUES-ORACLE-004 |
| 返回码分歧登记 | 负数期望 JSON 明确 baseline=implementation_observed，保留 doc_expected_code | st-fmt-exc-01 / ST-STRUCT-001 / VALUES-ORACLE-003 |

仍不可表达/未补：

- kernel 路由 y 元素数大于 x：TTK kernel 按声明的 output_shapes 整块比对且 kernel 只写 x 个元素，尾部无公开语义也无 golden，无法构造可计算正例；已报 ST-STRUCT-002 / VALUES-ORACLE-004 / F-IMPL-002，等待 README 与 SE spec（第43行要求等 shape）口径澄清。
- 空指针负例（161001）：TTK CSV 无 null 字段，`ttk_aclnn_..._l2_negative_expectations.json` 的 `nullptr_cases` 已登记，仍需 host 探针覆盖（st-fmt-exc-02）。
- 容量上界（int32 索引 / 4G 元素 / 4GiB）：公开资料未给上限，保留 GAP（capacity-boundary-declarations-absent）。
- kernel rank9 拒绝依据：kernel README 未声明维度上限，`ttk_kernel_..._l2_negative_expectations.json` 已为 `l2_neg_rank9` 登记 `basis`（SE spec rank_range [0,8]）并保留 REJECT；若产品确认 kernel 无维度上限，应改为探索性输入（st-fmt-exc-03）。
