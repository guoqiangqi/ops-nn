# spec-to-design 输入包：04-quality-plan

算子：`l2_normalize`

请只生成以下 DESIGN.md 章节：

- `## 4. 性能优化`
- `## 5. 风险评估`
- `## 6. 交付件清单`
- `## 7. 迭代规划`
- `## 8. Design Contract`

规则：
- 必须使用简体中文。
- 必须使用模板摘录中的 `##` 标题，标题文字不可改名。
- 只能使用本输入包中的 spec 切片、需求摘要和模板摘录。
- 不要包含文档标题；只返回指定章节 markdown。
- 不要保留模板说明性文字或占位符。
- 对无法从 spec 或需求确认的信息，写"待补充/需回到 spec-generation 修订"，不要编造。
- API 支持状态必须来自可信来源；如果本输入包没有验证证据，只能写"待验证"。
- **必须阅读「参考材料」中列出的所有文件**，将其中的设计模式、避坑指南、API 约束应用到本章节内容中。

## 参考材料（必须阅读）

所有 `patterns.md` 位于本 skill 的 references/ 下。**必须先逐个 Read 阅读**，再根据各 `patterns.md` 内部的相对路径**继续 Read 阅读二级文件**。所有设计模式、API 约束、避坑指南必须取自这条完整路径，禁止跳过任何一层直接动笔。

### 条件范式路由（paradigm_groups combination — 分区激活）

本算子按属性值激活不同范式子集，每个分区对应一套独立的 Kernel 模板。
请为每个分区分别 Read 对应的 patterns.md，并在 §3.2 模板划分总览中按分区规划 TilingKey。

#### 分区：axis={"[]"}

- 激活范式：`['Elementwise']`
- 参考材料：
  - /workspace/cannbot-skills/ops/ascendc-tiling-design/references/elewise/patterns.md

#### 分区：axis={"non_empty"}

- 激活范式：`['Reduction', 'Broadcast']`
- 参考材料：
  - /workspace/cannbot-skills/ops/ascendc-tiling-design/references/reduction/patterns.md
  - /workspace/cannbot-skills/ops/ascendc-tiling-design/references/broadcast/patterns.md

### ⛔ 横向组合强制约束（检测到 2 条不同计算流）

本算子 paradigm_routing 各分区激活了不同的范式子集 = 2 条不同的计算流（对应 spec.yaml `op.paradigm_groups` 的 `kind: combination` 横向组合）。一个算子只有**一个 kernel 入口**，多条计算流必须在同一入口经 TilingKey 分发。

**分区 → 分区选择维度取值映射**（首字段 `partition` 的取值）：

- `axis={"[]"}` → partition = PARTITION_ELEMENTWISE
- `axis={"non_empty"}` → partition = PARTITION_REDUCTION

生成 §3.2 模板划分 / TilingKey 声明 与 §3.5 Kernel 入口时**强制**：

1. **必须生成【完整】的统一 `ASCENDC_TPL_ARGS_DECL` 定义**：第一个参数固定为"分区选择维度"字段 `partition`（kernel 入口最先读它决定走哪条流），其后接全部子模板字段（isEmpty/isGroup 等按各分区 patterns.md 完整枚举）。**字段必须填全，禁止省略、禁止 `// ...` 占位**。分区选择维度统一使用 `ASCENDC_TPL_UINT_DECL`（位宽 `ASCENDC_TPL_8_BW`，模式 `ASCENDC_TPL_UI_LIST`）。**禁止**为每条流各写独立 DECL，**禁止**声明多个 kernel 入口。
2. **必须生成【完整】的统一 `ASCENDC_TPL_SEL`**，枚举**全部** TilingKey 组合（所有分区 × 所有子模板），每条 `ASCENDC_TPL_ARGS_SEL` 首先用 `partition` 取值标注所属分区；**不适用于当前分区的参数取固定默认值**。
3. dtype 不进 TilingKey（编译期 DTYPE_X 实例化）。
4. **单 Kernel 入口（§3.5）取 TilingData 必须用"未注册 struct"模式**：因每条计算流的 TilingData struct 不同（无法注册单个 struct），入口必须：
   - 首行 `REGISTER_NONE_TILING;`（**禁止** `REGISTER_TILING_DEFAULT` / `REGISTER_TILING_FOR_TILINGKEY`，且与二者**不可混用**）
   - 仅可配 `GET_TILING_DATA_WITH_STRUCT`（**禁止** `GET_TILING_DATA`）
   - `GET_TILING_DATA_WITH_STRUCT(<该流 TilingData struct 名>, tilingData, tiling)` 必须放在**每个 `if constexpr (partition == PARTITION_X)` 分支内**，按该流 struct 类型分别取（编译期依赖 partition，分支外不可一次性取）；struct 名取自各流 §3.3 的 TilingData 定义
   - 入口模板参数顺序与 `ASCENDC_TPL_ARGS_DECL` 字段一致，首参为 `partition`

示例（2 条流，首字段 = 分区选择维度）：

```cpp
ASCENDC_TPL_ARGS_DECL(
    OpName,
    ASCENDC_TPL_UINT_DECL(partition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, PARTITION_ELEMENTWISE, PARTITION_REDUCTION),   // ⭐分区选择（首参）：入口最先读它分发到对应流
    // 其余子模板字段按各分区 patterns.md 完整填写（禁止省略）
);
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, PARTITION_ELEMENTWISE),   // 分区：axis={"[]"}
        // 该分区专属参数按 patterns.md 完整填写
        // 其他分区专属参数取固定默认值（如 ASCENDC_TPL_BOOL_SEL(isEmpty, 0)）
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, PARTITION_REDUCTION),   // 分区：axis={"non_empty"}
        // 该分区专属参数按 patterns.md 完整填写
        // 其他分区专属参数取固定默认值（如 ASCENDC_TPL_BOOL_SEL(isEmpty, 0)）
    ),
);
```

示例（2 条流，单 Kernel 入口取 TilingData）：

```cpp
template <uint32_t partition, ...>   // 首参 partition = 分区选择维度，字段顺序与 ASCENDC_TPL_ARGS_DECL 一致
__global__ __aicore__ void OpName(GM_ADDR /*inputs*/, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING;   // 用未注册的自定义 C++ TilingData（每流 struct 不同，不能注册单个）
    if constexpr (partition == PARTITION_ELEMENTWISE) {
        GET_TILING_DATA_WITH_STRUCT(<流0 的 TilingData struct 名>, tilingData, tiling);  // 分区：axis={"[]"}
        // 该分区计算体（内层按 isEmpty/group 子模板分发 + 实例化对应 Kernel 类并 Process）
    } else if constexpr (partition == PARTITION_REDUCTION) {
        GET_TILING_DATA_WITH_STRUCT(<流1 的 TilingData struct 名>, tilingData, tiling);  // 分区：axis={"non_empty"}
        // 该分区计算体（内层按 isEmpty/group 子模板分发 + 实例化对应 Kernel 类并 Process）
    }
}
```

## spec.yaml 切片

```yaml
op:
  name: l2_normalize
  version: "1.0"
  description: "Normalize x over axis using x / sqrt(max(sum(x^2), eps)); an empty axis list performs no reduction"
  category: ReductionComposite
  paradigms: [Reduction, Broadcast, Elementwise, NumericalStable, DynamicShape, FusedComposite]
  lifecycle: stable
  lifecycle_scope: "既有公共 GE IR/REG_OP 契约；不表示 Ascend950 新实现已达到稳定成熟度"
  lifecycle_rationale: >-
    canndev 与工作区 CANN 9.2.0 的内置 nn_batch_norm_ops.h 均已登记
    REG_OP(L2Normalize)，且两份权威头文件 SHA-256 同为
    df00078e0d897e31e45a89e9ee020f5fe9b5b5b5d2c56a2dd39fce3c33c4b2c4。
    因此 stable 只沿用既有公共 IR 契约的生命周期；950 Kernel/Host 是本次新增实现，
    其成熟度须由后续实现与验收单独判定。
  lifecycle_evidence:
    canndev_header: canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h
    installed_header: Ascend/cann-9.2.0/opp/built-in/op_graph/inc/nn_batch_norm_ops.h
    sha256: df00078e0d897e31e45a89e9ee020f5fe9b5b5b5d2c56a2dd39fce3c33c4b2c4
    symbol: REG_OP(L2Normalize)
  error_codes:
    - null_input
    - shape_mismatch
    - dtype_not_supported
    - attribute_value_out_of_range
    - internal_error
  error_code_scopes:
    public_operator_contract:
      [null_input, shape_mismatch, dtype_not_supported, attribute_value_out_of_range]
    non_normative_baseline_probe_only: [internal_error]
  platform_constraints:
    supported_chips: [Ascend950PR, Ascend950DT]
  paradigm_groups:
    - kind: combination
      paradigms: [Elementwise]
      switch: axis
      when: []
    - kind: combination
      paradigms: [Reduction, Broadcast]
      switch: axis
      when: non_empty

inputs:
  - name: x
    role: tensor
    dtype_set: [float16, float32]
    rank_range: [1, 8]
    layout: ND
    shape:
      symbolic: ["...x"]

attributes:
  - name: axis
    type: list[int64]
    default: []
    semantics: >-
      一个或多个归一化轴；负轴按 rank 转正。空列表不归约，
      此时 sum 项为逐元素 x^2。公开契约只承诺无重复轴列表。
    machine_constraint:
      kind: list_of_int_in_range_relative_to_rank
      target: x
      lower_inclusive: "-rank(x)"
      upper_exclusive: "rank(x)"
  - name: eps
    type: float32
    default: 0.0001
    semantics: >-
      平方和的逐元素下限，在 sqrt 内部生效。REG_OP 不限制值域，
      Host 不得额外施加 eps > 0 或有限值校验。

outputs:
  - name: y
    description: "L2 归一化结果；shape、dtype 和 ND format 与 x 相同"
    shape_rule_kind: numpy_expr
    shape_rule: |
      y.shape = x.shape
    dtype_rule_kind: numpy_expr
    dtype_rule: |
      y.dtype = x.dtype
    layout: ND
    aliasing: none

dtype_policy:
  promotion: same_as_first_input
  supported_combinations:
    - {inputs: {x: float16}, outputs: {y: float16}}
    - {inputs: {x: float32}, outputs: {y: float32}}
  accumulator_dtype: float32

broadcast:
  kind: none
  scope: external_tensor_inputs
  rationale: >-
    schema/validator v1 的 kind 用于输入 Tensor 之间的 broadcast；本算子只有一个
    Tensor 输入 x，因此按工具现行语义使用 none。非空 axis 路径中的 keepdims
    分母扩展属于算子内部 broadcast，由 internal_broadcast 与 composition 显式描述。
  internal_broadcast:
    required_when: "len(axis) > 0"
    source: denominator_keepdims
    target_shape: x.shape
    semantics: "在除法前沿归约轴把 keepdims 分母广播到 x.shape"

math_semantics:
  formula_kind: numpy_expr
  formula: |
    x_compute = x.astype(np.float32) if x.dtype == np.float16 else x
    axes = tuple(axis)
    square = x_compute * x_compute
    square_sum = np.sum(square, axis=axes, keepdims=True) if len(axes) > 0 else square
    denominator = np.sqrt(np.maximum(square_sum, eps))
    y_compute = x_compute / denominator
    y = y_compute.astype(x.dtype)

  applicability:
    structural_formula_scope: >-
      上述语句是 canndev 计算路径的结构分解；其中 np 只作为表达语法，不能据此
      推断 Ascend950 对 NaN/Inf、零分母或空 Tensor 的分类、传播和返回状态。
    locked_golden_domain:
      input_values: finite
      eps_values: finite
      compute_intermediates: "FP32 square 与 square_sum 均为有限值"
      denominator_condition: "np.maximum(square_sum, eps) > 0"
      tensor_shape: "rank 1..8 且所有维长度大于 0"
    outside_locked_golden_domain:
      status: pending_device_probe
      normative_result: unset
      automatic_golden_generation: forbidden
      resolution_rule: >-
        仅在 Ascend950PR/Ascend950DT 实测并经需求复审后，才能增加设备结果断言；
        TensorFlow/NumPy 在这些输入上的结果不得充当设备 Golden。

  reference_oracle:
    framework: tensorflow
    composition:
      - id: x_fp64
        api: tensorflow.cast
        args: [x]
        kwargs: {dtype: float64}
      - id: y_fp64
        api: tensorflow.math.l2_normalize
        args: [x_fp64]
        kwargs: {axis: "${attr.axis}", epsilon: "${attr.eps}"}
    output: y_fp64
    available_for_dtype: [float16, float32]
    absent: false
    applicability: math_semantics.applicability.locked_golden_domain
    outside_applicability: forbidden_for_golden

  pending_device_probes:
    governance:
      status: pending_device_probe
      target_chips: [Ascend950PR, Ascend950DT]
      normative_result: unset
      automatic_golden_generation: forbidden
      completion_gate: "设备实测结论写回 REQUIREMENTS 并复审 spec"
      schema_v1_limitation: >-
        boundary_conditions 的每条 case 必须选择一个结果型 machine_check，当前 registry
        没有 pending/unknown kind。empty_tensor case 因而只机器记录已观察到的 baseline
        编译失败；该 check 明确不适用于目标芯片，不能生成 Ascend950 正/负向断言。
    cases:
      - id: empty_tensor
        stimulus: "x.shape=[0,4], axis=[1], eps=1e-4"
        result_to_probe: "编译/调用是否接受，以及若接受时 y.shape 与返回状态"
        baseline_compile_evidence:
          environment: "工作区 CANN 9.2.0，内置静态 L2Normalize，Ascend910B1 编译目标"
          para_check_check_shape: accepted
          control_shape_1x4: build_pass
          empty_shape_0x4: "build_fail: ZeroDivisionError in tbe/dsl/static_schedule/elewise_schedule.py"
          normative_for_ascend950: false
          conclusion: >-
            仅证明旧静态 TBE 调度路径未正确编译该空 shape；不是 Ascend950 设备行为，
            也不是规范化的 shape_mismatch 拒绝证据。
      - id: input_nan
        stimulus: "有限 eps，x 含 NaN"
        result_to_probe: "NaN 分类及传播范围"
      - id: input_pos_inf
        stimulus: "有限 eps，x 含 +Inf"
        result_to_probe: "+Inf 参与 square/max/sqrt/div 后的分类及传播范围"
      - id: input_neg_inf
        stimulus: "有限 eps，x 含 -Inf"
        result_to_probe: "-Inf 参与 square/max/sqrt/div 后的分类及传播范围"
      - id: eps_nan
        stimulus: "有限 x，eps=NaN"
        result_to_probe: "设备 max 指令的 NaN 选择/传播及最终输出分类"
      - id: eps_pos_inf
        stimulus: "有限 x，eps=+Inf"
        result_to_probe: "设备 max/sqrt/div 的分类及输出"
      - id: eps_neg_inf
        stimulus: "有限 x，eps=-Inf"
        result_to_probe: "设备 max/sqrt/div 的分类及输出"
      - id: eps_nonpositive_zero_denominator
        stimulus: "x 的对应归约平方和为 0，eps<=0"
        result_to_probe: "零分母路径的 NaN/Inf 分类、传播及返回状态"

  invariants:
    - name: output_shape_matches_input
      kind: shape_equals_macro
      macro: x.shape
      tolerance_inherit: false
    - name: no_intermediate_leak
      kind: no_leak_intermediates
      tolerance_inherit: false

  composition:
    primitives:
      - id: cast_for_compute
        op: cast
        inputs: [x]
        outputs: [x_compute]
      - id: square
        op: elementwise_binary
        inputs: [x_compute, x_compute]
        outputs: [x_squared]
      - id: reduce_square_sum
        op: reduce
        inputs: [x_squared]
        outputs: [square_sum_keepdims]
      - id: floor_by_eps
        op: elementwise_binary
        inputs: [square_sum_keepdims]
        outputs: [floored_square_sum]
        operation: maximum
        attribute_bindings:
          rhs: "${attr.eps}"
        input_contract: >-
          lhs 是 dataflow 中的 square_sum_keepdims；rhs 由已声明属性 eps 提供，
          不把属性伪装成第二个 Tensor 输入。
      - id: sqrt
        op: elementwise_unary
        inputs: [floored_square_sum]
        outputs: [denominator_keepdims]
      - id: broadcast_denominator
        op: broadcast
        inputs: [denominator_keepdims, x_compute]
        outputs: [denominator]
      - id: divide
        op: elementwise_binary
        inputs: [x_compute, denominator]
        outputs: [y_compute]
      - id: cast_to_output
        op: cast
        inputs: [y_compute]
        outputs: [y]
    dataflow:
      intermediates:
        [x_compute, x_squared, square_sum_keepdims, floored_square_sum,
         denominator_keepdims, denominator, y_compute]
      no_leak: true
      fusable_groups:
        - [cast_for_compute, square, reduce_square_sum, floor_by_eps, sqrt,
           broadcast_denominator, divide, cast_to_output]

numerical_stability:
  required: true
  techniques:
    - name: fp16_upcast_to_fp32
      applies_to: "float16 输入的平方、归约、下限、开方和除法"
      rationale: "对齐 canndev 的数值路径，避免 FP16 平方或累加过早溢出"
    - name: square_sum_floor_before_sqrt
      applies_to: "square_sum 与 eps 逐元素取 max，然后再 sqrt"
      rationale: "精确实现 eps 位于 sqrt 内部的契约；在 eps>0 时避免零分母"
  affects_invariants: false

numerical_tolerance:
  source: "REQUIREMENTS.md §4.8（源自 ops-precision-standard/float_compute.md）"
  comparison_rule: "abs(actual-golden) <= atol + rtol * abs(golden)"
  per_dtype:
    float16:
      {rtol: 0.001953125, atol: 0.001953125, metric: max_relative,
       required_matched_ratio: 0.99, max_abs_error_limit: 0.1}
    float32:
      {rtol: 0.0009765625, atol: 0.0000152587890625, metric: max_relative,
       required_matched_ratio: 0.99, max_abs_error_limit: 0.01}

boundary_conditions:
  - case: "axis={} 时进入逐元素路径；输入输出 shape 完全一致、无需对外广播"
    tags: [shape_equal_no_broadcast]
    synthesize: {x.shape: "[2, 3]", attr.axis: [], attr.eps: 0.0001}
    machine_check: {kind: matches_oracle}
  - case: "reduce 轴长度为 1"
    tags: [reduce_axis_size_1]
    synthesize: {x.shape: "[2, 1, 3]", attr.axis: [1], attr.eps: 0.0001}
    machine_check: {kind: matches_oracle}
  - case: "单个负轴按 rank 转正"
    synthesize: {x.shape: "[2, 3, 4]", attr.axis: [-1], attr.eps: 0.0001}
    machine_check: {kind: matches_oracle}
  - case: "多轴归约保持维度，分母内部 broadcast 回 x.shape"
    synthesize: {x.shape: "[2, 3, 4]", attr.axis: [0, 2], attr.eps: 0.0001}
    machine_check: {kind: matches_oracle}
  - case: "eps=0 且归约平方和非零，不施加 eps>0 校验"
    synthesize: {x.shape: "[2, 3]", attr.axis: [1], attr.eps: 0.0}
    machine_check: {kind: matches_oracle}
  - case: "eps<0 且归约平方和非零，不施加值域校验"
    synthesize: {x.shape: "[2, 3]", attr.axis: [1], attr.eps: -1.0}
    machine_check: {kind: matches_oracle}
  - case: "axis 正向越界"
    synthesize: {x.shape: "[2, 3]", attr.axis: [2]}
    machine_check: {kind: raises_error, error_type: attribute_value_out_of_range}
  - case: "axis 负向越界"
    synthesize: {x.shape: "[2, 3]", attr.axis: [-3]}
    machine_check: {kind: raises_error, error_type: attribute_value_out_of_range}
  - case: "rank=0 标量输入不在支持集，必须拒绝"
    tags: [rank_zero_scalar]
    synthesize: {x.shape: "[]", attr.axis: []}
    machine_check: {kind: raises_error, error_type: shape_mismatch}
  - case: "空 Tensor（含 0 维）：Ascend950 结果待设备 probe；仅记录非规范 baseline 编译证据"
    tags: [empty_tensor]
    synthesize: {x.shape: "[0, 4]", attr.axis: [1]}
    contract_status: pending_device_probe
    normative_for_target: false
    automatic_golden_generation: forbidden
    machine_check:
      kind: raises_error
      error_type: internal_error
      applies_to: baseline_static_compile_probe_only
      target_chips: []
      observed_exception: "ZeroDivisionError in TBE elewise_schedule"
      target_assertion: unset
  - case: "rank=9 超过 ND 1D-8D 支持上限"
    synthesize: {x.shape: "[1, 1, 1, 1, 1, 1, 1, 1, 1]", attr.axis: [0]}
    machine_check: {kind: raises_error, error_type: shape_mismatch}

extreme_inputs:
  - case: "全零输入且 eps 为正数，输出为全零"
    synthesize:
      shapes: {x: "[2, 8]"}
      attrs: {axis: [1], eps: 0.0001}
      patterns:
        - {pattern: all_zero, target: x}
    machine_check: {kind: equals, value: 0.0}
  - case: "fp16 上溢边界：先上转 FP32 再平方归约"
    tags: [fp16_overflow_boundary]
    synthesize:
      shapes: {x: "[2, 8]"}
      attrs: {axis: [1], eps: 0.0001}
      patterns:
        - {pattern: "all_same(60000.0)", target: x}
      dtype: float16
    machine_check: {kind: matches_oracle}
  - case: "仅 subnormal 有限值，按精确公式与 FP64 oracle 比对"
    synthesize:
      shapes: {x: "[2, 8]"}
      attrs: {axis: [1], eps: 0.0001}
      patterns:
        - {pattern: subnormal_only, target: x}
    machine_check: {kind: matches_oracle}
  - case: "有限最大/最小值交替，验证 FP32 中间计算"
    synthesize:
      shapes: {x: "[2, 8]"}
      attrs: {axis: [1], eps: 0.0001}
      patterns:
        - {pattern: min_max_alternate, target: x}
      dtype: float16
    machine_check: {kind: matches_oracle}

determinism:
  required: true
  accumulation_order: stable_in_axis
  partition_constraint: >-
    相同 input/attribute/shape/tiling/环境下归约累加次序稳定；
    不要求不同合法 tiling 之间 bitwise 一致。
  bitwise_reproducible: true
```

## REQUIREMENTS.md 摘要

```markdown
# L2Normalize需求文档

> **文档状态**：需求分析完成，CP1已于2026-09-02获用户批准。
> **需求边界**：仅为Ascend 950PR/Ascend 950DT（DAV_3510、arch35）新增GE IR/registry invoke实现；不新增aclnn接口，不改变A2/A3既有行为。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|---|---|---|---|
| v1.0 | 初始需求分析，锁定REG_OP、canndev语义、产品范围和精度标准 | 2026-09-02 | Codex（需求分析） |

## 1. 需求背景

### 1.1 需求来源与场景

- **需求来源**：用户要求在950平台支持正向`L2Normalize`，只新增950代码，不能影响A2/A3行为。
- **场景类型**：单算子新增，不是现有正向算子的A5扩展。三仓中只有反向同族算子`L2NormalizeGrad`的实现。
- **目标调用链**：GE IR构图后通过registry invoke调用。
- **明确排除**：本需求不新增aclnn、torch_npu单算子、torch.compile或私有格式能力。

### 1.2 三仓调研与归仓结论

对`ops-nn`、`ops-math`、`ops-transformer`执行了以下只读检查：

1. 排除本次新建的空目标目录后，搜索正向`l2_normalize`/`L2Normalize`算子目录；
2. 搜索`OP_ADD(L2Normalize)`、正向Kernel入口、`OPTYPE l2_normalize`和aclnn符号；
3. 搜索同族算子目录。

| 仓库 | 正向L2Normalize实现 | 同族实现 | 证据与解释 |
|---|---|---|---|
| `ops-nn` | 无 | `norm/l2_normalize_grad` | `ops-nn/norm/l2_normalize_grad/`包含Host、Kernel、GE IR和arch35配置；`common/inc/op_graph/op_nn_proto_extend.h`虽有共享`REG_OP(L2Normalize)`声明，但没有对应正向Host/Kernel/API实现，不能视为已实现算子 |
| `ops-math` | 无 | 无 | 无正向目录、Host/Kernel注册或aclnn符号 |
| `ops-transformer` | 无 | 无 | 无正向目录、Host/Kernel注册或aclnn符号 |

因此归仓锁定为：

```text
ops-nn/norm/l2_normalize
```

`L2Normalize`属于归一化类神经网络算子；同族反向实现也位于`ops-nn/norm/l2_normalize_grad`。同族实现只用于确认归仓、arch35隔离方式和registry invoke工程形态，**不得**用其单轴限制或其当前公式注释覆盖本需求的正向权威契约。

三仓及canndev均未发现`aclnnL2Normalize`或正向`op_api`实现。根据用户规则，新算子不新增aclnn适配。

### 1.3 基线优先级

本需求按以下优先级判定：

1. **REG_OP和公开支持面真值**：`canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h`中的内置`L2Normalize`。
2. **语义歧义真值**：canndev内置TBE实际计算代码；用户红线要求950与其实际语义一致。
3. **同族工程参考**：`ops-nn/norm/l2_normalize_grad`，仅用于仓目录和950隔离方式。
4. **业界一手资料**：PyTorch和TensorFlow官方文档，仅用于解释歧义，不改变canndev基线。

### 1.4 同名冲突处理

canndev存在两个同名原型，必须区分：

- **权威内置原型**：`canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h`。它定义ND、1D-8D、FP16/FP32及`axis`/`eps`属性，是本需求唯一REG_OP基线。
- **禁止误用的旧定制样例**：`canndev/ops/contrib/op_proto/l2_normalize.h`。该样例只有FP16、NC1HWC0、固定形状`(1, 512, 1, 1)`，输入输出名也不同，属于旧contrib定制样例，不是本需求契约。

工作目录CANN 9.2.0中的`Ascend/cann-9.2.0/opp/built-in/op_proto/inc/nn_batch_norm_ops.h`与canndev权威文件逐字节相同，SHA-256均为：

```text
df00078e0d897e31e45a89e9ee020f5fe9b5b5b5d2c56a2dd39fce3c33c4b2c4
```

## 2. 运行环境与产品范围

### 2.1 产品和架构

| 项目 | 锁定值 |
|---|---|
| 目标产品 | Ascend 950PR、Ascend 950DT |
| 目标SocVersion | ASCEND950 |
| NpuArch | DAV_3510 |
| Device编译宏 | `__NPU_ARCH__=3510` |
| 仓库架构目录 | `arch35` |
| 目标配置名 | `ascend950` |
| 非目标产品 | Atlas A2/A3及其他架构；不得新增或改变其代码路径和配置 |

映射依据为`/workspace/cannbot-skills/ops/npu-arch/references/npu-arch-guide.md`和`npu-hardware-params.md`：Ascend950PR/DT对应DAV_3510，仓目录简写为arch35。

### 2.2 实际开发环境

已使用工作目录内CANN包运行`ascendc-env-check`：

| 项目 | 实测值 |
|---|---|
| 实机 | `Ascend950PR_9579` |
| NpuArch来源 | `3510`，asys |
| short_soc | `Ascend950` |
| CCE AIV/variant | `dav-c310-vec` / `dav_c310` |
| CANN | `9.2.0`，运行时依赖基线`9.2` |
| `ASCEND_HOME_PATH` | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0` |
| `ASCEND_OPP_PATH` | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/opp` |
| NPU数量 | 1 |
| 当前设备健康状态 | `Alarm`；不阻塞需求设计，但真实上板验收前必须处理，见`issues/issue_20260902_npu-health-alarm_01.md` |

### 2.3 架构隔离要求

- 只新增`arch35` Kernel/tiling和`ascend950`算子配置。
- 不改写A2/A3已有配置、Kernel选择、原型或运行行为。
- REG_OP属于跨产品公共IR契约，必须与权威基线完全一致；具体Kernel注册只面向`ascend950`。
- 核数、UB容量等不得硬编码，后续设计须从`PlatformAscendC`获取实际值。DAV_3510典型每AIV可用UB为248KB，但这不是可硬编码常量。

## 3. 调用方式

| 调用方式 | 本需求是否支持 | 说明 |
|---|:---:|---|
| GE IR / registry invoke | 是 | 唯一目标调用方式 |
| GE静态shape | 是 | ND、运行时rank为1-8 |
| GE已知rank动态shape | 是 | canndev有动态实现且A2 op-info标记`dynamicShapeSupport.flag=true`；仅允许运行时仍满足ND 1D-8D，此项不扩大公开shape/format能力 |
| GE动态rank | 否/不承诺 | 权威注释没有动态rank契约，L2Normalize op-info段也没有该能力标记；待CP1若有新增业务证据再变更 |
| ACLNN | 否 | 用户明确新算子不新增aclnn；无`aclnnL2Normalize`基线 |
| torch_npu单算子 | 否 | 不在需求范围 |
| torch.compile入图 | 否 | 不在需求范围 |

## 4. 算子规格

### 4.1 基本信息

- **算子名称**：`L2Normalize`
- **算子目录名**：`l2_normalize`
- **仓规划**：`ops-nn/norm/l2_normalize`
- **功能**：沿`axis`指定的一个或多个维度计算平方和，以`eps`作为**平方和**下限，取平方根作为分母，再对输入归一化。

### 4.2 锁定数学语义

设输入为$x$，输入rank为$r$，`axis`规范化后的轴集合为$A$。负轴$a$按$a+r$转为非负轴；多轴归约保留归约维以便广播。

当$A\ne\varnothing$时：

$$
s=\sum_{a\in A}x^2\quad(\mathrm{keepdims}=\mathrm{true})
$$

当$A=\varnothing$时，不执行归约，Reduce DSL返回输入恒等变换，因此：

$$
s=x^2
$$

最终输出为：

$$
y=\frac{x}{\sqrt{\max(s,\mathrm{eps})}}
$$

其中`max`为逐元素最大值，分母按输入shape广播。该公式逐式对应canndev内置TBE：`vmul/reduce_sum -> vmaxs(eps) -> vsqrt -> broadcast -> vdiv`。

#### FP16中间精度

canndev在平台支持FP32 Vector计算时先将FP16输入转为FP32，平方、归约、下限、开方和除法均以FP32执行，最后转回FP16。950实现应保留这一数值意图；FP32输入输出保持FP32。

### 4.3 PyTorch注释与实际语义歧义（CP1人工必看）

权威头文件公开注释宣称兼容PyTorch Normalize，并把`eps`描述为归一化下限；但三方公式并不相同：

| 基线 | 公式 | 默认轴 |
|---|---|---|
| canndev实际TBE | $x/\sqrt{\max(\sum x^2,\mathrm{eps})}$ | `{}`；实际是不归约 |
| TensorFlow官方`tf.math.l2_normalize` | $x/\sqrt{\max(\sum x^2,\mathrm{epsilon})}$ | `axis=None` |
| PyTorch官方`F.normalize`（p=2） | $x/\max(\sqrt{\sum x^2},\mathrm{eps})$ | `dim=1` |

一手资料：

- [PyTorch `torch.nn.functional.normalize`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)
- [TensorFlow `tf.math.l2_normalize`](https://www.tensorflow.org/api_docs/python/tf/math/l2_normalize)

**锁定结论**：用户红线要求950与canndev实际功能和语义一致，因此实现及Golden必须使用canndev/TensorFlow式公式，不能改成PyTorch式。提及TensorFlow只用于公式交叉验证，不代表新增TensorFlow调用适配；canndev的空`axis`默认也不同于TensorFlow的`axis=None`。复杂歧义跟踪见`../issues/issue_20260902_l2normalize-contract-ambiguity_01.md`。

### 4.4 输入输出规格

| 名称 | 输入/输出 | shape | dtype | format | 关系 |
|---|---|---|---|---|---|
| `x` | 输入 | ND，rank 1-8 | FLOAT16、FLOAT32 | ND | 唯一输入 |
| `y` | 输出 | 与`x`完全相同 | 与`x`完全相同 | ND | 唯一输出 |

约束：

- 只支持公有ND格式；不支持NC1HWC0、NDC1HWC0或其他私有格式。
- 不增加NCHW、NHWC、NCDHW、NDHWC等独立format声明；它们若作为逻辑维序使用，仍以ND描述符进入本算子。
- 不支持标量（0D）和rank大于8的Tensor。
- 输出不存在广播扩形或dtype提升，必须与输入shape/dtype相同。

### 4.5 数据类型支持

| dtype | 支持 | 说明 |
|---|:---:|---|
| FLOAT16 (`DT_FLOAT16`) | 是 | 建议FP32中间计算，输出转回FP16 |
| FLOAT32 (`DT_FLOAT`) | 是 | FP32计算和输出 |
| BFLOAT16及其他类型 | 否 | 不在权威REG_OP中，禁止自行扩展 |

### 4.6 属性规格与边界

| 属性 | REG_OP类型 | 默认值 | 锁定语义 |
|---|---|---|---|
| `axis` | `ListInt` | `{}` | 一个或多个归一化轴；负轴合法；空列表是不归约，不是reduce-all |
| `eps` | `Float` | `1e-4f` | 平方和的逐元素下限，位于`sqrt`内部 |

#### axis判定

| 场景 | 需求结论 | 证据/说明 |
|---|---|---|
| 省略`axis` | 使用精确默认值`{}` | 权威REG_OP |
| `axis={}` | 支持；$s=x^2$ | Reduce DSL在空轴时执行`vmuls(input, 1)`，不做归约 |
| 单轴 | 支持 | 公开类型和TBE实现 |
| 多轴 | 支持 | `ListInt`；canndev ST含2轴、4轴用例 |
| 负轴 | 支持 | 合法范围$[-r,r-1]$；classifier按rank转正 |
| 重复轴 | 实际兼容但不作为公开能力宣传 | classifier使用`list(set(axis))`去重；950实现应保持等价结果，可纳入兼容性测试，但README/API文档不得把重复轴写成承诺能力 |
| 轴顺序 | 数学上按集合处理 | 归约结果与轴排列无关；实现可规范化 |
| 越界轴 | 不支持，应报参数错误/返回失败 | canndev静态和动态入口均校验$a\in[-r,r-1]$ |

#### eps判定

- `eps`是任意`Float`属性，默认值必须精确为`1e-4f`。
- 权威REG_OP和canndev实际TBE均没有`eps > 0`、有限值或范围校验，950 Host不得新增此类值域拦截，以免缩窄基线能力。
- `eps <= 0`、NaN、`+Inf`、`-Inf`按上述`max -> sqrt -> div`浮点计算路径处理；测试需覆盖这些异常数值。NaN下`max`的设备指令传播细节必须由实测锁定，需求阶段不臆造额外结果规则。

### 4.7 空Tensor与动态shape

| 项目 | 结论 |
|---|---|
| 空Tensor（任一维为0） | 权威注释未说明，canndev也没有L2Normalize专用空Tensor分支；本需求阶段不对外承诺。设计/测试阶段必须做探测，CP1确认前不得在README宣称支持，也不得把未验证行为当作Golden事实 |
| 已知rank动态维 | 支持；rank固定为1-8，运行时各维及输出shape与输入一致 |
| 动态rank | 不承诺；不是当前锁定范围 |
| 未知shape推导 | canndev `OneInOneOutDynamicInfer`会把输入shape、shape range和dtype传播到输出；950 Host推导应保持同样的一进一出关系 |

### 4.8 精度要求

依据`/workspace/cannbot-skills/ops/ops-precision-standard/references/float_compute.md`，采用混合容差逐元素判定：

$$
|actual-golden|\le atol+rtol\times|golden|
$$

同时满足`matched_ratio >= 0.99`和`max_abs_error <= max_abs_error_limit`才通过。

| 输出dtype | rtol | atol | required matched ratio | max_abs_error_limit |
|---|---:|---:|---:|---:|
| FLOAT16 | $2^{-9}$（约1.953125e-3） | $2^{-9}$（约1.953125e-3） | 0.99 | $\max(10^{-1},32\times2^{-10})=10^{-1}$ |
| FLOAT32 | $2^{-10}$（约9.765625e-4） | $2^{-16}$（约1.525879e-5） | 0.99 | $\max(10^{-2},32\times2^{-23})=10^{-2}$ |

Golden要求：

- 使用CPU FP64/高精度实现，严格执行本节锁定的canndev公式；不能直接调用PyTorch `F.normalize`充当Golden。
- 负轴先按rank转正；多轴按集合归约并`keepdims=true`；空`axis`不归约。
- 在FP64中依次执行平方、求和、`max(sum, eps)`、开方和除法，避免复刻被测Kernel的低精度误差。
- NaN/Inf类用例除混合容差外，单独校验分类和传播行为。

## 5. ACLNN API接口定义

### 5.1 适用性结论

**不适用。本需求不新增`aclnnL2NormalizeGetWorkspaceSize`或`aclnnL2Normalize`。**

原因：

1. 三仓及canndev没有可复用的正向L2Normalize aclnn接口；
2. 用户明确规定三仓不存在的新算子不新增aclnn适配；
3. 本需求调用方式仅为GE IR/registry invoke。

### 5.2 函数声明

无。禁止为满足模板而杜撰两段式aclnn原型。

### 5.3 参数与返回值

无aclnn参数和返回值。IR参数见第4节和第6节。

### 5.4 审计文档

`docs/aclnnL2Normalize.md`仅用于满足工作流交付件审计并记录“不适用”结论，不代表接口存在、计划新增或可被调用。

## 6. 图模式IR定义

### 6.1 REG_OP逐token锁定

下列代码块必须与权威基线保持名称、顺序、类型和默认值完全一致：

```cpp
REG_OP(L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, ListInt, {})
    .ATTR(eps, Float, 1e-4f)
    .OP_END_FACTORY_REG(L2Normalize)
```

禁止的变更包括但不限于：

- 把输入/输出名改成contrib样例的`input_data_gm`/`output_data_gm`；
- 把`axis`改名为`dim`、改成`Int`、改默认值为`{1}`或调整到`eps`之后；
- 把`eps`改名为`epsilon`、改类型或修改`1e-4f`字面值；
- 改变dtype顺序、增加BF16、增加私有format或增删输入输出。

### 6.2 推导规则

- `y.shape = x.shape`，包括已知rank动态shape和shape range传播。
- `y.dtype = x.dtype`。
- `y.format = ND`。
- rank必须为1-8。

## 7. 性能要求

用户未提供延迟、带宽、利用率或对标加速比等硬指标，本阶段不承诺任何未经给出的性能数字。

后续设计应：

- 先满足完整功能、语义和精度契约；
- 在Ascend950PR_9579上采集真实性能数据后再建立基线；
- 覆盖单轴/多轴、连续归约轴/非连续归约轴、短轴/长轴和FP16/FP32场景；
- 不得以牺牲公开支持面或改变`eps`语义换取性能。

## 8. 约束与要求

### 8.1 计算约束

- 归约必须保留维度或等价广播，确保输出shape不变。
- FP16建议采用FP32中间计算，与canndev数值路径一致。
- `eps`作用于平方和、位于开方内部，禁止移动到开方外部。
- 空`axis`必须走逐元素公式，禁止隐式替换为全轴归约或默认轴1。

### 8.2 资源约束

- 核数、UB和其他片上资源运行时获取，不硬编码DAV_3510典型值。
- 只使用ND公有格式，不为私有格式增加转换或分支。
- 当前未给出workspace上限；若后续设计需要workspace，必须在设计文档中给出必要性、大小公式和上限分析。

### 8.3 确定性

- 相同输入、属性、shape、tiling和运行环境下应产生可复现输出。
- Reduce并行拆分应保持稳定累加次序；不同合法实现或tiling之间不要求额外的跨实现bitwise一致，但都必须通过第4.8节精度标准。

### 8.4 兼容性红线

- 正向语义必须与canndev实际TBE公式一致。
- REG_OP必须与权威基线逐token一致。
- 只新增arch35/ascend950配置，不改变A2/A3。
- 不新增aclnn。
- 不把contrib旧样例、私有格式或未经公开的更强能力写入产品支持面。

## 9. 可行性评估

| 维度 | 结论 | 依据 |
|---|---|---|
| 功能可行性 | 可行 | 计算由平方、ReduceSum、标量Max、Sqrt、广播和Div组成，适合DAV_3510 Vector Core |
| dtype可行性 | 可行 | 仅FP16/FP32；canndev已有FP32中间计算路径，同族grad已有arch35 FP16/FP32工程形态 |
| 多轴可行性 | 可行但需重点设计 | canndev静态/动态实现和ST均覆盖多轴；950需处理任意轴组合和非连续归约 |
| 动态shape可行性 | 可行（已知rank） | canndev动态实现、op-info和一进一出动态推导均有证据 |
| 工程隔离 | 可行 | 同族`l2_normalize_grad`展示了`SUPPORT_COMPUTE_UNIT=ascend950`、`TILING_DIR=arch35`和aclnn排除形态 |
| aclnn | 不适用 | 用户明确排除且无基线接口 |
| 风险 | 可控，需CP1确认 | 公式注释冲突、空axis、eps特殊值、重复轴宣传边界、空Tensor和动态rank边界 |

## 10. CP1人工必看清单

以下项目必须在进入详细设计前人工确认：

1. **公式红线**：确认使用$x/\sqrt{\max(\sum x^2,eps)}$，不使用PyTorch的$x/\max(\sqrt{\sum x^2},eps)$。
2. **eps含义**：确认`eps`是平方和下限、默认`1e-4f`，不增加`eps > 0`或有限值拦截。
3. **空axis**：确认默认`{}`表示不归约、逐元素归一化，不表示reduce-all或默认dim=1。
4. **axis范围**：确认单轴、多轴和负轴为公开能力；重复轴保持实际去重结果但不作为对外承诺能力。
5. **动态边界**：确认支持已知rank动态维；动态rank不承诺；空Tensor在探测前不对外承诺。
6. **格式和dtype**：确认仅ND 1D-8D、FP16/FP32，输出同shape/dtype，不新增私有格式或BF16。
7. **调用范围**：确认仅GE IR/registry invoke，不新增aclnn。
8. **产品隔离**：确认只新增arch35/ascend950，不修改A2/A3行为。

## 11. 可追溯证据

### 11.1 本地一手源码

| ID | 路径 | 支撑结论 |
|---|---|---|
| E1 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h` | 权威公开契约和精确REG_OP |
| E2 | `/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/opp/built-in/op_proto/inc/nn_batch_norm_ops.h` | 工作目录CANN 9.2.0原型与E1逐字节一致 |
| E3 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/contrib/op_proto/l2_normalize.h` | 同名旧contrib冲突样例，证明其输入名、FP16/NC1HWC0/固定shape均不适用 |
| E4 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/impl/l2_normalize.py` | 静态实际公式、FP16转FP32、dtype/axis范围校验 |
| E5 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/impl/dynamic/l2_normalize.py` | 动态实际公式、分类器入口和动态shape实现 |
| E6 | `/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/classifier/norm_classifier.py` | axis去重、负轴转正、rank上限8 |
| E7 | `/workspace/cannbot-debug/L2Normalize/canndev/auto_schedule/python/tbe/dsl/compute/reduce.py` | 空axis时归约退化为`vmuls(input, 1)` |
| E8 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.ini` | 输入输出ND/FP16/FP32、axis/eps、dynamicShapeSupport |
| E9 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/op_proto/nn_batch_norm_ops.cc`和`op_proto/util/util.cc` | 输出shape/range/dtype从输入传播 |
| E10 | `/workspace/cannbot-debug/L2Normalize/canndev/ops/built-in/tests/st/L2Normalize/` | 单轴、多轴、FP16/FP32和动态维测试证据 |
| E11 | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize_grad/` | 三仓唯一同族实现及ops-nn/norm、arch35工程形态 |
| E12 | `/workspace/cannbot-debug/L2Normalize/ops-nn/common/inc/op_graph/op_nn_proto_extend.h` | ops-nn已有共享IR声明，但不是正向算子实现 |
| E13 | `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/docs/LOG.md` | 用户完整原始需求和环境检查记录 |

### 11.2 官方一手资料

- [PyTorch `F.normalize`官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html)：$v/\max(\|v\|_p,eps)$，默认`dim=1`。
- [TensorFlow `tf.math.l2_normalize`官方文档](https://www.tensorflow.org/api_docs/python/tf/math/l2_normalize)：$x/\sqrt{\max(\sum x^2,epsilon)}$，`axis=None`为默认。
- [昇腾950 NPU架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)：Ascend950PR/DT架构能力一手资料。

## 12. 需求验收标准

- REG_OP与第6.1节代码块逐token一致。
- Ascend950PR/DT上通过GE IR/registry invoke调用，A2/A3行为不变。
- ND 1D-8D、FP16/FP32、单轴/多轴/负轴/空axis语义均满足本文。
- 输出shape/dtype与输入一致。
- Golden采用FP64 canndev公式，并满足第4.8节混合容差和最大绝对误差双门槛。
- `eps`不新增值域拦截；异常值测试有明确记录。
- 无`aclnnL2Normalize*`实现或伪接口文档。
- 未给出性能硬指标前，不以任何数值作为验收承诺。

```

## 模板摘录

```markdown
## 4. 性能优化

### 4.1 并行策略

说明核间切分、block 维度、tile 粒度和负载均衡策略。

### 4.2 流水线设计

说明是否使用 double buffer、CopyIn/Compute/CopyOut 流水和同步策略。

### 4.3 性能目标与基线

承接 REQUIREMENTS 或 spec 中的性能字段。若无明确性能目标，写“需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点”。

## 5. 风险评估

### 5.1 API 风险

列出 API 可用性、dtype 支持、平台差异和参数约束风险。

### 5.2 精度风险

承接 `numerical_tolerance`、`numerical_stability`、`extreme_inputs` 和 `determinism`，说明风险与应对。

### 5.3 性能风险

说明带宽、UB 容量、workspace、broadcast、尾块和多 dtype 对性能的影响。

### 5.4 应对措施

给出可执行的规避或验证动作。

## 6. 交付件清单

列出必须交付的代码、测试和文档：

- `op_api/`
- `op_host/`
- `op_kernel/`
- `op_graph/`
- `tests/ut/`
- `tests/st/`
- `CMakeLists.txt`
- `README.md`
- `docs/TEST.md`
- `docs/PLAN.md`

## 7. 迭代规划

在 DESIGN.md 中给出摘要表，并与独立 `PLAN.md` 保持一致。表格行数根据 PLAN.md frontmatter 的 `iteration_count` 动态生成：

**iteration_count = 1**：

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 全功能实现 | 全功能 + 全 dtype + 边界 + 广播 | 全覆盖用例 | L0+L1 全覆盖 |

**iteration_count = 2**：

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建 | 单 TilingKey + 单 dtype + 核心路径 | 核心路径用例 | L0 基础用例 |
| 迭代二 | 整合 + 全功能 | 整合穿刺 + 全 dtype + 边界 + 广播 | 全覆盖用例 | L0+L1 全覆盖 |

**iteration_count = 3**：

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建 | 单 TilingKey + 单 dtype + 核心路径 | 核心路径用例 | L0 基础用例 |
| 迭代二 | 策略完善 | 多 TilingKey + 单 dtype | Tiling 分支覆盖 | 多 shape 用例 |
| 迭代三 | 规格完整 | 全 dtype + 边界 + 广播 | 全覆盖用例 | 全 dtype + 边界 + 广播 |

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |
```
