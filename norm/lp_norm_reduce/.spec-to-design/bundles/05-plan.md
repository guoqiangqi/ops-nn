# spec-to-design 输入包：05-plan

算子：`lp_norm_reduce`

请生成完整 `PLAN.md`，首行必须是 `# lp_norm_reduce 迭代执行计划`。

规则：
- 必须使用简体中文。
- 只能使用本输入包中的 spec 切片、需求摘要和 PLAN 模板。
- 迭代计划必须与 DESIGN.md 的模板划分/TilingKey 策略保持一致。
- dtype、shape、broadcast、boundary、extreme、tolerance 必须来自 spec.yaml。
- 对无法确认的信息，写"待补充/需回到方案设计修订"，不要编造。
- 返回完整 markdown 文档。
- **必须阅读「参考材料」中列出的所有文件**，将其中的设计模式、迭代策略、避坑指南应用到 PLAN.md 中。

## 参考材料（必须阅读）

所有 `patterns.md` 位于本 skill 的 references/ 下。**必须先逐个 Read 阅读**，再根据各 `patterns.md` 内部的相对路径**继续 Read 阅读二级文件**。所有设计模式、API 约束、避坑指南必须取自这条完整路径，禁止跳过任何一层直接编写 PLAN.md。

### 补充参考材料（paradigm 路由 — 组合叠加）

以下由 op.paradigms 自动路由，是叠加在主特征上的**补充知识**。
在主参考材料基础上，按需 Read 阅读以获取额外的设计约束和避坑指南。

- /workspace/cannbot-skills/ops/ascendc-tiling-design/references/reduction/patterns.md

## spec.yaml 切片

```yaml
op:
  name: lp_norm_reduce
  version: "1.0"
  description: "Lp norm reduce segment: y = sum(|x|^p) over axes, no root and no epsilon clamping (handled by LpNormUpdate)"
  category: Reduction
  paradigms: [Reduction]
  lifecycle: stable
  error_codes:
    - attribute_value_out_of_range   # 空 Tensor + p=±inf 无法归约（REQUIREMENTS §8.1.7，契约原文）
  platform_constraints:
    supported_chips: [Ascend950PR, Ascend950DT]   # 仅 950（arch35/DAV_3510），平台隔离红线
    requires_hccl: false

inputs:
  - name: x
    role: tensor
    description: "待归约的任意阶 ND tensor（支持 0 维 scalar 输入，REQUIREMENTS §4.2）"
    dtype_set: [float16, float32, bfloat16]
    rank_range: [0, 8]
    layout: ND
    data_distribution: normal
    shape:
      symbolic: ["D0", "D1"]

# 属性名与取值严格对齐 REG_OP 契约（REQUIREMENTS §4.3 / §10）:
#   .ATTR(p, Int, 2) / .ATTR(axes, ListInt, {}) / .ATTR(keepdim, Bool, false)
#   / .ATTR(epsilon, Float, 1e-12f)

attributes:
  - name: p
    type: int64
    default: 2
    semantics: "范数阶数。±inf 经 INT_MAX(2147483647)/INT_MIN(-2147483648) 映射传入（canndev TBE 同款判断）：INT_MAX→max|x|，INT_MIN→min|x|；0→非零元素计数；1→Σ|x|；2→Σx²；3→Σ|x|³；其他整数（含负 p）→Σ|x|^p。V1 公开契约注明 p>=0；负 p 为契约外输入，按数学正确方式处理（含 0 元素时 Σ|x|^p=inf，不报错，REQUIREMENTS §4.5）"
    machine_constraint:
      kind: int_in_range
      lower_inclusive: -2147483648
      upper_inclusive: 2147483647
  - name: axes
    type: list[int64]
    default: []
    semantics: "归约轴列表；空（{} 或未设置）表示全轴归约；负轴按 axis + rank(x) 归一（REQUIREMENTS §4.2）；InferShape 层不排序不去重（重复 axes 不影响输出 shape）；计算语义上重复轴按保序去重处理——等效 tuple(dict.fromkeys(axes))，与 canndev InferShape find-成员判断天然去重一致，[-1,1] 等同轴异写在归一后亦去重（tiling 层按 V2 先例去重）"
    machine_constraint:
      kind: list_of_int_in_range_relative_to_rank
      target: x
      lower_inclusive: "-rank(x)"
      upper_exclusive: "rank(x)"
  - name: keepdim
    type: bool
    default: false
    semantics: "归约维是否保留为 1；false 时归约维删除，true 时归约维保留为长度 1"
    machine_constraint: {kind: bool}
  - name: epsilon
    type: float32
    default: 1.0e-12
    semantics: "数值稳定常数；reduce 段不参与计算（属性保留仅为对齐 REG_OP 契约；开根与 epsilon 夹紧是 LpNormUpdate 的职责，REQUIREMENTS §4.3/§8.1.1）"
    machine_constraint: {kind: float_in_range, lower_inclusive: 0.0, upper_inclusive: 3.4e+38}

outputs:
  - name: y
    description: "归约结果 Σ|x|^p；dtype 恒等于输入 x（V1 契约：无 V2 的 x=FP16→y=FP32 组合，REQUIREMENTS §4.2/§8.1.3）；format 沿用输入（ND）"
    shape_rule_kind: numpy_expr
    shape_rule: |
      y.shape = np.reduce_shape(x.shape, axis=(None if len(axes) == 0 else tuple(axes)), keepdims=keepdim)
    shape_rule_description: |
      与 canndev LpNormReduceInfer 一致：axes 为空 → 全轴 reduce（keepdim=false
      输出 0 维标量，true 时所有维保留为 1）；负轴按 axis + rank(x) 归一；
      keepdim=true 归约维保留为 1，false 删除归约维；重复 axes 不影响输出 shape
      ——有效归约轴集 = 归一 + 保序去重后的 axes（等效 tuple(dict.fromkeys(axes))，
      与 canndev find-成员判断一致，[-1,1] 同轴异写归一后亦去重）。本表达式的
      axis 参数按该有效轴集消费；shape 求值器 np.reduce_shape 对重复 axis 会
      raise，且其表达式环境无法内联去重（np 命名空间仅 broadcast_shapes/
      reduce_shape、builtins 无 dict/set），故重复 axes 的机器锚定点在
      math_semantics.formula（先归一去重再归约）与 extreme_inputs 重复 axes
      用例（评审建议 A）。
    dtype_rule_kind: numpy_expr
    dtype_rule: |
      y.dtype = x.dtype
    layout: ND
    aliasing: none

reduction:
  axis_source: attribute

shape_constraints:
  symbols:
    D0: {kind: dim, range: [0, 9223372036854775807]}
    D1: {kind: dim, range: [0, 9223372036854775807]}
  global_constraints:
    - "rank(x) <= 8"
    - "axes 为空时全轴归约；负轴按 axis + rank(x) 归一"
    - "0 维输入 + axes 空 → 输出 0 维标量（tiling/kernel 层 0 维 storage shape 按 1 维处理）"
  notes:
    - "axes 含 shape=1 维时可能有精度差（canndev 契约原文，REQUIREMENTS §8.1.6，契约内已知行为）"

dtype_policy:
  promotion: same_as_first_input
  accumulator_dtype: float32   # FP16/BF16 输入内部升 FP32 计算累加，最终 cast 回原 dtype（REQUIREMENTS §8.1.9）
  supported_combinations:
    - {inputs: {x: float16},  outputs: {y: float16}}
    - {inputs: {x: float32},  outputs: {y: float32}}
    - {inputs: {x: bfloat16}, outputs: {y: bfloat16}}

broadcast:
  kind: none

math_semantics:
  formula_kind: numpy_expr
  # 7 分支 TemplateNum 语义（REQUIREMENTS §4.5）:
  #   P_INF:   p == INT_MAX  → y = max|x|
  #   P_NINF:  p == INT_MIN  → y = min|x|
  #   P0:      p == 0        → y = 非零元素计数（0^0 按计数语义记 0，非 numpy 默认 1）
  #   P1/P2/P3/P_OTHER（含负 p）: y = Σ|x|^p
  # 不开 p 次根、不夹 epsilon（LpNormUpdate 职责）；负 p 含 0 元素 → Σ|x|^p = inf，不报错
  # axes 保序去重（评审建议 A，REQUIREMENTS §4.2）: _ax 先归一再去重——
  #   a % x.ndim ≡ 负轴 a+rank（与 canndev axis+dim_num 归一同效，正轴不变），
  #   np.unique 去重。求值沙箱 builtins 无 dict/set（tuple(dict.fromkeys(axes))
  #   不可用，实测 NameError）；归约对轴序不敏感，unique 排序去重与保序去重的
  #   归约结果等价，且使 [-1,1] 同轴异写在归一后亦去重（canndev find-成员判断
  #   语义，比裸 dict.fromkeys 多覆盖负轴别名）。契约域 axes ∈ [-rank, rank)
  #   （machine_constraint），域外行为未定义。
  formula: |
    _ax = None if len(axes) == 0 else tuple(np.unique(np.asarray(axes) % x.ndim))
    _abs_x = np.abs(x)
    y = (
        np.max(_abs_x, axis=_ax, keepdims=keepdim) if p == 2147483647
        else np.min(_abs_x, axis=_ax, keepdims=keepdim) if p == -2147483648
        else np.sum((_abs_x != 0).astype(x.dtype), axis=_ax, keepdims=keepdim) if p == 0
        else np.sum(_abs_x ** p, axis=_ax, keepdims=keepdim)
    )

  # 基线对齐（REQUIREMENTS §1）: 语义对照 torch.linalg.vector_norm 的归约段
  # （含负 p 行为实测，torch 2.7.1）。有限 p 时归约段 = vector_norm(x, ord=p)**p，
  # p=0/±inf 分支的语义以本 spec formula 为准（vnorm 在这些 ord 下不等于归约段）。
  # 注: axes=[] 的语义映射为 dim=None（全轴）；stage 10 对 DAG 模式 SKIP 属工具已知边界，
  # 由 invariants + boundary_cases 机器锚定。
  reference_oracle:
    framework: torch
    composition:
      - id: lp_norm
        api: torch.linalg.vector_norm
        args: ["x"]
        kwargs: {ord: "${attr.p}", dim: "${attr.axes}", keepdim: "${attr.keepdim}"}
      - id: y
        api: torch.pow
        args: ["lp_norm", "${attr.p}"]
    output: y
    available_for_dtype: [float16, float32, bfloat16]
    absent: false

  invariants:
    - name: nonneg_output
      kind: elementwise_ge
      value: 0
      tolerance_inherit: false
    - name: zero_input_zero_output_when_p_nonneg
      kind: equals_when_input_is_zero
      value: 0.0
      tolerance_inherit: false

numerical_tolerance:
  # REQUIREMENTS §4.6 混合容差完整口径: |actual-golden| <= atol + rtol*|golden|，
  # 同时 matched_ratio >= 0.99 且 max_abs_error <= 1e-3（ST 验收参数由 ascendc-st-design 承载）。
  # 取值来源: 家族先例 norm/lp_norm_v2 arch35 ST 实测口径，均严于 ops-precision-standard 标准基线。
  source: "REQUIREMENTS.md §4.6（家族先例 ops-nn/norm/lp_norm_v2 arch35 ST 口径，严于 ops-precision-standard 浮点计算类基线）"
  per_dtype:
    float16:  {rtol: 1.0e-3, atol: 1.0e-3, metric: max_relative}
    bfloat16: {rtol: 5.0e-3, atol: 5.0e-3, metric: max_relative}
    float32:  {rtol: 1.0e-4, atol: 1.0e-4, metric: max_relative}

# boundary: Reduction 范式必含 3 case（reduce_axis_size_1 / rank_zero_scalar /
# empty_tensor，tags 显式声明）+ p 分支关键路径 + 空 Tensor×p=±inf 报错边界

boundary_conditions:
  - case: "reduce 轴长度为 1（axes 指向 shape=1 维，契约已知精度差场景）"
    tags: [reduce_axis_size_1]
    synthesize: {x.shape: "[2, 1, 3]", attr.axes: [1], attr.keepdim: false, attr.p: 2}
    machine_check: {kind: matches_oracle}
  - case: "rank=0 标量输入 + axes 空 → 全轴归约输出 0 维标量"
    tags: [rank_zero_scalar]
    synthesize: {x.shape: "[]", attr.p: 2}
    machine_check: {kind: matches_oracle}
  - case: "空 Tensor（全空输入）+ p=2 → 输出 0（sum 单位元）"
    tags: [empty_tensor]
    synthesize: {x.shape: "[0, 4]", attr.axes: [], attr.p: 2}
    machine_check: {kind: equals, value: 0.0}
  - case: "空 Tensor（全空输入）+ p=+inf（INT_MAX）→ 报错（max 无单位元）"
    synthesize: {x.shape: "[0, 4]", attr.axes: [], attr.p: 2147483647}
    machine_check: {kind: raises_error, error_type: attribute_value_out_of_range}
  - case: "空 Tensor（全空输入）+ p=-inf（INT_MIN）→ 报错（min 无单位元）"
    synthesize: {x.shape: "[0, 4]", attr.axes: [], attr.p: -2147483648}
    machine_check: {kind: raises_error, error_type: attribute_value_out_of_range}
  - case: "归约维长度为 0（非全空）+ p=2 → 归约结果为 0"
    synthesize: {x.shape: "[2, 0, 3]", attr.axes: [1], attr.p: 2}
    machine_check: {kind: equals, value: 0.0}
  - case: "归约维长度为 0（非全空）+ p=+inf（INT_MAX）→ 报错"
    synthesize: {x.shape: "[2, 0, 3]", attr.axes: [1], attr.p: 2147483647}
    machine_check: {kind: raises_error, error_type: attribute_value_out_of_range}
  - case: "非归约维为 0（batch 维空，归约维非空）→ 输出空 Tensor"
    synthesize: {x.shape: "[0, 4]", attr.axes: [-1], attr.p: 2}
    machine_check: {kind: returns_empty}
  - case: "负轴归一（axes=-1 等价于最后一维）"
    synthesize: {x.shape: "[2, 3]", attr.axes: [-1], attr.p: 2}
    machine_check: {kind: matches_oracle}
  - case: "keepdim=true 归约维保留为 1"
    synthesize: {x.shape: "[2, 3]", attr.axes: [1], attr.keepdim: true, attr.p: 2}
    machine_check: {kind: matches_oracle}
  - case: "axes 为空 → 全轴归约（keepdim=false 输出 0 维标量）"
    synthesize: {x.shape: "[2, 3]", attr.axes: [], attr.p: 2}
    machine_check: {kind: matches_oracle}
  - case: "p=INT_MAX（+inf 映射）→ 绝对值最大 max|x|"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(2.5)", target: x}
      attrs: {p: 2147483647, axes: []}
    machine_check: {kind: equals, value: 2.5}
  - case: "p=INT_MIN（-inf 映射）→ 绝对值最小 min|x|"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(2.5)", target: x}
      attrs: {p: -2147483648, axes: []}
    machine_check: {kind: equals, value: 2.5}
  - case: "p=0 → 非零元素计数（全非零输入计数=numel，精确整数）"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(1.5)", target: x}
      attrs: {p: 0, axes: []}
    machine_check: {kind: equals, value: 4.0}
  - case: "p=1 → 绝对值和 Σ|x|（负值输入验证 abs 语义）"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(-2.5)", target: x}
      attrs: {p: 1, axes: []}
    machine_check: {kind: equals, value: 10.0}
  - case: "p=3 → 立方和 Σ|x|³"
    synthesize:
      shapes: {x: "[2]"}
      patterns:
        - {pattern: "all_same(2.0)", target: x}
      attrs: {p: 3, axes: []}
    machine_check: {kind: equals, value: 16.0}
  - case: "负 p（契约外，数学正确处理）→ Σ|x|^p = 4*2^-1 = 2"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(2.0)", target: x}
      attrs: {p: -1, axes: []}
    machine_check: {kind: equals, value: 2.0}

extreme_inputs:
  - case: "含 NaN → 归约传播 NaN（sum/max/min 均传播）"
    synthesize:
      shapes: {x: "[8]"}
      patterns:
        - {pattern: inject_nan_one_element, target: x}
      attrs: {p: 2, axes: []}
    machine_check: {kind: produces_nan, scope: "整张量"}
  - case: "全零输入 + p=2 → 输出 0"
    synthesize:
      shapes: {x: "[8]"}
      patterns:
        - {pattern: all_zero, target: x}
      attrs: {p: 2, axes: []}
    machine_check: {kind: equals, value: 0.0}
  - case: "负 p + 输入含 0 元素 → Σ|x|^p = inf（0 的负幂），不报错"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: all_zero, target: x}
      attrs: {p: -1, axes: []}
    machine_check: {kind: equals, value: "+inf"}
  - case: "fp16 上溢边界：输入 60000（接近 fp16 max 65504），内部升 FP32 平方累加无中间溢出，Σ=1.44e10 超出 fp16 表示域，cast 回 fp16 输出 +inf"
    synthesize:
      shapes: {x: "[4]"}
      patterns:
        - {pattern: "all_same(60000.0)", target: x}
      dtype: float16
      attrs: {p: 2, axes: []}
    machine_check: {kind: equals, value: "+inf"}
  # 重复 axes 为合法输入（machine_constraint 未排除重复，REQUIREMENTS §4.2），
  # 语义 = 归一 + 保序去重（canndev find-成员判断天然去重）。放 extreme_inputs
  # 而非 boundary_conditions：shape_closure 的 concrete 求值器（np.reduce_shape）
  # 遇重复 axis 会 raise（shape_rule 表达式内无法去重），而 formula 层已去重，
  # 故去重语义由 formula + 本用例机器锚定。实测 torch 2.7.1 对重复 dim 报
  # RuntimeError（"dim 1 appears multiple times in the list of dims"），与
  # canndev 行为分歧，不能用 matches_oracle，期望值取去重后归约结果。
  - case: "重复 axes（[-1,1] 同轴异写，字面重复 [1,1] 同语义）→ 归一+保序去重后等价 axes=[1]，期望值 = 去重后归约结果 3×2.0²=12"
    synthesize:
      shapes: {x: "[2, 3]"}
      patterns:
        - {pattern: "all_same(2.0)", target: x}
      attrs: {p: 2, axes: [-1, 1]}
    machine_check: {kind: equals, value: 12.0}

determinism:
  required: true
  accumulation_order: stable_in_axis
  bitwise_reproducible: true
```

## REQUIREMENTS.md 摘要

```markdown
# lp_norm_reduce 需求文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（1.2 需求分析产出） | 2026-09-04 | raoliang_sac |

> **信息来源声明**：本文档所有规格数据以 canndev REG_OP 公开契约（`canndev/ops/built-in/op_proto/inc/math_ops.h` L1188-1222）+ 已获用户批准的方案设计（`/workspace/cannbot-debug/LpNormReduce/方案设计.md`）为准，支持面既不扩大也不缩小。用户原始需求 7 条完整记录于 [LOG.md](LOG.md)。

## 1. 需求背景

- **需求来源**: Ascend 950（arch35）平台算子补齐。LpNormReduce（V1）在 canndev 已有 REG_OP 公开契约与 A2/A3 平台实现，950 平台缺失。Lp 范数归一化在家族设计中拆分为两段式计算链：**LpNormReduce（归约段，本算子）→ LpNormUpdate（开根 + epsilon 夹紧段）**，本算子为该链路的前段。三个 ops 仓（nn/math/transformer）均无 lp_norm_reduce 目录，属"新建开发"场景，落仓 `ops-nn/norm/lp_norm_reduce/`（家族归属依据：canndev 新式目录 `ops/norm/lp_norm_v2` + ops-nn `norm/` 下已有 `lp_norm_v2`/`lp_norm_update`/`lp_norm_update_v2` 同族算子）。
- **基线对齐**:
  - [x] 框架 API(如 PyTorch, 版本: 2.7.1 实测对照): REG_OP 头注释声明 "Compatible with the Pytorch operator LpNormReduce"；语义对照 `torch.linalg.vector_norm` 的归约段（含负 p 行为实测）
  - [ ] 论文公式(论文标题: 不适用)
  - [x] 用户给定公式(公式: y = Σ|x|^p，不开 p 次根、不夹 epsilon；语义以 canndev TBE 实现 `tbe/impl/dynamic/lp_norm_reduce.py` 为准)

### 模型结构分析(可选)

- **模型结构分析**: 非融合算子，但属于 LpNorm 归一化两段式计算链的 reduce 段。上游为原始输入 x，本算子输出 Σ|x|^p 交给 LpNormUpdate 完成开根与 epsilon 夹紧（同仓 `norm/lp_norm_update/README.md` 明确该分工）。canndev 头注释注明 V1 将来由 LpNormReduceV2 替代，本次开发目标仍为 V1（用户原始需求第 1 条）。
- **设计演进趋势**: V1（p 为 Int、组合式两段调用）→ V2（p 为 Float、aclnn 公开接口、单算子全链）。950 平台 V1 以仅 GEIR 图模式补齐契约，与 V1 兄弟算子 LpNormUpdate 调用形态对齐。

## 2. 运行环境

- **服务器型号**: Atlas A5 训练/推理系列（产品 term：Ascend 950PR/Ascend 950DT）
- **芯片号**: Ascend950PR / Ascend950DT（本机实测环境为 Ascend950PR，真机可本地测试）
- **编译宏架构**: DAV_3510（arch35，regbase）
- **CANN 版本**: cann-9.2.0 weekly.20260805.01（toolkit + 950-ops）
- **平台边界（红线）**: 仅做 950 代码（OpDef 仅 `AddConfig("ascend950")`，kernel/tiling 仅放 `arch35/` 目录，无 base A2A3 kernel），**不影响 A2/A3 行为**

## 3. 调用方式

> **本算子无 aclnn 接口**。canndev 侧 LpNormReduce 仅有 level0 内部组合接口（`op_api/src/level0/lp_norm_reduce.cpp`，供 torch_npu op-plugin 组合调用），无公开 aclnn 入口；按用户规则（三仓无此算子 → 新建开发）**不需要适配 aclnn**。调用形态与 V1 兄弟算子 LpNormUpdate 一致：**仅 GEIR 图模式调用（通过算子 IR 构图）**。

| 调用方式 | 是否支持 |
|---------|---------|
| ACLNN 调用 | ✗（无公开 aclnn 入口，不适配） |
| torch_npu 单算子 | ✗ |
| torch.compile 入图 | ✗ |
| GE 图模式-静态 shape | ✓（GEIR 构图，样例 `examples/test_geir_lp_norm_reduce.cpp`） |
| GE 图模式-动态 shape | ✓（GEIR 构图；动态图 InferShape/InferDataType 由样例看护） |

> 后续 4.1 文档与示例阶段的调用样例为 `test_geir_lp_norm_reduce.cpp`（GEIR 图模式），**不是** `test_aclnn_*`。

## 4. 算子规格

### 4.1 基本信息

- **算子名称**: lp_norm_reduce（IR 名称 `LpNormReduce`）
- **算子功能**: Lp 范数归一化的**归约段**——对指定轴计算 `y = Σ|x|^p`。**不开 p 次根、不夹 epsilon**（开根与夹紧由 LpNormUpdate 承担）。
- **数学公式**:

$$
y = \sum_{i \in axes} |x_i|^p
$$

- **仓规划**: `ops-nn/norm/lp_norm_reduce/`（新建，工程结构模板参照 `norm/lp_norm_update/` + `norm/lp_norm_v2/`）

### 4.2 输入输出规格

#### 输入

- **x**: 任意阶 ND tensor，dtype FP16/FP32/BF16，format ND。表示待归约的原始输入。

#### 输出

- **y**: 归约结果 tensor，**dtype 恒等于输入 x**（V1 契约：无 V2 的 x=FP16→y=FP32 组合；canndev InferShape `SetDataType(x_type)` 与 level0 `AllocTensor(self->GetDataType())` 双重佐证），format 沿用输入（ND）。

#### shape 推导规则（与 canndev `LpNormReduceInfer` 一致，照抄）

| 规则 | 说明 |
|------|------|
| axes 为空（{} 或未设置） | 全轴 reduce：new_axes = [0, dim_num)；keepdim=false 时输出为 0 维标量，true 时所有维保留为 1 |
| 负轴归一 | axis < 0 → axis + dim_num（dim_num 为输入维数） |
| keepdim 语义 | keepdim=true：归约维保留为 1；keepdim=false：归约维删除 |
| axes 去重/排序 | InferShape 层不排序不去重（find 判断，重复 axes 不影响输出 shape）；tiling 层按 V2 先例去重 |
| 动态 shape | 支持；axes 为空时输出 shape range 置空（canndev 同款行为） |
| scalar 输入 | InferShape 层 0 维输入 + axes 空 → 输出 0 维标量；tiling/kernel 层 0 维 storage shape 按 1 维（shape {1}）处理（家族 `EnsureNotScalar` 先例，见 lp_norm_v2/lp_norm_update arch35 tiling） |

### 4.3 属性规格

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| p | Int | 2 | 范数阶数。±inf 经 INT_MAX(2147483647)/INT_MIN(-2147483648) 映射传入（canndev TBE 同款判断）。V1 契约注明 p ≥ 0；负 p 为契约外输入，本实现按数学正确方式处理（见 4.5，用户已批准） |
| axes | ListInt | {} | 归约轴列表；空表示全轴 |
| keepdim | Bool | false | 归约维是否保留为 1 |
| epsilon | Float | 1e-12 | 数值稳定常数。**reduce 段不参与计算**（属性保留仅为对齐 REG_OP 契约；开根与夹 epsilon 是 LpNormUpdate 的职责） |

### 4.4 数据类型支持

| dtype | 输入 x | 输出 y | 备注 |
|-------|:------:|:------:|------|
| FP16 | ✓ | ✓（恒同输入） | 内部升 FP32 计算累加，输出 cast 回 FP16；±inf 分支可 FP16 直算（无累加误差） |
| FP32 | ✓ | ✓（恒同输入） | 全程 FP32 |
| BF16 | ✓ | ✓（恒同输入） | 内部升 FP32 计算累加，输出 cast 回 BF16（支持面红线：REG_OP 契约含 DT_BF16，**必须有**，不得照抄兄弟算子 lp_norm_update 的 FP16/FP32 面收窄） |
| INT8 | ✗ | ✗ | 契约外 |
| 数据格式 | ND | ND（沿用输入） | 契约即 ND，无私有格式 |

### 4.5 p 分支语义表

按 p 取值的分支语义（实现为 7 个 TemplateNum 分支：P0/P1/P2/P3/P_INF/P_NINF/P_OTHER）：

| p 取值（Int 属性） | 分支 | 语义 | 数学表达 |
|---|---|---|---|
| INT_MAX = 2147483647（+inf 映射） | P_INF | 绝对值最大 | $y = \max_i \vert x_i \vert$ |
| INT_MIN = -2147483648（-inf 映射） | P_NINF | 绝对值最小 | $y = \min_i \vert x_i \vert$ |
| 0 | P0 | 非零元素计数 | $y = \sum_i (\vert x_i \vert \neq 0\ ?\ 1 : 0)$ |
| 1 | P1 | 绝对值和 | $y = \sum_i \vert x_i \vert$ |
| 2 | P2 | 平方和 | $y = \sum_i x_i^2$ |
| 3 | P3 | 立方和 | $y = \sum_i \vert x_i \vert^3$ |
| 其他整数（≥4 及负 p） | P_OTHER | Power 路径 | $y = \sum_i \vert x_i \vert^p$ |

**负 p 决策说明（用户已批准，证据链见方案设计 §5.4）**:

- V1 公开契约注明 p ≥ 0，负 p 属**契约外输入**，无兼容义务。
- canndev V1（TBE）对负 p 静默退化为 Σ|x|（`for _ in range(1, p)` 空循环）——数学错误，属实现疏漏而非设计，**不复刻**。
- canndev V2（TBE，`exp(p·log|x|)`）、ops-nn arch35 V2（`Vec::Power` 路径）、torch 2.7.1（`linalg.vector_norm` 支持任意有限负 ord）**三方均按数学正确方式处理**。
- 裁定：950 V1 负 p 统一进 P_OTHER（`Vec::Power`，与 arch35 V2 同款），数学正确。
- **含 0 元素时的行为说明**：p < 0 且 reduce 段内存在 |x_i| = 0 时，Σ|x|^p = inf（0 的负幂 → inf），输出 inf，**不报错**（与数学定义一致；torch 同款仅 warning）。该 inf 进入 LpNormUpdate 开 1/p 根后趋 0，由下游消化。
- P3 独立分支跟随 V2 保留（Mul 链比 Power 精度好、性能优，成本低）。

### 4.6 精度要求

采用混合容差判定：`|actual - golden| ≤ atol + rtol × |golden|`，同时要求 matched_ratio ≥ 0.99 且 max_abs_error ≤ 上限。各 dtype 建议值：

| 输出 dtype | atol | rtol | matched_ratio 下限 | max_abs_error 上限 |
|-----------|------|------|:-----------------:|:-----------------:|
| FP16 | 1e-3 | 1e-3 | 0.99 | 1e-3 |
| BF16 | 5e-3 | 5e-3 | 0.99 | 1e-3 |
| FP32 | 1e-4 | 1e-4 | 0.99 | 1e-3 |

**依据**（三条）：

1. **家族先例**：同仓同族 `norm/lp_norm_v2` 的 arch35 ST（`tests/st/arch35/ttk_kernel_lp_norm_v2_st.csv`）实测采用 fp16 (1e-3, 1e-3)、bf16 (5e-3, 5e-3)、fp32 (1e-4, 1e-4)，absolute_precision = 1e-3。本算子计算链是 V2 各分支去掉尾节点的前缀子集（少一步开根），同型分支误差不超过 V2，故沿用家族口径。
2. **标准基线**：`ops-precision-standard` 浮点计算类标准为 FP16 (1.95e-3, 1.95e-3)、BF16 (1.56e-2, 1.56e-2)、FP32 (9.77e-4, 1.53e-5)。上表取值均**严于**标准基线，合规且留有验收余量。
3. **实现机制**：FP16/BF16 输入内部升 FP32 累加（Cast(fp32) → 计算 → ReduceSum → Cast(out)），累加误差按 FP32 累计，误差主导项为最终一次 cast 回原 dtype 的舍入（FP16 尾数 10bit ≈ 2^-10、BF16 尾数 7bit ≈ 2^-7 量级），上表量级充分覆盖。

**分支特殊说明**：

- **P0（非零计数）**：输出为精确非负整数，应**逐位一致**（bitwise）。
- **P_INF / P_NINF（±inf）**：max/min 选择无累加误差，误差仅来自升精度与输出 cast 舍入。
- **P_OTHER（含负 p）**：`Vec::Power` 路径存在固有精度损失，README 需保留"负 p 时可能有精度差"caveat（arch35 V2 同款）；验收按上表执行，超差 case 单独评估。
- **axes 含 shape=1 维**：canndev 契约原文注明"可能有精度差"（见 8.1 第 6 条），属契约内已知行为，验收口径不变。

## 5. ACLNN API 接口定义

**不适用——本算子无 aclnn 接口**（见第 3 章说明）。按用户规则无需适配 aclnn，不生成 aclnn 接口文档。调用形态仅 GEIR 图模式（见第 6 章），后续 4.1 示例为 `test_geir_lp_norm_reduce.cpp`。

## 6. 图模式 IR 定义

- **IR 算子名称**: `LpNormReduce`
- **REG_OP 状态**: ops-nn 仓 `common/inc/op_graph/op_nn_proto_extend.h` L2332（注释块 L2304 起）已存在与 canndev **完全一致**的 REG_OP 定义，**无需新增/修改**。算子目录内 `op_graph/lp_norm_reduce_proto.h` 与其保持一致。
- **输入输出规格**: x/y 均为 `TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16})`、ND；输出 dtype/format 沿用输入，shape 由 axes/keepdim 推导（规则见 4.2）。
- **属性定义**: p(Int, 2)、axes(ListInt, {})、keepdim(Bool, false)、epsilon(Float, 1e-12f)。
- **动态 shape 支持**: 是（InferShape 逻辑与 canndev `LpNormReduceInfer` 一致；GEIR 动态图 InferShape/InferDataType 由样例看护）。

## 7. 性能要求(可选)

- 本需求**未设定硬性性能指标**（LOG.md 中 3.2 性能达标验收为可选项，视后续需要决定）。
- 参照基线：同仓 `norm/lp_norm_v2`（atvoss ReduceSch 框架，arch35）的实现水平；本算子为其计算链前缀子集，性能不应劣于 V2 同 shape/dtype 的 reduce 部分。
- 具体量化目标（如 AI Core 利用率、带宽利用率）由 1.3 方案设计与 3.2 验收阶段确定。

## 8. 约束与要求

### 8.1 计算约束

1. **不开 p 次根、不夹 epsilon**（功能红线）：输出即 Σ|x|^p；开根（Sqrt/Power(1/p)）与 epsilon 夹紧（Maxs）均为 LpNormUpdate 职责。
2. **禁用 V2 的 `ChechReduceAxisIsOne→P1` 捷径**（设计红线）：该优化依赖"结果开 1/p 根"（reduce 维全为 1 时 norm = |x|）；V1 输出 Σ|x|^p ≠ |x|，照抄会算错。**明确不做**。
3. **输出 dtype 恒等于输入**（契约红线）：无 V2 的 x=FP16→y=FP32 组合。
4. **dtype 支持面不得窄于 canndev 公开契约**：FP16/FP32/**BF16** 三种必须支持（BF16 为红线项）；同时不做契约外功能（不支持 aclnn、无私有 format、不扩 dtype）。
5. **±inf 映射判断**与 canndev TBE 一致：`p == 2147483647`（INT_MAX）→ +inf；`p == -2147483648`（INT_MIN，即 -2147483647-1）→ -inf。
6. **axes 含 shape=1 维的精度差**（契约原文，canndev 头注释）："When the attribute 'axes' is specified as the axis with a shape dimension value of 1 in the input tensor, there may be precision difference in the calculation results."——契约内已知行为，如实保留。
7. **空输入边界**：
   - p = ±inf（INT_MAX/INT_MIN）且全量 reduce 或 reduce 维长度为 0 → **报错**（max/min 无单位元；契约原文："When the tensor 'x' is empty and 'p' is infinity, we cannot reduce the whole tensor or reduce over an empty dimension."；与 torch 行为一致）。
   - 其余分支（P0/P1/P2/P3/P_OTHER）空输入 → **输出 0**（sum 单位元；非零计数空集为 0；reduce 模板天然支持）。
8. **负 p**：统一走 P_OTHER Power 路径，数学正确（见 4.5 决策说明）；含 0 元素时输出 inf，不报错。
9. **中间精度**：FP16/BF16 输入先升 FP32 再计算（Abs/Mul/Power/Reduce 均在 FP32 域），最终 cast 回原 dtype（RINT）；±inf 分支 FP16 可直算（V2 `GetPromoteType<half>=half` 先例）。

### 8.2 资源约束(可选)

- OpDef 仅 `AddConfig("ascend950")`；kernel/tiling 代码仅放 `arch35/` 子目录，无 base（A2A3）kernel —— 平台隔离红线。
- tiling data 相对 V2 删去 recp（1/p）与 epsilon 字段：`{ ReduceOpTilingData reduceTiling; float p; }`。
- workspace/UB 用量由 atvoss ReduceSch 框架统一管理，无特殊限制；不新增超出框架的资源需求。

### 8.3 确定性计算(可选)

**适用场景**: 本算子为 Reduce 类算子，适用。
- **默认支持**: 是，默认确定性实现。
- **累加顺序**: 相同输入必须产生相同输出；并行 reduce 的切分与累加顺序由 atvoss reduce 模板框架固定（同族 V2 已验证），不在运行期随机化。
- **数值精度**: P0/P_INF/P_NINF 分支无累加顺序问题（计数/选择语义天然确定）；求和类分支（P1/P2/P3/P_OTHER）的并行累加顺序由 tiling 决定，同一 tiling 下结果可复现。
- **性能影响**: 确定性实现无额外性能开销（复用框架既有切分策略，不引入锁或串行化）。
- **实现策略**: 复用 atvoss ReduceSch 框架的多核切分 + 树形/顺序归约，tiling 参数决定切分，输出与 tiling 一一对应。

### 8.4 特殊约束(可选)

1. **算子废弃预告**（契约原文）：V1 将来由 LpNormReduceV2 替代（"This operator will be deprecated in the future. Replace it with LpNormReduceV2 operator."）；本次开发目标仍为 V1（用户原始需求第 1 条），REG_OP 一字不改。
2. **REG_OP 复用**：使用 ops-nn 已有定义（`op_nn_proto_extend.h` L2332），与 canndev 完全一致，无需新增。
3. **调用形态**：仅 GEIR 图模式，与 V1 兄弟算子 LpNormUpdate 一致；不提供 aclnn、torch_npu 单算子、torch.compile 入图支持。

## 9. 可行性评估

**结论：可行**（同族先例 + 计算链前缀子集，无新增计算原语）。

- **技术路线**（已获用户批准，详见方案设计 §3）：复用 ops-nn 同仓 `norm/lp_norm_v2` 的 **atvoss ReduceSch 归约模板框架**——该框架已在 950（arch35）落地验证（`op_kernel/lp_norm_v2_apt.cpp` + `arch35/{dag,tiling_key,tiling_struct}.h` + `op_host/arch35/lp_norm_v2_tiling_arch35.cpp`），属同族已验证先例。
- **本算子 DAG** = V2 各分支去掉开根（Sqrt/Power(1/p)）与 epsilon 夹紧（Maxs）尾节点的**前缀子集**：CopyIn → Cast(fp32) → [Abs/Mul/Compare+Select/Power] → Reduce{Sum/Max/Min} → Cast(out) → CopyOut。全部计算原语（Abs/Mul/Compare/Select/ReduceSum/ReduceMax/ReduceMin/Power/Cast）均为 V2 已用原语，无新增。
- **7 分支 TemplateNum**：P0/P1/P2/P3/P_INF/P_NINF/P_OTHER。
- **p 读取差异**：V1 的 p 为 Int 属性 → 整数比较分派（`p==INT_MAX→INF`、`p==INT_MIN→NINF`、`0/1/2/3/其他`），无需 V2 的 Isclose 浮点比较。
- **tiling 框架照抄 V2**：`ReduceOpCompileInfo` + `TilingPrepare`（核数/UB/cache line）+ `Tiling4ReduceOp<Dag>` 按 dtype×分支实例化 + `GEN_REDUCE_TILING_KEY`（reduce pattern + 4bit TemplateNum，decl 含 batch-invariant 组合）。

**关键风险**（继承方案设计 §8，进入开发前闭环）：

| # | 风险项 | 等级 | 处置 |
|---|--------|------|------|
| 1 | atvoss `Vec::Cast<float, half>` 对 bf16 数据的语义（V2 tiling 对 BF16 复用 half 实例化，Cast 对 bf16 的正确性未白盒验证） | 中 | 实现期白盒/单测验证，必要时改为显式 `bfloat16_t` 实例化 |
| 2 | INT_MIN 读 Int 属性的符号与宽度（int32 vs int64，-2147483648 在 int32 下溢出风险） | 低 | 对齐 REG_OP Int（int64）实现，UT 覆盖 INT_MAX/INT_MIN 边界 |
| 3 | 空输入 ±inf 报错位置（tiling 期 vs kernel 期） | 低 | 设计倾向 tiling 期报错（更早失败），实现期确认 reduce 模板对空输入的既有行为 |
| 4 | 负 p 走 Power 路径的精度差 | 低 | 与 arch35 V2 同款 `Vec::Power`；ST 验收覆盖 p=-1/-2，超差 case 单独评估（README caveat） |

## 10. REG_OP 契约原文（一字不差引用）

> 来源：`canndev/ops/built-in/op_proto/inc/math_ops.h` L1188-1222（头注释 + REG_OP）。ops-nn 仓 `common/inc/op_graph/op_nn_proto_extend.h` L2304-2339 存在内容一致的同款定义（仅缩进不同，REG_OP 语句逐字一致），本算子直接复用。

```cpp
/**
* @brief Computes LpNormReduce.

* @par Inputs:
* x: A ND tensor of type float16, bfloat16, float32.
*
* @li p: An optional int, "inf" or "-inf", default value is 2, p >= 0.
* @li axes: ListInt, an optional attribute, indicates dimensions over which to compute the norm.
* Default is {}, meaning all axes will be computed.
* @li keepdim: An optional bool. If set to true, the reduced dimensions are retained in the result
* as dimensions with size one. Default is false.
* @li epsilon: An optional float. A value added to the denominator for numerical stability. Default is 1e-12.

* @par Outputs:
* y: A ND tensor has the same dtype as "x". The shape of "y" is depending on "axes" and "keepdim".

* @attention Constraints:
* @li When the attribute "axes" is specified as the axis with a shape dimension value of 1 in the input tensor,
* there may be precision difference in the calculation results.
* @li When the tensor "x" is empty and "p" is infinity, we cannot reduce the whole tensor or reduce over an empty dimension.

* @attention Constraints:
* This operator will be deprecated in the future. Replace it with LpNormReduceV2 operator.

* @par Third-party framework compatibility
* Compatible with the Pytorch operator LpNormReduce.
*/
REG_OP(LpNormReduce)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Int, 2)
    .ATTR(axes, ListInt, {})
    .ATTR(keepdim, Bool, false)
    .ATTR(epsilon, Float, 1e-12f)
    .OP_END_FACTORY_REG(LpNormReduce)
```

```

## PLAN 模板

```markdown
---
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
iteration_count: 3
iterations:
  - id: 1
    goal: "骨架搭建"
    wave1:
      a1_main:
        scope: "单 TilingKey 骨架"
      a1_p:
        - task_name: "probe_tiling1"
          tiling_key: "TilingKey_1"
          dtype: "float16"
          memory_strategy: "single_buffer"
      b:
        scope: "L0 基础用例"
    wave2:
      a2:
        scope: "核心路径 UT"
    acceptance:
      ut: "核心路径 UT 通过"
      st: "L0 用例覆盖完整"

  - id: 2
    goal: "策略整合"
    wave1:
      a1_main:
        scope: "整合迭代一穿刺结果 → 多 TilingKey 实现"
      a1_p:
        - task_name: "probe_full_dtype"
          tiling_key: "TilingKey_2"
          dtype: "float32"
          memory_strategy: "double_buffer"
      b:
        scope: "C++ 多 shape 用例"
    wave2:
      a2:
        scope: "Tiling 分支 UT 覆盖"
    acceptance:
      ut: "Tiling 分支 UT 覆盖达标"
      st: "多 shape 用例通过"

  - id: 3
    goal: "全量覆盖"
    wave1:
      a1_main:
        scope: "全功能实现"
      a1_p: []
      b:
        scope: "C++ 全量用例"
    wave2:
      a2:
        scope: "全覆盖 UT"
    acceptance:
      ut: "UT 全覆盖且无回归"
      st: "全部必需用例已执行"
---

# {{ op.name }} 迭代执行计划

本模板用于生成 `operators/{{ op.name }}/docs/PLAN.md`。最终内容必须使用简体中文，并与 `DESIGN.md` 的模板划分、TilingKey 和 spec.yaml 字段保持一致。

**YAML frontmatter 规范**：
- `iteration_count`：迭代总数，取值 ∈ {1, 2, 3}
- `iterations`：迭代列表，长度必须等于 iteration_count
- 每个迭代包含 `id`、`goal`、`wave1`、`wave2`、`acceptance` 字段
- `wave1.a1_p`：穿刺任务列表，空列表表示无穿刺
- `wave1.a1_main.scope`、`wave1.b.scope`、`wave2.a2.scope`：任务范围描述
- `acceptance.ut`、`acceptance.st`：验收标准

**Markdown 正文规范**：
- 正文章节根据 iteration_count 动态生成
- iteration_count = 1：只生成"全覆盖目标"和"穿刺结果判定"
- iteration_count = 2：生成"迭代一穿刺列表"、"迭代二整合与全覆盖目标"和"穿刺结果判定"
- iteration_count = 3：生成全部章节（保持向后兼容）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml 生成初始迭代计划 | YYYY-MM-DD | [gitId] |

<!-- 以下章节根据 iteration_count 动态生成 -->

<!-- BEGIN iteration_count >= 2 -->
## 迭代一穿刺列表

目标：完成单 dtype、核心 shape、核心 TilingKey 的骨架搭建，并并行穿刺其他关键 TilingKey。

| 任务类型 | TilingKey | Dtype | Shape/场景 | Memory Strategy | 验收点 |
| --- | --- | --- | --- | --- | --- |
| 主线 | TilingKey_0 | 从 spec 选择主要 dtype | 核心正常 shape | 明确 UB/workspace 策略 | 编译通过 + L0 核心用例通过 |
| 穿刺1 | TilingKey_1 | 同主线 dtype | 关键边界或广播场景 | 明确 UB/workspace 策略 | 穿刺结果可复用或形成风险结论 |
<!-- END iteration_count >= 2 -->

<!-- BEGIN iteration_count = 3 -->
## 迭代二整合目标

说明迭代一成功穿刺项如何整合到主线，实现多 TilingKey 和单 dtype 多 shape 覆盖。

## 迭代二穿刺列表

目标：提前验证迭代三的难点，例如全 dtype、复杂边界、广播、动态 shape 或性能路径。

| 任务类型 | 验证目标 | 输入规格 | dtype | 预期结论 |
| --- | --- | --- | --- | --- |
| 穿刺1 | 全 dtype 或关键边界 | 来自 spec.yaml | 来自 supported_combinations | 成功/风险/需修订 |
<!-- END iteration_count = 3 -->

<!-- BEGIN iteration_count >= 1 -->
<!-- iteration_count = 2 时生成"迭代二整合与全覆盖目标"；iteration_count = 3 时生成"迭代三全覆盖目标" -->
## 迭代{N}全覆盖目标

| 覆盖维度 | 内容 | 来源 | 说明 |
| --- | --- | --- | --- |
| 全 dtype | 来自 `dtype_policy.supported_combinations` | spec.yaml | 覆盖所有输出 dtype |
| shape/broadcast | 来自 `outputs[].shape_rule` 和 `broadcast` | spec.yaml | 覆盖正常、边界和广播 case |
| boundary/extreme | 来自 `boundary_conditions` 和 `extreme_inputs` | spec.yaml | 覆盖有效边界和数值极端输入 |
| precision | 来自 `numerical_tolerance.per_dtype` | spec.yaml | 验收标准与 TEST.md 一致 |
<!-- END iteration_count >= 1 -->

## 穿刺结果判定

| 状态 | 判定标准 | 后续处理 |
| --- | --- | --- |
| 成功 | 编译通过，核心用例通过，设计假设成立 | 复用到主线 |
| 部分成功 | 部分 case 通过，存在明确限制 | 记录限制，调整后续迭代范围 |
| 失败 | 编译失败、精度失败或资源预算不可行 | 归档问题，下一迭代重做或回到方案设计修订 |

```
