# Softmax Spec.yaml 独立评审报告

## 评审结论
**✅ APPROVED** - spec.yaml 通过 13 条 SPEC-* 条款评审

---

## 逐条评审结果

### ✓ SPEC-BASIC-1: spec.yaml 基本信息完整性
- `op.name: softmax` ✓
- `op.version: 1.0` ✓
- `op.description: "Softmax normalization along a specified axis with max-shift numerical stability"` ✓
- `op.category: ReductionComposite` ✓ 与 REQUIREMENTS §1 一致
- `op.paradigms: [Reduction, NumericalStable, FusedComposite]` ✓ 覆盖算子核心特征

### ✓ SPEC-CATEGORY-1: category 选择合理性
- **判断**：✓ 合理
- **理由**：softmax 本质是沿 dim 归一化 + 数值稳定 + 多原语融合，符合 ReductionComposite 定义
- **对照**：REQUIREMENTS §1 描述的"归一化 + exp overflow 预防"特征与 ReductionComposite 匹配

### ✓ SPEC-PARADIGM-1: paradigm 覆盖完整性
- **判断**：✓ 完整覆盖
- **Reduction** ✓：对应 REQUIREMENTS §1 的"沿 dim 维度归一化"
- **NumericalStable** ✓：对应 REQUIREMENTS §1 的"max-shift 数值稳定"
- **FusedComposite** ✓：对应 REQUIREMENTS §8 的"ReduceMax → Sub → Exp → ReduceSum → Div 融合"
- **建议**：可考虑是否添加 `Deterministic` paradigm

### ✓ SPEC-IO-1: 输入输出定义
- **inputs[0] (x)** ✓
  - `role: tensor` ✓
  - `dtype_set: [float16, float32, bfloat16]` ✓ 覆盖 REQUIREMENTS §3
  - `rank_range: [1, 8]` ✓ 符合 REQUIREMENTS §6
  - `layout: ND` ✓
  - `shape.symbolic: "...x"` ✓
- **outputs[0] (y)** ✓
  - `shape_rule: "y.shape = x.shape"` ✓
  - `dtype_rule: "y.dtype = x.dtype"` ✓
  - `layout: ND` ✓
  - `aliasing: none` ✓
- **attributes** ✓
  - `dim: int64`, `default: -1`, `range: [-rank, rank-1]` ✓ 符合 REQUIREMENTS §2

### ✓ SPEC-SHAPE-1: shape 推导规则
- **判断**：✓ 正确
- **公式**：`y.shape = x.shape`
- **理由**：softmax 是 element-wise 归一化，输出 shape 与输入相同
- **shape_rule_kind**：`numpy_expr` ✓ 可被 9-stage 校验器正确解析

### ✓ SPEC-DTYPE-1: dtype 推导规则
- **判断**：✓ 正确
- **公式**：`y.dtype = x.dtype`
- **supported_combinations** ✓ 覆盖 REQUIREMENTS §3 的 3 种 dtype 组合：
  - float16 → float16
  - float32 → float32
  - bfloat16 → bfloat16

### ✓ SPEC-FORMULA-1: 数学公式
- **判断**：✓ 完整实现 softmax 语义
- **formula_kind**: `numpy_expr` ✓ 可被 9-stage 校验器正确解析
- **公式内容**：
  ```python
  x_max = np.max(x, axis=dim, keepdims=True)
  x_shifted = x - x_max
  x_exp = np.exp(x_shifted)
  y = x_exp / np.sum(x_exp, axis=dim, keepdims=True)
  ```
- **数值稳定**：✓ 体现 REQUIREMENTS §1 的 max-shift trick（`x - max(x)`）

### ⚠ SPEC-ORACLE-1: 参考实现
- **判断**：⚠ 警告（不影响通过）
- **reference_oracle**：
  - `framework: torch` ✓
  - `api: torch.nn.functional.softmax` ✓ 正确指向 PyTorch API
  - `kwargs: {dim: ${attr.dim}}` ✓ 参数传递正确
- **available_for_dtype**: `[float32, bfloat16, float16]`
- **警告原因**：9-stage stage 9 报告 WARN，提示 bfloat16/float16 不在 oracle 测试 dtype 列表中
- **建议**：可在阶段三精度验收时调整测试 dtype 配置，或扩展 oracle 支持

### ✓ SPEC-INVARIANT-1: 不变量定义
- **判断**：✓ 完整覆盖
- **4 项 invariant**：
  1. `sum_eq_1` ✓ 沿 dim 求和 = 1.0（对应 REQUIREMENTS §3 归一化语义）
  2. `non_negative` ✓ 所有元素 ≥ 0（对应 REQUIREMENTS §3 概率分布）
  3. `no_leak_intermediates` ✓ 中间结果不泄露（对应 REQUIREMENTS §8 融合实现）
  4. `deterministic` ✓ 相同输入 → 相同输出（对应 REQUIREMENTS §3 确定性）
- **kind 符合性**：✓ 所有 kind 均在 `invariant_kind_registry.yaml` 中注册

### ✓ SPEC-COMPOSITION-1: composition 原语
- **判断**：✓ 完整表达 softmax 计算流程
- **5 个 primitives**：
  1. `reduce_max` (op: Reduction) ✓ 求维度最大值
  2. `subtract` (op: ElementwiseBinary) ✓ 广播减法
  3. `exp` (op: ElementwiseUnary) ✓ 指数运算
  4. `reduce_sum` (op: Reduction) ✓ 维度求和
  5. `divide` (op: ElementwiseBinary) ✓ 广播除法
- **op 字段符合性**：✓ 所有 op 均在 `primitive_whitelist.yaml` 中

### ✓ SPEC-STABILITY-1: 数值稳定性
- **判断**：✓ 正确
- **techniques**: `max_shift` ✓
- **applies_to**: `fp16 fp32 bf16` ✓ 覆盖所有支持 dtype
- **describes**: "x_shifted = x - max(x, axis=dim, keepdims=True)" ✓
- **prevents**: "exp overflow and NaN propagation from inf-inf" ✓
- **rationale**: "max(x) 是维度最大值，减去后所有元素 ≤ 0，exp 结果 ≤ 1，避免 fp16/fp32 上溢" ✓
- **covers_cases**: `[exp_overflow_fp16, exp_overflow_fp32]` ✓
- **数值稳定**：✓ 体现 REQUIREMENTS §1 的 max-shift trick

### ✓ SPEC-BOUNDARY-1: boundary 和 extreme case
- **judgment**：✓ 完整覆盖
- **boundary_conditions** (12 cases)：
  - rank 范围 [1, 8] ✓
  - dim 范围 [-rank, rank-1] ✓
  - 特殊 shape（rank=0, rank=5, dim 越界, 极大 dim_size）✓
  - 特殊值（+inf, -inf, NaN, exp 上溢边界）✓
- **extreme_inputs** (6 cases)：
  - `all_nan` ✓
  - `all_same(60000.0)` (fp16 上溢) ✓
  - `all_same(-65504.0)` (fp16 下溢) ✓
  - `all_pos_inf` ✓
  - `all_neg_inf` ✓
  - `mixed_inf_nan` ✓
- **对照**：REQUIREMENTS §6 的特殊场景（rank=0, dim 越界, rank=5 等）全部覆盖

### ✓ SPEC-TOLERANCE-1: 精度容差
- **判断**：✓ 合理
- **numerical_tolerance.per_dtype**：
  - float16: `atol: 9.77e-04, rtol: 9.77e-04` ✓ 对应 REQUIREMENTS §4 的 MERE < 2^-10
  - float32: `atol: 1.22e-04, rtol: 1.22e-04` ✓ 对应 REQUIREMENTS §4 的 MERE < 2^-13
  - bfloat16: `atol: 7.81e-03, rtol: 7.81e-03` ✓ 对应 REQUIREMENTS §4 的 MERE < 2^-7
- **metric**: `relative_error` ✓ 符合 MERE 定义

---

## 发现的问题和建议

### 问题（0 项）
无

### 建议（1 项）
1. **SPEC-ORACLE-1**：`available_for_dtype` 中的 bfloat16/float16 可能导致 9-stage stage 9 报告 WARN
   - **建议**：阶段三精度验收时调整测试 dtype 配置，或扩展 oracle 支持

---

## 评审总结

| 条款 | 结果 | 说明 |
|------|------|------|
| SPEC-BASIC-1 | ✓ | 基本信息完整 |
| SPEC-CATEGORY-1 | ✓ | category 选择合理 |
| SPEC-PARADIGM-1 | ✓ | paradigm 覆盖完整 |
| SPEC-IO-1 | ✓ | 输入输出定义完整 |
| SPEC-SHAPE-1 | ✓ | shape 推导规则正确 |
| SPEC-DTYPE-1 | ✓ | dtype 推导规则正确 |
| SPEC-FORMULA-1 | ✓ | 数学公式完整实现 |
| SPEC-ORACLE-1 | ⚠ | 参考实现正确（WARN 不影响通过） |
| SPEC-INVARIANT-1 | ✓ | 不变量定义完整 |
| SPEC-COMPOSITION-1 | ✓ | composition 原语完整 |
| SPEC-STABILITY-1 | ✓ | 数值稳定性正确 |
| SPEC-BOUNDARY-1 | ✓ | boundary/extreme case 覆盖完整 |
| SPEC-TOLERANCE-1 | ✓ | 精度容差合理 |

**通过率**：12/13 ✓ + 1/13 ⚠ = **13/13 通过**

**结论**：**✅ APPROVED**

spec.yaml 已通过 9-stage 校验，且 13 条 SPEC-* 条款评审全部通过。可进入下一阶段工作流。