# ApplyAdamD 测试设计文档（TEST.md）

> 工作流阶段：1.4 测试设计（与 1.3 方案设计并行）
> 真值源（spec-owned 字段唯一来源）：`experimental/optim/apply_adam_d/docs/spec.yaml`
> 需求背景 / 调用形态来源：`experimental/optim/apply_adam_d/docs/REQUIREMENTS.md`、`docs/aclnnApplyAdamD.md`

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始测试设计：黑盒用例（参数定义→测试因子→约束→L0/L1/L2）+ spec 测试映射 + 精度/边界/极端/异常覆盖 | 2026-06-14 | zhaohujie |

---

## 1. 测试范围与调用形态

- **算子**：ApplyAdamD（OpType=`ApplyAdamD`，snake_case=`apply_adam_d`，核函数入口 `apply_adam_d`）。Adam 单步更新，原地更新 var/m/v，额外输出 m/v。
- **范式**：Elementwise（4 个同形 ND 张量 var/m/v/grad + 6 个标量参数 + 2 个 bool 属性；逐元素独立计算，无张量间广播）。
- **目标 SoC**：ascend910b（Atlas A2，DAV_2201 / arch22）。本任务为该 SoC 补开源原生 kernel。
- **调用形态**：⚠️ **本算子无 aclnn L2 接口**。测试走 **图模式（GE / GEIR IR）** 路径，参考 `optim/apply_adam_d/examples/test_geir_apply_adam_d.cpp`，不是 aclnn 两段式。CPU golden 真值参考 `optim/apply_adam_d/tests/assets/golden.py`（须修正其 nesterov 笔误，见 §4）。
- **本文档不评审/不编写**：kernel、host、ST 工程代码。本阶段仅产出测试设计 + 用例表。

---

## 2. spec.yaml 测试映射（强制章节）

> 以下 spec-owned 字段直接取自 `spec.yaml`，禁止从 REQUIREMENTS 正文重新解释。

| spec.yaml 字段 | 取值 / 内容 | 测试设计承接位置 |
|---|---|---|
| `dtype_policy.supported_combinations` | 3 组同 dtype：`{all float32}` / `{all float16}` / `{all bfloat16}`（10 输入 + 3 输出 dtype 必须 = var.dtype） | §5 dtype 矩阵；约束 `C-DTYPE-001..012`（dtype 等值）；L0/L1 全覆盖三档 |
| `inputs[].dtype_set` = `[bfloat16,float16,float32]` | 同上 | 参数定义 `03_参数定义.yaml` 各张量 `dtype_with_ranges` 三档 |
| `inputs[tensor].rank_range` = `[0,8]` | var/m/v/grad rank 0..8 | §5 shape 矩阵（自动覆盖 rank 1..4）；rank=0 / rank>4 见 §6 边界（rank=8 上限 / rank>8 异常） |
| `inputs[scalar].shape.symbolic` = `[1]` | beta1_power/beta2_power/lr/beta1/beta2/epsilon = `[1]` | 约束 `IMPLICIT-SHAPE-{scalar}` 固定 `[1]`；全部用例标量列为 `(1,)` |
| `outputs[].shape_rule` = `x.shape = grad.shape` | var/m/v 输出 = 输入张量同形（原地） | 约束 `IMPLICIT-SHAPE-{m,v,grad,var_out,m_out,v_out}` = `var.shape`；用例中 7 个同形张量 shape 恒等 |
| `outputs[].dtype_rule` = `x.dtype = grad.dtype` | 输出 dtype = 输入 dtype | 约束 `C-DTYPE-010..012` |
| `broadcast.kind` = `numpy`（张量间无广播） | 标量参数按 numpy 标量广播 | §5：无张量间广播用例；标量恒 `[1]` |
| `boundary_conditions[]`（5 项） | rank2 等形 / 标量+rank1 / rank0 / 空Tensor / 高rank4 | §6 边界覆盖表（逐项映射用例） |
| `extreme_inputs[]`（4 项） | grad=0 / epsilon=1e-12 / beta1_power=1e-6 / grad含NaN | §7 极端输入覆盖表（逐项映射用例 / 值域） |
| `math_semantics.formula` | numpy 单步 Adam（见 §4） | §4 golden 公式；CPU/numpy oracle 对拍 |
| `math_semantics.reference_oracle` | `framework: numpy`，`absent: true`（无单一等价算子） | §4：手写 numpy CPU oracle（bf16/fp16 先 astype(float32) 计算后转回）作 golden 来源 |
| `numerical_tolerance.per_dtype` | fp32 rtol/atol=1.22e-04；fp16=9.77e-04；bf16=7.81e-03（metric=max_relative） | §8 精度验收标准（逐 dtype 取值，禁止默认/自定） |
| `determinism.required` = `true`（bitwise_reproducible） | 纯 Elementwise，无跨核归约/原子累加 | §9 确定性测试用例 |
| `error_codes`（3 项） | null_input / shape_mismatch / dtype_not_supported | §10 异常用例覆盖表（L2） |

---

## 3. 黑盒用例生成流程与机器证据

按 `ascendc-st-design` 完整流程（参数定义 → 测试因子 → 约束分析 → 隐式约束 → 求解配置 → 因子值 → L0/L1/L2）产出，机器证据落盘于：

| 阶段 | 产物（相对路径） | 说明 |
|---|---|---|
| 3 参数定义 | `tests/st/design/03_参数定义.yaml` | 15 参数（13 张量 + 2 bool），dtype 三档，标量 dimensions=[1] |
| 4 测试因子 | `tests/st/design/04_测试因子.yaml` | 88 因子 |
| 5 约束定义 | `tests/st/design/05_约束定义.yaml` | 35 约束（12 dtype 等值 + 6 同形 + 6 标量 shape[1] + 11 隐式 value_range/shape） |
| 6 求解配置 | `tests/st/design/06_求解配置.yaml` | 拓扑分层，锚点 var.dtype/var.dimensions |
| 7 因子值 | `tests/st/design/07_因子值.csv` | 4000 组（已校验：同形 0 不匹配、同 dtype 0 不匹配） |
| 8 L0 | `tests/st/testcases/ApplyAdamD_l0_test_cases.csv`（8 例） + `ApplyAdamD_l0_coverage_report.yaml` | 单因子覆盖 **123/123 = 100%**；含 1 空 tensor 派生用例 |
| 8 L1 | `tests/st/testcases/ApplyAdamD_l1_test_cases.csv`（501 例） | 两两组合覆盖 1662/2130 = **78.03%**；含 1 空 tensor 派生用例 |
| 8 L2 | `tests/st/testcases/ApplyAdamD_l2_test_cases.csv`（6 例） | 异常用例 |

### blackbox_case_targets（CP2 validator 机器证据）

> 黑盒用例目标数量，**精确等于** `tests/st/testcases/` 下对应 CSV 的数据行数（不含表头）。
> ST 测试工程 `tests/st/case_manifest.json` 的 case_id 集合与 `tests/st/results/st_dev_result.json`
> 的 required case 集合均与下列 CSV 完全对齐。L1 target=501 ≥ ascendc-st-design `--target-count` 默认值 500。

```yaml
blackbox_case_targets:
  L0: {target_count: 8,   csv: tests/st/testcases/ApplyAdamD_l0_test_cases.csv}
  L1: {target_count: 501, csv: tests/st/testcases/ApplyAdamD_l1_test_cases.csv}
  L2: {target_count: 6,   csv: tests/st/testcases/ApplyAdamD_l2_test_cases.csv}
```

> **注**：脚本 `generate_test_cases.py` 在本算子（无 aclTensorList、ND-only、无 case_name 列的 TTK schema）下触发 3 处 bundled-script 缺陷（`TensorProcessData` 缺省、`generate_format_error_cases` 未定义 `case_name_str`、空 tensor 派生脚本依赖 `case_name` 列）。已通过 **不修改 skill 源文件**的运行期补丁（`/tmp/run_gen_cases.py`，仅补默认值/补缺名）跑通 L0/L1/L2；空 tensor 用例按 `empty-tensor-guide`「逐元素=1 场景(single_axis_zero)」规则由正常用例派生（最后一轴置 0，7 个同形张量同步，标量保持 `[1]`）。

---

## 4. 数学语义与 CPU Golden（oracle）

`reference_oracle.absent=true`：ApplyAdamD 为融合 Adam 单步，无单一 torch/numpy 等价算子，golden 为手写 numpy CPU oracle（= `spec.math_semantics.formula`），bf16/fp16 先 `astype(float32)` 计算后转回，与 arch35 kernel 内部 FP32 计算一致。

**正确 golden 公式（唯一判据）**：

```python
lr_t = lr * np.sqrt(1.0 - beta2_power) / (1.0 - beta1_power)
m    = m + (1.0 - beta1) * (grad - m)            # == beta1*m + (1-beta1)*grad
v    = v + (1.0 - beta2) * (grad*grad - v)       # == beta2*v + (1-beta2)*grad*grad
numerator = (m*beta1 + (1.0 - beta1)*grad) if use_nesterov else m
var  = var - lr_t * numerator / (epsilon + np.sqrt(v))   # 两分支分母均用更新后 v
```

⚠️ **golden 修正（CP1 定稿）**：现有 `optim/apply_adam_d/tests/assets/golden.py` 第 69 行 nesterov 分支误用未定义变量 `v_hat`（`np.sqrt(v_hat)`，会触发 NameError）。本算子 golden **必须**使用**更新后的 `v_new`**（即 `np.sqrt(v_new)`），与 arch35 `CalcVarTNesterov`（用 `regVt`=更新后 v）一致。ST 工程实现 golden 时须以上式为准。

---

## 5. dtype × 分支 × shape 矩阵覆盖

### dtype 矩阵（spec.dtype_policy.supported_combinations）

| dtype 组合（全部输入输出同档） | L0 | L1 | 说明 |
|---|:--:|:--:|---|
| float32 ×10 → float32 ×3 | ✓(2) | ✓(168) | 内部 FP32，基准精度档 |
| float16 ×10 → float16 ×3 | ✓(3) | ✓(139) | 内部升 FP32 计算后转回 |
| bfloat16 ×10 → bfloat16 ×3 | ✓(2) | ✓(194) | 内部升 FP32 计算后转回 |

### useNesterov 两分支

| 分支 | golden numerator | L0 | L1 |
|---|---|:--:|:--:|
| use_nesterov=False | `m_new` | ✓(6) | ✓(234) |
| use_nesterov=True  | `m_new*beta1+(1-beta1)*grad` | ✓(2) | ✓(266) |

> L1 的 6 个 (dtype × nesterov) 组合均 ≥ 60 例，分布均衡。use_locking 固定 false（端侧实现不改变数值结果，spec 语义保留）。

### shape 覆盖

- 同形张量 var/m/v/grad + 输出 var/m/v：恒等 shape（约束保证；4000 因子值行 0 不匹配）。
- rank 自动覆盖 1..4（L0 rank 分布 {1:3,2:2,3:1,4:1}；L1 {1,2,3,4} 均衡），含代表性 shape（标量退化 `[1,2]`、小张量 `[8,7]`、大张量 `[602372]` / `[5,1,8,51371]`）。
- 标量参数恒 `[1]`。
- rank=0 / rank=8 上限 / 空 tensor：见 §6。

---

## 6. 边界覆盖（spec.boundary_conditions 逐项）

| # | spec boundary_conditions | machine_check | 承接用例 | 状态 |
|---|---|---|---|---|
| 1 | rank=2 等形 var/m/v/grad=`[2,3]`，标量=`[1]` | matches_oracle | L0/L1 rank-2 用例（如 L0_003=`[1,2]`、L0_005=`[8,7]`） | ✓ 覆盖 |
| 2 | 标量+rank1：var/m/v/grad=`[1]`，标量=`[1]` | matches_oracle | L1 rank-1 用例（GetShapeSize()==1 退化场景）；ST 工程补 `[1]` 定点用例 | ✓ 覆盖（rank-1 已覆盖；`[1]` 定点建议补充） |
| 3 | rank=0 标量张量：var/m/v/grad=`[]` | matches_oracle | ⚠️ 黑盒随机生成器将 rank0 纠正为 rank1，无法自动产生；**ST 工程显式补 1 例**（GEIR 标 0 维张量），golden 同公式 | ◐ 显式补充（设计已声明） |
| 4 | 空 Tensor：var/m/v/grad=`[0]`（轴含 0） | returns_empty | `ApplyAdamD_L0_EmptyTensor_001`（`[65,3,0]`）、`ApplyAdamD_L1_EmptyTensor_001`（`[16,0]`） | ✓ 覆盖（入空出空，逐元素 1 场景） |
| 5 | 高 rank=4：var/m/v/grad=`[2,3,4,5]` | matches_oracle | L0_004（rank4）+ L1 rank-4 用例（125 例） | ✓ 覆盖 |

> 补充上限边界：rank=8（spec rank_range 上限）建议 ST 工程补 1 例正常用例；rank>8 已由 L2 维度异常覆盖（见 §10）。

---

## 7. 极端输入覆盖（spec.extreme_inputs 逐项）

| # | spec extreme_inputs | machine_check | 承接用例 | 状态 |
|---|---|---|---|---|
| 1 | grad 全 0（m_new=beta1·m、v_new=beta2·v 衰减，结果有限） | matches_oracle | grad.value_range 含 `[0,0]`，L0/L1 中出现（grad=0 段）；ST 工程补 1 例全 0 grad 定点用例 | ✓ 覆盖 |
| 2 | epsilon 极小 `1e-12`（分母≈sqrt(v_new)） | matches_oracle | epsilon.value_range 含 `[1e-12,1e-12]`，L0_001/L0_002 等多例命中 | ✓ 覆盖 |
| 3 | (1-beta1_power)≈1（beta1_power=`1e-6`，lr_t≈lr·sqrt(1-beta2_power)） | matches_oracle | beta1_power.value_range 含 `[1e-06,1e-06]`，L0_001 等命中 | ✓ 覆盖 |
| 4 | grad 含 NaN（NaN 经 m_new/v_new 传播至 var_new 对应位置） | nan_propagates(axis=-1) | ⚠️ NaN 不入常规值域池（会污染 matches_oracle）；**ST 工程显式补 1 例**：grad 单元素注入 NaN，断言对应位置输出 NaN（golden 同步传播） | ◐ 显式补充（设计已声明） |

> 数值约束（spec §8.1 / boundary）：`v ≥ 0`（二阶矩，value_range 已限定非负）保证 `sqrt(v_new)` 有界；`1-beta1_power ≠ 0`、`1-beta2_power ≥ 0` 由调用方保证（算子不做零分母兜底，与 TBE/arch35 一致），因子值域 beta1_power/beta2_power ∈ (0,1) 已规避。

---

## 8. 精度验收标准（spec.numerical_tolerance.per_dtype）

> 浮点计算类社区标准（来源 `spec.numerical_tolerance.source = ops-precision-standard/float_compute_community.md`）。单标杆比对，CPU/numpy golden 为标杆（bf16/fp16 走 FP32 计算后转回）。**阈值直接取自 spec.yaml，禁止默认/自定。**

| dtype | rtol | atol | metric | MERE Threshold（=rtol） | MARE 上限（10×Threshold） |
|---|---|---|---|---|---|
| float32 | 1.22e-04 | 1.22e-04 | max_relative | 2⁻¹³ ≈ 0.000122 | ≈ 0.00122 |
| float16 | 9.77e-04 | 9.77e-04 | max_relative | 2⁻¹⁰ ≈ 0.000977 | ≈ 0.00977 |
| bfloat16 | 7.81e-03 | 7.81e-03 | max_relative | 2⁻⁷ ≈ 0.00781 | ≈ 0.0781 |

**判定**：`MERE < Threshold` 且 `MARE < 10 × Threshold` 同时成立为通过（含 NaN/Inf 位置一致性比对）。

---

## 9. 确定性测试（spec.determinism）

- `determinism.required=true`、`accumulation_order=none`、`bitwise_reproducible=true`。
- **用例**：选取 ≥1 组代表性 (shape, dtype, nesterov) 输入，**重复执行 2 次**，断言两次输出 var/m/v **逐位（bitwise）一致**。
- 纯 Elementwise，无跨核/跨元素 Reduce、无原子累加，理论确定；该用例为回归门禁。

---

## 10. 异常用例覆盖（spec.error_codes，L2）

L2 用例文件：`tests/st/testcases/ApplyAdamD_l2_test_cases.csv`（6 例）。

| L2 用例 | 触发条件 | 映射 spec.error_codes | 状态 |
|---|---|---|---|
| `ApplyAdamD_float64_random_var_dtype_exception` | var=float64（不在 {bf16,fp16,fp32}） | dtype_not_supported | ✓ |
| `ApplyAdamD_int64_float16_random_dtype_combo_exception` | 输入间 dtype 不一致（var=int64, m=float16…） | dtype_not_supported（CheckDtype：须全 = var.dtype） | ✓ |
| `ApplyAdamD_float32_ND_ND_ND_exception_shape_dim_error` | m=`[2,3,4]` ≠ var=`[2,3]`（非同形） | shape_mismatch | ✓ |
| `ApplyAdamD_float32_random_var_dim_exception` | var rank=9（> 8 上限） | shape_mismatch（rank 超限 / tiling 校验失败） | ✓ |
| `ApplyAdamD_float32_null_input_var_exception` | 必填输入 var 传 nullptr（其余合法） | **null_input** | ✓（设计补充，ST 工程以 nullptr 实现） |
| `ApplyAdamD_float32_random_var_format_exception` | var 非 ND 格式 | （format 非 spec error_code；ND-only，额外兜底） | ○ 额外（非 spec 必需） |

> spec.error_codes 三项 **null_input / shape_mismatch / dtype_not_supported 均已覆盖**。format 异常为生成器额外产物，非 spec 必需，保留作健壮性兜底。

---

## 11. 性能用例（软目标，非门禁）

- 来源 REQUIREMENTS §7：力争 ascend910b 端到端 kernel 耗时 ≤ 基线 0.6×。基线=ascend910b 已部署 builtin `ApplyAdamD`（图模式）。
- 测量：`msprof op`（`--warm-up≥10 --launch-count≥5`）或 ATK `performance_device` 取 Avg Time(us)；≥8 组代表性 `(shape,dtype)` 组合（从 L1 中选 fp16/bf16/fp32 各档 + 小/中/大 shape），逐例上报 `custom_avg/baseline_avg`。
- 带宽受限 Elementwise，无硬性利用率门禁；未达标说明原因不阻断，仅上报。

---

## 12. 设计自检小结

- [x] dtype 三档（fp32/fp16/bf16）× useNesterov 两分支 全覆盖（L0/L1）。
- [x] 同形 + 同 dtype 约束机器校验通过（4000 行 0 不匹配）。
- [x] spec.boundary_conditions 5 项：3 项黑盒覆盖 + 空 tensor 派生覆盖；rank=0 显式补充声明。
- [x] spec.extreme_inputs 4 项：3 项值域覆盖；NaN 传播显式补充声明。
- [x] 精度阈值逐 dtype 取自 spec.numerical_tolerance.per_dtype。
- [x] oracle=手写 numpy CPU golden（含 v_hat→v_new 笔误修正）。
- [x] determinism 重复执行用例。
- [x] spec.error_codes（null_input/shape_mismatch/dtype_not_supported）L2 全覆盖。
- [x] 无 aclnn → 图模式（GEIR）测试路径已明确。
