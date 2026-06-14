# ApplyFtrl 测试设计文档（1.4 测试设计）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（1.4 测试设计，与 1.3 方案设计并行） | 2026-06-15 | zhaohujie |

> **真值源声明**：本文档 dtype 矩阵 / shape 约束 / 边界 / 极端输入 / 精度判据 / oracle / 确定性
> 全部以 `experimental/optim/apply_ftrl/docs/spec.yaml`（L0 数学契约）为唯一真值源，并经
> `docs/SPEC_REVIEW.md`（1.2.5R，状态 ✅通过）确认。`REQUIREMENTS.md` 仅用于解释需求背景、调用
> 方式与验收来源，不覆盖 spec-owned 字段。

---

## 1. 测试范围与目标

- **算子**：apply_ftrl（OpType `ApplyFtrl`），范式 Elementwise，目标芯片 **ascend910b**（DAV_2201）。
- **功能**：FTRL-proximal 优化器，**原地更新** var/accum/linear（8 输入 + `use_locking` 属性）。
- **验证内容**：端到端计算正确性（三原地输出 var/accum/linear 均参与精度比对）、dtype/shape 覆盖、
  边界与极端输入行为、确定性、（软目标）性能。
- **不在本范围**：算子源码实现；执行/上板（属测试执行场景 CP2/CP3）；arch35（ascend950）路径。

## 2. 测试路由（含降级说明）

`ApplyFtrl` **无 CANN 已部署 aclnn 接口**、**无 PyTorch 等价**、**无单一 numpy/torch callable**
（TF/GE 融合优化器）。据此确定测试路由优先级：

| 优先级 | 路由 | 适用条件 | 说明 |
|-------|------|---------|------|
| 1 | **C++ 原生 ST**（`st_cpp`/`st_real`） | registry-invoke 自带 kernel + 派生 aclnn 两段式封装可用 | 首选。`test_aclnn_apply_ftrl.cpp` 调 `aclnnApplyFtrlGetWorkspaceSize`/`aclnnApplyFtrl`，CPU golden（numpy/fp64）对拍三输出 |
| 2 | **Kernel UT**（`ut_host`/ICPU_RUN_KF） | 派生 aclnn 封装未落地或 ATK pyaclnn 因无已部署 aclnn 不可用 | 降级路由：直调 `__global__` kernel（CPU 孪生），对拍 CPU golden |
| 3 | GE 图模式（geir） | 仅供基线/参考 | 对标内建 `ApplyFtrl`（性能基线，见 §13） |

> **降级判定**：ATK `pyaclnn` 后端依赖已部署 aclnn `.so`；本算子的 aclnn 为本任务派生（非 CANN
> 已部署），故 ATK pyaclnn **不可直接调用内建 ApplyFtrl**。测试工程开发阶段优先用 registry-invoke
> 自带 kernel 的派生 aclnn 走 C++ ST；若该封装未就绪，则降级到 Kernel UT（ICPU_RUN_KF）。
> 黑盒用例（L0/L1/L2 CSV）与路由无关，由测试工程开发阶段按上述路由装配。

## 3. spec.yaml 测试映射（强制）

| spec.yaml 字段 | 测试设计承接位置 | 用例落地 |
|----------------|-----------------|---------|
| `dtype_policy.supported_combinations`（全 bf16 / 全 fp16 / 全 fp32，8 输入+3 输出同 dtype） | §4 dtype 矩阵 | L0/L1 dtype 维度（`var.dtype` 锚，其余 = var.dtype）；L2 dtype-not-supported / dtype-mismatch |
| `outputs[].shape_rule`（var/accum/linear.shape = grad.shape） + `shape_constraints.global_constraints`（四张量同 shape；标量 0-D 或 [1]） | §5 shape 用例 | L0/L1 var rank 1–8（accum/linear/grad/输出 = var.shape）；标量 0-D 与 [1] 双形态 |
| `broadcast.kind: numpy`（仅 scalar 广播到张量 shape） | §5 广播说明 | 标量 lr/l1/l2/lr_power 0-D/[1] 广播到张量 shape；张量间不广播 |
| `boundary_conditions[]`（5 项） | §6 边界用例 | 见 §6 逐项映射 |
| `extreme_inputs[]`（3 项） | §7 极端输入用例 | L1 三条 extreme 用例 |
| `math_semantics.formula` + `reference_oracle`（absent=true） | §9 oracle/golden | CPU golden（numpy，fp64/fp32）按 spec formula 实现 |
| `numerical_tolerance.per_dtype` | §8 精度验收标准 | rtol/atol 逐 dtype 取值；MERE/MARE 社区标准 |
| `determinism`（required=true, bitwise_reproducible） | §10 确定性测试 | 重复执行一致性用例 |
| `math_semantics.invariants`（accum_out_nonneg） | §6 / §11 | 正常用例校验 accum 输出 ≥ 0 |

## 4. dtype 矩阵（来源：spec `dtype_policy.supported_combinations`）

8 个输入（var/accum/linear/grad/lr/l1/l2/lr_power）与 3 个输出（var/accum/linear）**dtype 必须完全一致**，
无类型推导/提升、无混合精度入参。内部计算 fp32（bf16/fp16 入口 Cast 升精度，末尾 Cast 回原 dtype）。

| 组合 | 全部张量/标量 dtype | 输出 dtype | 内部计算 dtype | 用例级别 |
|------|----------------------|-----------|----------------|---------|
| C1 | float32 | float32 | float32（直接） | L0 + L1 |
| C2 | float16 | float16 | **float32**（Cast 升精度） | L0 + L1 |
| C3 | bfloat16 | bfloat16 | **float32**（Cast 升精度） | L0 + L1 |

- 约束实现：`05_约束定义.yaml` 以 `var.dtype` 为锚，`C-DTYPE-*` 计算约束令其余 10 个 dtype = var.dtype。
- 三组合在 L0（单因子覆盖，100%）与 L1（pairwise，506 条）均覆盖；机器证据见 §14。
- **不支持** dtype（int8/int32/float64 等）→ L2 dtype-not-supported（见 §12）。

## 5. shape / 动态 shape / 广播用例（来源：spec `outputs[].shape_rule` / `shape_constraints` / `broadcast`）

- **张量 shape**：var/accum/linear/grad **shape 完全一致**（逐元素）。L0/L1 覆盖 **var rank 1–8**
  （`var.dimensions` 锚，accum/linear/grad/varOut/accumOut/linearOut = var.shape）。元素数封顶 65536
  （ST 可执行规模；见 §16 说明），含对齐/非对齐尾块的混合。
- **标量 shape**：lr/l1/l2/lr_power 为 **0-D（`[]`）或 1 元素 1-D（`[1]`）**两种形态，均在 L0/L1 覆盖
  （`lr.dimensions ∈ {0,1}` → shape `[] / [1]`）。
- **广播**：仅标量（lr/l1/l2/lr_power）广播到张量 shape；张量之间不广播。
- **动态 shape**：算子 def 声明 `DynamicShapeSupportFlag/DynamicRankSupportFlag/DynamicCompileStaticFlag`
  均 true；本测试以多样 rank/size 静态 shape 覆盖动态分支的等价输入空间（kernel 运行时按 tiling 处理）。

## 6. 边界条件用例（逐项映射 spec `boundary_conditions[]`）

| # | spec boundary_conditions[].case | machine_check | 测试落地 |
|---|--------------------------------|---------------|---------|
| B1 | 标量输入为 0-D（lr/l1/l2/lr_power rank=0），正常更新 | matches_invariant: accum_out_nonneg | L0/L1：`lr.dimensions=0` → 标量 shape `[]`（scalar 形态 `((),)`） |
| B2 | 标量输入为 1 元素 1-D（`[1]`），正常更新 | matches_invariant: accum_out_nonneg | L0/L1：`lr.dimensions=1` → 标量 shape `[1]` |
| B3 | 空 Tensor（0 元素）直通：var_out.shape=var.shape，kernel 不计算不写越界 | returns_empty | L0+1 / L1+3 专设 empty-tensor 用例（var.shape=[0,3]，3 dtype 覆盖） |
| B4 | var/accum/linear/grad shape 不一致 → 报错 | raises_error: shape_mismatch | L2：`*_exception_shape_dim_error`（var [2,3] vs accum [2,3,4]） |
| B5 | 输入 dtype 不一致或不在 {bf16,fp16,fp32} → 报错 | raises_error: dtype_not_supported | L2：dtype-not-supported（float64/int64）+ supported-dtype mismatch（fp32/fp16） |

> B1/B2 的「正常更新」与 invariant `accum_out_nonneg`（accum 输出恒 ≥ 0）在 L0/L1 正常用例中由
> golden 比对隐式校验（accum 输入值域裁剪为 >0，accum_new = accum + grad² ≥ 0）。

## 7. 极端输入用例（逐项映射 spec `extreme_inputs[]`）

> 极端输入为**有效输入**（非 API 错误），行为「与 TF 原生 ApplyFtrl 一致」（spec notes / REQUIREMENTS §8.1）。
> golden 同样产生 Inf/NaN，比对须采用 **NaN/Inf 感知比较**（`equal_nan`，Inf 同号相等），由测试工程开发阶段落实。

| # | spec extreme_inputs[].case | machine_check | 测试落地（L1） |
|---|---------------------------|---------------|---------------|
| E1 | grad 含 NaN → accum_new 受污染，NaN 沿元素传播到 accum/linear 输出 | nan_propagates(axis=-1) | `..._L1_504_extreme_grad_nan`：grad 范围注入 NaN |
| E2 | accum_new=0 且 lr_power>0（accum=grad=0, lr_power=0.5）→ 0 的负幂 ⇒ Inf，Inf−Inf ⇒ NaN | produces_nan(整张量) | `..._L1_505_extreme_accum_new_zero`：accum=0,grad=0,lr_power=0.5 |
| E3 | lr=0（除以 0）→ linear 与 quadratic 计算除零 ⇒ Inf/NaN | produces_nan(整张量) | `..._L1_506_extreme_lr_zero`：lr 范围 [0,0] |

## 8. 精度验收标准（来源：spec `numerical_tolerance.per_dtype`）

判定标准：**浮点计算类社区标准（MERE/MARE，单标杆比对）**；`source: ops-precision-standard/float_compute_community.md`。

| dtype | rtol | atol | 阈值含义 | 判定 |
|-------|------|------|---------|------|
| **float16** | 9.77e-4 | 9.77e-4 | 2^-10 ≈ 0.000977 | MERE < Threshold 且 MARE < 10×Threshold |
| **bfloat16** | 7.81e-3 | 7.81e-3 | 2^-7 ≈ 0.007813 | MERE < Threshold 且 MARE < 10×Threshold |
| **float32** | 1.22e-4 | 1.22e-4 | 2^-13 ≈ 0.000122 | MERE < Threshold 且 MARE < 10×Threshold |

- metric：`max_relative`（per_dtype）。MERE = avg(|actual−golden|/(|golden|+1e-7))；MARE = max(同式)。
- 三个原地更新输出 **var、accum、linear 均参与精度比对**。
- 极端用例（§7）golden 为 Inf/NaN，走 NaN/Inf 感知比较，不计入 MERE/MARE 数值阈值。

## 9. golden / oracle 来源（来源：spec `math_semantics`）

- `reference_oracle.absent: true`（架构师裁定）：无 CANN 已部署 aclnn、无单一 torch/numpy callable。
- **golden = spec `math_semantics.formula`**（numpy，在 fp64/fp32 上实现），对标 `tf.raw_ops.ApplyFtrl`
  / canndev `apply_ftrl_d.py`（`_pow(data,index)=exp(index·ln(data))`、sign + 软阈值）。公式（逐元素，RHS 为更新前值）：

  ```
  accum_new      = accum + grad * grad
  accum_new_pow  = accum_new ** (-lr_power)
  accum_pow      = accum     ** (-lr_power)
  linear_t       = linear + grad - ((accum_new_pow - accum_pow) / lr) * var
  quadratic      = accum_new_pow / lr + 2.0 * l2
  x_res          = sign(linear_t) * l1 - linear_t
  var(out)       = where(|linear_t| > l1, x_res / quadratic, 0)
  accum(out)     = accum_new
  linear(out)    = linear_t
  ```

- 值域前置条件（由测试数据保证，避免奇点）：正常用例 `accum > 0`、`lr ≠ 0`（参数定义 value_range 已裁剪）。

## 10. 确定性测试（来源：spec `determinism`）

- `determinism.required: true`，`accumulation_order: none`，`bitwise_reproducible: true`。
- Elementwise 逐元素独立计算，无跨核/跨元素归约 → 天然确定性。
- 用例：选取代表性 shape/dtype，**同输入重复执行 N 次（≥2），输出 bitwise 一致**（测试工程开发阶段实现，
  复用 L0 正常用例输入）。

## 11. 三输出原地更新校验（来源：spec `outputs[].aliasing: inplace_with`）

- GE proto 仅声明 1 输出端口 `var`；accum/linear 经各自 **input ref 端口**原地写回。
- 黑盒 CSV 以 `varOut/accumOut/linearOut` 表示三个原地输出张量（dtype/shape = var）；CSV 中
  `output_tensor_indexes` 由生成器置为 `(8,9,10)`（输出参数槽位）。**测试工程开发阶段须将其重映射到
  输入槽位 0/1/2（var/accum/linear 的 ref 写回）**，并对三张量分别取回做精度比对。
- 校验点：执行后 var/accum/linear 三块存储均被更新，且分别等于 golden 的 var/accum/linear。

## 12. 用例分级与目标数

| 级别 | 定义 | 覆盖目标 | 生成方式 | 实际条数 |
|------|------|---------|---------|---------|
| L0 | 门槛用例 | 单因子 100% 覆盖（dtype×rank×标量形态×value_range）+ 空 tensor | 贪心单因子覆盖（10）+ 1 empty | **11** |
| L1 | 功能/精度用例 | pairwise 组合 + 典型边界 + 空 tensor + 极端输入 | pairwise（500）+ 3 empty + 3 extreme | **506** |
| L2 | 异常用例 | dtype/shape/标量/维度异常（每场景一条） | 约束派生（4）+ 标量非标量 + 同类型 dtype 不一致（2） | **6** |

L2 异常用例明细：① var dtype=float64（dtype-not-supported）② var=int64/accum=float16（dtype 组合异常）
③ var rank=9（维度超限）④ var [2,3] vs accum [2,3,4]（shape-mismatch）⑤ lr 非标量 [2,3]（161002）
⑥ var=float32/accum=float16（受支持但不一致，161002）。

> **null_input（161001）与 use_locking=true 不支持**：不便以数据驱动 CSV 表达，由测试工程开发阶段在
> aclnn 入参校验层以 C++ 直接断言（传 nullptr / useLocking=true → 期望返回错误码），见 §2 路由 1。

```
blackbox_case_targets:
  - L0: 11
  - L1: 506
  - L2: 6
```

## 13. 性能验收标准（来源：REQUIREMENTS §7，软目标，不阻断）

- **目标**：力争 kernel 端到端耗时 ≤ 基线耗时 × 0.6（ascend910b）。
- **基线优先级**：① 本仓无 ascend910b 开源同算子 → 跳过；② **CANN 包内内建 ApplyFtrl**（GE 图模式下发）
  —— 首选；③ 若不可运行 → canndev TBE `apply_ftrl_d.py`；④ 皆不可运行 → 写绝对 us/op + 标注「无基线」。
- **测量**：`msprof op`（`--warm-up≥10 --launch-count≥5`）或 ATK 取 `Avg Time(us)`；上报 `custom_avg/baseline_avg`。
- **测量条件**：≥ 8 组代表性 (shape,dtype)，覆盖 fp32/fp16/bf16 × 对齐/非对齐尾块 × 小/中/大 shape。
- IO-bound（Elementwise），关注 UB 搬运带宽利用率；无硬性阈值。

## 14. 测试设计流程与机器证据

测试用例经 `ascendc-st-design` 技能完整流程产出（非手写少量/smoke 替代）：

| 步骤 | 产物 | 说明 |
|------|------|------|
| 参数定义 | `tests/st/design/03_参数定义.yaml` | 8 输入 + useLocking + 3 输出；value_range 按 spec 值域前置条件裁剪 |
| 测试因子 | `tests/st/design/04_测试因子.yaml` | 12 参数 / 71 因子 |
| 约束定义 | `tests/st/design/05_约束定义.yaml` | dtype 同源、四张量同 shape、标量 0-D/[1]、三输出 = var（29 约束，含隐式） |
| 求解配置 | `tests/st/design/06_求解配置.yaml` | 拓扑求解：锚点 var.dtype/var.dimensions/标量 dimensions；3 层推导 |
| 因子值 | `tests/st/design/07_因子值.csv` | 4000 行；shape 封顶 65536 元素；100% 满足同 shape/同 dtype 约束 |
| L0/L1/L2 用例 | `tests/st/testcases/aclnnApplyFtrl_l{0,1,2}_test_cases.csv` | 11 / 506 / 6 条，testcase_name 全局唯一（523 条） |

- 校验自检（模拟 `validate_workflow_state.py` 设计相关项）：各 CSV level 推导正确（L0/L1/L2），
  无 unknown-level 行；L1=506 ≥ ascendc-st-design 默认 `--target-count`(500)；05/07 无 `match` 约束
  （`validate_blackbox_design_constraints` 通过）；`blackbox_case_targets` 与 CSV 条数一致（11/506/6）。
- case_manifest.json / 结果 JSON / 执行证据由**测试执行场景（CP2/CP3）**产出，不在本设计阶段。

## 15. spec ↔ REQUIREMENTS 一致性（冲突报告）

逐项核对 spec-owned 字段（dtype/shape/boundary/extreme/tolerance/oracle/determinism）与 REQUIREMENTS：
**未发现冲突**。dtype 矩阵（§4.3）、shape/标量约束（§4.2/§5.3）、精度阈值（§4.4）、边界/极端（§8）、
确定性（§8.3）在 REQUIREMENTS 与 spec.yaml 完全一致；SPEC_REVIEW（1.2.5R）状态 ✅通过。
无需回 1.2.5（spec-generation）修订。

## 16. 已知工具缺陷与处置（不影响用例正确性）

测试设计阶段在 `ascendc-st-design` 脚本中遇到 3 处缺陷，均以**不修改共享脚本**的本地驱动 + 设计层处置规避：

1. `generate_test_cases.py` 的 `TensorProcessData` 构造缺 `tensor_list_lengths` 参数（影响任何含 aclTensor
   的算子）→ 本地驱动运行时为该尾字段补默认值。
2. L2 `generate_format_error_cases` 引用未定义名 `case_name_str` 且返回签名不一致 → format 错误不在
   spec.error_codes（仅 ND）；驱动以正确返回值的替身跳过 format 错误用例。
3. L0/L1 空 tensor 自动派生 / L2 空 tensor「异常」路径异常（空 tensor 对 ApplyFtrl 为合法直通而非错误）
   → 由本设计**显式派生** empty-tensor 直通用例（L0×1 / L1×3）覆盖 spec boundary B3。

> 另：generate_random_shape 默认产生最大约 2G 元素的 shape（ST 不可执行），已在 `07_因子值.csv` 层
> 将元素数封顶 65536（保持 rank 1–8 多样性），以保障下游可执行。
