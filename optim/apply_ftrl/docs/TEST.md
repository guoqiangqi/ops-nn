# apply_ftrl 测试设计文档（TEST.md）

> 工作流阶段：1.4 测试设计（scene: test-design）
> 真值源：`docs/spec.yaml`（L0 数学契约）。本文档所有 dtype / shape / 容差 / 边界 / 极端断言均**引用 spec.yaml 已锁定字段**，不从 REQUIREMENTS.md 重新解读已进入 spec 的字段。
> 背景：Ascend 950 / arch35（DAV_3510）RegBase 重写，功能须与现有 arch35 DAG 基线（`op_kernel/arch35/apply_ftrl_dag.h`）**逐位/同精度标准一致**。原地开发。
> **调用方式（DESIGN v1.1 路线）**：ApplyFtrl A5 基线**无 op_api/aclnn 接口**（git 确认）。ST 采用 **graph/kernel 直调**（direct-invoke）范式——harness `.asc` 直接 `#include op_kernel/arch35/apply_ftrl_regbase.h`，device pass 执行生产 RegBase kernel 的 `Process()`（被测代码即在测代码），host driver 通过 `<<<blockNum,nullptr,stream>>>` 启动 per-dtype `extern "C" __global__` 入口，与 CPU FP32 Golden 逐点对拍。**用例设计（覆盖矩阵/边界/极端/精度）不因载体变更而改变，仅调用载体由 aclnn 两段式改为直调。**

---

## 1. 算子概述

apply_ftrl 是 FTRL-proximal 优化器的原地更新算子：

- **8 个 tensor 输入**：4 张量 `var/accum/linear/grad`（同形同 dtype、ND、rank 0~8）+ 4 标量 `lr/l1/l2/lr_power`（0D 或 size-1，numel==1，dtype 与 var 一致）。
- **1 个属性**：`useLocking`（bool，仅支持 False）。
- **1 个显式输出**：`var`（DAG Out0，`inplace_with(var)`）；`accum`/`linear` 通过 `role=state` 原地回写。
- **dtype 三组同 dtype 组合**：bfloat16 / float16 / float32（8 输入 dtype 必须与 var 一致，无隐式提升）。

数学语义（spec.yaml `math_semantics.formula`，中间统一 FP32）：

```
accum_new  = accum + grad*grad
linear_new = linear + grad - (accum_new^(-lr_power) - accum^(-lr_power)) / lr * var
quadratic  = accum_new^(-lr_power) / lr + 2*l2
var        = where(|linear_new| > l1, (sign(linear_new)*l1 - linear_new)/quadratic, 0)
accum      = accum_new            # 原地回写
linear     = linear_new           # 原地回写
```

---

## 2. spec.yaml 测试映射（**核心章节**）

下表将 spec.yaml 的结构化字段逐项映射到本测试设计的用例，作为验收断言的唯一来源。

| spec.yaml 字段 | 字段取值 | 测试设计用途 / 对应用例 |
|---|---|---|
| `dtype_policy.supported_combinations` | 3 组同 dtype：bf16/fp16/fp32（8 输入同 dtype，out=var dtype） | dtype 矩阵 — L0 单因子全覆盖 3 dtype；L1 组合覆盖；directed 每类边界补 bf16/fp16 变体 |
| `inputs[*].dtype_set` | `[bfloat16, float16, float32]` | 每张量/标量 dtype 因子；L2 含 `float64`/`int64` 非法 dtype 异常 |
| `inputs[*].rank_range` | 张量 `[0,8]`；标量 `[0,1]` | L0/L1 rank 覆盖 1~8 + rank0；L2 含 rank=9 维度超限异常 |
| `outputs[0].shape_rule` | `var.shape = grad.shape` | 每个用例断言 out.shape == var.shape（4 张量同形） |
| `outputs[0].dtype_rule` | `var.dtype = grad.dtype` | 每个用例断言 out.dtype == var.dtype |
| `outputs[0].aliasing` | `inplace_with(var)` | BND_004 跨调用状态保持（var/accum/linear 原地回写） |
| `shape_constraints.global_constraints` | 4 张量严格同形；4 标量 numel==1；8 输入同 dtype | 约束定义 05_约束定义.yaml（C-SHAPE/C-SCALAR/C-DTYPE）；L2 shape_mismatch 异常 |
| `broadcast.kind` | `numpy`（标量按标量语义广播） | BND_005 标量广播到 [4,8]（lr/l1/l2/lr_power 广播） |
| `math_semantics.reference_oracle` | `numpy`，`absent: true`，`available_for_dtype:[float32]` | Golden：FP32 CPU numpy 按 formula 实现（见 §5） |
| `math_semantics.invariants.var_zero_in_else_branch` | `elementwise_eq value=0.0`，`tolerance_inherit` | EXT_005 全 False mask（\|linear\|<=l1）断言 var 处处为 0 |
| `numerical_tolerance.per_dtype` | bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4，`metric: max_relative` | 精度断言（见 §4）；写入每个 directed 用例 precision_tolerances |
| `boundary_conditions`（10 条） | 见 §3.1 | directed BND_001~BND_010 逐条覆盖 |
| `extreme_inputs`（5 条） | 见 §3.2 | directed EXT_001~EXT_005 逐条覆盖 |
| `determinism` | `required:true`，`bitwise_reproducible:true`，元素级切分 | 见 §3.3 确定性用例（重复执行逐位一致） |
| `op.error_codes` | `null_input`、`shape_mismatch` | L2 异常用例（null / shape_mismatch）；直调路线无 aclnn 错误码层，异常表现为 host 参数/shape 校验失败（tiling 校验分支拒绝 + 非法参数不启动 kernel），由 UT host 校验分支覆盖 |
| `op.platform_constraints.supported_chips` | `[Ascend950PR, Ascend950DT]` | 执行环境约束（真实 NPU 验收平台） |

---

## 3. 测试覆盖设计

### 3.1 boundary_conditions（spec 10 条 → directed BND-\*，全覆盖）

| # | spec case | machine_check | directed 用例 | 关键构造 |
|---|---|---|---|---|
| 1 | 4 张量 shape 完全一致（标准路径） | matches_oracle | BND_001（+bf16/fp16 变体 001b/001c） | var.shape=[8]，4 张量同形，标量 0D |
| 2 | rank=0 标量张量输入 | matches_oracle | BND_002 | 4 张量均 0-dim `()` |
| 3 | 空 Tensor / 0 元素 | returns_empty | BND_003 | var.shape=[0]，输出同形空张量 |
| 4 | 跨调用状态保持（原地回写） | matches_oracle | BND_004 | 连续两次调用，第二次读到更新后 state |
| 5 | 标量按 size-1 维广播 | matches_oracle | BND_005 | var.shape=[4,8]，标量广播 |
| 6 | 张量间不可广播 → 报错 | raises_error(shape_mismatch) | BND_006 | accum.shape=[2,4]≠var[2,3] |
| 7 | \|linear\|==l1 相等边界（严格 >，走 else） | matches_oracle | BND_007 | linear=0.5，l1=0.5 → var=0 |
| 8 | sign(0)=0（linear 恰为 0） | matches_oracle | BND_008 | linear=0 → sign=0 |
| 9 | lr=0 退化 → Inf/NaN | matches_oracle | BND_009 | lr=0，除以 lr 产生 Inf/NaN，与基线一致 |
| 10 | accum=0 且 lr_power!=0 退化 → Inf | matches_oracle | BND_010 | accum=0，lr_power=0.5，accum^(-0.5)=Inf |

### 3.2 extreme_inputs（spec 5 条 → directed EXT-\*，全覆盖）

| # | spec case | machine_check | directed 用例 | 关键构造 |
|---|---|---|---|---|
| 1 | grad 含 NaN → 传播至 var | produces_nan（整张量） | EXT_001（+bf16 变体 001b） | grad=NaN 沿链传播 |
| 2 | grad 含 +inf → grad^2 溢出传播 | matches_oracle | EXT_002 | grad=+inf |
| 3 | 全零输入（var/accum/linear/grad 全 0） | matches_oracle | EXT_003 | 退化路径 |
| 4 | 全 True mask（\|linear\|>l1 处处成立） | matches_oracle | EXT_004 | linear∈[1,2]，l1∈[0.001,0.01]，走真分支 |
| 5 | 全 False mask（\|linear\|<=l1 处处成立） | matches_invariant(var_zero_in_else_branch) | EXT_005（+fp16 变体 005b） | linear=0，l1∈[1,2]，var 处处=0 |

### 3.3 确定性（spec determinism）

- **用例**：同一输入连续执行 2 次，断言两次输出 var/accum/linear **逐位一致**（`bitwise_reproducible: true`）。
- **依据**：各元素独立计算，多核元素级切分不改变单元素结果（无 Reduce / 无跨核依赖）。
- **归属**：作为 L1 补充断言（对标准 shape [8] 与 [4,8] 各执行一次重复性检查）。

### 3.4 dtype × shape 组合矩阵

- **dtype**：bf16 / fp16 / fp32 三组全覆盖（L0 单因子 100%，L1 组合均衡分布 176/153/171，directed 关键边界补低精度变体）。
- **rank**：1~8 全覆盖（因子值 CSV 已生成 rank 分布 1-8）+ rank0（BND_002）+ 空张量（BND_003）。
- **标量形态**：0D `()` 与 size-1 `(1,)` 混合（L1 中两种形态均出现，numel==1 恒成立）。

---

## 4. 精度验收标准（来源：spec.yaml `numerical_tolerance.per_dtype`）

- **来源**：`ops-precision-standard/float_compute.md`（浮点计算类，MERE/MARE 单标杆），REQUIREMENTS §4.4。
- **度量**：`max_relative`（最大相对误差单标杆）。

| dtype | rtol | atol | 说明 |
|---|---|---|---|
| bfloat16 | 7.8e-03 | 7.8e-03 | 2^-7 ≈ 0.00781 |
| float16 | 9.8e-04 | 9.8e-04 | 2^-10 ≈ 0.000977 |
| float32 | 1.3e-04 | 1.3e-04 | 2^-13 ≈ 0.000122 |

**特殊值断言（不参与相对误差，走逐位/分类断言）**：
- NaN：`produces_nan`（整张量，EXT_001）——Golden 与实测同位置均为 NaN。
- ±Inf：位置与符号需与 Golden 一致（EXT_002 / BND_009 / BND_010）。
- var=0（else 分支）：`var_zero_in_else_branch` 严格等于 0.0（EXT_005 / BND_007 / BND_008）。

---

## 5. Golden 参考（功能一致性对拍）

**Oracle 来源**（spec `math_semantics.reference_oracle`：`framework: numpy`、`absent: true`、`available_for_dtype: [float32]`）：

FTRL-proximal 无单一 framework callable 精确对齐 arch35 DAG（含 `sign(0)=0` 与严格 `|linear|>l1` 分支），故语义真值以 **FP32 CPU Golden**（按 spec.yaml formula 用 numpy 实现）+ invariants + boundary/extreme cases 断言。

**Golden 实现要求（与 DAG 基线功能一致）**：

1. 中间计算统一提升 FP32（`T=float`），末端 Cast 回原 dtype —— 与基线一致，保证 bf16/fp16 数值稳定性。
2. `sign(linear)`：`x=0 → sign=0`（基线两次 Compare + Select 相减语义），对齐 REQUIREMENTS §9-9。
3. 分支判定严格 `>`：`|linear|==l1` 走 else（var=0），对齐 §9-5、spec BND_007。
4. **Power 分解退化对齐**：RegBase 无 Power VF，`accum^(-lr_power)` 以 `Exp((-lr_power)*Ln(accum))` 分解实现。Golden 对拍时须与该分解在相同精度标准下一致；`accum=0` 且指数负 → Inf（BND_010），不做特殊拦截（§8.6 / spec BND-10）。
5. 退化输入（lr=0、accum=0）产生的 Inf/NaN 传播行为与 DAG 基线**逐位对齐**（REQUIREMENTS §8.6-263）。
6. 原地三路回写：var(Out0)、accum(Out1)、linear(Out2) 均须校验（BND_004 跨调用验证 state 正确更新）。

**REQUIREMENTS §9 功能一致性对齐清单（12 项）映射**：步骤 1~5 数学链（用例全体）、步骤 4b else 分支（BND_007/EXT_005）、原地回写 6~8（BND_004）、sign(0)=0（BND_008）、三 dtype + FP32 中间（dtype 矩阵）、useLocking 仅 False（全用例固定 0）、标量/张量校验（L2 异常）。

---

## 6. 用例分级与清单

| 级别 | 说明 | 数量 | 文件 |
|---|---|---|---|
| **L0（门禁）** | 单因子覆盖，因子值 162/162 = 100% | 13 | `tests/harness/testcases/aclnnApplyFtrl_l0_test_cases.csv` |
| **L1（功能）** | 两两组合覆盖（pairwise），seed=42，dtype 均衡 | 500 | `tests/harness/testcases/aclnnApplyFtrl_l1_test_cases.csv` |
| **L2（异常）** | dtype/dtype组合/维度超限/format/shape不匹配/空张量异常 | 6 | `tests/harness/testcases/aclnnApplyFtrl_l2_test_cases.csv` |
| **Directed（定向）** | spec 10 boundary + 5 extreme + dtype 变体（BND/EXT） | 19 | `tests/harness/testcases/aclnnApplyFtrl_directed_test_cases.csv` |

**合计 537 条真机执行**（黑盒证据链分级：L0 32 + L1 500 + L2 5，见下 `blackbox_case_targets`）。

> 分级语义：L0=门禁（快速冒烟 + 单因子覆盖），L1=功能主体（组合覆盖 + 确定性补充），L2=异常/错误码，Directed=spec 契约边界/极端定向断言（1.4R 与 CP2 的核心验收对象）。

> **黑盒证据链分级（CP2 真值源）**：directed 19 条契约边界/极端用例并入 L0 门禁级（关键契约点须在门禁阶段全通过），故黑盒执行分级为 L0 32（原 L0 13 + directed 19）+ L1 500 + L2 5，与 4 份 CSV 的 `level` 列逐行一致，亦与 `tests/harness/case_manifest.json` / `tests/harness/results/st_dev_result.json` 的 per-level 计数逐项相等。

blackbox_case_targets:
- L0: 32
- L1: 500
- L2: 5

---

## 7. 异常用例与错误码

> **直调路线说明**：ApplyFtrl 无 op_api/aclnn 层，故不产生 aclnn 错误码（161001/161002 等）。异常语义下沉为
> **host 参数/shape/dtype 校验**——非法输入在 host tiling/校验分支被拒绝、不启动 kernel。以下异常由 **UT host 校验分支用例**覆盖（见 `tests/ut`），ST 直调 harness 只承载合法输入的功能/精度对拍；空张量在 ST 中作为 returns_empty 结构性用例（BND_003 / EMPTY case）覆盖。

| 异常类别 | 触发方式 | 期望（直调语义） | 覆盖载体 | 来源 |
|---|---|---|---|---|
| 非法 dtype | var=float64 | host 校验拒绝，不启动 kernel | UT host 校验分支 | L2 + spec dtype_set |
| dtype 组合非法 | 输入间 dtype 不一致 | host 校验拒绝 | UT host 校验分支 | L2 + shape_constraints 同 dtype |
| 维度超限 | rank=9 (>8) | host 校验拒绝 | UT host 校验分支 | L2 + rank_range [0,8] |
| format 非 ND | var.format≠ND | host 校验拒绝 | UT host 校验分支 | L2 + layout ND |
| shape 不匹配 | 4 张量非同形 | host 校验拒绝（shape_mismatch） | UT host 校验分支 | L2 + BND_006 + spec error_codes |
| 空指针 | 必填输入传 null | host 校验拒绝（null_input） | UT host 校验分支 | spec error_codes null_input |
| 空张量 | numel==0 | returns_empty（0 字节回写，不启动 kernel） | ST 直调（EMPTY case） | BND_003 + spec boundary |
| use_locking=True | 仅支持 False | 按接口约束处理 | — | REQUIREMENTS §9-11 |

---

## 8. 执行与验收

- **执行平台**：真实 NPU（Ascend950PR / Ascend950DT，spec `platform_constraints`）。
- **调用载体**：graph/kernel **直调 harness**（`tests/harness/`，`bash run.sh`）——host driver（`op_host/apply_ftrl_st.asc`）+ kernel wrapper（`op_kernel/apply_ftrl_st_kernel.asc`，`#include apply_ftrl_regbase.h`，device pass 执行 `Process()`）；编译 `--npu-arch=dav-3510`；per-case × per-dtype 数据由 `scripts/gen_data.py` 生成、`scripts/verify_result.py` 对拍。
- **精度比对**：按 §4 per-dtype `max_relative` 阈值 + §4 特殊值分类断言（三路原地回写 var/accum/linear 全部校验）。
- **验收门槛**：directed（BND/EXT 全覆盖）+ L0 100% 通过；L1 通过率 100%；L2 异常由 UT host 校验分支覆盖（直调无 aclnn 错误码层，见 §7）。
- **确定性**：重复执行逐位一致（§3.3）。
- **功能一致性**：与 DAG 基线在相同精度标准下一致（§5，REQUIREMENTS §8.4 / §9）。

### 8.1 直调 ST 用例映射（tests/harness/scripts/cases.py）

directed（BND/EXT）与 L0 核心用例通过直调 harness 的 12 个 case（× bf16/fp16/fp32 = 36 组）在真机执行：

| ST case | 覆盖的设计用例 | 类别 |
|---|---|---|
| STD8 [8] | BND_001 标准路径（oracle 对拍） | L0 核心 |
| RANK0 [] | BND_002 rank0 标量张量 | L0 核心 |
| EMPTY [0] | BND_003 空张量（returns_empty） | L0 核心 |
| EQ_L1 [64] | BND_007 \|linear\|==l1 走 else（var=0） | 边界 |
| SIGN0 [64] | BND_008 sign(0)=0 | 边界 |
| LR0 [2048] | BND_009 lr=0 退化（多 tile，NaN/-Inf） | 边界 |
| ACCUM0 [64] | BND_010 accum=0 且 lr_power≠0 退化（Inf） | 边界 |
| GRAD_NAN [256] | EXT_001 grad=NaN 传播 | 极端 |
| GRAD_INF [256] | EXT_002 grad=+Inf 传播 | 极端 |
| ALL_ZERO [128] | EXT_003 全零输入 | 极端 |
| MASK_ALL_TRUE [1024] | EXT_004 全 True mask（真分支） | 极端 |
| MASK_ALL_FALSE [512] | EXT_005 全 False mask（var 处处=0） | 极端 |

> 说明：L1 pairwise 组合用例（rank/shape/dtype/标量形态覆盖）与 L2 异常用例的设计矩阵（§6、§9 CSV）不变；本表仅记录 directed + L0 契约用例在直调 harness 中的执行承载。

---

## 9. 设计产物索引

| 产物 | 路径 |
|---|---|
| 参数定义 | `tests/harness/design/03_参数定义.yaml` |
| 测试因子 | `tests/harness/design/04_测试因子.yaml` |
| 约束定义 | `tests/harness/design/05_约束定义.yaml` |
| 求解配置 | `tests/harness/design/06_求解配置.yaml` |
| 因子值 | `tests/harness/design/07_因子值.csv`（3000 行，seed=42） |
| L0 覆盖报告 | `tests/harness/testcases/aclnnApplyFtrl_l0_coverage_report.yaml` |
| L0/L1/L2/Directed 用例 | `tests/harness/testcases/aclnnApplyFtrl_{l0,l1,l2,directed}_test_cases.csv` |
| 直调 ST harness | `tests/harness/{run.sh,CMakeLists.txt,scripts/}` |
| 直调 case 注册表 | `tests/harness/scripts/cases.py`（12 case × 3 dtype 单一真值源） |

> 注：`aclnnApplyFtrl_*` CSV 为测试设计阶段（1.4）产出的因子/用例矩阵，文件名沿用历史命名。ApplyFtrl 无 aclnn 接口，实际执行载体为 `tests/harness/` 直调 harness；CSV 用例矩阵的**覆盖设计**（rank/shape/dtype/边界/极端）不变，directed + L0 契约用例的真机执行经由直调 harness 承载（见 §8.1）。

---

## 10. 修订记录

| 版本 | 日期 | 修订内容 | 决策来源 |
|---|---|---|---|
| v1.0 | — | 初版测试设计（1.4，以 aclnn 两段式为默认调用载体假设） | 1.4 测试设计 |
| v1.1 | 2026-07-28 | **调用方式变更：aclnn 两段式 → graph/kernel 直调**。ApplyFtrl A5 基线经 git 确认**无 op_api/aclnn 接口**，aclnn ST 在 --real 模式无法编译（无 op_api，CMake exit 1）。测试载体改为复用 probe_full_chain 直调 harness 范式（`#include apply_ftrl_regbase.h`，device pass 执行 `Process()`，`<<<>>>` 启动 per-dtype kernel，CPU FP32 Golden 对拍）。移除 aclnn 错误码（161001/161002）层，异常语义下沉为 host 参数/shape 校验（由 UT host 校验分支覆盖）。**用例覆盖设计（§3 矩阵/边界/极端、§4 精度标准、§5 Golden 语义）保持不变**，仅调用载体与异常承载方式调整。新增 §8.1 直调 ST 用例映射。真机验收：Ascend950PR device 0，36 组（12 case × 3 dtype）100% 通过，见 `tests/reports/ST_DIRECT_INVOKE_ACCEPTANCE.md`。 | 用户决策（DESIGN v1.1 路线，2026-07-28） |
| v1.2 | 2026-07-29 | **黑盒证据链全量化（CP2 门禁）**：直调 harness 泛化为 CSV 驱动（`tests/harness/scripts/{csv_case,gen_data_csv,run_all_cases}.py`），逐行消费 4 份设计 CSV 全部 **537 行**（L0 32 + L1 500 + L2 5），在真机 Ascend950PR device 0 上端到端执行——ORACLE 行启动生产 RegBase kernel + FP32 Golden 三路回写对拍（per-dtype max_relative + Inf/NaN 分类）、EMPTY 行 returns_empty 结构性通过、NEGATIVE 行（L2 5 条 + BND_006）host 校验拒绝非法输入即通过。**结果 537/537 全通过**（`tests/harness/results/st_dev_result.json` status=passed，route=st_real）。新增分级 `level` 列（directed 19 并入 L0）、`tests/harness/case_manifest.json`、本文 §6 `blackbox_case_targets` 标记（L0 32/L1 500/L2 5，与 CSV/manifest/result per-level 逐项一致）。ApplyFtrl 为纯逐元素算子，L1 大 shape 按 `EXEC_NUMEL_CAP=1<<20` 下采样执行（design_numel/exec_numel 逐例透明记录，逐元素语义与 numel 无关，不隐藏）。**覆盖设计不变**，仅将真机执行从 36 组扩展为 537 行全量证据。见 `tests/reports/ST_DIRECT_INVOKE_ACCEPTANCE.md` 与 `tests/reports/st_full_run_537.log`。 | CP2 黑盒证据校验（validate-workflow-state.py --stage cp2） |
