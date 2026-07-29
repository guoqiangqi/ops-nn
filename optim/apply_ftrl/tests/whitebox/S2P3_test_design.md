# apply_ftrl 白盒测试设计

<!-- BEGIN SCRIPT GENERATED SECTION -->
## 1. 生成与输入摘要

| 项目 | 值 |
|------|----|
| 算子 | `apply_ftrl` |
| 输出目录 | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox` |
| 平台 | npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248 |
| path 数 | 2 |
| group 数 | 2 |
| case 数 | 6 |
| low config 数 | 12 |
| reachability 分布 | `reachable`=2 |

### 1.1 输入产物清单

| 文件 | 状态 | 路径 |
|------|------|------|
| `S2P1_path_list.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P1_path_list.json` |
| `S2P1_operator_model.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P1_operator_model.json` |
| `S2P1_low_configs.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P1_low_configs.json` |
| `S2P2_param_def.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P2_param_def.json` |
| `S2P2_cases.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P2_cases.json` |
| `S2P2_traceability.md` | OK: text loaded | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/apply_ftrl/tests/whitebox/S2P2_traceability.md` |

## 2. 接口与参数模型

#### Inputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `var` | REQUIRED | `values`=[bfloat16, float16, float32] | `min`=1<br>`max`=8 | `constraints`=[ND format, 作为逐元素算子的基准 shape，accum/linear/grad 与其相同] |
| `accum` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `linear` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `grad` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `lr` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[标量：0D 或 shape size 为 1 (apply_ftrl_tiling.cpp:44)] |
| `l1` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[标量：0D 或 shape size 为 1 (apply_ftrl_tiling.cpp:44)] |
| `l2` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[标量：0D 或 shape size 为 1 (apply_ftrl_tiling.cpp:44)] |
| `lr_power` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[标量：0D 或 shape size 为 1 (apply_ftrl_tiling.cpp:44)] |

#### Outputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `var` | REQUIRED | `sync_with`=var | - | `rule`=same_as_input<br>`input`=var<br>`source`=apply_ftrl_infershape.cpp:54 |

#### Attributes

| 名称 | 类型 | 默认值 | 范围/约束 | 来源 |
|------|------|--------|-----------|------|
| `use_locking` | bool | False | {false}（仅支持 False） | apply_ftrl_proto.h:69 |

## 3. 路径与 Group 覆盖

### 3.1 代码路径全景

| path | key | reachability | group | conditions | kernel | source |
|------|-----|--------------|-------|------------|--------|--------|
| `T1K1` | `0` | reachable | sch_mode0 | scheMode==0 | apply_ftrl<ELEMENTWISE_TPL_SCH_MODE_0> | apply_ftrl_tiling.cpp:149 -> apply_ftrl.cpp:30 |
| `T2K1` | `1` | reachable | sch_mode1 | scheMode==1 | apply_ftrl<ELEMENTWISE_TPL_SCH_MODE_1> | apply_ftrl_tiling.cpp:149 -> apply_ftrl.cpp:30 |

### 3.2 测试关注点（groups）

#### 3.2.1 sch_mode0

**路由条件**：SCH_MODE_0 — elewiseTiling.scheMode==0，框架 ElewiseBaseTiling 依 tensor 规模选定 host 侧 tile 组织方式 0，经 GET_TPL_TILING_KEY 生成 tiling key 0

**约束**：纯逐元素算子；无用户可控路由维度（scheMode 由 ElewiseBaseTiling 框架内部依 tensor 规模决定，非输入可控）。var/accum/linear/grad 同 shape 同 dtype（apply_ftrl_tiling.cpp:57/68），由 group_dims.shape 统一驱动逐元素张量长度。lr/l1/l2/lr_power 为标量（0D 或 shape size 1，apply_ftrl_tiling.cpp:44），不驱动张量规模，由下游注入默认值。dtype∈{float32,float16,bfloat16}（apply_ftrl_tiling.cpp:129），dtype 不参与 key 公式。use_locking 恒为 false。三 dtype 走同一 RegBase 计算链 Kernel<DTYPE_VAR>（apply_ftrl.cpp:40），两 scheMode 仅 host tile 组织不同、计算链一致（apply_ftrl.cpp C6）。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `bfloat16` | `T1K1` | `0` | - | 1 |
| `float16` | `T1K1` | `0` | - | 1 |
| `float32` | `T1K1` | `0` | - | 1 |

**group_dims**：`shape`=[6, 61, 62, 271, 315, 359, 361, 374, 401, 432]

**预估组合数**：约 3

#### 3.2.2 sch_mode1

**路由条件**：SCH_MODE_1 — elewiseTiling.scheMode==1，框架 ElewiseBaseTiling 依 tensor 规模选定 host 侧 tile 组织方式 1，经 GET_TPL_TILING_KEY 生成 tiling key 1

**约束**：纯逐元素算子；无用户可控路由维度（scheMode 由 ElewiseBaseTiling 框架内部依 tensor 规模决定，非输入可控）。var/accum/linear/grad 同 shape 同 dtype（apply_ftrl_tiling.cpp:57/68），由 group_dims.shape 统一驱动逐元素张量长度。lr/l1/l2/lr_power 为标量（0D 或 shape size 1，apply_ftrl_tiling.cpp:44），不驱动张量规模，由下游注入默认值。dtype∈{float32,float16,bfloat16}（apply_ftrl_tiling.cpp:129），dtype 不参与 key 公式。use_locking 恒为 false。三 dtype 走同一 RegBase 计算链 Kernel<DTYPE_VAR>（apply_ftrl.cpp:40），两 scheMode 仅 host tile 组织不同、计算链一致（apply_ftrl.cpp C6）。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `bfloat16` | `T2K1` | `1` | - | 1 |
| `float16` | `T2K1` | `1` | - | 1 |
| `float32` | `T2K1` | `1` | - | 1 |

**group_dims**：`shape`=[16, 116, 146, 179, 254, 285, 326, 390, 420, 498]

**预估组合数**：约 3

## 4. Case 枚举与一致性校验

### 4.1 Case 枚举摘要

| 项目 | 值 |
|------|----|
| case 总数 | 6 |
| 按 group 分布 | `sch_mode0`=3<br>`sch_mode1`=3 |
| 按 key 分布 | `0`=3<br>`1`=3 |
| 按 `var_dtype` 分布 | `bfloat16`=2<br>`float16`=2<br>`float32`=2 |

### 4.2 自动一致性校验

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 输入文件存在且 JSON 可解析 | PASS | parse_inputs 已完成 |
| path ID 唯一且非空 | PASS | 2/2 |
| group ID 和顺序可读取 | PASS | sch_mode0, sch_mode1 |
| reachable path 必须有 group | PASS | - |
| group 引用 path 必须存在 | PASS | - |
| case 引用 path 必须存在 | PASS | - |

## 5. 自动发现的未确认项

无。
<!-- END SCRIPT GENERATED SECTION -->

<!-- BEGIN LLM ANALYSIS SECTION -->
## 6. 测试设计分析

### 6.1 事实摘要与设计结论

- **可覆盖路径**：2 条路径 `T1K1`（key 0）/ `T2K1`（key 1），reachability 均为 `reachable`，无 dead/disputed/api_warn/orphan 路径（§3.1、§5）。两条路径对应 tiling key 的唯一分量 `scheMode ∈ {0,1}`（source_constraints C1/C2，apply_ftrl_tiling.cpp:149、apply_ftrl_tiling_key.h:24）。
- **group 设计**：2 个 group `sch_mode0`/`sch_mode1`，与两条路径一一对应（§3.2）。每个 group × 3 dtype（bfloat16/float16/float32）各 1 代表用例，共 6 case，按 group=3/3、key=3/3、dtype=2/2/2 均匀分布（§4.1），一致性校验 6/6 PASS（§4.2）。
- **设计结论**：apply_ftrl 为纯逐元素 FTRL 优化器，tiling 层只做 shape/dtype 校验并委托 ElewiseBaseTiling 框架（traceability §概述）。**无用户可控路由维度**——唯一路由变量 `scheMode` 由框架依 tensor 规模内部决定，计算链在源码读取范围之外，不回溯任何 input_variable，故两 group 的 `per_dtype.dims` 为空。张量规模覆盖由非路由维度 `group_dims.shape`（两 group 各 10 个采样长度）承载，遍历以自然触发两种 scheMode。三 dtype 共享同一 RegBase 计算链 `Kernel<DTYPE_VAR>`（source_constraints C6，apply_ftrl.cpp:40），dtype 不参与 key 公式。

### 6.2 关键派生变量

traceability「内部变量 → params 等价推导」两 group 均明确记录：路由内部变量 `scheMode` 的计算链**不经过任何 input_variable**，按 Step 3 步骤 2.2「计算链不经过任何 input_variable → 跳过该条件」处理，**无内部变量 → params 的等价推导条目**。因此本算子未从结构化产物中得到可回溯的关键派生变量。

可溯源的输入约束（source_constraints / traceability constraint_note 校验，均引用 tiling 源码位置）：
- `var/accum/linear/grad` 同 shape 同 dtype —— apply_ftrl_tiling.cpp:57（CheckSameShape）/68（CheckSameDtype）。
- `lr/l1/l2/lr_power` 为标量（0D 或 shape size 1）—— apply_ftrl_tiling.cpp:44（CheckScalarShape），不驱动张量规模。
- `dtype ∈ {float32,float16,bfloat16}` —— apply_ftrl_tiling.cpp:129-134；`dtype 不参与 key 公式` —— apply_ftrl_tiling.cpp:149。
- kernel 入口按模板参数 `schMode` 编译期 dispatch（无 TILING_KEY_IS 运行期分支）—— source_constraints C5，apply_ftrl.cpp:29。

### 6.3 执行模式分析

- **分核 / tile 组织**：BlockDim 与 scheMode 由 ElewiseBaseTiling 框架 `DoTiling` 依 tensor 规模内部决定（traceability §概述，apply_ftrl_tiling.cpp:122-141），框架实现（atvoss/elewise）在源码读取范围之外——**核内 UB 切分、对齐、尾块的具体数值未从结构化产物中得到稳定结论**，不作推测。可观测事实：两 scheMode 仅 host 侧 tile 组织不同，核内计算链一致（source_constraints C6，apply_ftrl.cpp）。
- **覆盖策略**：由于 scheMode 不可由输入直接指定，测试经 `group_dims.shape` 遍历不同张量长度自然触发两种 scheMode；两 group 采用不同 shape 采样池（sch_mode0=[6…432]、sch_mode1=[16…498]，§3.2）以增大分别命中 key 0/1 的概率。
- **特殊路径**：无 dead/orphan 路径需专项验证（§5）。数据值域特殊分支（accum 非负→Power 分解 Exp((-lr_power)·Ln(accum))、|linear|>l1 的 Select、sign(0)）属核内计算链行为，由 data_range 维度（Step 5c expand_high）在高覆盖用例展开，并已在开发期 UT/probe 与 ST 537 例真机验证覆盖。

## 7. 风险与补充建议

- **API 暴露**：`torch_npu_api_exposure` 为空（路线B 无 aclnn/op_api，与原始 A5 一致），无 param_gaps、无 API 暴露差异需处理（§2、§5）。
- **dead/orphan 路径**：无（§3.1 全 reachable，§5 无未确认项），无需专项验证。
- **disputed / api_warn**：无。Phase 3a 无需用户裁决。
- **补充用例建议**：scheMode 不可控是唯一结构性局限——低覆盖 6 case（2 group × 3 dtype，每 group 单代表 shape）用于 Step 6 骨架验证；高覆盖阶段应经 data_range + group_dims.shape 遍历放大对 key 0/1 的命中与数据值域分支覆盖（accum=0 / near_zero / with_inf / with_nan），与已通过的 ST 537 例（含 461 例 Inf/NaN 分类）互补。
- **是否可进入 Step 3**：可以——2/2 路径 reachable、group/case 一致性 6/6 PASS、无未确认项。
<!-- END LLM ANALYSIS SECTION -->
<!-- BEGIN VERIFIER SECTION -->
## 8. Step 3 验证结论（原 §9 验证结论）

**全局状态：pass**（S3_verification_report.md，checks 1/1 pass、0 fail、0 warn）。

| 覆盖项 | 覆盖数 / 总数 | 覆盖率 |
|--------|-------------|--------|
| reachable path | 2 / 2 | 100.00% |
| param_def path | 2 / 2 | 100.00% |
| tilingkey | 2 / 2 | 100.00% |
| param_def entry | 6 / 6 | 100.00% |

Task D 契约门禁通过：6 个 case 完整覆盖 2 条 reachable 路径（T1K1/key0、T2K1/key1）与全部 param_def entry，无 fail/warn 项。可进入 Step 5（case mapper）。
<!-- END VERIFIER SECTION -->
