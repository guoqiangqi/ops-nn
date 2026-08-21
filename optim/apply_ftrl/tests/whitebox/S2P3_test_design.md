# apply_ftrl 白盒测试设计

<!-- BEGIN SCRIPT GENERATED SECTION -->
## 1. 生成与输入摘要

| 项目 | 值 |
|------|----|
| 算子 | `apply_ftrl` |
| 输出目录 | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox` |
| 平台 | npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248 |
| path 数 | 3 |
| group 数 | 1 |
| case 数 | 3 |
| low config 数 | 12 |
| reachability 分布 | `reachable`=3 |

### 1.1 输入产物清单

| 文件 | 状态 | 路径 |
|------|------|------|
| `S2P1_path_list.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P1_path_list.json` |
| `S2P1_operator_model.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P1_operator_model.json` |
| `S2P1_low_configs.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P1_low_configs.json` |
| `S2P2_param_def.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P2_param_def.json` |
| `S2P2_cases.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P2_cases.json` |
| `S2P2_traceability.md` | OK: text loaded | `/workspace/huangqiang/hq_claude/issue/workspace/issue-29/ops-nn/optim/apply_ftrl/tests/whitebox/S2P2_traceability.md` |

## 2. 接口与参数模型

#### Inputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `var` | REQUIRED | `values`=[bfloat16, float16, float32] | `min`=1<br>`max`=8 | `constraints`=[ND format, reference shape for accum/linear/grad (they must equal var shape), supports empty tensor (totalElements==0 handled by tiling)] |
| `accum` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `linear` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `grad` | REQUIRED | `sync_with`=var | `sync_with`=var | `sync_with`=var |
| `lr` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[scalar tensor: 0-D or shape size 1 (numel==1), dtype must equal var dtype] |
| `l1` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[scalar tensor: 0-D or shape size 1 (numel==1), dtype must equal var dtype] |
| `l2` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[scalar tensor: 0-D or shape size 1 (numel==1), dtype must equal var dtype] |
| `lr_power` | REQUIRED | `sync_with`=var | `min`=0<br>`max`=1 | `constraints`=[scalar tensor: 0-D or shape size 1 (numel==1), dtype must equal var dtype] |

#### Outputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `var` | REQUIRED | `sync_with`=var | - | `rule`=same_as_input<br>`input`=var<br>`source`=apply_ftrl_infershape.cpp:54 |

#### Attributes

| 名称 | 类型 | 默认值 | 范围/约束 | 来源 |
|------|------|--------|-----------|------|
| - | - | - | - | - |

#### API 暴露补充

```json
{
  "status": "not_found",
  "param_gaps": []
}
```

## 3. 路径与 Group 覆盖

### 3.1 代码路径全景

| path | key | reachability | group | conditions | kernel | source |
|------|-----|--------------|-------|------------|--------|--------|
| `T1K1` | `0` | reachable | G1 | dataType==float32 | NsApplyFtrl::ApplyFtrl<float> | apply_ftrl_tiling.cpp:218 (no kernel dispatch) |
| `T2K1` | `1` | reachable | G1 | dataType==float16 | NsApplyFtrl::ApplyFtrl<half> | apply_ftrl_tiling.cpp:218 (no kernel dispatch) |
| `T3K1` | `27` | reachable | G1 | dataType==bfloat16 | NsApplyFtrl::ApplyFtrl<bfloat16_t> | apply_ftrl_tiling.cpp:218 (no kernel dispatch) |

### 3.2 测试关注点（groups）

#### 3.2.1 G1

**路由条件**：uniform_split — single tiling mode (RunTiling/FillTiling): multi-core 512-elem-aligned block split + UB 256B-aligned tile split; dataType selects the tiling key via ASCENDC_TPL_SEL_PARAM

**约束**：唯一路由维度为 dataType，取值 {float32, float16, bfloat16} 分别选中 tiling key {0, 1, 27}（key=ge::DataType 枚举值，见 dTypeVar/ASCENDC_TPL_SEL_PARAM）。切分策略与 dtype 无关：先按 coreNum(=64) 做 512 元素对齐的多核切分，再做 256B(=64 fp32 元素)对齐的 UB 切分；dtype 仅影响 UB 每元素占用(fp32=19,fp16/bf16=16 单位)与 key，不产生新分支。唯一影响 tensor 规模的维度为 totalElements(=var 元素总数)，取值 >=1；totalElements==0 为空 tensor 边界（单核短路，key 仍按 dtype 设置），由框架空 tensor 用例单独覆盖。所有张量输入 accum/linear/grad 的 shape 必须与 var 完全一致；标量输入 lr/l1/l2/lr_power 必须为 0D 或 numel==1；全部输入 dtype 必须与 var 一致。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `bfloat16` | `T3K1` | `27` | - | 1 |
| `float16` | `T2K1` | `1` | - | 1 |
| `float32` | `T1K1` | `0` | - | 1 |

**group_dims**：`totalElements`=[61, 190, 206, 230, 294, 332, 357, 417, 474, 492]

**预估组合数**：约 3

## 4. Case 枚举与一致性校验

### 4.1 Case 枚举摘要

| 项目 | 值 |
|------|----|
| case 总数 | 3 |
| 按 group 分布 | `G1`=3 |
| 按 key 分布 | `27`=1<br>`1`=1<br>`0`=1 |
| 按 `var_dtype` 分布 | `bfloat16`=1<br>`float16`=1<br>`float32`=1 |

### 4.2 自动一致性校验

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 输入文件存在且 JSON 可解析 | PASS | parse_inputs 已完成 |
| path ID 唯一且非空 | PASS | 3/3 |
| group ID 和顺序可读取 | PASS | G1 |
| reachable path 必须有 group | PASS | - |
| group 引用 path 必须存在 | PASS | - |
| case 引用 path 必须存在 | PASS | - |

## 5. 自动发现的未确认项

| 类型 | 对象 | 说明 |
|------|------|------|
| unresolved_item | `tiling_no_kernel_keys` | Keys [0, 1, 27] set by tiling but no TILING_KEY_IS dispatch in kernel. |
<!-- END SCRIPT GENERATED SECTION -->

<!-- BEGIN LLM ANALYSIS SECTION -->
## 6. 测试设计分析

### 6.1 事实摘要与设计结论

- **路径全景**：共 3 条代码路径 T1K1/T2K1/T3K1，reachability 全部为 `reachable`，无 dead/disputed/api_warn。三条路径按输入 dtype（float32/float16/bfloat16）分别选中 tiling key 0/1/27，归属同一 group G1（`uniform_split`）。
- **单一切分范式**：kernel 为 RegBase 手写实现（pattern C，kernel 无 `TILING_KEY_IS` dispatch，靠 `ASCENDC_TPL_SEL_PARAM` 在编译期实例化 `NsApplyFtrl::ApplyFtrl<float/half/bfloat16_t>`）。tiling 侧 `RunTiling→FillTiling` 对所有 dtype 走同一套切分逻辑（512 元素对齐的多核切分 + 256B 对齐的 UB tile 切分），dtype 不产生新的 tiling 分支，仅改变 tiling key 与 UB 每元素占用系数。
- **设计结论**：白盒覆盖以 dtype 路由维度为主轴（3 个 key 全覆盖），叠加 tensor 规模维度 `totalElements`（group_dims）。low 档以路径覆盖 + 常见网络 shape + 空 tensor 为主，全 normal 值域；high 档在 low 基础上展开 `data_range` 做信息性精度观察。3 条枚举 case 已覆盖 G1 的 3 个 dtype 分桶，满足路径×key 全覆盖。

### 6.2 关键派生变量

依据 `S2P2_traceability.md` 推导链：

- **dataType（唯一路由维度）**：`apply_ftrl_tiling.cpp:217-218`，`dTypeVar` 经 `ASCENDC_TPL_SEL_PARAM` 映射 float32→key0 / float16→key1 / bfloat16→key27；其余 dtype 在 cpp:173 校验失败返回 GRAPH_FAILED（合法性前置约束，非路由分支）。该维度直接由用户可控（输入 tensor dtype），无需内部变量回溯。
- **totalElements（唯一 tensor 规模维度）**：`cpp:168 totalElements = varShape.GetShapeSize()`。取值边界 lo=1（group_dims 采样 [61,190,206,230,294,332,357,417,474,492] 等）；`totalElements==0` 为空 tensor 边界（cpp:273-280 单核短路 `SetBlockDim(1)` 但 key 仍按 dtype 设置），由框架空 tensor 用例单独覆盖。
- **UB 每元素占用（非路由，仅影响 ubFactor 上限）**：`cpp:198 ubBufCount = (dataType==DT_FLOAT)?19:16`，fp32=19 单位 / fp16,bf16=16 单位，不改 key 与 tensor shape，不产生新分支。
- 本 group 无耦合维度，所有路由维度独立取值。

### 6.3 执行模式分析

- **分核**：按 coreNum=64 对 totalElements 做 512 元素对齐的多核切分（cpp:186）。当 totalElements 较小时实际启用核数 < 64，尾核处理余量；totalElements==0 时短路为单核。
- **UB 切分**：在单核块内按 256B（=64 个 fp32 元素）对齐做 UB tile 切分（cpp:199）。UB tile 上限受 `ubBufCount`（fp32=19 / fp16,bf16=16 单位）约束，dtype 越宽单 tile 可容纳元素越少，但切分算法一致。
- **尾块**：多核切分与 UB 切分均存在对齐余量，非整除 totalElements 会产生尾块；high 档 totalElements 采样含非对齐值以触达尾块路径。
- **特殊路径**：空 tensor（totalElements==0）为唯一显式短路分支，其余 dtype 走同构主循环。scalar 输入 lr/l1/l2/lr_power 为 0D 或 numel==1，不参与切分。

## 7. 风险与补充建议

- **API 暴露**：`torch_npu_api_exposure.status=not_found`、`param_gaps=[]`，无 API 暴露差异风险，无需按 API 规则裁剪用例。
- **未确认项 tiling_no_kernel_keys**：脚本 §5 列出「Keys [0,1,27] set by tiling but no TILING_KEY_IS dispatch in kernel」。此为 RegBase pattern C 的正常形态——kernel 通过模板参数（`ASCENDC_TPL_SEL_PARAM` → `ApplyFtrl<T>`）而非运行期 `TILING_KEY_IS` 分派，3 个 key 对应 3 个模板实例，均真实可达，**不判 dead，无需专项验证**。
- **dead/orphan/disputed**：无。全部路径 reachable。
- **补充用例建议**：high 档需对 3 个 dtype 各展开 data_range（受 accum 的 `value_domain=non_negative`、lr 的 `non_zero` 约束，expand_high 会自动过滤不兼容标签），并在 totalElements 上包含小规模/非对齐尾块与空 tensor 边界。当前 3 条枚举 case 满足 low 档路径覆盖基线。
- **可否进入 Step 3**：可。路径、group、key、参数维度事实一致，一致性校验 6 项全 PASS。
<!-- END LLM ANALYSIS SECTION -->
<!-- BEGIN VERIFIER SECTION -->
## 8. Step 3 验证结论（原 §9 验证结论）

**Task D Contract Gate 结论：pass**（`S3_verification_report.json`）。

| 检查项 | 结果 |
|--------|------|
| checks_pass / checks_fail | 1 / 0 |
| reachable path coverage | 100.00%（3/3） |
| param_def path coverage | 100.00% |
| tilingkey coverage | 100.00%（key 0/1/27） |
| param_def entry coverage | 100.00% |
| unknown paths / tilingkeys | 无 |
| issues | 无 |

`S2P2_cases.json` 完整合法覆盖 Task D 声明的 path/tilingkey/param_def entry，无缺失、无未知项。Step 4 闸门按用户指示跳过，由主 Agent 承接直接进入 Step 5。
<!-- END VERIFIER SECTION -->
