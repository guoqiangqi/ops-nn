# fused_sgd 白盒测试设计

<!-- BEGIN SCRIPT GENERATED SECTION -->
## 1. 生成与输入摘要

| 项目 | 值 |
|------|----|
| 算子 | `fused_sgd` |
| 输出目录 | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox` |
| 平台 | ASCEND950 (npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248) |
| path 数 | 3 |
| group 数 | 1 |
| case 数 | 3 |
| low config 数 | 12 |
| reachability 分布 | `reachable`=3 |

### 1.1 输入产物清单

| 文件 | 状态 | 路径 |
|------|------|------|
| `S2P1_path_list.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P1_path_list.json` |
| `S2P1_operator_model.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P1_operator_model.json` |
| `S2P1_low_configs.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P1_low_configs.json` |
| `S2P2_param_def.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P2_param_def.json` |
| `S2P2_cases.json` | OK: json parsed | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P2_cases.json` |
| `S2P2_traceability.md` | OK: text loaded | `/workspace/huangqiang/hq_claude/ops-nn_fusedsgd/optim/fused_sgd/tests/whitebox/S2P2_traceability.md` |

## 2. 接口与参数模型

#### Inputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `params` | DYNAMIC | `values`=[float32, float16, bfloat16] | `min`=1<br>`max`=8 | `constraints`=[max dim len <= 8 (aclnn_fused_sgd.cpp:202 OP_CHECK_MAX_DIM), list internal tensors have identical shape] |
| `grads` | DYNAMIC | `sync_with`=params | `sync_with`=params | `sync_with`=params |
| `x` | DYNAMIC | `sync_with`=params | `sync_with`=params | `sync_with`=params |
| `grad_scale` | OPTIONAL | `values`=[float32] | `min`=0<br>`max`=8 | `constraints`=[scalar grad scale factor; may be empty -> treated as nullptr (aclnn_fused_sgd.cpp:141-151 CheckOptionalTensorEmpty)] |

#### Outputs

| 名称 | 类型/必选 | dtype | rank | shape/value |
|------|-----------|-------|------|-------------|
| `params` | DYNAMIC | `sync_with`=params | - | `rule`=same_as_input<br>`input`=params<br>`source`=fused_sgd_infershape.cpp:94 |
| `grads` | DYNAMIC | `sync_with`=grads | - | `rule`=same_as_input<br>`input`=grads<br>`source`=fused_sgd_infershape.cpp:95 |
| `y` | DYNAMIC | `sync_with`=x | - | `rule`=same_as_input<br>`input`=x<br>`source`=fused_sgd_infershape.cpp:97 |

#### Attributes

| 名称 | 类型 | 默认值 | 范围/约束 | 来源 |
|------|------|--------|-----------|------|
| `weight_decay` | float | 0.0 | >= 0 | fused_sgd_def.cpp:66; range aclnn_fused_sgd.cpp:163-166 |
| `momentum` | float | 0.0 | >= 0; must be 0 when x(momentum_buffer) is empty/nullptr, must be > 0 when x is not nullptr | fused_sgd_def.cpp:67; range aclnn_fused_sgd.cpp:167-170,181-193 |
| `lr` | float | 0.001 | >= 0 | fused_sgd_def.cpp:68; range aclnn_fused_sgd.cpp:171-174 |
| `dampening` | float | 0.0 | any float; must be 0 (\|dampening\| < 1e-6) when nesterov is true | fused_sgd_def.cpp:69; constraint aclnn_fused_sgd.cpp:176-180 |
| `nesterov` | bool | False | true \| false; if true requires momentum > 0 and dampening == 0 | fused_sgd_def.cpp:70; constraint aclnn_fused_sgd.cpp:176-180 |
| `maximize` | bool | False | true \| false | fused_sgd_def.cpp:71 |
| `is_first_step` | bool | True | true \| false; no effect when x(momentum_buffer) is empty | fused_sgd_def.cpp:72; note aclnn_fused_sgd.cpp:153-158 |

## 3. 路径与 Group 覆盖

### 3.1 代码路径全景

| path | key | reachability | group | conditions | kernel | source |
|------|-----|--------------|-------|------------|--------|--------|
| `T1K1` | `0` | reachable | default | ORIG_DTYPE_PARAMS==bfloat16 | FusedSgdRegbase<bfloat16_t, float> | fused_sgd_tiling.cpp:295 -> arch35/fused_sgd.cpp:45 |
| `T1K2` | `0` | reachable | default | ORIG_DTYPE_PARAMS==float16 | FusedSgdRegbase<half, float> | fused_sgd_tiling.cpp:295 -> arch35/fused_sgd.cpp:45 |
| `T1K3` | `0` | reachable | default | ORIG_DTYPE_PARAMS==float32 | FusedSgdRegbase<float, float> | fused_sgd_tiling.cpp:295 -> arch35/fused_sgd.cpp:45 |

### 3.2 测试关注点（groups）

#### 3.2.1 default

**路由条件**：DEFAULT — SetTilingKey(0) 固定单一 key（fused_sgd_tiling.cpp:295），host tiling 侧无 shape 分支；dtype 分派由 kernel 编译期 #if ORIG_DTYPE_PARAMS 特化 FusedSgdRegbase<T, float>（arch35/fused_sgd.cpp:62-72）

**约束**：融合多张量逐元素 SGD 优化器；无用户可控路由 shape 维度，tiling key 恒为 0（fused_sgd_tiling.cpp:295）。tensorNum 为 params/grads/momentum_buffer_list 的张量个数（1..50，aclnn CheckTensorListCount + Ascend C DYNAMIC TensorList 上限），驱动多核切分 usedCoreNum=min(tensorNum,64)、tensorsPerCore（fused_sgd_tiling.cpp:251-252）。shape 为列表内每张量的逐元素长度，params/grads/momentum_buffer_list 三者同 shape 同 dtype（fused_sgd_tiling.cpp:222-243 校验），统一由 group_dims.shape 驱动。dtype∈{float32,float16,bfloat16}（fused_sgd_tiling.cpp:187-188），三 dtype 同一 tiling key 0、仅 kernel 编译期模板实例不同（bfloat16→FusedSgdRegbase<bfloat16_t,float>、float16→<half,float>、float32→<float,float>）。属性 weightDecay/momentum/lr/dampening/nesterov/maximize/isFirstStep 及可选输入存在性标志 useGradScale/useMomentum 均写入 tilingData 由 kernel 运行期读取，不产生 tiling key 或 kernel dispatch 分支（fused_sgd_tiling.cpp:100-152,286-287），由下游 case-mapper 注入默认值。tensorNum(50) * shape(200) 之积 ≤ 10000。

| dtype | path | key | 维度字段 | 预估组合数 |
|-------|------|-----|----------|------------|
| `float32` | `T1K3` | `0` | - | 1 |
| `float16` | `T1K2` | `0` | - | 1 |
| `bfloat16` | `T1K1` | `0` | - | 1 |

**group_dims**：`tensorNum`=[1, 16, 17, 19, 20, 26, 37, 47, 49, 50]<br>`shape`=[22, 27, 75, 88, 106, 130, 139, 140, 161, 179]

**预估组合数**：约 3

## 4. Case 枚举与一致性校验

### 4.1 Case 枚举摘要

| 项目 | 值 |
|------|----|
| case 总数 | 3 |
| 按 group 分布 | `default`=3 |
| 按 key 分布 | `0`=3 |
| 按 `params_dtype` 分布 | `float32`=1<br>`float16`=1<br>`bfloat16`=1 |
| 按 `grad_scale_dtype` 分布 | `missing`=3 |

### 4.2 自动一致性校验

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 输入文件存在且 JSON 可解析 | PASS | parse_inputs 已完成 |
| path ID 唯一且非空 | PASS | 3/3 |
| group ID 和顺序可读取 | PASS | default |
| reachable path 必须有 group | PASS | - |
| group 引用 path 必须存在 | PASS | - |
| case 引用 path 必须存在 | PASS | - |

## 5. 自动发现的未确认项

无。
<!-- END SCRIPT GENERATED SECTION -->

<!-- BEGIN LLM ANALYSIS SECTION -->
## 6. 测试设计分析

### 6.1 事实摘要与设计结论

- **可覆盖路径**：3 条路径（T1K1/T1K2/T1K3）全部 `reachable`，无 dead / disputed / api_warn 路径，无 param_gap，未确认项为空（§5）。
- **单一 group 设计**：host tiling 侧 `SetTilingKey(0)` 恒定（C1，fused_sgd_tiling.cpp:295），不存在 shape 路由分支，故所有路径归入唯一 group `default`。这与算子性质一致——fused_sgd 是融合多张量逐元素 SGD 优化器，计算逻辑对元素数不敏感，tiling 仅按元素总数做多核 / UB 切分，不改变数值路径。
- **dtype 是唯一路由维度，且分派在 kernel 编译期**：三条路径共享 host key 0，区别仅在 kernel `#if ORIG_DTYPE_PARAMS` 编译期特化（C5/C6/C7）：bfloat16→`FusedSgdRegbase<bfloat16_t,float>`、float16→`FusedSgdRegbase<half,float>`、float32→`FusedSgdRegbase<float,float>`。计算类型统一为 float（fp16/bf16 走 Cast→fp32 融合链→CAST_RINT 回写，fp32 全程 fp32），故三条路径共用同一 group 维度池、仅 per_dtype 分桶不同。
- **设计结论**：每 dtype 至少 1 条基准 case（§4 已枚举 3 条），叠加 group_dims 的 tensorNum / shape 随机采样即可覆盖全部可达路径；属性 / 可选输入分支由 case-mapper 在 low 档位注入默认值 + 空 tensor 变体覆盖。

### 6.2 关键派生变量

基于 `S2P2_traceability.md` 推导链与 `source_constraints`：

- **dtype 路由（C2/C3/C4）**：`paramsDtype` 必须 ∈ {float32, bfloat16, float16}（C2，tiling.cpp:187），且 `grads` 与之相同（C3，:164）；当 `useMomentum_!=0` 时 `momentum_buffer_list` dtype 亦须相同（C4，:170）。这是三条 dtype 路径的进入前提，也是"三 list 同 dtype"约束的源头。此为唯一进入路径的 input_variable，直接映射 `params_dtype`，不经内部变量计算链。
- **tensorNum（非路由 group 维度）**：params/grads/momentum_buffer_list 的张量个数，取值 1..50（aclnn CheckTensorListCount + Ascend C DYNAMIC TensorList 上限）。驱动 `usedCoreNum=min(tensorNum,64)` 与 `tensorsPerCore`（tiling.cpp:251-252），属纯 tiling 输出量，不出现在任何 path condition 中，故不构成路由维度，仅作多核切分背景。
- **shape（非路由 group 维度）**：列表内每张量的逐元素长度，params/grads/momentum_buffer_list 三者同 shape（tiling.cpp:222-243 校验）。与 tensorNum 独立采样，受乘积约束 `tensorNum(≤50) * shape(≤200) ≤ 10000` 收敛（Step 3.1 group_dims 上限）。
- **属性 / 可选输入标志**：weightDecay / momentum / lr / dampening / nesterov / maximize / isFirstStep 及 useGradScale / useMomentum 全部写入 tilingData 由 kernel 运行期读取（tiling.cpp:100-152,286-287），**不产生 tiling key 或 kernel dispatch 分支**，因此不建模为白盒路由维度，交下游 case-mapper 以默认值注入。

### 6.3 执行模式分析

- **分核**：按 tensorNum 切分，`usedCoreNum=min(tensorNum,64)`（Ascend950PR 64 VectorCore），每核处理 `tensorsPerCore` 个张量（tiling.cpp:251-252）。tensorNum < 64 时部分核空闲；tensorNum ≥ 64 时按核均摊、尾核可能少一个张量。
- **UB / 对齐**：DAV_3510 UB 248KB，kernel 对每张量逐元素处理，fp16/bf16 需额外 fp32 中间缓冲（Cast 融合链）。具体 UB 切分块大小为 tiling 运行期输出量（coreCalcMax_ 等），不作为白盒路由维度，从结构化产物无法得到进一步稳定的分块阈值结论。
- **尾块 / 特殊路径**：逐元素计算无 shape 对齐分支（tiling key 恒 0）；空 momentum_buffer_list（useMomentum_=0）与空 grad_scale（useGradScale_=0）为运行期标志分支，由 case-mapper 空 tensor 变体覆盖，不产生独立 tiling key。
- 除上述外，未从结构化产物中得到其它稳定的执行模式结论。

## 7. 风险与补充建议

- **API 暴露**：`torch_npu_api_exposure=null`（torch_npu 无 `npu_fused_sgd` 注册，Task B 三命名空间探测确认）。白盒执行经 aclnn 两段式接口，不依赖 torch_npu 暴露，无 param_gap 风险。
- **dead / orphan / disputed 路径**：无。3 条路径全 reachable，无需专项验证。
- **额外 case 建议**：脚本枚举 3 条基准（每 dtype 1 条）为路径覆盖下限；建议在 low 档位叠加 tensorNum 边界（1 / 50）与 shape 边界，high 档位叠加 data_range（zero / extreme / with_nan / with_inf）以覆盖数值稳定性。属性分支（nesterov / maximize / gradScale on-off / 动量首步-非首步）已由黑盒 ST L0/L1（554 例）充分覆盖，白盒侧以默认值注入即可，不重复放大。
- **进入 Step 3 判定**：§4.2 六项硬校验全 PASS，无未确认项，可进入 Step 3 契约门禁。
<!-- END LLM ANALYSIS SECTION -->
<!-- BEGIN VERIFIER SECTION -->
## 8. Step 3 验证结论（原 §9 验证结论）

**验证状态**：`pass`（S3_verification_report.json）

| 覆盖指标 | 结果 |
|----------|------|
| reachable path coverage | 100.00% |
| tilingkey coverage | 100.00% |
| param_def entry coverage | 100.00% |

Task D Contract Gate 三项覆盖率均 100%，无 fail 项。3 条可达 dtype 路径（T1K1/T1K2/T1K3）全部被 S2P2_cases.json 用例覆盖，tiling key 0 命中，param_def entry 齐全。可进入 Step 5 case mapper。
<!-- END VERIFIER SECTION -->
