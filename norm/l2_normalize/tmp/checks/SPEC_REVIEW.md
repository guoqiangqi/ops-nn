**状态**: ✅通过

**spec.yaml 路径**: `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/docs/spec.yaml`
**REQUIREMENTS.md 路径**: `/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/docs/REQUIREMENTS.md`
**复审轮次**: 第 1 次修订后独立复审
**独立校验**: `validate_spec.py --strict` 的 stage 1-9 全部 PASS；duplicate-key 检查由主流程确认通过。

## 13 条 SPEC-* 条款评审

| 条款 ID | 状态 | spec 字段值 | REQUIREMENTS 来源 | 证据 / 备注 |
|---|---:|---|---|---|
| SPEC-CHIP-1 | ✓ | `op.platform_constraints.supported_chips=[Ascend950PR, Ascend950DT]` | §2.1 目标产品为 Ascend 950PR、Ascend 950DT | 集合完全相等；未混入 A2/A3。chip registry 将两者映射到 DAV_3510。 |
| SPEC-DAV-1 | ⚠ | v1 schema 无 `dav_macros` 字段 | §2.1 锁定 `DAV_3510`、`__NPU_ARCH__=3510`、`arch35` | 按当前规则暂缓，由 REQUIREMENTS / DESIGN 承载；spec 未扩大到其他 DAV。 |
| SPEC-DTYPE-1 | ✓ | supported combinations 为 `x:f16→y:f16`、`x:f32→y:f32` | §4.4-§4.5 仅 FLOAT16/FLOAT32，输出同 dtype | 输入 dtype 集合完全相等，无 BF16 或隐式 promotion。 |
| SPEC-DTYPE-2 | ✓ | `inputs[x].dtype_set=[float16,float32]` | §4.4-§4.5 | 完整覆盖且没有扩大类型范围。 |
| SPEC-IO-1 | ✓ | input=`x`，output=`y`，均各 1 个 | §5 明确 ACLNN 不适用；§6.1 REG_OP 为 `.INPUT(x)`、`.OUTPUT(y)` | 本算子没有 ACLNN 参数表，故按权威 GE IR/REG_OP 对照；数量和名称一致。 |
| SPEC-ATTR-1 | ✓ | `axis:list[int64]=[]`，`eps:float32=0.0001` | §4.6、§6.1 的 `axis ListInt {}`、`eps Float 1e-4f` | 属性集合、类型、默认值和语义一致；未凭空加入 attribute。 |
| SPEC-ARG-1 | ⚠ | v1 schema 无 `interface_binding.arg_order` | §6.1 REG_OP token 顺序为 `x,y,axis,eps` | 按当前规则暂缓；后续 Host/IR 实现仍必须逐 token 对齐。 |
| SPEC-ERROR-1 | ⚠ | public scope 为 `null_input/shape_mismatch/dtype_not_supported/attribute_value_out_of_range`；`internal_error` 仅属于 `non_normative_baseline_probe_only` | §4.6 轴越界失败、§4.4-§4.5 shape/dtype 约束、§4.7 空 Tensor 待 probe | 公开错误集合覆盖需求。空 Tensor 的 `internal_error` 已用 `normative_for_target=false`、`target_chips=[]`、`target_assertion=unset` 隔离，不再承诺 950；但通用 schema 尚不验证这些作用域附加字段，记 tool/schema gap。 |
| SPEC-PERF-1 | ⚠ | v1 schema 无 `performance_baseline` | §7 未给任何延迟、带宽、利用率或加速比硬指标 | 暂缓且没有虚构性能数字，符合需求。 |
| SPEC-RES-1 | ⚠ | v1 schema 无 `performance_budget` | §8.2 无 workspace 上限，核数/UB 必须运行时获取 | 暂缓；后续 DESIGN 若引入 workspace，需补大小公式和上限分析。 |
| SPEC-FORMULA-1 | ✓ | formula 引用唯一输入 `x`，准确表达 square→reduce/identity→`max(sum,eps)`→sqrt→broadcast→div；`floor_by_eps` 为 binary maximum，rhs 绑定 `${attr.eps}` | §4.2、§8.1 | 公式、空 axis 分支和白盒 composition 已闭合；`attribute_bindings` 是 schema 允许的附加字段，避免把标量属性伪装成 Tensor dataflow 输入。 |
| SPEC-PARADIGM-1 | ⚠ | category=`ReductionComposite`；paradigms=`Reduction,Broadcast,Elementwise,NumericalStable,DynamicShape,FusedComposite`；axis 空/非空使用 combination 分组；`broadcast.kind=none, scope=external_tensor_inputs` | §4.2、§4.6：空 axis 为 Elementwise，非空轴为 Reduction + 内部 Broadcast；§4.7 支持 known-rank dynamic | 范式集合和分组正确。validator stage 6 明确约定“单输入或内部计算广播使用 kind=none”，softmax PASS example 也如此；schema/stage-rules 的旧描述仍容易被理解为“计算内任何 broadcast”，故记文档漂移 ⚠，不是本 spec 冲突。 |
| SPEC-LIFECYCLE-1 | ✓ | `lifecycle=stable` 仅指既有公共 GE IR/REG_OP；`lifecycle_scope` 明确不代表 950 新实现成熟 | §1.3-§1.4 以 canndev/CANN 9.2.0 内置 REG_OP 为公共契约真值 | 两份已安装/源码头文件均存在且 SHA-256 为 `df00078...b2c4`；stable 的作用域和证据完整，未把新 Kernel 成熟度提前承诺为 stable。 |

### v1 暂缓条款说明（不计入上述 13 条）

- `SPEC-INTERFACE-1`: ⚠ v1 暂缓。`interface_binding.*` 尚未进入 schema；接口真值仍是 REQUIREMENTS §6.1 的 REG_OP，ACLNN 明确不适用。

## 第 1 次修订问题闭环

| 原问题 | 复审结论 | 当前证据 |
|---|---|---|
| 空 Tensor 被无依据锁成 `shape_mismatch` | ✓ 已解除 950 行为承诺 | case 标为 `pending_device_probe`、`normative_for_target=false`、`automatic_golden_generation=forbidden`；machine check 只绑定 `baseline_static_compile_probe_only` 且 `target_chips=[]`、`target_assertion=unset`。 |
| `max(square_sum,eps)` 的 eps 未进入白盒语义 | ✓ 已闭合 | `floor_by_eps.op=elementwise_binary`、`operation=maximum`、`attribute_bindings.rhs=${attr.eps}`；lhs 是 dataflow Tensor，rhs 是声明属性。 |
| `broadcast.kind=none` 与内部 broadcast 冲突 | ✓ 按现行工具约定不冲突 | validator stage 6 源码明确：Broadcast boundary 只适用于输入间广播，单输入/内部广播使用 `kind=none`；canonical softmax example 同样是 Broadcast paradigm + `kind=none`。spec 另有 `scope`、`internal_broadcast` 和 broadcast primitive。 |
| NaN/Inf、特殊 eps 被遗漏或由框架隐式承诺 | ✓ 已治理为待探测而非伪造结果 | `math_semantics.applicability` 限定 locked Golden 域；outside domain 为 `pending_device_probe/unset/forbidden`；`pending_device_probes.cases` 明列 input NaN/±Inf、eps NaN/±Inf、非正 eps 零分母和空 Tensor。 |
| lifecycle 缺少证据和作用域 | ✓ 已闭合 | `lifecycle_scope/rationale/evidence` 区分稳定公共 IR 与待验收的 950 新实现。 |

## 独立语义核查

### canndev 公式与 axis 语义

- ✓ formula 是 `x / sqrt(max(sum(x^2), eps))`，`eps` 位于 `sqrt` 内；没有误写成 PyTorch 的 `x / max(sqrt(sum(x^2)), eps)`。
- ✓ `axis=[]` 显式跳过 `np.sum`，令 `square_sum=square`，与 canndev Reduce DSL 空轴恒等变换一致。
- ✓ 单轴、多轴、负轴均被 formula/oracle覆盖；重复轴仅保持 canndev 兼容意图，不作为公开承诺。

### TensorFlow FP64 composition oracle

- ✓ oracle 先执行 `tensorflow.cast(x,dtype=float64)`，再调用 `tensorflow.math.l2_normalize(...,axis=${attr.axis},epsilon=${attr.eps})`；两个 API 在 TensorFlow 2.21.0 均可调用。
- ✓ 本轮重新执行空轴 `[]`、单轴 `[1]`、多轴 `[0,2]`、负轴 `[-1]`，与 NumPy FP64 canndev 公式逐项一致，最大绝对差不超过 `1.1102230246251565e-16`；`dtype: float64` 字符串可被 `tensorflow.cast` 接受。
- ✓ oracle 明确只适用于 `locked_golden_domain`，域外禁止 Golden，因而不会用 TensorFlow 替代 Ascend950 的 NaN/Inf 设备探测。

### 空 Tensor baseline compile probe

- ✓ 当前记录与本地 CANN 9.2.0 源码一致：`para_check.check_shape` 默认 `min_dim=0/min_size=0`，因此 `[0,4]` 不会在参数检查阶段被拒绝。
- ✓ 编译 probe 的控制 `[1,4]` 为 BUILD_PASS，`[0,4]` 在旧静态 TBE `elewise_schedule` 触发 `ZeroDivisionError` 为 BUILD_FAIL。
- ✓ spec 明确该事实只描述 Ascend910B1 旧静态编译路径，不是 Ascend950 设备行为，也不是规范化的 `shape_mismatch` 证据。

### 特殊值与 pending probe 治理

- ✓ REQUIREMENTS 要求的 `eps<=0`、NaN、`+Inf`、`-Inf` 均已覆盖：可安全计算的有限非零分母场景仍走 FP64 oracle；设备分类未知的 NaN/Inf、零分母和空 Tensor进入明确的 pending 列表。
- ✓ `normative_result=unset` 与 `automatic_golden_generation=forbidden` 忠实表达“需覆盖但不得臆造结果”，并以“设备实测写回 REQUIREMENTS + spec 复审”为完成门禁。
- ⚠ 当前 registry 没有 `pending_probe/unknown` machine-check kind；这些治理字段依赖人和下游消费者显式遵守，校验器只验证其 YAML 合法性，不验证治理语义。

### determinism / bitwise

- ✓ `determinism.required=true`、`stable_in_axis` 与 REQUIREMENTS §8.3 一致。
- ✓ `partition_constraint` 把 bitwise 可复现限制在相同 input/attribute/shape/tiling/环境，并排除跨合法 tiling 的 bitwise 要求，未超出需求。

## 必看清单（CP1.5 人工 review 用）

✓ **公式数学意图**：正文公式和白盒 composition 均准确表达 canndev 实际语义；`eps` 在 sqrt 内，空 axis 不归约。
→ 证据：formula、`floor_by_eps.attribute_bindings`、REQUIREMENTS §4.2/§4.6。

✓ **tolerance 数值合理性**：FLOAT16 为 `rtol=atol=2^-9`、matched ratio `0.99`、max abs `0.1`；FLOAT32 为 `rtol=2^-10`、`atol=2^-16`、matched ratio `0.99`、max abs `0.01`。
→ 四项逐 dtype 与 REQUIREMENTS §4.8、`ops-precision-standard/float_compute.md` 完全一致。

⚠ **boundary case 业务覆盖**：已锁定空/单/多/负轴、axis 越界、rank 0/9、有限安全域的 `eps<=0`、全零/上溢/subnormal；空 Tensor、输入 NaN/±Inf、eps NaN/±Inf、非正 eps 零分母已列为 Ascend950 pending probe，尚无设备结果断言。
→ 人工确认的是“待探测治理是否可接受”，不是确认某个尚未实测的结果。

✓ **composition 拆分合理性**：cast→square→reduce/identity→maximum-with-eps→sqrt→internal broadcast→divide→cast 链完整；`floor_by_eps` 的 tensor lhs 和 attribute rhs 已明确区分。
→ 所有中间量均在 dataflow 闭合且 no-leak；整链列入同一 fusable group。

✓ **reference_oracle 选择**：TensorFlow FP64 composition 与 canndev 公式匹配，空/单/多/负轴已独立数值验证。
→ oracle 只服务 locked Golden 域；域外设备分类禁止使用该 oracle。

⚠ **范式选择正确性**：ReductionComposite + Reduction/FusedComposite 为必需；空轴独立 Elementwise、非空轴 Reduction+内部 Broadcast、known-rank DynamicShape、FP32 upcast/eps floor 的 NumericalStable 均有需求依据。
→ `broadcast.kind=none` 符合当前 validator 的“外部 Tensor 输入间广播”解释；schema/stage-rules 文案需要后续统一。

✓ **范式组合方式**：`axis=[]` 与 `axis=non_empty` 触发独立计算路径，采用 `combination` 正确；非空组同时激活 Reduction+Broadcast。
→ FusedComposite/NumericalStable/DynamicShape 是跨路径修饰范式，不参加 axis switch，结构合理。

## 非阻塞 tool/schema gaps

1. `broadcast.kind` 的 schema/stage-rules 描述偏向“计算内任何 broadcast”，而 validator stage 6 与 softmax example 实际采用“外部 Tensor 输入间 broadcast”。当前 spec 已通过 `scope` 与 `internal_broadcast` 自解释；建议后续统一工具文档。
2. `boundary_conditions.machine_check` 没有 `pending_probe/unknown` kind。当前用 schema 允许的附加字段隔离 baseline evidence，并禁止目标 Golden；建议未来在 registry/schema/消费者中原生增加 pending probe 状态。
3. validator 当前不校验 `attribute_bindings` 占位符或 binary operand 完整性。本次人工已确认 `${attr.eps}` 指向真实属性且语义闭合；建议未来增加对应 stage 2 子规则。

## 结论

13 条中：`✓ 7`、`⚠ 6`、`❌ 0`。所有上一轮实质阻塞均已闭环；剩余事项属于 v1 暂缓字段、待设备 probe 或工具/schema 表达漂移，不要求伪造 Ascend950 行为，也不阻塞进入 CP1.5 人工确认。

**工作流日志摘要**: `stage=1.2.5R; revision=1; reviewer=ascendc-ops-spec-reviewer; status=PASS; strict_validation=stage1-9 PASS; clauses=13; pass=7; warning=6; fail=0; pending_target_probes=empty_tensor,input_nan,input_pos_inf,input_neg_inf,eps_nan,eps_pos_inf,eps_neg_inf,eps_nonpositive_zero_denominator; tool_gaps=broadcast_scope_doc_drift,pending_probe_machine_check,attribute_binding_validation`
