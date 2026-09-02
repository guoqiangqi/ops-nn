# l2_normalize 测试设计评审报告（TEST_REVIEW.md）

> **评审对象**：`docs/TEST.md` v1.0 + `tests/st/testcases/`（L0/L1/L2/probe 四组 CSV + 覆盖报告）+ `tests/st/arch35/ttk_kernel_l2_normalize_st.csv` + `tests/st/design/` 中间产物
> **真值源**：`docs/spec.yaml`（L0 数学契约）；REQUIREMENTS.md 仅用于调用方式/运行环境等 spec 未覆盖信息
> **评审角色**：ascendc-ops-test-design-reviewer（独立评审，只评审、不修改 TEST.md）
> **评审时间**：2026-09-02
> **评审方法**：条款级逐项核对 + 全量 CSV 程序化校验（629 行用例逐行核验 dtype/shape/tolerance/锁定域/axis 合法性）

---

**状态**: ✅通过

**条款总数**: 7 | 通过: 7 | 发现问题(HIGH): 0 | 需关注(MED): 0 | 低危提示(LOW): 2

---

## 1. spec.yaml 测试映射核对

TEST.md §2「spec.yaml 测试映射」章节存在且完整（强制规则 T4 满足），逐项核对：

| spec 字段 | TEST.md 承接位置 | 状态 |
|-----------|-----------------|------|
| dtype_policy.supported_combinations | §5.1/§5.2 dtype 矩阵、§5.3 L2 负向 dtype、§8 分支×dtype 表、`03_参数定义.yaml` dtype_with_ranges | ✓ |
| outputs[].shape_rule（y.shape=x.shape）/ broadcast | §5.2 功能矩阵（fn_rank*/fn_ax_*/dyn_*）、约束 C-L2N-001/002（`05_约束定义.yaml`） | ✓ |
| boundary_conditions（11 条） | §5.2 spec_bc1-6 正向、§5.3 L2 neg_bc7/8/9/11、§5.4 probe（bc10 空 Tensor） | ✓ |
| extreme_inputs（4 条） | §5.2 spec_xt1-4 | ✓ |
| math_semantics.reference_oracle | §6.2 Golden 设计（FP64 canndev 公式直译，TensorFlow FP64 oracle 交叉验证） | ✓ |
| numerical_tolerance.per_dtype | §6.1 精度验收标准 + CSV precision_tolerances/absolute_precision 列 | ✓ |
| determinism | §5.2(e) det_* 3 条（重复执行 ≥2 次 bitwise 一致） | ✓ |
| math_semantics.pending_device_probes（8 项，附加项） | §5.4 探测用例 9 条 + §7 探测协议 | ✓ |

## 2. 用例覆盖核对（逐项程序化核验）

CSV 实际行数与 TEST.md 声明完全一致：L0=30、L1=576、L2=14、probe=9（合计 629，全部用例名唯一）；arch35 汇总件 629 行 = 30+576+14+9，启用 601 = 629 − 14 L2 − 9 probe − 5 dyn。

| spec 项 | 期望覆盖 | 实际用例数 | 覆盖状态 |
|---------|---------|-----------|---------|
| dtype: fp16→fp16 | L0+L1 | 285（含 dyn 1） | ✓ |
| dtype: fp32→fp32 | L0+L1 | 321（含 dyn 4） | ✓ |
| dtype 负向（bf16/fp64/int32 → dtype_not_supported） | L2 | 3 | ✓ |
| boundary[1] 空 axis 逐元素 | L1 正向 | 2（+L0 tk_elewise_empty_2x3 同形态 1） | ✓ |
| boundary[2] 归约轴长度 1（R 维保留） | L1 正向 | 2 | ✓ |
| boundary[3] 单负轴转正 | L1 正向 | 2 | ✓ |
| boundary[4] 多轴 keepdims 内部广播 | L1 正向 | 2（+L0 tk_mseg ×2） | ✓ |
| boundary[5] eps=0 非零和（无 eps>0 校验） | L1 正向 | 2 | ✓ |
| boundary[6] eps<0 非零和（无值域校验） | L1 正向 | 2 | ✓ |
| boundary[7] axis 正越界 → attribute_value_out_of_range | L2 | 2 | ✓ |
| boundary[8] axis 负越界 → attribute_value_out_of_range | L2 | 2 | ✓ |
| boundary[9] rank=0 → shape_mismatch | L2 | 2 | ✓ |
| boundary[10] 空 Tensor（pending_device_probe） | 仅探测 | 1（probe，is_enabled=0） | ✓ |
| boundary[11] rank=9 → shape_mismatch | L2 | 2 | ✓ |
| 越界边界值扩展（axis=rank / axis=-(rank+1) / 多轴含越界） | L2 | 3 | ✓（增强） |
| extreme[1] 全零输入 + eps>0 | L1 | 2 | ✓ |
| extreme[2] fp16 上溢 60000.0（先升 FP32 再平方） | L1 | 1 | ✓ |
| extreme[3] subnormal-only（fp16 [1e-7,1e-6] / fp32 [1e-40,1e-39]） | L1 | 2 | ✓ |
| extreme[4] min/max 交替 ±65504 | L1 | 1（严格交替待 __input__ 插件，fallback 值域已可执行） | ✓ |
| pending_device_probes（8 项） | 仅探测（无 golden/无断言/is_enabled=0） | 9（8 项 + 混合 NaN 补充 1） | ✓ |
| determinism（bitwise_reproducible） | 重复执行比对 | 3 | ✓ |
| 已知 rank 动态维（shape/range/dtype 一进一出） | GEIR 模式 | 5（is_enabled=0，kernel 模式禁用） | ✓ |
| 6 TilingKey 分支路由（DESIGN §3.4 判定表） | 每分支×双 dtype | ELEWISE 279 / AR_FULLLOAD 170 / AR_SPLIT_D 27 / ARA_STRIDED 118 / MULTI_SEG 12 / EMPTY 仅探测 | ✓ |

## 3. 重点红线核验（任务指定项）

| 红线 | 核验结论 | 证据 |
|------|---------|------|
| pending_device_probe 8 项仅探测 | ✓ 通过 | probe CSV 9 行全部 `is_enabled=0`、`precision_tolerances`/`absolute_precision` 为空（无 golden）、remark 无 expect_error（无断言）；arch35 汇总件中同步禁用且容差列为空；覆盖报告明示 `normative_result=unset; automatic_golden_generation=forbidden` 及 completion_gate 回写路径 |
| Golden 为 FP64 canndev 公式（先 max 后 sqrt） | ✓ 通过 | TEST.md §6.2 代码块逐行对齐 spec `math_semantics.formula`：`np.sqrt(np.maximum(s, eps))`（★ 先 max 后 sqrt）；显式声明禁止 PyTorch `F.normalize`（eps 位置相反）并警示不得照抄同族 grad 的 `Sqrt→Maxs` 顺序；oracle 交叉验证（TF FP64 `cast→l2_normalize(axis,epsilon)`）与 canndev 公式一致；golden 插件落位 `tests/assets/golden.py`（测试工程阶段）已声明 |
| 重复轴不进契约 | ✓ 通过 | 全 629 行程序化扫描无重复 axis；`03_参数定义.yaml` 将 axis 随机长度收敛为 [[1,1]]（值域 {-1,0}）避免带放回采样产生重复轴，与 spec `shape_constraints.notes`（重复轴不增加测试契约）一致 |
| eps≤0 用例锁定域（分母>0） | ✓ 通过 | eps≤0 仅 bc5（eps=0.0）/bc6（eps=-1.0）共 4 行，数据域均为 `[0.1,1.0]` → sum(x²) ≥ 2×0.01 > 0 → `max(sum,eps)>0` 成立；其余全部正向用例 eps 为正（脚本随机值域仅正）；probe 的 eps=NaN/±Inf/零分母均在探测集、不挂 golden |
| 锁定 Golden 域全量成立 | ✓ 通过 | L0+L1 全部 606 行：值域无 nan/inf、shape 无 0 维（空 Tensor 仅探测）、axis 全部 ∈ [-rank,rank)（越界仅 L2 负向）、x/y shape 与 dtype 逐行相等 |
| tolerance 逐字一致 | ✓ 通过 | 全 606 行含 golden 用例容差与 spec `numerical_tolerance.per_dtype` 逐字一致（程序化比对 0 偏差）：fp16 rtol=atol=0.001953125、limit 0.1；fp32 rtol=0.0009765625、atol=0.0000152587890625（CSV 记 1.52587890625e-05，数值等价）、limit 0.01；matched_ratio 0.99（运行期判据，TEST.md §6.1 已说明无 CSV 列） |
| 6 TilingKey 分支路由与 DESIGN §3.4 判定表一致 | ✓ 通过 | `08_规格用例补充.py` infer_branch 忠实复刻判定表（totalNum=0→EMPTY；空 axis→ELEWISE；size=1 A 维消除/R 维保留；合轴；segCount≥2→MULTI_SEG；a0Size=1 按 AR 阈值→FULLLOAD/SPLIT_D；a0Size>1 按 rChunkMax 两步公式→ARA 全载/分载）。抽查 90 条规格用例 remark 路由全部正确：bc2 [2,1,3]×[1]→ARA R=1（与 DESIGN §3.4 消歧示例一致）、阈值邻域 R=16384 fp16→FULLLOAD(≤20117)/fp32→SPLIT_D(>12070)（与 DESIGN §3.10 数值演算一致）、连续多轴合并单段、全轴退化 AR、1D 全归约退化；分支×dtype 分布与 TEST.md §8 表逐格对账一致（606 合计） |
| L2 负向错误码与 spec error_codes 公开契约一致 | ✓ 通过 | 实际使用 {attribute_value_out_of_range, shape_mismatch, dtype_not_supported} ⊂ `public_operator_contract`；`internal_error` 未用于目标芯片断言（仅 spec bc10 baseline probe 记录，未生成 950 断言）；`null_input` 声明由 op_host UT 覆盖（CSV 不可表达，TEST.md §5.3 已说明） |
| 用例文件与 TEST.md 数量/分级一致 | ✓ 通过 | L0 30（脚本 15+规格 15）/L1 576（脚本 500+规格 76=bc12+xt6+fn50+det3+dyn5）/L2 14/probe 9，均与 CSV 实际行数一致；L1 启用 571（576−5 dyn）、kernel 汇总启用 601、fp16 L0 迭代一子集 20（13+7）均与 PLAN 迭代一口径对齐 |
| arch35 CSV 与仓内执行格式兼容 | ✓ 通过 | 26 列表头与同族 `l2_normalize_grad/tests/st/arch35/ttk_kernel_l2_normalize_grad_st.csv` 完全同名同序；属性名用本算子 `axis`（非 grad 的 `dim`）；L2/probe/dyn 行在 kernel 模式默认 is_enabled=0（错误断言/GEIR/探测另行启用）；dyn 行 `output_shape_unknown_indexes` 正确标记 -1 维位置、typical/shape_range 留痕于 remark |

## 4. 条款级评审结论

| 条款 ID | 结论 | 说明 |
|---------|------|------|
| TEST-SPEC-1（spec 一致性/映射章节） | ✓ 通过 | §2 映射章节完整，8 个 spec 字段全部有承接位置且经实物核验存在 |
| TEST-SPEC-2（dtype 覆盖） | ✓ 通过 | fp16/fp32 两组合在每个 TilingKey 分支均有用例（§8 分布逐格对账）；不支持 dtype 走 L2 负向拒绝 |
| TEST-SPEC-3（边界/极端覆盖） | ✓ 通过 | 11 boundary + 4 extreme 逐条有承接用例（见 §2 表）；bc10 按 pending_device_probe 治理仅探测 |
| TEST-SPEC-4（精度判据） | ✓ 通过 | 606 行容差列与 spec per_dtype 逐字一致（0 偏差）；无自行设定值 |
| TEST-SPEC-5（oracle 一致性） | ✓ 通过 | spec oracle 为 TensorFlow FP64（absent=false）；TEST.md golden 为 spec formula 的 FP64 直译（先 max 后 sqrt），语义与 oracle 等价，并显式禁止 F.normalize；域外 forbidden_for_golden 已落实（探测集无 golden） |
| TEST-COV-1（用例分级） | ✓ 通过 | L0 30（≤200）/L1 576（500~700）/L2 14（≤20）；关键路径（6 分支直通×核心 dtype、默认属性、PLAN 迭代一 shape）在 L0；boundary/extreme/dyn/determinism 正确分配至 L1；负向至 L2；探测独立成集 |
| TEST-REQ-1（需求承接） | ✓ 通过 | REQUIREMENTS §4.8 精度双门槛→§6.1；NaN/Inf 分类传播校验→probe 回写后补增（§6.2 条 5，符合 spec 治理）；eps 无值域拦截→bc5/bc6+探测；动态 shape 一进一出→dyn_* 5 条；空 Tensor/重复轴边界→探测集/随机收敛；设备 Alarm→§7 条 5；无 aclnn/无性能承诺→§1/§10；null_input→UT 承接已声明 |

## 5. 问题清单

| 条款 ID | 严重度 | 证据(TEST.md 位置) | spec.yaml 依据 | 修复建议 |
|---------|--------|--------------------|---------------|----------|
| TEST-SPEC-1（附属） | LOW | §4 表：「05_约束定义.yaml \| 隐式约束 8 条 + 算子特定 2 条」；实测 `05_约束定义.yaml` 隐式约束为 7 条（IMPLICIT-SHAPE-x / RANGE-x / RANGE-axis / LENGTH-axis / VALUE-LIST-axis / RANGE-eps / VALUE-eps）+ 算子特定 2 条（C-L2N-001/002） | 无（中间产物计数口径，非 spec 字段） | 将「隐式约束 8 条」更正为「7 条」；不影响测试设计有效性（约束内容与 C-L2N-001/002 本身核验正确） |
| TEST-SPEC-3（附属） | LOW | §5.2(b) xt1 行：spec `extreme_inputs[1]` 的 `machine_check` 为 `{kind: equals, value: 0.0}`；CSV 实现为 golden 对拍（golden 恰为 0）+ remark「expect y==0」，未设独立 equals-0.0 断言机制 | spec extreme_inputs[1] machine_check | 测试工程阶段为 xt1 增加 remark 驱动的 equals-0.0 显式断言（或确认 TTK golden 对拍通道中等价）；行为上设备 0/有限值=+0、golden=0，当前实现对设备实际输出的约束效果等价，风险极低 |

两项 LOW 均不阻断 CP2；修复由 ascendc-ops-tester 在下一轮测试工程阶段顺手处理即可。

## 6. 评审结论

- 测试设计与 spec.yaml 的一致性和覆盖完整性**通过**：11 boundary + 4 extreme + 8 pending_device_probe + dtype 矩阵 + determinism + 动态 shape 全量承接，无缺项（强制规则 T5 满足）；
- 精度判据逐字取自 spec per_dtype（强制规则 T2 满足）；golden 语义（FP64、先 max 后 sqrt、空 axis 不归约、负轴转正、keepdims）与 spec `math_semantics` 逐条对齐；
- pending_device_probe 治理红线（无 golden/无断言/is_enabled=0/completion_gate 回写）在四组 CSV、arch35 汇总件与覆盖报告三处一致落实；
- 629 行用例数量、分级、命名与 TEST.md 声明完全对账；arch35 汇总件与同族 grad 执行格式兼容；
- 分支路由推断与 DESIGN §3.4 判定表一致（含 size=1 R 维保留消歧、AR 阈值、ARA 两步公式），EMPTY 分支按探测战役覆盖符合 spec 治理。

**CP2 前置结论：测试设计评审通过，可进入测试执行/CP2。**
