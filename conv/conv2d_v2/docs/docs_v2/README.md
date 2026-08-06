# BiasAdd-Conv `docs_v2` 文档集

## 目的

本目录是 BiasAdd-Conv 融合下一阶段的隔离资料集。它不替代上级 `docs/`，也不表示其中所有复制文件已经冻结。

下一阶段必须先阅读本目录中的 `01_biasadd_conv_fusion_next_action_plan.md`，再按资料优先级使用其他文件。

## 当前已确认的新输入

1. 目标 Conv 输入图中不产生 `offset_w` 节点；下一阶段不再为 `offset_w` 设计 Pattern、Replacement 或 UT 场景。
2. R 模式的 Reshape 有两个必选输入：
   - `Reshape.input0`：bias 数据；
   - `Reshape.input1`：shape Tensor。
3. Reshape 的全部上游中，只有一个输入能够被旧框架解析为 bias weight；shape 输入必须存在，但不能形成第二个 weight 候选。
4. R 模式保留 single/double 两种外部输出拓扑：Reshape 只有 Add 消费者时使用 single；Reshape 还有其他消费者或图输出时使用 double。
5. R 模式的 weight 解析实现决策见 `02_r_mode_weight_resolution_decision.md`：维持当前按固定端口使用
   `GNode` 公开接口的实现，不引入旧 `OpDescUtils::GetWeights`，代码和 UT 不修改。

## 资料使用顺序

| 顺序 | 文件 | 用途 | 当前状态 |
|---|---|---|---|
| 1 | `biasadd_conv_fusion_behavior_contract.md` | 功能验收：哪些图融合、不融合及目标结构 | 候选基线；需按本次新输入做一次小范围同步 |
| 2 | `biasadd_conv_fusion_old_pass_branch_ledger.md` | 旧 `.cc` 的唯一行为账本 | 旧行为基线 |
| 3 | `biasadd_conv_fusion_sd.md` | Pattern、判断、Replacement 的职责划分 | 候选设计；仍含 offset 相关实现描述，需同步后使用 |
| 4 | `biasadd_conv_fusion_old_behavior_evidence.md`、`biasadd_conv_fusion_contract_old_pass_comparison.md` | 旧行为证据和需求映射 | 证据辅助，不单独改变合同 |
| 5 | `biasadd_conv_fusion_framework_feasibility.md` | 新框架能力和探针结论 | 只证明可实现性，不反向扩大或缩小白名单 |
| 6 | `biasadd_conv_fusion_current_implementation_three_way_audit.md` | 当前新代码的差异线索 | 实现审计，不是功能基线 |
| 7 | `02_r_mode_weight_resolution_decision.md` | R 模式 weight 解析的新框架实现决策和重开条件 | 已关闭；维持当前代码 |
| 8 | `03_old_pass_not_changed_paths.md` | 旧 Pass 的 18 个显式 `NOT_CHANGED` 返回位置及中文解释 | 旧代码控制流记录 |
| 9 | `04_old_not_changed_mapping_and_requirement_audit.md` | 旧 `NOT_CHANGED` 到 Pattern/Meet/汇总点映射及额外拒绝审计 | 本次映射和日志依据 |
| 10 | `05_old_new_not_changed_comparison_report.md` | 新旧拒绝数量、旧18项落位及 `FW/EXTRA` 来源解释 | 新旧拒绝对比报告 |
| 11 | `06_extra_rejection_review.md` | `EXTRA-001～EXTRA-006` 逐项新旧行为、收紧证据和原因审查 | 本轮六项 EXTRA 审查报告 |
| 12 | `biasadd_conv_fusion_target_structure_review.md` | 目标图结构检查 | 结构验收辅助 |
| 13 | `biasadd_conv_fusion_ut_gap_matrix.md`、`biasadd_conv_fusion_traceability_matrix.md` | UT 和需求追踪 | 行为基线同步后再使用 |
| 14 | `pattern_fusion_pass_migration_guide_latex.txt`、`biasadd_conv_fusion_graphs_latex.txt` | 新框架学习和图示 | 说明材料，不定义功能 |

## 未复制到本目录的历史材料

以下文件保留在上级 `docs/`，本阶段不作为直接实现依据：

- 第三方审阅说明、问题处置和第二次审阅记录；
- 旧的当前实现差异表；
- 可行性一致性审计；
- 会话交接文档；
- 修改执行历史报告。

它们只用于追溯过程，不应与当前功能基线混用。

## 重要边界

- 旧 Pass `.cc` 仍是旧行为唯一证据；
- 新信息中明确的“无 offset_w”是本阶段待落实的输入图事实；
- Reshape 的 `shape` 不是可省略的输入，它是第二个真实输入端口；
- 不得把“只有一个 bias weight 候选”误写成“Reshape 只有一个输入”；
- 不得把“shape 不能形成第二个可解析 weight”扩大为 Reshape 算子通用的“shape 必须非 Const”规则；
- 不因旧 `OpDescUtils::GetWeights` 与当前安装包中符号同名、命名空间相同，就在 `GNode` Pass 中引入旧内部接口；
- 未完成合同和 SD 同步前，不修改生产代码和 UT 期望。
