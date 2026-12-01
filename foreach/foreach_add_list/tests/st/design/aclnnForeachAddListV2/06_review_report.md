# aclnnForeachAddListV2 ST 设计评审报告

## 1. 概述

- **算子/接口**：aclnnForeachAddListV2（foreach_add_list，ops-nn 仓）
- **接口类型**：aclnn（V2，alpha 为 aclScalar）
- **目标产品**：Ascend 950PR&950DT
- **csv_mode**：aclnn（14 列）
- **生成时间**：2026-11-30
- **设计流程**：CannbotHarness ascendc-st-design 新版 SKILL.md 步骤 1~5（单接口设计目录 design/aclnnForeachAddListV2/）

## 2. 产物清单

| 产物 | 路径 | 状态 |
|------|------|------|
| 01 参数说明 | design/aclnnForeachAddListV2/01_parameter_description.md | 完成（14 条 R 约束 + 反向校验表 + 3 个待确认项） |
| 02 测试因子 | design/aclnnForeachAddListV2/02_test_factors.yaml | 完成（x1/x2/alpha(aclScalar)/out 四参数） |
| 03 场景枚举 | design/aclnnForeachAddListV2/03_scenario_enumeration.md | 完成（C1~C11 + ET/BD/EX + 覆盖验证） |
| 04 约束模块 | design/aclnnForeachAddListV2/04_constraints.py | 完成（7 个 @solves + validate_constraints 覆盖 R1~R14） |
| 05 拓扑 | design/aclnnForeachAddListV2/05_topology.md | 由 --topology-out 自动生成 |
| L0 CSV | testcases/aclnnForeachAddListV2_l0_functional.csv | 42 条 |
| L1 全量 CSV | testcases/aclnnForeachAddListV2_l1_all_functional.csv | 549 条 |
| L1 精简 CSV | testcases/aclnnForeachAddListV2_l1_functional.csv | 489 条 |
| L2 异常 CSV | testcases/aclnnForeachAddListV2_l2_exception.csv | 18 条 |
| QA 报告 | design/aclnnForeachAddListV2/qa_auto_report.md | 全部通过 |

## 3. 各阶段门禁结果

| 阶段 | 结果 | 说明 |
|------|------|------|
| 4A 约束校验（--validate, 100 样本） | 通过 | 约束满足率 100%、域可达率 100%、R1~R14 追溯完整、无 MISMATCH、无告警 |
| 4B 用例生成（L0/L1/L2） | 通过 | 首轮即通过（复用 V1 的空占位因子修复经验） |
| 4C 自动校验（qa_verify_oracle.py） | 通过 | 退出码 0，全部 PASS |
| 4D 评审报告 | 本文件 | — |

## 4. 与 V1 的结构差异处理

| 差异点 | V1 | V2 | V2 设计处理 |
|--------|----|----|------------|
| alpha 类型 | aclTensor（元素个数=1，561002 约束） | aclScalar | alpha 因子改为 scalar_dtypes/attributes 表达；R9（numel=1）与 561002 不适用；EX 增加 R8 违反场景（alpha dtype 与 x1 映射不符 → 161002） |
| alpha dtype 映射 | 单候选（F16→F16 等） | 950 段多候选 | @solves 返回 Candidates，x1=F16 → alpha∈{F16,F32,F64}，x1=F32/BF16 → {F32,F64}，x1∈{I32,I16,I8,U8} → {I32,I64} |
| 列表个数上限 | 文档未声明（默认 [1,128]） | 950 段明确 256 | length_ranges [[1,256]]，BD-S2 锁定 256 |
| 错误码 | 161001/161002/561002 | 161001/161002 | EX 场景全部映射 161002（alpha 相关异常并入 dtype 不支持类） |

## 5. 覆盖结论

- dtype：x1 7 种全覆盖；alpha 标量 dtype 5 种（float32/float16/int32/float64/int64）按 950 段映射全覆盖（含 F16×{F16,F32,F64} 三候选组合）。
- 列表长度：1~256（198 个不同长度值；含下界 1 与 950 段上界 256，BD-S2 锁定 256）。
- 维度：x1.dimensions 0~8（L0 单因子 + BD-S3/S4 锁定 8/0）。
- 空 Tensor：x1/x2 成员含 0 轴（引擎 Path B 自动 ET + ET-S1~S3）；alpha 标量无空 tensor 概念。
- 非连续：L1 附带 NC 用例。
- inf/nan：float dtype 的 x1/x2 与 float alpha 标量均由引擎注入 inf/-inf/nan 边界。
- 异常：18 条 L2（EX-S1~S8 + 引擎自动 dtype/format/缺失异常）。

## 6. 遗留与说明

- alpha dtype 映射取 950 段（F16→{F16,F32,F64}）；文档总段/A2A3 段不含 FLOAT32。若目标产品改为 A2/A3 需按总段收窄（见 01 确认项1）。
- 161001（空指针）与 V1 同理，运行时指针校验，L2 说明性覆盖。
- 列表内成员 rank 异构由 geir 通路补充覆盖（同 V1 确认项2）。
