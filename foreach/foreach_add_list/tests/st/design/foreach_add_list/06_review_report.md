# foreach_add_list ST 设计评审报告（kernel / REG_OP）

## 1. 概述

- **算子/接口**：foreach_add_list（REG_OP：ForeachAddList）
- **接口类型**：reg_op（proto.h + def.cpp + README）
- **目标产品**：Ascend 950PR&950DT
- **csv_mode**：kernel（26 列 TTK kernel 格式）
- **生成时间**：2026-11-30
- **设计流程**：CannbotHarness ascendc-st-design 新版 SKILL.md 步骤 1~5（设计目录 design/foreach_add_list/）

## 2. 产物清单

| 产物 | 路径 | 状态 |
|------|------|------|
| 01 参数说明 | design/foreach_add_list/01_parameter_description.md | 完成（13 条 R 约束 + 反向校验表 + 4 个待确认项） |
| 02 测试因子 | design/foreach_add_list/02_test_factors.yaml | 完成（x1/x2/alpha/y 四参数；support_dynamic_rank=true） |
| 03 场景枚举 | design/foreach_add_list/03_scenario_enumeration.md | 完成（C1~C11 + ET/BD/EX + 覆盖验证） |
| 04 约束模块 | design/foreach_add_list/04_constraints.py | 完成（8 个 @solves + validate_constraints 覆盖 R1~R13） |
| 05 拓扑 | design/foreach_add_list/05_topology.md | 由 --topology-out 自动生成 |
| L0 CSV | testcases/foreach_add_list_l0_functional.csv | 47 条 |
| L1 全量 CSV | testcases/foreach_add_list_l1_all_functional.csv | 660 条 |
| L1 精简 CSV | testcases/foreach_add_list_l1_functional.csv | 591 条 |
| L2 异常 CSV | testcases/foreach_add_list_l2_exception.csv | 20 条 |
| QA 报告 | design/foreach_add_list/qa_auto_report.md | 全部通过 |

## 3. 各阶段门禁结果

| 阶段 | 结果 | 说明 |
|------|------|------|
| 4A 约束校验（--validate, 100 样本） | 通过 | R1~R13 追溯完整、无 MISMATCH；1 条 HARDCODED-SHAPE 信息性告警（alpha numel=1 形态枚举，同 aclnn V1 结论） |
| 4B 用例生成 | 通过 | 首轮通过；BD/EX 场景锁定派生因子仅提示性 WARN（alpha.shape/alpha.dtype、x2 因子为 @solves target，为表达边界/异常形态刻意锁定，用例正常生成） |
| 4C 自动校验 | 通过 | 退出码 0 |
| 4D 评审报告 | 本文件 | — |

## 4. 覆盖结论

- dtype：x1 7 种（def.cpp tensor_dtype_list 权威来源）；alpha 配对 7 种，含 F16 x1 → {F16, F32} 双候选（def.cpp 950 RegBase 特例）。
- alpha 形态：[]（0 维）、[1]、[1,1]、[1,1,1] 全覆盖（numel=1）。
- 列表长度：1~128（映射默认上限，BD-S2 锁定 128；文档无 kernel 层个数上限声明）。
- 维度：x1.dimensions 0~8；dyn_input_shapes 覆盖 [-2] 未知 Rank（DynamicRankSupportFlag(true)，660/660 条含动态 shape 声明）。
- 空 Tensor：x1/x2 成员含 0 轴（引擎 Path B + ET-S1~S3）；alpha 空（R9 违反）在 L2。
- 非连续：L1 附带 NC 用例；def.cpp AutoContiguous（框架自动连续化）。
- inf/nan：float dtype 由引擎注入。
- 异常：20 条 L2（EX-S1~S7 + 引擎自动 dtype/format/缺失/空 alpha）。

## 5. 遗留与说明

- kernel 层无错误码表（161001/161002/561002 属 aclnn 层）；kernel L2 用引擎通用 ACL_ERROR_* 标记预期（见 01 确认项3）。
- 列表个数上限 128 为映射默认值（文档未约束；aclnn V2 950 为 256），见 01 确认项1。
- 列表内成员 rank 异构由 geir 通路补充覆盖（同 aclnn 设计）。
