# aclnnForeachAddList ST 设计评审报告

## 1. 概述

- **算子/接口**：aclnnForeachAddList（foreach_add_list，ops-nn 仓）
- **接口类型**：aclnn（V1，alpha 为 aclTensor）
- **目标产品**：Ascend 950PR&950DT
- **csv_mode**：aclnn（14 列）
- **生成时间**：2026-11-30
- **设计流程**：CannbotHarness ascendc-st-design 新版 SKILL.md 步骤 1~5（单接口设计目录 design/aclnnForeachAddList/）

## 2. 产物清单

| 产物 | 路径 | 状态 |
|------|------|------|
| 01 参数说明 | design/aclnnForeachAddList/01_parameter_description.md | 完成（15 条 R 约束 + 反向校验表 + 3 个待确认项） |
| 02 测试因子 | design/aclnnForeachAddList/02_test_factors.yaml | 完成（x1/x2/alpha/out 四参数） |
| 03 场景枚举 | design/aclnnForeachAddList/03_scenario_enumeration.md | 完成（C1~C11 + ET/BD/EX + 覆盖验证回填） |
| 04 约束模块 | design/aclnnForeachAddList/04_constraints.py | 完成（9 个 @solves + validate_constraints 覆盖 R1~R15） |
| 05 拓扑 | design/aclnnForeachAddList/05_topology.md | 由 --topology-out 自动生成 |
| L0 CSV | testcases/aclnnForeachAddList_l0_functional.csv | 47 条 |
| L1 全量 CSV | testcases/aclnnForeachAddList_l1_all_functional.csv | 719 条 |
| L1 精简 CSV | testcases/aclnnForeachAddList_l1_functional.csv | 627 条 |
| L2 异常 CSV | testcases/aclnnForeachAddList_l2_exception.csv | 21 条 |
| QA 报告 | design/aclnnForeachAddList/qa_auto_report.md | 全部通过（Q11 修复后） |

## 3. 各阶段门禁结果

| 阶段 | 结果 | 说明 |
|------|------|------|
| 4A 约束校验（--validate, 100 样本） | 通过 | 约束满足率 100%、域可达率 100%、R1~R15 追溯完整、无 MISMATCH；1 条信息性告警见 §5 |
| 4B 用例生成（L0/L1/L2） | 通过 | 约束正确性校验 47/719 条全部合法；修复记录见 §4 |
| 4C 自动校验（qa_verify_oracle.py） | 通过 | 退出码 0，Q11 修复后全部 PASS |
| 4D 评审报告 | 本文件 | — |

## 4. 修复记录（修复-重跑循环）

1. **R10 违规 + L0 全量未求解（首轮 4B）**：YAML 中 `x2.dimensions/out.dimensions` 空占位因子无 @solves 覆盖，引擎按空域采样并注册 IMPL-SHAPE 生成 `x2.shape`，与 `x2.shape_list`（@solves 从 x1 复制）rank 不一致，触发 R10 违规（215/275）；同时空域采样失败导致 L0 全部未求解。修复：删除无 @solves 覆盖的空占位因子（x2/out 的 dimensions 与 shape_list 由 @solves/推导承担）。修复后 L0 47 条、L1 719 条全部合法。
2. **Q11 EX 预期错误码缺失（首轮 4C）**：03 场景表 EX-S2/S4~S8 错误码列仅写数字（561002/161002），未携带 `ACLNN_ERR_*` 标识。修复：统一补齐 `ACLNN_ERR_INNER_TILING_ERROR（561002）` / `ACLNN_ERR_PARAM_INVALID（161002）` 表述后重跑，Q11 PASS。

## 5. 信息性告警确认

- **[HARDCODED-SHAPE] alpha.shape 返回 4 个字面量**：确认为刻意设计。alpha 语义为"元素个数=1"（R9/561002 约束），合法形态空间即 {[], [1], [1,1], [1,1,1]} 的有限枚举（C11-S1~S4 场景），`generate_random_shape()` 无法保证 numel=1 语义。保留。
- **same-dtype target 未求解（bfloat16/int16/int8/uint8）**：引擎 same-dtype 机制尝试将 alpha.dtype 与 x1.dtype 锁定为同值，但 R8 要求这些 dtype 时 alpha=int32/float32，锁定值非法被正确拒绝——属于约束正确拦截，非缺陷。合法 same-dtype 组合（float32/float16/int32）均已生成用例。

## 6. 覆盖结论

- dtype：7 种（float32/float16/bfloat16/int32/int16/int8/uint8）在 L0/L1 全覆盖，alpha 7 种映射组合全覆盖。
- alpha 形态：[]（0 维）、[1]、[1,1]、[1,1,1] 全覆盖（numel=1 语义）。
- 列表长度：1~128，122 个不同长度值（含下界 1 与上界 128，BD-S2 锁定 128）。
- 维度：x1.dimensions 0~8（L0 单因子覆盖 + BD-S3/S4 锁定 8/0）。
- 空 Tensor：x1/x2 成员含 0 轴（引擎 Path B 自动 ET 目标 + ET-S1~S3 多成员空场景）；alpha 空场景在 L2（561002）。
- 非连续：L1 附带 3 条 NC 用例（transpose/broadcast/asstrided）。
- inf/nan：float dtype 用例由引擎 infnan 目标注入（input_data_ranges 含 inf/-inf/nan 边界）。
- 异常：21 条 L2（EX-S1~S8 + 引擎自动 dtype/format/缺失/空 alpha 异常）。
- 值域：int8/int16/int32/uint8 binary_equal（golden 容差表）；float16/float32/bfloat16 cross_check L1。

## 7. 遗留与说明

- 161001（空指针）无法以因子组合表达，属运行时指针校验（executor 层），在 L2 说明性覆盖（exc_missing 引擎用例覆盖必选参数缺失形态）；上板执行时由 TTK 负实际验证。
- V1 文档未声明列表个数上限，采用映射默认 [1,128]（BD-S2 覆盖 128）；若确认共享 V2 的 256 上界可上调（见 01 确认项1）。
- 列表内成员 rank 异构场景（如 (2,3) 与 (1,3,4) 并存）受引擎 IMPL-SHAPE-LIST 同 rank 限制，本接口用例为"同 rank、异 shape"成员组合；rank 异构由 geir 通路 CSV 补充覆盖（见 01 确认项2）。
- F16 x1 + F32 alpha 组合（def.cpp 950 支持、V1 文档未声明）按文档忠实性未纳入 V1 用例，见 01 确认项3（V2 已按文档覆盖 F16→{F16,F32,F64}）。
