# GroupNormSiluQuant 转测交付件检查

扫描对象：`/workspace/zl_tmp/changwei_deliverables/GroupNormSiluQuant`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-07-29

## 结论：2 条

## 深度核查

- **[低] H-table-many-na**（需人工复核） — 06_operator_info.xlsx 的 [算子信息] 里「不涉及」有 5 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×5

- **[低] H-table-many-na**（需人工复核） — 07_self_verification.xlsx 的 [自验证报告] 里「不涉及」有 6 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×6

## 本次核查了什么

| 检查项 | 依据 | 结果 |
|---|---|---|
| 7 项交付件齐备 | handover-deliverables | 齐备 |
| 01 六节 / 02 九节骨架 | 固定格式 | 完整 |
| 05 三类结果非空 | 泛化/精度/性能 | 均非空 |
| 泛化规模 ≥ 800 例 | verification §4 | 达标 |
| 运行模式留痕 | 应记 `--binary=release --dynamic=false` | 有记录 |
| 判定列无整列 UNKNOWN | 结果 CSV | 正常 |
| 06/07 表取值合规 | 红线 R4 | 有问题 |
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | **未派单** |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。
