# upsample_linear1d 设计审查报告（第2轮）

**审查结果**: ❌ FAIL（共 1 个问题需修复）

## 问题清单

| # | 维度 | 严重级别 | 问题描述 | 涉及文档 | 参考章节 |
|---|------|----------|----------|----------|----------|
| 1 | TSE测试覆盖合规性 | MEDIUM | TSE缺少 alignCorners=True + scale>0（scale≠1.0）的组合用例，仅覆盖 scale=1.0（identity场景），未覆盖 scale=2.0/0.5/1.5 等值，该组合下 rwidth=(L-1)/(floor(L*scale)-1) 与 alignCorners=False 时 rwidth=1/scale 公式不同，需独立验证 | 03_upsample_linear1d_blackbox_tse.csv | op_tse_skill Part1"组合测试策略"；SE文档决策#4（alignCorners双模式）和决策#5（scales处理） |

## PASS 项

| 维度 | 结果 |
|------|------|
| 原型规格一致性 | PASS |
| MDE设计规范合规性 | PASS |
| TSE测试覆盖合规性（dtype覆盖、值域覆盖、用例合法性、Golden脚本） | PASS |

## R1遗留项确认

| R1问题 | 严重级别 | V2状态 |
|--------|----------|--------|
| MDE infershape 缺少 scales>0 时 outputSize 重算逻辑 | MEDIUM | ✅ 已修复（MDE Section 7.2 infershape 已补充 scales>0 重算逻辑） |
| TSE fp32 用例 precision_tolerances 1e-4 与 SE 1e-5 不一致 | MEDIUM | ✅ 已修复（V2 CSV fp32 precision_tolerances 已调整为 1e-5） |
| SE 文档内部命名不一致（scale vs scales） | LOW | 遗留（不影响后续流程） |
| SE 第2.2节将 outputSize 列为独立输入行而非 ATTR | LOW | 遗留（不影响后续流程） |

审查时间: 2026-06-08 01:55:00