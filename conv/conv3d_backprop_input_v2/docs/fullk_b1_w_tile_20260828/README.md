# FullK B1 跳零最终交付材料

本目录是 `Conv3DBackpropInputV2` 共享 1D W-tile 模板本次优化的唯一交付目录。
材料只保留最终有效方案、可复现输入、基线、全量结果和必要验证记录；直调原型、
V4/V5、pure-AIV、mixed-AIC/AIV、失败诊断、build/data/pycache 等历史产物均不属于最终方案。

## 目录说明

| 路径 | 内容 |
|---|---|
| [DESIGN.md](design/DESIGN.md) | 最终 FullK B1 跳零设计 |
| [PLAN.md](design/PLAN.md) | 已执行的实现与验收计划 |
| [REPORT.md](REPORT.md) | 48 例功能、精度、性能和回退结论 |
| `full48/` | 原始用例、冻结基线、candidate、逐例对比、汇总、命令及原始 TTK 输出 |
| `smoke/` | 迁移后的 4 例冒烟结果 |
| `logs/` | 严格同步检查、构建摘要和热替换恢复清单 |
| `tools/` | 独立 CPU golden，以及由 baseline/candidate 生成逐例对比与汇总的脚本 |
| [CLEANUP.md](CLEANUP.md) | 历史材料清理范围和保留原则 |

`full48/stdout.log` 是正式运行的原始证据，因此保留当时的绝对路径；可复现入口
`full48/command.txt` 已改为以本交付目录和仓库根目录为基准，不依赖已清理的历史实验目录。

## 最终结论

- 冻结 48 例执行、冻结精度和 OOB：`48/48 PASS`，无 `not run`。
- 全量几何平均加速比：`3.268x`，达到最终整体 `>=3x` 目标。
- 新 dense FullK+bias 分支 12 例几何平均：`15.863x`。
- 实现位于 `conv/conv3d_backprop_input_v2` 的共享 tiling/kernel 中；
  `Conv3DTransposeV2` 与其他模板一致，通过派生类注册使用。
- 最终只保留 pure-AIC FullK B1 完整覆盖跳零，不包含纯 AIV 或 mixed 实现。
