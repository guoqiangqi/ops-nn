# FullK B1 跳零实施与验收计划（完成记录）

| 阶段 | 内容 | 状态 | 主要证据 |
|---|---|---|---|
| S0 | 冻结 48 例、baseline、精度与计时口径 | 完成 | `../full48/ttk_kernel_conv3d_transpose_v2.csv`、`baseline_48_close.csv` |
| S1 | 在直调原型验证 FullK、bias、N/W 切分和 B1 跳零 | 完成 | 最终有效逻辑已迁移；历史原型不再交付 |
| S2 | 迁移到 `Conv3DBackpropInputV2` 共享 1D W-tile | 完成 | 3 个共享 host/kernel 源文件 |
| S3 | host、kernel、同步检查及 4 例冒烟 | 完成 | `../logs/BUILD_AND_CHECK.md`、`../smoke/smoke_4_close.csv` |
| S4 | 同口径全量 48 例功能、精度、OOB、性能 | 完成 | `../full48/candidate_48_close.csv`、`comparison.csv`、`summary.json` |
| S5 | 恢复 CANN 安装态，整理材料，提交并推送 | 完成 | `../logs/hotpatch_restore.json`、Git 提交记录 |

## 验收口径

- 48/48 必须有有效执行、精度、OOB 和性能记录；
- BF16 冻结精度：有限值、OOB 通过、close ratio `>=99.9%`；
- 全量 48 例几何平均加速比 `>=3x`；
- 报告逐例记录最终分支、核数、baseline/candidate 时延与加速比。

最终结果为 48/48 冻结精度/OOB 通过、几何平均 3.268x，所有硬门槛完成。
