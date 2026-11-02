# FusedBiasLeakyReluGrad 验证报告归档

- `final-report.md`：已有 ST 用例评审主报告（评审完成度 COMPLETE，设计覆盖 PARTIAL，22 项 P2 发现，设备执行 NOT_REQUESTED）。
- `shape-statistics.md`：套件 Shape 大小占比与容量边界统计。
- `ST-INPUT-MAPPING.md`：评审输入识别与绑定依据（接口/等级判定、重复副本去重、未纳入的派生用例）。
- `originals/`：修订前的 3 份交付原件字节副本。
- `ttk-validate/`：TTK `--validate` 与 `--list` 逐用例回执 CSV 及摘要（`--plat=Ascend950PR_9579`）。

未随仓提交的大体量证据保留在生成环境工作区，需要时按路径取回：

- 场景 Checklist 逐项证据（2.0MB）与结构化报告 JSON（776KB）：
  `/mnt/workspace/gitCode/cann/CannbotHarness/ascendc-operator-validation/validation-runs/FusedBiasLeakyReluGrad-st-review-20261023-190539/artifacts/st-scenario-checklist.json`、同目录 `final-report.json`
- TTK 完整原始日志（254KB）：同工作区 `st_fixtures/ttk/ttk_validate_log.txt`
