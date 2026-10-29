# ForeachSubScalar 交付用例副本

- 来源：operator-artifacts `cannbot-simt/ForeachSubScalar/deliverables/testcase/`（仓 @ `9863085`），2026-10-22 拷贝，逐文件 SHA-256 与源一致。
- 排除：`*_result.csv`（执行结果，非用例）、`*.bak`（备份重复）。

| 目录 | 内容 |
| --- | --- |
| `current/` | 交付件当前字节：含 2026-10-22 修订结果——`03_..._blackbox_l1_tse.csv`（154→167）、`03_..._blackbox_l2_tse_fix.csv`（236→247）、`aclnn_foreach_sub_scalar_fix.csv`（25→37，并修复 `_20` scalar dtype 契约违规）；新增 `aclnn_foreach_sub_scalar_l2_exceptions.csv`（拒绝层 10 条）与 `aclnn_foreach_sub_scalar_v2.csv`（V2 路由 12 条，**草案**：scalar 经 attributes＋scalar_dtypes 表达，未经 TTK 确认）；其余文件未改动 |
| `originals/` | 修订前 3 个被改文件的原始字节备份 |

修订依据与逐条映射：Longtail-fix `group_06/ForeachSubScalar/result/ST-CASE-CHANGES.md`；评审原始结论：同目录 `result/st-review/final-report.md`、`result/static/final-report.md`。交付侧原件与备份：`operator-artifacts/.../deliverables/testcase/originals-20261022/`。

注意：副本仅归档，未上板执行；静态检查发现的两项 P1 代码缺陷（x/out 长度越界读、arch35 多核冗余）已由分支 `087694be` 修复，拒绝用例的错误码匹配仍需 TTK 承接。
