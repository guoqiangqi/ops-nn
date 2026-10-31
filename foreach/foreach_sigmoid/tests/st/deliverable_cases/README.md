# ForeachSigmoid 交付用例副本

- 来源：operator-artifacts `cannbot-simt/ForeachSigmoid/deliverables/testcase/`（仓 @ `9863085`），2026-10-22 拷贝，逐文件 SHA-256 与源一致。
- 排除：`*_result.csv`（执行结果，非用例）、`*.bak`（备份重复）。

| 目录 | 内容 |
| --- | --- |
| `current/` | 交付件当前用例（kernel 套件 7 件＋覆盖率 yaml 2 件、aclnn 2 件、torch 2 件）。2026-10-20 static-st-review **未改动**交付用例，current 即原件；2026-10-31 按修订建议**新增** 4 份补充套件（下表），存量交付文件内容未由本次修订改动 |
| `revision-proposal/` | 评审产出的修订建议：`st-revision-proposal.csv/md`（P0/P1 建议清单，含 aclnn 异常层、dtype 拒绝、容量见证等）。R-01～R-22 中可由 TTK CSV 表达者已于 2026-10-31 落地为 `current/` 补充套件，其余项与原因见 Longtail-fix `group_06/ForeachSigmoid/result/ST-CASE-CHANGES-20261031.md` |

2026-10-31 新增补充套件（用例 ID 前缀与存量套件不冲突，逐行 `remark` 标注对应建议编号）：

| 文件 | 行数 | 内容 |
| --- | ---: | --- |
| `current/03_foreach_sigmoid_blackbox_l1_tse_supp.csv` | 23 | kernel 功能补充：rank0×3、rank6×3、混合 rank 列表、空/非空混合列表、列表长度 256、`-0.0`/类型极值/次正规 7 条、多核与尾轮见证 3 条、超大与 int32/4G 容量见证 3 条（`is_enabled=FALSE` 隔离） |
| `current/03_foreach_sigmoid_blackbox_l2_tse_exceptions.csv` | 9 | kernel 拒绝族：rank9、out numel<x、列表内混合 dtype、float64/int32/bool 不支持、列表 257、非 ND 格式、len(out)≠len(x) |
| `current/aclnn_foreach_sigmoid_l1_functional.csv` | 18 | aclnn L1 组合层：rank0/5/6/7、混合 rank 列表、列表 256、`-0.0`/极值/次正规、非连续输入（strides/offsets/storage）、空/非空混合列表、超大与 int32 见证 2 条（隔离） |
| `current/aclnn_foreach_sigmoid_l2_exceptions.csv` | 10 | aclnn L2 异常层：不支持 dtype×3、x/out dtype 不一致、out numel<x、列表内混合 dtype、rank9、非 ND 格式、列表 257、len(out)≠len(x) |

TTK 校验（`--plat=Ascend950PR_9579`）：kernel `--validate` 20/20＋9/9，aclnn `--validate` 16/16＋10/10 全部 VALID；
5 条 `is_enabled=FALSE` 的容量/超大见证行被 `--validate` 跳过（临时改 TRUE 复验为 23/23、可解析），保留隔离标记。
逐例回执与生成脚本见 Longtail-fix `group_06/ForeachSigmoid/result/ttk-evidence-20261031.md`。

评审原始结论：Longtail-fix `group_06/ForeachSigmoid/result/st-review/final-report.md`、`result/static/final-report.md`；评审消费的合并副本与原件映射：`result/cases/`。

注意：副本仅归档，未上板执行；拒绝族的错误码匹配依赖算子侧 arch35 校验（另有在途改动），未取证前按 GAP 记录。
