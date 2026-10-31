# 用例绑定口径与未导入项

## 1. 已导入（`as-reviewed/` 为评审实际消费的合并副本，`originals/` 为对应原件）

| 路由/等级 | 合并副本 | 原件（`operator-artifacts/.../testcase/`） | 行数 | 判定证据 |
| --- | --- | --- | --- | --- |
| kernel/L0 | `kernel/L0.csv` | `03_foreach_sigmoid_blackbox_tse.csv` | 200 | 文件名与内容均无等级标签、无覆盖率清单；`Longtail-fix/group_06/ForeachSigmoid/README.md` 记为“黑盒门槛用例 200 条”交付项；与 GIoUGrad 既有 `static-st-review` 绑定先例一致 |
| kernel/L1 | `kernel/L1.csv` | `03_foreach_sigmoid_blackbox_l1_tse.csv` | 72 | 文件名 L1 + `03_..._l1_tse_coverage_report.yaml`（`actual_source: published_kernel_csv` 指向本文件，`final_case_count: 72`） |
| kernel/L2 | `kernel/L2.csv` | `03_foreach_sigmoid_blackbox_l2_tse_fix.csv` | 160 | 文件名 L2 + `03_..._l2_tse_coverage_report.yaml`（`final_case_count: 160`）；与基线版同 160 个 ID，仅 `input_dtypes` 由扁平 `('float16',)` 修正为嵌套 `(('float16',),)` |
| aclnn/L0 | `aclnn/L0.csv` | `aclnn_foreach_sigmoid_fix.csv` | 20 | `api_name=aclnnForeachSigmoid` + `tensor_view_shapes` 列布局；`result/ForeachSigmoid.csv` 的 20 条执行记录字段与 `_fix` 一致（`tensor_dtypes`、`tensor_view_shapes` 20/20），基线版 0/20 |
| kernel-geir/L0/L1/L2 | `kernel/geir/L0.csv`、`L1.csv`、`L2.csv` | `03_..._blackbox_tse_geir.csv`、`03_..._blackbox_l1_tse_geir.csv`、`03_..._blackbox_l2_tse_geir.csv` | 200/72/160 | 与对应基线套件 ID 集合逐一相等，按 companion 绑定到同接口同等级 |

`*.csv.sources.json` 保留合并副本每一行对应的原始文件与行号，用于回溯。

## 2. 未导入项及原因

| 文件 | 原因 |
| --- | --- |
| `03_foreach_sigmoid_blackbox_l2_tse.csv`(160) | 与已导入 `_fix` 版 160 个 ID 全同，同等级导入会有一份被判重复 ID 丢弃；原件仍在交付件目录，未改写 |
| `aclnn_foreach_sigmoid.csv`(20) | 与 `_fix` 版 20 个 ID 全同；`_fix` 为实际执行版本 |
| `torch_foreach_sigmoid.csv`(20)、`torch_foreach_sigmoid_fix.csv`(20) | 框架 `st_review.interfaces` 仅支持 `kernel`/`aclnn` 两种路由；`api_name=torch._foreach_sigmoid` 属 Torch 通路，塞入 `aclnn` 会伪造路由身份，故整体记为未评审缺口 |
| `aclnn_foreach_sigmoid_fix_result.csv`、`torch_foreach_sigmoid_fix_result.csv`、`result/*.csv` | 执行结果件（含 `precision/precision_status`），非用例；仅作绑定证据引用 |
| `*.csv.bak` | 备份副本，不重复计入 |

## 3. 交付侧需处理的 ID 与格式冲突（详见 `../reports/ForeachSigmoid-st-revision-proposal.md` R-23～R-25）

- `03_..._blackbox_tse.csv`(200) 与 `03_..._blackbox_l1_tse.csv`(72) 共享 `foreach_sigmoid_bb_l1_0..71` 共 72 个用例 ID，但按内容签名比对交集为 0（同名不同用例）。
- `input_dtypes` 写法混用：L1(72)、L2 基线(160)、GEIR L2(160) 为扁平；L0(200) 与 L2-fix(160) 为嵌套。列表输入应统一为嵌套，GEIR L2 尚未跟修。
- 基线与 `_fix` 版本并存交付，缺少版本命名空间或权威声明。
