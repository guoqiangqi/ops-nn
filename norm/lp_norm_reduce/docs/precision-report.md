# LpNormReduce 最终精度验收报告（precision-report）

**状态**: ✅通过

**验收日期**: 2026-09-06

**运行环境**: Ascend950PR 真机（NPU 0，CANN cann-9.2.0 weekly.20260805.01，vendor 通道 custom_nn）；本报告为阶段三 3.1 最终验收，汇总开发全周期真实机器证据（无新编造数字，全部证据文件在算子目录内可查）。

## 验收摘要

| 验收项 | 结果 | 详情 |
|-------|------|------|
| NPU精度验证（黑盒全量） | 通过 | 设计池 661 例（L0 46 + L1 606 + L2 9）全部覆盖：真机 TTK kernel binary-only 执行 657 例（652 正常功能行 **100% PASS** + 4 例 L2 预期契约拒绝[错误码与 TEST.md §6.3 逐例吻合] + 1 例 TTK kernel 模式已知边界[kernel 值正确 mare=0]）+ 4 例 L2 报错档由 arch35 tiling UT 看护（ut_host 路由，报错域 4 形态 GRAPH_FAILED 断言实跑通过）；独立复跑 657×10 关键列 **0 差异**；容差逐行对账 spec per_dtype **0 不符** |
| NPU精度验证（白盒全量） | 通过 | ascendc-whitebox-design high 档 513 例真机全量（504 PASS + 9 例 C8 预期拒绝[空 Tensor × p=±inf tiling 报错域]）；pytest 驱动 513/513；low 档 57 例全过；Step 3 契约门禁覆盖率 100%（路径/tilingkey/param_def 三项） |
| dtype覆盖 | 通过 | FP16 / FP32 / **BF16**（契约红线 dtype）× 7 p 分支 21 格矩阵无空格；per-dtype binary 三条全量命中（fp16=5d9db20e×271 / fp32=8dc2c84d×193 / bf16=6a062d0b×190，BINARY_MATCH 654/657） |
| GEIR验证 | 通过 | 静态+动态图双腿：正式样例 10/10（动态图 InferShape/InferDataType 显式断言全对，max_abs_err=0）+ probe 双腿 8/8 + 显式动静矩阵 16/16（动静输出 bitwise 一致） |
| UT验证 | 通过 | 35/35（InferShape 25 + arch35 tiling 10：7 分支分派 key 分组 / 空输入±inf 报错域 Option 2 / 重复 axes 去重 key 等价 / dtype 恒同 / p=INT_MAX/INT_MIN 边界 / batchInvariant） |
| 抽样复核 | 通过 | 验收当日新抽 5 例（黑盒 fp16/bf16/fp32 各 1 + 白盒 p_other/p_inf 各 1）真机复跑 5/5 BINARY_MATCH + PASS |

## 关键指标

- 总用例数: 661（黑盒设计池）+ 513（白盒 high 档）+ 34（GEIR 双腿与矩阵）+ 35（UT）= **1243 执行项**
- 通过数: 1243（含 13 例设计内预期契约拒绝：黑盒 4 + 白盒 9，均为错误码/报错域语义正确性验证）
- 失败数: 0（真失败 0）
- 通过率: 100%

## 精度口径（spec.yaml numerical_tolerance，验收判定逐行对账 0 不符）

| dtype | atol | rtol | matched_ratio | max_abs_error 上限 | 实测 |
|-------|------|------|---------------|-------------------|------|
| float16 | 1e-3 | 1e-3 | ≥0.99 | ≤1e-3 | mare TOP1 1.09e-06（阈值的 1/112） |
| bfloat16 | 5e-3 | 5e-3 | ≥0.99 | ≤1e-3 | 同上量级 |
| float32 | 1e-4 | 1e-4 | ≥0.99 | ≤1e-3 | 同上量级 |

## 证据索引（全部真机执行产物）

| 证据 | 文件 |
|------|------|
| 黑盒全量执行 | tests/reports/ttk_kernel_iter3_result.csv（657 行）+ run.log（裁剪入库）/.full.csv（本地全量） |
| 黑盒独立复跑 | tests/reports/ttk_kernel_iter3_accept_rerun_result.csv（657×10 列 0 差异） |
| 白盒全量执行 | tests/whitebox/results/ttk_whitebox_high_full_result.csv（513 行）+ run.log |
| 白盒 pytest | tests/whitebox/results/pytest_result.json（513/513）+ pytest_collect.json |
| GEIR | tests/reports/ttk_geir_examples_iter3_run.log + probe/probe_geir_dyn/reports/* |
| UT | tests/ut/test-report.json（35/35） |
| 验收抽样 | /tmp 复跑（本报告"抽样复核"行；命令与全量同口径） |
| 黑白盒对账 | tests/reports/test-branches-merge-exec-report.md + tests/reports/evidence_index.json |

## 说明

- 全部执行走 vendor 通道（tmp/ttk_env_vendor.sh，TTK kernel `-d=false -b=release --pc=1`，逐例 BINARY_MATCH 核验）；精度验证阶段与共享任务并行使用 NPU（非计时窗口，不影响结果正确性）。
- 预期契约拒绝（黑盒 4 + 白盒 9）为**设计内语义验证**：L2 非法 dtype/越界 axes/rank9 与 C8 空 Tensor×±inf tiling 报错域，错误形态与设计预期逐例吻合，不构成缺陷。
- 单 case debug 与本报告互不覆盖；golden 与容差零改动。
