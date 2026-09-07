# 迭代三 联调验证报告（iter3-integration-report）

**状态**: ✅通过

**验证日期**: 2026-09-06（B 全量批跑 08:0x，A2 复核 08:38–08:52）

**运行环境**: NPU（Ascend950PR 真机 NPU 0，CANN cann-9.2.0，vendor 通道 custom_nn）

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT验证 | 通过 | 通过率: 100%（35/35 = infershape 25 + tiling 10，A2 独立重跑） |
| ST验证 | 通过 | 全量 657 例：**正常功能行 652/652 = 100% PASS**；4 例 L2 预期契约拒绝（#5/#6/#8 BINARY_MATCH_FAILURE、#7 INVALID_TILING，与 TEST.md §6.3 设计预期逐例吻合）；L2 #9 kernel 值正确（mare=0，TTK kernel 模式无 GE 图层 shape 契约检查的已知边界，见分析报告）；required case_id 缺口: 0（设计池 L0 46+L1 606+L2 9 与执行集双向差集空） |
| GEIR验证 | 通过 | 正式样例 examples/test_geir_lp_norm_reduce.cpp 静/动 10/10（A2 复核独立重跑 PASS=10 FAIL=0，动态腿 InferShape/InferDataType 显式断言全对，max_abs_err=0）；另 probe_geir_dyn 双腿 8/8 + 显式矩阵 16/16（iter2 证据归档） |
| 前序回归 | 通过 | 与 iter2 同 case 198 条 10 关键列逐例 **0 差异**（无回归）；跨迭代 5/198 例 mare ~1e-7 翻移为 TTK 输入 RNG 流漂移（ascendc-ttk-devops 踩坑 31 已知效应，非算子问题） |

## 关键指标

- UT 总用例数: 35, 通过: 35, 失败: 0
- ST 总用例数: 657（执行）, 正常行通过: 652/652, 预期契约拒绝: 4, 真失败: 0
- ST 通过率: 100%（正常功能行）；BINARY_MATCH 654/657（3 例拒绝即 BINARY_MATCH_FAILURE 预期）
- 覆盖：21 格 dtype×分支矩阵无空格（3 dtype × 7 分支）、22 边界族 0 FAIL、tiling key 50 个、group 两阶段 [1,2^24] PASS、无内存越界

## PLAN iterations[3] acceptance 对照

| 验收项 | 结果 |
|--------|------|
| GEIR 静/动态图样例（动态图看护 InferShape/InferDataType） | ✅ 10/10 静/动全 PASS |
| README（负 p / axes 含 shape=1 维精度差 caveat） | ✅ 4 项 caveat（负 p Power 精度差 / shape=1 维契约原文 / P0 bf16>256 尾数 / 空 Tensor±inf Option 2 报错域） |
| binary 交付（3 条 per-dtype x≡y） | ✅ op_host/config/ascend950/lp_norm_reduce_binary.json，与构建产物及 vendor 部署逐字节一致 |
| ST 全量（spec boundary + extreme + 正常 shape 全组合，容差按 spec） | ✅ 657 例全执行；容差逐行对账 0 不符；mare TOP1 1.09e-06（阈值的 1/112） |
| 全覆盖 UT 无回归 | ✅ 35/35 |
| 定向编译回归 | ✅ build.sh --ops=lp_norm_reduce exit 0，binary hash 无漂移 |

## 证据文件

- tests/reports/ttk_kernel_iter3_result.csv（657 例逐例）+ run.log（入库裁剪版）/run.raw.log（本地全量）
- tests/reports/iter3-st-development-report.md（B 轨道全量开发与执行报告）+ ttk_kernel_iter3_analysis.txt + ttk_kernel_iter3_crossrun_check.txt（无回归对账）
- tests/reports/ttk_geir_examples_iter3_run.log + examples/build_a2 A2 复核输出（10/10）
- tests/reports/iter3-examples-report.md（A1-Main 样例验证）
- tests/ut/test-report.json（35/35）

## 说明

- 全部执行走 vendor 通道（tmp/ttk_env_vendor.sh，同进程 source——跨工具调用环境不持久，EZ3003 坑已留档）。
- L2 #5/#6/#7/#8 为**设计内预期契约拒绝**（非法 dtype/越界 axes/rank9 等，错误码与 TEST.md §6.3 一一对应），L2 #9 为 TTK kernel 模式已知边界；均非算子缺陷。
- 单 case debug 未覆盖任何主证据；golden 与容差零改动。
