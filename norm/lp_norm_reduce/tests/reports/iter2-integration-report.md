# 迭代二 联调验证报告（iter2-integration-report）

**状态**: ✅通过

**验证日期**: 2026-09-06 07:20–07:31（TTK 批跑 11 分钟）+ UT 回归

**运行环境**: NPU（Ascend950PR 真机 NPU 0，CANN cann-9.2.0）；TTK 通道：**vendor（custom_nn）**，
`build_deploy.sh --pkg` 正规部署（probe_geir_dyn 确立的 GEIR/ST 正式通路，环境 `tmp/ttk_env_vendor.sh`）

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT验证 | 通过 | 通过率: 100%（35/35 = infershape 25 + arch35 tiling 10，ctest 独立重跑） |
| ST验证 | 通过 | 通过率: 100%（198/198，TTK kernel binary-only 真机 × golden 插件），required case_id 缺口: 0 |
| 前序回归 | 通过 | 迭代一 9 条冒烟全部包含于本次 198 条中（同 case_id 重跑 PASS） |

## 关键指标

- UT 总用例数: 35, 通过: 35, 失败: 0
- ST 总用例数: 198, 通过: 198, 失败: 0
- ST 通过率: 100%

## 覆盖明细（PLAN iterations[2] acceptance 对照）

| 验收项 | 结果 |
|--------|------|
| 全 7 分支 × 3 dtype 多 shape（acceptance.ut/st） | ✅ P0=21/P1=22/P2(含默认)=45/P3=22/P_INF=26/P_NINF=20/P_OTHER=42（含负 p -1 与正整数 4）；fp16=74/fp32=59/bf16=65 |
| 3 条 per-dtype binary 全部真实命中 | ✅ BINARY_MATCH 198/198（fp16=5d9db20e…×74、fp32=8dc2c84d…×59、bf16=6a062d0b…×65，hash 与 A1-Main 构建产物一致） |
| tiling key 多样性 | ✅ 18 个不同 tiling key（TemplateNum × AR/ARA/Empty 等 pattern 组合） |
| 空 Tensor 形态 | ✅ b3 [0,4]全轴 sum→0、b6 [2,0,3] 归约维空→0、b8 [0,4]×[-1]→空输出（Option 2 决议口径）均 PASS；b4/b5/b7 报错域 4 条按 TEST.md §12.4② 以 is_enabled=false 留档（TTK kernel 模式不支持报错断言，由 arch35 tiling UT 看护：报错域 4 形态 GRAPH_FAILED 断言 PASS） |
| 重复 axes / 负轴 / keepdim 两态 / 0 维 | ✅（L1 锚定行全 PASS；GEIR 动态图维度另由 probe_geir_dyn 8+16 项看护全过） |

## UT 回归明细

- `test_lp_norm_reduce_infershape`：25/25 PASSED
- `test_lp_norm_reduce_tiling_arch35`：10/10 PASSED（含 7 分支分派 key 分组、空输入±inf 报错域 Option 2、重复 axes 去重 key 等价、dtype 恒同、p=INT_MAX/INT_MIN 边界、batchInvariant）
- 机器证据：tests/ut/test-report.json（status=passed，35/35）

## 证据文件

- tests/reports/ttk_kernel_iter2_result.csv（198 行逐例结果）
- tests/reports/ttk_kernel_iter2_run.log（TTK 完整运行日志，Total 198 / PASS 198 / FAIL 0）
- tests/ut/test-report.json + tests/reports/ut_tiling_iter2.log（UT）
- probe/probe_geir_dyn/RESULT.md（同日完成的迭代二穿刺5：GEIR 双腿 8/8 + 显式矩阵 16/16）

## 说明

- 汇合执行环境从 iter1 的 custom 通道 staging 切换为 **vendor 正规部署**（probe_geir_dyn 首轮发现 custom 通道
  不通 GE 图编译，`compile info not contain [_pattern]`）；kernel binary 验收口径不变（-d=false -b=release，
  逐例 BINARY_MATCH 核验），binary hash 与 iter1 完全一致（源码未变）。
- 单 case debug 与本报告互不覆盖；主证据为本报告所列 198/198 机器结果。
