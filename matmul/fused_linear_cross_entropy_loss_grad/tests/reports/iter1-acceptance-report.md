# 迭代一验收报告 — fused_linear_cross_entropy_loss_grad（测试工程师独立验收）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b / arch35 / DAV_3510）
- **迭代**: 迭代一（POC 闭合与高性能模式骨架，PLAN.md `iterations[1]`）
- **验收人**: 测试工程师（独立验收，不采信开发自报，复核证据 + 容器抽查复跑）
- **验收时间**: 2026-11-21（抽查复跑于容器时钟 2026-11-20 19:58–20:01 UTC）
- **验收环境**: 容器 w30038782（docker `cann:9.0.1-950-ubuntu22.04-py3.12`），CANN 9.0.1 x86_64，NPU aic=32 / aiv=64

---

## 1. 验证摘要

| 验证项 | 方式 | 结果 | 与报告一致性 |
|-------|------|------|-------------|
| 验收标准 ut：核心路径 UT（tiling 计算 / 模板分发 / 空 tensor 短路） | 归档 4 份日志复核 + 容器独立复跑 2 组 | ✅ 通过（op_host 20/20、kernel CPU 仿真 5/5） | 一致 |
| 验收标准 st：P-1/P-2/P-3 POC 闭合 | POC_CONCLUSIONS.md 逐项复核 + NPU 复跑交叉佐证 | ✅ 闭合 | 一致 |
| 验收标准 st：高性能模式 fp16 × int64 L0 用例 | 归档日志复核 + 容器 NPU 独立全量复跑 | ✅ 通过（6/6，含 BT=0 / BT=13 边界） | 一致（误差指标逐位一致） |
| 执行清单 ↔ 用例来源（L0 CSV / 锚定 CSV）对账 | CSV 行级核对 + 测试程序注册核对 | ✅ 一致（1 条低severity备注，见 §5） | 一致 |
| 部署产物可信性（防陈旧产物） | 本地 ↔ 容器源码 md5 对账 + vendors 部署核查 | ✅ 14/14 关键文件一致；部署 arch35 源 5/5 MATCH；taskRation=1:2 | 一致 |

## 2. 关键指标

| 指标 | 数值 |
|------|------|
| ST 总用例数（迭代一 scope） | 6 |
| ST 通过数 | 6 |
| ST 失败数 | 0 |
| **ST 通过率** | **100%** |
| UT 总用例数（迭代一 scope） | 25（op_host 20 + kernel CPU 仿真 5） |
| UT 通过数 / 失败数 | 25 / 0（通过率 100%） |
| 抽查复跑覆盖 | UT 2 组（25/25）+ ST Real 全量 6 条（超出"至少 2 条"要求） |
| 确定性 | 验收复跑（第 6 轮）误差指标与归档 5 轮逐位一致 |

## 3. 验收标准逐项核对

### 3.1 UT 验收（PLAN.md `iterations[1].acceptance.ut`：核心路径 UT 通过）

| 验收点 | 承接用例（arch35） | 归档证据 | 验收复跑 |
|--------|-------------------|---------|---------|
| tiling 计算 | `high_perf_mainline_typical_success`、`high_perf_small_shape_shrink_grid` + legacy tiling 11 条 | `tests/ut/logs/iter1_ut_ophost_arch35_{local,container}.log`（20/20 ×2 环境） | ✅ 容器复跑 20/20（19:59 UTC） |
| 模板分发 | `tpl_key_encoding_all_8_combos`、`dtype_gate_bf16_and_int32_rejected`、`dispatch_stub_*` ×2 | 同上 | ✅ 同上 |
| 空 tensor 短路 | `bt0_short_circuit`、`h0_short_circuit`（host）+ `kernel_entry_bt0_zero_path`、`kernel_entry_h0_early_return`（kernel） | + `iter1_ut_opkernel_arch35_cpu_sim_{local,container}.log`（5/5 ×2 环境） | ✅ 容器复跑 5/5（20:01 UTC） |

复跑命令（与归档日志头一致）：`bash build.sh -u --ophost|--opkernel --ops=fused_linear_cross_entropy_loss_grad --soc=ascend950 -j8`，BUILD_EXIT=0。

### 3.2 ST 验收（PLAN.md `iterations[1].acceptance.st`：POC 闭合 + 高性能模式 fp16 × int64 L0 用例）

**POC 闭合**（`probe/POC_CONCLUSIONS.md` 逐项复核）：

| POC | 结论 | 独立佐证 |
|-----|------|---------|
| P-1 Matmul KFC 用法组合与编译 | 编译面 + 运行面闭合（P1-14 MIX AIV 分区阻塞已解除，根因=vendors 陈旧产物，issue_20261121 攻关闭合档案在位） | 验收复跑 6/6 正常用例依赖 AIV U 物化 + AIC 双 GEMM，BT=0 用例依赖 AIV Fill 清零——MIX 双分区实际执行且正确 |
| P-2 def 950 块 ExtendCfgInfo 装载链路 | 闭合（含 op_api 平台门控追加 ASCEND950 一行最小修改，已提请 DESIGN 评审） | vendors/custom_nn 部署在位、kernel json `taskRation": "1:2"`、tiling 分发 `weakResolved` 链路由复跑隐式验证 |
| P-3 GEMM→Vector→GEMM 段间同步编排 | 机制定稿 + 端到端闭合（4 用例 golden 3 轮全 PASS） | 验收复跑全量 6 用例 golden 对拍 PASS 即段间同步正确性的端到端证据 |

**L0 用例**（容器 NPU 独立全量复跑，`bash run.sh` Real 模式，2026-11-20 20:00 UTC）：

| # | case_id | 形态 | 验收复跑结果 | 与归档一致性 |
|---|---------|------|-------------|-------------|
| 1 | ITER1-HP-NORMAL-001（BT=8, V=512, H=512） | 正常 shape | PASS: 4096/4096 ratio=1.0000 max_abs=9.765625e-04；weightGrad 262144/262144 max_abs=6.103516e-05 | 逐位一致 |
| 2 | ITER1-HP-BT1-002（BT=1, V=512, H=4096） | BT=1 单 token 全越界 | PASS: 4096/4096 max_abs=2.441406e-04；weightGrad 2097152/2097152 max_abs=1.525879e-05 | 逐位一致 |
| 3 | SPC-BND-001-HP（BT=0, V=128, H=4） | 空 tensor | PASS（断言① numel==0 + 断言② [128,4] 全 0） | 一致 |
| 4 | SPC-BND-002-HP（BT=1, V=128, H=4） | 列广播退化 | PASS: 4/4 max_abs=7.629395e-06；weightGrad 512/512 | 逐位一致 |
| 5 | SPC-BND-003-HP（BT=8, V=128, H=4） | V=128 下界 | PASS: 32/32 max_abs=2.441406e-04 | 逐位一致 |
| 6 | SPC-BND-004-HP（BT=13, V=128, H=4） | 位图尾块 | PASS: 52/52 max_abs=2.441406e-04；weightGrad 512/512 | 逐位一致 |

- 抽查要求（"至少 2 条，含 BT=0 与 BT=13 边界"）已超出满足：全量 6 条复跑，BT=0（SPC-BND-001-HP）与 BT=13（SPC-BND-004-HP）均含。
- 容差口径未放宽：spec fp16 atol=rtol=2⁻⁹、ratio≥0.99、max_abs≤0.1；实测全部 ratio=1.0000、max_abs ≤ 9.77e-04。
- Golden 自测 T1~T7（复跑轮）：全部通过（失败 0 项）。

## 4. 部署与源码可信性核查（独立执行，不采信报告自述）

| 核查项 | 方法 | 结果 |
|--------|------|------|
| 本地（flceg-a5-redev @804a523c3）↔ 容器源码 | md5 对账 14 个关键文件（测试工程 4 + op_kernel/arch35 5 + op_host/op_api 5） | 14/14 全一致 |
| 容器源码 ↔ vendors 已部署产物 | vendors `custom_nn_impl/ascendc/.../arch35` 5 个 kernel 源文件 md5 | 5/5 MATCH（部署产物由当前源码构建，非陈旧产物） |
| kernel 二进制形态 | 部署 kernel json | `taskRation": "1:2"`（MIX_AIC 双分区 mix_aic+mix_aiv，issue 闭合后正确形态） |
| 运行时环境 | run.sh Real 模式 | vendor `set_env.bash` 自动 source，EXIT=0 |

## 5. 执行清单与用例来源对账

- EXECUTION_LIST.md 6 条用例 ↔ 测试程序 `GetIteration1Cases()` 注册：一一对应（case_id、来源标注、参数逐项一致）。
- 来源行核对：L0_001（BT=8/V=512/H=512/maskBytes=2/grad 恒 1/掩码全 0）与 L0_004（BT=1/V=512/H=4096/maskBytes=1/grad 恒 -1/掩码全 255）参数与 CSV 行一致；SPC-BND-001~004（BT=0/1/8/13、V=128、H=4、check_kind）与 spec 锚定 CSV 行一致。
- 变体约定合规：SPC-BND 为 `mode=both` 行，迭代一仅执行 `-HP` 变体、`-MS` 留待迭代二（TEST.md §10 both 行约定，EXECUTION_LIST §2 已明示）；SPC-BND-003 dtype 子集变体（CSV 锚定 bf16、迭代一执行 fp16）已明示。
- TTK 冲突处理合规：L0_001 maskedTarget 值域 (-1,1) 与 [0,V) 冲突按 D-3 构造，flavor（grad 恒 1/掩码全 0；L0_004 grad 恒 -1/掩码全 255）保留。

**对账备注（LOW，不影响本迭代验收）**：L0_004 按 TEST.md §10 约定为省显存形态行（9 tensor，softmax 省略）；ITER1-HP-BT1-002 以 highPerf 模式复用其 shape/dtype/flavor（softmax 由测试按 D 规则构造）。迭代一仅实现 highPerf，属合理适配且 EXECUTION_LIST 已标注来源；但 L0_004 原锚定形态（memSave）未列入 EXECUTION_LIST §4 迭代二待办（其中仅列 SPC-BND -MS 变体与 L1 CSV）。**建议**：迭代二补记 L0_004 -MS 变体执行项，或在 §2 补一段"TTK 行模式适配"口径说明，避免溯源歧义。

## 6. 结论

迭代一交付满足 PLAN.md `iterations[1].acceptance` 全部标准：

- **ut**: 核心路径 UT（tiling 计算、模板分发、空 tensor 短路）25/25 通过（双环境归档 + 验收独立复跑双确认）；
- **st**: P-1/P-2/P-3 POC 闭合（结论文档 + issue 档案 + NPU 复跑交叉佐证）+ 高性能模式 fp16 × int64 L0 用例 6/6 通过（含 BT=0 空 tensor、BT=1、V=128 下界、BT=13 位图尾块全边界形态，误差指标与开发归档日志逐位一致）。

抽查复跑无任何与报告不符项；无阻塞问题。**迭代一验收通过。**

## 7. 证据索引

| 证据 | 位置 |
|------|------|
| 开发汇合验证报告 | `tests/reports/iter1-integration-report.md` |
| ST Real NPU 归档日志（2 轮） | `tests/st/logs/iter1_st_real_npu.log` |
| **ST Real NPU 验收复跑日志（本次，全量 6 用例）** | `tests/st/logs/iter1_st_real_npu_acceptance_rerun.log` |
| UT 归档日志（4 份） | `tests/ut/logs/iter1_ut_ophost_arch35_{local,container}.log`、`iter1_ut_opkernel_arch35_cpu_sim_{local,container}.log` |
| **UT 验收复跑日志（本次，2 组）** | `tests/ut/logs/iter1_ut_ophost_arch35_acceptance_rerun.log`、`iter1_ut_opkernel_arch35_cpu_sim_acceptance_rerun.log` |
| POC 结论 | `probe/POC_CONCLUSIONS.md` |
| MIX AIV 分区问题闭合档案 | `issues/issue_20261121_mix_aiv_partition_not_executing_1.md` |
| 用例注册与来源 | `tests/st/EXECUTION_LIST.md` |
