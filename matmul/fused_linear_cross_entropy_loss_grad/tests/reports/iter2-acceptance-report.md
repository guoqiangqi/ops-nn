# 迭代二验收报告 — fused_linear_cross_entropy_loss_grad（测试工程师独立验收）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b / arch35 / DAV_3510）
- **迭代**: 迭代二（省显存模式整合与全 TilingKey 覆盖，PLAN.md `iterations[2]`）
- **验收人**: 测试工程师（独立验收，不采信开发自报：复核归档证据 + 容器抽查复跑 + 用例来源对账）
- **验收时间**: 2026-11-21（抽查复跑于容器时钟 2026-11-21 00:41–00:43 UTC）
- **验收环境**: 容器 w30038782（docker `cann:9.0.1-950-ubuntu22.04-py3.12`），CANN 9.0.1 x86_64，NPU /dev/davinci0（aic=32 / aiv=64，汇合报告环境指纹）
- **代码基线**: flceg-a5-redev 分支 20d932ef9（e222a50bf 迭代二代码 + 汇合验证报告提交），本地↔容器源码 md5 对账一致（见 §5）

---

## 1. 验证摘要

| 验证项 | 方式 | 结果 | 与汇合报告一致性 |
|-------|------|------|-----------------|
| 验收标准 ut：Tiling 分支 UT 覆盖达标（8/8 TilingKey） | 归档 4 份 Wave2 日志复核 + 8/8 TilingKey 覆盖链核算 + 容器独立复跑 op_host 组 | ✅ 通过（op_host 21/21 ×2 环境、op_kernel CPU 仿真 12/12 ×2 环境；KEY=0~7 全覆盖） | 一致 |
| 验收标准 st：省显存与高性能模式多 shape 用例通过 | 归档 3 轮 NPU 日志复核 + 容器独立全量复跑（第 4 轮） | ✅ 通过（MS 7/7 + HP 回归 6/6，含 BT=0/1/13、V=128、H=4096 全形态） | 一致（判定行指纹逐位一致） |
| 验收标准 st：4 组 dtype 组合全部通过 | SPC-DTYPE-001~008 逐格核对 + 复跑 | ✅ 通过（{fp16,bf16}×{int64,int32}×{HP,MS} 8/8 逐格直通） | 一致 |
| （附加）两模式数学等价 | SPC-ADD-003 复核 + 复跑 | ✅ 通过（6/6 项：HP/MS vs golden + HP↔MS 交叉互拍） | 一致 |
| 确定性 | 三轮归档日志判定行 diff + 验收复跑第 4 轮 | ✅ 4 轮判定行指纹逐位一致（`be426241`，独立复现） | 一致 |
| 执行清单 ↔ 用例来源（L0 CSV / 锚定 CSV / TEST.md 迭代二 scope）对账 | CSV 行级核对 + 测试程序 21 条注册核对 | ✅ 一致（1 条 LOW 文档问题，验收中已修正，见 §6） | 一致 |
| 部署产物可信性（防陈旧产物） | 源码 md5 对账 + vendors 部署形态独立核查 | ✅ 6/6 关键文件一致；8 组 kernel 二进制 tilingKey 0~7 全注册、taskRation=1:2 | 一致 |

## 2. 关键指标

| 指标 | 数值 |
|------|------|
| ST 总用例数（迭代 1 回归 6 + 迭代 2 新增 15） | 21 |
| ST 通过数 / 失败数 | 21 / 0 |
| **ST 通过率** | **100%（21/21）** |
| UT 总用例数（迭代二 Wave2 scope） | 33（op_host 21 + op_kernel CPU 仿真 12） |
| UT 通过数 / 失败数（双环境） | 33 / 0（通过率 100%） |
| 8/8 TilingKey 覆盖 | UT KEY=0~7 全部实例化运行（12 测试）+ 部署 8 组 kernel 二进制（tilingKey 0~7）双重印证 |
| 抽查复跑覆盖 | ST Real 全量 21 条 + UT op_host 组 21 条（超出"UT 一组"要求，双通道：build.sh 自动运行 + 直跑二进制） |
| 确定性 | 验收复跑（第 4 轮）判定行指纹 `be426241` 与归档 3 轮逐位一致 |
| 精度余量 | 全部用例 ratio=1.0000（门限 0.99）；fp16 max_abs ≤ 9.77e-04（门限 0.1，余量 >100×）；bf16 max_abs = 3.91e-03（门限 1.0，余量 >250×） |
| Golden 自测 | T1~T7 全通过（复跑轮，失败 0 项） |

## 3. 验收标准逐项核对

### 3.1 UT 验收（PLAN.md `iterations[2].acceptance.ut`：Tiling 分支 UT 覆盖达标，8/8 TilingKey）

**归档证据复核**（`tests/ut/logs/` Wave2 4 份，双环境 = 容器 w30038782 + 本地）：

| 日志 | 结果 | 关键覆盖 |
|------|------|---------|
| `iter2_wave2_ut_ophost_arch35_container.log` | 21/21 PASSED | `tpl_key_encoding_all_8_combos`（KEY 编码 8 组合）+ `dtype_matrix_all_combos_success`（dtype 矩阵）+ mem_save/bt0/h0 分支 + dispatch_stub×2 |
| `iter2_wave2_ut_ophost_arch35_local.log` | 21/21 PASSED | 同上（双环境一致） |
| `iter2_wave2_ut_opkernel_arch35_cpu_sim_container.log` | 12/12 PASSED | KEY=0/4（FlcegArch35KernelCpuSim 高性能/省显存全链 golden）+ KEY=1/5（Int32 套件）+ KEY=2/6（Bf16 套件）+ KEY=3/7（Bf16Int32 套件）= **8/8 TilingKey 全实例化编译+运行** |
| `iter2_wave2_ut_opkernel_arch35_cpu_sim_local.log` | 12/12 PASSED | 同上（双环境一致） |

**8/8 TilingKey 覆盖链三重印证**：
1. 源码：`op_kernel/arch35/flceg_tiling_key.h` `FLCEG_TPL_ALL_KEY_SEL()` 恰好 8 个 `FLCEG_TPL_COMBO_SEL`（KEY = mode×4 + inDtype×2 + idxDtype，升序 0~7）；
2. UT：op_kernel CPU 仿真 12 测试覆盖 KEY=0~7 全部运行 golden 对拍（测试名显式标注 key1~key7 + full_highperf/full_memsave 主线）；
3. 部署产物：vendors 8 组 kernel 二进制（.o+.json ×8），json 内 tilingKey 0~7 全注册（见 §5）。

**验收复跑**（容器，2026-11-21 00:43 UTC）：`bash build.sh -u --ophost --ops=fused_linear_cross_entropy_loss_grad --soc=ascend950 -j8` → **21/21 PASSED**（BUILD_EXIT=0）；直跑 `build/tests/ut/op_host/nn_op_host_ut` 复核 → 21/21 PASSED，**21 条用例名与归档 Wave2 日志完全一致**（diff 为空）。证据：`tests/ut/logs/iter2_wave2_ut_ophost_arch35_acceptance_rerun.log`。

### 3.2 ST 验收（PLAN.md `iterations[2].acceptance.st`：省显存模式与高性能模式多 shape 用例通过，4 组 dtype 组合全部通过）

**归档证据复核**（汇合报告 + 3 轮 NPU 日志）：
- `tests/reports/iter2-integration-report.md`：21/21 PASS，3 轮全量复验逐位一致；
- `iter2_st_real_npu.log`（run.sh 通道）+ `_r2`/`_r3`（二进制直跑通道）：每轮 77 条 `[PASS]` 判定、0 `[FAIL]`、汇总"总计 21, 通过 21, 失败 0"；
- 三轮判定行 diff 逐位一致，`[PASS]/[FAIL]` 指纹 md5 = `be426241`（**独立复现**：grep 口径 `\[PASS\]|\[FAIL\]` 逐字节吻合）。

**验收复跑（第 4 轮，容器 NPU 独立全量）**：`docker exec w30038782` 内 `bash run.sh`（Real 模式，复用汇合验证部署产物）→ **21/21 PASS，RUN_EXIT=0**；21 条 case_id 各执行一次；判定行指纹 `be426241` 与归档 3 轮**逐位一致**（4 轮确定性）；Golden 自测 T1~T7 全通过。证据：`tests/st/logs/iter2_st_real_npu_acceptance_rerun.log`。

**验收要求对账**（与汇合报告 §PLAN 对账结论一致，逐项独立复核通过）：

| 验收要求 | 承接用例 | 复跑结果 |
|---------|---------|---------|
| 省显存模式多 shape | ITER2-MS-NORMAL-001（BT=8,V=512,H=512）、ITER2-MS-BT1-004（BT=1,V=512,H=4096 原生 9-tensor 形态）、SPC-BND-001~004-MS（BT=0/1/8/13 × V=128/H=4 边界，含 SPC-BND-003-MS bf16 锚定变体） | ✅ 7/7 |
| 高性能模式多 shape（迭代一回归） | ITER1-HP-NORMAL-001、ITER1-HP-BT1-002、SPC-BND-001~004-HP | ✅ 6/6 |
| 4 组 dtype 组合（dtype_policy.supported_combinations 逐格） | SPC-DTYPE-001~008：{fp16,bf16}×{int64,int32}×{highPerf,memSave} | ✅ 8/8 |
| （附加）两模式数学等价 | SPC-ADD-003（一致链 D-1，HP/MS vs golden + 交叉互拍 6 项） | ✅ 6/6 |

容差口径未放宽（spec.yaml `numerical_tolerance.per_dtype`）：fp16 atol=rtol=2⁻⁹、ratio≥0.99、max_abs≤0.1；bf16 atol=rtol=2⁻⁶、ratio≥0.99、max_abs≤1.0。实测全部 ratio=1.0000，fp16 max_abs ≤ 9.77e-04、bf16 max_abs ≤ 3.91e-03。

## 4. 用例来源对账（21 条 ↔ L0 CSV / 锚定 CSV / TEST.md 迭代二 scope）

- **注册对账**：测试程序硬编码注册 21 条用例（grep 计数=21），case_id 集合与 EXECUTION_LIST.md §1/§2、R4 复跑日志 `[Real]` 行逐一对应（21 条各执行一次，无遗漏无多余）。
- **L0 TTK CSV**（`aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv`，8 行）：
  - `L0_001`（10-tensor 高性能形态：grad[8]/input[8,512]/weight[512,512]/softmax[8,512]f32）→ `ITER1-HP-NORMAL-001` + `ITER2-MS-NORMAL-001`（-MS 变体，softmax 置 nullptr，D-1 一致链适配，EXECUTION_LIST §3 口径明示）；
  - `L0_004`（9-tensor 省显存原生形态：softmax 省略，7 输入+2 输出）→ `ITER2-MS-BT1-004`（原生锚定形态，承接迭代一验收 LOW 建议）+ `ITER1-HP-BT1-002`（迭代一 HP 半边适配）；flavor（grad 恒 -1/掩码全 255 全越界）与 CSV input_data_ranges 一致。
- **spec 锚定 CSV**：
  - `spec_boundary_cases.csv`：SPC-BND-001~004（`mode=both`）两模式各执行 1 次，-HP（迭代一）/-MS（迭代二）变体全部闭合；SPC-BND-003-MS 采用 CSV 锚定 dtype bf16+int64（同时闭合迭代一 bf16 锚定子集遗留）；check_kind（returns_empty_with_zero_wgrad / matches_oracle / bitmap_mixed_padding）逐行一致；
  - `spec_supplement_cases.csv`：SPC-DTYPE-001~008（dtype 矩阵逐格，MS 行 softmax 省略=nullptr 编码约定一致）+ SPC-ADD-003（mode_equivalence）逐行一致。
- **TEST.md 迭代二 scope**（PLAN.md `iterations[2].wave1.b`：省显存模式全链 + 4 组 dtype 组合 + BT=13 位图尾块 + V=128 下界 + 两模式数学等价性）：15 条迭代二新增用例逐项承接（省显存全链 6 条含 BT=0/1/13/V=128/正常/H=4096、dtype 组合 8 条、等价性 1 条），无缺口。
- **seed 约定**：迭代二种子段 200001~200006/200101~200108/200201 与迭代一（100001~100006）不重叠，固定种子保证可复现（4 轮逐位一致已实证）。

## 5. 部署与源码可信性核查（独立执行，不采信报告自述）

| 核查项 | 方法 | 结果 |
|--------|------|------|
| 本地（flceg-a5-redev @20d932ef9）↔ 容器源码 | md5 对账 6 个关键文件（ST cpp + op_host/arch35 tiling ×2 + op_kernel/arch35 ×2 + UT 用例） | 6/6 全一致（ST cpp `3bade0b9…` 与 EXECUTION_LIST 记录吻合） |
| vendors 部署形态 | `vendors/custom_nn/`（op_api/op_impl/op_proto）+ kernel 二进制清单 | 8 组 `FusedLinearCrossEntropyLossGrad_*_high_performance`（.o+.json ×8），json 内 tilingKey 0~7 全注册 |
| MIX 双分区形态 | 8 个 kernel json 逐一检查 | 全部 `taskRation": "1:2"`（mix_aic+mix_aiv，issue_20261121 闭合后正确形态） |
| NPU 设备 | 容器内 /dev/davinci0 + Real 全量执行 | 21/21 真实执行成功（注：容器内 npu-smi 为空挂载目录不可用，环境怪癖非阻塞，NPU 可用性由真实算子执行证明） |
| 运行时环境 | run.sh Real 模式（docker exec 通道） | vendor `set_env.bash` 自动 source，RUN_EXIT=0；宿主机直跑因无 CANN toolkit 失败属预期（复跑必须走容器内通道，已按此执行） |

## 6. 发现的问题与处置

| # | 级别 | 问题 | 处置 |
|---|------|------|------|
| 1 | LOW（文档，已修正） | EXECUTION_LIST.md §2 表格 15 条迭代二用例"NPU 执行"列在汇合验证通过后仍遗留"待汇合验证"（汇合提交 20d932ef9 仅更新了 §6 证据索引行），与已验证事实不一致 | 验收中已修正：15 行更新为 ✅ PASS（含关键指标）+ 章节标题/对账行同步更新 + §6 追加验收复跑证据行。纯状态簿记修正，无事实变更 |
| 2 | INFO（环境备注） | 容器内 npu-smi 为空挂载目录（`/usr/local/bin/npu-smi` → 空目录），无法在容器内采集设备指纹 | 不影响验收：NPU 真实可用性由 21/21 Real 执行（aclnn 两段式 + golden 对拍）证明；设备指纹沿用汇合报告（Ascend950PR_958b，aic=32/aiv=64） |
| 3 | INFO（正面确认） | 汇合报告声称的三轮日志指纹 md5 `be426241` | 独立复现成功（`grep -aE '\[PASS\]|\[FAIL\]'` 口径逐字节吻合），且第 4 轮验收复跑指纹相同——确定性结论可信 |

## 7. 结论

迭代二交付满足 PLAN.md `iterations[2].acceptance` 全部标准：

- **ut**: Tiling 分支 UT 覆盖达标——8/8 TilingKey 三重印证（源码 8 组 `FLCEG_TPL_COMBO_SEL` 实例化、UT KEY=0~7 全运行 golden 对拍、部署 8 组 kernel 二进制全注册），Wave2 UT 33/33 通过（op_host 21 + op_kernel 12，双环境），验收独立复跑 op_host 组 21/21 与归档完全一致；
- **st**: 省显存模式多 shape 用例（7/7，含 BT=0 空 tensor、BT=1、BT=13 位图尾块、V=128 下界、H=4096、bf16 锚定变体）与高性能模式多 shape 用例（6/6 迭代一回归）全部通过；4 组 dtype 组合（{fp16,bf16}×{int64,int32}，两模式逐格）8/8 全部通过；附加两模式数学等价 6/6 通过。**ST 通过率 100%（21/21）**，容差未放宽且余量 >100×。

抽查复跑（ST Real 全量 21 条 + UT op_host 组 21 条）与汇合报告**逐位一致**（判定行指纹 `be426241` 4 轮一致，确定性成立）；用例来源 21 条与 L0 CSV/锚定 CSV/TEST.md 迭代二 scope 完全对账；部署产物与源码可信性独立核查通过。除 1 条 LOW 文档问题（验收中已修正）外无任何不符项。**迭代二验收通过。**

## 8. 证据索引

| 证据 | 位置 |
|------|------|
| 开发汇合验证报告（验收输入） | `tests/reports/iter2-integration-report.md` |
| ST Real NPU 归档日志（3 轮） | `tests/st/logs/iter2_st_real_npu.log`、`iter2_st_real_npu_r2.log`、`iter2_st_real_npu_r3.log` |
| **ST Real NPU 验收复跑日志（本次，全量 21 用例，第 4 轮）** | `tests/st/logs/iter2_st_real_npu_acceptance_rerun.log` |
| UT Wave2 归档日志（4 份，双环境） | `tests/ut/logs/iter2_wave2_ut_ophost_arch35_{container,local}.log`、`iter2_wave2_ut_opkernel_arch35_cpu_sim_{container,local}.log` |
| **UT 验收复跑日志（本次，op_host 组）** | `tests/ut/logs/iter2_wave2_ut_ophost_arch35_acceptance_rerun.log` |
| 用例注册与来源（含本次 §2 状态修正） | `tests/st/EXECUTION_LIST.md` |
| 用例来源 CSV | `tests/st/testcases/aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv`、`fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv`、`fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv` |
| TilingKey 声明（8 组合源码） | `op_kernel/arch35/flceg_tiling_key.h` |
| 迭代一验收基线（对照） | `tests/reports/iter1-acceptance-report.md` |
