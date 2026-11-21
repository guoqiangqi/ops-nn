# 迭代二汇合验证报告 — fused_linear_cross_entropy_loss_grad（ST NPU 精度验证）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b / arch35 / DAV_3510）
- **迭代**: 迭代二主线（省显存模式全链 + 8 TilingKey 全实例化）
- **环境**: 容器 w30038782（docker `cann:9.0.1-950-ubuntu22.04-py3.12`），CANN 9.0.1 x86_64，NPU aic=32 / aiv=64
- **执行时间**: 2026-11-21（容器时区 2026-11-21 00:28–00:31 UTC，共 3 轮全量复验）
- **验证方式**: tests/st Real 模式 —— NPU 上 aclnn 两段式真实执行（GetWorkspaceSize → workspace 分配 → Run → Sync → 回读）+ CPU FP64 golden 对拍
- **代码基线**: flceg-a5-redev 分支 e222a50bf（迭代二 Wave2 后 HEAD），容器源码与本地 md5 全一致

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证（op_host） | 通过 | 通过率 100%（21/21，双环境，迭代二既有记录 `tests/ut/logs/`） |
| UT 验证（op_kernel CPU 仿真） | 通过 | 通过率 100%（12/12，8/8 TilingKey 全覆盖，双环境，迭代二既有记录） |
| ST 验证（NPU Real 模式） | 通过 | 通过率 100%（21/21，本轮汇合验证，3 轮全量复验结果逐轮逐位一致） |
| 前序回归 | 通过 | 迭代一 6 用例（ITER1-HP×2 + SPC-BND-001~004-HP）本轮全部复跑通过，误差指标与迭代一汇合验收记录一致 |

## 关键指标

- UT 总用例数: 33（op_host 21 + op_kernel 12），通过: 33，失败: 0
- **ST 总用例数: 21，通过: 21，失败: 0，ST 通过率: 100%**
- **确定性**: 3 轮全量执行（1 轮 run.sh 通道 + 2 轮二进制直跑通道）全部 `[PASS]` 判定与误差指标输出逐位一致（三轮日志 grep 指纹 md5 相同：`be426241…`）

## PLAN.md 迭代二验收对账（iterations[2].acceptance.st）

> 验收原文: "省显存模式与高性能模式多 shape 用例通过，4 组 dtype 组合全部通过"

| 验收要求 | 覆盖用例 | 结果 |
|---------|---------|------|
| 省显存模式多 shape 用例通过 | ITER2-MS-NORMAL-001（BT=8,V=512,H=512）、ITER2-MS-BT1-004（BT=1,V=512,H=4096 原生 9-tensor 形态）、SPC-BND-001~004-MS（BT=0/1/8/13 × V=128/H=4 边界） | ✅ 7/7 通过（含 SPC-BND-003-MS bf16 变体） |
| 高性能模式多 shape 用例通过 | ITER1-HP-NORMAL-001、ITER1-HP-BT1-002、SPC-BND-001~004-HP（迭代一 6 用例全回归） | ✅ 6/6 通过 |
| 4 组 dtype 组合全部通过 | SPC-DTYPE-001~008：{fp16,bf16}×{int64,int32} 4 组合 × {highPerf,memSave} 2 模式逐格直通 | ✅ 8/8 通过 |
| （附加）两模式数学等价 | SPC-ADD-003：一致链 D-1 同批数据，HP/MS 各自 vs golden + 交叉互拍 6 项 | ✅ 6/6 项通过 |

**对账结论**: 验收标准 4 项要求全部满足，ST 通过率 100%。

## ST 用例明细（NPU 真实执行 + golden 对拍，21 条）

容差口径: fp16 混合容差 atol=rtol=2⁻⁹≈1.95e-3、max_abs≤0.1；bf16 混合容差 atol=rtol=2⁻⁶≈1.56e-2、max_abs≤1.0；matched_ratio 门限 ≥0.99。

| # | case_id | 模式/dtype/shape | inputGradOut | weightGradOut |
|---|---------|------------------|--------------|---------------|
| 1 | ITER1-HP-NORMAL-001 | HP / fp16+int64 / BT=8,V=512,H=512 | PASS: 4096/4096, ratio=1.0000, max_abs=9.77e-04 | PASS: 262144/262144, ratio=1.0000, max_abs=6.10e-05 |
| 2 | ITER1-HP-BT1-002 | HP / fp16+int64 / BT=1,V=512,H=4096 | PASS: 4096/4096, ratio=1.0000, max_abs=2.44e-04 | PASS: 2097152/2097152, ratio=1.0000, max_abs=1.53e-05 |
| 3 | SPC-BND-001-HP | HP / fp16+int64 / BT=0 空 tensor | PASS（断言① numel==0） | PASS（断言② [128,4] 逐元素全 0） |
| 4 | SPC-BND-002-HP | HP / fp16+int64 / BT=1,V=128,H=4 | PASS: 4/4, ratio=1.0000, max_abs=7.63e-06 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 5 | SPC-BND-003-HP | HP / fp16+int64 / BT=8,V=128,H=4 | PASS: 32/32, ratio=1.0000, max_abs=2.44e-04 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 6 | SPC-BND-004-HP | HP / fp16+int64 / BT=13 位图尾块 | PASS: 52/52, ratio=1.0000, max_abs=2.44e-04 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 7 | ITER2-MS-NORMAL-001 | MS / fp16+int64 / BT=8,V=512,H=512 | PASS: 4096/4096, ratio=1.0000, max_abs=9.77e-04 | PASS: 262144/262144, ratio=1.0000, max_abs=6.10e-05 |
| 8 | ITER2-MS-BT1-004 | MS / fp16+int64 / BT=1,V=512,H=4096（9-tensor 原生形态，softmax=nullptr） | PASS: 4096/4096, ratio=1.0000, max_abs=2.44e-04 | PASS: 2097152/2097152, ratio=1.0000, max_abs=7.63e-06 |
| 9 | SPC-BND-001-MS | MS / fp16+int64 / BT=0 空 tensor | PASS（断言① numel==0） | PASS（断言② [128,4] 逐元素全 0） |
| 10 | SPC-BND-002-MS | MS / fp16+int64 / BT=1,V=128,H=4 | PASS: 4/4, ratio=1.0000, max_abs=1.53e-05 | PASS: 512/512, ratio=1.0000, max_abs=1.91e-06 |
| 11 | SPC-BND-003-MS | MS / bf16+int64 / BT=8,V=128,H=4 | PASS: 32/32, ratio=1.0000, max_abs=1.22e-04 | PASS: 512/512, ratio=1.0000, max_abs=9.77e-04 |
| 12 | SPC-BND-004-MS | MS / fp16+int64 / BT=13 位图尾块 | PASS: 52/52, ratio=1.0000, max_abs=2.44e-04 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 13 | SPC-DTYPE-001 | HP / fp16+int64 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=4.88e-04 | PASS: 16384/16384, ratio=1.0000, max_abs=4.88e-04 |
| 14 | SPC-DTYPE-002 | MS / fp16+int64 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=4.88e-04 | PASS: 16384/16384, ratio=1.0000, max_abs=4.88e-04 |
| 15 | SPC-DTYPE-003 | HP / fp16+int32 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=4.88e-04 | PASS: 16384/16384, ratio=1.0000, max_abs=4.88e-04 |
| 16 | SPC-DTYPE-004 | MS / fp16+int32 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=4.88e-04 | PASS: 16384/16384, ratio=1.0000, max_abs=4.88e-04 |
| 17 | SPC-DTYPE-005 | HP / bf16+int64 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=3.91e-03 | PASS: 16384/16384, ratio=1.0000, max_abs=3.91e-03 |
| 18 | SPC-DTYPE-006 | MS / bf16+int64 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=3.91e-03 | PASS: 16384/16384, ratio=1.0000, max_abs=3.91e-03 |
| 19 | SPC-DTYPE-007 | HP / bf16+int32 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=3.91e-03 | PASS: 16384/16384, ratio=1.0000, max_abs=3.91e-03 |
| 20 | SPC-DTYPE-008 | MS / bf16+int32 / BT=64,V=256,H=64 | PASS: 4096/4096, ratio=1.0000, max_abs=3.91e-03 | PASS: 16384/16384, ratio=1.0000, max_abs=3.91e-03 |
| 21 | SPC-ADD-003 | HP+MS / fp16+int64 / BT=256,V=512,H=128（两模式等价） | HP vs golden PASS（max_abs=4.88e-04）；MS vs golden PASS（max_abs=4.88e-04）；MS vs HP golden 交叉 PASS（max_abs=4.88e-04） | HP vs golden PASS（max_abs=9.77e-04）；MS vs golden PASS（max_abs=9.77e-04）；MS vs HP golden 交叉 PASS（max_abs=9.77e-04） |

- **失败用例详情**: 无
- **容差余量**: 全部用例 matched ratio=1.0000（门限 0.99）；fp16 max_abs ≤ 9.77e-04（门限 0.1，余量 >100×）；bf16 max_abs = 3.91e-03（门限 1.0，余量 >250×）
- **Golden 自测**: T1~T7 全通过（手算小算例 / HP↔MS 交叉等价 / BT=0 / MS 解析解 / 掩码极性 / fp16·bf16 软件转换 / 位图 LSB-first），失败 0 项

## 部署纪律执行记录（防陈旧产物，承接 issue_20261121 教训）

| 步骤 | 结果 |
|------|------|
| 1. 干净重编 .run | 清理 build/、build_out/、op_host/config 全部旧构建产物后 `build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad` 重编，BUILD_EXIT=0；产物 SHA256 `7a85d88dd280e9e9…`（2026-11-21 00:28 容器时区） |
| 2. 官方安装器部署 | `cann-ops-nn-custom_linux-x86_64.run --install-path=/usr/local/Ascend/ascend-toolkit/latest --quiet`，INSTALL_EXIT=0；安装日志确认 op_proto / op_impl / op_api 全量替换（`iter2_install.log`） |
| 3. vendors md5 校验 | .run 打包 staging（`_CPack_Packages/.../packages/vendors/custom_nn`）vs 安装目录（`cann-9.0.1/vendors/custom_nn`）**417/417 文件全 MATCH，0 MISMATCH / 0 MISSING** |
| 4. kernel 形态校验 | `fused_linear_cross_entropy_loss_grad` 8 组 kernel 二进制（.o+.json ×8，对应 8 TilingKey 全实例化）；taskRation=1:2（MIX_AIC 双分区 mix_aic+mix_aiv）符合 issue 闭合后正确形态 |
| 5. 源码一致性 | 容器构建源码与本地 flceg-a5-redev 分支（e222a50bf）operator 目录 + 构建脚手架（build.sh/cmake/CMakeLists）md5 全一致 |

## 过程记录（非算子缺陷）

| # | 现象 | 定性 | 处置 |
|---|------|------|------|
| 1 | 复验轮 2/3 首次直跑测试二进制出现 19/21 `ret=561103` | **测试执行环境问题（非算子缺陷）**：复验脚本漏 source vendor `set_env.bash`（ASCEND_CUSTOM_OPP_PATH 缺失 → op_host/tiling 库加载失败），与 issue_20261121 记录的第 3 层根因同源；run.sh Real 模式已内置自动 source 防护，经 run.sh 通道的首轮即 21/21 PASS | 复验脚本补齐 vendor 环境后重跑，2/3 轮均 21/21 PASS、指标逐位一致；无需任何代码改动（run.sh 防护逻辑已验证有效——正是该防护使主通道免于环境漂移） |

> 算子主线代码（kernel/host/op_api）与 B 测试工程代码本轮**零改动**——迭代二主线产物在 NPU 上被 B 工程独立一次性验证通过，汇合结论成立。

## 执行证据索引

| 证据 | 位置 |
|------|------|
| NPU 全量执行日志（第 1 轮，run.sh 通道，含环境指纹与部署记录） | `tests/st/logs/iter2_st_real_npu.log` |
| NPU 全量执行日志（第 2/3 轮，二进制直跑通道） | `tests/st/logs/iter2_st_real_npu_r2.log`、`iter2_st_real_npu_r3.log` |
| 三轮确定性对账 | 三轮日志 `[PASS]`/`[FAIL]` 判定行 md5 相同（`be426241…`） |
| 构建日志 / 安装日志（容器） | `/home/w30038782/flceg/iter2_build.log`、`/home/w30038782/flceg/iter2_install.log` |
| op_host / op_kernel UT 日志（双环境，迭代二既有） | `tests/ut/logs/` |
| 用例注册与来源 | `tests/st/EXECUTION_LIST.md` |
| 迭代一汇合基线（回归对照） | `tests/reports/iter1-integration-report.md` |
