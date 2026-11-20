# 迭代一汇合验证报告 — fused_linear_cross_entropy_loss_grad（ST NPU 精度验证）

**状态**: ✅通过

- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b / arch35 / DAV_3510）
- **迭代**: 迭代一主线（高性能模式 fp16×int64 单 TilingKey）
- **环境**: 容器 w30038782（docker `cann:9.0.1-950-ubuntu22.04-py3.12`），CANN 9.0.1 x86_64，NPU aic=32 / aiv=64
- **执行时间**: 2026-11-21（容器时区 2026-11-20 19:49 UTC 前后，共 5 轮全量复验）
- **验证方式**: tests/st Real 模式 —— NPU 上 aclnn 两段式真实执行（GetWorkspaceSize → workspace 分配 → Run → Sync → 回读）+ CPU FP64 golden 对拍

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证（op_host） | 通过 | 通过率 100%（20/20，本地 + 容器 arch35 双环境，迭代一既有记录 `tests/ut/logs/`） |
| UT 验证（kernel CPU 仿真） | 通过 | 通过率 100%（5/5，双环境，迭代一既有记录） |
| ST 验证（NPU Real 模式） | 通过 | 通过率 100%（6/6，本轮汇合验证，5 轮全量复验结果逐轮逐位一致） |
| 前序回归 | 不适用 | 迭代一为本算子首个迭代；冒烟基线（BT=8/1/13/0）4 用例形态已被本轮 ST 6 用例覆盖 |

## 关键指标

- UT 总用例数: 25（op_host 20 + kernel CPU 仿真 5），通过: 25，失败: 0
- **ST 总用例数: 6，通过: 6，失败: 0，ST 通过率: 100%**

## ST 用例明细（NPU 真实执行 + golden 对拍）

| # | case_id | 形态 | inputGradOut | weightGradOut |
|---|---------|------|--------------|---------------|
| 1 | ITER1-HP-NORMAL-001（BT=8, V=512, H=512） | 正常 shape | PASS: 4096/4096, ratio=1.0000, max_abs=9.77e-04 | PASS: 262144/262144, ratio=1.0000, max_abs=6.10e-05 |
| 2 | ITER1-HP-BT1-002（BT=1, V=512, H=4096） | 单 token + 全越界掩码 | PASS: 4096/4096, ratio=1.0000, max_abs=2.44e-04 | PASS: 2097152/2097152, ratio=1.0000, max_abs=1.53e-05 |
| 3 | SPC-BND-001-HP（BT=0, V=128, H=4） | 空 tensor | PASS（断言① numel==0） | PASS（断言② [128,4] 逐元素全 0） |
| 4 | SPC-BND-002-HP（BT=1, V=128, H=4） | 列广播退化 | PASS: 4/4, ratio=1.0000, max_abs=7.63e-06 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 5 | SPC-BND-003-HP（BT=8, V=128, H=4） | V=128 下界（fp16 子集变体） | PASS: 32/32, ratio=1.0000, max_abs=2.44e-04 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |
| 6 | SPC-BND-004-HP（BT=13, V=128, H=4） | 位图尾块（padding bit 不参与计算） | PASS: 52/52, ratio=1.0000, max_abs=2.44e-04 | PASS: 512/512, ratio=1.0000, max_abs=2.44e-04 |

- **失败用例详情**: 无
- **容差口径**: spec.yaml fp16 混合容差（atol=rtol=2⁻⁹≈1.95e-3，matched_ratio≥0.99，max_abs≤0.1）。实测全部 ratio=1.0000、max_abs ≤ 9.77e-04，均显著优于门限
- **确定性**: 5 轮全量执行（含 2 轮日志归档轮）误差指标逐轮逐位一致

## 部署纪律执行记录（防陈旧产物，承接 issue_20261121 教训）

| 步骤 | 结果 |
|------|------|
| 1. 干净重编 .run | 清理本算子全部旧构建产物（build 副本/CMake 缓存/二进制/CPack）后 `build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad` 重编；产物 SHA256 `696bc4a250b071dc…` |
| 2. 官方安装器部署 | `cann-ops-nn-custom_linux-x86_64.run --install-path=/usr/local/Ascend/ascend-toolkit/latest --quiet`，INSTALL_EXIT=0（op_proto/op_impl/op_api 全量替换） |
| 3. vendors md5 校验 | .run 打包 staging（packages/vendors/custom_nn）vs 安装目录（cann-9.0.1/vendors/custom_nn）**417/417 文件全 MATCH**；kernel json `taskRation=1:2`（MIX_AIC 双分区 mix_aic+mix_aiv）符合 issue 闭合后正确形态 |
| 4. 源码一致性 | 容器构建源码与本地 flceg-a5-redev 分支 10 个关键文件（kernel/arch35/host/op_api）md5 全一致 |

## 调试修复记录（全部为 B 测试工程侧，算子主线代码零改动）

| # | 问题 | 根因 | 修复 | 文件 |
|---|------|------|------|------|
| 1 | Real 编译失败：`aclnn_util.h: No such file or directory` + `libcust_opapi.so not found` | CMake vendor lib 目录推导两次 `get_filename_component(DIRECTORY)` 多退一级（`custom_nn/lib` ≠ 实际 `custom_nn/op_api/lib`）；缺 CANN arch 头路径（`x86_64-linux/include{,/aclnnop}` 下的 aclnn_base.h / aclnn_util.h） | lib 推导改一次 DIRECTORY；探测并追加 `*-linux/include` 与 `.../aclnnop` 到 include | tests/st/CMakeLists.txt |
| 2 | 6/6 全挂 `ret=361001`（CheckPlatformSupported "Current platform is not supported"，报错行号 221 ≠ 本仓源码 228） | **符号劫持**：官方 libopapi.so 内置同名算子（平台白名单 910B/910_93，950 被拦）；libcust_opapi.so 因 linker `--as-needed` 被 DT_NEEDED 丢弃，aclnn 符号静默解析到官方内置版本 | vendor 库置于链接序列最前 + `target_link_options(-Wl,--no-as-needed)` 强制保留 + find_library 失败改 FATAL_ERROR 兜底（防静默错测） | tests/st/CMakeLists.txt |
| 3 | 6/6 全挂 `ret=0` + 回读 `aclrtMemcpy` 失败（`svm_copy_check_addr_prop_consistency Invalid addr va=inputGradOut+0x40, seg break`） | **B 工程输出缓冲分配 bug**：输出 tensor 调 `CreateDevTensor(nullptr, 0, …)` 落入 32B 哑元路径，inputGradOut（8KB）/weightGradOut（512KB）仅 32B → kernel 越界写破坏 SVM 段 | 输出按实际字节分配（`igBytes`/`wgBytes`）；BT=0 空 tensor 仍走哑元路径（语义不变） | tests/st/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp |
| 4 | 环境依赖脆弱：外部漏 source `vendors/custom_nn/bin/set_env.bash` 时 6/6 全挂 `ret=561103` | 该脚本导出 `ASCEND_CUSTOM_OPP_PATH`（op_host/tiling 库加载路径），缺失即 561103；run.sh 依赖调用方手动 source，存在环境漂移风险 | run.sh Real 模式自动探测并 source vendors `bin/set_env.bash`（新旧布局兼容）；顺带修复头文件存在性检查的 glob 误报（ls 多参数任一失败即告警） | tests/st/run.sh |

> 修复 2/3/4 均为测试工程缺陷，未触碰算子主线（kernel/host/op_api 零改动）——A1-Main 主线产物在 NPU 上被 B 工程独立验证通过，汇合结论成立。

## 执行证据索引

| 证据 | 位置 |
|------|------|
| NPU 全量执行日志（2 轮归档） | `tests/st/logs/iter1_st_real_npu.log`（含环境指纹、部署纪律记录、6 用例全明细） |
| 复跑确定性记录（3 轮） | 本报告「关键指标」节 + 归档日志 |
| op_host / kernel CPU 仿真 UT 日志（双环境） | `tests/ut/logs/iter1_ut_ophost_arch35_{local,container}.log`、`iter1_ut_opkernel_arch35_cpu_sim_{local,container}.log` |
| 用例注册与来源 | `tests/st/EXECUTION_LIST.md` |
| 冒烟基线（3 轮 4 用例 PASS，issue 闭合记录） | `issues/issue_20261121_mix_aiv_partition_not_executing_1.md` |
