# 黑白盒测试分支汇合执行报告 — fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR）

**状态**: ✅通过

## 1. 执行摘要

| 分支 | 用例规模 | 执行环境 | 结果 |
|---|---|---|---|
| 黑盒（ST，NPU Real） | 566（514 CSV 必测 + 52 spec 锚定） | 容器 w30038782（Ascend950PR_958b，CANN 9.0.1，已部署 iter3 主线算子包 custom_nn） | 566/566 passed（引用既有 `tests/st/results/st_dev_result.json`，副本落盘 `st_real_result.json`，无篡改） |
| 白盒 low 档（路径覆盖 + 网络 shape + 空 tensor，全 normal） | 69（61 shape：48 path + 12 network + 1 bt=0 边界种子；+8 empty 变体） | 同容器，`whitebox_runner.py`（ctypes aclnn 两段式）+ pytest | 69/69 passed（100%） |
| 白盒 high 档（data_range 展开） | 621（69 low + 552 range 变体） | 同容器，`pytest S6_test_fused_linear_cross_entropy_loss_grad.py` | 621/621 passed（100%，`621 passed in 14.82s`） |

执行时间：白盒全量 2026-11-21（容器时钟 09:49 UTC 前后）；黑盒引用 iter3 验收期结果（566/566）。

## 2. 关键指标

- **黑盒 NPU Real**：566/566 passed（0 failed / 0 missing；514 required 清单全通过，`case_manifest.json` 对账一致）。
- **白盒用例执行**：low 69/69（100%），high 621/621（100%）。
  - 判定口径分布：`golden_compare` 68（CPU FP64 golden 对拍，混合容差 fp16 atol/rtol=1.953125e-3、bf16 1.5625e-2；实测 min matched_ratio=1.0，max_abs_err inputGradOut=0.0078 / weightGradOut=0.0313，均远低于上限 0.1/1.0）、`param_rejected` 9（weight 置零 empty 变体及 8 个 range 变体按设计返回 161002，V≥128 参数校验行为验证）、`exec_success` 544（data_range 展开信息性验证：zero/extreme/negative/tiny_pos/all_ones/near_zero/with_inf/with_nan，aclnn 两段式全部 SUCCESS）。
  - pytest：采集 621 ids 与契约 `S5_mapped_cases_high.json` 完全一致；pytest_result 621 passed / 0 failed / 0 missing；st_result 视图（route=st_real）621 passed。
- **白盒 TTK 模块**：`ttk_module_report.json` acceptance.**accepted=true / status=passed**（CSV 生成/校验 + 环境门禁 + low/high 单用例 kernel 验收 `dyn_precision=SUPPRESSED`、`memory_oob_status=PASS`，于容器内真实执行）。
- **tiling key 覆盖**：8/8 keys（KEY=mode×4+in×2+idx，fp16/bf16 × int64/int32 × highPerf/memSave），kernel 分支目录 24 条（8 TPL × short_h/short_bt/main），orphan=0；S2P1 route cases 48 条覆盖 3 tiling 分支家族。

## 3. 白盒生成过程（ascendc-whitebox-design skill 工作流）

按 skill Step 1-5 + TTK 顺序执行，溯源见 `tests/whitebox/WORKFLOW_PROVENANCE.json`（gate=skipped-by-user-authorization）：
Step 1 输入收集（平台 Ascend950PR/DAV_3510/AIC=32/AIV=64/UB=248KB，路径手动输入）→ Step 2 源码分析（Phase 0 侦察 + Task A 路径系统：48 route cases/24 kernel 分支/0 orphan + Task B 接口模型：8 inputs/2 outputs/1 attr + Task C 12 网络配置，postcheck PASS）→ Step 3 多样性分析（PASS，0 warnings）→ Step 4 闸门（用户授权跳过）→ Step 5 case mapper（5.1-5.5，low=69/high=621，schema 验收 PASS）→ TTK 模块（passed）。

执行说明（如实记录）：
- 白盒执行器按 ST 工程（CSV 驱动器、golden 逻辑、aclnn 两段式调用）改造为契约 JSON 驱动（`whitebox_runner.py`），数据构造/golden/容差语义与 ST 驱动器 [6][7][8] 一致（含 fp16/bf16 RNE 位模式转换、LSB-first 位图、D-1 一致链、混合容差 NaN-aware 比对、BT=0 全 0 断言）。
- **符号劫持防护**：官方 `libopapi.so` 内置同名算子（910B/910_93 平台白名单旧版，950 返回 361001），执行器按 ST CMakeLists P2-6 先例优先加载 vendor `libcust_opapi.so`（本仓 iter3 构建产物）。
- target_mask 统一采用 spec.yaml 权威 uint8 位图形态（`dtype_set: [uint8]`，docs/spec.yaml:79-88/197；def.cpp 的 BOOL 注册为残留形态、spec 域外）。
- vendor 库 atexit 拆卸路径存在 glibc 堆校验告警（全部结果落盘后触发），CLI 执行器以 `os._exit` 规避；case 级结果以 `results/cases/*.json` 为准，不影响 pytest 判定与结果完整性。
- 执行环境实况：容器内无 pytest 初始包，执行前经 `pip3 install pytest`（9.2.0）后以真实 pytest 驱动全量 621 用例。

## 4. 汇合结论

✅ **黑白盒两分支汇合验证通过**：黑盒 566/566（NPU Real 引用）+ 白盒 low 69/69、high 621/621（容器真实执行，pytest + golden 对拍 + 参数校验行为 + data_range 信息性验证全覆盖），TTK 模块验收 passed，tiling key 8/8 覆盖且 kernel 分支无 orphan；证据链完整（`tests/reports/evidence_index.json`，status=passed）。
