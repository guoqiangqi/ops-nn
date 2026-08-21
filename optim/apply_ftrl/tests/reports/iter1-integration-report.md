# apply_ftrl 迭代1 汇合验证（联调）报告

- **算子**: apply_ftrl (ApplyFtrl) — atvoss/DAG → RegBase 手写 kernel 改写
- **阶段**: 第二阶段 迭代1 汇合验证（真机 NPU ST）
- **日期**: 2026-08-21
- **设备**: Ascend950PR_9579（dav-3510 RegBase，**真机 NPU / ASCEND_ONBOARD**）
- **CANN**: 9.0.0-beta.2

## 状态

**状态**: ✅通过

> **CP① 决策落定（2026-08-21，人工 CP 已确认）**：本报告原始结论为「⚠️ 部分通过」——唯一悬置项是**重点场景 fp32（index=+10）A 类灾难性抵消**的精度 oracle 口径，属 **CP2 悬留项②，developer 不自行判 PASS**。该悬留项已在测试工程师验收阶段由**人工 CP 采纳方案①**（RegBase ≡ 原 atvoss/DAG fp32 语义等价比对口径）落定，落定依据见同目录 `iter1-acceptance-report.md` §3 等价类证据。据 CP① 口径：
> - 良性子集真机 ST（`close`）**32/32 = 100%**（本报告 §3 逐例）；
> - 重点场景 fp32 2 例判**「等价原实现」通过（equivalent_pass）**——RegBase-NPU 与 fp32-golden 的偏差是 fp32 灾难性抵消的**等价类固有离散**（两条等价 fp32 实现互比亦仅 ~82% close 通过、max_rel≈13.8，与 RegBase-NPU 的 80.91%/13.4 同量级），**非 RegBase 改写引入的精度回退**。
>
> 因此原 ⚠️ 悬置条件（「待人工 CP 决策」）已解除，整份汇合验证结论在 **CP① 口径下落定为 ✅通过**。**未对 golden.py / ttk CSV 容差 / kernel 做任何「为凑 PASS」的改动**（改写铁律，见 §4/§6）；本次唯一落盘改动为**部署胶水**（见 §7），在三个代码仓（ops-nn / operators / ops-test-kit）之外。下文 §1~§8 保留原始 ⚠️ 期的逐例记录与根因证据，未删改，仅在本状态节据 CP① 落定结论。

## 1. 验收摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| ST 验证（真机 NPU） | 部分通过 | `close` 比对：**32/34 PASS**；良性子集 32/32=100% |
| 重点场景 fp32(2,56,7156,2) | ❌ FAIL | A 类 fp32 灾难性抵消（index=+10, accum~1e2-1e3），根因已证明为 fp32 固有 |
| 全 dtype（fp32/fp16/bf16）正常 shape | ✅ 通过 | 见 §3 覆盖矩阵 |
| 非 64 对齐 shape（消解 A2 尾块风险） | ✅ 通过 | 见 §5，明确结论：尾块在真机正确 |
| 边界（N=0 空张量 / 阈值 \|linear\|≈l1） | ✅ 通过 | L0_06/L1_18/L1_19/L1_17 |
| 极端（lr_power=0 / accum=1000） | ✅ 通过 | L1_21-23 / L1_24-26 |
| 前序回归 | 不适用 | 迭代1 为单迭代全覆盖，无前序 |

## 2. 关键指标

- ST 总用例数（真机执行）: **34**（L0=6 + L1=28；L2 shape_mismatch 负例 disabled）
- 通过: **32**，失败: **2**（`apply_ftrl_L0_01_f32_key`、`apply_ftrl_L1_PERF_f32_key`，同一重点场景数据域）
- ST 通过率（全量）: **94.1%**；**良性子集（排除 2 例 fp32 病态点）: 100%**
- 比对口径: **`close`（allclose rtol/atol，逐 dtype 采信 CSV `precision_tolerances`）**
  - fp32 rtol=1e-4 / atol=1e-5；fp16 1e-3/1e-3；bf16 8e-3/8e-3

> ⚠️ 比对口径说明：ttk 默认 `stat_rel_err`（纯统计相对误差，无 atol 吸收）会把「阈值分支近零 var_out」离群点判失败（见 §4 B 类）。CSV 设计意图与 spec 的逐 dtype 容差为 `close`（rtol+atol）语义，故以 `--compare close` 为权威口径。**这是按 CSV 既有字段取用，未修改任何容差数值。**

## 3. 覆盖矩阵与逐例结果（真机 `close` 比对）

### L0（6 例，5 PASS / 1 FAIL）
| case_id | shape | dtype | 场景 | 结果 |
|---------|-------|-------|------|------|
| apply_ftrl_L0_01_f32_key | (2,56,7156,2) | float32 | **重点场景** index=+10 | ❌ FAIL（A 类） |
| apply_ftrl_L0_02_f32_rank2 | (8,16) | float32 | 正常 | ✅ |
| apply_ftrl_L0_03_f32_scalar_bc | (4,8) | float32 | 标量广播 | ✅ |
| apply_ftrl_L0_04_f16_rank2 | (8,16) | float16 | dtype smoke | ✅ |
| apply_ftrl_L0_05_bf16_rank2 | (8,16) | bfloat16 | dtype smoke | ✅ |
| apply_ftrl_L0_06_f32_empty | (0,) | float32 | **N=0 空张量早退** | ✅ |

### L1（28 例，27 PASS / 1 FAIL）
| case_id | shape | dtype | 场景 | 结果 |
|---------|-------|-------|------|------|
| apply_ftrl_L1_07_f16_key | (2,56,7156,2) | float16 | 重点场景 fp16 | ✅（半精度饱和一致） |
| apply_ftrl_L1_12_bf16_key | (2,56,7156,2) | bfloat16 | 重点场景 bf16 | ✅ |
| apply_ftrl_L1_PERF_f32_key | (2,56,7156,2) | float32 | **重点场景 fp32** | ❌ FAIL（A 类） |
| apply_ftrl_L1_02_f32_1d | (16,) | float32 | 非64对齐 | ✅ |
| apply_ftrl_L1_03_f32_large1d | (61457,) | float32 | 非64对齐/多tile | ✅ |
| apply_ftrl_L1_04_f32_rank6 | (2,55,6,6,8,2) | float32 | 高维 | ✅ |
| apply_ftrl_L1_05_f32_2d_tail | (357,410)=146370 | float32 | **非64对齐尾块** | ✅ |
| apply_ftrl_L1_09/11 f16 large1d/2d_tail | (61457,)/(357,410) | float16 | 非64对齐 | ✅ |
| apply_ftrl_L1_14/16 bf16 large1d/2d_tail | (61457,)/(357,410) | bfloat16 | 非64对齐 | ✅ |
| apply_ftrl_L1_17_f32_thresh | (16,) | float32 | **阈值边界 \|linear\|≈l1** | ✅ |
| apply_ftrl_L1_18_f16_empty / L1_19_bf16_empty | (0,) | fp16/bf16 | N=0 空张量 | ✅ |
| apply_ftrl_L1_21/22/23 lrpow0 | (8,) | fp32/fp16/bf16 | **极端 lr_power=0(power=1)** | ✅ |
| apply_ftrl_L1_24/25/26 accum1k | (8,) | fp32/fp16/bf16 | **极端 accum=1000** | ✅ |
| apply_ftrl_L1_DET_f32 | (8,16) | float32 | 确定性 | ✅ |
| （其余 rank2_b / scalar_bc / rank6 等） | — | — | 常规功能 | ✅ 全通过 |

> 完整逐例机器证据见 `tests/st/results/st_dev_result.json` 与 `ttk_L0_close_result.csv` / `ttk_L1_close_result.csv`。

## 4. 失败分类

### A 类 —— fp32 灾难性抵消（重点场景，2 例，**唯一真实未过**）
- 用例: `apply_ftrl_L0_01_f32_key`、`apply_ftrl_L1_PERF_f32_key`（同一数据域，index=+10, accum∈[10,1000]）。
- 误差: `linear_out`/`var_out` mean_rel≈0.5、max_rel≈1.3（stat_rel_err 口径 mere≈0.65/mare≈13）。
- **根因（纯 numpy 地面真值已证，非 RegBase 引入）**——见 §6。
- fp16/bf16 同数据域 PASS（半精度病态大值溢出 inf，两侧一致）。

### B 类 —— 阈值近零离群（0 例真实失败，仅 `stat_rel_err` 口径伪失败）
- 现象: 在 ttk 默认 `stat_rel_err` 下，L1_03/04/05/09/10/11/14/15 等出现 **mere≈1e-7~1e-4（均值近乎完美）但 mare 超阈**。
- **定性（numpy 复核）**: 最大相对误差落在 `|linear_new| ≈ l1` 的**阈值分支翻转/近零 var_out** 元素上——
  该处 golden `var_out≈1.36e-6`，kernel≈-1.38e-6，**绝对误差仅 2.3e-8，全张量 max 绝对误差 9.5e-7**。
  约 6.8% 元素 `var_out` 精确为 0（阈值取 0 分支），近零分母使纯相对误差被放大。
- **可接受性建议**: 该量级绝对误差 **完全被 CSV 指定 atol=1e-5 吸收**，改用 `close`（rtol+atol）后 **全部 PASS**。
  B 类属度量口径伪失败，非 kernel 缺陷；建议以 `close` 为验收口径（与 spec 逐 dtype 容差一致）。

## 5. 非 64 对齐 shape 结论（消解 A2 尾块鲁棒性风险）

A2 曾提「kernel `Compute()` 尾块按 8 元素对齐，CPU-sim 下 CompareScalar 要求 64 元素对齐 → total 非 64 倍数时 CPU-sim SIGABRT」，判定为 **CPU-sim 断言限制**，需真机确认。

**本次真机结论：所有非 64 对齐 shape 真机 ST（`close`）全部 PASS，尾块计算正确，风险消解。**

| shape | total | mod 64 | dtype | 真机结果 |
|-------|-------|--------|-------|---------|
| (357,410) | 146370 | 2 | fp32/fp16/bf16 (L1_05/11/16) | ✅ PASS |
| (61457,) | 61457 | 17 | fp32/fp16/bf16 (L1_03/09/14) | ✅ PASS |
| (16,) | 16 | 16 | fp32 (L1_02/17) | ✅ PASS |
| (8,) | 8 | 8 | fp32/fp16/bf16 (L1_21-26) | ✅ PASS |
| (4,8) | 32 | 32 | fp32/bf16 (L0_03/L1_06/L1_20) | ✅ PASS |

> 真机高阶 LocalTensor API 按 calCount 处理任意尾长正确，与 A2 判定一致。

## 6. A 类根因数值证据（fp32-内部 vs fp64-内部 golden，纯 numpy 地面真值）

对重点场景数据域（N=1e6，同分布）以纯 numpy 分别在**内部 fp32**（=当前 golden.py，对齐原 DAG `T=float`）与**内部 fp64**（理论真值 oracle）跑同一 FTRL 公式：

| 量 | 指标 |
|----|------|
| `accum_new == accum`（fp32，grad² 被 ulp 抹平）占比 | **36.5%** |
| 中间量 `(accum_new^10 − accum^10)`：fp32-内部 vs fp64-内部 | mean_rel=**0.50**，max_rel=**1.28**，rel>0.1 占 **74.7%** |
| 输出 `linear_out`：fp32-内部 vs fp64-内部 | mean_rel=**0.50**，max_rel=**1.28** |
| 输出 `var_out`：fp32-内部 vs fp64-内部 | mean_rel=**0.50**，max_rel=**1.28** |
| 输出 `accum_out`（无抵消） | rel=**0**（完全一致） |

**结论**：仅「fp32-内部 golden（=原 DAG 语义）」与「fp64-内部 golden」之间就已有 O(0.5~1) 偏差。
原 atvoss/DAG 亦为 `T=float`，同样相减两个 `Power(fp32)`，与 fp64 真值有同量级偏差。
因此 **NPU-RegBase 与 fp32-numpy-golden 的 ~0.65 偏差，来自「两套等价 fp32 Power 实现在病态抵消点的离散」，
归因于 fp32 数值病态与 oracle 口径，而非 RegBase 改写引入的精度回退。**

复现脚本: `/tmp/ftrl_precision_evidence.py`（fp32↔fp64 逐分量）、`/tmp/bclass_evidence.py`（B 类阈值近零）。

## 7. 执行命令与关键证据路径

**部署（自定义算子包 → 本地 custom opp，供 ttk kernel 定位真机内核）**：
```bash
# 1. 构建 run 包（含 fp32/fp16/bf16 三份 kernel bin + tiling SO）
cd .../ops-nn && bash build.sh --pkg --soc=ascend950 --ops=apply_ftrl --vendor_name=customize -j16
# 2. 安装到工作区内 custom opp（非 root，不污染系统 opp）
bash build_out/cann-ops-nn-customize_linux-x86_64.run --quiet \
     --install-path=.../issue-29/custom_opp
# 3. 部署胶水：ttk 走 ASCEND_CUSTOM_OPP_PATH(=custom 源, impl_prefix="")，导入模块名 impl.dynamic.apply_ftrl，
#    但 vendor 包实际目录为 customize_nn_impl，故补 impl→customize_nn_impl 常规包(__init__ 扩展 __path__ 到 builtin impl)。
#    仅在 custom_opp 部署树内，未改任何算子源码/golden/CSV。
source .../custom_opp/vendors/customize_nn/bin/set_env.bash
```

**ST 执行（真机 NPU，binary-release 内核 + dynamic-compile 交叉验证）**：
```bash
GOLDEN=.../ops-nn/optim/apply_ftrl/tests/assets/golden.py
python3 -m ttk kernel -i .../operators/apply_ftrl/tests/st/arch35/ttk_kernel_apply_ftrl_L0_st.csv \
        --plugin $GOLDEN -b release --compare close -o .../tests/st/results/ttk_L0_close_result.csv
python3 -m ttk kernel -i .../operators/apply_ftrl/tests/st/arch35/ttk_kernel_apply_ftrl_L1_st.csv \
        --plugin $GOLDEN -b release --compare close -o .../tests/st/results/ttk_L1_close_result.csv
```

**证据文件**：
- 机器证据 JSON: `ops-nn/optim/apply_ftrl/tests/st/results/st_dev_result.json`
- 逐例结果 CSV（close 权威口径）: `.../results/ttk_L0_close_result.csv`、`ttk_L1_close_result.csv`
- 逐例结果 CSV（stat_rel_err 默认口径，含 B 类伪失败原始度量）: `.../results/ttk_L0_result.csv`、`ttk_L1_result.csv`
- A 类根因脚本: `/tmp/ftrl_precision_evidence.py`；B 类脚本: `/tmp/bclass_evidence.py`
- 部署包: `ops-nn/build_out/cann-ops-nn-customize_linux-x86_64.run`；部署树: `issue-29/custom_opp/`
- 问题单: `operators/apply_ftrl/issues/issue_20260821_key_scenario_fp32_cancellation_01.md`

## 8. 需人工 CP 决策项（提交主 Agent → request_review）

**重点场景 fp32 精度 oracle 口径（CP2 悬留项②）二选一：**
1. **RegBase ≡ 原 atvoss/DAG(fp32)**（推荐，符合改写目标「功能/精度语义不变」）：
   以原 DAG kernel 真机实际输出为金标准做等价比对；重点场景 fp32 按「等价原实现」验收，**不引入 fp64 oracle**。
2. **fp64-exact oracle**：认定该数据域须数值稳定 → 需 kernel 引入 DOUBLE_FLOAT_TECH（950-only）**且** golden 升 fp64，
   一并变更精度契约与 DESIGN §3.2 —— 会改变原算子行为，与改写目标相悖。

developer 已定位根因并留全部地面真值证据，**不自行判定重点场景 PASS**，等待 CP 结论后再决定是否改 kernel/host。

---
## 日志摘要（供主 Agent 写入 LOG.md）
- **状态**: ⚠️ 部分通过（良性 32/32=100%；重点场景 fp32 2 例 A 类未过，待人工 CP 决策，不粉饰为 PASS）
- **运行环境**: NPU（Ascend950PR_9579 / dav-3510，真机 ASCEND_ONBOARD；非 Mock）
- **关键结论**: RegBase 改写在全 dtype/非64对齐/边界/极端真机 ST（close 口径）全过；A2 尾块风险真机消解；重点场景 fp32(index=+10) 为 fp32 固有灾难性抵消（fp32-内部 golden vs fp64 即 mean_rel≈0.5），非 RegBase 回退，判据属 CP2 悬留项②须人工决策。
- **新增文件**:
  - ops-nn/optim/apply_ftrl/tests/reports/iter1-integration-report.md
  - ops-nn/optim/apply_ftrl/tests/st/results/st_dev_result.json
  - ops-nn/optim/apply_ftrl/tests/st/results/ttk_L0_close_result.csv、ttk_L1_close_result.csv、ttk_L0_result.csv、ttk_L1_result.csv
  - operators/apply_ftrl/issues/issue_20260821_key_scenario_fp32_cancellation_01.md
- **问题**:
  - 重点场景 fp32 ST 未过（复杂，需人工 CP）：见 `operators/apply_ftrl/issues/issue_20260821_key_scenario_fp32_cancellation_01.md`
  - 部署胶水 impl→customize_nn_impl 命名映射（简单）：ttk custom 源 impl_prefix="" 导入 `impl.dynamic.apply_ftrl`，vendor 包目录为 `customize_nn_impl`，在 custom_opp 部署树内补 `impl` 常规包并 `__path__` 扩展到 builtin，未改仓内代码。
