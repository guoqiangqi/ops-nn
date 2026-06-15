# ApplyFtrl 测试分支汇合执行报告（黑盒 + 白盒 / CP3）

- **算子**: apply_ftrl（OpType: ApplyFtrl）
- **目标芯片**: ascend910b（DAV_2201）
- **运行环境**: NPU 实测（Ascend 910B3，CANN `/usr/local/Ascend/cann-9.0.0` / `set_env.sh`，device 0，coreNum=40）
- **执行日期**: 2026-06-15
- **真值源**: `docs/spec.yaml`（L0 数学契约）；精度 tolerance fp16 2⁻¹⁰ / bf16 2⁻⁷ / fp32 2⁻¹³（MERE/MARE 社区单标杆，近零走绝对容差，来源 spec.yaml `numerical_tolerance.per_dtype`）

---

## 状态

**状态**: ✅通过

黑盒与白盒两条测试分支在 CP3 汇合执行全部通过。本算子无 CANN 已部署 aclnn、无 torch 等价（CP1 已定降级），精度验收降级为**真实 NPU kernel 直调主线 `op_kernel/apply_ftrl.h`（`<<<>>>` 直调 `tests/st/npu_kernel_direct/apply_ftrl_st` 预编译二进制，逐用例仅变更输入数据）+ numpy fp64 CPU golden 三输出对拍**，并辅以 C++ 原生 Mock ST（CPU golden 全量）作为离线辨别力闸门。所有分支 0 失败。

---

## 1. 降级路径说明（约定降级，CP1 已定）

| 维度 | 结论 |
|------|------|
| aclnn 两段式 torch_adapter | **不可行** —— 无 CANN 已部署 aclnn、无 torch 等价、base torch 为 CPU 版 |
| 实际验收路径（route=st_real） | **真实 NPU kernel 直调 backend**：`<<<>>>` 运行主线 `op_kernel/apply_ftrl.h` 的 `NsApplyFtrl::ApplyFtrl<T,PAD_TAIL,HAS_L1>`（与正式构建同一份计算源码），三输出 var/accum/linear 回读 |
| Golden | CPU golden 按 spec `accumulator_dtype=float32` 在 fp32 上实现（幂用 `exp(-lr_power·ln(a))` 与 kernel `_pow` 一致），对标 tf.raw_ops.ApplyFtrl / canndev apply_ftrl_d；另备 fp64 理想真值供双标杆兜底 |
| 容差判据 | 两级（ops-precision-standard）：①单标杆组合容差 `\|a−g\| ≤ atol + rtol·\|g\|`（`rtol=atol=Threshold`，涵盖近零绝对容差，special_cases §1）；②cancellation 兜底双标杆 `ErrorCount_npu ≤ 2×ErrorCount_cpu32`（special_cases §1.3，应对 `pow_new−pow_old` fp32 灾难性抵消，实测 ratio=1.00）。NaN/Inf 位置+符号匹配。比对器辨别力经自测（broken→FAIL）。 |
| L2 异常用例 | host 入参校验层（aclnn CheckParams 等价 `ValidateParams`，与 C++ ST 同一契约），验证正确拒绝且拒绝类别符合设计 → route=st_real，passed = 预期拒绝已发生（不跑 kernel） |

---

## 2. 黑盒测试分支（523 真实 NPU + 528 C++ Mock）

### 2.1 真实 NPU 全量黑盒（route=st_real，主线路径）

| Level | 类型 | 用例数 | 通过 | 失败 | 验证内容 |
|-------|------|--------|------|------|----------|
| L0 | 数值（含空 tensor） | 11 | 11 | 0 | 核心功能直通：kernel 直调 + fp64 golden 三输出对拍 |
| L1 | 数值（含空 tensor 3 + 极端 3） | 506 | 506 | 0 | BC 组合 / 正常+边界 / 空 tensor 安全直通 / grad-NaN・accum_new=0&lr_power>0・lr=0 极端 Inf/NaN 位置+符号一致 |
| L2 | 异常（host 校验拒绝） | 6 | 6 | 0 | float64/int64 dtype 不支持、var rank=9 维度超限、shape 不一致、lr 非标量、dtype 不一致 —— 各拒绝类别与 TEST.md §12 设计期望一致 |
| **合计** | | **523** | **523** | **0** | 通过率 **100%** |

- 三输出 var/accum/linear 均参与比对且全部达标。
- 全 dtype（fp16/fp32/bf16）覆盖；TilingKey 由 (dtype × PAD_TAIL × HAS_L1) 派生，按用例 shape 自动选取。
- 执行证据：`tests/st/dev_run_real.log`（逐 case_id，含 `IMPLEMENTATION_UNDER_TEST=op_kernel/apply_ftrl.h` 实现调用标记）。
- 结果 JSON：`tests/st/results/st_real_result.json`（523/523 passed）。

### 2.2 C++ 原生 Mock ST（离线辨别力闸门）

- `tests/st/test_aclnn_apply_ftrl.cpp`（CPU golden 全量）：**528/528 PASS**（NUMERIC L0+L1 517 + L2 异常 8 + 确定性 3）。
- 含三组辨别力自测全过：CPU golden 手算真值（G1/G2/G3）、比对器辨别力（T1–T5，故意越界数据被正确判 FAIL）、L2 入参校验契约辨别力 → 保证「PASS 非因比对器/校验器失能」。
- 证据：`tests/st/dev_run_mock.log`、`tests/st/case_run_manifest_mock.csv`、`tests/st/results/st_dev_result.json`（route=st_cpp）。

---

## 3. 白盒测试分支（34 high 真实 NPU）

| 维度 | 计算值 | 通过 | 失败 |
|------|--------|------|------|
| enabled（S5_mapped_cases_high.json） | 34 | — | — |
| ST 执行（results/st_result.json，route=st_real） | 34 | 34 | 0 |
| pytest collect（results/pytest_collect.json） | 34 | — | — |
| pytest 执行（results/pytest_result.json） | 34 | 34 | 0 |

- 白盒同样经 NPU kernel 直调主线 `op_kernel/apply_ftrl.h`，按 `_data_range` 生成输入、numpy fp64 golden、IEEE + spec 容差校验。
- TilingKey 覆盖：`tests/whitebox/S6_tilingkey_coverage.json`（12 路模板实例）。
- 白盒部分本轮未改动（CP3 校验已 PASS）。

---

## 4. 汇合判定

| 测试分支 | 路径 | 用例数 | 通过 | 失败 | 通过率 |
|----------|------|--------|------|------|--------|
| 黑盒 — 真实 NPU 全量 | st_real | 523 | 523 | 0 | 100% |
| 黑盒 — C++ Mock（辨别力闸门） | st_cpp | 528 | 528 | 0 | 100% |
| 白盒 — 真实 NPU high | st_real | 34 | 34 | 0 | 100% |
| **汇合合计** | | **1085** | **1085** | **0** | **100%** |

被测源码（`op_host/apply_ftrl_*` / `op_kernel/apply_ftrl.*`）本轮改动 = 0；未 git commit（由主 Agent 统一提交）。

---

## 5. 证据索引

- `tests/st/results/st_real_result.json` — 黑盒 523 真实 NPU 结果
- `tests/st/results/st_dev_result.json` — 黑盒 528 C++ Mock 结果（CP2）
- `tests/st/dev_run_real.log` — 黑盒真实 NPU 逐 case 执行证据
- `tests/st/dev_run_mock.log` / `tests/st/case_run_manifest_mock.csv` — 黑盒 Mock 执行证据
- `tests/st/case_manifest.json` — 523 用例清单（accepted_routes = ["st_cpp","st_real"]）
- `tests/whitebox/results/st_result.json` / `pytest_result.json` / `pytest_collect.json` — 白盒 34 真实 NPU 结果
- `tests/reports/evidence_index.json` — 证据汇总索引
- `docs/precision-report.md` — 3.1 最终精度验收报告
