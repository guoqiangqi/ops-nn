# lp_norm_reduce 迭代 2 测试工程师验收报告

- **日期**: 2026-09-06
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，AscendC RegBase 路线，GEIR-only 无 aclnn）
- **迭代**: iter2（7 分支 × 3 dtype 多 shape 矩阵 + 边界锚定 + 空 Tensor 形态）
- **验收人**: 测试工程师（Test Execution Agent）
- **测试方式**: TTK kernel binary-only 真机快速验证（`-d=false -b=release --pc=1 --run 1 --warmup false --seed 42` + golden 插件比对；本算子无 aclnn，该形态即 C++ 原生测试等价形态）
- **真机环境**: 本机 Ascend950PR（NPU 0，Mode: ASCEND_ONBOARD），CANN cann-9.2.0（`/workspace/cannbot-debug/LpNormReduce/Ascend/cann`）；**vendor 通道**（`build_deploy.sh --pkg` 正规部署，`$CANN/opp/vendors/custom_nn`，环境脚本 `tmp/ttk_env_vendor.sh`，custom 通道已废弃关闭）

**状态**: ✅通过

**验收摘要**:
| 验收项 | 结果 | 详情 |
|-------|------|------|
| 用例覆盖 | 通过 | 覆盖率: 100%（PLAN iter2 acceptance.st = 全 7 分支 × 3 dtype 多 shape：21 格矩阵无空格，P0=21/P1=22/P2含默认=45/P3=22/P_INF=26/P_NINF=20/P_OTHER=42；fp16=74/fp32=59/bf16=65；含 keepdim 两态/全轴 0 维/负轴/首轴/重复 axes 去重/rank 1D~8D 变体与 b2/b3/b6/b8/b8c/b12-b17/e1-e5 边界锚定） |
| ST通过率 | 通过 | 通过率: 100% (198/198)，独立复跑（验收人不采信汇合验证单一证据，逐例一致性 0 差异） |
| 回归测试 | 通过 | 迭代一 9 条冒烟全部包含于本次 198 条中（同 case_id 重跑全 PASS，binary hash 与 iter1 完全一致） |
| 黑盒CSV覆盖 | 通过 | 期望: 198（启用）, 执行: 198, 缺口: 0（CSV 202 = 迭代一 9 + 迭代二 193[启用 189 + 禁用 4]，对照 TEST.md §12.3 分批映射逐组吻合；4 条禁用为设计内报错档留档；L1 全量剩余部分属迭代三批次，不算缺口） |

**关键指标**:
- 总用例数: 198
- 通过数: 198
- 失败数: 0
- 通过率: 100%

---

## 1. 验收判定依据与执行方式

- **验收标准来源**: `docs/PLAN.md` iterations[2].acceptance（ut="tiling UT 全矩阵覆盖达标（含空 Tensor ±inf 报错断言、p=INT_MAX/INT_MIN、重复 axes 去重）"、st="全 7 分支 × 3 dtype 多 shape 与边界用例通过"）；精度容差以 `docs/spec.yaml` `numerical_tolerance.per_dtype` 为唯一真值源（fp16 1e-3 / bf16 5e-3 / fp32 1e-4）。
- **汇合验证基线**: `tests/reports/iter2-integration-report.md`（✅通过，198/198，2026-09-06 07:20–07:31）。
- **独立复跑（主验收证据）**: 验收人在汇合验证之后独立重新执行 TTK kernel binary-only 测试，输出至新证据文件（未覆盖汇合验证主证据），判定完全以本次实际执行结果为准。
- **执行命令**（环境初始化与 ttk 命令同调用执行，2026-09-06 07:36:44 起真机运行约 4.5 分钟）:

```bash
source .../lp_norm_reduce/tmp/ttk_env_vendor.sh    # vendor 通道（custom 通道已废弃）
cd .../ops-test-kit
python3 -m ttk kernel -i .../tests/ttk/ttk_kernel_lp_norm_reduce.csv \
    --plugin .../tests/assets/golden.py \
    -d=false -b=release --pc=1 --run 1 --warmup false --seed 42 \
    -o .../tests/reports/ttk_kernel_iter2_accept_rerun_result.csv
```

- **TTK Test Summary（本次复跑）**: Total 198 / PASS 198 / FAIL 0 / SKIP-NA 0 / **PassRate 100.00% (198/198)**
- **golden 通路确认**: 日志明确 `Loaded custom golden: kernel.lp_norm_reduce from .../tests/assets/golden.py`（`--plugin` 显式加载生效）
- **日志异常扫描**: 0 条 error/exception/traceback

## 2. ST 独立复跑结果（NPU 真机 × golden 比对 × 部署 binary）

| 判读项 | 结果 | 说明 |
|---|---|---|
| precision_status | **198/198 PASS** | 精度判读主指标（ascendc-ttk-devops 踩坑 21 口径） |
| BINARY_MATCH | **198/198** | 全部真实命中部署 `.o`（非 JIT 现编兜底），per-dtype 3 个 binary：fp16 `5d9db20e…`×74、bf16 `6a062d0b…`×65、fp32 `8dc2c84d…`×59（hash 与 A1-Main 构建产物及汇合验证完全一致） |
| BIN_GOLD | 189 条 `PASS` + 9 条 `100%` | 9 条 `100%` 均为空输出用例（b8/b8c 非归约维为 0 → 空 Tensor 输出，Option 2 决议口径），空集对空集 100% 匹配，均 PASS |
| BIN_MEM / memory_oob | **198/198 OK,OK** | 无内存越界 |
| bin_tiling_time_us | 15~25 us 实测 | tiling 真机执行正常；bin_block_dim: 1×189 / 56×9（9 条空 batch 用例多核分派） |
| tiling key 多样性 | 18 个不同 tiling key | 与汇合验证一致 |
| mere/mare（stat_rel_err） | max 7.3e-08，仅 2 条非零 | 198/198 全部 pass=True；threshold 三档 0.0078125(bf16)×60 / 0.0009765625(fp16)×51 / 0.0001220703125(fp32)×54，与 spec per_dtype（5e-3/1e-3/1e-4）量级一致，实测误差远优于阈值 |

- **7 分支 × 3 dtype 矩阵（启用 198 条执行口径）**:

| 分支 | fp16 | fp32 | bf16 | 合计 |
|---|---|---|---|---|
| P0 | 7 | 7 | 7 | 21 |
| P1 | 9 | 6 | 7 | 22 |
| P2（含默认） | 16 | 15 | 14 | 45 |
| P3 | 9 | 5 | 8 | 22 |
| P_INF | 9 | 8 | 9 | 26 |
| P_NINF | 7 | 6 | 7 | 20 |
| P_OTHER（-1/4） | 17 | 12 | 13 | 42 |
| **合计** | **74** | **59** | **65** | **198** |

21 格全覆盖无空格，分支/dtype 合计与汇合验证报告逐项一致。
- **空 Tensor 形态**: b3 [0,4] 全轴 sum→0、b6 [2,0,3] 归约维空→0、b8/b8c 非归约维为 0 → 空输出，3 dtype × 各形态均 PASS；b4/b5/b7 报错域 4 条按 TEST.md §12.4② 以 `is_enabled=False` 留档（TTK kernel 模式无 error 断言字段，报错断言由 arch35 tiling UT 看护，见 §4）。
- **`STATUS: FAIL` 列说明**: 该列仅由 profiling cycle 决定（msprof 未采集，`BIN_PERF: UNKNOWN`），与精度无关；精度判读以 `PRECISION_STATUS` / `BIN_GOLD` 为准（ascendc-ttk-devops 踩坑 21，与 iter1/iter2 汇合验证口径一致）。

## 3. 独立复跑与汇合验证一致性（双向证据）

对 198 条用例逐例比对（本次复跑 `ttk_kernel_iter2_accept_rerun_result.csv` vs 汇合验证 `ttk_kernel_iter2_result.csv`）：

- **case 集合完全一致**（198 = 198，双向差集为空）
- **10 个关键列逐例 0 不一致**: `precision_status` / `bin_kernel_name` / `bin_tiling_key` / `bin_block_dim` / `bin_workspaces` / `input_shapes` / `attributes` / `input_dtypes` / `precision_tolerances` / `absolute_precision`
- 两次独立真机执行（同 seed=42）结果零差异，构成 spec `determinism`（`accumulation_order: stable_in_axis`）的辅助证据

## 4. UT 验收项（PLAN iter2 acceptance ut 项）

- **独立复跑**（`cd tests/ut/build && ctest --output-on-failure` + 两个 gtest 二进制用例级运行，2026-09-06）: **35/35**（ctest 套件 2/2 Passed；gtest 用例级 `test_lp_norm_reduce_infershape` 25/25 PASSED + `test_lp_norm_reduce_tiling_arch35` 10/10 PASSED），证据 `tests/reports/ut_rerun_iter2_acceptance.log`
- **与汇合验证一致**: `tests/ut/test-report.json`（status=passed，35/35 = infershape 25 + arch35 tiling 10）
- **acceptance.ut 三项要求逐一确认**:
  - 空 Tensor ±inf 报错断言: `tiling_empty_input_inf_error_domain`（报错域 GRAPH_FAILED 断言）+ `tiling_empty_input_option2_non_error_domain`（Option 2 非报错域）PASS
  - p=INT_MAX/INT_MIN: `tiling_p_boundary_int_max_min` PASS
  - 重复 axes 去重: `tiling_repeated_axes_dedup` PASS
  - 另含: 7 分支分派 key 分组（`tiling_dispatch_matrix_and_key_groups`）、dtype 恒同（`tiling_key_dtype_independent`）、batchInvariant 确定性（`tiling_batch_invariant_deterministic_level`）等 10 条全 PASS

## 5. 黑盒 CSV 覆盖核对（TEST.md §12.3 分批映射对照）

| 项 | 数值 | 说明 |
|---|---|---|
| CSV 总行数 | 202 | `tests/ttk/ttk_kernel_lp_norm_reduce.csv` |
| 分批构成 | 迭代一 9 + 迭代二 193 | 与 TEST.md §12.3 声明一致；迭代二 193 = 启用 189 + 禁用 4 |
| 启用执行 | 198 / 198 | 启用 198（= 迭代二启用 189 + 迭代一回归 9）全部实际执行且 PASS，**缺口 0** |
| 迭代二启用分组核对 | 逐组吻合 | 分支矩阵基线 24 / keepdim 两态 18 / 全轴 0 维 10 / 负轴 13 / 首轴 18 / 重复 axes 23 / rank·多轴变体 48 / 边界锚定 35 = 189，与 §12.3 构成声明逐一相等 |
| 禁用留档 | 4 | `lp_norm_reduce_L2_exproerr_*_b4/b5/b7/b7x`（空 Tensor × ±inf 预期报错 `attribute_value_out_of_range`），TTK kernel 模式不支持报错断言，按 §12.4② 留档，报错断言由 arch35 tiling UT 看护（§4），不算缺口 |
| 迭代三承接 | — | L1 606 条池其余行（大规模/分载/group/b1/epsilon/vinf 变体与全 pair 组合）+ L2 其余 5 条 + GEIR 样例，属迭代三批次，不算本次缺口 |

**任务输入口径勘误**: 任务描述"202 行：197 启用 + 4 禁用"中启用数 197 为笔误（197+4=201≠202）；实测与 TEST.md §12.3 正式口径均为**启用 198 + 禁用 4 = 202**（198 = 迭代二启用 189 + 迭代一回归 9）。本次复跑按 198 条启用全执行判定，覆盖无缺口，且额外包含迭代一 9 条回归（全 PASS）。

## 6. 环境观察项（不影响本次判定）

1. **NPU 0 健康告警**: `npu-smi` 显示 Health=Alarm（Error Code 8C4BA00C，driver_kernel / General Software）。设备可访问、无占用进程，本次 198/198 真机执行与精度比对全部正常（与 iter1 验收时同一告警，持续观察项），告警未构成阻断；建议后续跟进驱动侧告警清除情况。
2. **执行通道**: 汇合执行环境为 vendor 正规部署（`tmp/ttk_env_vendor.sh`），custom 通道（`ttk_env_iter1.sh`）已废弃——custom 后加载会盖掉 vendor 登记（ascendc-ttk-devops 踩坑 29）；本次复跑沿用 vendor 通道，binary hash 与 iter1（custom 通道）完全一致（源码未变）。

## 7. 结论

- **iter2 验收通过**: PLAN iterations[2].acceptance 两项均满足——
  - ut: tiling UT 全矩阵覆盖达标 35/35（空 Tensor ±inf 报错断言、p=INT_MAX/INT_MIN、重复 axes 去重等 10 条 tiling + 25 条 infershape，独立复跑与汇合/A2 报告三方一致）
  - st: 全 7 分支 × 3 dtype 多 shape 与边界用例通过（198/198 独立复跑 PASS，21 格矩阵无空格，边界锚定全 PASS）
- 独立复跑与汇合验证**逐例一致（0 差异）**，ST 通过率 100%，黑盒 CSV 覆盖缺口 0（4 条禁用为设计内报错档留档，L1 剩余属迭代三批次）
- 迭代一回归 9 条全 PASS，无回归
- 单 case 调试输出未覆盖主证据；本次验收未执行任何 git 操作

## 8. 证据文件

| 文件 | 内容 |
|---|---|
| `tests/reports/ttk_kernel_iter2_accept_rerun_result.csv` | **本次验收独立复跑** TTK kernel binary-only 结果（198 条，precision/bin_match/tiling 等列） |
| `tests/reports/ttk_kernel_iter2_accept_rerun_run.log` | 本次验收独立复跑原始日志（golden 加载、BINARY_MATCH、BIN_GOLD 判定、TTK Summary 198/198） |
| `tests/reports/ut_rerun_iter2_acceptance.log` | 本次验收 UT 复跑（ctest 2/2 + gtest 用例级 35/35 PASSED） |
| `tests/reports/ttk_kernel_iter2_result.csv` | 汇合验证 TTK 结果（一致性比对基线，未被覆盖） |
| `tests/reports/ttk_kernel_iter2_run.log` | 汇合验证 TTK 原始日志（未被覆盖） |
| `tests/reports/iter2-integration-report.md` | 汇合验证报告（198/198 ✅） |
| `tests/ut/test-report.json` | A2 UT 报告（passed, 35/35） |
| `tests/ttk/ttk_kernel_lp_norm_reduce.csv` | 黑盒用例 CSV（202 行，B 任务资产） |
| `tests/assets/golden.py` | golden 插件（`__golden__` kernel 路由） |
| `docs/spec.yaml` / `docs/PLAN.md` / `docs/TEST.md` | L0 契约 / 迭代计划 / 测试设计（验收标准与分批映射来源） |
| `tmp/ttk_env_vendor.sh` | 固化环境脚本（vendor 通道，本次复跑同款环境） |
