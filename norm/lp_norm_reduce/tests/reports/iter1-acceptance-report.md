# lp_norm_reduce 迭代 1 测试工程师验收报告

- **日期**: 2026-09-04
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，AscendC RegBase 路线，GEIR-only 无 aclnn）
- **迭代**: iter1（P2 冒烟：fp16/fp32 × 全轴/内层轴）
- **验收人**: 测试工程师（Test Execution Agent）
- **测试方式**: TTK kernel 真机快速验证（`-d=false -b=release --pc=1` binary-only + golden 插件比对；本算子无 aclnn，该形态即 C++ 原生测试等价形态）
- **真机环境**: 本机 Ascend950PR（NPU 0），CANN 9.2.0（`/workspace/cannbot-debug/LpNormReduce/Ascend/cann`），ops-test-kit（add_ops_onto_master 分支，Rev 43498c4）；custom 通道 staging（`ops-nn/build/custom_opp`，固化环境脚本 `tmp/ttk_env_iter1.sh`）

**状态**: ✅通过

**验收摘要**:
| 验收项 | 结果 | 详情 |
|-------|------|------|
| 用例覆盖 | 通过 | 覆盖率: 100%（PLAN iter1 ST 范围 = P2 × fp16/fp32 × 全轴/内层轴负轴归一，9 条冒烟用例四象限全覆盖：fp16×全轴 4 / fp16×内层轴 1 / fp32×全轴 3 / fp32×内层轴 1；维度 1D/2D/3D/6D/8D 含 rank-8 上限） |
| ST通过率 | 通过 | 通过率: 100% (9/9)，独立复跑（验收人不采信汇合验证单一证据） |
| 回归测试 | 不适用 | iter1 无前序 |
| 黑盒CSV覆盖 | 通过 | 期望: 9, 执行: 9, 路由验证: 9, 缺口: 0 |

**关键指标**:
- 总用例数: 9
- 通过数: 9
- 失败数: 0
- 通过率: 100%

---

## 1. 验收判定依据与执行方式

- **验收标准来源**: `docs/PLAN.md` iter1 acceptance（ut="InferShape UT 核心路径通过（axes 空→全轴 / 负轴归一 / keepdim）"、st="TTK 冒烟 P2 用例通过（fp16/fp32 × 全轴 / 内层轴）"）；精度容差以 `docs/spec.yaml` `numerical_tolerance.per_dtype` 为唯一真值源（fp16 1e-3/1e-3、fp32 1e-4/1e-4，metric=max_relative）。
- **独立复跑（主验收证据）**: 验收人在汇合验证之后独立重新执行 TTK kernel binary-only 测试，输出至新证据文件（未覆盖汇合验证主证据），判定完全以本次实际执行结果为准。
- **执行命令**（ops-test-kit 目录下，环境初始化与 ttk 命令同调用执行）:

```bash
source .../lp_norm_reduce/tmp/ttk_env_iter1.sh
python3 -m ttk kernel -i .../tests/ttk/ttk_kernel_lp_norm_reduce.csv \
    --plugin .../tests/assets/golden.py \
    -d=false -b=release --pc=1 \
    -o .../tests/reports/ttk_kernel_iter1_accept_rerun_result.csv
```

- **TTK Test Summary（本次复跑）**: Total 9 / PASS 9 / FAIL 0 / SKIP-NA 0 / **PassRate 100.00% (9/9)**

## 2. ST 独立复跑结果矩阵（NPU 真机 × golden 比对 × 部署 binary）

| testcase | dtype | axes | 输出 shape | bin_compile_s | BIN_GOLD | mere/mare | 命中 binary |
|---|---|---|---|---|---|---|---|
| lp_norm_reduce_L1_fp16_p2_1d_full_001 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp16_p2_1d8_full_015 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp16_p2_2d_full_b11_069 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_2d_full_b11_074 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp32_p2_3d_full_250 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp16_p2_6d_full_474 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | null/null（0 维标量输出，pass=true） | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_8d_full_502 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp16_p2_2d_axneg_b9_118 | fp16 | [-1] | ((2,),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_2d_axneg_b9_122 | fp32 | [-1] | ((2,),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |

- `bin_compile_s = BINARY_MATCH` × 9：真实匹配部署 `.o`（非 JIT 现编兜底）；`dyn_compile_s = DYN_OFF`（JIT 已关闭，`DYN_*` 列为无关噪音）
- `BIN_MEM: OK,OK` / `memory_oob_status = PASS` × 9：无越界
- **golden 通路确认**：日志明确 `Loaded custom golden: kernel.lp_norm_reduce from .../tests/assets/golden.py`（`--plugin` 显式加载，`__golden__` kernel 路由生效）
- **tiling 真机执行**：`bin_tiling_time_us` 均有实测值（12~22 us），block_dim=1，tiling_key/tiling_data/workspaces 正常解析
- **`STATUS: FAIL` 列说明**：该列仅由 profiling cycle 决定（msprof 未采集，`BIN_PERF: UNKNOWN`），与精度无关；精度判读以 `PRECISION_STATUS` / `BIN_GOLD` 为准（ascendc-ttk-devops 踩坑 21）
- **容差合规**：fp16 阈值 0.0009765625（1e-3 量级）/ fp32 阈值 0.0001220703125（1e-4 量级），与 spec `numerical_tolerance.per_dtype` 一致；实测 mere/mare 全 0.0，远优于阈值
- **per-dtype binary 覆盖**：fp16 → `LpNormReduce_5d9db20e…`（5 条），fp32 → `LpNormReduce_8dc2c84d…`（4 条）；bf16 条目（`6a062d0b…`）iter1 冒烟范围不含 bf16 用例，属预期未命中（留待迭代二/三覆盖）

## 3. 独立复跑与汇合验证一致性（双向证据）

对 9 条用例的 7 个关键列（`bin_compile_s` / `bin_precision` / `precision_status` / `bin_oob_result` / `memory_oob_status` / `bin_kernel_name` / `bin_tiling_key`）逐条比对：

- **独立复跑与汇合验证结果完全一致**（0 差异），两次独立真机执行均 9/9 PASS、mere/mare 全 0.0
- 双次执行零差异亦构成 spec `determinism`（`accumulation_order: stable_in_axis`）的辅助证据；正式的重复执行 dump bitwise 比对按 TEST.md §8.4 规划在后续迭代全量阶段执行

## 4. UT 验收项（PLAN iter1 acceptance ut 项）

- **独立复跑 UT 二进制**（`tests/ut/build/op_host/test_lp_norm_reduce_infershape`）：**25/25 PASSED**（本次验收证据：`tests/reports/ut_rerun_iter1_acceptance.log`）
- 与 A2 交付报告 `tests/ut/test-report.json`（status=passed, 25/25）及汇合验证重跑证据 `tests/reports/ut_rerun_iter1.log` 三方一致
- 覆盖 PLAN iter1 UT 核心路径要求：axes 空→全轴 / 负轴归一 / keepdim true/false / InferDataType dtype identity

## 5. 黑盒 CSV 覆盖核对（iter1 范围 × 设计池映射）

| 项 | 数值 | 说明 |
|---|---|---|
| 期望（iter1 范围） | 9 | `tests/ttk/ttk_kernel_lp_norm_reduce.csv` 冒烟分批（PLAN iter1 B 任务范围：P2 × fp16/fp32 × 全轴/内层轴负轴归一） |
| 执行 | 9 | 全部实际执行且 PASS |
| 路由验证 | 9 | 9 条用例名均可追溯至设计池 `tests/st/testcases/lp_norm_reduce_l1_test_cases.csv`（行号 1/15/69/74/118/122/250/474/502），无凭空用例 |
| 缺口 | 0 | L1 全量（606 条）按 PLAN 属迭代三分批执行，不算 iter1 缺口；bf16 / 非 P2 分支 / 边界极端用例属迭代二/三范围 |

iter1 用例四象限覆盖明细：fp16×全轴 4（1D/1D(8)/2D/6D）、fp32×全轴 3（2D/3D/8D-rank上限）、fp16×内层轴[-1] 1（2D）、fp32×内层轴[-1] 1（2D）——PLAN iter1 ST 验收范围覆盖率 100%。

## 6. 环境观察项（不影响本次判定）

1. **NPU 0 健康告警**：`npu-smi` 显示 Health=Alarm（Error Code 8C4BA00C，driver_kernel / General Software）。设备可访问、无占用进程，本次 9/9 真机执行与精度比对全部正常，告警未构成阻断；作为环境观察项记录，建议后续跟进驱动侧告警清除情况。
2. 旧 CANN 残留劫持风险已由固化环境脚本 `tmp/ttk_env_iter1.sh` 规避（purge 旧路径 + source 目标 CANN + custom 通道声明，依据踩坑 7/8/9/29）。

## 7. 结论

- **iter1 验收通过**：PLAN iter1 acceptance 两项均满足——UT 核心路径 25/25（三方证据一致），TTK 冒烟 P2 用例 9/9（独立复跑 + 汇合验证双向一致，mere/mare 全 0.0，容差按 spec 达标）
- 当前迭代用例覆盖完整（iter1 范围覆盖率 100%），ST 通过率 100%，黑盒 CSV 覆盖缺口 0
- 独立复跑未采信汇合验证单一证据，结果一致，判定以实际执行结果为准

## 8. 证据文件

| 文件 | 内容 |
|---|---|
| `tests/reports/ttk_kernel_iter1_accept_rerun_result.csv` | **本次验收独立复跑** TTK kernel binary-only 结果（9 条关键判读列） |
| `tests/reports/ttk_kernel_iter1_accept_rerun_run.log` | 本次验收独立复跑原始日志（golden 加载、tiling、BIN_GOLD 判定、TTK Summary） |
| `tests/reports/ut_rerun_iter1_acceptance.log` | 本次验收 UT 二进制复跑（25/25 PASSED） |
| `tests/reports/ttk_kernel_iter1_result.csv` | 汇合验证 TTK 结果（一致性比对基线） |
| `tests/reports/ttk_kernel_iter1_run.log` | 汇合验证 TTK 原始日志 |
| `tests/ut/test-report.json` | A2 UT 报告（passed, 25/25） |
| `tests/ttk/ttk_kernel_lp_norm_reduce.csv` | iter1 冒烟用例（9 条，B 任务资产） |
| `tests/st/testcases/lp_norm_reduce_l1_test_cases.csv` | L1 设计池（606 条，映射追溯源） |
| `tests/assets/golden.py` | golden 插件（`__golden__` kernel 路由） |
| `tmp/ttk_env_iter1.sh` | 固化环境脚本（本次复跑同款环境） |
