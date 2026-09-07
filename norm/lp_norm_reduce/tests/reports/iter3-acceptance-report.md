# lp_norm_reduce 迭代 3 测试工程师验收报告（最终迭代，全量验收）

- **日期**: 2026-09-06
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，AscendC RegBase 路线，GEIR-only 无 aclnn）
- **迭代**: iter3（iteration_count=3 最终迭代：L1 全量 + L2 + GEIR 样例 + 交付收尾）
- **验收人**: 测试工程师（Test Execution Agent）
- **测试方式**: TTK kernel binary-only 真机独立复跑（`-d=false -b=release --pc=1 --run 1 --warmup false --seed 42` + golden 插件比对；本算子无 aclnn，该形态即 C++ 原生测试等价形态）
- **真机环境**: 本机 Ascend950PR（NPU 0，Mode: ASCEND_ONBOARD，Device Platform: Ascend950PR_9579），CANN cann-9.2.0（`/workspace/cannbot-debug/LpNormReduce/Ascend/cann`）；**vendor 通道**（`$CANN/opp/vendors/custom_nn` 正规部署，环境脚本 `tmp/ttk_env_vendor.sh`，custom 通道已废弃关闭）

**状态**: ✅通过

**验收摘要**:
| 验收项 | 结果 | 详情 |
|-------|------|------|
| 用例覆盖 | 通过 | 覆盖率: 100%（PLAN iter3 acceptance.st = spec boundary + extreme + 正常 shape 全组合：661 行设计池 L0 46 + L1 606 + L2 9 一一落 CSV；启用 657 全执行，缺口 0；dtype×分支 21 格矩阵无空格、b1-b17+b8c+e1-e5+epsilon/vinf 全锚定、规模路径常规/多核/大A/大R/group 两阶段全覆盖） |
| ST通过率 | 通过 | 正常功能行 **652/652 = 100.00%**（独立复跑；4 FAIL 均为 L2 #5/#6/#7/#8 预期契约拒绝且机制与 TEST.md §6.3 逐例吻合，L2 #9 PASS 为 TTK kernel 模式已知边界，真失败 0；TTK PassRate 99.39% (653/657) 的 4 条 FAIL 即上述预期拒绝） |
| 回归测试 | 通过 | 迭代一 9 条 + 迭代二 198 条同 case 全部包含于本次 657 条中，**10 关键列与 iter1/iter2/汇合验证三方逐例 0 差异**（无回归）；binary hash 与 iter1/iter2/汇合验证完全一致 |
| 黑盒CSV覆盖 | 通过 | 期望: 657（启用）, 执行: 657, 缺口: 0（CSV 661 数据行 = L0 46 + L1 606 + L2 9，设计池与 CSV 双向差集空；4 禁用为 L2 #1-#4 设计内报错档留档，报错断言由 arch35 tiling UT 看护；#5-#9 启用为预期契约拒绝证据行，执行集与启用集双向差集空） |

**关键指标**:
- ST 总用例数: 657（执行）/ 结果 657；正常功能行（L0+L1）通过 652/652，预期契约拒绝 4，真失败 0
- UT 总用例数: 35（独立复跑）, 通过: 35, 失败: 0（infershape 25 + tiling_arch35 10）
- 独立复跑 vs 汇合验证: 657 case × 10 关键列 = 6570 项，**0 不一致**
- BINARY_MATCH: 654/657（3 例 BINARY_MATCH_FAILURE = L2 #5/#6/#8 预期拒绝）；memory_oob 657/657 PASS（无内存越界）；tiling key 50 个；binary per-dtype 3 条（fp16 `5d9db20e…`×271 / fp32 `8dc2c84d…`×193 / bf16 `6a062d0b…`×190，x≡y）
- mare TOP1: 9.45e-07（fp32 阈值 1.22e-4 的 1/129），652 正常行 stat 判定全部 pass=True

---

## 1. 验收判定依据与执行方式

- **验收标准来源**: `docs/PLAN.md` iterations[3].acceptance（ut="UT 全覆盖且无回归"、st="全部必需用例已执行（ST 全量通过，容差按 spec.yaml numerical_tolerance 口径）"）；精度容差以 `docs/spec.yaml` `numerical_tolerance.per_dtype` 为唯一真值源（fp16 1e-3 / bf16 5e-3 / fp32 1e-4）；L2 预期拒绝口径 `docs/TEST.md` §6.3；分批映射 `docs/TEST.md` §12.3。
- **汇合验证基线**: `tests/reports/iter3-integration-report.md`（✅通过，ST 652/652 正常行 + 4 预期拒绝 + GEIR 10/10 + UT 35/35，2026-09-06 08:0x–08:52）。
- **独立复跑（主验收证据）**: 验收人在汇合验证之后独立重新执行 TTK kernel binary-only 全量测试，输出至新证据文件（未覆盖汇合验证主证据），判定完全以本次实际执行结果为准。
- **执行命令**（环境初始化与 ttk 命令**同一次调用内**执行——vendor 环境跨工具调用不持久，EZ3003 坑留档；2026-09-06 08:47:07 起真机运行 19 分 40 秒，09:06:47 完成）:

```bash
source .../lp_norm_reduce/tmp/ttk_env_vendor.sh    # vendor 通道（custom 通道已废弃，踩坑 29）
cd .../ops-test-kit
python3 -m ttk kernel -i .../tests/ttk/ttk_kernel_lp_norm_reduce.csv \
    --plugin .../tests/assets/golden.py \
    -d=false -b=release --pc=1 --run 1 --warmup false --seed 42 \
    -o .../tests/reports/ttk_kernel_iter3_accept_rerun_result.csv
```

- **TTK Test Summary（本次复跑）**: Total 657 / PASS 653 / FAIL 4 / SKIP-NA 0 / **PassRate 99.39% (653/657)**——其中 4 FAIL 全部为 L2 预期契约拒绝（见 §2 分诊），653 PASS = 652 正常功能行 + L2 #9 已知边界行。
- **golden 通路确认**: 日志明确 `Loaded custom golden: kernel.lp_norm_reduce from .../tests/assets/golden.py`（`--plugin` 显式加载生效，golden 与容差零改动）。
- **日志异常扫描**: 全量 38774 行 raw 日志仅 1 处 traceback，归属 L2 #7 `..._9d_full_007` 的 OPTILING_FAILURE 预期拒绝报错链（rank 9 契约域外），无其他 error/exception/traceback。
- **vendor 通路确认**: 日志显示从 `$CANN/opp/vendors/custom_nn/.../aic-ascend950-ops-info-nn.json` 加载 op info（vendor 正规部署，未走 custom 通道）。

## 2. ST 独立复跑结果（NPU 真机 × golden 比对 × 部署 binary）

| 判读项 | 结果 | 说明 |
|---|---|---|
| precision_status | **653/657 PASS**（正常功能行 652/652 = 100.00%） | 精度判读主指标（ascendc-ttk-devops 踩坑 21 口径） |
| 4 FAIL 分诊 | **全部为 L2 预期契约拒绝，真失败 0** | #5 int32 / #6 fp64 / #8 y-dtype 违反 → `BINARY_MATCH_FAILURE`（契约域外 io dtype 无部署 binary）；#7 rank 9 → `INVALID_TILING`（tiling 期 `ReduceOpTmpl get input shape failed` 报错链）；与 TEST.md §6.3 预期错误**逐例吻合** |
| L2 #9 | PASS（已知边界） | kernel 值正确（mare=0.0/mere=0.0，BIN_GOLD=PASS）；TTK kernel 模式无 GE 图层 shape 契约检查，golden shape 被框架替换后比对（y 声明 (3,) 误用形态），报错证据归 GEIR/examples 层（汇合验证 examples 双腿 10/10 看护，`iter3-integration-report.md`） |
| BINARY_MATCH | **654/657** | 全部真实命中部署 `.o`（非 JIT 现编兜底）；3 例 BINARY_MATCH_FAILURE 即 L2 #5/#6/#8 预期拒绝 |
| BIN_GOLD | 642 PASS + 11 `100%` + 3 BMF + 1 INVALID_TILING | 11 条 `100%` 均为空输出用例（b8 ×3 + b8 族 p4/pm2 ×2 + b8c ×6，非归约维为 0 → 空 Tensor 输出，Option 2 决议口径），空集对空集 100% 匹配，均 PASS |
| BIN_MEM / memory_oob | **657/657 OK,OK / PASS** | 无内存越界 |
| tiling key 多样性 | 50 个（raw log 口径：48 个真实 bin key + DYN_OFF + OPTILING_FAILURE） | 与汇合验证一致（iter2 为 18，全量池分载/group/多轴形态充分展开） |
| binary per-dtype | fp16 `5d9db20e…`×271 / fp32 `8dc2c84d…`×193 / bf16 `6a062d0b…`×190 | 3 条 per-dtype binary（x≡y），hash 与 iter1/iter2/汇合验证完全一致（源码与部署未变） |
| mare/mere（stat_rel_err） | max 9.45e-07，非零 24 条，652 正常行全部 pass=True | threshold 三档 0.0078125(bf16)×187 / 0.0009765625(fp16)×266 / 0.0001220703125(fp32)×188（TTK 2 的幂量化，与 spec per_dtype 5e-3/1e-3/1e-4 量级一致，iter2 验收同口径）；实测误差远优于阈值 |
| 容差逐行对账 | **652/652 与 spec per_dtype 一致，0 不符** | fp16 1e-3 / fp32 1e-4 / bf16 5e-3 逐行核对 CSV `precision_tolerances` 列 |

- **dtype × 分支矩阵（正常功能行 652 条执行口径，与汇合分析逐格一致）**:

| 分支 | fp16 | fp32 | bf16 | 合计 | FAIL |
|---|---|---|---|---|---|
| P0 | 27 | 22 | 11 | 60 | 0 |
| P1 | 31 | 20 | 24 | 75 | 0 |
| P2（含默认） | 45 | 39 | 36 | 120 | 0 |
| P3 | 25 | 20 | 25 | 70 | 0 |
| P_NINF | 22 | 11 | 19 | 52 | 0 |
| P_INF | 41 | 18 | 18 | 77 | 0 |
| P_OTHER（负 p/4） | 78 | 63 | 57 | 198 | 0 |
| **合计** | **269** | **193** | **190** | **652** | **0** |

21 格全覆盖无空格（3 dtype × 7 分支）。
- **spec 边界/极端锚定族（TEST.md §7）**: b1×3 / b2×3 / b3×3 / b6×3 / b8×3 / b8c×6 / b9×3 / b10×3 / b11×3 / b12×4 / b13×3 / b14×4 / b15×4 / b16×4 / b17×3 / e1×4 / e2×4 / e3×3 / e4×2 / e5×3 / epsilon 变体×12（ep0/ep7/ep1 各 4）/ vinf±inf 必现×4——**全部 0 FAIL**，与汇合分析逐族一致。
- **规模/路径分布**: 常规 613（+L2 5 = 618）/ 多核 100x100 ×12 / 大 A 多核 128x512 ×11 / 大 R 分载 64K ×11 / group 分载 1M ×4 / group 两阶段 16M（[1,2^24]）×1——**全部 0 FAIL**，group 两阶段 [1,2^24] PASS。
- **`STATUS: FAIL` 列说明**: 该列仅由 profiling cycle 决定（msprof 未采集，`BIN_PERF: UNKNOWN`），与精度无关；精度判读以 `PRECISION_STATUS` / `BIN_GOLD` 为准（ascendc-ttk-devops 踩坑 21，与 iter1/iter2/汇合验证口径一致）。

## 3. 独立复跑与汇合验证一致性（双向证据）

对 657 条用例逐例比对（本次复跑 `ttk_kernel_iter3_accept_rerun_result.csv` vs 汇合验证 `ttk_kernel_iter3_result.csv`）：

- **case 集合完全一致**（657 = 657，双向差集为空）
- **10 个关键列逐例 0 不一致（657 × 10 = 6570 项）**: `precision_status` / `bin_kernel_name` / `bin_tiling_key` / `bin_block_dim` / `bin_workspaces` / `input_shapes` / `attributes` / `input_dtypes` / `precision_tolerances` / `absolute_precision`
- 辅助判读列 `bin_precision`（BIN_GOLD）/ `memory_oob_status` / `bin_compile_s`（BINARY_MATCH）亦逐例 0 不一致
- **652 正常行全部 PASS + 4 预期拒绝形态逐例一致**（#5/#6/#8 `BINARY_MATCH_FAILURE`、#7 `INVALID_TILING`，FAIL 集合相同）
- 两次独立真机执行（同 seed=42）关键结果零差异，构成 spec `determinism`（`accumulation_order: stable_in_axis`）的辅助证据
- **信息性披露（不影响判定）**: `precision_metrics` 的 mare 浮点尾数 626/652 条逐字节一致，26 条存在 ≤2.93e-07 的翻移（如 `..._fp32_p2_2d_1x1m_ax1_237` 9.76e-08→3.91e-07），为 TTK 输入 RNG 流漂移的已知效应（ascendc-ttk-devops 踩坑 31，汇合验证跨迭代对账同样出现），全部 pass=True 且远离阈值（漂移量不足该例阈值的 1/416），非算子问题；本次验收以任务指定的 10 关键列 0 差异为判定口径（mare 不在其中），已如实留档。

## 4. UT 验收项（PLAN iter3 acceptance ut 项）

- **独立复跑**（`cd tests/ut/build && ctest --output-on-failure` + 两个 gtest 二进制用例级运行，2026-09-06）: **35/35**（ctest 套件 2/2 Passed=100%；gtest 用例级 `test_lp_norm_reduce_infershape` 25/25 PASSED + `test_lp_norm_reduce_tiling_arch35` 10/10 PASSED），证据 `tests/reports/ut_rerun_iter3_acceptance.log`
- **与汇合验证一致**: `tests/ut/test-report.json`（status=passed，35/35 = infershape 25 + arch35 tiling 10，A2 独立重跑）
- **acceptance.ut="UT 全覆盖且无回归"确认**:
  - 全覆盖: InferShape 25 条（axes 空/keepdim 两态/负轴/rank0-rank8/重复 axes/归约维与非归约维为 0 等）+ arch35 tiling 10 条全矩阵（7 分支 × 3 dtype 分派 key 分组、dtype 恒同、空 Tensor ±inf 报错域 GRAPH_FAILED 断言 + Option 2 非报错域、p=INT_MAX/INT_MIN 边界、重复 axes 去重、axes 越界、dtype 拒绝、batchInvariant 确定性）
  - 无回归: 35/35 与 iter2 验收及 A2 汇合报告三方一致，源码零改动

## 5. 黑盒 CSV 覆盖核对（TEST.md §12.3 分批映射对照）

| 项 | 数值 | 说明 |
|---|---|---|
| CSV 总行数 | 661 数据行（文件 662 行含表头） | `tests/ttk/ttk_kernel_lp_norm_reduce.csv` |
| 设计池对账 | **双向差集空** | 设计池 `tests/st/testcases/` L0 46 + L1 606 + L2 9 = 661，与 CSV 661 行一一对应（池→CSV 缺失 0，CSV→池 多出 0） |
| 分批构成 | 迭代一 9 + 迭代二 193 + 迭代三全量追加 459 | 与 TEST.md §12.3 声明一致（原 202 行字节级保留 + 追加 459 = L0 24 + L1 430 + L2 5） |
| 启用执行 | **657 / 657，缺口 0** | 启用 657（= L0 46 + L1 606 + L2 #5-#9）全部实际执行（执行集与启用集双向差集空），正常功能行 652/652 PASS |
| 禁用留档 | 4 | `lp_norm_reduce_L2_exproerr_*_b4/b5/b7/b7x`（空 Tensor × ±inf 预期报错 `attribute_value_out_of_range`，L2 #1-#4），TTK kernel 模式无 error 断言字段，按 §12.4② 以 `is_enabled=False` 留档，报错断言由 arch35 tiling UT 看护（§4，`tiling_empty_input_inf_error_domain` 等 PASS），不算缺口 |
| 预期契约拒绝证据行 | 5 | L2 #5-#9（int32/fp64/rank9/y-dtype/y-shape）启用执行，4 例按预期被拒 + #9 已知边界（§2），报错机制与 §6.3 逐例吻合 |

**任务输入口径勘误**: 任务描述"661 行 = 表头 + 启用 657 + 禁用 4"中"表头 +"为口径笔误（1+657+4=662≠661）；实测与 TEST.md §12.3 正式口径均为**661 数据行（不含表头）= 启用 657 + 禁用 4**，文件含表头共 662 行。本次复跑按 657 条启用全执行判定，覆盖无缺口。

## 6. 环境观察项（不影响本次判定）

1. **NPU 0 健康告警**: `npu-smi` 显示 Health=Alarm（Error Code 8C4BA00C，driver_kernel / General Software）。设备可访问、执行前无占用进程，本次 657 例真机执行与精度比对全部正常（与 iter1/iter2 验收时同一告警，持续观察项），告警未构成阻断；建议后续跟进驱动侧告警清除情况。
2. **执行通道**: vendor 正规部署（`tmp/ttk_env_vendor.sh`，`$CANN/opp/vendors/custom_nn`），custom 通道（`ttk_env_iter1.sh`）已废弃——custom 后加载会盖掉 vendor 登记（ascendc-ttk-devops 踩坑 29）；本次复跑同进程 source vendor 环境，binary hash 与历次完全一致。

## 7. 结论

- **iter3 最终验收通过**: PLAN iterations[3].acceptance 两项均满足——
  - ut: UT 全覆盖且无回归（35/35 独立复跑 = infershape 25 + arch35 tiling 10，与 iter2 验收及 A2 汇合三方一致）
  - st: 全部必需用例已执行（657/657 启用全执行；正常功能行 652/652 = 100% PASS；4 例 L2 预期契约拒绝与 §6.3 逐例吻合、L2 #9 为 TTK kernel 模式已知边界（GEIR 层看护）；容差按 spec.yaml numerical_tolerance 口径逐行对账 0 不符）
- 独立复跑与汇合验证**逐例一致（10 关键列 6570 项 0 差异；652 正常行 PASS + 4 预期拒绝形态一致）**，ST 通过率 100%（正常功能行），黑盒 CSV 覆盖缺口 0（661 行对账双向差集空；4 禁用为设计内报错档；#5-#9 启用为预期契约拒绝证据行）
- 迭代一 9 条 + 迭代二 198 条回归全 PASS，10 关键列与 iter1/iter2 结果三方 0 差异，无回归
- 真实 NPU 单 case 调试未覆盖任何主证据（全部结论来自本次 657 例全量批跑）；golden 与容差零改动；本次验收未执行任何 git 操作

## 8. 证据文件

| 文件 | 内容 |
|---|---|
| `tests/reports/ttk_kernel_iter3_accept_rerun_result.csv` | **本次验收独立复跑** TTK kernel binary-only 结果（657 条，precision/bin_match/tiling 等列） |
| `tests/reports/ttk_kernel_iter3_accept_rerun_run.raw.log` | 本次验收独立复跑原始全量日志（38774 行：golden 加载、vendor 通路、BINARY_MATCH、BIN_GOLD 判定、L2 #7 报错链、TTK Summary 653/657） |
| `tests/reports/ttk_kernel_iter3_accept_rerun_run.log` | 本次验收独立复跑裁剪版日志（1451 行，与历次入库口径一致） |
| `tests/reports/ut_rerun_iter3_acceptance.log` | 本次验收 UT 复跑（ctest 2/2 + gtest 用例级 35/35 PASSED） |
| `tests/reports/ttk_kernel_iter3_result.csv` / `ttk_kernel_iter3_run.log` / `ttk_kernel_iter3_run.raw.log` | 汇合验证 TTK 结果与日志（一致性比对基线，未被覆盖） |
| `tests/reports/ttk_kernel_iter3_analysis.txt` / `ttk_kernel_iter3_crossrun_check.txt` | 汇合验证分析（矩阵/边界族/分诊）与跨迭代无回归对账 |
| `tests/reports/iter3-integration-report.md` | 汇合验证报告（✅通过） |
| `tests/reports/ttk_kernel_iter2_result.csv` / `ttk_kernel_iter1_result.csv` | 历次迭代结果（回归对账基线，未被覆盖） |
| `tests/ut/test-report.json` | A2 UT 报告（passed, 35/35） |
| `tests/ttk/ttk_kernel_lp_norm_reduce.csv` | 黑盒用例 CSV（661 数据行，B 任务资产） |
| `tests/st/testcases/lp_norm_reduce_{l0,l1,l2}_test_cases.csv` | 设计池（L0 46 + L1 606 + L2 9，覆盖对账来源） |
| `tests/assets/golden.py` | golden 插件（`__golden__` kernel 路由，零改动） |
| `docs/spec.yaml` / `docs/PLAN.md` / `docs/TEST.md` | L0 契约 / 迭代计划 / 测试设计（验收标准、§6.3 预期拒绝口径与 §12.3 分批映射来源） |
| `tmp/ttk_env_vendor.sh` | 固化环境脚本（vendor 通道，本次复跑同款环境） |
