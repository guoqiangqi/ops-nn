# lp_norm_reduce 迭代 3 ST 全量批次执行报告（B 轨道）

- **日期**: 2026-09-06
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，GEIR-only 无 aclnn）
- **任务**: PLAN.md iterations[3].wave1.b —— C++ 全量用例：ST 全量（spec boundary_conditions 全部 case + extreme_inputs 全部 case + 正常 shape 全组合，容差按 numerical_tolerance 验收）+ GEIR 静/动态图样例运行
- **执行人**: 测试工程师（Test Development Agent）
- **真机环境**: 本机 Ascend950PR（NPU 0，Mode: ASCEND_ONBOARD），CANN cann-9.2.0；**vendor 通道**（`tmp/ttk_env_vendor.sh`，`$CANN/opp/vendors/custom_nn`，custom 通道关闭）

**状态**: ✅通过（正常功能行 L0+L1 全量 652/652 = 100.00%；4 例 FAIL 均为 L2 预期契约拒绝行，机制与设计口径逐例吻合；真失败 0；GEIR examples 正式样例双腿 10/10 + probe 双腿 8/8 + 显式矩阵 16/16）

**验收摘要**:
| 验收项 | 结果 | 详情 |
|-------|------|------|
| CSV 扩全量 | 通过 | 661 行 = L0 46 + L1 606 + L2 9 设计池**一一对应**（双向差集空）；`ttk list` 661 raw 全解析 / 657 列出 / 4 禁用；`--validate` **657/657 valid, 0 invalid**（§2） |
| ST 全量通过率 | 通过 | **653/657（99.39%）**；其中正常功能行（L0+L1 全量 652 条）**100.00% PASS**；4 FAIL = L2 #5/#6/#7/#8 预期契约拒绝（§5.2 分诊：拒绝机制与 TEST.md §6.3 预期逐例吻合） |
| 精度容差 | 通过 | 全部按 spec `numerical_tolerance.per_dtype` 验收（fp16 1e-3 / bf16 5e-3 / fp32 1e-4 混合容差）；实测 mare TOP1 仅 1.09e-06（fp32 阈值 1.22e-4 的 1/112），560/577 例 mare=0 |
| spec 边界/极端全覆盖 | 通过 | boundary 17 case + extreme 5 case 全锚定族 0 FAIL；b8c 全 6 组合（3 dtype × ±inf）、epsilon 变体 12、vinf ±inf 必现 4、group 两阶段 16M 1 例均 PASS（§5.4） |
| 回归 | 通过 | 迭代一/二 198 条同 case 全部包含且 PASS；10 个关键列（precision/bin_kernel/tiling_key/block_dim/…）与 iter2 结果**逐例 0 差异**（§6） |
| GEIR 静/动态 | 通过 | **examples 正式样例双腿 10/10**（static 5/5 + dynamic 5/5，InferShape/InferDataType 显式断言全对，max_abs_err=0.000000，§7.1）+ probe 双腿 8/8 + 显式动静矩阵 16/16（§7.2） |

---

## 1. 全量批次构成与 provenance（TEST.md §12.3 迭代三批次映射）

`tests/ttk/ttk_kernel_lp_norm_reduce.csv` 由迭代二 202 行扩展为 **661 行全量批次**（原 202 行字节级保留，追加 459 行）：

| 来源 | 池 | 已在（iter1/iter2） | 本批新增 | 合计 |
|---|---|---|---|---|
| L0 门槛 | 46 | 22 | 24 | 46 |
| L1 功能 | 606 | 176 | 430 | 606 |
| L2 异常 | 9 | 4（禁用） | 5（启用，预期契约拒绝证据行） | 9 |
| **合计** | **661** | **202** | **459** | **661** |

- **启用 657 / 禁用 4**：禁用 4 条 = L2 #1-#4（空 Tensor × p=±inf tiling 期报错档，`is_enabled=False` 留档；TTK kernel 模式无 error 断言字段——iter2 已核对 TestcaseOp 全字段表，报错断言由 arch35 tiling UT 看护（`tests/reports/ut_rerun_iter2_acceptance.log` 35/35，`tiling_empty_input_inf_error_domain` GRAPH_FAILED 断言 PASS），remark 已注明依据。
- **L2 #5-#9 启用**为预期契约拒绝证据行（TEST.md §12.2"执行报错=通过"口径），remark 显式标注 `预期契约拒绝, TTK FAIL/报错即预期证据`。
- 新增行 provenance 记录于 remark（`iter3全量: <语义>; 源=L0/L1/L2#行号`），生成器 `tmp/gen_iter3_fullbatch.py` 可复现。
- 容差列与 spec 一致性：启用-非预期报错行 652 条逐行对账 fp16 `((0.001,0.001),)` / bf16 `((0.005,0.005),)` / fp32 `((0.0001,0.0001),)`，absolute_precision=0.001，**0 不符**；L2 #5/#6/#8/#9 容差列按设计池原始口径为空（预期被拒，到不了精度比对）。

## 2. CSV 解析校验（证据：`tests/reports/ttk_csv_validate_iter3.log`）

| 校验 | 结果 |
|---|---|
| `ttk list`（官方解析入口） | **661 raw 全部解析**；657 列出；4 条 disabled 跳过（日志逐条点名） |
| `ttk kernel --validate` | **657 total, 657 valid, 0 invalid — All testcases passed validation**（vendor 通路，含 SOC 门禁通过；对照 iter2 当时裸 CANN 环境为 SOC_NOT_SUPPORT 环境态） |
| 字段级 | 661 行 14 列全解析无溢出；执行集无重名 |
| 设计池 ↔ 执行集对账 | L0 46/46、L1 606/606、L2 9/9 **一一对应，双向差集空** |
| C-MAN-001（y.dtype=x.dtype） | 0 不符（L2 #8 为预期违反锚定行，豁免） |
| C-MAN-002（输出 shape = reduce_shape） | 655 行独立复算，唯一"不符" = L2 #9（预期 shape 违反锚定行） |
| 0 维输入 `((),)` | 16 行均在列（b2 ×3 + 0d rank 变体，iter2 联调结论持续有效） |
| 特殊数据范围 | 定值 2.5×7 / 1.5×4 / -2.5×4 / 2.0×10、全零×7、NaN 必现×4、±inf 必现×4、fp16 上溢 60000×2 全在列 |

## 3. 真机执行（主证据）

- **执行窗口**: 2026-09-06 07:58:29 – 08:18:57（约 20.5 分钟，657 例，rc=0）
- **执行命令**（与 iter2 验收口径一致，binary-only 验收形态，只信 BIN_* 列）:

```bash
source .../lp_norm_reduce/tmp/ttk_env_vendor.sh     # vendor 正式通路（custom 通道关闭）
cd .../ops-test-kit
python3 -m ttk kernel -i .../tests/ttk/ttk_kernel_lp_norm_reduce.csv \
    --plugin .../tests/assets/golden.py \
    -d=false -b=release --pc=1 --run 1 --warmup false --seed 42 \
    -o .../tests/reports/ttk_kernel_iter3_result.csv
```

- **TTK Test Summary**: Total 657 / PASS 653 / FAIL 4 / SKIP-NA 0 / **PassRate 99.39%**
- **golden 通路**: 日志确认 `Loaded custom golden: kernel.lp_norm_reduce from .../tests/assets/golden.py`（--plugin 显式加载生效；golden.py 未改动）
- **日志异常扫描**: 全程仅 12 条 error/traceback 行，全部属于 L2 #7（rank 9）单点——tiling `get input shape failed` → `OPTILING_FAILURE`，**即该行预期契约拒绝机制本身**，无其他异常
- **`STATUS: FAIL` 列说明**: 仅由 profiling cycle 决定（msprof 未采集，BIN_PERF: UNKNOWN），与精度无关；精度判读以 `PRECISION_STATUS`/`BIN_GOLD` 为准（ascendc-ttk-devops 踩坑 21，沿 iter1/iter2 口径）

## 4. 结果统计（证据：`tests/reports/ttk_kernel_iter3_analysis.txt`）

### 4.1 总体

| 口径 | 数值 |
|---|---|
| 启用执行 | 657/657（无缺口、无 SKIP） |
| 正常功能行（L0 46 + L1 606） | **652/652 PASS = 100.00%** |
| L2 预期契约拒绝行 | 5 条：4 FAIL（=预期证据）+ 1 PASS（#9，见 §5.3 专项） |
| 真失败（precision-troubleshooting 联合判据） | **0** |

### 4.2 dtype × 分支矩阵（正常功能行 652 条，21 格无空格）

| 分支 | fp16 | fp32 | bf16 | 合计 | FAIL |
|---|---|---|---|---|---|
| P_INF | 41 | 18 | 18 | 77 | 0 |
| P_NINF | 22 | 11 | 19 | 52 | 0 |
| P0 | 27 | 22 | 11 | 60 | 0 |
| P1 | 31 | 20 | 24 | 75 | 0 |
| P2（含默认） | 45 | 39 | 36 | 120 | 0 |
| P3 | 25 | 20 | 25 | 70 | 0 |
| P_OTHER（4/-1/-2） | 78 | 63 | 57 | 198 | 0 |
| **合计** | **269** | **193** | **190** | **652** | **0** |

### 4.3 spec 边界/极端锚定族（22 族 0 FAIL）

b1(reduce轴长1)×3、b2(0维标量)×3、b3(全空sum→0)×3、b6(归约维空→0)×3、b8(非归约维空→空输出)×3、**b8c(非归约维空×±inf→空输出，全 6 组合)**、b9(负轴)×3、b10(keepdim)×3、b11(axes空全轴)×3、b12(P_INF=2.5)×4、b13(P_NINF=2.5)×3、b14(P0计数=4.0)×4、b15(P1=10.0)×4、b16(P3=16.0)×4、b17(负p=2.0)×3、e1(NaN传播)×4、e2(全零→0)×4、e3(负p含0→+inf)×3、e4(fp16上溢60000→+inf)×2、e5(重复axes去重=12.0)×3、epsilon变体×12、vinf(±inf必现)×4 —— **全部 PASS**。

### 4.4 规模/路径分布（0 FAIL）

常规 618、多核 100×100 12、大 A 多核 128×512 11、大 R 分载 64K 11、group 分载 1M 4、**group 两阶段 16M（[1,2^24]，DESIGN §3.5 锚点）1** —— 全部 PASS。

### 4.5 binary / tiling / 精度裕度

| 项 | 数值 |
|---|---|
| bin_compile_s | **BINARY_MATCH 654**（真实命中部署 .o；3 例 BINARY_MATCH_FAILURE = L2 #5/#6/#8 预期拒绝） |
| per-dtype binary | fp16 `5d9db20e…`×271（含 #7/#9）、bf16 `6a062d0b…`×190、fp32 `8dc2c84d…`×193 —— **hash 与 iter1/iter2 完全一致**（源码未变） |
| tiling key 多样性 | **50 个**不同 key（iter2 为 18，全量池分载/group/多轴形态充分展开） |
| block_dim | 1×609 / 54×19 / 56×11 / 2×6 / 12×3（大 A / 空 batch / group 用例多核分派生效） |
| memory_oob_status | **657/657 PASS**（无内存越界） |
| mare（stat_rel_err） | 560/577 例 = 0；TOP1 = 1.09e-06（`L1_fp32_pm2_2d_128x512_ax0_218`，fp32 阈值 1.22e-4 的 1/112）；TOP2/3 亦为 128×512 大 A fp32 求和类（≈5e-7），全部远优于阈值 |
| 空输出用例 | 11 条 BIN_GOLD=100%（b8/b8c 空集对空集匹配，沿 iter2 口径 PASS） |
| bin_tiling_time_us | 11~313 us 真机实测正常 |

## 5. 失败明细与分诊（4 条，全部为预期契约拒绝；真失败 0）

### 5.1 分诊口径

- **预期契约拒绝**（TEST.md §6.3 / §12.2"执行报错=通过"）：L2 行设计目标即被契约拒绝，TTK FAIL/报错即预期证据。
- **真失败判据**（precision-troubleshooting 联合判据，禁止改容差/golden 迎合）：golden 有限 AND 超过 1% 元素满足 `|g-o| > atol + rtol*|g|`。

### 5.2 四条 FAIL 逐例（拒绝机制与设计预期精确吻合）

| 用例 | 预期（TEST.md §6.3） | 实测拒绝机制 | 判定 |
|---|---|---|---|
| L2 #5 `int32_p2_2d_ax1_005` | 契约外 dtype int32 → 类型检查报错 | `BINARY_MATCH_FAILURE`（simplified_key `int32,ND/int32,ND` 无部署 binary） | ✅符合预期 |
| L2 #6 `fp64_p2_2d_ax1_006` | 契约外 dtype float64 → 类型检查报错 | `BINARY_MATCH_FAILURE`（`float64,ND/float64,ND`） | ✅符合预期 |
| L2 #7 `fp16_p2_9d_full_007` | rank 9 超契约域 rank_range [0,8] → 被拒绝 | binary 匹配后 **`INVALID_TILING`**（tiling `ReduceOpTmpl get input shape failed` → `OPTILING_FAILURE`，日志唯一 traceback 即此） | ✅符合预期 |
| L2 #8 `fp16_p2_2d_ax1_008` | y dtype=fp32 ≠ x fp16 → 契约红线拒绝 | `BINARY_MATCH_FAILURE`（io dtype pattern `float16,ND/float32,ND` 无 binary） | ✅符合预期 |

### 5.3 L2 #9 专项（PASS，非算子错误——TTK kernel 模式已知边界）

- **现象**: `fp16_p2_2d_ax1_009`（y 声明 (3,)，InferShape 推导 (2,)）实测 `precision_status=PASS`（bin_gold=PASS，mare=0.0）。
- **机制**（日志实锤）: `output_generation.py:360 [WARNING] Golden shape (2,) not match with testcase shape (3,), replacing...` —— TTK kernel 模式按**声明 shape** (3,) 分配输出 buffer（data_output_size_b=6），kernel 写入正确 (2,) 结果，golden 被框架**替换**为声明 shape 后比对 → PASS。**TTK kernel 直调路径不经过 GE 图编译层，"声明输出 shape ≠ InferShape 推导"的契约检查在该模式下不存在**（与 iter2 已闭环的"TTK kernel 无 error 断言字段"同类边界，TEST.md §12.4②）。
- **结论**: kernel 自身计算正确（mare=0.0，值与 golden 逐位一致）；该场景的报错证据属 **GE 图层**，由 GEIR 样例承接（4.1 examples 阶段构图断言可补充；当前 probe_geir_dyn 已看护 InferShape 推导正确性本身）。**未改任何容差/golden**，如实记录。

## 6. 跨迭代一致性与回归（证据：`tests/reports/ttk_kernel_iter3_crossrun_check.txt`）

iter3 结果 vs iter2 结果（同 seed=42，198 条同 case）：

- **10 个关键列逐例 0 差异**: precision_status / bin_kernel_name / bin_tiling_key / bin_block_dim / bin_workspaces / input_shapes / attributes / input_dtypes / precision_tolerances / absolute_precision —— 迭代一 9 + 迭代二 189 全部 PASS 无回归，binary hash 一致。
- **precision_metrics 193/198 逐字节一致**；5 例仅 mare 在 ~1e-7 与 0 间翻转（均 PASS，裕度 >1000×）——TTK 输入生成与用例池共享 numpy RNG 流，池规模/顺序不同（202→661 行）导致个别用例随机输入移位（ascendc-ttk-devops 踩坑 31：`--seed` 不保证跨池输入逐例一致）。**非算子确定性问题**：op 级 determinism（同输入 bitwise 可复现）由 UT batchInvariant 断言 + iter2 同池两次独立执行 0 差异看护；本次 193/198 逐字节一致为额外强证据。

## 7. GEIR 静/动态图样例运行

### 7.1 examples 正式样例（主证据，A1-Main 已落地 → 测试执行侧复跑）

- **A1-Main examples 于本迭代执行期间落地**（`examples/test_geir_lp_norm_reduce.cpp` + arch35 副本 + CMakeLists，A1 侧自测报告 `tests/reports/iter3-examples-report.md`）→ 按任务指令"等 examples 落地后执行"，测试执行侧 **g++ 直编 + 真机复跑双腿**（vendor 通道，同进程 source `tmp/ttk_env_vendor.sh`，2026-09-06）：
  - **static 腿**: 5/5 PASS（axes={[],[-1],[0]} × keepdim 两态 × rank {2,3}，FP16 atol=rtol=1e-3，**max_abs_err=0.000000**）
  - **dynamic 腿**: 5/5 PASS（desc 全 -1 + `ge.compile_dynamic_mode=1`）——**InferShape/InferDataType 显式断言全对**（0 维标量输出 / [1,1] / [2] / [2,1] / [1,3,4]），这是算子自身 InferShape/InferDataType 唯一的端到端看护点（动态图把 desc 全置 -1）
  - 合计 **10/10 PASS**，证据 `tests/reports/ttk_geir_examples_iter3_run.log`
- **过程记录（环境坑，如实留档）**: 首次执行双腿 0/5 报 `Unsupported_Operator(EZ3003)`——排查为**跨工具调用 shell 环境不持久**，`ASCEND_OPP_PATH` 残留系统 CANN 9.1.0（无 vendor 包）；同进程显式 source vendor 环境后双腿 10/10 全过。属执行侧环境失误，非样例/算子问题；后续 examples 复跑务必同进程 source vendor 环境（样例文件头已注明运行前置）。

### 7.2 probe_geir_dyn 双腿（补充证据，InferShape 规则全形态覆盖）

- `bash probe/probe_geir_dyn/run.sh`（vendor 正式通路，2026-09-06）：
  - **Part 1 TTK geir 双腿**: 8/8 **PassRate 100.00%**（CST_GOLD + DYN_GOLD 全 PASS；axes={[],[-1],[1],[0]} × keepdim={false,true} × rank={2,3}，比 examples 多覆盖 axes=[1] 正轴等价性对照）
  - **Part 2 显式动静一致性矩阵**: 8 场景 × {const, dynamic} = **16/16 PASS**，动态图（desc 全 -1）InferShape/InferDataType 推导与静态**逐项一致**，且 8 场景动静输出 **bitwise 一致**（确定性归约）
- **证据**: `probe/probe_geir_dyn/reports/{ttk_geir_dyn_result.csv, ttk_geir_dyn_run.log, explicit_shape_matrix.md, explicit_logs/}`；**iter2 probe 原始证据已归档** `probe/probe_geir_dyn/reports_iter2_archive/`（未覆盖丢失）。

## 8. 验收对照（PLAN iterations[3].wave1.b scope 逐项）

| scope 项 | 落实 |
|---|---|
| spec boundary_conditions 全部 case | b1-b17 + b8c 全锚定族执行 0 FAIL（§4.3）；报错档 b4/b5/b7/b7x 留档禁用（UT 看护） |
| extreme_inputs 全部 case | e1-e5 全 PASS（§4.3） |
| 正常 shape 全组合 | L0 46 + L1 606 全量执行 652/652 PASS（rank 0-8、axes 14 形态、keepdim 两态、group/分载/多核路径，§4.2/§4.4） |
| 容差按 numerical_tolerance 验收 | per_dtype 逐行对账 0 不符；实测误差远优于阈值（§4.5） |
| GEIR 静/动态图样例运行 | examples 正式样例双腿 10/10（static 5/5 + dynamic 5/5，InferShape/InferDataType 看护）+ probe 双腿 8/8 + 显式矩阵 16/16（§7） |

## 9. 环境观察项（不阻断）

1. **NPU 0 健康告警**: Health=Alarm（Error Code 8C4BA00C，driver_kernel）——iter1/iter2 起持续存在的已知观察项，本次 657 例真机执行 + GEIR 全部正常，告警未构成阻断。
2. L2 #9 的 GE 层报错证据缺口：examples 已落地并执行（§7.1），当前样例看护 InferShape/InferDataType 推导正确性，尚未覆盖"声明输出 shape 与 InferShape 不符 → GE 编译报错"构图断言（§5.3）；建议后续版本补一条该形态的样例场景或在 4.1 阶段补充。

## 10. 新增/变更文件清单

| 文件 | 类型 | 说明 |
|---|---|---|
| `tests/ttk/ttk_kernel_lp_norm_reduce.csv` | 扩展 | 202 → **661 行全量批次**（原行字节级保留，追加 459 行） |
| `tests/reports/ttk_kernel_iter3_result.csv` | 新增 | 真机全量执行结果（657 条） |
| `tests/reports/ttk_kernel_iter3_run.raw.log` / `..._run.log` | 新增 | 原始日志 / 过滤日志（golden 加载、Summary 99.39%） |
| `tests/reports/ttk_csv_validate_iter3.log` | 新增 | CSV 校验证据（list/validate/字段级语义级对账） |
| `tests/reports/ttk_kernel_iter3_analysis.txt` | 新增 | 分维度统计与失败分诊 |
| `tests/reports/ttk_kernel_iter3_crossrun_check.txt` | 新增 | 跨迭代一致性核对（198 同 case 0 差异） |
| `tests/reports/ttk_geir_examples_iter3_run.log` | 新增 | examples 正式样例双腿执行日志（10/10 PASS，含 EZ3003 环境坑记录） |
| `tests/reports/iter3-st-development-report.md` | 新增 | 本报告 |
| `tmp/gen_iter3_fullbatch.py` / `tmp/analyze_iter3_result.py` / `tmp/run_iter3_fullbatch.sh` | 新增 | 生成器 / 分析脚本 / 执行脚本（可复现） |
| `probe/probe_geir_dyn/reports/*` | 更新 | GEIR 双腿新一轮证据（8/8 + 16/16） |
| `probe/probe_geir_dyn/reports_iter2_archive/` | 新增 | iter2 probe 证据归档 |
| `docs/TEST.md` | 更新 | v1.4 修订记录（迭代三批次执行记录） |

**未执行任何 git 操作；未修改 golden.py 与任何容差。**
