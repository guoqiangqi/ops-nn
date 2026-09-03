# L2Normalize 迭代二测试工程师验收报告（最终迭代）

| 项目 | 内容 |
|------|------|
| 日期 | 2026-09-03 |
| 迭代 | 2 / 共 2（**最终迭代**，PLAN.md `iterations[2]`，goal：策略整合与全覆盖；iteration_count=2，无后继迭代） |
| 验收标准（PLAN iterations[2].acceptance） | ut = "全分支 UT 覆盖且无回归"；st = "全部必需用例已执行" |
| 算子 | l2_normalize（norm/l2_normalize，Ascend 950PR / arch35 / DAV_3510，RegBase 路线） |
| 验收方式 | C++ 原生测试快速验证（无 NPU 通路）：x86 host gtest + Mock 管线 + cannsim 仿真；**汇合轮三链全量证据复用 + 本轮抽检复跑交叉核验** |
| 设备状态 | 实机 Ascend950PR NPU **Alarm**（8C4BA00C / bus 0000:E1:00.0）且用户明示暂不使用 NPU —— NPU e2e 不可执行，如实标注 pending，不冒充（issues/issue_20260902_npu-health-alarm_01.md） |
| 汇合输入 | tests/reports/iter2-integration-report.md（✅通过：UT 72/72；Mock 703；cannsim 33/33；迭代一 85/85 无回归；629/629 case_id 全覆盖） |

**状态**: ✅通过

**验收摘要**:

| 验收项 | 结果 | 详情 |
|-------|------|------|
| 用例覆盖 | 通过 | 覆盖率: 100%——629/629 注册用例（四级 CSV 真值源：L0 30 + L1 576 + L2 14 + probe 9）在 Mock 机器证据中 case_id 全留痕；**本轮独立脚本复核 missing=0、非 PASS/登记=0、多余记录=0**（不依赖汇合轮文字结论） |
| ST通过率 | 通过 | 通过率: 100%（Mock 断言用例 620/620：正向 606/606 + 负向 14/14 按预期错误码拒绝；probe 9/9 治理登记为 spec `pending_device_probe` 规定的完备执行形态；cannsim kernel 级 33/33：matched_ratio 全 1.000000、det 3/3 bitwise） |
| 回归测试 | 通过 | 通过率: 100%——迭代一 85/85 基线全部维持：UT 47/47（文件零改动，本轮 72 条全量中原样 [OK]）；Mock L0 30/30 + fp16 子集 20/20（本轮复跑确认）；cannsim 迭代一派发 20 条 → 20/20 PASS（其中 12 条由 SKIP/排除**升级为实际执行**，证据升级非回归） |
| 黑盒CSV覆盖 | 通过 | 期望: 629（CSV 注册），执行: 629（Mock 机器留痕 703 条记录全覆盖：管线 606 + 负向 14 + probe 登记 9 + fixture 对拍 74），路由验证: 33（cannsim kernel 级全路由 × 双 dtype + det 双跑，本轮抽检 18 条复验一致），缺口: 0 |

**关键指标**:
- 总用例数: 701（UT 72 + ST 注册 629；另 cannsim kernel 级 33 条为 ST 用例的 kernel 级深化、fixture 对拍 74 条为 golden 侧交叉验证——case_id 与管线记录重叠，不重复计数；Mock 机器记录合计 703 条）
- 通过数: 701（ST 620 断言 PASS + 9 probe 治理登记 + UT 72 PASS）
- 失败数: 0
- 通过率: 100%（已执行/登记用例口径；pending 项均为"不可执行/治理登记"类，非失败，见 §4）
- 累计通过率（迭代一基线 + 迭代二全量）: 100%，无回归

**运行环境与证据等级**:

| 验证项 | 证据等级 | 规模 | 结果 | NPU 实测 |
|--------|----------|------|------|----------|
| UT（tiling 全分支 + infershape） | **x86 host gtest**（CANN 9.2.0） | 72/72 | ✅（行覆盖 99.7%/90%、函数 100%/100%，lcov tracefile 口径） | 不适用（host 纯逻辑） |
| ST golden 链路（正向 + 负向 + 登记 + 对拍） | **Mock 管线**（CPU FP64 golden + 混合容差，零 CANN/NPU 依赖） | 703 条记录 | ✅（694 PASS + 9 REGISTERED） | 否（golden 链路自证） |
| ST kernel 仿真（主线 kernel 零拷贝 × 全路由 × 双 dtype） | **cannsim 仿真**（camodel ESL，Ascend950PR_9599，指令级） | 33/33 | ✅（ratio 全 1.0；det 3/3 bitwise） | 否（pending） |
| A1-Main 整合（编译/打包/变体核/冒烟） | 构建产物 + cannsim 冒烟（INTEGRATION_REPORT.md 既有证据） | 13/13×3 轮 | ✅ | 否（pending） |
| ST NPU e2e（GE IR registry invoke，`run.sh --real`） | — | 0 条 | 不可执行（设备 Alarm + 用户指令暂不使用 NPU） | **pending** |

> 证据等级声明：本轮全部 kernel 级数值证据来自 cannsim 指令级仿真与 host gtest / Mock 管线，均非 NPU 实测，仿真/Mock 不冒充 NPU 实测。

---

## 1. 证据来源与验收策略（按任务约定：复用汇合轮 + 必要抽检）

汇合验证（iter2-integration-report.md，今日 12:46–14:25）已完成三链**全量**复跑且结果一致，本轮按任务约定**复用汇合轮全量证据**，叠加**抽检复跑交叉核验**，避免第三次全量执行：

| 链 | 汇合轮全量证据（复用） | 本轮抽检复跑（2026-09-03 15:33–15:43） | 一致性判定 |
|----|----------------------|----------------------------------------|-----------|
| UT | 重建+gtest 72/72（12:46 产物，iter2_acceptance_ut_gtest_rerun.log） | 直跑同产物 `--gtest_filter='*L2Normalize*'` → **72/72 PASSED**（9 ms） | ✅ 一致 |
| ST Mock | 全量 703 条，重生成 JSON 与主轮 MD5 逐字节一致（12:46，iter2_acceptance_st_mock_run.log） | **全量复跑** `bash run.sh --mock` exit 0，七段式全过；重生成 JSON **第三次**与归档 MD5 一致（`d5c2fbdaf7cdcc535519c69a4b359658`） | ✅ 逐字节一致（确定性可复现） |
| cannsim | 33 条逐 case 与主轮数值一致（14:19，iter2_acceptance_cannsim_direct_invoke.log；L0_007 瞬时 SIGKILL 同会话重试 PASS） | 抽检 18 条：`_tk_` 全路由 × 双 dtype 15 条 + `_det_` 确定性 3 条，全部 PASS；status/binary/ratio/maxAbs 与主证据对应记录**逐项一致** | ✅ 数值一致（抽检文件独立落盘，未触碰主证据） |

产物时效性核验（本轮）：UT 二进制（12:46）新于全部 UT 源（≤12:39）与 op_host 源（≤10:17）；直调二进制（12:46–12:47）新于全部 op_kernel 源（`find -newer` 为空）——无陈旧产物，抽检结果有效代表当前源码。

## 2. 本轮抽检复跑明细

### 2.1 UT gtest 直跑 → ✅ 72/72

```
[==========] 72 tests from 2 test suites ran. (9 ms total)
[  PASSED  ] 72 tests.        # L2NormalizeTiling 66 + L2NormalizeInferShape 6
```

### 2.2 ST Mock 全量复跑（`bash tests/st/run.sh --mock`）→ ✅ exit 0

| 环节 | 结果 |
|------|------|
| [1] CPU Golden 自测 | ALL PASS（10 组，含 eps 位置红线判别式 / 负轴转正 bitwise / fp16 位型往返） |
| [2] 独立参考对拍（numpy FP64） | 74/74 通过 |
| [3] 比较器健全性 | 4/4（防永真） |
| [4] L0 管线 | 30/30 通过；**迭代一验收子集（float16）20/20** |
| [5] L1 全量 golden 链路 | 576/576 通过（det 双跑 3/3 bitwise；dyn typical 5；xt1 零断言 2/2） |
| [6] L2 负向 | 14/14 按预期错误码拒绝（axis 越界 / rank 0 与 9 / dtype 拒绝）+ 606 正向对照全接受 |
| [7] probe 治理登记 | 9/9 仅登记（is_enabled=0，spec 治理红线） |

可复现性硬证据：重生成 `build-mock/iter2_mock_results.json`（703 条）与归档 `tests/st/results/iter2_mock_results.json` MD5 一致——同 fixture 确定性种子下第三次独立全量运行**逐字节一致**。

### 2.3 cannsim kernel 级抽检（复用已核验二进制，`--json-out` 独立落盘）→ ✅ 18/18

- `_tk_` 路由抽检 15 条：AR×5（fp16 2/fp32 3）、ARA_STRIDED×3、AR_SPLIT_D×2、ELEWISE×3、MULTI_SEG×2 —— **5 路由 × 双 dtype 全覆盖**，全部 PASS（ratio=1.000000，maxAbs 均远小于 limit）；
- `_det_` 确定性抽检 3 条：`determinism_repeat_bitwise=true` 3/3；
- 与主证据（`iter2_kernel_results.json` 33 条）逐项交叉比对：status / binary / matched_ratio / max_abs_error **18/18 完全一致**。

### 2.4 629 条 case_id 全覆盖独立复核（本轮脚本核验）→ ✅

以 `tests/st/testcases/` 四级 CSV（`testcase_name` 列）为真值源，对 Mock 机器证据逐 case_id 比对：

```
注册用例总数: 629 {'l0': 30, 'l1': 576, 'l2': 14, 'probe': 9}
missing=0  非PASS/登记=0  多余=0
状态构成: l0 PASS×30  l1 PASS×576  l2 PASS×14  probe REGISTERED×9
```

## 3. 验收标准逐项判定（PLAN.md iterations[2].acceptance）

| acceptance 判据 | 证据 | 判定 |
|----------------|------|------|
| ut：**全分支 UT 覆盖** | 6 个 TilingKey（EMPTY/ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG）全部有参数级深度用例（判定表路由 10 + MULTI_SEG 全字段/成本模型/分组切分 14 + ARA/AR_SPLIT_D dtype 泛化 4 + 既有合轴/拒绝/eps 族）；infershape 三函数 6 条；覆盖率 tiling 99.7% 行 / 100% 函数、infershape 90% 行 / 100% 函数（≥80% 门槛；未覆盖 3 行为数学不可达/faker 不可构造防御分支，ut_iter2_op_host_summary.md 留痕） | ✅ |
| ut：**无回归** | 迭代一 47 条 + A1 新增 12032 守卫 1 条在 72 条全量中原样通过（UT 文件零改动仅追加）；本轮直跑复核一致 | ✅ |
| st：**全部必需用例已执行** | ① 606 正向 golden 链路全执行；② 14 负向错误码断言全执行（+606 正向对照防误拒）；③ probe 9 条按 spec `pending_device_probe` 治理规则仅登记（"登记"即该级完备执行形态，`normative_result=unset` / `automatic_golden_generation=forbidden`）；④ cannsim kernel 级 33 条（全路由 × 双 dtype + det 双跑）；⑤ case_id 机器留痕齐备（703+33 条 JSON，本轮独立复核 missing=0） | ✅ |

## 4. Pending 项（非失败，阻断因素均为外部依赖，如实标注）

| # | 项 | 阻断因素 | 恢复动作 |
|---|-----|---------|---------|
| 1 | NPU Real e2e（ST `run.sh --real [--all]`，GE IR registry invoke） | 设备 Alarm（8C4BA00C）+ 用户指令暂不使用 NPU | 设备恢复 → 按 `ascendc-ttk-devops` 部署算子包（产物已就绪：`cann-ops-nn-custom_linux-x86_64.run`）→ 执行回填 |
| 2 | GEIR 动态维 5 条（`dyn_*`） | TTK GEIR 需部署 + 设备 | 部署后 TTK GEIR 模式执行（Mock golden 链路已按 typical shape 覆盖） |
| 3 | TTK kernel 模式跑批（629 行 CSV + golden 插件已就位） | 需部署算子包 + 设备 | 部署后 `ttk kernel` 模式执行 |
| 4 | probe 探测战役 9 条 | 需设备实测 | `is_enabled` 0→1 手动启用；结论经 completion_gate 回写 spec 后方可加断言 |
| 5 | L1 全量 fixture 交叉验证（`--subset all`，606 条 numpy 全量对拍） | 数据量 ~5.5GB，非正确性必需 | 可选补强（curated 44 条结构代表已覆盖全部结构变体） |

> 最终迭代说明：pending 项均登记于 issues/ 与 spec 治理字段，上板路径与交付产物（算子包 / TTK CSV / golden 插件）已就绪，设备恢复后可直接执行回填；不构成本轮验收阻断。

## 5. 证据归档

| 证据 | 落点 |
|------|------|
| 本轮 UT 抽检日志（72/72） | `tests/reports/iter2_acceptance_spotcheck_ut_gtest.log` |
| 本轮 Mock 全量复跑日志（703 条，第三次逐字节一致） | `tests/reports/iter2_acceptance_spotcheck_st_mock_run.log` |
| 本轮 cannsim 抽检日志（18/18） | `tests/reports/iter2_acceptance_spotcheck_cannsim.log`；机器证据 `tests/st/direct_invoke/results/iter2_kernel_spotcheck_{tk,det}.json` |
| 汇合轮三链全量日志（复用主证据） | `tests/reports/iter2_acceptance_{ut_gtest_rerun,st_mock_run,cannsim_direct_invoke}.log` |
| Mock 机器证据（703 条，MD5 三轮一致） | `tests/st/results/iter2_mock_results.json` = `tests/st/build-mock/iter2_mock_results.json` |
| cannsim 机器证据（33/33 + 原始轮 + L0_007 重试） | `tests/st/direct_invoke/results/iter2_kernel_results.json`（+ `_rerun_raw.json`、`iter2_kernel_L0_007_retry.json`） |
| UT 报告（含覆盖率） | `tests/reports/ut_iter2_op_host_summary.md`、`ut_iter2_op_host_full_branch_gtest.log` |
| 汇合验证报告 | `tests/reports/iter2-integration-report.md` |
| 迭代一验收基线（回归对照） | `tests/reports/iter1-acceptance-report.md`（85/85） |
| 用例真值源 | `tests/st/testcases/`（L0/L1/L2/probe 四级 CSV + 覆盖报告 YAML） |
| 精度标准 | docs/TEST.md §6.1（spec `numerical_tolerance.per_dtype`：fp16 rtol=atol=2^-9 / limit 0.1；fp32 rtol=2^-10 / atol=2^-16 / limit 0.01；双门槛 ratio≥0.99 + maxAbs≤limit） |

## 6. 复现命令

```bash
cd /workspace/cannbot-debug/L2Normalize/ops-nn
source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh
# 1) UT（72/72）
bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16
./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*L2Normalize*'
# 2) ST Mock 全量（703 条；生成 direct_invoke 依赖的 fixture）
cd norm/l2_normalize && bash tests/st/run.sh --mock
# 3) cannsim kernel 级（33 条）
bash tests/st/direct_invoke/run.sh
# 4) NPU e2e（pending：设备恢复 + 算子包部署后）
bash tests/st/run.sh --real --all
```

## 7. 结论

迭代二（最终迭代）验收**通过**：

- **ut = 全分支 UT 覆盖且无回归 → 达成**：72/72（6 TilingKey 参数级深度 + infershape 三函数），覆盖率行 99.7%/90%、函数 100%/100%；迭代一 47 条零改动全绿；
- **st = 全部必需用例已执行 → 达成**：629/629 注册用例 case_id 全覆盖（missing=0，本轮独立脚本复核）——Mock 606 正向 + 14 负向 + 9 probe 治理登记（703 条机器留痕）+ cannsim kernel 级 33 条（全路由 × 双 dtype，ratio 全 1.0，det 3/3 bitwise）；
- **可复现性**：Mock JSON 三次独立全量运行逐字节一致（MD5 相同）；cannsim 逐 case 数值跨轮一致（本轮 18 条抽检逐项复核）；UT 跨轮一致；
- **无回归**：迭代一 85/85 基线全部维持，kernel 侧 12 条由 SKIP/排除升级为实际执行 PASS（证据升级）；
- **pending 如实标注**：NPU e2e 等 5 项因设备 Alarm / 部署依赖 pending（上板路径与产物已就绪），本轮无任何 NPU 实测冒充，不构成最终迭代验收阻断。
