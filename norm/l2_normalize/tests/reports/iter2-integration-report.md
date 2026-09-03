# L2Normalize 迭代二联调验证报告（最终迭代汇合验收）

| 项目 | 内容 |
|------|------|
| 日期 | 2026-09-03 |
| 迭代 | 2 / 共 2（**最终迭代**，PLAN.md `iterations[2]`，goal：策略整合与全覆盖） |
| 验收标准（PLAN iterations[2].acceptance） | ut = "全分支 UT 覆盖且无回归"；st = "全部必需用例已执行" |
| 算子 | l2_normalize（norm/l2_normalize，Ascend 950PR / arch35 / DAV_3510，RegBase 路线） |
| 验收方式 | 三链证据核对（机器核验 case_id 全覆盖）+ 三链复跑（UT gtest / Mock 全量 / cannsim kernel 级，本轮全部实测）+ 迭代一回归核验 |
| 设备状态 | 实机 Ascend950PR NPU **Alarm**（8C4BA00C / bus 0000:E1:00.0，npu-smi **本轮复核确认**）—— NPU e2e 不可执行（既有已知约束，issues/issue_20260902_npu-health-alarm_01.md） |
| 汇合输入 | docs/INTEGRATION_REPORT.md（A1-Main：编译+打包双通过、12 变体核、cannsim 冒烟 13/13×3 轮、bitwise 确定性）、tests/st/results/iter2_dev_result.md（B 轨道全量 ST）、tests/reports/ut_iter2_op_host_summary.md（A2 UT）、tests/reports/iter1-acceptance-report.md（迭代一验收 85/85） |

**状态**: ✅通过

> 证据等级说明：x86 host gtest + Mock 管线 + cannsim 仿真；NPU e2e 全量 pending，如实标注不冒充（详见下文"运行环境与证据等级分布"）。

**验证摘要**:

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证 | 通过 | 通过率: 100%——72/72（tiling 66 + infershape 6）；本轮复跑（重建+gtest）与既有报告一致，无回归 |
| ST 验证（Mock 全量） | 通过 | 通过率: 100%——正向 606/606（L0 30 + L1 576，含 dyn typical 5、det 双跑 3、xt1 零断言 2）+ 负向 14/14 按预期错误码拒绝 + probe 9/9 仅登记 + fixture 对拍 74/74 + golden 自测 10 组；本轮复跑 JSON 与主轮**逐字节一致** |
| ST 验证（cannsim kernel 级） | 通过 | 通过率: 100%——33/33（L0 全 dtype 30 + det 双跑 3），matched_ratio 全部 1.000000，det 3/3 bitwise；本轮复跑逐 case 与主轮**数值一致**（binary/ratio/maxAbs 33/33 相同） |
| 前序回归（迭代一） | 通过 | UT 47/47 既有用例全绿（文件零改动）；Mock fp16 L0 子集 20/20；cannsim 迭代一派发 20 条 fp16 全部 PASS（含迭代一 3 条 SPLIT_D SKIP、9 条非 AR 排除项 → 本迭代**实际执行**，证据升级） |
| case_id 全覆盖 | 通过 | 629/629 注册用例在 Mock 机器证据中全部留痕（**missing = 0，非 PASS = 0**）；覆盖率 100% |

**关键指标**:
- 注册用例总数: 629（L0 30 / L1 576 / L2 14 / probe 9，真值源 `tests/st/testcases/` 四级 CSV），Mock 证据全覆盖 missing=0
- Mock 机器可读记录: 703 条 = fixture 对拍 74（mock-fixture-crosscheck）+ 管线 606（mock：L0 30 + L1 576）+ 负向 14（mock-negative）+ probe 登记 9（registration-only）；另有 golden 自测 10 组（log 留痕）
- cannsim kernel 级记录: 33 条（L0 30 全 dtype + L1 det 3），全部 PASS / matched_ratio=1.0
- UT: 72/72 通过；覆盖率 tiling **99.7% 行 / 100% 函数**（368/369、21/21，本轮从 lcov tracefile 独立复核）、infershape **90% 行 / 100% 函数**（18/20、3/3）——均 ≥ 80% 门槛
- 累计通过率（已执行用例）: **100%（0 失败）**；pending 项均为"不可执行/治理登记"类，非失败（见 §5）

---

## 1. 三项证据链与迭代二 acceptance 对应核对

| acceptance 判据 | 证据链 | 核对结论 |
|----------------|--------|---------|
| ut：**全分支 UT 覆盖** | ① 6 个 TilingKey（EMPTY/ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG）全部有参数级深度用例：判定表路由 10 条 + MULTI_SEG 全字段/成本模型/分组切分 14 条 + ARA/AR_SPLIT_D dtype 泛化 4 条；② infershape 三函数（shape/range/dtype）6 条；③ 覆盖率 ≥80%（99.7%/90% 行、100%/100% 函数，tracefile 独立复核） | ✅ 达成 |
| ut：**无回归** | 迭代一 47 条 + 迭代二 A1 新增 1 条（12032 窄带守卫）在迭代二全量运行中全部原样通过（本轮 gtest 复跑 72/72；程序化比对迭代一 47 个用例名 → 全部 [OK]） | ✅ 达成 |
| st：**全部必需用例已执行** | ① 606 正向 golden 链路全执行（Mock [4]+[5]）；② 14 负向错误码断言全执行（Mock [6]，另 606 正向对照防误拒）；③ probe 9 条按治理规则**仅登记**（is_enabled=0、无 golden 断言，spec `pending_device_probe` 治理红线——"登记"即该级用例的完备执行形态）；④ cannsim kernel 级 33 条（全路由 × 双 dtype + det 双跑）；⑤ case_id 机器留痕齐备（703+33 条 JSON 证据） | ✅ 达成 |

## 2. 629 条注册用例 case_id 全覆盖机器核验（本轮脚本核验，非人工抽查）

以 `tests/st/testcases/` 四级 CSV 为真值源（L0 30 + L1 576 + L2 14 + probe 9 = 629，跨 CSV 无重复），对 `iter2_mock_results.json`（703 条）逐 case_id 比对：

```
注册 case_id 缺失（missing）:        0
注册 case_id 非 PASS/非登记状态:     0
Mock 记录中不在注册表内的多余记录:   0
构成: l0 PASS×60(30 管线+30 对拍) l1 PASS×620(576 管线+44 对拍)
      l2 PASS×14(负向按预期拒绝)  probe REGISTERED×9(仅登记)
```

- L1 中 5 条 `dyn_*`（is_enabled=0，GEIR 动态模式）在 Mock golden 链路按 typical shape 全量执行 PASS（CSV 禁用仅针对 TTK GEIR 动态档，Mock 侧不豁免）；
- probe 9 条状态为 REGISTERED（治理登记，非 golden 断言）——符合 spec `pending_device_probe.governance`（`normative_result: unset` / `automatic_golden_generation: forbidden`），状态统计中不作为缺执行。

## 3. 三链复跑（本轮联调实测，2026-09-03 12:46–14:2x）

### 3.1 UT 复跑（重建 + gtest，x86 host）→ ✅

- 构建：`bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16`（CANN 9.2.0）编译通过，`nn_op_host_ut` 构建后自动执行 **72/72 PASSED**；
- 直跑取证：`./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*L2Normalize*'` → **72 tests from 2 test suites, PASSED 72**（66 tiling + 6 infershape，9 ms）；
- 与既有报告（ut_iter2_op_host_summary.md）一致，可复现；覆盖率证据（lcov tracefile `ops.info`，12:40 生成）本轮独立解析复核：tiling 368/369 行=99.7%、21/21 函数=100%；infershape 18/20 行=90.0%、3/3 函数=100%。

### 3.2 ST Mock 全量复跑（`bash tests/st/run.sh --mock`）→ ✅

四步全量（清单 → fixture 重生成 → 编译 → 七段式执行），exit 0：

| 环节 | 结果 |
|------|------|
| [1] CPU Golden 自测 | 10 组全 PASS（含 eps 位置红线判别式、负轴转正 bitwise、fp16 位型往返） |
| [2] 独立参考对拍（numpy FP64） | 74/74 PASS |
| [3] 比较器健全性 | 4/4 PASS |
| [4] L0 管线 | 30/30 PASS（迭代一 fp16 子集 20/20 维持） |
| [5] L1 全量 golden 链路 | 576/576 PASS（det 双跑 bitwise 3/3；xt1 零断言 2/2；dyn typical 5） |
| [6] L2 负向 | 14/14 按预期错误码拒绝 + 606 正向对照全接受 |
| [7] probe 登记 | 9/9 仅登记 |

**可复现性硬证据**：复跑重新生成的 `build-mock/iter2_mock_results.json`（703 条）与主轮归档 `tests/st/results/iter2_mock_results.json` **MD5 逐字节一致**（`d5c2fbdaf7cdcc535519c69a4b359658`）——确定性种子 fixture 重生成后全量结果完全可复现。

### 3.3 cannsim kernel 级复跑（`bash tests/st/direct_invoke/run.sh`，编译产物为本轮重建）→ ✅

- 编译：4 target（`l2n_arfullload{,_fp32}` + `l2n_st_routes{,_fp32}`）本轮重建成功（kernel = 主线源码零拷贝，源文件均早于二进制，无陈旧产物）；
- 仿真：33 条（L0 30 全 dtype + det 3），**32 PASS + 1 PENDING**（L0_007 [3,2943,4,1,4,2,2,3]、565,056 行，全量轮中被 SIGKILL——机器负载峰值 135 的瞬时资源竞争，issue_20260903_cannsim-large-rows-sigkill_01 既有判型；迭代一验收轮同型事件复跑转 PASS 的先例一致）；
- **L0_007 同会话单 case 复跑 → PASS**（ratio=1.000000，maxAbs=2.442041e-04），与主轮（11:40 全量 33/33）**逐位一致**；
- **逐 case 交叉比对（主轮 log vs 本轮 JSON+重试，33 条）**：binary / matched_ratio / max_abs_error **33/33 完全一致**（log 精度），det 双跑 3/3 `determinism_repeat_bitwise=true` —— 数值完全可复现，bit 级确定性成立；
- 证据处置（透明留痕）：`results/iter2_kernel_results.json` = 33/33 PASS（L0_007 detail 注明复跑来源）；`results/iter2_kernel_results_rerun_raw.json` = 全量轮原始输出（32 PASS + 1 PENDING）；`results/iter2_kernel_L0_007_retry.json` + `results/iter2_acceptance_L0_007_retry.log` = 单 case 重试证据。

## 4. 迭代一无回归核验（程序化比对）

| 轨道 | 迭代一基线（iter1-acceptance-report.md，85/85） | 迭代二证据状态 | 判定 |
|------|-----------------------------------------------|---------------|------|
| UT（47 条） | 47/47（tiling 合轴 9 + 判定表 10 + 越界拒绝 6 + eps 5 + AR_FULLLOAD 8 + 支撑 7 + 判定表/编译信息 2） | 迭代一 47 个用例名在本轮 gtest 复跑中**全部存在且 [OK]**（测试文件零改动，仅追加 25 条新用例） | ✅ 无回归 |
| ST Mock（L0 30 / fp16 子集 20） | 30/30；fp16 子集 20/20 | 本轮复跑 30/30；fp16 子集 20/20（run.sh 内独立统计口径） | ✅ 无回归 |
| cannsim kernel（迭代一派发 20 条 fp16） | 8 执行 PASS（AR_FULLLOAD）+ 3 SPLIT_D 阈值正确 SKIP + 9 非 AR 正确排除 | 迭代一 20 条 case_id 在迭代二 kernel 证据中 **20/20 PASS**：8 条 FULLLOAD 维持 PASS；3 条 SPLIT_D（L0_009/010、tk_ar_split_8x65536）由 SKIP 升级为**实际执行 PASS**；9 条非 AR（ARA 6/ELEWISE 2/MSEG 1）由排除升级为**实际执行 PASS**（非 AR 路由 12 条 fp16 补齐为迭代二 A1 整合交付） | ✅ 无回归（证据升级） |

迭代一遗留 pending 项在迭代二的去向：非 AR 路由 12 条 kernel 级 → **已补齐**（本轮复跑确认）；`ComputeReduceBufSize` 公式分叉 issue → A1 已按设计式闭环（UT 新增 12032 窄带守卫）；L0_007 cannsim pending → 已闭环（迭代一验收轮 + 本轮两度 PASS）；NPU e2e → 维持 pending（设备 Alarm 未解除）。

## 5. 运行环境与证据等级分布（如实标注）

| 验证项 | 证据等级 | 规模 | NPU 实测 |
|--------|----------|------|----------|
| UT（tiling 全分支 + infershape） | **x86 host gtest**（CANN 9.2.0，重建+复跑） | 72/72 ✅（行覆盖 99.7%/90%，函数 100%/100%） | 不适用（host 纯逻辑） |
| ST golden 链路（606 正向 + 14 负向 + 9 登记 + 74 对拍） | **Mock 管线**（CPU FP64 golden + 混合容差，零 CANN/NPU 依赖；复跑逐字节可复现） | 703 条记录 ✅ | 否（golden 链路自证，不含被测算子） |
| ST kernel 仿真（主线 kernel 零拷贝 × 全路由 × 双 dtype） | **cannsim 仿真**（camodel ESL，Ascend950PR_9599，指令级；复跑逐 case 数值一致） | 33/33 ✅（ratio 全 1.0；det 3/3 bitwise） | 否（pending） |
| A1-Main 整合（编译/打包/变体核/冒烟） | **构建产物 + cannsim 冒烟**（INTEGRATION_REPORT.md 既有证据：`--opkernel`/`--pkg` 双通过、12 变体核、冒烟 13/13×3 轮、bitwise 确定性） | 13/13×3 ✅ | 否（pending） |
| ST NPU e2e（GE IR registry invoke，`run.sh --real`） | — | **0 条（不可执行：设备 Alarm 8C4BA00C，本轮 npu-smi 复核）** | **pending** |

> 证据等级声明：本轮全部 kernel 级数值证据来自 cannsim 指令级仿真与 host gtest / Mock 管线，**均非 NPU 实测**，仿真/Mock 不冒充 NPU 实测；三链复跑日志即最终主证据。

**Pending 项（非失败，阻断因素均为外部依赖）**：

| # | 项 | 阻断因素 | 恢复动作 |
|---|-----|---------|---------|
| 1 | NPU Real e2e（ST `run.sh --real [--all]`，GE IR registry invoke） | 设备 Alarm（8C4BA00C） | 设备恢复 → 按 `ascendc-ttk-devops` 部署算子包（产物已就绪：`cann-ops-nn-custom_linux-x86_64.run`）→ 执行回填 |
| 2 | GEIR 动态维 5 条（`dyn_*`，TTK GEIR 典型档/shape_range 一进一出传播） | TTK GEIR 需部署 + 设备 | A 轨道部署后 TTK GEIR 模式执行（Mock golden 链路已按 typical shape 覆盖） |
| 3 | TTK kernel 模式跑批（629 行 CSV + golden 插件已就位） | 需部署算子包 + 设备 | 部署后 `ttk kernel` 模式执行 |
| 4 | probe 探测战役 9 条 | 需设备实测 | `is_enabled` 0→1 手动启用，仅记录行为；结论经 completion_gate 回写 spec 后方可加断言 |
| 5 | L1 全量 fixture 交叉验证（`--subset all`，606 条 numpy 全量对拍） | 数据量 ~5.5GB，非正确性必需 | 可选补强（curated 44 条结构代表已覆盖全部结构变体） |

## 6. 验收标准逐项判定

| # | 验收项（任务给定） | 判据 | 证据 | 判定 |
|---|------------------|------|------|------|
| 1 | UT 验证通过（72/72 无回归） | 重建+复跑全绿；迭代一用例零回归 | 本轮 72/72；迭代一 47 用例名全部 [OK]；覆盖率 99.7%/90% 行、100% 函数（tracefile 独立复核） | ✅ |
| 2 | ST 验证通过（Mock 606 正向 + 14 负向 + 9 probe 登记 + cannsim 33 kernel 级；case_id 证据齐备） | 全部必需用例已执行且机器留痕 | Mock 703 条记录（复跑逐字节一致）+ cannsim 33 条（复跑逐 case 一致）；629 注册 case_id 全覆盖 missing=0 | ✅ |
| 3 | 前序迭代（迭代一）用例无回归 | 迭代一 85/85 在迭代二证据中全部维持 | UT 47/47 + Mock 30/30（子集 20/20）+ kernel 20/20（其中 12 条由 SKIP/排除升级为实际执行） | ✅ |
| 4 | 日志摘要已输出 | 响应末尾（含运行环境字段） | 见任务响应末尾【日志摘要】 | ✅ |

## 7. 证据归档与复现命令

| 证据 | 落点 |
|------|------|
| UT 复跑日志（72/72，本轮） | `tests/reports/iter2_acceptance_ut_gtest_rerun.log` |
| ST Mock 复跑日志（703 条，本轮） | `tests/reports/iter2_acceptance_st_mock_run.log`；机器证据 `tests/st/results/iter2_mock_results.json`（= `build-mock/iter2_mock_results.json`，MD5 一致） |
| cannsim 复跑日志（33 条 + L0_007 重试附录，本轮） | `tests/reports/iter2_acceptance_cannsim_direct_invoke.log`；机器证据 `tests/st/direct_invoke/results/iter2_kernel_results.json`（33/33）+ `_rerun_raw.json`（原始全量轮）+ `iter2_kernel_L0_007_retry.json` |
| UT 既有报告（含覆盖率） | `tests/reports/ut_iter2_op_host_summary.md`、`ut_iter2_op_host_full_branch_gtest.log` |
| ST 主轮（B 轨道） | `tests/st/results/iter2_dev_result.md`、`iter2_mock_run.log`、`direct_invoke/results/cannsim_iter2_full_run.log`（11:40 主轮 33/33） |
| A1-Main 整合 | `docs/INTEGRATION_REPORT.md`、`tests/reports/iter2_smoke_cannsim.log` |
| 迭代一验收（回归基线） | `tests/reports/iter1-acceptance-report.md`（85/85） |
| 用例真值源 | `tests/st/testcases/`（L0/L1/L2/probe 四级 CSV + 覆盖报告 YAML） |

```bash
cd /workspace/cannbot-debug/L2Normalize/ops-nn
source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh
# 1) UT 复跑（72/72）
bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16
./build/tests/ut/op_host/nn_op_host_ut --gtest_filter='*L2Normalize*'
# 2) ST Mock 全量复跑（703 条；生成 direct_invoke 依赖的 fixture）
cd norm/l2_normalize && bash tests/st/run.sh --mock
# 3) cannsim kernel 级复跑（33 条）
bash tests/st/direct_invoke/run.sh
# 4) NPU e2e（pending：设备恢复 + 算子包部署后）
bash tests/st/run.sh --real --all
```

## 8. 结论

迭代二（最终迭代）联调验证**通过**：

- **UT 全分支覆盖且无回归**：72/72（6 TilingKey 参数级深度 + infershape 三函数），覆盖率行 99.7%/90%、函数 100%；迭代一 47 条零改动全绿；
- **全部必需用例已执行**：629 条注册用例 case_id 全覆盖（missing=0）——Mock 606 正向 golden 链路 + 14 负向错误码 + 9 probe 治理登记（703 条机器留痕）+ cannsim kernel 级 33 条（全路由 × 双 dtype，ratio 全 1.0，det bitwise）；
- **三链全部本轮实测复跑且完全可复现**：UT 结果一致；Mock JSON 逐字节一致（MD5 相同）；cannsim 逐 case 数值一致（33/33 binary/ratio/maxAbs 相同，L0_007 瞬时 SIGKILL 按既有 issue 判型重试闭环）；
- **迭代一无回归**：85/85 基线全部维持（kernel 侧 12 条由 SKIP/排除升级为实际执行 PASS，证据升级）；
- **pending 不阻断、如实标注**：NPU e2e / GEIR dyn / TTK 跑批 / probe 战役均因设备 Alarm 或部署依赖 pending（上板路径与产物已就绪），本轮无任何 NPU 实测冒充。
