# PoissonNllLoss 检查报告

- 生成时间：2026-08-03　｜　工具：changwei-code-check **v1.0.2**
- 被检代码：`/workspace/zl_tmp/ops-nn-fix8`（分支 fix/8ops-review-issues）
- 被检交付件：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss`
- 判定回填：4 条转为问题，剩 0 条未答（`judged-issue`=判为问题、`judged-unsure`=存疑或本轮未取证）

---

# 一、代码 + 交付件综合检查


- 生成时间：2026-08-03
- 扫描范围：26 个文件（算子目录全量），1 个算子目录（loss/poisson_nll_loss）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23

## 结论：24 条问题（🔴 5 / 🟡 15 / 🟢 4）


### 🔴 组 1 · 整数位宽与上界守卫

- **`loss/poisson_nll_loss/op_kernel/arch35/poisson_nll_loss.h:56`**
  - `G1-hardcoded-platform-const` PNLL_MAX_CORE_NUM 硬编码平台核数。应从 platform/tiling 动态取（nzv 的 NZV_ALL_CORE_NUM=72*32 在平台核数 >72 时 blockIdx_ 寻址越界）。
  - 证据：`constexpr int32_t PNLL_MAX_CORE_NUM = 64;`

### 🔴 组 3 · 校验与防护

- **`loss/poisson_nll_loss/op_host/poisson_nll_loss_infershape.cpp:48`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "Input[input_x]'s shape is not equal to Input[target]'s.");`
- **`loss/poisson_nll_loss/op_host/poisson_nll_loss_infershape.cpp:54`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "Input[input_x]'s shape is not equal to Input[target]'s.");`

### 🔴 组 14 · DFX 与特殊值

- **`loss/poisson_nll_loss/README.md`** `需人工复核`
  - `G14-nonfinite-declared-not-handled` README 提到了非有限输入（inf/nan）的支持域，但 op_kernel/ 里没有任何 isnan/isinf 类处理。声明「不支持」不等于内核与 golden 在这些点行为一致——测试真喂到 inf/nan 时两边各自未定义就会出假失败。要么内核显式定义行为，要么在用例生成里明确排除这些值。
  - 证据：`README 有非有限输入表述，kernel 无对应处理`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result`**
  - `G23-stale-result-vs-source` 6/6 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - 证据：`源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）｜stale：ttk_poisson_nll_loss_full_result.csv、perf_cases_200_result.csv、PoissonNllLoss_functional_verification.xlsx、PoissonNllLoss_performance_benchmark.xlsx、PoissonNllLoss_precision_verification.xlsx`

### 🟡 组 9 · 交付件完整性

- **`loss/poisson_nll_loss/tests/assets/golden.py`**
  - `G9-judged-unsure` [poisson_nll_loss 的 golden 实现是否与 README 计算公式一致] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`README 公式：计算公式： 当log_input为true时： $$ loss = e^{input\_x} - target \cdot input\_x $$ 当log_input为false时： $$ loss = input\_x - target \cdot ln(input\_x + eps) $$ 当`

### 🟡 组 15 · 转测交付件

- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV PoissonNllLoss_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization 下现有：['PoissonNllLoss_functional_verification.xlsx', 'ttk_poisson_nll_loss_cases_full.csv', 'ttk_poisson_nll_loss_full_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV PoissonNllLoss_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization 下现有：['PoissonNllLoss_functional_verification.xlsx', 'ttk_poisson_nll_loss_cases_full.csv', 'ttk_poisson_nll_loss_full_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization`**
  - `G15-05-whitelist-violation` 05/generalization/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：PoissonNllLoss_functional_verification.xlsx、ttk_poisson_nll_loss_cases_full.csv、ttk_poisson_nll_loss_full_result.csv
  - 证据：`PoissonNllLoss_functional_verification.xlsx、ttk_poisson_nll_loss_cases_full.csv、ttk_poisson_nll_loss_full_result.csv`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV PoissonNllLoss_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance 下现有：['PoissonNllLoss_performance_benchmark.xlsx', 'perf_cases_200_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV PoissonNllLoss_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance 下现有：['PoissonNllLoss_performance_benchmark.xlsx', 'perf_cases_200_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance`**
  - `G15-05-whitelist-violation` 05/performance/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：perf_cases_200_result.csv、PoissonNllLoss_performance_benchmark.xlsx
  - 证据：`perf_cases_200_result.csv、PoissonNllLoss_performance_benchmark.xlsx`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV PoissonNllLoss_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision 下现有：['PoissonNllLoss_precision_verification.xlsx', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV PoissonNllLoss_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision 下现有：['PoissonNllLoss_precision_verification.xlsx', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision`**
  - `G15-05-whitelist-violation` 05/precision/ 有 341 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：PoissonNllLoss_precision_verification.xlsx、harness/poisson_precision_cases.csv、harness/threeway_result.json、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_target.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.npy
  - 证据：`PoissonNllLoss_precision_verification.xlsx、harness/poisson_precision_cases.csv、harness/threeway_result.json、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_target.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.npy`

### 🟡 组 16 · 声明-实现-测试三角

- **`loss/poisson_nll_loss/tests`**
  - `G16-judged-unsure` [poisson_nll_loss 的空 Tensor 是否逐轴枚举过] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`测试里出现的含 0 shape 形态：['(0)', '(0,', ', 0,']`
- **`loss/poisson_nll_loss/tests/ut/op_host/test_poisson_nll_loss_infershape.cpp`**
  - `G16-dynamic-rank-declared-untested` 声明支持动态 rank（README 或 def 的 DynamicRankSupportFlag），但 infershape UT 里没有 -2 / UNKNOWN_RANK 用例。红线 R4 点名过：-2 UNKNOWN_RANK 是转测表最常填 PASS 却没真验的一项。
  - 证据：`infershape UT 中无 -2/UNKNOWN_RANK`

### 🟡 组 20 · 交付件内容判定（agent）

- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/02_design.md`**
  - `G20-judged-unsure` [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。 
  - 证据：`[已明确] 非广播**：切勿被 A2 compute 层表象的 `tbe.broadcast` 误导去补广播——A2 入口硬校验等 shape，broadcast 是死代码。A5 infershape 显式校验，不等即 `GRAPH_FAILED`。`
- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/06_operator_info.xlsx`**
  - `G20-judged-unsure` [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`aclnn 接口、torch 单算子接口、torch 图模式接口、tf 接口、onnx 接口、融合规则名称`

### 🟡 组 22 · 性能达标预判

- **`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance/perf_cases_200_result.csv`**
  - `G22-no-gpu-baseline` 性能 CSV 里取不到耗时比值（表头 ['testcase_name', 'network_name', 'op_name', 'input_dtypes', 'input_ori_shapes', 'output_ori_shapes'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列）。测试侧的性能达标判据是「NPU 耗时 / 基准芯片耗时 ≤ 阈值」，没有竞品基准列就评不了性能，转测会被要求补 GPU 对标数据。
  - 证据：`perf_cases_200_result.csv：表头 ['testcase_name', 'network_name', 'op_name', 'input_dtypes', 'input_ori_shapes', 'output_ori_shapes'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列`

### 🟢 规范与卫生 4 条（已收起）

多数跑一遍 pre-commit 能统一清掉。

| 条数 | 规则 | 涉及文件 |
|---|---|---|
| 2 | `` | 2 个文件 |
| 1 | `` | 1 个文件 |
| 1 | `` | 1 个文件 |

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | poisson_nll_loss 扫描定义域 | 实现闭包 15 个文件，全在算子目录内 |
| 1 | 位宽与上界扫描 | 扫了 15 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 26 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 26 个改动文件 |
| 5 | PoissonNllLoss 通路对账 | A2 ['GE 图'] vs A5 ['GE 图'] |
| 7 | PoissonNllLoss 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:×, ascend310p:×, ascend910:√}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:False, ascend310p:False, ascend910:True}；def AddConfig ['ascend950'] |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | poisson_nll_loss op_api_list 条目 | 本算子无 aclnn 接口（未见 op_api/aclnn_* 且 README 未明确声明）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | 跑通 golden golden.py | 入口 poisson_nll_loss_golden（2 参）→ 输出 ()/float32　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 15 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 26 个改动文件 |
| 12 | 资料规范扫描 | 扫了 26 个改动文件里的文档/表格行 |
| 14 | DFX 与特殊值扫描 | 扫了 26 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | poisson_nll_loss dtype 三角 | def 注册 ['float16', 'float32'] 全部有 UT 覆盖　✅ |
| 16 | poisson_nll_loss 空 Tensor 三角 | README 声明=是 / 实现早退=有 / UT 零元素用例=有 ✅ |
| 16 | poisson_nll_loss 校验反例三角 | 9 处失败分支 / UT 7 处期望失败断言 |
| 16 | poisson_nll_loss 属性 log_input 分支 | 测试把该属性抽成了 helper 形参，取值在调用点——脚本判不了，未下结论 |
| 16 | poisson_nll_loss 属性 full 分支 | 测试把该属性抽成了 helper 形参，取值在调用点——脚本判不了，未下结论 |
| 17 | poisson_nll_loss kernel UT 核数 | ICPU_RUN_KF blockDim 取值 ['blockDim']　不恒为 1（取值为变量,运行时核数未知,请人工确认确实多核跑过） |
| 19 | 语义判定候选点 | 定位到 4 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 3 个待判点　⚠️ 尚未派单判定 |
| 21 | poisson_nll_loss 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 23 | poisson_nll_loss 新鲜度 | 6 个结果产物｜源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）→ 旧于源码 6 个｜binary 侧未查（未给 --vendor） |

## 基线与范围（哪组按什么权威源判、哪组没跑）

| 组 | 基线 |
|---|---|
| 1 | 基线未声明（仅查本仓，全称否定不成立） |
| 2 | common-issues §A1/A2/A6/§C1 的真崩因模式（仅查本仓改动文件） |
| 3 | 基线未声明（仅查本仓，全称否定不成立） |
| 5 | canndev op_info_cfg（/workspace/zl_tmp/canndev）的 [OpName] 段 + 本仓 def |
| 6 | IR proto 声明 > op_info_cfg 注册 > 文档表格（多处不一致时按此序判锚） |
| 7 | canndev op_info_cfg（/workspace/zl_tmp/canndev）逐 SOC 的 [OpName] 段 |
| 8 | 基线未声明（仅查本仓，全称否定不成立） |
| 9 | handover-deliverables §4 + 红线 R3 + **本仓多数派实测**：README.md 507/542、tests/assets 254/542、tests/ut/op_host 502/542、tests/ut/op_kernel 314/542、examples 484/542、op_graph 464/542、tests/st 316/542 |
| 10 | .pre-commit-config.yaml pinned：clang-format 18.1.8 / ruff 0.14.14；本机 clang-format 18.1.8 |
| 11 | CodeCheck 实测阈值：函数 nbnc>50、头文件>500 行、重复块≥10 行（圈复杂度阈值暂缺权威值，未纳入） |
| 12 | 基线未声明（仅查本仓，全称否定不成立） |
| 14 | common-issues §A6/B5/B7 + handover §6.x DFX 声明（仅查本仓改动文件） |
| 15 | handover-deliverables 的 7 项清单｜交付件来源：用户指定路径 /workspace/zl_tmp/changwei_deliverables（非 git 目录，新鲜度未知） |
| 16 | 算子自身的声明（README/def）× 实现（kernel/tiling/infershape）× 测试（tests/**）三方比对，不依赖外部对照物 |
| 17 | 测试文件自身的写法（仅查本仓 tests/ 与 op_kernel 入口） |
| 18 | canndev 同名算子的 IR 注释 + InferShape 函数体 + op_info_cfg |
| 19 | 脚本定位候选点 + LLM 定向判定（本组不由正则下结论） |
| 20 | 交付件正文 + 06/07 表（脚本出题，LLM 判定；本组不由正则下结论） |
| 21 | 本算子 aclnn 文档的返回码表（测试侧 exception-design 的出题输入） × L2 实现里的校验落点；两侧都取不到时记为未执行 |
| 22 | test-bot-dev performance-evaluation 的芯片对阈值（950PR/A100=0.5、950DT/910B=1.0、默认 1.2）｜性能数据来源：用户指定路径 /workspace/zl_tmp/changwei_deliverables（非 git 目录，新鲜度未知） |
| 23 | 红线 R1：验证结果产物必须新于 ①算子源码 ②部署 binary —— **未给 --vendor，本侧未查**｜交付件来源：用户指定路径 /workspace/zl_tmp/changwei_deliverables（非 git 目录，新鲜度未知） |

## 跳过说明（这些组没有结论）

- 组 4（A2/A5 隔离与双代布局）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）
- 组 13（提交与 PR 卫生）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）


---

# 二、转测交付件格式深查


扫描对象：`/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-08-03

## 结论：14 条

## 交付件完整性（组 15）

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV PoissonNllLoss_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization 下现有：['PoissonNllLoss_functional_verification.xlsx', 'ttk_poisson_nll_loss_cases_full.csv', 'ttk_poisson_nll_loss_full_result.csv']

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV PoissonNllLoss_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/generalization 下现有：['PoissonNllLoss_functional_verification.xlsx', 'ttk_poisson_nll_loss_cases_full.csv', 'ttk_poisson_nll_loss_full_result.csv']

- **G15-05-whitelist-violation** — 05/generalization/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：PoissonNllLoss_functional_verification.xlsx、ttk_poisson_nll_loss_cases_full.csv、ttk_poisson_nll_loss_full_result.csv
  - 证据：PoissonNllLoss_functional_verification.xlsx、ttk_poisson_nll_loss_cases_full.csv、ttk_poisson_nll_loss_full_result.csv

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV PoissonNllLoss_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision 下现有：['PoissonNllLoss_precision_verification.xlsx', 'harness']

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV PoissonNllLoss_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/precision 下现有：['PoissonNllLoss_precision_verification.xlsx', 'harness']

- **G15-05-whitelist-violation** — 05/precision/ 有 341 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：PoissonNllLoss_precision_verification.xlsx、harness/poisson_precision_cases.csv、harness/threeway_result.json、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_target.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.npy
  - 证据：PoissonNllLoss_precision_verification.xlsx、harness/poisson_precision_cases.csv、harness/threeway_result.json、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_target.bin、harness/pnll_f32_none_logT_fullF_1d_c16__in_x.npy

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV PoissonNllLoss_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance 下现有：['PoissonNllLoss_performance_benchmark.xlsx', 'perf_cases_200_result.csv']

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV PoissonNllLoss_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/PoissonNllLoss/05_test_result/performance 下现有：['PoissonNllLoss_performance_benchmark.xlsx', 'perf_cases_200_result.csv']

- **G15-05-whitelist-violation** — 05/performance/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：perf_cases_200_result.csv、PoissonNllLoss_performance_benchmark.xlsx
  - 证据：perf_cases_200_result.csv、PoissonNllLoss_performance_benchmark.xlsx

## 深度核查

- **[中] H-verdict-all-unknown** — `cst_oob_result` 这一列 1024 例**全部**是 UNKNOWN，说明这类检查根本没跑出结果，却随包交付了。要么补跑，要么说明为何不适用。　这两列对应**部署 binary** 通路的越界检查，全 UNKNOWN 说明泛化跑的是 JIT，没带 `--binary=release`——binary 专属的漏配与出包问题就验不到。
  - 证据：ttk_poisson_nll_loss_full_result.csv 的 cst_oob_result：{'UNKNOWN': 1024}

- **[低] H-table-many-na**（需人工复核） — 06_operator_info.xlsx 的 [算子信息] 里「不涉及」有 6 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×6

- **[低] H-table-many-na**（需人工复核） — 07_self_verification.xlsx 的 [自验证] 里「不涉及」有 5 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×5

## 内容判定（LLM 定向判定，脚本判不了的那部分）

- **G20-judged-unsure**（存疑，需人工确认）
  - [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。

- **G20-judged-unsure**（存疑，需人工确认）
  - [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

## 本次核查了什么

| 检查项 | 依据 | 结果 |
|---|---|---|
| 7 项交付件齐备 | handover-deliverables | 齐备 |
| 01 六节 / 02 九节骨架 | 固定格式 | 完整 |
| 05 三类结果非空 | 泛化/精度/性能 | 均非空 |
| 泛化规模 ≥ 800 例 | verification §4 | 达标 |
| 运行模式留痕 | 应记 `--binary=release --dynamic=false` | 有记录 |
| 判定列无整列 UNKNOWN | 结果 CSV | 有整列未出结果 |
| 06/07 表取值合规 | 红线 R4 | 有问题 |
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | 2 条 |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。



---

# 三、A2/A5 隔离与提交卫生（组 4 / 13）

补跑方式：`check.py --base <merge-base> --head HEAD --groups 4,13`（算子模式无 diff 输入，这两组在算子模式下整组跳过）。
基线 merge-base `4bf7ee6d6`；全分支 196 条命中，按纪律四只取落在本算子目录的 **5 条**。

- **`loss/poisson_nll_loss/examples/arch35/test_geir_poisson_nll_loss.cpp:13`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/poisson_nll_loss/op_host/arch35/poisson_nll_loss_tiling_arch35.cpp:87`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/poisson_nll_loss/op_host/poisson_nll_loss_infershape.cpp:41`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/poisson_nll_loss/tests/ut/op_host/arch35/test_poisson_nll_loss_tiling.cpp:203`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/poisson_nll_loss/tests/ut/op_host/test_poisson_nll_loss_infershape.cpp:75`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。
