# L2NormalizeGrad 检查报告

- 生成时间：2026-08-03　｜　工具：changwei-code-check **v1.0.2**
- 被检代码：`/workspace/zl_tmp/ops-nn-fix8`（分支 fix/8ops-review-issues）
- 被检交付件：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad`
- 判定回填：7 条转为问题，剩 0 条未答（`judged-issue`=判为问题、`judged-unsure`=存疑或本轮未取证）

---

# 一、代码 + 交付件综合检查


- 生成时间：2026-08-03
- 扫描范围：56 个文件（算子目录全量），1 个算子目录（norm/l2_normalize_grad）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23

## 结论：53 条问题（🔴 3 / 🟡 20 / 🟢 30）


### 🔴 组 3 · 校验与防护

- **`norm/l2_normalize_grad/op_host/arch35/l2_normalize_grad_tiling.cpp:105`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "The shapes of x, y and dy must be the same (rank mismatch).");`
- **`norm/l2_normalize_grad/op_host/arch35/l2_normalize_grad_tiling.cpp:148`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "Resolved dim %ld is out of range for rank %ld.", dimVal, rank);`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result`**
  - `G23-stale-result-vs-source` 1/1 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - 证据：`源码最新 2026-07-28 10:42（末次功能性提交 76e282381 norm: add arch35(Ascend950) InTrainingUpdateGrad/InstanceNormGrad/L2NormalizeGrad）｜stale：L2NormalizeGrad_generalization.xlsx`

### 🟡 组 9 · 交付件完整性

- **`norm/l2_normalize_grad/tests/assets/golden.py`**
  - `G9-judged-unsure` [l2_normalize_grad 的 golden 实现是否与 README 计算公式一致] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`README 公式：计算公式（沿属性`dim`指定的单个归一化轴归约，keepdims广播回全形状）： $$ n = \max\left(\sqrt{\sum_{dim} x^2}, \ eps\right) $$ $$ s = \sum_{dim} (y \cdot dy) $$ $$ dx = \frac{dy -`
- **`norm/l2_normalize_grad/tests/assets/golden.py:36`**
  - `G9-golden-declares-kernel-aligned` golden 里自称「matches the
    kernel」。golden 的定义就是**对照实现**——独立于被测实现是它存在的唯一理由。声明与 kernel 一致等于取消了检验能力：比对必然全等（实测同类算子泛化 mere=mare=0.0，那是恒等校验不是精度达标），任何「实现与规格一致但两边同错」的偏差都测不出来。红线 R3。golden 应照**算法规格/竞品接口**写，不照 kernel 写。
  - 证据：`Closed form (A2 l2_normalize_grad.py), computed on the *provided* x, y, dy so it matches the`

### 🟡 组 15 · 转测交付件

- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV L2NormalizeGrad_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization 下现有：['L2NormalizeGrad_generalization.xlsx', 'L2NormalizeGrad_generalization_func.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV L2NormalizeGrad_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization 下现有：['L2NormalizeGrad_generalization.xlsx', 'L2NormalizeGrad_generalization_func.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization`**
  - `G15-05-whitelist-violation` 05/generalization/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：L2NormalizeGrad_generalization.xlsx、L2NormalizeGrad_generalization_func.csv
  - 证据：`L2NormalizeGrad_generalization.xlsx、L2NormalizeGrad_generalization_func.csv`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV L2NormalizeGrad_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance 下现有：['L2NormalizeGrad_performance_G_over_N.csv', 'README.md']`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV L2NormalizeGrad_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance 下现有：['L2NormalizeGrad_performance_G_over_N.csv', 'README.md']`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance`**
  - `G15-05-whitelist-violation` 05/performance/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：L2NormalizeGrad_performance_G_over_N.csv、README.md
  - 证据：`L2NormalizeGrad_performance_G_over_N.csv、README.md`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV L2NormalizeGrad_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision 下现有：['L2NormalizeGrad_new_precision_3way.csv', 'README.md']`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision`**
  - `G15-05-whitelist-violation` 05/precision/ 有 1 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：README.md
  - 证据：`README.md`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision/L2NormalizeGrad_new_precision_3way.csv`**
  - `G15-05-csv-no-bom` L2NormalizeGrad_new_precision_3way.csv 不是 UTF-8 带 BOM。§5 硬性规定——判据/结论含中文,不带 BOM 时测试同事用 Excel 双击打开就是乱码。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision/L2NormalizeGrad_new_precision_3way.csv`

### 🟡 组 16 · 声明-实现-测试三角

- **`norm/l2_normalize_grad/op_host/l2_normalize_grad_infershape.cpp`**
  - `G16-dynamic-rank-declared-no-impl` def 声明了 `DynamicRankSupportFlag(true)`，但 infershape 里没有任何 `IsUnknownRank` / `SetUnknownRank` 分支。x 为 -2 时 GetDim(i) 取到的是 -2 标记值，会把输出推成非法形状。仓内通行写法：`if (Ops::Base::IsUnknownRank(*xShape)) { Ops::Base::SetUnknownRank(*yShape); return GRAPH_SUCCESS; }`。
  - 证据：`def 有 DynamicRankSupportFlag(true)｜l2_normalize_grad_infershape.cpp 无 IsUnknownRank`
- **`norm/l2_normalize_grad/tests`**
  - `G16-judged-unsure` [l2_normalize_grad 的空 Tensor 是否逐轴枚举过] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`测试里出现的含 0 shape 形态：['(0)', '(0,', ', 0)', ', 0,', '[0,', '[0]']`
- **`norm/l2_normalize_grad/tests/ut/op_host/test_l2_normalize_grad_infershape.cpp`**
  - `G16-dynamic-rank-declared-untested` 声明支持动态 rank（README 或 def 的 DynamicRankSupportFlag），但 infershape UT 里没有 -2 / UNKNOWN_RANK 用例。红线 R4 点名过：-2 UNKNOWN_RANK 是转测表最常填 PASS 却没真验的一项。
  - 证据：`infershape UT 中无 -2/UNKNOWN_RANK`

### 🟡 组 17 · 测试工程质量

- **`norm/l2_normalize_grad/tests/assets/gen_generalization.py`**
  - `G17-random-input-no-seed` 用随机数造输入但没设种子。UT 每次输入不同，失败不可复现、无法回放定位；更要紧的是**边界语义会靠运气覆盖**——某些分支只在特定取值区间才走到，没种子就有一定概率整轮都没测到。设固定 seed，并补确定性的边界用例。
  - 证据：`gen_generalization.py 有随机调用、无 seed`

### 🟡 组 20 · 交付件内容判定（agent）

- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/02_design.md`**
  - `G20-judged-issue` [风险声称已解决，是否属实] 02_design.md §8 风险节是空的（标题下无内容）。风险识别缺失，评审无从判断有无遗留风险。修法：补写；若确认无遗留风险，显式写明「无遗留风险」及其依据。 
  - 证据：`近零行 clamp 区与 torch 发散(已澄清,非 bug)**:`‖x‖<eps` 时闭式解保留 `y·s` 校正项而真 autograd 无此项(01 §6.1、00 §2)。结论:这是 A2 定义,arch35 忠实复刻;golden 用正常尺度输入使 `‖x‖>eps`,泛化"golde`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/02_design.md`**
  - `G20-judged-unsure` [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`| 空 tensor | `x.numel()==0`(任一维为 0)→ 独立 **TilingKey 8000**,输出 dx 为空、不进 compute;不报错。 |`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/04_golden/GOLDEN_REF.md`**
  - `G20-judged-unsure` [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`# L2NormalizeGrad golden 标杆 —— 位置标记`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/06_operator_info.xlsx`**
  - `G20-judged-unsure` [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`aclnn接口、torch单算子接口、torch图模式接口、tf接口、onnx接口、融合规则名称`
- **`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/07_self_verification.xlsx`**
  - `G20-judged-unsure` [07_self_verification.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`通路验证`

### 🟢 规范与卫生 30 条（已收起）

多数跑一遍 pre-commit 能统一清掉。

| 条数 | 规则 | 涉及文件 |
|---|---|---|
| 11 | `` | 11 个文件 |
| 9 | `` | 3 个文件 |
| 4 | `` | 3 个文件 |
| 3 | `` | 3 个文件 |
| 2 | `` | 2 个文件 |
| 1 | `` | 1 个文件 |

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | l2_normalize_grad 扫描定义域 | 实现闭包 44 个文件，其中 **29 个在算子目录之外**（tests/ut/common）—— 这些已并入扫描范围 |
| 1 | 位宽与上界扫描 | 扫了 44 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 56 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 56 个改动文件 |
| 5 | L2NormalizeGrad 通路对账 | A2 ['GE 图'] vs A5 ['GE 图'] |
| 7 | L2NormalizeGrad 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:√, ascend310p:√, ascend910:√}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:True, ascend310p:True, ascend910:True}；def AddConfig ['ascend950'] |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | l2_normalize_grad op_api_list 条目 | 本算子无 aclnn 接口（未见 op_api/aclnn_* 且 README 未明确声明）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | 跑通 golden golden.py | 入口 l2_normalize_grad_golden（3 参）→ 输出 (2, 4)/float64　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 44 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 56 个改动文件 |
| 12 | 资料规范扫描 | 扫了 56 个改动文件里的文档/表格行 |
| 14 | DFX 与特殊值扫描 | 扫了 56 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | l2_normalize_grad dtype 三角 | def 注册 ['float16', 'float32'] 全部有 UT 覆盖　✅ |
| 16 | l2_normalize_grad 空 Tensor 三角 | README 声明=是 / 实现早退=有 / UT 零元素用例=有 ✅ |
| 16 | l2_normalize_grad 校验反例三角 | 12 处失败分支 / UT 17 处期望失败断言 |
| 18 | l2_normalize_grad A2 InferShape 校验提取 | nn_batch_norm_ops.cc 提取到 0 处形状校验（该算子 A2 侧真无形状校验,或写法超出提取 idiom) |
| 19 | 语义判定候选点 | 定位到 11 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 6 个待判点　⚠️ 尚未派单判定 |
| 21 | l2_normalize_grad 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 22 | l2_normalize_grad 性能达标预判（L2NormalizeGrad_performance_G_over_N.csv） | 198 例｜由 npu_us / gpu_us 直接算｜最差耗时比 0.280｜必然不达标 0 例（>1.2）、取决于芯片对 0 例（0.5~1.2） |
| 23 | l2_normalize_grad 新鲜度 | 1 个结果产物｜源码最新 2026-07-28 10:42（末次功能性提交 76e282381 norm: add arch35(Ascend950) InTrainingUpdateGrad/InstanceNormGrad/L2NormalizeGrad）→ 旧于源码 1 个｜binary 侧未查（未给 --vendor） |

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


扫描对象：`/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-08-03

## 结论：16 条

## 交付件完整性（组 15）

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV L2NormalizeGrad_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization 下现有：['L2NormalizeGrad_generalization.xlsx', 'L2NormalizeGrad_generalization_func.csv']

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV L2NormalizeGrad_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/generalization 下现有：['L2NormalizeGrad_generalization.xlsx', 'L2NormalizeGrad_generalization_func.csv']

- **G15-05-whitelist-violation** — 05/generalization/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：L2NormalizeGrad_generalization.xlsx、L2NormalizeGrad_generalization_func.csv
  - 证据：L2NormalizeGrad_generalization.xlsx、L2NormalizeGrad_generalization_func.csv

- **G15-05-csv-no-bom** — L2NormalizeGrad_new_precision_3way.csv 不是 UTF-8 带 BOM。§5 硬性规定——判据/结论含中文,不带 BOM 时测试同事用 Excel 双击打开就是乱码。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision/L2NormalizeGrad_new_precision_3way.csv

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV L2NormalizeGrad_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/precision 下现有：['L2NormalizeGrad_new_precision_3way.csv', 'README.md']

- **G15-05-whitelist-violation** — 05/precision/ 有 1 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：README.md
  - 证据：README.md

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV L2NormalizeGrad_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance 下现有：['L2NormalizeGrad_performance_G_over_N.csv', 'README.md']

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV L2NormalizeGrad_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/L2NormalizeGrad/05_test_result/performance 下现有：['L2NormalizeGrad_performance_G_over_N.csv', 'README.md']

- **G15-05-whitelist-violation** — 05/performance/ 有 2 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：L2NormalizeGrad_performance_G_over_N.csv、README.md
  - 证据：L2NormalizeGrad_performance_G_over_N.csv、README.md

## 深度核查

- **[低] H-table-many-na**（需人工复核） — 06_operator_info.xlsx 的 [算子信息] 里「不涉及」有 6 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×6

- **[低] H-table-many-na**（需人工复核） — 07_self_verification.xlsx 的 [自验证] 里「不涉及」有 7 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×7

## 内容判定（LLM 定向判定，脚本判不了的那部分）

- **G20-judged-issue**
  - [风险声称已解决，是否属实] 02_design.md §8 风险节是空的（标题下无内容）。风险识别缺失，评审无从判断有无遗留风险。修法：补写；若确认无遗留风险，显式写明「无遗留风险」及其依据。

- **G20-judged-unsure**（存疑，需人工确认）
  - [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

- **G20-judged-unsure**（存疑，需人工确认）
  - [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

- **G20-judged-unsure**（存疑，需人工确认）
  - [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

- **G20-judged-unsure**（存疑，需人工确认）
  - [07_self_verification.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

## 本次核查了什么

| 检查项 | 依据 | 结果 |
|---|---|---|
| 7 项交付件齐备 | handover-deliverables | 齐备 |
| 01 六节 / 02 九节骨架 | 固定格式 | 完整 |
| 05 三类结果非空 | 泛化/精度/性能 | 均非空 |
| 泛化规模 ≥ 800 例 | verification §4 | 达标 |
| 运行模式留痕 | 应记 `--binary=release --dynamic=false` | 有记录 |
| 判定列无整列 UNKNOWN | 结果 CSV | 正常 |
| 06/07 表取值合规 | 红线 R4 | 有问题 |
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | 5 条 |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。



---

# 三、A2/A5 隔离与提交卫生（组 4 / 13）

补跑方式：`check.py --base <merge-base> --head HEAD --groups 4,13`（算子模式无 diff 输入，这两组在算子模式下整组跳过）。
基线 merge-base `4bf7ee6d6`；全分支 196 条命中，按纪律四只取落在本算子目录的 **3 条**。

- **`norm/l2_normalize_grad/op_host/arch35/l2_normalize_grad_tiling.cpp:132`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/l2_normalize_grad/op_host/l2_normalize_grad_def.cpp:15`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_common.h:19`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。
