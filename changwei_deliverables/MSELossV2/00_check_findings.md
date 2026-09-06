# MSELossV2 检查报告

- 生成时间：2026-08-03　｜　工具：changwei-code-check **v1.0.2**
- 被检代码：`/workspace/zl_tmp/ops-nn-fix8`（分支 fix/8ops-review-issues）
- 被检交付件：`/workspace/zl_tmp/changwei_deliverables/MSELossV2`
- 判定回填：4 条转为问题，剩 0 条未答（`judged-issue`=判为问题、`judged-unsure`=存疑或本轮未取证）

---

# 一、代码 + 交付件综合检查


- 生成时间：2026-08-03
- 扫描范围：39 个文件（算子目录全量），1 个算子目录（loss/mse_loss_v2）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23

## 结论：66 条问题（🔴 6 / 🟡 22 / 🟢 38）


### 🔴 组 1 · 整数位宽与上界守卫

- **`loss/mse_loss_v2/op_kernel/arch35/mse_loss_v2.h:57`**
  - `G1-hardcoded-platform-const` MSE_MAX_CORE_NUM 硬编码平台核数。应从 platform/tiling 动态取（nzv 的 NZV_ALL_CORE_NUM=72*32 在平台核数 >72 时 blockIdx_ 寻址越界）。
  - 证据：`constexpr int32_t MSE_MAX_CORE_NUM = 64;`

### 🔴 组 3 · 校验与防护

- **`loss/mse_loss_v2/op_host/arch22/mse_loss_v2_tiling.cpp:71`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "Input dtype and target dtype should be consistent."),`
- **`loss/mse_loss_v2/op_host/arch22/mse_loss_v2_tiling.cpp:91`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "The input or target dtype must be one of float32, float16, or bfloat16.");`
- **`loss/mse_loss_v2/op_host/arch22/mse_loss_v2_tiling.cpp:123`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_CHECK_IF(totalLength == 0, OP_LOGE(context->GetNodeName(), "The shape size of input should not be 0"), return);`
- **`loss/mse_loss_v2/op_host/arch35/mse_loss_v2_tiling_arch35.cpp:170`**
  - `G3-uninitialized-var` DataType dataType 声明未初始化。若紧随其后的 GetAttr/取值失败，就会使用未初始化值。
  - 证据：`ge::DataType dataType;`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result`**
  - `G23-stale-result-vs-source` 2/2 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - 证据：`源码最新 2026-07-28 10:48（末次功能性提交 1a0d908ae 新增 MSELossV2/PoissonNllLoss/MultiAddRmsNormDynamicQuant算子实现）｜stale：ttk_mse_loss_v2_full_result.csv、mse_3way_npu_result.csv`

### 🟡 组 6 · 原型与注册一致

- **`loss/mse_loss_v2`**
  - `G6-proto-not-found` 没找到 op_graph/*_proto.h，proto/def/infershape 三处属性类型一致性检查未能执行——不代表一致。
  - 证据：`loss/mse_loss_v2/op_graph 不存在或无 *_proto.h`

### 🟡 组 7 · 文档与实现一致

- **`loss/mse_loss_v2/README.md:12`**
  - `G7-product-support-overstated` Atlas 训练系列产品 标了「√」，但 canndev 的 ascend910 op_info_cfg 里没有 [MSELossV2] 段，该产品实际不支持，应为 ×。
  - 证据：`|  <term>Atlas 训练系列产品</term>    |     √    |`

### 🟡 组 9 · 交付件完整性

- **`loss/mse_loss_v2/op_host/config/ascend310p/mse_loss_v2_binary.json`**
  - `G9-binary-json-dtype-gap` mse_loss_v2_binary.json 的条目没覆盖 def 注册的 dtype：缺 ['bf16']。声称支持但没注册进 binary，binary 模式这些 dtype 匹配不上。
  - 证据：`def=['bf16', 'float', 'float16'] vs json=['float', 'float16']`
- **`loss/mse_loss_v2/tests/assets/golden.py`**
  - `G9-judged-unsure` [mse_loss_v2 的 golden 实现是否与 README 计算公式一致] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`README 公式：计算公式： 当`reduction`为`none`时： $$ \ell(x, y) = L = \{l_1,\dots,l_N\}^\top, \quad l_n = \left( x_n - y_n \right)^2, $$ 其中$x$是`self`，$y$是`target`，$N$是`batc`

### 🟡 组 15 · 转测交付件

- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV MSELossV2_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization 下现有：['gen_cases.py', 'ttk_mse_loss_v2_cases_full.csv', 'ttk_mse_loss_v2_full_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV MSELossV2_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization 下现有：['gen_cases.py', 'ttk_mse_loss_v2_cases_full.csv', 'ttk_mse_loss_v2_full_result.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization`**
  - `G15-05-whitelist-violation` 05/generalization/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：gen_cases.py、ttk_mse_loss_v2_cases_full.csv、ttk_mse_loss_v2_full_result.csv
  - 证据：`gen_cases.py、ttk_mse_loss_v2_cases_full.csv、ttk_mse_loss_v2_full_result.csv`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV MSELossV2_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance 下现有：['MSELossV2_performance_G_over_N.csv', 'PERF_SUMMARY.md', 'harness', 'mse_gpu_us.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV MSELossV2_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance 下现有：['MSELossV2_performance_G_over_N.csv', 'PERF_SUMMARY.md', 'harness', 'mse_gpu_us.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance`**
  - `G15-05-whitelist-violation` 05/performance/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：mse_gpu_us.csv、MSELossV2_performance_G_over_N.csv、PERF_SUMMARY.md
  - 证据：`mse_gpu_us.csv、MSELossV2_performance_G_over_N.csv、PERF_SUMMARY.md`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV MSELossV2_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision 下现有：['MSELossV2_precision_3way.csv', 'PRECISION_3WAY_SUMMARY.md', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV MSELossV2_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision 下现有：['MSELossV2_precision_3way.csv', 'PRECISION_3WAY_SUMMARY.md', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision`**
  - `G15-05-whitelist-violation` 05/precision/ 有 4 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：MSELossV2_precision_3way.csv、PRECISION_3WAY_SUMMARY.md、harness/mse_3way_cases.csv、harness/mse_3way_npu_result.csv
  - 证据：`MSELossV2_precision_3way.csv、PRECISION_3WAY_SUMMARY.md、harness/mse_3way_cases.csv、harness/mse_3way_npu_result.csv`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/06_operator_info.xlsx`**
  - `G15-handover-item-missing` 缺 06_operator_info.xlsx（转测算子信息表）。转测交付件是 **7 项不是 5** —— 06 算子信息表和 07 自验证报告表最常被漏。
  - 证据：`MSELossV2/ 下未找到 06_operator_info.xlsx`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/07_self_verification.xlsx`**
  - `G15-handover-item-missing` 缺 07_self_verification.xlsx（自验证报告表）。转测交付件是 **7 项不是 5** —— 06 算子信息表和 07 自验证报告表最常被漏。
  - 证据：`MSELossV2/ 下未找到 07_self_verification.xlsx`

### 🟡 组 16 · 声明-实现-测试三角

- **`loss/mse_loss_v2/op_host/mse_loss_v2_infershape.cpp`**
  - `G16-dynamic-rank-declared-no-impl` def 声明了 `DynamicRankSupportFlag(true)`，但 infershape 里没有任何 `IsUnknownRank` / `SetUnknownRank` 分支。x 为 -2 时 GetDim(i) 取到的是 -2 标记值，会把输出推成非法形状。仓内通行写法：`if (Ops::Base::IsUnknownRank(*xShape)) { Ops::Base::SetUnknownRank(*yShape); return GRAPH_SUCCESS; }`。
  - 证据：`def 有 DynamicRankSupportFlag(true)｜mse_loss_v2_infershape.cpp 无 IsUnknownRank`
- **`loss/mse_loss_v2/tests`**
  - `G16-judged-unsure` [mse_loss_v2 的空 Tensor 是否逐轴枚举过] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`测试里出现的含 0 shape 形态：['(0)', '(0,', ', 0)', ', 0,', '[0]']`
- **`loss/mse_loss_v2/tests/ut/op_host/test_mse_loss_v2_infershape.cpp`**
  - `G16-dynamic-rank-declared-untested` 声明支持动态 rank（README 或 def 的 DynamicRankSupportFlag），但 infershape UT 里没有 -2 / UNKNOWN_RANK 用例。红线 R4 点名过：-2 UNKNOWN_RANK 是转测表最常填 PASS 却没真验的一项。
  - 证据：`infershape UT 中无 -2/UNKNOWN_RANK`

### 🟡 组 17 · 测试工程质量

- **`loss/mse_loss_v2/tests/ut/op_kernel/gen_data/gen_data.py`**
  - `G17-random-input-no-seed` 用随机数造输入但没设种子。UT 每次输入不同，失败不可复现、无法回放定位；更要紧的是**边界语义会靠运气覆盖**——某些分支只在特定取值区间才走到，没种子就有一定概率整轮都没测到。设固定 seed，并补确定性的边界用例。
  - 证据：`gen_data.py 有随机调用、无 seed`

### 🟡 组 20 · 交付件内容判定（agent）

- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/02_design.md`**
  - `G20-judged-unsure` [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`| **空 tensor** | ❌ 不支持(任一维为 0 → tiling `GRAPH_FAILED`);对齐 A2。**无「可空轴」**(非归约轴亦不可空)。空张量由 aclnn L2 短路(none 原样/mean NAN/sum 0),不进 kernel。 |`
- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/04_golden/GOLDEN_REF.md`**
  - `G20-judged-unsure` [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`# MSELossV2 — golden 标杆脚本引用（04_golden）`

### 🟡 组 22 · 性能达标预判

- **`/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance/mse_gpu_us.csv`**
  - `G22-no-gpu-baseline` 性能 CSV 里取不到耗时比值（表头 ['testcase_name', 'dtype', 'reduction', 'numel', 'gpu_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列）。测试侧的性能达标判据是「NPU 耗时 / 基准芯片耗时 ≤ 阈值」，没有竞品基准列就评不了性能，转测会被要求补 GPU 对标数据。
  - 证据：`mse_gpu_us.csv：表头 ['testcase_name', 'dtype', 'reduction', 'numel', 'gpu_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列`

### 🟢 规范与卫生 38 条（已收起）

多数跑一遍 pre-commit 能统一清掉。

| 条数 | 规则 | 涉及文件 |
|---|---|---|
| 19 | `` | 19 个文件 |
| 9 | `` | 9 个文件 |
| 8 | `` | 1 个文件 |
| 2 | `` | 2 个文件 |

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | mse_loss_v2 扫描定义域 | 实现闭包 21 个文件，全在算子目录内 |
| 1 | 位宽与上界扫描 | 扫了 21 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 39 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 39 个改动文件 |
| 5 | MSELossV2 A2 契约对账 | canndev 910b ini 无该算子段 → 六维契约比对**未执行**（新算子 A2 不存在属正常，不代表 A5 超出） |
| 5 | MSELossV2 通路对账 | A2 侧一条通路都没查到（该算子 A2 可能不存在）→ **未执行**；A5 现有 无 |
| 7 | MSELossV2 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:×, ascend310p:√, ascend910:√}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:False, ascend310p:True, ascend910:False}；def AddConfig ['ascend310p', 'ascend910_93', 'ascend910b', 'ascend950'] |
| 5 | MSELossV2 A2 dtype 基线 | canndev 910b ini 无该算子段 → dtype 支持面比对**未执行**（不代表没问题；新算子 A2 在 canndev 不存在属正常） |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | mse_loss_v2 op_api_list 条目 | 本算子无 aclnn 接口（未见 op_api/aclnn_* 且 README 未明确声明）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | 跑通 golden golden.py | 入口 mse_loss_v2_golden（2 参）→ 输出 ()/float32　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 21 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 39 个改动文件 |
| 12 | 资料规范扫描 | 扫了 39 个改动文件里的文档/表格行 |
| 14 | DFX 与特殊值扫描 | 扫了 39 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | mse_loss_v2 dtype 三角 | def 注册 ['bfloat16', 'float16', 'float32'] 全部有 UT 覆盖　✅ |
| 16 | mse_loss_v2 校验反例三角 | 19 处失败分支 / UT 15 处期望失败断言 |
| 17 | mse_loss_v2 kernel UT 核数 | ICPU_RUN_KF blockDim 取值 ['blockDim']　不恒为 1（取值为变量,运行时核数未知,请人工确认确实多核跑过） |
| 19 | 语义判定候选点 | 定位到 10 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 2 个待判点　⚠️ 尚未派单判定 |
| 21 | mse_loss_v2 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 22 | mse_loss_v2 性能达标预判（MSELossV2_performance_G_over_N.csv） | 207 例｜由 npu_bin_perf_us / gpu_a100_us 直接算｜最差耗时比 0.062｜必然不达标 0 例（>1.2）、取决于芯片对 0 例（0.5~1.2） |
| 23 | mse_loss_v2 新鲜度 | 2 个结果产物｜源码最新 2026-07-28 10:48（末次功能性提交 1a0d908ae 新增 MSELossV2/PoissonNllLoss/MultiAddRmsNormDynamicQuant算子实现）→ 旧于源码 2 个｜binary 侧未查（未给 --vendor） |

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
| 18 | 基线未声明（仅查本仓，全称否定不成立） |
| 19 | 脚本定位候选点 + LLM 定向判定（本组不由正则下结论） |
| 20 | 交付件正文 + 06/07 表（脚本出题，LLM 判定；本组不由正则下结论） |
| 21 | 本算子 aclnn 文档的返回码表（测试侧 exception-design 的出题输入） × L2 实现里的校验落点；两侧都取不到时记为未执行 |
| 22 | test-bot-dev performance-evaluation 的芯片对阈值（950PR/A100=0.5、950DT/910B=1.0、默认 1.2）｜性能数据来源：用户指定路径 /workspace/zl_tmp/changwei_deliverables（非 git 目录，新鲜度未知） |
| 23 | 红线 R1：验证结果产物必须新于 ①算子源码 ②部署 binary —— **未给 --vendor，本侧未查**｜交付件来源：用户指定路径 /workspace/zl_tmp/changwei_deliverables（非 git 目录，新鲜度未知） |

## 跳过说明（这些组没有结论）

- 组 4（A2/A5 隔离与双代布局）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）
- 组 13（提交与 PR 卫生）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）
- 组 18（与 A2 既有实现差分）：**在 canndev(/workspace/zl_tmp/canndev) 内**没有该算子的 IR/InferShape；但本仓 def 注册了 ascend310p、ascend910_93、ascend910b —— **A2 实现在本仓**，不在 canndev。本组比的是 canndev 差分，对这类已迁移算子不适用；「本仓双代（arch22 vs arch35）差分」目前**没有规则覆盖**，属已知缺口，不要读成「与 A2 无差异」


---

# 二、转测交付件格式深查


扫描对象：`/workspace/zl_tmp/changwei_deliverables/MSELossV2`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-08-03

## 结论：14 条

## 交付件完整性（组 15）

- **G15-handover-item-missing** — 缺 06_operator_info.xlsx（转测算子信息表）。转测交付件是 **7 项不是 5** —— 06 算子信息表和 07 自验证报告表最常被漏。
  - 证据：MSELossV2/ 下未找到 06_operator_info.xlsx

- **G15-handover-item-missing** — 缺 07_self_verification.xlsx（自验证报告表）。转测交付件是 **7 项不是 5** —— 06 算子信息表和 07 自验证报告表最常被漏。
  - 证据：MSELossV2/ 下未找到 07_self_verification.xlsx

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV MSELossV2_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization 下现有：['gen_cases.py', 'ttk_mse_loss_v2_cases_full.csv', 'ttk_mse_loss_v2_full_result.csv']

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV MSELossV2_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/generalization 下现有：['gen_cases.py', 'ttk_mse_loss_v2_cases_full.csv', 'ttk_mse_loss_v2_full_result.csv']

- **G15-05-whitelist-violation** — 05/generalization/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：gen_cases.py、ttk_mse_loss_v2_cases_full.csv、ttk_mse_loss_v2_full_result.csv
  - 证据：gen_cases.py、ttk_mse_loss_v2_cases_full.csv、ttk_mse_loss_v2_full_result.csv

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV MSELossV2_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision 下现有：['MSELossV2_precision_3way.csv', 'PRECISION_3WAY_SUMMARY.md', 'harness']

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV MSELossV2_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/precision 下现有：['MSELossV2_precision_3way.csv', 'PRECISION_3WAY_SUMMARY.md', 'harness']

- **G15-05-whitelist-violation** — 05/precision/ 有 4 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：MSELossV2_precision_3way.csv、PRECISION_3WAY_SUMMARY.md、harness/mse_3way_cases.csv、harness/mse_3way_npu_result.csv
  - 证据：MSELossV2_precision_3way.csv、PRECISION_3WAY_SUMMARY.md、harness/mse_3way_cases.csv、harness/mse_3way_npu_result.csv

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV MSELossV2_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance 下现有：['MSELossV2_performance_G_over_N.csv', 'PERF_SUMMARY.md', 'harness', 'mse_gpu_us.csv']

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV MSELossV2_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MSELossV2/05_test_result/performance 下现有：['MSELossV2_performance_G_over_N.csv', 'PERF_SUMMARY.md', 'harness', 'mse_gpu_us.csv']

- **G15-05-whitelist-violation** — 05/performance/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：mse_gpu_us.csv、MSELossV2_performance_G_over_N.csv、PERF_SUMMARY.md
  - 证据：mse_gpu_us.csv、MSELossV2_performance_G_over_N.csv、PERF_SUMMARY.md

## 深度核查

- **[中] H-verdict-all-unknown** — `cst_oob_result` 这一列 1263 例**全部**是 UNKNOWN，说明这类检查根本没跑出结果，却随包交付了。要么补跑，要么说明为何不适用。　这两列对应**部署 binary** 通路的越界检查，全 UNKNOWN 说明泛化跑的是 JIT，没带 `--binary=release`——binary 专属的漏配与出包问题就验不到。
  - 证据：ttk_mse_loss_v2_full_result.csv 的 cst_oob_result：{'UNKNOWN': 1263}

## 内容判定（LLM 定向判定，脚本判不了的那部分）

- **G20-judged-unsure**（存疑，需人工确认）
  - [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

- **G20-judged-unsure**（存疑，需人工确认）
  - [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

## 本次核查了什么

| 检查项 | 依据 | 结果 |
|---|---|---|
| 7 项交付件齐备 | handover-deliverables | 有缺项 |
| 01 六节 / 02 九节骨架 | 固定格式 | 完整 |
| 05 三类结果非空 | 泛化/精度/性能 | 均非空 |
| 泛化规模 ≥ 800 例 | verification §4 | 达标 |
| 运行模式留痕 | 应记 `--binary=release --dynamic=false` | 有记录 |
| 判定列无整列 UNKNOWN | 结果 CSV | 有整列未出结果 |
| 06/07 表取值合规 | 红线 R4 | 合规 |
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | 2 条 |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。



---

# 三、A2/A5 隔离与提交卫生（组 4 / 13）

补跑方式：`check.py --base <merge-base> --head HEAD --groups 4,13`（算子模式无 diff 输入，这两组在算子模式下整组跳过）。
基线 merge-base `4bf7ee6d6`；全分支 196 条命中，按纪律四只取落在本算子目录的 **3 条**。

- **`loss/mse_loss_v2/op_host/arch35/mse_loss_v2_tiling_arch35.cpp:163`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/mse_loss_v2/op_host/mse_loss_v2_def.cpp:72`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`loss/mse_loss_v2/tests/ut/op_host/arch35/test_mse_loss_v2_tiling.cpp:193`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。
