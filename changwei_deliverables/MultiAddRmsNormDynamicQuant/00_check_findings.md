# MultiAddRmsNormDynamicQuant 检查报告

- 生成时间：2026-08-03　｜　工具：changwei-code-check **v1.0.2**
- 被检代码：`/workspace/zl_tmp/ops-nn-fix8`（分支 fix/8ops-review-issues）
- 被检交付件：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant`
- 判定回填：9 条转为问题，剩 0 条未答（`judged-issue`=判为问题、`judged-unsure`=存疑或本轮未取证）

---

# 一、代码 + 交付件综合检查


- 生成时间：2026-08-03
- 扫描范围：47 个文件（算子目录全量），1 个算子目录（norm/multi_add_rms_norm_dynamic_quant）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23

## 结论：95 条问题（🔴 28 / 🟡 15 / 🟢 52）


### 🔴 组 3 · 校验与防护

- **`norm/multi_add_rms_norm_dynamic_quant/op_graph/fusion_pass/multi_add_rms_norm_dynamic_quant_fusion_pass.cpp:150`**
  - `G3-getattr-unchecked` GetAttr() 返回值未校验，无法确认属性是否取到；取失败时后续会用到未定义/未初始化的值。
  - 证据：`node.GetAttr("index", index);`
- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_tiling.cpp:309`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 同文件同类还有 **14 处**：行 318、321、359、374、376、384、387、393、398、403、406、447、449、456
  - 证据：`OP_LOGE(this->context_->GetNodeName(), "Input xa shape dimnum must be within [1, 8]."), return false);`
- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:71`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 同文件同类还有 **6 处**：行 326、328、330、332、333、335
  - 证据：`OP_LOGE(nodeName.c_str(), "Dtype check invalid, %s dtype is %s, not in supportDtypeList.", srcName.c_str(),`

### 🔴 组 14 · DFX 与特殊值

- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_single_row.h:200`**
  - `G14-judged-unsure` [浮点除法的兜底是不是多余的除零保护] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`float scaleTemp = ((maxTemp == 0) ? (1.0f) : (this->quantMax / maxTemp));`
- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_split_reduce.h:151`**
  - `G14-judged-unsure` [整型除零可达性：除数 powerSplit_] 除数 powerSplit_ 来自 tilingParams.powerSplit，有 3 处赋值（tiling_arch35.cpp:514/558/572），其中 GetSingleRowPowerSplit(numN) 的返回值下界我没有追到。需确认三条路径都不产出 0，否则 kernel 侧整型除零。修法：tiling 写回前加 powerSplit>=1 的断言/兜底。 
  - 证据：`uint64_t powerTailLoop = powerTail / powerSplit_;`
- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_split_reduce.h:152`**
  - `G14-judged-unsure` [整型除零可达性：除数 powerSplit_] 除数 powerSplit_ 来自 tilingParams.powerSplit，有 3 处赋值（tiling_arch35.cpp:514/558/572），其中 GetSingleRowPowerSplit(numN) 的返回值下界我没有追到。需确认三条路径都不产出 0，否则 kernel 侧整型除零。修法：tiling 写回前加 powerSplit>=1 的断言/兜底。 
  - 证据：`uint64_t powerTailTail = powerTail % powerSplit_;`
- **`norm/multi_add_rms_norm_dynamic_quant/tests/assets/golden.py:84`**
  - `G14-golden-int-via-fp32` golden 把整型值经 fp32 中转后又转回整型——fp32 尾数 24 位装不下 INT32_MAX（会舍入到 2^31，再转回 int 越界），大整数值在比对前已被污染，必出假失败（foreach_mul_scalar golden 实锤）。整型路径应纯整数计算（宽位乘+回绕），不要经 float32。
  - 证据：`q = normed * _to_torch(smooth).to(torch.float32)`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result`**
  - `G23-stale-result-vs-source` 11/11 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - 证据：`源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）｜stale：marnd_full_result.csv、marnd_full_result_prefp32_backup.csv、marnd_rerun_result.csv、marnd_rerun_final_result.csv、marnd_prec_result.csv`

### 🟡 组 9 · 交付件完整性

- **`norm/multi_add_rms_norm_dynamic_quant/tests/assets/golden.py`**
  - `G9-judged-unsure` [multi_add_rms_norm_dynamic_quant 的 golden 实现是否与 README 计算公式一致] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`README 公式：计算公式： $$ x_{1}=x_{1a}+x_{1bOptional}+x_{1cOptional}+x_{1dOptional}+x_{1eOptional} (x_{1}为长度为1到5的listOfTensor) $$ $$ x=x_{1}+x_{2} $$ $$ y = \operatorn`

### 🟡 组 15 · 转测交付件

- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV MultiAddRmsNormDynamicQuant_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization 下现有：['MultiAddRmsNormDynamicQuant_generalization_func.xlsx', 'README.md', 'full_run', 'harness', 'rerun', 'rerun_final', 'rerun_final_manifest.txt']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV MultiAddRmsNormDynamicQuant_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization 下现有：['MultiAddRmsNormDynamicQuant_generalization_func.xlsx', 'README.md', 'full_run', 'harness', 'rerun', 'rerun_final', 'rerun_final_manifest.txt']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization`**
  - `G15-05-whitelist-violation` 05/generalization/ 有 6 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：full_run/、rerun/、rerun_final/、MultiAddRmsNormDynamicQuant_generalization_func.xlsx、rerun_final_manifest.txt、README.md
  - 证据：`full_run/、rerun/、rerun_final/、MultiAddRmsNormDynamicQuant_generalization_func.xlsx、rerun_final_manifest.txt、README.md`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV MultiAddRmsNormDynamicQuant_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance 下现有：['MultiAddRmsNormDynamicQuant_performance.xlsx', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV MultiAddRmsNormDynamicQuant_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance 下现有：['MultiAddRmsNormDynamicQuant_performance.xlsx', 'harness']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance`**
  - `G15-05-whitelist-violation` 05/performance/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：MultiAddRmsNormDynamicQuant_performance.xlsx、harness/perf_gpu_result.json、harness/gpu_perf.json
  - 证据：`MultiAddRmsNormDynamicQuant_performance.xlsx、harness/perf_gpu_result.json、harness/gpu_perf.json`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV MultiAddRmsNormDynamicQuant_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision 下现有：['MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx', 'README.md', 'dump_run', 'harness', 'inf_nan', 'marnd_npu_dumps']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV MultiAddRmsNormDynamicQuant_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision 下现有：['MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx', 'README.md', 'dump_run', 'harness', 'inf_nan', 'marnd_npu_dumps']`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision`**
  - `G15-05-whitelist-violation` 05/precision/ 有 5 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：marnd_npu_dumps/、inf_nan/、dump_run/、README.md、MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx
  - 证据：`marnd_npu_dumps/、inf_nan/、dump_run/、README.md、MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx`

### 🟡 组 16 · 声明-实现-测试三角

- **`norm/multi_add_rms_norm_dynamic_quant/tests`**
  - `G16-judged-unsure` [multi_add_rms_norm_dynamic_quant 的空 Tensor 是否逐轴枚举过] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`测试里出现的含 0 shape 形态：['(0)', '(0,', ', 0)', ', 0,', '[0]']`

### 🟡 组 20 · 交付件内容判定（agent）

- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/02_design.md`**
  - `G20-judged-unsure` [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。 
  - 证据：`[已定案] 空 tensor / 500 empty 分支**：A2 multi_add 入口 tilingKey 仅 1/2/3（normal/single_row/cut_d），**无 empty 分支**，README 明确"不支持空 Tensor" → arch35 **不移植参照的 500`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/04_golden/GOLDEN_REF.md`**
  - `G20-judged-unsure` [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`# MultiAddRmsNormDynamicQuant golden 标杆 —— 位置标记`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/06_operator_info.xlsx`**
  - `G20-judged-unsure` [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`aclnn 接口、torch 单算子接口、torch 图模式接口、tf 接口、onnx 接口`
- **`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/07_self_verification.xlsx`**
  - `G20-judged-unsure` [07_self_verification.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`通路验证`

### 🟢 规范与卫生 52 条（已收起）

多数跑一遍 pre-commit 能统一清掉。

| 条数 | 规则 | 涉及文件 |
|---|---|---|
| 17 | `` | 3 个文件 |
| 14 | `` | 14 个文件 |
| 8 | `` | 6 个文件 |
| 5 | `` | 5 个文件 |
| 3 | `` | 3 个文件 |
| 3 | `` | 1 个文件 |
| 2 | `` | 2 个文件 |

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | multi_add_rms_norm_dynamic_quant 扫描定义域 | 实现闭包 30 个文件，全在算子目录内 |
| 1 | 位宽与上界扫描 | 扫了 30 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 47 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 47 个改动文件 |
| 5 | MultiAddRmsNormDynamicQuant A2 契约对账 | canndev 910b ini 无该算子段 → 六维契约比对**未执行**（新算子 A2 不存在属正常，不代表 A5 超出） |
| 5 | MultiAddRmsNormDynamicQuant 通路对账 | A2 ['GE 图'] vs A5 ['GE 图'] |
| 7 | MultiAddRmsNormDynamicQuant 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:×, ascend310p:×, ascend910:×}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:False, ascend310p:False, ascend910:False}；def AddConfig ['ascend910_93', 'ascend910b', 'ascend950'] |
| 5 | MultiAddRmsNormDynamicQuant A2 dtype 基线 | canndev 910b ini 无该算子段 → dtype 支持面比对**未执行**（不代表没问题；新算子 A2 在 canndev 不存在属正常） |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | multi_add_rms_norm_dynamic_quant op_api_list 条目 | 本算子无 aclnn 接口（未见 op_api/aclnn_* 且 README 未明确声明）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | 跑通 golden golden.py | 入口 multi_add_rms_norm_dynamic_quant_golden（3 参）→ 输出 (2, 4)/int8、()/object、(2, 4)/float32、(2, 4)/float32、(2,)/float32、()/object　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 30 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 47 个改动文件 |
| 12 | 资料规范扫描 | 扫了 47 个改动文件里的文档/表格行 |
| 14 | DFX 与特殊值扫描 | 扫了 47 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | multi_add_rms_norm_dynamic_quant dtype 三角 | def 注册 ['bfloat16', 'float16', 'float32', 'int8'] 全部有 UT 覆盖　✅ |
| 16 | multi_add_rms_norm_dynamic_quant 空 Tensor 三角 | README 声明=是 / 实现早退=有 / UT 零元素用例=有 ✅ |
| 16 | multi_add_rms_norm_dynamic_quant 校验反例三角 | 24 处失败分支 / UT 116 处期望失败断言 |
| 17 | multi_add_rms_norm_dynamic_quant kernel UT 核数 | ICPU_RUN_KF blockDim 取值 ['blockDim']　不恒为 1（取值为变量,运行时核数未知,请人工确认确实多核跑过） |
| 17 | multi_add_rms_norm_dynamic_quant/golden.py 随机种子 | 已设固定 seed　✅ |
| 19 | 语义判定候选点 | 定位到 18 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 5 个待判点　⚠️ 尚未派单判定 |
| 21 | multi_add_rms_norm_dynamic_quant 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 22 | multi_add_rms_norm_dynamic_quant 性能达标预判 | /workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance 下没有 CSV → **未执行**（性能结果还没产出，不代表达标） |
| 23 | multi_add_rms_norm_dynamic_quant 新鲜度 | 11 个结果产物｜源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）→ 旧于源码 11 个｜binary 侧未查（未给 --vendor） |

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


扫描对象：`/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-08-03

## 结论：15 条

## 交付件完整性（组 15）

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV MultiAddRmsNormDynamicQuant_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization 下现有：['MultiAddRmsNormDynamicQuant_generalization_func.xlsx', 'README.md', 'full_run', 'harness', 'rerun', 'rerun_final', 'rerun_final_manifest.txt']

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV MultiAddRmsNormDynamicQuant_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/generalization 下现有：['MultiAddRmsNormDynamicQuant_generalization_func.xlsx', 'README.md', 'full_run', 'harness', 'rerun', 'rerun_final', 'rerun_final_manifest.txt']

- **G15-05-whitelist-violation** — 05/generalization/ 有 6 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：full_run/、rerun/、rerun_final/、MultiAddRmsNormDynamicQuant_generalization_func.xlsx、rerun_final_manifest.txt、README.md
  - 证据：full_run/、rerun/、rerun_final/、MultiAddRmsNormDynamicQuant_generalization_func.xlsx、rerun_final_manifest.txt、README.md

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV MultiAddRmsNormDynamicQuant_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision 下现有：['MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx', 'README.md', 'dump_run', 'harness', 'inf_nan', 'marnd_npu_dumps']

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV MultiAddRmsNormDynamicQuant_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/precision 下现有：['MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx', 'README.md', 'dump_run', 'harness', 'inf_nan', 'marnd_npu_dumps']

- **G15-05-whitelist-violation** — 05/precision/ 有 5 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：marnd_npu_dumps/、inf_nan/、dump_run/、README.md、MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx
  - 证据：marnd_npu_dumps/、inf_nan/、dump_run/、README.md、MultiAddRmsNormDynamicQuant_new_precision_3way.xlsx

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV MultiAddRmsNormDynamicQuant_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance 下现有：['MultiAddRmsNormDynamicQuant_performance.xlsx', 'harness']

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV MultiAddRmsNormDynamicQuant_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/MultiAddRmsNormDynamicQuant/05_test_result/performance 下现有：['MultiAddRmsNormDynamicQuant_performance.xlsx', 'harness']

- **G15-05-whitelist-violation** — 05/performance/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：MultiAddRmsNormDynamicQuant_performance.xlsx、harness/perf_gpu_result.json、harness/gpu_perf.json
  - 证据：MultiAddRmsNormDynamicQuant_performance.xlsx、harness/perf_gpu_result.json、harness/gpu_perf.json

## 深度核查

- **[低] H-table-many-na**（需人工复核） — 06_operator_info.xlsx 的 [转测算子信息] 里「不涉及」有 5 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×5

- **[低] H-table-many-na**（需人工复核） — 07_self_verification.xlsx 的 [自验证报告] 里「不涉及」有 5 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×5

## 内容判定（LLM 定向判定，脚本判不了的那部分）

- **G20-judged-unsure**（存疑，需人工确认）
  - [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。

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
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | 4 条 |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。



---

# 三、A2/A5 隔离与提交卫生（组 4 / 13）

补跑方式：`check.py --base <merge-base> --head HEAD --groups 4,13`（算子模式无 diff 输入，这两组在算子模式下整组跳过）。
基线 merge-base `4bf7ee6d6`；全分支 196 条命中，按纪律四只取落在本算子目录的 **9 条**。

- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_def.cpp:92`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_infershape.cpp:106`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_tiling.h:0`**
  - `G4-a2-path-touched` 该算子在**本仓**产出 A2 产物（def 注册了 ascend910_93、ascend910b），而本次改动落在非 arch35 路径上。红线 R2：A5 交付不得改动 A2 的功能或原型，差异必须靠 soc 隔离（GetSocVersion()==ASCEND950 / IsRegbase() 分支）或拆独立 op_kernel/arch35/。开发机是 A5，A2 被污染验不出来。

- **`norm/multi_add_rms_norm_dynamic_quant/op_host/multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp:375`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase.h:70`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_common.h:54`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_perf.h:69`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/op_kernel/arch35/multi_add_rms_norm_dynamic_quant_regbase_split_reduce.h:84`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`norm/multi_add_rms_norm_dynamic_quant/tests/ut/op_host/arch35/test_multi_add_rms_norm_dynamic_quant_infershape.cpp:36`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。
