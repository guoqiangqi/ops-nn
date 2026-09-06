# NonZeroWithValue 检查报告

- 生成时间：2026-08-03　｜　工具：changwei-code-check **v1.0.2**
- 被检代码：`/workspace/zl_tmp/ops-nn-fix8`（分支 fix/8ops-review-issues）
- 被检交付件：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue`
- 判定回填：5 条转为问题，剩 0 条未答（`judged-issue`=判为问题、`judged-unsure`=存疑或本轮未取证）

---

# 一、代码 + 交付件综合检查


- 生成时间：2026-08-03
- 扫描范围：22 个文件（算子目录全量），1 个算子目录（index/non_zero_with_value）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23

## 结论：58 条问题（🔴 5 / 🟡 22 / 🟢 31）


### 🔴 组 3 · 校验与防护

- **`index/non_zero_with_value/framework/non_zero_with_value_tf_plugin.cpp:25`**
  - `G3-uninitialized-var` DataType outputDataType 声明未初始化。若紧随其后的 GetAttr/取值失败，就会使用未初始化值。
  - 证据：`ge::DataType outputDataType;`
- **`index/non_zero_with_value/framework/non_zero_with_value_tf_plugin.cpp:26`**
  - `G3-getattr-unchecked` GetAttr() 返回值未校验，无法确认属性是否取到；取失败时后续会用到未定义/未初始化的值。
  - 证据：`op.GetAttr("output_type", outputDataType);`
- **`index/non_zero_with_value/op_host/arch35/non_zero_with_value_tiling_arch35.cpp:89`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_CHECK_IF(valueDtypeSize_ <= 0, OP_LOGE(context_->GetNodeName(), "invalid x dtype size."),`
- **`index/non_zero_with_value/op_host/non_zero_with_value_infershape.cpp:52`**
  - `G3-bare-op-loge` 输入校验用了裸 OP_LOGE。红线 R6：shape/dtype/value 校验必须用 OP_LOGE_FOR_INVALID_*_WITH_REASON，它还会 REPORT_PREDEFINED_ERR_MSG 做结构化错误上报（EZ0009/EZ0010），给用户可读报错。
  - 证据：`OP_LOGE(context->GetNodeName(), "NonZeroWithValue requires 2D input, got rank %zu.", xShape->GetDimNum()),`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result`**
  - `G23-stale-result-vs-source` 4/4 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - **部分整改（2026-08-04）：泛化腿已重跑，994/994 PASS。** 判定通路同时改造：原来由外部脚本
    `compare_batch.py` 在 TTK 之外自行下结论（TTK 自身永远判 FAIL——它整块比对含未定义 padding 尾，
    通过率恰好退化为非零密度），现改为 `tests/assets/golden.py` 里的 `NonZeroWithValueSpec.compare`
    由 TTK 调用、**由 TTK 输出 `precision_status`**；4 个已失效的外部判定脚本
    （`compare_batch.py`/`batch_compare.py`/`plan_batches.py`/`golden_plugin.py`）随之删除。
    **剩余 3 条腿（精度/性能/DFX）仍为旧产物，结论依旧作废，待重跑。**
  - 证据：`源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）｜stale：results.csv、NonZeroWithValue_performance.xlsx、NonZeroWithValue_precision.xlsx、NonZeroWithValue_generalization_func.xlsx`

### 🟡 组 5 · A5 支持面 ⊇ A2

- **`index/non_zero_with_value/op_host/non_zero_with_value_def.cpp`** `⏸ 复核完成，暂不整改（2026-08-04）`
  - `G5-attr-default-mismatch` 属性 `transpose` 默认值与 A2 不一致：A2 `true`，A5 `false`。默认值不同意味着不传该属性时行为就不同，这是静默的功能差异。
  - 证据：`A2=true vs A5=false`
  - **复核结论：意见成立。** A2 两个源本身不一致——GE 原型 IR(`array_ops.h`) 写 `false`，
    算子信息库(`aic-ascend910b-ops-info.ini`) 写 `attr_transpose.defaultValue=true`。全量比对
    910b 信息库与 IR 的 282 个 bool 属性，279 个一致、仅 3 个不一致，`NonZeroWithValue.transpose`
    是其中之一 —— 说明该 `true` 是刻意声明：aicore 只支持 `transpose=true`（`check_supported`
    拒绝 false），信息库默认成 `true` 才能让「省略该属性」落在被支持的取值上。
  - **处置：暂不整改，保持 `Bool(false)`。** 三个候选方案都有代价，且 A2 自身矛盾导致不存在
    「既内部自洽、又逐层等同 A2」的解：
    | 方案 | 内部自洽 | 逐层等同 A2 |
    |---|---|---|
    | proto=false + def=false（现状） | ✅ | ❌ 信息库层不同 |
    | proto=true + def=true | ✅ | ❌ 原型层偏离 A2 |
    | proto=false + def=true（照搬 A2） | ❌ 继承 A2 的矛盾 | ✅ |
    选现状的理由：tiling 读的是 `context->GetAttrs()`（来自 GE 节点，取**原型 IR** 默认值），
    信息库 `defaultValue` 服务的是算子选择/TBE 编译层 —— 若如此，改 def 只改声明不改运行时行为，
    等于用一个未验证的收益换一个确定的内部不一致。**哪层实际生效未经验证**（需重新出包做运行时
    实验才能判定），在判定清楚前不动。
  - **风险与兜底：** 现状下若图省略 `transpose`，A5 由 tiling 明确拒绝
    （`OP_CHECK_IF(!(*transposePtr), OP_LOGE("...only supports transpose=true."))`），不会静默算错；
    A2 同样只支持 `true`（`check_supported` 拒绝 false）。即支持面一致，差异仅在「省略属性」这一
    入口的声明层。**遗留待办：重新出包后做一次省略该属性的运行时实验，据结果再定是否改默认值。**

### 🟡 组 8 · 声明与使用的差集

- **`index/non_zero_with_value/op_host/arch35/non_zero_with_value_tiling_arch35.h:38`**
  - `G8-tilingdata-dead-field` TilingData 字段 numTailCore 在 op_kernel/ 全目录中从未被读取，属冗余字段。建议移除，或加注释说明保留原因。
  - 证据：`TILING_DATA_FIELD_DEF(int64_t, numTailCore);`
- **`index/non_zero_with_value/op_host/arch35/non_zero_with_value_tiling_arch35.h:62`**
  - `G8-tilingdata-dead-field` TilingData 字段 tilingKey 在 op_kernel/ 全目录中从未被读取，属冗余字段。建议移除，或加注释说明保留原因。
  - 证据：`TILING_DATA_FIELD_DEF(int64_t, tilingKey);`

### 🟡 组 9 · 交付件完整性

- **`index/non_zero_with_value/examples`**
  - `G9-deliverable-missing` 缺 调用示例（GE 图 / aclnn）。本仓 542 个算子里有 484 个（89%）带这一项，属既定约定。
  - 证据：`index/non_zero_with_value/ 下未找到 examples；本仓 542 个算子里有 484 个（89%）带这一项，属既定约定`
- **`index/non_zero_with_value/tests/assets/golden.py`**
  - `G9-golden-not-torch` golden 只用了 numpy。**golden 必须用 torch 实现，测试侧不接受 numpy 标杆。**纯公式/numpy 手写的参照与被测内核容易犯同一个错，拿和内核一样烂的参照去比，会把精度短板伪装成达标（in_training/instance 的朴素累加比真竞品差 4~5 倍，用 np.sum 当参照时完全看不出来）。改用 torch 重写。
  - 证据：`golden.py 里没有 torch.*/F.* 计算调用`

### 🟡 组 15 · 转测交付件

- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV NonZeroWithValue_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization 下现有：['NonZeroWithValue_generalization_func.xlsx', 'RESULTS_12dtype.md', 'nzv_gen.csv', 'nzv_gen_all12.csv', 'results.csv', 'results.json', 'scripts']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization`**
  - `G15-05-csv-name-nonstandard` 05/generalization 缺固定名 CSV NonZeroWithValue_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization 下现有：['NonZeroWithValue_generalization_func.xlsx', 'RESULTS_12dtype.md', 'nzv_gen.csv', 'nzv_gen_all12.csv', 'results.csv', 'results.json', 'scripts']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization`**
  - `G15-05-whitelist-violation` 05/generalization/ 有 7 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：scripts/、NonZeroWithValue_generalization_func.xlsx、results.csv、results.json、nzv_gen.csv、RESULTS_12dtype.md
  - 证据：`scripts/、NonZeroWithValue_generalization_func.xlsx、results.csv、results.json、nzv_gen.csv、RESULTS_12dtype.md`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV NonZeroWithValue_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance 下现有：['NonZeroWithValue_performance.xlsx', 'npu_perf_detail.csv', 'perf_g_over_n_detail.csv', 'perf_gen_npu.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance`**
  - `G15-05-csv-name-nonstandard` 05/performance 缺固定名 CSV NonZeroWithValue_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance 下现有：['NonZeroWithValue_performance.xlsx', 'npu_perf_detail.csv', 'perf_g_over_n_detail.csv', 'perf_gen_npu.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance`**
  - `G15-05-whitelist-violation` 05/performance/ 有 4 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：npu_perf_detail.csv、perf_gen_npu.csv、perf_g_over_n_detail.csv、NonZeroWithValue_performance.xlsx
  - 证据：`npu_perf_detail.csv、perf_gen_npu.csv、perf_g_over_n_detail.csv、NonZeroWithValue_performance.xlsx`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV NonZeroWithValue_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision 下现有：['NonZeroWithValue_precision.xlsx', 'precision_3way_detail.csv', 'precision_detail.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision`**
  - `G15-05-csv-name-nonstandard` 05/precision 缺固定名 CSV NonZeroWithValue_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision 下现有：['NonZeroWithValue_precision.xlsx', 'precision_3way_detail.csv', 'precision_detail.csv']`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision`**
  - `G15-05-whitelist-violation` 05/precision/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：NonZeroWithValue_precision.xlsx、precision_detail.csv、precision_3way_detail.csv
  - 证据：`NonZeroWithValue_precision.xlsx、precision_detail.csv、precision_3way_detail.csv`

### 🟡 组 16 · 声明-实现-测试三角

- **`index/non_zero_with_value/op_host/non_zero_with_value_def.cpp`**
  - `G16-dtype-declared-untested` def 注册了 bool、double、float16、float32、int16、int32、int64、int8、uint16、uint32、uint64、uint8，但测试里找不到 bool、double、float16、int16、int64、int8、uint16、uint32、uint64、uint8 的用例。声明支持就要有对应用例，否则那条 dtype 路径从未被验证过。
  - 证据：`declared=['bool', 'double', 'float16', 'float32', 'int16', 'int32', 'int64', 'int8', 'uint16', 'uint32', 'uint64', 'uint8'] tested=['float32', 'int32']`
- **`index/non_zero_with_value/tests`**
  - `G16-judged-unsure` [non_zero_with_value 的空 Tensor 是否逐轴枚举过] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`测试里出现的含 0 shape 形态：['(0)', '(0,']`

### 🟡 组 20 · 交付件内容判定（agent）

- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/02_design.md`**
  - `G20-judged-unsure` [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。 
  - 证据：`[实现细节,非风险] 输出排布锚定 A2,不锚 NonZero 模板名**:**输出排布的权威是 A2 算法**(已摸清:坐标主序 `res_gm(2,num)`,`[0,:]`=行/`[1,:]`=列)。NonZero arch35 仅作 VF idiom + 多核压缩的**结构参照**,不是排布`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/02_design.md`**
  - `G20-judged-unsure` [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`| **空 tensor** | numel==0 → 走 TilingKey 1000(null),`count=0`,value/index 不写(或写 0 长度)。 |`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/04_golden/GOLDEN_REF.md`**
  - `G20-judged-unsure` [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`# NonZeroWithValue golden 标杆 —— 位置标记`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/06_operator_info.xlsx`**
  - `G20-judged-unsure` [06_operator_info.xlsx 的「不涉及」依据] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。 
  - 证据：`torch 单算子接口、torch 图模式接口、tf 接口、onnx 接口、融合规则名称`

### 🟡 组 22 · 性能达标预判

- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance/npu_perf_detail.csv`**
  - `G22-no-gpu-baseline` 性能 CSV 里取不到耗时比值（表头 ['testcase', 'group', 'numel', 'bin_perf_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列）。测试侧的性能达标判据是「NPU 耗时 / 基准芯片耗时 ≤ 阈值」，没有竞品基准列就评不了性能，转测会被要求补 GPU 对标数据。
  - 证据：`npu_perf_detail.csv：表头 ['testcase', 'group', 'numel', 'bin_perf_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列`
- **`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance/perf_gen_npu.csv`**
  - `G22-no-gpu-baseline` 性能 CSV 里取不到耗时比值（表头 ['testcase', 'group', 'density', 'numel', 'npu_bin_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列）。测试侧的性能达标判据是「NPU 耗时 / 基准芯片耗时 ≤ 阈值」，没有竞品基准列就评不了性能，转测会被要求补 GPU 对标数据。
  - 证据：`perf_gen_npu.csv：表头 ['testcase', 'group', 'density', 'numel', 'npu_bin_us'] 里没有 NPU/GPU 耗时列，也没有 G/N 比值列`

### 🟢 规范与卫生 31 条（已收起）

多数跑一遍 pre-commit 能统一清掉。

| 条数 | 规则 | 涉及文件 |
|---|---|---|
| 27 | `` | 2 个文件 |
| 1 | `` | 1 个文件 |
| 1 | `` | 1 个文件 |
| 1 | `` | 1 个文件 |
| 1 | `` | 1 个文件 |

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | non_zero_with_value 扫描定义域 | 实现闭包 12 个文件，全在算子目录内 |
| 1 | 位宽与上界扫描 | 扫了 12 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 22 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 22 个改动文件 |
| 5 | NonZeroWithValue 通路对账 | A2 ['GE 图', 'TF plugin'] vs A5 ['GE 图', 'TF plugin'] |
| 7 | NonZeroWithValue 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:×, ascend310p:√, ascend910:×}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:False, ascend310p:True, ascend910:False}；def AddConfig ['ascend950'] |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | non_zero_with_value op_api_list 条目 | 本算子无 aclnn 接口（未见 op_api/aclnn_* 且 README 未明确声明）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | non_zero_with_value golden vs 公式 | README 里没有计算公式段 → L3 正确性对拍**未执行** |
| 9 | 跑通 golden golden.py | 入口 __golden_non_zero_with_value（1 参）→ 输出 (8,)/float32、(16,)/int32、(1,)/int32　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 12 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 22 个改动文件 |
| 12 | 资料规范扫描 | 扫了 22 个改动文件里的文档/表格行 |
| 14 | DFX 与特殊值扫描 | 扫了 22 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | non_zero_with_value dtype 三角 | def 注册 ['bool', 'double', 'float16', 'float32', 'int16', 'int32', 'int64', 'int8', 'uint16', 'uint32', 'uint64', 'uint8']，UT 覆盖 ['float32', 'int32'] |
| 16 | non_zero_with_value 校验反例三角 | 12 处失败分支 / UT 12 处期望失败断言 |
| 16 | non_zero_with_value 属性 transpose 分支 | true / false 两侧均有用例　✅ |
| 18 | non_zero_with_value vs A2 InferShape 校验 | A2 有 1 处形状校验（常量 ['2']）；本仓守卫常量 ['2'] |
| 19 | 语义判定候选点 | 定位到 13 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 5 个待判点　⚠️ 尚未派单判定 |
| 21 | non_zero_with_value 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 22 | non_zero_with_value 性能达标预判（perf_g_over_n_detail.csv） | 203 例｜由 npu_bin_us / gpu_kernel_us 直接算｜最差耗时比 0.178｜必然不达标 0 例（>1.2）、取决于芯片对 0 例（0.5~1.2） |
| 23 | non_zero_with_value 新鲜度 | 4 个结果产物｜源码最新 2026-08-01 16:49（末次功能性提交 af2ee7e9a fix: 补齐 4 算子 ascend950 binary.json 注册配置，修正 GroupNormSiluQuant 动态 rank 推导与 23 个算子 golden 参照失真）→ 旧于源码 4 个｜binary 侧未查（未给 --vendor） |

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


扫描对象：`/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue`
生成方式：`changwei-code-check/scripts/scan_handover.py`（可重复执行）
生成时间：2026-08-03

## 结论：14 条

## 交付件完整性（组 15）

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV NonZeroWithValue_generalization.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization 下现有：['NonZeroWithValue_generalization_func.xlsx', 'RESULTS_12dtype.md', 'nzv_gen.csv', 'nzv_gen_all12.csv', 'results.csv', 'results.json', 'scripts']

- **G15-05-csv-name-nonstandard** — 05/generalization 缺固定名 CSV NonZeroWithValue_generalization_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/generalization 下现有：['NonZeroWithValue_generalization_func.xlsx', 'RESULTS_12dtype.md', 'nzv_gen.csv', 'nzv_gen_all12.csv', 'results.csv', 'results.json', 'scripts']

- **G15-05-whitelist-violation** — 05/generalization/ 有 7 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：scripts/、NonZeroWithValue_generalization_func.xlsx、results.csv、results.json、nzv_gen.csv、RESULTS_12dtype.md
  - 证据：scripts/、NonZeroWithValue_generalization_func.xlsx、results.csv、results.json、nzv_gen.csv、RESULTS_12dtype.md

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV NonZeroWithValue_new_precision_3way.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision 下现有：['NonZeroWithValue_precision.xlsx', 'precision_3way_detail.csv', 'precision_detail.csv']

- **G15-05-csv-name-nonstandard** — 05/precision 缺固定名 CSV NonZeroWithValue_new_precision_3way_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/precision 下现有：['NonZeroWithValue_precision.xlsx', 'precision_3way_detail.csv', 'precision_detail.csv']

- **G15-05-whitelist-violation** — 05/precision/ 有 3 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：NonZeroWithValue_precision.xlsx、precision_detail.csv、precision_3way_detail.csv
  - 证据：NonZeroWithValue_precision.xlsx、precision_detail.csv、precision_3way_detail.csv

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV NonZeroWithValue_performance.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance 下现有：['NonZeroWithValue_performance.xlsx', 'npu_perf_detail.csv', 'perf_g_over_n_detail.csv', 'perf_gen_npu.csv']

- **G15-05-csv-name-nonstandard** — 05/performance 缺固定名 CSV NonZeroWithValue_performance_summary.csv。§5 要求每阶段恰好明细+说明两个 CSV（<Op>_<阶段>.csv / _summary.csv),用别的名字评审对不上。
  - 证据：/workspace/zl_tmp/changwei_deliverables/NonZeroWithValue/05_test_result/performance 下现有：['NonZeroWithValue_performance.xlsx', 'npu_perf_detail.csv', 'perf_g_over_n_detail.csv', 'perf_gen_npu.csv']

- **G15-05-whitelist-violation** — 05/performance/ 有 4 项不合 §5 白名单（顶层只允许 明细+说明 两个固定名 CSV;其余进 raw/*.csv 或 harness/*.py,sh,cpp,h)。例：npu_perf_detail.csv、perf_gen_npu.csv、perf_g_over_n_detail.csv、NonZeroWithValue_performance.xlsx
  - 证据：npu_perf_detail.csv、perf_gen_npu.csv、perf_g_over_n_detail.csv、NonZeroWithValue_performance.xlsx

## 深度核查

- **[低] H-table-many-na**（需人工复核） — 06_operator_info.xlsx 的 [算子信息] 里「不涉及」有 5 处。占比偏高时逐格复核一遍——「不涉及」要有依据，不是默认值。
  - 证据：不涉及 ×5

## 内容判定（LLM 定向判定，脚本判不了的那部分）

- **G20-judged-unsure**（存疑，需人工确认）
  - [风险声称已解决，是否属实] §8 标题为「风险与已解决」，正文却仍含未闭环项（『待真机 full_load/big_mask 复核』『is_target atomic 待 ST 验证』『待多核 ST 验证不踩踏』『待真机确认阈值』『混合 dtype 存疑待核』等）。叠加组 23（结果产物旧于源码），这些待验证项目前没有闭环证据。修法：把未闭环项从「已解决」拆到「遗留风险」小节，或补跑验证后再归入已解决。

- **G20-judged-unsure**（存疑，需人工确认）
  - [DFX 声明 vs 实现与验证] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

- **G20-judged-unsure**（存疑，需人工确认）
  - [golden 判据说明 vs 实际实现] 未判定：本轮未取证。需逐条读交付件正文/测试用例后判断，**不代表没问题**。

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
| 判定列无整列 UNKNOWN | 结果 CSV | 正常 |
| 06/07 表取值合规 | 红线 R4 | 有问题 |
| 内容判定（DFX/golden/表格依据/风险声称） | LLM 定向判定 | 4 条 |

> **仍未覆盖**：01/02 方案设计本身是否合理、性能数据是否达标、
> 精度容差取值是否恰当——这些需人工审阅。
> 内容判定那一行若显示「未派单」，说明**只查了格式没查内容**，别当成没问题。



---

# 三、A2/A5 隔离与提交卫生（组 4 / 13）

补跑方式：`check.py --base <merge-base> --head HEAD --groups 4,13`（算子模式无 diff 输入，这两组在算子模式下整组跳过）。
基线 merge-base `4bf7ee6d6`；全分支 196 条命中，按纪律四只取落在本算子目录的 **2 条**。

- **`index/non_zero_with_value/op_host/arch35/non_zero_with_value_tiling_arch35.cpp:72`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

- **`index/non_zero_with_value/op_host/non_zero_with_value_def.cpp:18`**
  - `G4-team-slang-naming` 代码/注释里出现了 A2 / A5 这类团队私下叫法。红线 R8：用规范写法（isRegBase / ascend950 / ascend910b），学其他算子命名。

> **查过且不成立（留痕不报）**：canndev 有 [NonZeroWithValue] 段，但本仓 def 未注册非 ascend950 的 soc、也无 arch22/非 arch35 内核 → 本仓不产出 A2 产物，1 处非 arch35 改动碰不到 A2，**不构成红线 R2**
