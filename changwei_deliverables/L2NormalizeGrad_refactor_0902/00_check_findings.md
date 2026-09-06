# 代码检查报告 —— l2g_dim

- 生成时间：2026-09-03
- 扫描范围：58 个文件（算子目录全量），1 个算子目录（norm/l2_normalize_grad）
- 检查组：1、2、3、5、6、7、8、9、10、11、12、14、15、16、17、18、19、20、21、22、23、24、25、26、27

## 结论：40 条问题（🔴 3 / 🟡 4 / 🟢 33）


### 🔴 组 18 · 与 A2 既有实现差分

- **`norm/l2_normalize_grad`** `需人工复核`
  - `G18-handover-pathway-contradictory` 交付件对「GE 图」通路的表述**自相矛盾**：既写支持又写不支持。测试按哪一处排计划都可能错，评审也无从判定。请统一口径后再转测。
  - 证据：`01_requirement.md、02_design.md、03_spec.yaml：| GE 图 | ✅ | `REG_OP` + `L2NormalizeGradInferShape`(`nn_batch_norm_ops.cc:418`)+ TBE impl `l2_normalize_grad.p ｜ 属于 GE 梯度图内部反向算子(无框架直接来源、无 aclnn) ｜ dtype(fp16/fp32、无 bf16)、shape、`eps` 语义、GE-only 通路一律对齐 A2`

### 🔴 组 23 · 产物新鲜度（红线 R1）

- **`/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/05_test_result`**
  - `G23-stale-result-vs-source` 1/4 个验证结果产物**旧于算子源码**。源码改过之后这几条腿没重跑——红线 R1：内核一改，泛化/精度/性能/DFX 全部要重跑，别只补当下那条。旧结果得出的结论一律作废。
  - 证据：`源码最新 2026-09-03 20:43（末次功能性提交 2eef3eb22 refactor(l2_normalize_grad): dim 对齐 GE 语义、归约改平台接口、新增大 D 分块模板）｜stale：L2NormalizeGrad_invoke_path.csv`
- **`/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/05_test_result`**
  - `G23-stale-result-vs-binary` 1/4 个验证结果产物**旧于部署 binary(.o)**。跑这些结果时用的不是当前部署的 binary——比「旧于源码」更硬：说明验证跑完之后 binary 又被重新构建过。
  - 证据：`binary 最新 2026-09-03 18:21（L2NormalizeGrad_float16_high_performance.o）｜stale：L2NormalizeGrad_invoke_path.csv`

### 🟡 组 15 · 转测交付件

- **`/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/05_test_result/invoke_path/L2NormalizeGrad_invoke_path.csv`**
  - `G15-invoke-path-3party-perf-missing` geir 通路有 1/64 例没有 xpu_device_us 实测值。三方性能【静默失效】的典型表现（--xpu-perf 未生效或竞品调用失败），总体 PASS/FAIL 看不出来。
  - 证据：`L2NormalizeGrad/.../L2NormalizeGrad_invoke_path.csv`

### 🟡 组 16 · 声明-实现-测试三角

- **`norm/l2_normalize_grad/op_host/l2_normalize_grad_infershape.cpp`**
  - `G16-dynamic-rank-declared-no-impl` def 声明了 `DynamicRankSupportFlag(true)`，但 infershape 里没有任何 `IsUnknownRank` / `SetUnknownRank` 分支。x 为 -2 时 GetDim(i) 取到的是 -2 标记值，会把输出推成非法形状。仓内通行写法：`if (Ops::Base::IsUnknownRank(*xShape)) { Ops::Base::SetUnknownRank(*yShape); return GRAPH_SUCCESS; }`。
  - 证据：`def 有 DynamicRankSupportFlag(true)｜l2_normalize_grad_infershape.cpp 无 IsUnknownRank`

### 🟡 组 17 · 测试工程质量

- **`norm/l2_normalize_grad/tests/assets/gen_generalization.py`**
  - `G17-random-input-no-seed` 用随机数造输入但没设种子。UT 每次输入不同，失败不可复现、无法回放定位；更要紧的是**边界语义会靠运气覆盖**——某些分支只在特定取值区间才走到，没种子就有一定概率整轮都没测到。设固定 seed，并补确定性的边界用例。
  - 证据：`gen_generalization.py 有随机调用、无 seed`

### 🟡 组 27 · 资料内容 vs 实现

- **`norm/l2_normalize_grad/README.md:71`**
  - `G27-doc-attr-default-mismatch` 属性 `dim` 的默认值文档写的是 `空数组`，def 里是 `{}`——使用者照文档省略该参数就会算错（gnsq 的 beta 即此类）。
  - 证据：`表示归一化轴集合，默认值为空数组 [] （算子原型中记为 {} ）。每个元素取值范围为[- x .dim(),  x .dim()-1]，负值等价于该值加上 x .dim()；元素允许重复、乱序、正负混写，折算去重排序后生效（如 [1,1] 与 [1] 等价）。不传或传空数组表示`

### 🟢 组 10 · pre-commit 门禁

- **`tests/ut/common/any_value.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/array_ops.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/infershape_case_executor.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/op_impl_registry.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/test_cube_util.cpp`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/test_cube_util.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/tiling_case_executor.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/ut_op_common.cpp`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/ut_op_common.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`
- **`tests/ut/common/ut_op_util.h`**
  - `G10-missing-eof-newline` 文件末尾缺换行。end-of-file-fixer 会改它 → pre-commit 报 files were modified by this hook → Failed。
  - 证据：`最后一个字节不是 \n`

### 🟢 组 11 · CleanCode 度量

- **`norm/l2_normalize_grad/examples/test_geir_l2_normalize_grad.cpp:54`**
  - `G11-c-style-cast` 用了 C 风格强制转换，改成 static_cast / reinterpret_cast 等 C++ 风格。
  - 证据：`vector<float> v(size, (float)val);`
- **`norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_split_d.h:37`**
  - `G11-duplicate-code` 这 10 行与 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h:37 完全相同。CodeCheck 的重复代码规则会报（阈值 ≥10 行）。抽到共享头的自由函数里，共享头放纯头目录（不放 CMakeLists.txt），两处 include 调用。
  - 证据：`重复起点 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_split_d.h:37 ⇄ norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h:37`
- **`norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided.h:40`**
  - `G11-duplicate-code` 这 10 行与 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h:38 完全相同。CodeCheck 的重复代码规则会报（阈值 ≥10 行）。抽到共享头的自由函数里，共享头放纯头目录（不放 CMakeLists.txt），两处 include 调用。
  - 证据：`重复起点 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided.h:40 ⇄ norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h:38`
- **`norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided_split.h:40`**
  - `G11-duplicate-code` 这 10 行与 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided.h:37 完全相同。CodeCheck 的重复代码规则会报（阈值 ≥10 行）。抽到共享头的自由函数里，共享头放纯头目录（不放 CMakeLists.txt），两处 include 调用。
  - 证据：`重复起点 norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided_split.h:40 ⇄ norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided.h:37`
- **`norm/l2_normalize_grad/op_kernel/l2_normalize_grad.cpp:40`**
  - `G11-magic-number` 字面量 8000 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`if (TILING_KEY_IS(8000)) {`
- **`norm/l2_normalize_grad/op_kernel/l2_normalize_grad.cpp:44`**
  - `G11-magic-number` 字面量 7000 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`} else if (TILING_KEY_IS(7000)) {`
- **`norm/l2_normalize_grad/op_kernel/l2_normalize_grad.cpp:48`**
  - `G11-magic-number` 字面量 7010 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`} else if (TILING_KEY_IS(7010)) {`
- **`norm/l2_normalize_grad/op_kernel/l2_normalize_grad.cpp:52`**
  - `G11-magic-number` 字面量 7020 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`} else if (TILING_KEY_IS(7020)) {`
- **`norm/l2_normalize_grad/op_kernel/l2_normalize_grad.cpp:56`**
  - `G11-magic-number` 字面量 7030 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`} else if (TILING_KEY_IS(7030)) {`
- **`norm/l2_normalize_grad/tests/ut/op_host/arch35/test_l2_normalize_grad_tiling.cpp:89`**
  - `G11-oversized-function` RunTiling() 非空非注释 51 行，超过 CodeCheck 的 50 行阈值。抽 helper 拆开。
  - 证据：`RunTiling: 51 nloc(lizard)`
- **`tests/ut/common/test_cube_util.cpp:24`**
  - `G11-high-complexity` GetPlatFormInfos() 圈复杂度 18，超过通用阈值 15。分支/循环过密时按职责拆函数或用表驱动。
  - 证据：`GetPlatFormInfos: CCN=18, nloc=60`
- **`tests/ut/common/test_cube_util.cpp:24`**
  - `G11-oversized-function` GetPlatFormInfos() 非空非注释 60 行，超过 CodeCheck 的 50 行阈值。抽 helper 拆开。
  - 证据：`GetPlatFormInfos: 60 nloc(lizard)`
- **`tests/ut/common/tiling_case_executor.cpp:61`**
  - `G11-duplicate-code` 这 10 行与 tests/ut/common/infershape_case_executor.cpp:46 完全相同。CodeCheck 的重复代码规则会报（阈值 ≥10 行）。抽到共享头的自由函数里，共享头放纯头目录（不放 CMakeLists.txt），两处 include 调用。
  - 证据：`重复起点 tests/ut/common/tiling_case_executor.cpp:61 ⇄ tests/ut/common/infershape_case_executor.cpp:46`
- **`tests/ut/common/tiling_case_executor.cpp:109`**
  - `G11-magic-number` 字面量 4096 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`auto workspace = gert::ContinuousVector::Create<size_t>(4096);                                                                              `
- **`tests/ut/common/tiling_case_executor.cpp:179`**
  - `G11-high-complexity` GetPlatFormInfos() 圈复杂度 16，超过通用阈值 15。分支/循环过密时按职责拆函数或用表驱动。
  - 证据：`GetPlatFormInfos: CCN=16, nloc=60`
- **`tests/ut/common/tiling_case_executor.cpp:179`**
  - `G11-oversized-function` GetPlatFormInfos() 非空非注释 60 行，超过 CodeCheck 的 50 行阈值。抽 helper 拆开。
  - 证据：`GetPlatFormInfos: 60 nloc(lizard)`
- **`tests/ut/common/tiling_context_faker.cpp:253`**
  - `G11-c-style-cast` 用了 C 风格强制转换，改成 static_cast / reinterpret_cast 等 C++ 风格。
  - 证据：`OpTilingContextBuilder::Deterministic((int32_t)(intptr_t)(deterministicInfo));`
- **`tests/ut/common/tiling_context_faker.h:58`**
  - `G11-magic-number` 字面量 4096 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`uint64_t tilingDataSize = 4096)`
- **`tests/ut/common/tiling_context_faker.h:123`**
  - `G11-magic-number` 字面量 4096 直接写在代码里。抽成具名常量说明含义（若它是平台/硬件参数如核数，还应从 platform/tiling 动态取，见组 1）。
  - 证据：`uint64_t tilingDataSize_ = 4096;`
- **`tests/ut/common/ut_op_common.cpp:84`**
  - `G11-high-complexity` InferShapeTest() 圈复杂度 43，超过通用阈值 15。分支/循环过密时按职责拆函数或用表驱动。
  - 证据：`InferShapeTest: CCN=43, nloc=179`
- **`tests/ut/common/ut_op_common.cpp:84`**
  - `G11-oversized-function` InferShapeTest() 非空非注释 179 行，超过 CodeCheck 的 50 行阈值。抽 helper 拆开。
  - 证据：`InferShapeTest: 179 nloc(lizard)`
- **`tests/ut/common/ut_op_common.cpp:274`**
  - `G11-high-complexity` InferDataTypeTest() 圈复杂度 41，超过通用阈值 15。分支/循环过密时按职责拆函数或用表驱动。
  - 证据：`InferDataTypeTest: CCN=41, nloc=174`
- **`tests/ut/common/ut_op_common.cpp:274`**
  - `G11-oversized-function` InferDataTypeTest() 非空非注释 174 行，超过 CodeCheck 的 50 行阈值。抽 helper 拆开。
  - 证据：`InferDataTypeTest: 174 nloc(lizard)`

## ⏳ 待判定 21 条 —— 脚本**未下结论**

这些点脚本只能定位、判不了（可达性要跨函数追数据流，「是迁移还是 hack」要读懂意图）。**没人答 = 没有结论，既不是有问题也不是没问题，不许当成通过。**

1. **[32 位累加器 coreIdx_ 的上界]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_base.h:119`　uint32_t coreIdx_ = 0;
2. **[32 位累加器 usedCoreNum_ 的上界]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_base.h:120`　uint32_t usedCoreNum_ = 0;
3. **[L2NormalizeGrad 资料描述的支持范围是否与 A2 契约一致]** `norm/l2_normalize_grad/README.md`　---- A2 契约（来源：canndev ascend910b op_info_cfg）----
输入 x: dtype=float16、float32 format=ND required；y: dtype=floa
4. **[l2_normalize_grad 的 golden 实现是否与 README 计算公式一致]** `norm/l2_normalize_grad/tests/assets/golden.py`　README 公式：计算公式（沿属性`dim`指定的归约轴集合归约，keepdims广播回全形状）： $$ n = \max\left(\sqrt{\sum_{dim} x^2}, \ eps\right) $$ $$ 
5. **[空 Tensor 可达性：Process/Compute 入口无早退]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_empty.h:34`　__aicore__ inline void Process() {}
6. **[空 Tensor 可达性：Process/Compute 入口无早退]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_full_load.h:80`　__aicore__ inline void Process()
7. **[空 Tensor 可达性：Process/Compute 入口无早退]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_split_d.h:76`　__aicore__ inline void Process()
8. **[空 Tensor 可达性：Process/Compute 入口无早退]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided.h:86`　__aicore__ inline void Process()
9. **[空 Tensor 可达性：Process/Compute 入口无早退]** `norm/l2_normalize_grad/op_kernel/arch35/l2_normalize_grad_regbase_dx_strided_split.h:101`　__aicore__ inline void Process()
10. **[l2_normalize_grad 的空 Tensor 是否逐轴枚举过]** `norm/l2_normalize_grad/tests`　测试里出现的含 0 shape 形态：['(0)', '(0,', ', 0)', ', 0,', ', 0]', '[0,', '[0]']
11. **[风险声称已解决，是否属实]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/02_design.md`　近零行 clamp 区与 torch 发散(已澄清,非 bug)**:`‖x‖<eps` 时闭式解保留 `y·s` 校正项而真 autograd 无此项(01 §6.1、00 §2)。结论:这是 A2 定义,arch35
12. **[DFX 声明 vs 实现与验证]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/02_design.md`　| 空 tensor | `x.numel()==0`(任一维为 0)→ 独立 **TilingKey 8000**,输出 dx 为空、不进 compute;不报错。 |
13. **[golden 判据说明 vs 实际实现]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/04_golden/GOLDEN_REF.md`　# GOLDEN_REF — L2NormalizeGrad
14. **[07 表每格 PASS 的依据是否成立]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/07_self_verification.xlsx`　07_self_verification.xlsx
15. **[06_operator_info.xlsx 的「不涉及」依据]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/06_operator_info.xlsx`　aclnn接口、torch单算子接口、torch图模式接口、tf接口、onnx接口、融合规则名称
16. **[07_self_verification.xlsx 的「不涉及」依据]** `/tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv/L2NormalizeGrad/07_self_verification.xlsx`　通路验证
17. **[l2_normalize_grad 的功能说明与计算公式是否与内核实现一致]** `norm/l2_normalize_grad/README.md`　- 算子功能：前向L2Normalize（`y = x/max(sqrt(sum(x^2, dim)), eps)`）的反向算子。三输入`x`（前向输入）、`y`（前向输出，即归一化后的x）、`dy`（上游梯度），单输出
18. **[l2_normalize_grad 的约束说明是否属实且齐全]** `norm/l2_normalize_grad/README.md`　- `x`为空Tensor时，`dx`同为空Tensor。

- 入参`x`、`y`、`dy`三者的shape与数据类型必须完全一致，输出`dx`与之相同。

- 入参`x`支持1~8维；归约轴长度与张量元素数无额外上限
19. **[l2_normalize_grad 的 A5 独有约束是否在资料里独立描述、且未改动 A2 表述]** `norm/l2_normalize_grad/README.md`　---- arch35(A5) 侧独有拒收点 ----
l2_normalize_grad_tiling.cpp:73  OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoP
20. **[l2_normalize_grad 参数表里的语义描述是否与实现一致]** `norm/l2_normalize_grad/README.md`　x｜表示正向算子的输入，对应公式中的 x 。支持1~8维。 
y｜表示正向算子的输出，即归一化后的 x ，对应公式中的 y 。shape与数据类型与入参 x 一致。 
dy｜表示反向传回的梯度，对应公式中的 dy 。sh
21. **[l2_normalize_grad 资料里的数值/规模断言是否有代码依据]** `norm/l2_normalize_grad/README.md`　<td>表示归一化轴集合，默认值为空数组<code>[]</code>（算子原型中记为<code>{}</code>）。每个元素取值范围为[-<code>x</code>.dim(), <code>x</code>.di

## 执行记录（真跑过的检查，过与不过都在这）

| 组 | 查了什么 | 结果 |
|---|---|---|
| 0 | l2_normalize_grad 扫描定义域 | 实现闭包 46 个文件，其中 **29 个在算子目录之外**（tests/ut/common）—— 这些已并入扫描范围 |
| 1 | 位宽与上界扫描 | 扫了 46 个代码文件（tests/ 豁免） |
| 2 | 内存与计算安全扫描 | 扫了 58 个改动文件（kernel/host 分开判） |
| 3 | 校验与防护扫描 | 扫了 58 个改动文件 |
| 5 | L2NormalizeGrad 通路对账 | A2 ['GE 图'] vs A5 ['GE 图'] |
| 7 | L2NormalizeGrad 产品支持对账 | README 声明 {ascend950:√, ascend910_93:√, ascend910b:√, ascend310b:√, ascend310p:√, ascend910:√}；基线(canndev∪def) {ascend950:True, ascend910_93:True, ascend910b:True, ascend310b:True, ascend310p:True, ascend910:True}；def AddConfig ['ascend950'] |
| 6 | 原型三处一致比对 | 比对了 1 个算子的 proto×def×infershape 属性 |
| 9 | l2_normalize_grad op_api_list 条目 | 本算子无 aclnn 接口（README 明确声明不提供 aclnn 接口）→ 不该出现在 aclnn 清单里，**不缺条目**（通用清单 op_list.md 另行检查） |
| 9 | 跑通 golden golden.py | 入口 l2_normalize_grad_golden（3 参）→ 输出 (1, 1)/float64　✅ 可执行 |
| 10 | clang-format 18.1.8 --dry-run --Werror | 扫了 46 个 C/C++ 文件，0 个不合规　✅ 全部合规 |
| 11 | CleanCode 度量扫描 | 扫了 58 个改动文件 |
| 12 | l2_normalize_grad op_api_list.md 核对 | op_api_list.md 里没找到本算子条目 |
| 12 | 资料规范扫描 | 扫了 58 个改动文件里的文档/表格行；另按 §8 公共文档写作规范逐条核了 1 个算子的 README/op_list/op_api_list |
| 14 | DFX 与特殊值扫描 | 扫了 58 个改动文件（除零/空Tensor/inf-nan/golden往返 → 待判题） |
| 16 | l2_normalize_grad dtype 三角 | def 注册 ['float16', 'float32'] 全部有 UT 覆盖　✅ |
| 16 | l2_normalize_grad 空 Tensor 三角 | README 声明=是 / 实现早退=有 / UT 零元素用例=有 ✅ |
| 16 | l2_normalize_grad 校验反例三角 | 19 处失败分支 / UT 25 处期望失败断言 |
| 18 | L2NormalizeGrad A2 torch 通路 | 未给 op-plugin 路径 → torch 维未执行 |
| 18 | L2NormalizeGrad A2 torch 通路 | 未给 op-plugin 路径 → torch 维未执行 |
| 18 | l2_normalize_grad A2 支持范围清单 | 共 22 项，A2 实有 19 项：通路/GE 图；input 参数/x；dtype/x:float16；dtype/x:float32；format/x:ND；input 参数/y；dtype/y:float16；dtype/y:float32；format/y:ND；input 参数/dy；dtype/dy:float16；dtype/dy:float32；format/dy:ND；output 参数/dx… |
| 18 | l2_normalize_grad A2 InferShape 校验提取 | nn_batch_norm_ops.cc 提取到 0 处形状校验（该算子 A2 侧真无形状校验,或写法超出提取 idiom) |
| 19 | 语义判定候选点 | 定位到 10 个待判点　⚠️ 尚未派单判定 |
| 20 | 交付件内容判定候选点 | 定位到 6 个待判点　⚠️ 尚未派单判定 |
| 21 | l2_normalize_grad 异常用例预判 | 无 docs/aclnn*.md → 该算子不走 aclnn 通路，测试侧的 aclnn 异常轮次不适用 |
| 22 | l2_normalize_grad 性能达标预判（L2NormalizeGrad_performance.csv） | 151 例｜取 folded_G/N 列（判据：folded_G/N 低于该算子适用阈值即判不达标，阈值~1.2 之间挂待判定）｜均值 G/N 84.056(要求 >1.2)｜最低 G/N 6.752@l2_normalize_grad_rand0048_f32_k7020_2x256x32x7x2_d1(要求 >=0.5)｜低于下限 0 例 |
| 23 | l2_normalize_grad 新鲜度 | 4 个结果产物｜源码最新 2026-09-03 20:43（末次功能性提交 2eef3eb22 refactor(l2_normalize_grad): dim 对齐 GE 语义、归约改平台接口、新增大 D 分块模板）→ 旧于源码 1 个｜binary 最新 2026-09-03 18:21 → 旧于 binary 1 个 |
| 24 | l2_normalize_grad 非连续逐参数对账 | 无 aclnn 文档（缺失由组 9 报），本组无从比对 |
| 27 | l2_normalize_grad 确定性声明核实 | 未执行：op_api_list.md 里没有本算子条目（无 aclnn 接口的算子本就不登记） |
| 27 | l2_normalize_grad aclnn 文档比对 | 未执行：算子目录下没有 docs/aclnn*.md（GE 图内部算子多属此类）——按位比 dtype、README↔aclnn 一致性、两份文档产品支持矛盾三类均未查 |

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
| 9 | handover-deliverables §4 + 红线 R3 + **本仓多数派实测**：README.md 569/601、tests/assets 310/601、tests/ut/op_host 555/601、tests/ut/op_kernel 328/601、examples 547/601、op_graph 529/601、tests/st 340/601 |
| 10 | .pre-commit-config.yaml pinned：clang-format 18.1.8 / ruff 0.14.14；本机 clang-format 18.1.8 |
| 11 | CodeCheck 实测阈值：函数 nbnc>50、头文件>500 行、重复块≥10 行；圈复杂度>15（业界通用默认，CodeCheck 权威值取不到，本项按提示报、不作挡合入结论） |
| 12 | 基线未声明（仅查本仓，全称否定不成立） |
| 14 | common-issues §A6/B5/B7 + handover §6.x DFX 声明（仅查本仓改动文件） |
| 15 | handover-deliverables 的 7 项清单｜交付件来源：用户指定路径 /tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv（非 git 目录，新鲜度未知） |
| 16 | 算子自身的声明（README/def）× 实现（kernel/tiling/infershape）× 测试（tests/**）三方比对，不依赖外部对照物 |
| 17 | 测试文件自身的写法（仅查本仓 tests/ 与 op_kernel 入口） |
| 18 | canndev 同名算子的 IR 注释 + InferShape 函数体 + op_info_cfg |
| 19 | 脚本定位候选点 + LLM 定向判定（本组不由正则下结论） |
| 20 | 交付件正文 + 06/07 表（脚本出题，LLM 判定；本组不由正则下结论） |
| 21 | 本算子 aclnn 文档的返回码表（测试侧 exception-design 的出题输入） × L2 实现里的校验落点；两侧都取不到时记为未执行 |
| 22 | test-bot-dev performance-evaluation 的芯片对阈值（G/N 折算后的下限：950PR/A100=0.5、950DT/910B=1.0、默认 1.2）｜性能数据来源：用户指定路径 /tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv（非 git 目录，新鲜度未知） |
| 23 | 红线 R1：验证结果产物必须新于 ①算子源码 ②部署 binary(.o)｜交付件来源：用户指定路径 /tmp/claude-0/-workspace/d95e902c-6a2b-4c2c-b02b-04d8f716db4d/scratchpad/fin/deliv（非 git 目录，新鲜度未知） |
| 24 | aclnn 文档参数表（逐参数）× def 逐参数连续化策略 × aclnn 签名 ref 配对 |
| 25 | A2/A3 既有 IR 原型（发布包 op_graph/inc 遗留域头） > 本仓 IR proto > op_info_cfg > 文档表格 |
| 26 | 内置包可达性（op_graph/*_proto.h → merge_proto.py 合并产物） > 交付件通路声明 |
| 27 | 基线未声明（仅查本仓，全称否定不成立） |

## 跳过说明（这些组没有结论）

- 组 4（A2/A5 隔离与双代布局）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）
- 组 13（提交与 PR 卫生）：算子模式按目录全量扫，没有「本次改了什么」这个输入 → 本组跳过（要查请改用 --base/--head）
