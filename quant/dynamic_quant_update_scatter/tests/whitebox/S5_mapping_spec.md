# dynamic_quant_update_scatter 参数映射

## 概述

算子对 int8 的 var 缓存做「动态量化 + scatter 原地更新」：把 float16/bfloat16 的 updates 按最后一维逐行做 per-row 动态对称量化（可选先乘 smooth_scales），量化结果 int8 写入 var 的由 indices 指定的位置，对应的 float32 行量化系数写入 var_scale 的同一位置。输入为 var、var_scale、indices、updates、smooth_scales（可选），输出为 var、var_scale 两个与同名输入 shape 完全相同的 tensor。平台为 ASCEND950（npu_arch=DAV_3510，core_count=72，ub_size=248KB），仅走 regbase tiling，tiling key 恒为 0。

## dtype

各 tensor 的数据类型由各自的 case 参数控制，彼此不共享一个全局 dtype 参数。var 的数据类型由 case 参数 `var_dtype` 控制，合法取值只有 int8。var_scale 的数据类型由 case 参数 `var_scale_dtype` 控制，合法取值只有 float32。indices 的数据类型由 case 参数 `indices_dtype` 控制，合法取值为 int32 与 int64。updates 的数据类型由 case 参数 `updates_dtype` 控制，合法取值为 float16 与 bfloat16。smooth_scales 没有独立的 dtype 参数，它的数据类型恒等于 updates 的数据类型（源码在 tiling_arch35.cpp 第 230 至 232 行强制校验二者一致）。两个输出中，var 的数据类型跟随输入 var（int8），var_scale 的数据类型固定为 float32。

## shape 构造参数

（以下三小节为 mapper 生成提供完整语义描述）

### 总览

参数按层级分类如下。case key 表示该参数在 case dict 中的字段名，控制关系表示它影响哪个 tensor 的哪个维度。本算子 S2P2_param_def.json 的所有形状维度都落在 per_dtype 层，没有 group 级层维度；per_dtype 层里 shape_layout、batch_layout、axis_layout 三个字段都是 compound 维度，采样后其子键被展开为 case 中的独立标量字段。

- shape_layout（compound）：case key 为 rank、axis、var4dHead、quantReptNum、originalLastDim。rank 决定 var / var_scale / updates 三者共同的维度数；axis 决定 scatter 轴在这三个 tensor 中的维度索引；var4dHead 是 var 与 updates 在 dim 1 到 dim axis-1 这一段所有维度的乘积；quantReptNum 是 var 与 updates 在 dim axis+1 到 dim rank-2 这一段所有维度的乘积；originalLastDim 是 var / updates 的末维 dim rank-1，同时也是 smooth_scales 的唯一维度。
- batch_layout（compound）：case key 为 indicesRank、updates4dBatch、var4dBatch。indicesRank 决定 indices 的维度数（1 或 2），是路由性质的参数；updates4dBatch 控制 updates.dim_0 且同时控制 indices.dim_0；var4dBatch 控制 var.dim_0 与 var_scale.dim_0。
- axis_layout（compound）：case key 为 var4dAxis、updates4dAxis。var4dAxis 控制 var.dim_axis 与 var_scale.dim_axis；updates4dAxis 控制 updates.dim_axis。
- hasSmoothScales（路由参数）：case key 为 hasSmoothScales，取 0 表示 smooth_scales 不下发（该输入为 None，对应 path T1K1），取 1 表示下发（对应 path T1K2）。它不决定任何 dim 数值，只决定 smooth_scales 这个可选输入是否存在。
- axisAttrNegative（路由参数）：case key 为 axisAttrNegative，取 0 表示 axis 属性按正值下发，取 1 表示下发 axis 减 rank 的负值。它不改变任何 tensor 的 shape，只改变属性 axis 的下发形态，用于覆盖 tiling_arch35.cpp 第 158 行的负轴归一化分支。
- path、key、_group、var_dtype、var_scale_dtype、indices_dtype、updates_dtype、reduce 均不是 shape 构造参数。

### 各参数语义详解

**rank / axis**（shape_layout 的子维度）：rank 是 var、var_scale、updates 三者共同的维度数，合法范围由 operator_model 的 var.rank 给出为 3 到 8，实际枚举值为 3、4、5。axis 是 scatter 轴索引，必须满足 0 < axis < rank-1，即只支持内轴，不支持首轴与末轴（tiling_arch35.cpp 第 104 行与第 159 至 161 行）。默认值 rank 取 4、axis 取 2。

**var4dHead**（shape_layout 的子维度）：它是 MergeTo4D 之后的 head 分量，等于 var（也等于 updates，因为二者在非 scatter 轴上逐维相等）在 dim 1 到 dim axis-1 这一段全部维度的乘积（tiling_arch35.cpp 第 116 至 120 行）。mapper 需要把它分解为 axis-1 个因子填回这一段；当 axis 等于 1 时这一段为空，此时 var4dHead 必然为 1，分解结果为空元组。默认值 1。

**quantReptNum**（shape_layout 的子维度）：它是每个 scatter 位置上量化行的重复次数，等于 MergeTo4D 之后的 tail 分量除以 originalLastDim，也就是 var（同 updates）在 dim axis+1 到 dim rank-2 这一段全部维度的乘积。mapper 需要把它分解为 rank-axis-2 个因子填回这一段；当 axis 等于 rank-2 时这一段为空，此时 quantReptNum 必然为 1，分解结果为空元组。默认值 1。

**originalLastDim**（shape_layout 的子维度）：它就是 updates 的末维，源码在 tiling_arch35.cpp 第 201 行直接取 updates.shape 的最后一维作为 originalLastDim；由于 updates 与 var 在所有 i>=1 且 i != axis 的维度上逐维相等，它同时也是 var 的末维。它还是 smooth_scales 的唯一维度长度（tiling_arch35.cpp 第 286 至 290 行要求 smooth_scales 为 rank 1 且元素数等于 originalLastDim）。默认值 128。

**merge 后 tail 的合法性**：var 的 merge tail 等于 quantReptNum 乘 originalLastDim，必须能被 32 整除（int8 的 32 字节块对齐，tiling_arch35.cpp 第 278 至 280 行）。这一约束已由 S2P2_param_def.json 的 shape_layout 枚举保证，mapper 只需照搬采样值，不需要再做调整。

**indicesRank**（batch_layout 的子维度，路由性质）：indices 的维度数，只能为 1 或 2（tiling_arch35.cpp 第 188 至 189 行）。为 1 时 indices 的 shape 是长度 updates4dBatch 的一维；为 2 时 shape 是 updates4dBatch 行乘 2 列，第二维必须恰为 2（tiling_arch35.cpp 第 190 至 192 行）。它同时决定 indices 值的语义与合法值域（见下方 §输入 tensor.indices）。默认值 1。

**updates4dBatch**（batch_layout 的子维度）：控制 updates.dim_0，并且 indices.dim_0 恒等于它（tiling_arch35.cpp 第 265 至 268 行要求 updates4d.batch 等于 indices.shape[0]）。默认值 1。

**var4dBatch**（batch_layout 的子维度）：控制 var.dim_0 与 var_scale.dim_0，必须大于等于 updates4dBatch。默认值 1。

**var4dAxis / updates4dAxis**（axis_layout 的子维度）：var4dAxis 控制 var.dim_axis 与 var_scale.dim_axis；updates4dAxis 控制 updates.dim_axis；必须满足 updates4dAxis 小于等于 var4dAxis（tiling_arch35.cpp 第 272 至 274 行）。默认值均为 1。

**hasSmoothScales**（路由参数）：为 0 时 smooth_scales 输入取 None（mapper 在 inputs dict 中把 smooth_scales 的值置为 None），对应 tiling_arch35.cpp 第 202 至 208 行的 nullptr 分支与 kernel 模板实参 false；为 1 时 smooth_scales 取一维 shape，长度 originalLastDim。默认值 0。

**axisAttrNegative**（路由参数）：为 0 时属性 axis 取 case 中的 axis 值本身；为 1 时属性 axis 取 axis 减 rank，归一化后与正值等价。默认值 0。

### 映射规则汇总

- 所有 shape 构造参数在 case 中已完成采样，全部是标量字段，mapper 用 `_resolve_param` 直接读取，不做任何额外随机。
- var 的 shape 从左到右依次拼接为：dim 0 取 var4dBatch；dim 1 到 dim axis-1 这 axis-1 个维度由 var4dHead 做 balanced 分解得到；dim axis 取 var4dAxis；dim axis+1 到 dim rank-2 这 rank-axis-2 个维度由 quantReptNum 做 balanced 分解得到；dim rank-1 取 originalLastDim。
- updates 的 shape 与 var 完全同构，只有两处不同：dim 0 取 updates4dBatch 而非 var4dBatch，dim axis 取 updates4dAxis 而非 var4dAxis。head 段与 tail 中段必须复用与 var 完全相同的分解结果，不能各自独立分解，否则会违反 updates 与 var 在非 scatter 轴逐维相等的约束（tiling_arch35.cpp 第 252 至 259 行）。
- var_scale 的 shape 取 var 的前 rank-1 个维度，末维固定为 1（tiling_arch35.cpp 第 243 至 250 行）。
- indices 的 shape 在 indicesRank 为 1 时是 (updates4dBatch,)，在 indicesRank 为 2 时是 (updates4dBatch, 2)。
- smooth_scales 在 hasSmoothScales 为 0 时为 None，为 1 时是 (originalLastDim,)。
- 分解一律使用 balanced 策略，parts 为 0 时返回空元组。

## 维度数（ndim）

var 的 ndim 合法范围为 3 到 8，由 case 参数 rank 直接给定，实际枚举 3、4、5。var_scale 与 updates 的 ndim 与 var 同步（operator_model 中二者 rank 均为 sync_with var）。indices 的 ndim 合法范围为 1 到 2，由 case 参数 indicesRank 给定。smooth_scales 的 ndim 恒为 1。两个输出的 ndim 分别与输入 var、var_scale 相同。

## 输入 tensor

### var（REQUIRED）

ndim 合法范围 [3, 8]，实际由 case 参数 rank 给定。var_scale 与 updates 的 ndim 与它相等。

特殊的轴约束：
- dim 0：取 var4dBatch，必须大于等于 updates 的 dim 0。
- dim 1 到 dim axis-1：乘积等于 var4dHead；axis 为 1 时该段为空。
- dim axis：取 var4dAxis，必须大于等于 updates 的 dim axis；axis 必须满足 0 < axis < rank-1。
- dim axis+1 到 dim rank-2：乘积等于 quantReptNum；axis 为 rank-2 时该段为空。
- dim rank-1：取 originalLastDim。
- merge 到 4D 后 tail 分量（quantReptNum 乘 originalLastDim）必须被 32 整除。
- 所有维度必须为正；ShapeSize 对任何 dim 小于等于 0 直接返回失败，故不支持空 tensor。

dtype 由 case 参数 var_dtype 给定，恒为 int8。

### var_scale（REQUIRED）

ndim 与 var 相同。它的 shape 在 dim 0 到 dim rank-2 上与 var 逐维相等，末维 dim rank-1 固定为 1。元素数恒等于 var 元素数除以 originalLastDim，即每个量化行对应一个 scale。不支持空 tensor。dtype 由 case 参数 var_scale_dtype 给定，恒为 float32。

### indices（REQUIRED）

ndim 合法范围 [1, 2]，由 case 参数 indicesRank 给定。

特殊的轴约束：
- dim 0：恒等于 updates 的 dim 0，即 updates4dBatch。
- dim 1（仅 indicesRank 为 2 时存在）：固定为 2。
- 不支持空 tensor。

dtype 由 case 参数 indices_dtype 给定，合法值为 int32 与 int64。

indices 是控制量，它的值被 kernel 的 GetOutputOffset（op_kernel/arch35/dynamic_quant_update_scatter_regbase.h 第 97 至 118 行）直接用于计算 GM 偏移，且全程没有任何越界检查，任何负值或越界值都会造成非法访存并表现为假失败。因此 mapper 必须按每条用例的真实 shape 逐条计算 indices 的 `_value_domain` 并写入该 tensor 的 spec，不得沿用 operator_model 里的静态 fallback 值（该静态值 min 0 max 0 只是对任意合法 shape 都成立的保守下界）。计算规则如下：indicesRank 为 1 时，输出 batch 索引恒等于 update batch 索引，indices 的每个元素只贡献轴起点，合法域为闭区间 0 到 var4dAxis 减 updates4dAxis；indicesRank 为 2 时，偶数位元素是输出 batch 索引、奇数位元素是轴起点，二者共用同一个一维值域，故取两者的交集，合法域为闭区间 0 到「var4dBatch 减 1」与「var4dAxis 减 updates4dAxis」二者的较小值。两种情形的下界恒为 0，上界恒大于等于 0（因为 updates4dAxis 小于等于 var4dAxis 且 var4dBatch 大于等于 1），故值域永不为空，也永不出现负值或越界值。该 per-case 值域在 Step 5c 合并阶段必须原样保留，禁止被 operator_model 的静态 value_domain 覆盖。

indices 的实际元素值在上板时由 tests/assets/golden.py 的 `__input__` 钩子按 shape 无条件重新生成（TTK kernel 模式经 ttk/core_modules/npu/op/input_generation.py 第 260 至 270 行生效），钩子生成的是 arange 取模的不重叠索引，故 indices 的任何 data_range 变体与基线逐位完全相同、零信息量。据此 Step 5c/5d 的 data_range one-hot 展开必须把 indices 排除在展开维度之外。

### updates（REQUIRED）

ndim 与 var 相同。

特殊的轴约束：
- dim 0：取 updates4dBatch，必须小于等于 var 的 dim 0，且恒等于 indices 的 dim 0。
- dim 1 到 dim axis-1：与 var 对应维度逐维相等（复用 var4dHead 的同一份分解）。
- dim axis：取 updates4dAxis，必须小于等于 var 的 dim axis。
- dim axis+1 到 dim rank-2：与 var 对应维度逐维相等（复用 quantReptNum 的同一份分解）。
- dim rank-1：取 originalLastDim，与 var 末维相等。
- merge 后 tail 必须能被 originalLastDim 整除；totalSegments 必须能被 quantReptNum 整除。
- 不支持空 tensor。

dtype 由 case 参数 updates_dtype 给定，合法值为 float16 与 bfloat16。

### smooth_scales（REQUIRED）

说明：operator_model 中该输入的 param_type 为 OPTIONAL，指的是它可以不下发（传 nullptr）；就 mapper 的构造分支而言它是单 tensor，走 REQUIRED 分支，故此处按 02-step5a-mapper.md 的派发规则标注为 REQUIRED。是否下发由路由参数 hasSmoothScales 决定：为 0 时 inputs 中该项的值为 None，为 1 时为单 tensor。ndim 恒为 1，shape 恒为 (originalLastDim,)。dtype 与 updates 相同（sync_with updates）。不支持空 tensor。

## 输出 tensor

### var（REQUIRED）

它的 shape 与输入 var 完全相同（infershape.cpp 第 36 至 41 行，rule 为 same_as_input）。dtype 跟随输入 var，恒为 int8。语义上是对输入 var 的原地 scatter 更新结果。

### var_scale（REQUIRED）

它的 shape 与输入 var_scale 完全相同（infershape.cpp 第 43 至 48 行，rule 为 same_as_input）。dtype 固定为 float32。

## 属性

### 属性参与性判定

reduce 出现在 tiling_arch35.cpp 第 152 至 154 行的校验分支（三个合法值 update、none、空串以外直接返回 GRAPH_FAILED），属于参与代码路径的属性，生成本节段落。axis 出现在 tiling_arch35.cpp 第 158 至 161 行的归一化与内轴校验分支，并且决定 MergeTo4D 的切分位置，是最核心的路由属性，生成本节段落。两者均参与，无需忽略的属性。

### reduce

来自 case["reduce"]（string）。case 中恒存在，缺失时按 default("update") 取值。三个合法取值 update、none、空串均不写入 tiling data，只走属性校验分支。

### axis

来自 case["axis"]（int）与 case["axisAttrNegative"]（int）共同决定：axisAttrNegative 为 0 时属性值取 case["axis"]，为 1 时取 case["axis"] 减 case["rank"]。缺失时 axis 按 default(2)、axisAttrNegative 按 default(0) 取值。属性 axis 与 case 参数 axis 同名但取值可能不同（负值形态），mapper 组装 params 时用归一化前的下发值覆盖 case 中的 axis 字段。

### const input tensor 处理

本算子的 _def.cpp 没有任何 `.ValueDepend()` 标记，故没有 const input，不生成 §const input 段落。indices 虽然是值敏感的控制量，但它不是 const input（值不在编译期确定，不影响输出 shape 推导），它的值由 tests/assets/golden.py 的 `__input__` 钩子在运行时按 shape 重新生成，mapper 只负责给出 shape、dtype 与 `_value_domain`。

## 空 tensor 策略

本算子不生成任何空 tensor 变体，目标条数为 0。依据：tiling_arch35.cpp 第 89 至 99 行的 ShapeSize 对任何 dim 小于等于 0 直接返回 false，第 194 至 199 行据此让 tiling 返回 GRAPH_FAILED，空 tensor 根本无法进入 kernel，构造出来只能得到一批必然失败的用例，没有覆盖价值。故 Step 5c 的 `supplement_empty_cases` 直接返回空列表。

## 网络用例映射

（本节由 Step 5b 生成）

S2P1_low_configs.json 的每条 config 提供 network_name、layer_context、shapes（含 var_shape、var_scale_shape、indices_shape、updates_shape、smooth_scales_shape）与 dtypes 五个字段。5b 的任务是把这些显式 shape 反解为 §shape 构造参数 中定义的算子参数，使得 S5_case_mapper.map_case 正向构造出的 shape 与 config 给出的 shape 逐维一致。反解规则如下。

rank 直接取 var_shape 的长度。axis 通过比较 var_shape 与 updates_shape 反解：取满足 0 < i < rank-1 且 var_shape[i] 不等于 updates_shape[i] 的最小 i；若不存在这样的 i（即 updates 在所有内轴上都与 var 相等，例如全量覆盖写入），则退化取 rank-2，因为本批 config 的 scatter 轴语义上恒为倒数第二维。

var4dBatch 直接取 var_shape[0]；updates4dBatch 直接取 updates_shape[0]。var4dHead 取 var_shape 从 dim 1 到 dim axis-1 的乘积（乘积映射）。var4dAxis 取 var_shape[axis]；updates4dAxis 取 updates_shape[axis]。originalLastDim 取 updates_shape 的最后一维。quantReptNum 取 var_shape 从 dim axis+1 到 dim rank-1 的乘积再除以 originalLastDim（乘积映射后相除）。indicesRank 取 indices_shape 的长度。

dtype 映射：var_dtype 固定填 int8，var_scale_dtype 固定填 float32，updates_dtype 直接取 config 的 dtypes 字段（其取值 float16 / bfloat16 与算子侧合法值一一对应）。indices_dtype 从 layer_context 文本中提取——该字段以 "indices (int32)"、"indices (int64)" 或 "indices int32" 等形态显式标注了索引位宽，用正则在 indices 一词之后就近匹配 int32 或 int64，匹配不到时取 default("int32")。

hasSmoothScales 取 1 当且仅当 config 的 shapes.smooth_scales_shape 非 null，否则取 0；path 相应取 T1K2 或 T1K1，key 固定为 0。

attr 补全：reduce 取 default("update")，不做采样；axisAttrNegative 取 default(0)，即网络用例一律按正值下发 axis，负轴归一化分支由 path 用例覆盖。_group 固定为 "network"。

本算子没有 DYNAMIC 输入，故无 tensor_count 映射。

一致性自检：反解得到的参数经 map_case 正向构造后，var_shape、var_scale_shape、updates_shape、indices_shape、smooth_scales_shape 五者必须与 config 原值逐维完全相同；var4dHead 与 quantReptNum 的 balanced 分解在 config 的 head 段与 tail 中段各只有 0 个或 1 个维度时是唯一的，故此自检对本批 15 条 config 均可通过。

## 验证规则（指导 S5_verify_mapper.py 生成）

| 层 | 检查内容 | 推导来源 |
|----|---------|---------|
| L1 | var/var_scale/updates 三者 ndim 相等且在 [3,8]；indices ndim 在 [1,2] 且 rank 2 时末维为 2；indices.dim_0 等于 updates.dim_0；var_scale 前 rank-1 维与 var 相等且末维为 1；updates 在非 scatter 轴与 var 逐维相等；updates.dim_0 小于等于 var.dim_0；updates.dim_axis 小于等于 var.dim_axis；merge tail 被 32 整除；merge tail 被 originalLastDim 整除；var 元素数被 originalLastDim 整除且 var_scale 元素数等于二者之商；totalSegments 被 quantReptNum 整除；smooth_scales 为 None 或 (originalLastDim,)；所有维度为正；归一化后的 axis 属性满足 0 < axis < rank-1；reduce 属于三个合法值；indices 的 `_value_domain` 存在、type 为 range、min 为 0、max 大于等于 0 且等于 §输入 tensor.indices 给出的上界 | 本文档 §shape 构造参数 至 §输出 tensor |
| L2 | outputs 的 key 恰为 var 与 var_scale；各输入 dtype 落在 operator_model 的 dtype.values 内；各输入 ndim 落在 operator_model 的 rank 范围内；smooth_scales dtype 等于 updates dtype | S2P1_operator_model.json |
| L3 | operator_model.inputs[*].shape.constraints 中的各条语义约束逐条复核 | operator_model.shape.constraints |
| L4 | NPU e2e（调用算子检查 output shape）；无 NPU 时 SKIP | 运行时 |
</content>
