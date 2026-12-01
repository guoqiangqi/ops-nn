# aclnnForeachAddList 参数说明

## 基本信息

- **算子名称**：aclnnForeachAddList
- **目标产品系列**：Ascend 950PR&950DT（接口文档"产品支持情况"：支持）
- **接口功能**：两个张量列表中的元素逐个相加，并可以通过 alpha 参数调整相加系数。
- **计算公式**：`y_i = x1_i + x2_i * alpha (i=0,1,...n-1)`，其中 `x1/x2/out` 为等长 Tensor 列表（长度 n），逐元素一一对应。
- **两段式接口**：先调用 `aclnnForeachAddListGetWorkspaceSize`（入参校验），再调用 `aclnnForeachAddList` 执行。
- **确定性计算**：默认确定性实现。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| x1 | aclTensorList | 输入 | 必选 | 个数: [1,128]（文档未约束个数，取映射默认值）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 无显式约束（推断值域：元素数值由引擎按 dtype 默认边界覆盖，含 inf/nan；见反向校验表 R14） | 支持（列表成员可为空 Tensor） | 支持 | 该参数中所有 Tensor 的数据类型保持一致 |
| x2 | aclTensorList | 输入 | 必选 | 个数: [1,128]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 无显式约束（同 x1） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型、数据格式和 shape 与入参 `x1` 一致（逐元素一致：x2[i] 与 x1[i] 一致，列表长度相同）；该参数中所有 Tensor 的数据类型保持一致 |
| alpha | aclTensor | 输入 | 必选 | 0-8维；元素个数=1 | ND | FLOAT32、FLOAT16、INT32 | 无显式约束（推断值域：标量系数，数值由引擎按 dtype 默认边界覆盖，含 inf/nan；见反向校验表 R15） | 不支持 | 支持 | 数据类型与入参 `x1` 的数据类型具有对应关系：当 `x1` 为 FLOAT32、FLOAT16、INT32 时，数据类型与 `x1` 保持一致；当 `x1` 为 BFLOAT16 时，数据类型支持 FLOAT32；当 `x1` 为 INT16、INT8、UINT8 时，数据类型支持 INT32 |
| out | aclTensorList | 输出 | 必选 | 个数: [1,128]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 不适用（输出参数） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型和数据格式与入参 `x1` 的数据类型和数据格式一致，shape 与入参 `x1` 一致（逐元素）；该参数中所有 Tensor 的数据类型保持一致 |

> 排除项：workspaceSize（uint64_t*）、executor（aclOpExecutor**）为框架参数，不纳入测试因子。

## 约束关系

### R1: x1 列表内所有 Tensor 数据类型一致
涉及参数: x1.dtype
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" x1 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002 "x1、x2或out中的Tensor的数据类型不一致"

### R2: x2 列表内所有 Tensor 数据类型一致
涉及参数: x2.dtype
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" x2 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002

### R3: x2 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → x2.dtype；x1.format → x2.format
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"；错误码 161002 "x1、x2、out的数据类型不一致"

### R4: x2 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → x2.shape_list
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"；错误码 161002 "x1、x2、out的shape不满足约束"；调用示例 x1=[(2,3),(1,3)]、x2=[(2,3),(1,3)] 逐元素对应

### R5: out 列表内所有 Tensor 数据类型一致
涉及参数: out.dtype
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" out 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002

### R6: out 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → out.dtype；x1.format → out.format
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" out 使用说明 "数据类型和数据格式与入参`x1`的数据类型和数据格式一致"；错误码 161002

### R7: out 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → out.shape_list
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" out 使用说明 "shape与入参`x1`一致"；错误码 161002

### R8: alpha 数据类型与 x1 数据类型对应
涉及参数: x1.dtype → alpha.dtype
条件因子: x1.dtype
来源: aclnnForeachAddList.md "参数说明" alpha 使用说明 "数据类型与入参`x1`的数据类型具有一定对应关系：当`x1`的数据类型为FLOAT32、FLOAT16、INT32时，数据类型与`x1`的数据类型保持一致。当`x1`的数据类型为BFLOAT16时，数据类型支持FLOAT32。当`x1`的数据类型为INT16、INT8、UINT8时，数据类型支持INT32"

### R9: alpha 元素个数为 1
涉及参数: alpha.shape
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" alpha 使用说明 "元素个数为1"；错误码 561002（ACLNN_ERR_INNER_TILING_ERROR）"alpha元素个数不为1"

### R10: x1、x2、out 中 Tensor 维度 0-8 维
涉及参数: x1.dimensions；x2.dimensions；out.dimensions
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" 各参数 "维度(shape) 0-8"；错误码 161002 "x1、x2或out中的Tensor维度超过8维"

### R11: x1、x2、alpha、out 数据类型在支持范围内
涉及参数: x1.dtype；x2.dtype；alpha.dtype；out.dtype
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" 各参数"数据类型"列；错误码 161002 "x1、x2、alpha、out的数据类型不在支持的范围之内"

### R12: x1、x2、alpha、out 空指针校验
涉及参数: x1、x2、alpha、out（指针存在性）
条件因子: 无
来源: aclnnForeachAddList.md 错误码 161001（ACLNN_ERR_PARAM_NULLPTR）"传入的x1、x2、alpha、out是空指针"

### R13: x2 列表长度与 x1 一致
涉及参数: x1.length → x2.length
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"（shape 一致蕴含列表长度一致）；调用示例两列表长度均为 2

### R14: out 列表长度与 x1 一致
涉及参数: x1.length → out.length
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" out 使用说明 "shape与入参`x1`一致"

### R15: alpha 不支持空 Tensor
涉及参数: alpha.shape
条件因子: 无
来源: aclnnForeachAddList.md "参数说明" alpha 使用说明 "不支持空Tensor"（结合 R9"元素个数为1"：空 Tensor 元素个数为 0，违反 R9，报 561002）

## 约束提取反向校验表

| R{n} | 约束项 | 原文片段 | 符号化 | 转录结果 | 状态 |
|------|--------|---------|--------|---------|------|
| R1 | x1 列表内 dtype 一致 | "该参数中所有Tensor的数据类型保持一致" | 一致 | x1 列表成员 dtype 全同 | EXACT_MATCH |
| R2 | x2 列表内 dtype 一致 | "该参数中所有Tensor的数据类型保持一致" | 一致 | x2 列表成员 dtype 全同 | EXACT_MATCH |
| R3 | x2 dtype/format 与 x1 一致 | "数据类型、数据格式和shape与入参`x1`一致" | 一致 | x2.dtype=x1.dtype; x2.format=x1.format | EXACT_MATCH |
| R4 | x2 shape 与 x1 一致 | "数据类型、数据格式和shape与入参`x1`一致" | 一致 | x2.shape_list=x1.shape_list | EXACT_MATCH |
| R5 | out 列表内 dtype 一致 | "该参数中所有Tensor的数据类型保持一致" | 一致 | out 列表成员 dtype 全同 | EXACT_MATCH |
| R6 | out dtype/format 与 x1 一致 | "数据类型和数据格式与入参`x1`的数据类型和数据格式一致" | 一致 | out.dtype=x1.dtype; out.format=x1.format | EXACT_MATCH |
| R7 | out shape 与 x1 一致 | "shape与入参`x1`一致" | 一致 | out.shape_list=x1.shape_list | EXACT_MATCH |
| R8 | alpha dtype 对应 | "当`x1`的数据类型为FLOAT32、FLOAT16、INT32时，数据类型与`x1`的数据类型保持一致" | 条件映射 | x1∈{F32,F16,I32}→同x1；x1=BF16→F32；x1∈{I16,I8,U8}→I32 | EXACT_MATCH |
| R9 | alpha 元素个数 | "元素个数为1" | 长度=1 | alpha numel==1 | EXACT_MATCH |
| R10 | 维度范围 | "0-8" | 0-8维 | dimensions ∈ [0,8] | EXACT_MATCH |
| R11 | dtype 支持范围 | "x1、x2、alpha、out的数据类型不在支持的范围之内" | 枚举 | 各参数 dtype 限文档列举值 | EXACT_MATCH |
| R12 | 空指针 | "传入的x1、x2、alpha、out是空指针" | — | 指针非空 | EXACT_MATCH |
| R13 | x2 列表长度 | （推断自："shape与入参`x1`一致" + 调用示例列表等长） | — | x2.length=x1.length | INFERENCE |
| R14 | out 列表长度 | （推断自："shape与入参`x1`一致"） | — | out.length=x1.length | INFERENCE |
| R15 | alpha 空tensor | "不支持空Tensor" | — | alpha 不得为空 Tensor | EXACT_MATCH |

## 待确认项

### 确认项1：x1/x2 列表个数上限
V1 接口文档未声明 TensorList 个数上限（V2 文档 950 段声明 256）。V1 按映射规则默认值 `[[1,128]]` 设计，并在 BD 场景覆盖上界 128；若后续确认 V1 与 V2 共享 256 上界，可上调 length_ranges 上界。

### 确认项2：列表内成员 rank 异构
接口文档仅约束"x2 与 x1 逐元素一致"，未约束 x1 列表内各成员 rank 相同；调用示例成员均为 2 维。引擎生成的用例覆盖"同 rank、异 shape"成员组合；成员 rank 异构（如 (2,3) 与 (1,3,4)）场景由 geir 通路 CSV 补充覆盖（geir 格式支持嵌套异构 shape 表达）。

### 确认项3：alpha 与 x1 dtype 组合（F16 x1 + F32 alpha）
op_host/foreach_add_list_def.cpp 950 段显示 FLOAT16 x1 支持 FLOAT16 与 FLOAT 两种 alpha；aclnnForeachAddList.md 仅声明 F16→F16。按文档忠实性原则，V1 用例按文档映射（F16→F16）设计，该差异在最终报告中记录为资料 GAP（不影响 V1 用例正确性；V2 950 文档已明确 F16→{F16,F32,F64}）。
