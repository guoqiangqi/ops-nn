# aclnnForeachAddListV2 参数说明

## 基本信息

- **算子名称**：aclnnForeachAddListV2
- **目标产品系列**：Ascend 950PR&950DT（接口文档"产品支持情况"：支持）
- **接口功能**：两个 Tensor 列表中的元素逐个相加，并可以通过 alpha 参数调整相加系数。本接口相较于 aclnnForeachAddList，修改入参 alpha 的结构类型 aclTensor 为 aclScalar。
- **计算公式**：`y_i = x1_i + x2_i * alpha (i=0,1,...n-1)`，其中 `x1/x2/out` 为等长 Tensor 列表（长度 n），逐元素一一对应。
- **两段式接口**：先调用 `aclnnForeachAddListV2GetWorkspaceSize`（入参校验），再调用 `aclnnForeachAddListV2` 执行。
- **确定性计算**：默认确定性实现。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| x1 | aclTensorList | 输入 | 必选 | 个数: [1,256]（950 系列产品：支持包含的最大 Tensor 个数为 256）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 无显式约束（元素数值由引擎按 dtype 默认边界覆盖，含 inf/nan） | 支持（列表成员可为空 Tensor） | 支持 | 该参数中所有 Tensor 的数据类型保持一致 |
| x2 | aclTensorList | 输入 | 必选 | 个数: [1,256]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 无显式约束（同 x1） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型、数据格式和 shape 与入参 `x1` 一致（逐元素一致）；该参数中所有 Tensor 的数据类型保持一致 |
| alpha | aclScalar | 输入 | 必选 | -（标量） | - | FLOAT32、FLOAT16、INT32、DOUBLE、INT64 | 无显式约束（标量系数，数值由引擎按 dtype 默认边界覆盖，含 inf/nan） | - | - | 数据类型与入参 `x1` 的数据类型具有对应关系（950 系列产品）：当 `x1` 为 BFLOAT16、FLOAT32 时，数据类型支持 FLOAT32、DOUBLE；当 `x1` 为 FLOAT16 时，数据类型支持 FLOAT16、FLOAT32、DOUBLE；当 `x1` 为 INT32、INT16、INT8、UINT8 时，数据类型支持 INT32、INT64 |
| out | aclTensorList | 输出 | 必选 | 个数: [1,256]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8 | 不适用（输出参数） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型和数据格式与入参 `x1` 的数据类型和数据格式一致，shape 与入参 `x1` 一致（逐元素）；该参数中所有 Tensor 的数据类型保持一致 |

> 排除项：workspaceSize（uint64_t*）、executor（aclOpExecutor**）为框架参数，不纳入测试因子。
> 与 V1 的结构差异：alpha 由 aclTensor（元素个数=1）改为 aclScalar；V2 无 561002（alpha 元素个数）错误码。

## 约束关系

### R1: x1 列表内所有 Tensor 数据类型一致
涉及参数: x1.dtype
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" x1 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002 "x1、x2或out中的Tensor的数据类型不一致"

### R2: x2 列表内所有 Tensor 数据类型一致
涉及参数: x2.dtype
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" x2 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002

### R3: x2 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → x2.dtype；x1.format → x2.format
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"；错误码 161002 "x1、x2、out的数据类型不一致"

### R4: x2 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → x2.shape_list
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"；错误码 161002 "x1、x2、out的shape不满足约束"

### R5: out 列表内所有 Tensor 数据类型一致
涉及参数: out.dtype
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" out 使用说明 "该参数中所有Tensor的数据类型保持一致"；错误码 161002

### R6: out 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → out.dtype；x1.format → out.format
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" out 使用说明 "数据类型和数据格式与入参`x1`的数据类型和数据格式一致"；错误码 161002

### R7: out 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → out.shape_list
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" out 使用说明 "shape与入参`x1`一致"；错误码 161002

### R8: alpha 数据类型与 x1 数据类型对应（950 系列产品段）
涉及参数: x1.dtype → alpha.dtype
条件因子: x1.dtype
来源: aclnnForeachAddListV2.md "参数说明" 950 系列产品段 "当`x1`的数据类型为BFLOAT16、FLOAT32时，数据类型支持FLOAT32、DOUBLE。当`x1`的数据类型为FLOAT16时，数据类型支持FLOAT16、FLOAT32、DOUBLE。当`x1`的数据类型为INT32、INT16、INT8、UINT8时，数据类型支持INT32、INT64"

### R9: x1、x2 和出参 out 支持包含的最大 Tensor 个数均为 256
涉及参数: x1.length；x2.length；out.length
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" 950 系列产品段 "入参`x1`、`x2`和出参`out`支持包含的最大Tensor个数均为256"

### R10: x1、x2、out 中 Tensor 维度 0-8 维
涉及参数: x1.dimensions；x2.dimensions；out.dimensions
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" 各参数 "维度（shape）0-8"；错误码 161002 "x1、x2或out中的Tensor维度超过8维"

### R11: x1、x2、alpha、out 数据类型在支持范围内
涉及参数: x1.dtype；x2.dtype；alpha.dtype；out.dtype
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" 各参数"数据类型"列；错误码 161002 "x1、x2、alpha和out的数据类型不在支持的范围之内"

### R12: x1、x2、alpha、out 空指针校验
涉及参数: x1、x2、alpha、out（指针存在性）
条件因子: 无
来源: aclnnForeachAddListV2.md 错误码 161001（ACLNN_ERR_PARAM_NULLPTR）"传入的x1、x2、alpha或out是空指针"

### R13: x2 列表长度与 x1 一致
涉及参数: x1.length → x2.length
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" x2 使用说明 "数据类型、数据格式和shape与入参`x1`一致"（shape 一致蕴含列表长度一致）；调用示例两列表长度均为 2

### R14: out 列表长度与 x1 一致
涉及参数: x1.length → out.length
条件因子: 无
来源: aclnnForeachAddListV2.md "参数说明" out 使用说明 "shape与入参`x1`一致"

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
| R8 | alpha dtype 对应（950段） | "当`x1`的数据类型为BFLOAT16、FLOAT32时，数据类型支持FLOAT32、DOUBLE" | 条件映射 | x1∈{BF16,F32}→{F32,F64}；x1=F16→{F16,F32,F64}；x1∈{I32,I16,I8,U8}→{I32,I64} | EXACT_MATCH |
| R9 | 列表个数上限 | "入参`x1`、`x2`和出参`out`支持包含的最大Tensor个数均为256" | 长度≤256 | length ∈ [1,256] | EXACT_MATCH |
| R10 | 维度范围 | "0-8" | 0-8维 | dimensions ∈ [0,8] | EXACT_MATCH |
| R11 | dtype 支持范围 | "x1、x2、alpha和out的数据类型不在支持的范围之内" | 枚举 | 各参数 dtype 限文档列举值 | EXACT_MATCH |
| R12 | 空指针 | "传入的x1、x2、alpha或out是空指针" | — | 指针非空 | EXACT_MATCH |
| R13 | x2 列表长度 | （推断自："shape与入参`x1`一致" + 调用示例列表等长） | — | x2.length=x1.length | INFERENCE |
| R14 | out 列表长度 | （推断自："shape与入参`x1`一致"） | — | out.length=x1.length | INFERENCE |

## 待确认项

### 确认项1：alpha dtype 映射取 950 系列产品段
文档参数表总段与 A2/A3 段写 x1=FLOAT16 → alpha 支持 FLOAT16、DOUBLE（不含 FLOAT32）；950 系列产品段写 FLOAT16 → 支持 FLOAT16、FLOAT32、DOUBLE。目标产品为 950，按 950 段取 {FLOAT16, FLOAT32, DOUBLE}（映射域并集，覆盖最全）。

### 确认项2：列表内成员 rank 异构
同 V1（确认项2）：引擎用例覆盖"同 rank、异 shape"成员组合，成员 rank 异构场景由 geir 通路 CSV 补充覆盖。

### 确认项3：V2 无 alpha 元素个数错误码
V1 的 561002（alpha 元素个数不为 1）在 V2 不适用（alpha 为标量，天然单值）；V2 错误码表仅 161001/161002。alpha 数据类型与 x1 不匹配归入 161002（R8 违反）。
