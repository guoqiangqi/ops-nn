# foreach_add_list 参数说明（kernel / REG_OP）

## 基本信息

- **算子名称**：foreach_add_list（REG_OP：ForeachAddList）
- **目标产品系列**：Ascend 950PR&950DT（README"产品支持情况"：√；def.cpp AddConfig("ascend950")）
- **算子功能**：两个 Tensor 列表中的元素逐个相加，并可以通过 alpha 参数调整相加系数。
- **计算公式**：`y_i = x1_i + x2_i * alpha (i=0,1,...n-1)`，其中 `x1/x2/y` 为等长 Tensor 列表（长度 n），逐元素一一对应。
- **REG_OP 原型**（op_graph/foreach_add_list_proto.h）：
  - `DYNAMIC_INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16, DT_INT16, DT_INT8, DT_UINT8}))`
  - `DYNAMIC_INPUT(x2, TensorType({...同 x1}))`
  - `INPUT(alpha, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32}))`
  - `DYNAMIC_OUTPUT(y, TensorType({...同 x1}))`
- **950 系列 AI Core 配置**（op_host/foreach_add_list_def.cpp aicoreConfig950）：`DynamicCompileStaticFlag(true)`、`DynamicRankSupportFlag(true)`、`DynamicShapeSupportFlag(true)`、`PrecisionReduceFlag(true)`、x1/x2/y `AutoContiguous()`。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| x1 | aclTensorList | 输入 | 必选 | 个数: [1,128]（def.cpp/proto.h 未约束个数，取映射默认值）；维度: 0-8维（ND 任意 rank，950 DynamicRankSupportFlag 支持） | ND | FLOAT16、FLOAT32、INT32、BFLOAT16、INT16、INT8、UINT8 | 无显式约束（元素数值由引擎按 dtype 默认边界覆盖，含 inf/nan） | 支持（列表成员可为空 Tensor） | 支持（AutoContiguous：框架自动连续化处理） | 该参数中所有 Tensor 的数据类型保持一致（README 参数说明） |
| x2 | aclTensorList | 输入 | 必选 | 个数: [1,128]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT16、FLOAT32、INT32、BFLOAT16、INT16、INT8、UINT8 | 无显式约束（同 x1） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型、数据格式和 shape 与入参 `x1` 的数据类型、数据格式和 shape 一致（README 参数说明）；该参数中所有 Tensor 的数据类型保持一致 |
| alpha | aclTensor | 输入 | 必选 | 0-8维；元素个数=1（标量系数张量，proto.h 注释 "alpha which is a scalar"） | ND | FLOAT16、FLOAT32、INT32 | 无显式约束（标量系数数值由引擎按 dtype 默认边界覆盖，含 inf/nan） | 不支持（元素个数=1） | 支持 | 数据类型与入参 `x1` 的数据类型按 def.cpp 950 段配对：FLOAT16 x1 支持 FLOAT16/FLOAT32 alpha（RegBase 特例，def.cpp 注释）；FLOAT32→FLOAT32；INT32→INT32；BFLOAT16→FLOAT32；INT16/INT8/UINT8→INT32 |
| y | aclTensorList | 输出 | 必选 | 个数: [1,128]（与 x1 列表长度一致）；维度: 0-8维 | ND | FLOAT16、FLOAT32、INT32、BFLOAT16、INT16、INT8、UINT8 | 不适用（输出参数） | 支持（列表成员可为空 Tensor） | 支持 | 数据类型、数据格式和 shape 与入参 `x1` 一致（README 参数说明 + def.cpp x1/y 同 dtype 列表配对） |

> dtype 权威来源（R1 规则）：def.cpp `tensor_dtype_list = {DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16, DT_INT16, DT_INT8, DT_UINT8}`（x1/x2/y 共用）；`scalar_tensor_dtype_list`（950 段）与 x1 dtype 逐位配对。

## 约束关系

### R1: x1 列表内所有 Tensor 数据类型一致
涉及参数: x1.dtype
条件因子: 无
来源: README.md 参数说明 x1 "该参数中所有Tensor的数据类型保持一致"

### R2: x2 列表内所有 Tensor 数据类型一致
涉及参数: x2.dtype
条件因子: 无
来源: README.md 参数说明 x2 "该参数中所有Tensor的数据类型保持一致"

### R3: x2 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → x2.dtype；x1.format → x2.format
条件因子: 无
来源: README.md 参数说明 x2 "数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致"；def.cpp x1/x2 共用 tensor_dtype_list 与 format_list

### R4: x2 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → x2.shape_list
条件因子: 无
来源: README.md 参数说明 x2 "shape与入参`x1`...shape一致"

### R5: y 列表内所有 Tensor 数据类型一致
涉及参数: y.dtype
条件因子: 无
来源: def.cpp x1/y 共用 tensor_dtype_list（DYNAMIC_OUTPUT 与 DYNAMIC_INPUT 同 dtype 集合）

### R6: y 数据类型、数据格式与 x1 一致
涉及参数: x1.dtype → y.dtype；x1.format → y.format
条件因子: 无
来源: README.md 参数说明 y（输出与 x1 dtype/format/shape 一致）；def.cpp x1/y 共用列表

### R7: y 的 shape 与 x1 一致（逐元素，列表长度一致）
涉及参数: x1.shape_list → y.shape_list
条件因子: 无
来源: README.md 参数说明 y；proto.h DYNAMIC_OUTPUT(y) 与 DYNAMIC_INPUT(x1) 对应

### R8: alpha 数据类型与 x1 数据类型配对（def.cpp 950 段）
涉及参数: x1.dtype → alpha.dtype
条件因子: x1.dtype
来源: op_host/foreach_add_list_def.cpp 950 段 tensor_dtype_list_ascend950 与 scalar_tensor_dtype_list_ascend950 逐位配对：{F16→F16, F16→F32, F32→F32, I32→I32, BF16→F32, I16→I32, I8→I32, U8→I32}；注释 "FLOAT16 x1 on RegBase (Ascend950/350/960DT) supports both FLOAT16 and FLOAT alpha"

### R9: alpha 元素个数为 1（标量系数张量）
涉及参数: alpha.shape
条件因子: 无
来源: op_graph/foreach_add_list_proto.h 注释 "alpha: The elements in x2 should perform multiply with alpha which is a scalar"

### R10: x1、x2、y 中 Tensor 维度 0-8 维
涉及参数: x1.dimensions；x2.dimensions；y.dimensions
条件因子: 无
来源: def.cpp FORMAT_ND 任意 rank；950 DynamicRankSupportFlag(true)；CANN 通用 8 维上限（与 aclnn 文档一致）

### R11: x1、x2、alpha、y 数据类型在支持范围内
涉及参数: x1.dtype；x2.dtype；alpha.dtype；y.dtype
条件因子: 无
来源: def.cpp DataType 列表（x1/x2/y: 7 种；alpha: {DT_FLOAT, DT_FLOAT16, DT_INT32}）

### R12: x2 列表长度与 x1 一致
涉及参数: x1.length → x2.length
条件因子: 无
来源: README.md 参数说明 x2 "shape与入参`x1`...shape一致"（shape 一致蕴含列表长度一致）

### R13: y 列表长度与 x1 一致
涉及参数: x1.length → y.length
条件因子: 无
来源: README.md 参数说明 y（输出 shape 与 x1 一致）

## 约束提取反向校验表

| R{n} | 约束项 | 原文片段 | 符号化 | 转录结果 | 状态 |
|------|--------|---------|--------|---------|------|
| R1 | x1 列表内 dtype 一致 | "该参数中所有Tensor的数据类型保持一致" | 一致 | x1 列表成员 dtype 全同 | EXACT_MATCH |
| R2 | x2 列表内 dtype 一致 | "该参数中所有Tensor的数据类型保持一致" | 一致 | x2 列表成员 dtype 全同 | EXACT_MATCH |
| R3 | x2 dtype/format 与 x1 一致 | "数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致" | 一致 | x2.dtype=x1.dtype; x2.format=x1.format | EXACT_MATCH |
| R4 | x2 shape 与 x1 一致 | "数据类型、数据格式和shape与入参`x1`的数据类型、数据格式和shape一致" | 一致 | x2.shape_list=x1.shape_list | EXACT_MATCH |
| R5 | y 列表内 dtype 一致 | （推断自：def.cpp x1/y 共用 tensor_dtype_list + DYNAMIC_OUTPUT 配对） | — | y 列表成员 dtype 全同 | INFERENCE |
| R6 | y dtype/format 与 x1 一致 | def.cpp x1/y 共用 tensor_dtype_list 与 format_list | 一致 | y.dtype=x1.dtype; y.format=x1.format | EXACT_MATCH |
| R7 | y shape 与 x1 一致 | （推断自：README y 输出说明 + DYNAMIC_OUTPUT 对应） | 一致 | y.shape_list=x1.shape_list | INFERENCE |
| R8 | alpha dtype 配对 | def.cpp 950 段 scalar_tensor_dtype_list 与 tensor_dtype_list 逐位配对 | 条件映射 | F16→{F16,F32}；F32→F32；I32→I32；BF16→F32；I16/I8/U8→I32 | EXACT_MATCH |
| R9 | alpha 元素个数 | proto.h "alpha which is a scalar" | 长度=1 | alpha numel==1 | INFERENCE |
| R10 | 维度范围 | FORMAT_ND + DynamicRankSupportFlag(true) | 0-8维 | dimensions ∈ [0,8] | INFERENCE（CANN 通用上限） |
| R11 | dtype 支持范围 | def.cpp DataType({...}) | 枚举 | x1/x2/y 7 种、alpha 3 种 | EXACT_MATCH |
| R12 | x2 列表长度 | （推断自：shape 一致） | — | x2.length=x1.length | INFERENCE |
| R13 | y 列表长度 | （推断自：shape 一致） | — | y.length=x1.length | INFERENCE |

## 待确认项

### 确认项1：列表个数上限
def.cpp/proto.h/README 均未声明 TensorList 个数上限（aclnn V2 950 段为 256）。kernel 通路按映射默认值 `[[1,128]]` 设计并在 BD 场景覆盖 128；kernel 与 aclnn 共享同一算子实现，实际上限预计一致（256），待 kernel 层资料补充后可上调。

### 确认项2：alpha 非 950 产品 dtype 配对
def.cpp 非 950 段（ascend910_93/910b）F16→F16（无 F32 候选）；950 段 F16→{F16,F32}。目标产品 950，按 950 段配对设计（F16 x1 的 alpha 含 FLOAT32 候选），覆盖 RegBase 特例。

### 确认项3：alpha 空指针/异常码
REG_OP 层无错误码表（错误码属 aclnn 层），kernel 通路 L2 异常按引擎自动异常（dtype/format/维度）设计，错误码预期用引擎通用 ACL_ERROR_* 标记。

### 确认项4：列表内成员 rank 异构
同 aclnn 设计：引擎用例覆盖"同 rank、异 shape"成员组合；rank 异构由 geir 通路 CSV 补充覆盖。
