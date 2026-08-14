# aclnnAddRmsNormDynamicMxQuantV2

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/add_rms_norm_dynamic_mx_quant)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->

## 功能说明

- 接口功能：与`aclnnAddRmsNormDynamicMxQuant`功能一致，新增可选输入x0，当x0不为空时，计算公式变为 x = x0 + x1 + x2。适用于CANN >= 9.2.0版本。
- 计算公式：

  当x0为空时：
  $$
  x=x_{1}+x_{2}
  $$

  当x0不为空时：
  $$
  x=x_{0}+x_{1}+x_{2}
  $$

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnAddRmsNormDynamicMxQuantV2`接口执行计算。

```Cpp
aclnnStatus aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  const aclTensor *x0,
  double           epsilon,
  int64_t          scaleAlg,
  char            *roundMode,
  int64_t          dstType,
  bool            outputRstd,
  aclTensor       *yOut,
  aclTensor       *xOut,
  aclTensor       *mxscaleOut,
  aclTensor       *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddRmsNormDynamicMxQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize

- **参数说明**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
  |--------|----------|------|---------|---------|---------|------------|-------------|
  | x1（aclTensor*） | 输入 | 表示标准化过程中的源数据张量。对应公式中的x1。 | 支持空Tensor。 | FLOAT16、BFLOAT16 | ND | 1-7 | √ |
  | x2（aclTensor*） | 输入 | 表示标准化过程中的源数据张量。对应公式中的x2。 | shape和数据类型需要与x1保持一致。 | FLOAT16、BFLOAT16 | ND | 1-7 | √ |
  | gamma（aclTensor*） | 输入 | 表示标准化过程中的权重张量。对应公式中的gamma。 | shape只能为一维，需要与x1最后一维维度匹配。 | FLOAT16、BFLOAT16、FLOAT32 | ND | 1 | √ |
  | beta（aclTensor*） | 输入 | 表示标准化过程中的偏置项。对应公式中的beta。 | 可选参数，支持传入空指针。 | FLOAT16、BFLOAT16、FLOAT32 | ND | 1 | √ |
  | x0（aclTensor*） | 输入 | 表示加法计算中的可选输入。对应公式中的x0。 | 可选参数，支持传入空指针。当不为空时，计算公式变为 x = x0 + x1 + x2。shape和数据类型需要与x1保持一致。 | FLOAT16、BFLOAT16 | ND | 1-7 | √ |
  | epsilon（double） | 输入 | 表示添加到分母中的值，以确保数值稳定。 | 建议传入较小正数，如1e-6。 | - | - | - | - |
  | scaleAlg（int64_t） | 输入 | 表示mxscaleOut的计算方法。 | 支持取值0(OCP)和1(cuBLAS)。当dstType为FLOAT4_E2M1/FLOAT4_E1M2时仅支持取值为0。 | - | - | - | - |
  | roundMode（char*） | 输入 | 表示数据转换的模式。 | 当dstType为40/41时，支持{"rint", "floor", "round"}。当dstType为36/35时，仅支持{"rint"}。 | - | - | - | - |
  | dstType（int64_t） | 输入 | 表示指定数据转换后yOut的类型。 | 输入范围为{35, 36, 40, 41}。 | - | - | - | - |
  | outputRstd（bool） | 输入 | 表示指定是否输出有效的rstdOut。 | 当为False时，rstdOut为无效输出。 | - | - | - | - |
  | yOut（aclTensor*） | 输出 | 表示归一化并量化后的结果。 | shape需要与输入x1一致。 | FLOAT4_E2M1、FLOAT4_E1M2、FLOAT8_E4M3FN、FLOAT8_E5M2 | ND | 1-7 | √ |
  | xOut（aclTensor*） | 输出 | 表示x0+x1+x2的和。 | shape和数据类型需要与输入x1一致。 | FLOAT16、BFLOAT16 | ND | 1-7 | √ |
  | mxscaleOut（aclTensor*） | 输出 | 表示每个分组对应的量化尺度。 | shape在尾轴上为x对应值除以32向上取整并偶数pad。 | FLOAT8_E8M0 | ND | 2-8 | √ |
  | rstdOut（aclTensor*） | 输出 | 表示归一化后的标准差的倒数。 | 当outputRstd为True时有效。 | FLOAT32 | ND | 1-7 | √ |
  | workspaceSize（uint64_t*） | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - | - |
  | executor（aclOpExecutor**） | 输出 | 返回op执行器。 | - | - | - | - | - |

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## aclnnAddRmsNormDynamicMxQuantV2

- **参数说明**

  | 参数名 | 输入/输出 | 描述 |
  |--------|----------|------|
  | workspace | 输入 | 在Device侧申请的workspace内存地址。 |
  | workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize获取。 |
  | executor | 输入 | op执行器，包含了算子计算流程。 |
  | stream | 输入 | 指定执行任务的Stream。 |

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 当x0不为空时，x0的shape和数据类型必须与x1保持一致。
- x0支持非连续Tensor。
- 当x0为空指针时，V2接口行为与原`aclnnAddRmsNormDynamicMxQuant`接口完全一致。
- 其余约束与`aclnnAddRmsNormDynamicMxQuant`一致，详见[aclnnAddRmsNormDynamicMxQuant](aclnnAddRmsNormDynamicMxQuant.md)。

## 版本要求

- CANN >= 9.2.0
