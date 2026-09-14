# WeightQuantBatchMatmulV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term>    |     ×    |
|  <term>Kirin 9030 处理器系列产品</term>    |     ×    |

## 功能说明

- 算子功能：完成一个输入为伪量化场景的矩阵乘计算（权重反量化与矩阵乘的融合算子），左矩阵为正常浮点输入，右矩阵为量化后的权重，计算时先对权重做反量化（antiquant）再进行矩阵乘，并可以实现对于输出的量化计算。适用于大模型推理中Weight-Only量化（如W8A16）的全连接层计算等场景。
- 计算公式：

  $$
  y = x @ ANTIQUANT(weight) + bias
  $$

  公式中的$weight$为伪量化场景的输入，其反量化公式$ANTIQUANT(weight)$为

  $$
  ANTIQUANT(weight) = (weight + antiquantOffset) * antiquantScale
  $$

  当需要对输出进行量化处理时，其量化公式为

  $$
  \begin{aligned}
  y &= QUANT(x @ ANTIQUANT(weight) + bias) \\
    &= (x @ ANTIQUANT(weight) + bias) * quantScale + quantOffset
  \end{aligned}
  $$

  当不需要对输出再进行量化操作时，其计算公式为

  $$
  y = x @ ANTIQUANT(weight) + bias
  $$

  其中：$x$为左矩阵（浮点激活），$weight$为右矩阵（量化后的权重），$antiquantScale$对应输入antiquant_scale（反量化缩放因子），$antiquantOffset$对应输入antiquant_offset（反量化偏置因子），$quantScale$对应输入quant_scale（输出量化缩放因子），$quantOffset$对应输入quant_offset（输出量化偏置因子），$bias$为累加偏置，$y$为输出矩阵。

## Ascend IR定义

Ascend IR定义所在头文件路径：[weight_quant_batch_matmul_v2_proto.h](../op_graph/weight_quant_batch_matmul_v2_proto.h)

```cpp
REG_OP(WeightQuantBatchMatmulV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(weight, TensorType({DT_INT8, DT_INT4, DT_INT32, DT_FLOAT8_E4M3FN, DT_HIFLOAT8, DT_FLOAT4_E2M1}))
    .INPUT(antiquant_scale, TensorType({DT_FLOAT16, DT_BF16, DT_UINT64, DT_INT64, DT_FLOAT8_E8M0}))
    .OPTIONAL_INPUT(antiquant_offset, TensorType({DT_FLOAT16, DT_BF16, DT_INT32}))
    .OPTIONAL_INPUT(quant_scale, TensorType({DT_FLOAT, DT_UINT64}))
    .OPTIONAL_INPUT(quant_offset, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_INT8}))
    .ATTR(transpose_x, Bool, false)
    .ATTR(transpose_weight, Bool, false)
    .ATTR(antiquant_group_size, Int, 0)
    .ATTR(dtype, Int, -1)
    .ATTR(inner_precise, Int, 0)
    .OP_END_FACTORY_REG(WeightQuantBatchMatmulV2)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） |
| ------ | -------------- | ---- | -------- | -------- | -------- | ------------- |
| x | 必选输入 | 矩阵乘运算的左矩阵（浮点激活），公式中的$x$。 | transpose_x=false时shape为(m, k)，transpose_x=true时shape为(k, m)；m取值范围为[1, 2147483647]（transpose_x=true时为[1, 65535]），k至少为1。 | FLOAT16、BFLOAT16 | ND | 2 |
| weight | 必选输入 | 矩阵乘运算的右矩阵（量化后的权重），公式中的$weight$。 | transpose_weight=false时shape为(k, n)，transpose_weight=true时shape为(n, k)；k、n至少为1；数据类型为INT4/FLOAT4_E2M1时，transpose_weight=true时k须为偶数、transpose_weight=false时n须为偶数；数据类型为INT32时输入为INT4-Pack数据，shape支持(n, k/8)/(k, n/8)。 | INT8、INT4、INT32、FLOAT8_E4M3FN、HIFLOAT8、FLOAT4_E2M1 | ND、FRACTAL_NZ | 2 |
| antiquant_scale | 必选输入 | 反量化参数中的缩放因子，公式中的$antiquantScale$。 | per_tensor模式shape支持(1)/(1,1)，per_channel模式shape支持(n,)/(1,n)/(n,1)，per_group模式shape支持(ceil(k/antiquant_group_size), n)/(n, ceil(k/antiquant_group_size))；数据类型为FLOAT16/BFLOAT16时应与x的数据类型一致。 | FLOAT16、BFLOAT16、UINT64、INT64、FLOAT8_E8M0 | ND | 1~2 |
| antiquant_offset | 可选输入 | 反量化参数的偏置因子，公式中的$antiquantOffset$。 | shape、格式与antiquant_scale一致（antiquant_scale为UINT64/INT64时应为INT32）；weight为FLOAT8_E4M3FN/HIFLOAT8/FLOAT4_E2M1时不支持该输入。 | FLOAT16、BFLOAT16、INT32 | ND | 1~2 |
| quant_scale | 可选输入 | 输出量化参数的缩放因子，公式中的$quantScale$。 | shape支持(1)/(1, n)；y为INT8时该输入必须存在；antiquant_scale为UINT64/INT64时该输入不可存在。 | FLOAT32、UINT64 | ND | 1~2 |
| quant_offset | 可选输入 | 输出量化参数的偏置因子，公式中的$quantOffset$。 | shape与quant_scale一致；antiquant_scale为UINT64/INT64时该输入不可存在。 | FLOAT32 | ND | 1~2 |
| bias | 可选输入 | 矩阵乘运算后累加的偏置，公式中的$bias$。 | shape支持(n)/(1, n)；x为FLOAT16时bias应为FLOAT16，x为BFLOAT16时bias应为BFLOAT16（weight为INT4/INT8时bias可为FLOAT32）。 | FLOAT16、FLOAT32、BFLOAT16 | ND | 1~2 |
| y | 必选输出 | 矩阵乘运算的计算结果，公式中的$y$。 | quant_scale存在时为INT8，否则与x的数据类型一致。 | FLOAT16、BFLOAT16、INT8 | ND | 2 |
| transpose_x | 必选属性 | 指示左矩阵x参与矩阵乘前是否转置。 | 默认值false；取值true时x的shape为(k, m)。 | Bool | - | - |
| transpose_weight | 必选属性 | 指示右矩阵weight参与矩阵乘前是否转置。 | 默认值false；取值true时weight的shape为(n, k)。 | Bool | - | - |
| antiquant_group_size | 必选属性 | per-group反量化模式下的分组大小。 | 取值范围为[0, k-1]且须为32的整数倍，默认值0（不使用per-group模式）；antiquant_scale为FLOAT8_E8M0时必须为32。 | Int | - | - |
| dtype | 必选属性 | 声明输出的数据类型。 | 支持的取值：1（FLOAT16）、2（INT8）、27（BFLOAT16）；默认值-1，此时若存在quant_scale输入则输出为INT8，否则输出与x的数据类型一致。 | Int | - | - |
| inner_precise | 必选属性 | 计算模式。 | 支持的取值：0（高精度）、1（高性能）；默认值0。 | Int | - | - |

- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：weight只支持INT8、INT4、INT32数据类型；antiquant_scale只支持FLOAT16、BFLOAT16、UINT64、INT64数据类型。
- <term>Ascend 950PR/Ascend 950DT</term>：quant_scale和quant_offset预留参数，当前暂不支持。

## 约束说明

- 确定性计算：
  - <term>Ascend 950PR/Ascend 950DT</term>：默认确定性实现。
  - <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas 推理系列产品</term>：默认非确定性实现。
- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../../docs/zh/context/non_contiguous_tensor.md)仅支持转置场景。
- weight为FLOAT8_E4M3FN/HIFLOAT8数据类型时仅支持ND格式；<term>Ascend 950PR/Ascend 950DT</term>上weight为FRACTAL_NZ格式时transpose_weight须为false。
- antiquant_scale为UINT64/INT64数据类型时：仅支持per_channel模式；x的数据类型须为FLOAT16；transpose_x须为false且transpose_weight须为true；m取值范围为[1, 96]，k、n须64对齐；weight的数据类型须为INT8且格式须为ND。
- antiquant_scale为FLOAT8_E8M0数据类型时，仅支持weight为FLOAT4_E2M1数据类型。
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>上不推荐使用weight的FRACTAL_NZ格式，其性能可能不优于ND格式。
- <term>Atlas 推理系列产品</term>上须同时满足：weight为INT8、FRACTAL_NZ格式，transpose_weight为true，x为FLOAT16，antiquant_scale仅支持per_channel模式，quant_scale与quant_offset不存在，antiquant_group_size为0。
- per_channel模式下推荐使用转置后的weight输入以提升性能；m在[65, 96]范围内时推荐使用UINT64/INT64数据类型的antiquant_scale。

## 调用示例

[test_aclnn_weight_quant_batch_matmul_v2](../examples/test_aclnn_weight_quant_batch_matmul_v2.cpp)
