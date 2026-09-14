# QuantBatchMatmulV4

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term>    |     √    |
|  <term>Kirin 9030 处理器系列产品</term>    |     √    |

## 功能说明

- 算子功能：完成量化的矩阵乘计算，是反量化（antiquant）与矩阵乘的融合算子，支持A8W8、A8W4、A4W4、Mx量化等场景，输入为量化后的矩阵与反量化参数，可同时作用于激活侧与权重侧的反量化。适用于大模型推理中的W4A16/W4A8/W8A8量化全连接等场景。
- 计算公式：

  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：
    - x1为INT8，x2为INT32，x1Scale为FLOAT32，x2Scale为UINT64，yOffset为FLOAT32，out为FLOAT16/BFLOAT16：

      $$
      y = ((x1 @ (x2*x2Scale)) + yOffset) * x1Scale
      $$

    - 无x1Scale无bias：

      $$
      y = x1@x2 * x2Scale + x2Offset
      $$

    - bias INT32：

      $$
      y = (x1@x2 + bias) * x2Scale + x2Offset
      $$

    - bias BFLOAT16/FLOAT32（此场景无offset）：

      $$
      y = x1@x2 * x2Scale + bias
      $$

    - x1Scale无bias：

      $$
      y = x1@x2 * x2Scale * x1Scale
      $$

    - x1Scale，bias INT32（此场景无offset）：

      $$
      y = (x1@x2 + bias) * x2Scale * x1Scale
      $$

    - x1Scale，bias BFLOAT16/FLOAT16/FLOAT32（此场景无offset）：

      $$
      y = x1@x2 * x2Scale * x1Scale + bias
      $$

    - x1、x2为INT8，x1Scale、x2Scale为FLOAT32，bias为FLOAT32，out为FLOAT16/BFLOAT16（pertoken-pergroup量化）：

      $$
      y = (x1 @ x2) * x1Scale * x2Scale + bias
      $$

    - x1、x2为INT4，x1Scale、x2Scale为FLOAT32，x2Offset为FLOAT16，out为FLOAT16/BFLOAT16（pertoken-pergroup非对称量化）：

      $$
      y = x1Scale * x2Scale @ (x1 @ x2 - x1 @ x2Offset)
      $$

  - <term>Ascend 950PR/Ascend 950DT</term>：
    - x1、x2为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8，无x1Scale，x2Scale为INT64/UINT64，无x2Offset，可选参数bias的数据类型为FLOAT32，y为FLOAT16/BFLOAT16/FLOAT32：

      $$
      y = (x1@x2 + bias) * x2Scale
      $$

    - MX[量化模式](../../../docs/zh/context/quant_mode_introduction.md)中，x1、x2为FLOAT4_E2M1/FLOAT8_E4M3FN/FLOAT8_E5M2，x1Scale为FLOAT8_E8M0，x2Scale为FLOAT8_E8M0，无x2Offset，可选参数bias的数据类型为FLOAT32：

      $$
      y = (x1* x1Scale)@(x2* x2Scale) + bias
      $$

    - x1、x2为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8，x1Scale为FLOAT32，x2Scale为FLOAT32，无x2Offset，可选参数bias的数据类型为FLOAT32：

      $$
      y = (x1@x2 + bias) * x2Scale * x1Scale
      $$

    - 在G-B && B-B[量化模式](../../../docs/zh/context/quant_mode_introduction.md)中，x1、x2为FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8，x1Scale为FLOAT32，x2Scale为FLOAT32，无x2Offset，无bias，当x1为(a0, a1)，x2为(b0, b1)时，x1Scale为(ceil(a0 / 128), ceil(a1 / 128))或(a0, ceil(a1 / 128))，x2Scale为(ceil(b0 / 128), ceil(b1 / 128))：

      $$
      y_{pq} = \sum_{0}^{\left \lfloor \frac{k}{blockSize} \right \rfloor} (x1_{pr}@x2_{rq}*(x1Scale_{pr}*x2Scale_{rq}))
      $$

    - x1为FLOAT8_E4M3FN，x2为FLOAT4_E2M1，x1Scale为FLOAT8_E8M0，x2Scale为FLOAT8_E8M0，无x1Offset，无x2Offset，可选参数bias的数据类型为BFLOAT16/FLOAT16，y为BFLOAT16/FLOAT16：

      $$
      y = (x1 * x1Scale)@(x2 * x2Scale) + bias
      $$

    - x1为FLOAT8_E4M3FN，x2为FLOAT4_E2M1，无x1Scale，x2Scale为BFLOAT16/FLOAT16，无x1Offset，无x2Offset，无bias，yScale为UINT64，y为BFLOAT16/FLOAT16：

      $$
      y = (x1@(x2 * x2Scale)) * yScale
      $$

  其中：$x1$为左矩阵（量化后的激活），$x2$为右矩阵（量化后的权重），$x1Scale$对应输入x1_scale（激活侧缩放因子），$x2Scale$对应输入x2_scale（权重侧缩放因子），$x2Offset$对应输入x2_offset（权重侧偏置因子），$yOffset$对应输入y_offset（输出侧偏置因子），$yScale$对应输入y_scale（输出侧缩放因子），$bias$为累加偏置，$y$为输出矩阵。

## Ascend IR定义

Ascend IR定义所在头文件路径：[quant_batch_matmul_v4_proto.h](../op_graph/quant_batch_matmul_v4_proto.h)

```cpp
REG_OP(QuantBatchMatmulV4)
    .INPUT(x1, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_INT8, DT_INT4}))
    .INPUT(x2, TensorType({DT_FLOAT4_E2M1, DT_INT4, DT_INT8}))
    .OPTIONAL_INPUT(bias, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT32}))
    .OPTIONAL_INPUT(x1_scale, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT8_E8M0, DT_FLOAT32}))
    .OPTIONAL_INPUT(x2_scale, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT8_E8M0, DT_UINT64, DT_FLOAT32}))
    .OPTIONAL_INPUT(y_scale, TensorType({DT_UINT64}))
    .OPTIONAL_INPUT(x1_offset, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(x2_offset, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(y_offset, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .OPTIONAL_INPUT(x2_table, TensorType({DT_INT8}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16}))
    .REQUIRED_ATTR(dtype, Int)
    .ATTR(compute_type, Int, -1)
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(group_size, Int, -1)
    .OP_END_FACTORY_REG(QuantBatchMatmulV4)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） |
| ------ | -------------- | ---- | -------- | -------- | -------- | ------------- |
| x1 | 必选输入 | 矩阵乘运算的左矩阵（量化后的激活），公式中的$x1$。 | transpose_x1=false时shape为(m, k)；当前版本transpose_x1应恒为false。 | FLOAT8_E5M2、FLOAT8_E4M3FN、INT8、INT4 | ND | 2 |
| x2 | 必选输入 | 矩阵乘运算的右矩阵（量化后的权重），公式中的$x2$。 | transpose_x2=true时shape为(n, k)，transpose_x2=false时shape为(k, n)；当前版本transpose_x2应恒为true。FRACTAL_NZ格式下shape为(k1, n1, n0, k0)，其中n0=16、k0=32。 | FLOAT4_E2M1、INT4、INT8 | ND、FRACTAL_NZ | 2或4 |
| bias | 可选输入 | 矩阵乘运算后累加的偏置，公式中的$bias$。 | shape为(1, n)，n与x2一致。 | BFLOAT16、FLOAT16、FLOAT32 | ND | 1或2 |
| x1_scale | 可选输入 | 激活侧量化参数的缩放因子，公式中的$x1Scale$。 | FLOAT8_E8M0/FLOAT32类型时shape为(m, k/group_size)；MxA8W4场景下shape为(m, ceil(k / group_size * 2), 2)。 | FLOAT16、BFLOAT16、FLOAT8_E8M0、FLOAT32 | ND | 2~3 |
| x2_scale | 可选输入 | 权重侧量化参数的缩放因子，公式中的$x2Scale$。 | FLOAT8_E8M0/BFLOAT16/FLOAT16/UINT64类型时shape为(n, ceil(k / group_size))；A8W8场景下shape为(ceil(k / group_size_k), ceil(n / group_size_n))；MxA8W4场景下shape为(n, ceil(k / group_size * 2), 2)。 | FLOAT16、BFLOAT16、FLOAT8_E8M0、UINT64、FLOAT32 | ND | 2~3 |
| y_scale | 可选输入 | 输出侧量化参数的缩放因子，公式中的$yScale$。 | shape为(1, n)。 | UINT64 | ND | 1或2 |
| x1_offset | 可选输入 | 激活侧量化参数的偏置因子。 | 预留参数，当前暂不支持。 | FLOAT16、BFLOAT16 | - | - |
| x2_offset | 可选输入 | 权重侧量化参数的偏置因子，公式中的$x2Offset$。 | - | FLOAT16、BFLOAT16 | ND | - |
| y_offset | 可选输入 | 输出侧量化参数的偏置因子，公式中的$yOffset$。 | 预留参数，当前暂不支持。 | FLOAT16、BFLOAT16、FLOAT32 | - | - |
| x2_table | 可选输入 | 权重量化查找表。 | 预留参数，当前暂不支持。 | INT8 | - | - |
| y | 必选输出 | 矩阵乘运算的计算结果，公式中的$y$。 | - | FLOAT16、BFLOAT16 | ND | 2 |
| dtype | 必选属性 | 声明输出的数据类型。 | 支持的取值：1（FLOAT16）、27（BFLOAT16）。 | Int | - | - |
| compute_type | 必选属性 | 计算类型。 | 支持的取值：-1（auto，自动）、4（f8f4）；默认值-1。 | Int | - | - |
| transpose_x1 | 必选属性 | 指示左矩阵x1参与矩阵乘前是否转置。 | 默认值false；当前版本取值应恒为false。 | Bool | - | - |
| transpose_x2 | 必选属性 | 指示右矩阵x2参与矩阵乘前是否转置。 | 默认值false；当前版本取值应恒为true。 | Bool | - | - |
| group_size | 必选属性 | group反量化模式下的分组大小。 | 默认值-1。 | Int | - | - |

## 约束说明

- 确定性计算：默认确定性实现。
- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../../docs/zh/context/non_contiguous_tensor.md)仅支持转置场景。
- 输入和输出支持以下数据类型组合：
  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：

    | x1 | x2 | x1_scale | x2_scale | x2_offset | y_scale | bias | y_offset | y |
    | ------------------------- | ------------------------- | ----------- | ----------- | ----------- | ------- | ------------ | ----------- | -------------------------------------- |
    | INT8 | INT32 | FLOAT32 | UINT64 | nullptr | nullptr | nullptr | FLOAT32 | FLOAT16/BFLOAT16 |
    | INT8 | INT8 | nullptr | UINT64/INT64 | nullptr | nullptr | nullptr/INT32 | nullptr | FLOAT16 |
    | INT8 | INT8 | nullptr | UINT64/INT64 | nullptr/FLOAT32 | nullptr | nullptr/INT32 | nullptr | INT8 |
    | INT8 | INT8 | nullptr/FLOAT32 | BFLOAT16 | nullptr | nullptr | nullptr/INT32/BFLOAT16/FLOAT32 | nullptr | BFLOAT16 |
    | INT8 | INT8 | FLOAT32 | FLOAT32 | nullptr | nullptr | nullptr/INT32/FLOAT16/FLOAT32 | nullptr | FLOAT16 |
    | INT4/INT32 | INT4/INT32 | nullptr | UINT64/INT64 | nullptr | nullptr | nullptr/INT32 | nullptr | INT32 |
    | INT8 | INT8 | nullptr | FLOAT32/BFLOAT16 | nullptr | nullptr | nullptr/INT32 | nullptr | FLOAT16 |
    | INT8 | INT8 | FLOAT32 | FLOAT32 | nullptr | nullptr | FLOAT32 | nullptr | BFLOAT16 |
    | INT4/INT32 | INT4/INT32 | FLOAT32 | FLOAT32/BFLOAT16 | nullptr | nullptr | nullptr/INT32/BFLOAT16/FLOAT32 | nullptr | BFLOAT16 |
    | INT4/INT32 | INT4/INT32 | FLOAT32 | FLOAT32 | nullptr | nullptr | nullptr/INT32/FLOAT16/FLOAT32 | nullptr | FLOAT16 |
    | INT4 | INT4 | FLOAT32 | FLOAT32 | FLOAT16 | nullptr | nullptr | nullptr | BFLOAT16 |

  - <term>Ascend 950PR/Ascend 950DT</term>：

    | x1 | x2 | x1_scale | x2_scale | x2_offset | y_scale | bias | y |
    | ------------------------- | ------------------------- | ----------- | ----------- | -------- | ------- | ------- | -------------------------------------- |
    | INT8 | INT8 | nullptr | UINT64/INT64 | nullptr | nullptr | nullptr/INT32 | FLOAT16/BFLOAT16 |
    | INT8 | INT8 | nullptr | UINT64/INT64 | nullptr/FLOAT32 | nullptr | nullptr/INT32 | INT8 |
    | INT8 | INT8 | nullptr/FLOAT32 | FLOAT32/BFLOAT16 | nullptr | nullptr | nullptr/INT32/FLOAT32/BFLOAT16 | BFLOAT16 |
    | INT8 | INT8 | FLOAT32 | FLOAT32 | nullptr | nullptr | nullptr/INT32/FLOAT32/FLOAT16 | FLOAT16 |
    | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E4M3FN/FLOAT8_E5M2 | nullptr | UINT64/INT64 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | HIFLOAT8 | HIFLOAT8 | nullptr | UINT64/INT64 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT32 | FLOAT32 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | HIFLOAT8 | HIFLOAT8 | FLOAT32 | FLOAT32 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E4M3FN/FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | nullptr | nullptr | nullptr/FLOAT32 | FLOAT16/BFLOAT16/FLOAT32 |
    | FLOAT8_E4M3FN | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | nullptr | nullptr | nullptr/BFLOAT16/FLOAT16 | BFLOAT16/FLOAT16 |
    | FLOAT8_E4M3FN | FLOAT4_E2M1 | nullptr | BFLOAT16/FLOAT16 | nullptr | INT64/UINT64 | nullptr | BFLOAT16/FLOAT16 |

## 调用示例

[test_aclnn_quant_matmul_v5](../examples/test_aclnn_quant_matmul_v5_at2_at3.cpp)
