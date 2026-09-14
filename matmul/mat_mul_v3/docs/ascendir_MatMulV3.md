# MatMulV3

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Kirin X90 处理器系列产品</term>    |     √    |
|  <term>Kirin 9030 处理器系列产品</term>    |     √    |

## 功能说明

- 算子功能：完成两个二维矩阵的通用矩阵乘（GEMM）计算，支持通过属性分别控制左矩阵、右矩阵在参与计算前是否转置，并支持在乘法结果上按列累加偏置向量（bias），即"乘、加"一步完成。适用于全连接层计算、Attention中QKV投影等以二维矩阵乘为核心的计算场景。
- 计算公式：

  $$
  y = op(x1) @ op(x2) + bias
  $$

  其中：
  - $op(x1)$：参与矩阵乘的左矩阵，维度为$(M, K)$。当transpose_x1=false时，$op(x1)=x1$；当transpose_x1=true时，$op(x1)=x1^T$（x1传入为$(K, M)$，计算时逻辑转置为$(M, K)$）。
  - $op(x2)$：参与矩阵乘的右矩阵，维度为$(K, N)$。当transpose_x2=false时，$op(x2)=x2$；当transpose_x2=true时，$op(x2)=x2^T$（x2传入为$(N, K)$，计算时逻辑转置为$(K, N)$）。
  - $bias$：维度为$(N)$或$(1, N)$的偏置向量，逐元素累加到乘法结果对应列上。
  - $y$：输出矩阵，维度为$(M, N)$。

## Ascend IR定义

Ascend IR定义所在头文件路径：[mat_mul_v3_proto.h](../op_graph/mat_mul_v3_proto.h)

```cpp
REG_OP(MatMulV3)
    .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(offset_w, TensorType({DT_INT8, DT_INT4}))
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(offset_x, Int, 0)
    .ATTR(opImplMode, Int, 0x1)
    .OP_END_FACTORY_REG(MatMulV3)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） |
| ------ | -------------- | ---- | -------- | -------- | -------- | ------------- |
| x1 | 必选输入 | 矩阵乘运算的左矩阵，公式中的$op(x1)$。 | transpose_x1=false时，shape为(M, K)；transpose_x1=true时，shape为(K, M)，计算时逻辑转置为(M, K)参与计算。 | FLOAT16、BFLOAT16、FLOAT32 | ND、FRACTAL_NZ | 2 |
| x2 | 必选输入 | 矩阵乘运算的右矩阵，公式中的$op(x2)$。 | transpose_x2=false时，shape为(K, N)；transpose_x2=true时，shape为(N, K)，计算时逻辑转置为(K, N)参与计算。FRACTAL_NZ格式下为4维：不转置时排布为(n1, k1, k0, n0)，转置时排布为(k1, n1, n0, k0)，其中k0=16、n0=16。 | FLOAT16、BFLOAT16、FLOAT32 | ND、FRACTAL_NZ | 2或4 |
| bias | 可选输入 | 矩阵乘运算结果上累加的偏置向量，公式中的$bias$。 | 长度需与x2的N维一致。 | FLOAT16、BFLOAT16、FLOAT32 | ND | 1 |
| offset_w | 可选输入 | 权重量化偏移矩阵。 | 预留参数，当前暂不支持。 | INT8、INT4 | ND | 2 |
| y | 必选输出 | 矩阵乘运算的计算结果，公式中的$y$。 | - | FLOAT16、BFLOAT16、FLOAT32 | ND、FRACTAL_NZ | 2 |
| transpose_x1 | 必选属性 | 指示左矩阵x1参与矩阵乘前是否转置。 | 默认值false；取值true时x1逻辑转置后参与计算。 | Bool | - | - |
| transpose_x2 | 必选属性 | 指示右矩阵x2参与矩阵乘前是否转置。 | 默认值false；取值true时x2逻辑转置后参与计算。 | Bool | - | - |
| offset_x | 必选属性 | 左矩阵x1的量化偏移。 | 预留参数，当前暂不支持。默认值0。 | Int | - | - |
| opImplMode | 必选属性 | 算子实现模式。 | 默认值0x1（default）。支持的取值：0x1（default，默认模式）、0x2（high_performance，高性能模式）、0x4（high_precision，高精度模式）、0x8（super_performance，超高性能模式）、0x10（support_of_bound_index）、0x20（enable_float_32_execution，FLOAT32执行）、0x40（enable_hi_float_32_execution，HF32执行）。 | Int | - | - |

- <term>Ascend 950PR/Ascend 950DT</term>：仅x2支持FRACTAL_NZ格式。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持FRACTAL_NZ格式，bias不支持BFLOAT16数据类型。
- <term>Atlas 推理系列产品</term>：仅支持FLOAT16数据类型，且x2仅支持FRACTAL_NZ格式。
- <term>Kirin X90 处理器系列产品</term>、<term>Kirin 9030 处理器系列产品</term>：不支持BFLOAT16、FLOAT32数据类型。

## 约束说明

- 确定性计算：
  - <term>Ascend 950PR/Ascend 950DT</term>、<term>Atlas 推理系列产品</term>：默认确定性实现。
  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：默认非确定性实现。
- 支持空tensor，空tensor场景下不支持bias。
- 支持连续tensor，[非连续tensor](../../../docs/zh/context/non_contiguous_tensor.md)仅支持转置场景。
- x1与x2需满足数据类型[互推导关系](../../../docs/zh/context/deduction_relationship.md)；<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>不支持两个输入分别为BFLOAT16和FLOAT16、BFLOAT16和FLOAT32的类型推导。

## 调用示例

[test_aclnn_matmul](../examples/test_aclnn_matmul.cpp)
