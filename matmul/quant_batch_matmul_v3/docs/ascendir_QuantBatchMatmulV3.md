# QuantBatchMatmulV3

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

- 算子功能：完成量化的矩阵乘计算（量化矩阵乘的融合算子），输入为量化后的矩阵与反量化参数，在Cube上完成矩阵乘后按scale/offset完成反量化，并可选地累加bias与per-token反量化。输入维度最小2维、最大6维。适用于大模型推理中的W8A16/W8A8量化全连接、Attention投影等场景。
- 计算公式：

  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Ascend 950PR/Ascend 950DT</term>：
    - 无pertoken无bias：

      $$
      y = x1@x2 * scale + offset
      $$

    - bias INT32：

      $$
      y = (x1@x2 + bias) * scale + offset
      $$

    - bias BFLOAT16/FLOAT32（此场景无offset）：

      $$
      y = x1@x2 * scale + bias
      $$

    - pertoken无bias：

      $$
      y = x1@x2 * scale * pertoken\_scale
      $$

    - pertoken，bias INT32（此场景无offset）：

      $$
      y = (x1@x2 + bias) * scale * pertoken\_scale
      $$

    - pertoken，bias BFLOAT16/FLOAT16/FLOAT32（此场景无offset）：

      $$
      y = x1@x2 * scale * pertoken\_scale + bias
      $$

  - <term>Atlas 推理系列产品</term>：
    - 无pertoken、无bias：

      $$
      y = x1@x2 * scale + offset
      $$

    - 无pertoken、bias INT32：

      $$
      y = (x1@x2 + bias) * scale + offset
      $$

    - 有pertoken、无bias：

      $$
      y = x1@x2 * scale * pertoken\_scale
      $$

    - 有pertoken、bias INT32：

      $$
      y = (x1@x2 + bias) * scale * pertoken\_scale
      $$

    - 有pertoken、bias FLOAT32：

      $$
      y = x1@x2 * scale * pertoken\_scale + bias
      $$

  其中：$x1$为左矩阵（量化后的激活），$x2$为右矩阵（量化后的权重），$scale$为权重的反量化缩放因子，$offset$为权重的反量化偏置，$bias$为累加偏置，$pertoken\_scale$为激活的per-token反量化缩放因子，$y$为输出矩阵。

## Ascend IR定义

Ascend IR定义所在头文件路径：[quant_batch_matmul_v3_proto.h](../op_graph/quant_batch_matmul_v3_proto.h)

```cpp
REG_OP(QuantBatchMatmulV3)
    .INPUT(x1, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1}))
    .INPUT(x2, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1}))
    .INPUT(scale, TensorType({DT_UINT64, DT_FLOAT, DT_INT64, DT_BF16, DT_FLOAT8_E8M0}))
    .OPTIONAL_INPUT(offset, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_INT32, DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(pertoken_scale, TensorType({DT_FLOAT, DT_FLOAT8_E8M0}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_INT8, DT_BF16, DT_INT32, DT_FLOAT}))
    .REQUIRED_ATTR(dtype, Int)
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(group_size, Int, 0)
    .OP_END_FACTORY_REG(QuantBatchMatmulV3)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） |
| ------ | -------------- | ---- | -------- | -------- | -------- | ------------- |
| x1 | 必选输入 | 矩阵乘运算的左矩阵（量化后的激活），公式中的$x1$。 | transpose_x1=false时最后两维为(m, k)，transpose_x1=true时最后两维为(k, m)；INT4类型仅支持2维且transpose_x1须为false；FRACTAL_NZ格式下为4~8维。 | INT8、INT4、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1 | ND、FRACTAL_NZ | 2~6（ND）或4~8（NZ） |
| x2 | 必选输入 | 矩阵乘运算的右矩阵（量化后的权重），公式中的$x2$。 | transpose_x2=false时最后两维为(k, n)，transpose_x2=true时最后两维为(n, k)；INT4、FLOAT8_E5M2类型仅支持ND格式；INT4类型仅支持2维且最后一维须为偶数；FRACTAL_NZ格式下为4~8维。 | INT8、INT4、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1 | ND、FRACTAL_NZ | 2~6（ND）或4~8（NZ） |
| scale | 必选输入 | 权重量化参数的缩放因子，公式中的$scale$。 | UINT64/INT64/BFLOAT16类型时shape为1维(t,)，t为1或n（n与x2一致）；FLOAT32类型时shape为1维或与x2同维（perblock量化模式下与x2同维）；FLOAT8_E8M0类型时shape为(batch, n, z, 2)或(batch, z, n, 2)，z=ceil(k/64)。 | UINT64、FLOAT32、INT64、BFLOAT16、FLOAT8_E8M0 | ND | 1~4 |
| offset | 可选输入 | 权重量化参数的偏置因子，公式中的$offset$。 | shape为1维(t,)，t为1或n（n与x2一致）。 | FLOAT32 | ND | 1 |
| bias | 可选输入 | 矩阵乘运算后累加的偏置，公式中的$bias$。 | shape为1维(t,)或3维(batch, 1, n)，t为n（n与x2一致）；y为2/4/5/6维时bias须为1维，y为3维时bias可为1维或3维。 | INT32、BFLOAT16、FLOAT16、FLOAT32 | ND | 1或3 |
| pertoken_scale | 可选输入 | 激活量化参数的per-token缩放因子，公式中的$pertoken\_scale$。 | FLOAT32类型时shape为1维(t,)（t为1或m，m与x1一致）或与x1同维（perblock/pergroup量化模式下）；FLOAT8_E8M0类型时shape为(batch, m, z, 2)或(batch, z, m, 2)，z=ceil(k/64)。 | FLOAT32、FLOAT8_E8M0 | ND | 1~4 |
| y | 必选输出 | 矩阵乘运算的计算结果，公式中的$y$。 | batch维度为x1与x2广播后的结果，m与x1一致，n与x2一致。 | FLOAT16、INT8、BFLOAT16、INT32、FLOAT32 | ND | 2~6 |
| dtype | 必选属性 | 声明输出的数据类型。 | 支持的取值：0（FLOAT32）、1（FLOAT16）、2（INT8）、3（INT32）、27（BFLOAT16）。 | Int | - | - |
| transpose_x1 | 必选属性 | 指示左矩阵x1参与矩阵乘前是否转置。 | 默认值false；取值true时x1最后两维逻辑转置后参与计算；x1为INT4类型时须为false。 | Bool | - | - |
| transpose_x2 | 必选属性 | 指示右矩阵x2参与矩阵乘前是否转置。 | 默认值false；取值true时x2最后两维逻辑转置后参与计算。 | Bool | - | - |
| group_size | 必选属性 | group反量化模式下，pertoken_scale/scale与x1/x2在维度上的分组比例。 | 默认值0（不使用group模式）。group_size共48位有效：0-15位表示group_size_k，16-31位表示group_size_n，32-47位表示group_size_m；mx量化场景支持的组合为[1, 1, 32]，pergroup-perblock与perblock-perblock量化场景支持的组合为[1, 128, 128]和[128, 128, 128]，其他输入类型时值须为0。 | Int | - | - |

- <term>Ascend 950PR/Ascend 950DT</term>：仅x2支持ND和FRACTAL_NZ格式，其余输入输出仅支持ND格式。
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：x1、x2只支持INT8、INT4数据类型；scale只支持UINT64、FLOAT32、INT64、BFLOAT16数据类型；bias只支持INT32、BFLOAT16、FLOAT16、FLOAT32数据类型；offset只支持FLOAT32数据类型；pertoken_scale只支持FLOAT32数据类型；y只支持FLOAT16和BFLOAT16数据类型。
- <term>Atlas 推理系列产品</term>：x1、x2只支持INT8数据类型；scale只支持UINT64、FLOAT32数据类型；bias只支持INT32数据类型（pertoken场景额外支持FLOAT32数据类型）；pertoken_scale只支持FLOAT32数据类型；y只支持FLOAT16和INT32数据类型。
- <term>Kirin X90 处理器系列产品</term>、<term>Kirin 9030 处理器系列产品</term>：x1、x2只支持INT8数据类型；scale只支持UINT64、INT64数据类型；offset只支持FLOAT32数据类型；bias只支持INT32数据类型；pertoken_scale只支持FLOAT32数据类型；y只支持FLOAT16和INT8数据类型。

## 约束说明

- 确定性计算：
  - <term>Atlas 推理系列产品</term>、<term>Ascend 950PR/Ascend 950DT</term>：默认确定性实现。
- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../../docs/zh/context/non_contiguous_tensor.md)仅支持转置场景。
- x1与x2的batch维度需满足[broadcast关系](../../../docs/zh/context/broadcast_relationship.md)，Reduce维度K需大小相等。
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：x1与x2最后一维的大小不能超过65535（transpose_x1=true时x1最后一维为m，否则为k；transpose_x2=true时x2最后一维为k，否则为n）。
- x1、x2为INT4类型时：transpose_x1须为false，x1须为ND格式，x1与x2的最后一维须为偶数。
- y为INT8数据类型时，x1须为ND格式；x2为ND格式时，x1须为ND格式。

## 调用示例

[test_aclnn_quant_matmul_v3](../examples/test_aclnn_quant_matmul_v3_at.cpp)
