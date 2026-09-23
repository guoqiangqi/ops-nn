# RmsNorm

## 产品支持情况

- <term>Ascend 960PR&960DT系列产品</term>：不支持
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 算子功能：

  对输入张量末尾与`gamma`对应的若干维执行均方根归一化，并使用`gamma`对归一化结果进行缩放。与LayerNorm相比，RmsNorm不执行减均值操作，常用于大模型的归一化计算。算子同时输出均方根的倒数`rstd`，可供反向计算使用。

- 计算公式：

  对每个非归一化位置$p$，将对应的归一化后缀展平为$n$个元素，则：

  $$
  rstd_p=\frac{1}{\sqrt{\frac{1}{n}\sum_{q=1}^{n}x_{p,q}^2+\epsilon}}
  $$

  $$
  y_{p,q}=x_{p,q}\cdot rstd_p\cdot \gamma_q
  $$

  其中，$n$表示`gamma`的元素个数，$q$表示展平后的归一化索引，$p$表示`gamma`所对应维度之外的非归一化索引，$\epsilon$表示添加到均方值中、用于提高数值稳定性的数。

  下文令$j=\operatorname{rank}(gamma)$，$i=\operatorname{rank}(x)-j$，其中$j\geq 1$、$i\geq 0$。`x`的shape记为[A1,...,Ai,R1,...,Rj]，`gamma`的shape记为[R1,...,Rj]；当$i=0$时，[A1,...,Ai]为空序列。

## Ascend IR定义

Ascend IR定义所在头文件路径：[rms_norm_proto.h](../op_graph/rms_norm_proto.h)

```c++
REG_OP(RmsNorm)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(rstd, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(RmsNorm)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) |
| --- | --- | --- | --- | --- | --- | --- |
| x (Tensor) | 必选输入 | 待归一化的输入张量，对应公式中的$x$。 | 各维大小必须大于0，不支持空Tensor；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[A1,...,Ai,R1,...,Rj] |
| gamma (Tensor) | 必选输入 | 归一化计算的缩放因子，对应公式中的$\gamma$。 | 各维大小必须大于0；与`x`的shape关系见“约束说明”；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[R1,...,Rj] |
| epsilon (float) | 可选属性 | 添加到均方值中的数，对应公式中的$\epsilon$。 | 取值不能小于0，默认值为1e-6。 | - | - | - |
| y (Tensor) | 必选输出 | 归一化并缩放后的结果，对应公式中的$y$。 | shape和数据类型与`x`相同。 | float32、float16、bfloat16 | ND | 与`x`一致 |
| rstd (Tensor) | 必选输出 | 均方根的倒数，对应公式中的$rstd$。 | 数据类型固定为float32；与`gamma`对应的末尾各维大小均为1，其余维度与`x`相同。 | float32 | ND | 与`x`同维，形状为[A1,...,Ai,1,...,1]，末尾共`j`个1 |

- <term>Atlas推理系列产品</term>、<term>Kirin X90 处理器系列产品</term>、<term>Kirin 9030 处理器系列产品</term>：`x`、`gamma`和`y`不支持bfloat16。

## 约束说明

- `gamma`的维度数不能大于`x`的维度数。若`gamma`为`j`维，则`gamma`的shape必须与`x`的末尾`j`个维度完全相同，即`x`的shape为[A1,...,Ai,R1,...,Rj]时，`gamma`的shape必须为[R1,...,Rj]。
- <term>Atlas推理系列产品</term>：归一化维[R1,...,Rj]的数据量（R1×...×Rj×单个元素字节数）必须大于等于32 Bytes。
- 各产品支持的数据类型组合如下：

  - <term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：

    | `x`数据类型 | `gamma`数据类型 | `y`数据类型 | `rstd`数据类型 |
    | --- | --- | --- | --- |
    | float16 | float32 | float16 | float32 |
    | bfloat16 | float32 | bfloat16 | float32 |
    | float16 | float16 | float16 | float32 |
    | bfloat16 | bfloat16 | bfloat16 | float32 |
    | float32 | float32 | float32 | float32 |

  - <term>Atlas推理系列产品</term>、<term>Kirin X90 处理器系列产品</term>、<term>Kirin 9030 处理器系列产品</term>：

    | `x`数据类型 | `gamma`数据类型 | `y`数据类型 | `rstd`数据类型 |
    | --- | --- | --- | --- |
    | float16 | float16 | float16 | float32 |
    | float32 | float32 | float32 | float32 |

- 默认确定性实现。

## 调用示例

调用示例代码仅存放在开源仓，不随商发资料交付，详见[test_geir_rms_norm](../examples/test_geir_rms_norm.cpp)。GE图模式的编译和执行过程请参考[算子调用](../../../docs/zh/invocation/quick_op_invocation.md#ge图模式)。
