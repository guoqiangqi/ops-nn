# RmsNormGrad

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

  计算RmsNorm的反向传播结果。根据反向传入梯度`dy`、正向输入`x`、正向中间结果`rstd`和缩放因子`gamma`，计算输入梯度`dx`以及缩放因子梯度`dgamma`。

- 计算公式：

  对每个非归一化位置$p$，将对应的归一化后缀展平为$n$个元素，并令$rstd_p=1/\operatorname{Rms}(\mathbf{x}_p)$，则：

  $$
  m_p=\frac{1}{n}\sum_{q=1}^{n}(dy_{p,q}\cdot \gamma_q\cdot x_{p,q}\cdot rstd_p)
  $$

  $$
  dx_{p,q}=(dy_{p,q}\cdot \gamma_q-rstd_p\cdot x_{p,q}\cdot m_p)\cdot rstd_p
  $$

  $$
  dgamma_q=\sum_p(dy_{p,q}\cdot x_{p,q}\cdot rstd_p)
  $$

  其中，$n$表示`gamma`的元素个数，$q$表示展平后的归一化索引，$p$表示`gamma`所对应维度之外参与梯度累加的非归一化索引。

  下文令$j=\operatorname{rank}(gamma)$，$i=\operatorname{rank}(x)-j$，其中$j\geq 1$、$i\geq 0$。`x`和`dy`的shape记为[A1,...,Ai,R1,...,Rj]，`gamma`的shape记为[R1,...,Rj]；当$i=0$时，[A1,...,Ai]为空序列。

## Ascend IR定义

Ascend IR定义所在头文件路径：[rms_norm_grad_proto.h](../op_graph/rms_norm_grad_proto.h)

```c++
REG_OP(RmsNormGrad)
    .INPUT(dy, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(rstd, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dgamma, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .OP_END_FACTORY_REG(RmsNormGrad)
```

## 参数说明

| 参数名 | 输入/属性/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) |
| --- | --- | --- | --- | --- | --- | --- |
| dy (Tensor) | 必选输入 | 反向传入的梯度，对应公式中的$dy$。 | shape和数据类型必须与`x`相同；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[A1,...,Ai,R1,...,Rj] |
| x (Tensor) | 必选输入 | 正向算子的输入，对应公式中的$x$。 | shape和数据类型必须与`dy`相同。 | float32、float16、bfloat16 | ND | 与`dy`一致 |
| rstd (Tensor) | 必选输入 | 正向计算得到的均方根倒数，对应公式中的$rstd$。 | 数据类型必须为float32；shape关系见“约束说明”。 | float32 | ND | 以[A1,...,Ai]为基准，可在末尾删除或补充大小为1的维度 |
| gamma (Tensor) | 必选输入 | 正向归一化计算的缩放因子，对应公式中的$\gamma$。 | 与`x`的shape关系见“约束说明”；有效数据类型组合见“约束说明”。 | float32、float16、bfloat16 | ND | 1-8维，形状为[R1,...,Rj] |
| dx (Tensor) | 必选输出 | 输入`x`的梯度，对应公式中的$dx$。 | shape与`x`相同，数据类型与`dy`相同。 | float32、float16、bfloat16 | ND | 与`x`一致 |
| dgamma (Tensor) | 必选输出 | 缩放因子`gamma`的梯度，对应公式中的$dgamma$。 | shape与`gamma`相同，数据类型固定为float32。 | float32 | ND | 与`gamma`一致 |

- <term>Atlas推理系列产品</term>：`dy`、`x`、`gamma`和`dx`不支持bfloat16。

## 约束说明

- `dy`与`x`的shape必须相同。`gamma`的维度数不能大于`x`的维度数；若`gamma`为`j`维，则`gamma`的shape必须与`x`的末尾`j`个维度完全相同，即`x`的shape为[A1,...,Ai,R1,...,Rj]时，`gamma`的shape必须为[R1,...,Rj]。
- `rstd`的shape以[A1,...,Ai]为基准：可从末尾删除零个或多个大小为1的维度，或在末尾补充零个或多个大小为1的维度；其元素个数必须等于A1×...×Ai，当$i=0$时该乘积按1计算。非空场景下，RmsNorm输出的`rstd`满足该约束，可直接作为输入。
- <term>Ascend 950PR&950DT系列产品</term>：支持非归一化维[A1,...,Ai]中存在大小为0的维度。此时`dy`、`x`、`rstd`和`dx`为空Tensor，`dgamma`为全0；归一化维[R1,...,Rj]和`gamma`的各维大小必须大于0。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>：不支持空Tensor，输入Tensor的各维大小必须大于0。
- <term>Atlas推理系列产品</term>：归一化维[R1,...,Rj]的数据量（R1×...×Rj×单个元素字节数）必须大于等于32 Bytes。
- 各产品支持的数据类型组合如下：

  - <term>Ascend 950PR&950DT系列产品</term>、<term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：

    | `dy`数据类型 | `x`数据类型 | `rstd`数据类型 | `gamma`数据类型 | `dx`数据类型 | `dgamma`数据类型 |
    | --- | --- | --- | --- | --- | --- |
    | float16 | float16 | float32 | float32 | float16 | float32 |
    | bfloat16 | bfloat16 | float32 | float32 | bfloat16 | float32 |
    | float16 | float16 | float32 | float16 | float16 | float32 |
    | float32 | float32 | float32 | float32 | float32 | float32 |
    | bfloat16 | bfloat16 | float32 | bfloat16 | bfloat16 | float32 |

  - <term>Atlas推理系列产品</term>：

    | `dy`数据类型 | `x`数据类型 | `rstd`数据类型 | `gamma`数据类型 | `dx`数据类型 | `dgamma`数据类型 |
    | --- | --- | --- | --- | --- | --- |
    | float16 | float16 | float32 | float16 | float16 | float32 |
    | float32 | float32 | float32 | float32 | float32 | float32 |

- <term>Ascend 950PR&950DT系列产品</term>：默认确定性实现。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>：默认非确定性实现。

## 调用示例

调用示例代码仅存放在开源仓，不随商发资料交付，详见[test_geir_rms_norm_grad](../examples/test_geir_rms_norm_grad.cpp)。GE图模式的编译和执行过程请参考[算子调用](../../../docs/zh/invocation/quick_op_invocation.md#ge图模式)。
