# INTrainingUpdateGradGammaBeta

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

表中除Ascend 950外的产品沿用CANN已有实现；本目录新增实现及本轮验收范围为Ascend 950。

## 功能说明

- 算子功能：在InstanceNorm训练反向传播中，将上游按instance得到的`gamma`梯度部分和`res_gamma`与`beta`梯度部分和`res_beta`分别沿第0轴求和，保留规约轴，得到最终梯度`pd_gamma`与`pd_beta`。
- 计算公式：

  $$
  pd\_gamma_{(0,\ldots)} = \sum_{n=0}^{N-1} res\_gamma_{(n,\ldots)}
  $$

  $$
  pd\_beta_{(0,\ldots)} = \sum_{n=0}^{N-1} res\_beta_{(n,\ldots)}
  $$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|:--|:--|:--|:--|:--|
| res_gamma | 输入 | `gamma`梯度的部分和。公开接口为4维，各维必须大于0。 | FLOAT32 | NCHW、NHWC |
| res_beta | 输入 | `beta`梯度的部分和。shape和format必须与`res_gamma`相同。 | FLOAT32 | NCHW、NHWC |
| pd_gamma | 输出 | `res_gamma`沿第0轴求和并保留规约轴的结果；shape等于输入shape且第0维为1。 | FLOAT32 | NCHW、NHWC |
| pd_beta | 输出 | `res_beta`沿第0轴求和并保留规约轴的结果；shape与`pd_gamma`相同。 | FLOAT32 | NCHW、NHWC |

### 产品差异说明

各支持产品的公开参数能力一致：输入和输出均为4维FLOAT32 Tensor，逻辑格式为NCHW或NHWC，
两个输入的shape和format必须相同，且不包含属性。实现归属和动态图能力如下。

| 产品 | 支持能力/限制 |
|:--|:--|
| <term>Ascend 950PR/Ascend 950DT</term> | 由本目录的Ascend 950实现承接，支持静态shape以及编译期动态rank/dim的GEIR构图；执行前必须具体化为各维大于0的4维NCHW或NHWC Tensor。 |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term><br><term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term><br><term>Atlas 200I/500 A2 推理产品</term><br><term>Atlas 推理系列产品</term><br><term>Atlas 训练系列产品</term> | 由CANN内置的存量实现承接，公开契约仍为4维FLOAT32 NCHW或NHWC。图编译过程中可能转换为NDC1HWC0内部存储格式；该内部格式不是用户可直接传入的公开参数格式。 |

## 约束说明

- 公共图接口的两个输入shape必须相同，输出shape为输入shape的第0维改成1；公开执行接口为4维NCHW或NHWC，不提供aclnn单算子接口。
- Ascend 950执行时，四个输入输出Tensor的format必须完全相同，运行时各维必须大于0，不支持空Tensor。
- Ascend 950支持编译期动态shape和动态rank推导；运行时必须提供满足公开接口约束的具体shape。
- Ascend 950要求元素数量与FP32字节数的计算可表示，输入和输出字节数均不得超过`INT64_MAX`；发生溢出或平台资源不足时返回失败。
- 确定性计算：Ascend 950实现按固定的第0轴顺序累加，不使用跨核原子累加，默认确定性实现。
- Ascend 950的FLOAT32验收标准为`rtol=2^-10`、`atol=2^-16`、匹配元素比例不低于0.99，且最大绝对误差不超过`1e-2`；NaN和Inf按类别一致性校验。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--|:--|:--|
| GEIR图模式 | [算子IR定义](op_graph/in_training_update_grad_gamma_beta_proto.h)、[GEIR构图样例](examples/test_geir_in_training_update_grad_gamma_beta.cpp) | 按算子IR定义创建`INTrainingUpdateGradGammaBeta`节点，依次连接`res_gamma`和`res_beta`，并读取`pd_gamma`和`pd_beta`；本算子不包含属性。 |

## 参考资源

- [算子IR定义](op_graph/in_training_update_grad_gamma_beta_proto.h)
