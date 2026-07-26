# INTrainingUpdateGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：InstanceNorm训练反向传播的第一阶段（对空间维归约、保留per-(N, C)的部分和）。先用输入的`mean`/`variance`将`x`归一化，再与`dy`相乘并沿空间维求和得到`res_gamma`；`dy`直接沿空间维求和得到`res_beta`。**不对N归约**（对N的归约由下游独立算子`INTrainingUpdateGradGammaBeta`完成）。
- 计算公式（`ε`为编译期常量`1e-6`）：

  $$
  x\_norm = (x - mean) \cdot \frac{1}{\sqrt{variance + \varepsilon}}
  $$

  $$
  res\_gamma = \sum_{spatial}(dy \cdot x\_norm), \quad res\_beta = \sum_{spatial}(dy)
  $$

- 累加全程fp32；空归约（D/H/W存在0）时两个输出均为0.0（求和空集）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| dy | 输入 | 梯度，含完整空间维，对应公式中的`dy`。 | FLOAT16、FLOAT32 | NDC1HWC0 |
| x | 输入 | 前向输入，含完整空间维，数据类型与dy一致。 | FLOAT16、FLOAT32 | NDC1HWC0 |
| variance | 输入 | 每实例方差，空间维为1。 | FLOAT32 | NDC1HWC0 |
| mean | 输入 | 每实例均值，空间维为1。 | FLOAT32 | NDC1HWC0 |
| res_gamma | 输出 | `sum_over_spatial(dy * x_norm)`，空间维为1，shape与variance一致。 | FLOAT32 | NDC1HWC0 |
| res_beta | 输出 | `sum_over_spatial(dy)`，空间维为1，shape与variance一致。 | FLOAT32 | NDC1HWC0 |

- 属性：无。`epsilon`为编译期常量`1e-6`，不是算子属性。
- dtype约束：`dy`/`x`为FLOAT16或FLOAT32且两者一致；`variance`/`mean`及两个输出恒为FLOAT32；无BFLOAT16。
- format约束：仅NDC1HWC0（6D，(N, D, C1, H, W, C0)），归约轴为[1, 3, 4]（D, H, W）。

## 约束说明

- 仅提供NDC1HWC0 fp16/fp32两个二进制配置，对齐A2（910B/910C）已发布二进制的支持面。
- 仅支持GE图调用（`aclnn_exclude`），无aclnn/tf/onnx/caffe/torch单算子通路。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_in_training_update_grad](./examples/test_geir_in_training_update_grad.cpp) | 通过[算子IR](op_graph/in_training_update_grad_proto.h)构图方式调用INTrainingUpdateGrad算子。 |
