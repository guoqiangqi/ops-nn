# INTrainingUpdateGradGammaBeta

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

除 Ascend 950 外的产品沿用 CANN 已有实现；本目录新增的 Ascend C 实现仅面向 Ascend 950。

## 功能说明

本算子用于 InstanceNorm 训练反向传播的参数梯度归约。它分别将 `res_gamma` 和 `res_beta`
沿第 0 维求和并保留规约维，得到 `pd_gamma` 和 `pd_beta`：

$$
pd\_gamma = \sum_{n=0}^{N-1} res\_gamma[n, \ldots], \qquad
pd\_beta = \sum_{n=0}^{N-1} res\_beta[n, \ldots].
$$

输出 shape 与输入 shape 相同，但第 0 维固定为 1。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|:--|:--|:--|:--|:--|
| res_gamma | 输入 | `gamma` 梯度的部分和。 | FLOAT32 | NCHW、NHWC、NCDHW、NDHWC、ND |
| res_beta | 输入 | `beta` 梯度的部分和，shape 和 format 与 `res_gamma` 相同。 | FLOAT32 | 与 `res_gamma` 相同 |
| pd_gamma | 输出 | `res_gamma` 沿第 0 维求和的结果。 | FLOAT32 | 与输入相同 |
| pd_beta | 输出 | `res_beta` 沿第 0 维求和的结果。 | FLOAT32 | 与输入相同 |

## 约束说明

- 本算子无属性，规约轴固定为第 0 维并保留规约维。
- 两个输入必须具有相同的 shape、数据类型和数据格式，不支持广播。
- NCHW、NHWC 对应 4 维输入，NCDHW、NDHWC 对应 5 维输入；ND 用作稠密张量内部执行视图。
- 第 0 维为 0 时执行空集求和，输出元素为 0；非规约维为 0 时输出为空张量。
- 本目录不提供 aclnn 单算子接口。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:--|:--|:--|
| GEIR 图模式 | [构图样例](examples/test_geir_in_training_update_grad_gamma_beta.cpp) | 通过[算子 IR](op_graph/in_training_update_grad_gamma_beta_proto.h)创建 `INTrainingUpdateGradGammaBeta` 节点。 |
