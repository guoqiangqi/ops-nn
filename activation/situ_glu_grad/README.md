# SituGluGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |    √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：SiTU 门控线性单元（SiTU Gated Linear Unit）激活函数的反向梯度计算。根据上游梯度 grad_y 和前向输入 x，计算输入 x 的梯度 grad_x。

- 计算流程：

  对给定的输入张量 x（维度为 [..., cut]，cut 为偶数，令 h = cut // 2）和上游梯度 grad_y（维度为 [..., h]）：

  1. 根据 activate_left 切分 x 为 gate 和 up（各 shape [..., h]）。

  2. 计算前向中间量：

     $$
     t = \tanh\left(\frac{gate}{\beta}\right), \quad s = \sigma(gate), \quad situ\_a = \beta \cdot t \cdot s
     $$

     当 linear_beta > 0 时：$up' = linear\_beta \cdot \tanh(up / linear\_beta)$，否则 $up' = up$。

  3. 乘积法则：

     $$
     grad\_situ\_a = grad\_y \cdot up', \quad grad\_up' = grad\_y \cdot situ\_a
     $$

  4. gate 梯度：

     $$
     grad\_gate = grad\_situ\_a \cdot s \cdot \left[ (1 - t^2) + \beta \cdot t \cdot (1 - s) \right]
     $$

  5. up 梯度：

     - linear_beta > 0 时：$grad\_up = grad\_up' \cdot (1 - \tanh^2(up / linear\_beta))$
     - linear_beta ≤ 0 时：$grad\_up = grad\_up'$

  6. 根据 activate_left 将 grad_gate、grad_up 拼接为 grad_x（shape 与 x 一致）。

## 约束说明

- 输入数据类型支持 FLOAT（float32）、FLOAT16（fp16）、BFLOAT16（bf16），输出数据类型与输入保持一致；fp16/bf16 输入时算子内部统一转为 float32 计算后再转回原数据类型。
- 输入 x 在 dim 维度上的大小必须为偶数。
- grad_y 在 dim 维度上的大小为 x 的一半。
- dim 取值范围为 [-x.dim(), x.dim()-1]，默认 -1。

## 接口

- aclnn 接口：[aclnnSituGluBackward](./docs/aclnnSituGluBackward.md)
