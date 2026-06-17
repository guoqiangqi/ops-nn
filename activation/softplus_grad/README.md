# SoftplusGrad

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- **算子功能**：SoftplusGrad 是 Softplus 激活函数的反向传播算子（V1 版本，无参数），用于计算输入张量的梯度。
- **计算公式**：

  $$
  backprops = gradients \times sigmoid(features)
  $$

  其中 sigmoid 函数定义为：

  $$
  sigmoid(x) = \frac{1}{1 + e^{-x}}
  $$

- **数值稳定性**：针对 sigmoid 计算中的指数溢出风险，采用分段计算策略：
  - 当 `x >= 0` 时：`sigmoid(x) = 1 / (1 + exp(-x))`
  - 当 `x < 0` 时：`sigmoid(x) = exp(x) / (1 + exp(x))`

## 参数说明

<table style="table-layout: fixed; width: 100%"><colgroup>
<col style="width: 12%">
<col style="width: 12%">
<col style="width: 32%">
<col style="width: 24%">
<col style="width: 20%">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr></thead>
<tbody>
  <tr>
    <td>gradients</td>
    <td>输入</td>
    <td>上游传播的梯度张量，任意形状。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>features</td>
    <td>输入</td>
    <td>Softplus 激活函数的输入张量，与 gradients 形状相同。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprops</td>
    <td>输出</td>
    <td>反向传播的梯度张量，与输入形状相同。</td>
    <td>FLOAT16、FLOAT、BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 本算子支持 Ascend 950 芯片架构（DAV_3510 / arch35）以及其他兼容芯片。
- 输入 tensor 支持的数据类型为 FLOAT16、FLOAT 和 BFLOAT16，输出与输入数据类型一致。
- 输入 tensor 的格式必须为 ND。
- gradients 和 features 的形状必须完全一致。
- 支持任意 shape（包括 0 元素空 tensor 和小于 64 元素的小 shape），算子内部已处理边界情况。
- 支持 0-8 维张量。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn 接口调用 | [test_aclnn_softplus_grad](./examples/arch35/test_aclnn_softplus_grad.cpp) | 通过 aclnn API 方式调用 SoftplusGrad 算子。 |
| 图模式调用 | [test_geir_softplus_grad](./examples/arch35/test_geir_softplus_grad.cpp) | 通过[算子IR](./op_graph/softplus_grad_proto.h)构图方式调用 SoftplusGrad 算子。 |
