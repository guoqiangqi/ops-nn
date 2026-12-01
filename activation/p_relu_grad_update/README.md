# PReluGradUpdate

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     ×    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：完成PReLU反向传播计算，返回输入features的梯度gradInput以及用于计算weights梯度的中间结果update。
- 计算公式：

  $$
  gradInput
  =
  \begin{cases}
  gradOutput, & self > 0 \\
  weight \times gradOutput, & self \le 0
  \end{cases}
  $$

  $$
  update
  =
  \begin{cases}
  0, & self > 0 \\
  self \times gradOutput, & self \le 0
  \end{cases}
  $$

## 参数说明

 <table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>grads</td>
      <td>输入</td>
      <td>prelu正向的输出y反向传播的梯度</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  <tr>
      <td>features</td>
      <td>输入</td>
      <td>prelu正向的输入features</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
  </tr>
  <tr>
      <td>weights</td>
      <td>输入</td>
      <td>prelu正向的输入weights</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
  </tr>
  <tr>
      <td>dx</td>
      <td>输出</td>
      <td>features的梯度</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
  </tr>
  <tr>
      <td>update</td>
      <td>输出</td>
      <td>weights梯度计算的中间结果，用于后续reduce计算</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
  </tr>
   </tbody>
  </table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_prelu_backward](./examples/test_aclnn_prelu_backward.cpp) | 通过[aclnnPReluBackward](./docs/aclnnPreluBackward.md)接口方式调用PReluGradUpdate算子。 |
