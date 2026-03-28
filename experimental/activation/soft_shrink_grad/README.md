# SoftShrinkGrad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 算子功能：求Softshrink激活函数的反向梯度。

- 计算公式：

$$
\text{grad\_input}_i = \begin{cases} \text{grad\_output}_i, & \text{if } |self_i| > \lambda \\ 0, & \text{otherwise} \end{cases}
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
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad_output</td>
      <td>输入</td>
      <td>上游传入的梯度Tensor。</td>
      <td>fp16、fp32、bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>前向输入Tensor，用于判断梯度mask。</td>
      <td>fp16、fp32、bf16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>lambd</td>
      <td>属性</td>
      <td>Softshrink公式中的lambda值，默认0.5，需 >= 0。</td>
      <td>float</td>
      <td>标量</td>
    </tr>
    <tr>
      <td>grad_input</td>
      <td>输出</td>
      <td>反向梯度计算结果，shape与grad_output相同。</td>
      <td>fp16、fp32、bf16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- grad_output与self的shape和dtype必须一致。
- lambd属性值必须 >= 0。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|----------|---------|------|
| aclnn调用 | [test_aclnn_soft_shrink_grad.cpp](./examples/test_aclnn_soft_shrink_grad.cpp) | 通过aclnn接口方式调用SoftShrinkGrad算子。 |

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| yourealize | 个人开发者 | SoftShrinkGrad | 2025/03 | SoftShrinkGrad算子适配开源仓 |
