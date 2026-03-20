# Atan

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品</term> |    √     |

## 功能说明

- 算子功能：按元素做三角函数反正切运算，计算公式如下：
- 计算公式：
  $$
  output_i = scale \cdot
  \begin{cases}
  input_i, & input_i > 0 \\
  \alpha \cdot (\exp(input_i) - 1), & input_i \leq 0
  \end{cases}
  $$

  $$
  \alpha = 1.6732632423543772848170429916717
  $$

  $$
  scale = 1.0507009873554804934193349852946
  $$


## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>x</td>
      <td>输入</td>
      <td>公式中的输入张量x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的输出张量y。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>


## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_selu](./examples/test_aclnn_selu.cpp) | 通过[aclnnSelu](./docs/aclnnSelu&aclnnInplaceSelu.md)接口方式调用Selu算子。 

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| ---- | ---- | ---- | ---- | ---- |
| HPC+AI | 个人开发者 | Selu | 2025/03/21 | Selu算子适配开源仓 |   |

