# SoftplusV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     √    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：逐元素计算Softplus激活值；当`beta * x`大于`threshold`时直接输出x，避免指数计算溢出。

- 计算公式：

  $$
  y_i = \begin{cases}
  \dfrac{1}{\beta}\ln\left(1 + \exp(\left(\beta x_i\right)\right), & \beta x_i \leq threshold \\
  x_i, & \beta x_i > threshold
  \end{cases}
  $$

  其中，$x_i$表示输入张量`x`的第$i$个元素，$y_i$表示输出张量`y`的第$i$个元素。

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>公式中的输入张量x。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>公式中的输出张量y，shape和数据类型与x相同。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>可选属性</td>
      <td>公式中的缩放系数beta，默认值为1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>可选属性</td>
      <td>公式中的线性化阈值threshold，默认值为20.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

- <term>Ascend 950PR/Ascend 950DT</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持FLOAT16、FLOAT、BFLOAT16。
- <term>Atlas 200I/500 A2 推理产品</term>、<term>Atlas 推理系列产品</term>、<term>Atlas 训练系列产品</term>：支持FLOAT16、FLOAT，不支持BFLOAT16。

## 约束说明

- 输入与输出的shape和数据类型必须一致，数据格式为ND。
- aclnn接口支持空Tensor和非连续Tensor，输入与输出的维度不大于8。
- beta和threshold必须能够转换为x的数据类型。
- <term>Atlas 200I/500 A2 推理产品</term>支持GE图模式，不支持aclnnSoftplus接口。
- beta等于0时，当前实现按照$1 / beta$为正无穷处理。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|---|---|---|
| aclnn API | [test_aclnn_softplus.cpp](./examples/test_aclnn_softplus.cpp) | 通过[aclnnSoftplus](./docs/aclnnSoftplus.md)接口调用SoftplusV2算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/softplus_v2_proto.h)构图调用SoftplusV2算子。 |
