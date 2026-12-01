# HardSigmoidGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：[HardSigmoid](../hard_sigmoid/README.md)的反向算子，计算反向传播的梯度grad_input。

- 计算公式：

  $$
  HardsigmoidBackward(self, grad\_output)=
  \begin{cases}
  &grad\_output \ast \alpha, &if(0 < \alpha \ast self + \beta < 1) \\
  &0, &otherwise
  \end{cases}
  $$

## 参数说明

  <table style="undefined;table-layout: fixed; width: 800px"><colgroup>
  <col style="width: 110px">
  <col style="width: 130px">
  <col style="width: 300px">
  <col style="width: 180px">
  <col style="width: 80px">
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
      <td>grads</td>
      <td>输入</td>
      <td>反向传播过程中上一步输出的梯度，作为本反向算子的输入，公式中的grad_output。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>input_x</td>
      <td>输入</td>
      <td>表示HardSigmoid前向算子的输入Tensor，公式中的self。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>属性</td>
      <td>HardSigmoid的斜率，公式中的$\alpha$。默认值为$1/6$；图模式可通过该属性配置。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>属性</td>
      <td>HardSigmoid的偏移，公式中的$\beta$。默认值为$0.5$；图模式可通过该属性配置。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>反向传播梯度输出，公式中的HardsigmoidBackward(self, grad_output)。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
   </tr>
  </tbody>
  </table>

  - 图模式下，$\alpha$和$\beta$为可选属性，默认值分别为$1/6$和$0.5$；aclnn接口使用这两个默认值。

## 约束说明

- `grads`和`input_x`的数据类型必须一致，仅支持FLOAT、FLOAT16、BFLOAT16。
- `grads`和`input_x`的shape必须完全一致，输出`y`的shape和数据类型与`input_x`一致。
- 输入支持0至8维ND Tensor；超过8维时推导和Tiling均返回失败。
- 图模式下，`alpha`和`beta`必须为有限FLOAT值。

## 调用说明

| 调用方式   | 样例代码                                                                         | 说明                                                                                 |
| ---------------- |------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_hard_sigmoid_grad.cpp](examples/test_aclnn_hard_sigmoid_grad.cpp) | 通过[aclnnHardsigmoidBackward](docs/aclnnHardsigmoidBackward.md)接口方式调用HardSigmoidGrad算子。 |
