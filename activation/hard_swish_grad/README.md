# HardSwishGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     √    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：HardSwish激活函数的反向传播，完成张量self的梯度计算。
- 计算公式：

  $$
  out_{i} = gradOutput_{i} \times gradSelf_{i}
  $$

  其中gradSelf的计算公式为：

  $$
  gradSelf_{i} = \begin{cases}
  0, & self_{i} \lt -3, \\
  self_{i} / 3 + 0.5, & -3 \le self_{i} \le 3, \\
  1, & self_{i} \gt 3
  \end{cases}
  $$

## 参数说明

  <table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>支持空Tensor。表示HardSwish激活函数正向输出的梯度，公式中的gradOutput。shape和数据类型需要与self、grad_input相同，支持0到8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND、NCHW、NHWC</td>
    </tr>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>支持空Tensor。表示用于计算激活函数的张量，公式中的self。shape和数据类型需要与grad_output、grad_input相同，支持0到8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND、NCHW、NHWC</td>
    </tr>
    <tr>
      <td>grad_input</td>
      <td>输出</td>
      <td>支持空Tensor。表示HardSwish正向输入的梯度值，即对输入进行求导后的结果。shape和数据类型需要与grad_output、self相同，支持0到8维。</td>
      <td>BFLOAT16、FLOAT16、FLOAT32</td>
      <td>ND、NCHW、NHWC</td>
    </tr>
  </tbody></table>

## 约束说明

- grad_output、self和grad_input的数据类型必须一致，仅支持FLOAT、FLOAT16、BFLOAT16。
- grad_output、self和grad_input的shape必须完全一致，不支持广播。
- 输入和输出支持0到8维，支持空Tensor。
- aclnn接口支持ND、NCHW和NHWC数据格式，同一调用中各Tensor的数据格式必须一致。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_hard_swish_backward](examples/test_aclnn_hard_swish_backward.cpp) | 通过[aclnnHardswishBackward](docs/aclnnHardswishBackward.md)接口方式调用HardSwishGrad算子。 |
