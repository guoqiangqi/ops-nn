# HardShrinkGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
| <term>Atlas 推理系列产品</term>    |     ×    |
| <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：[HardShrink](../hard_shrink/README.md)的反向算子，计算反向传播的梯度gradInput。

- 计算公式：

  $$
  HardshrinkBackward(x,grad)=
  \begin{cases}
  &grad, &if(x > \lambda) \\
  &grad, &if(x < -\lambda) \\
  &0, &otherwise
  \end{cases}
  $$

## 参数说明

  <table style="undefined;table-layout: fixed; width: 1420px"><colgroup>
  <col style="width: 171px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 250px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>gradients</td>
      <td>输入</td>
      <td>反向传播过程中上一步输出的梯度，作为本反向算子的输入，公式中的grad。</td>
      <td><ul><li>gradients与features的shape满足broadcast关系。</li><li>gradients与features、backprops的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>features</td>
      <td>输入</td>
      <td>表示输入的Tensor，公式中的x。</td>
      <td><ul><li>gradients与features的shape满足broadcast关系。</li><li>gradients与features、backprops的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>lambd</td>
      <td>输入</td>
      <td>公式中的λ，aclScalar类型。</td>
      <td>当lambd小于0时，按0计算。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>backprops</td>
      <td>输出</td>
      <td>反向传播梯度输出，公式中的HardshrinkBackward(x,grad)。</td>
      <td><ul><li>backprops的shape与features和gradients的broadcast后的shape一致。</li><li>gradients与features、backprops的数据类型一致。</li><li>支持空Tensor。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
   </tr>
  </tbody>
  </table>
   - <term>Atlas 训练系列产品</term>：数据类型支持FLOAT、FLOAT16。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码                                                                         | 说明                                                                                 |
| ---------------- |------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_hard_shrink_backward.cpp](examples/test_aclnn_hard_shrink_backward.cpp) | 通过[aclnnHardshrinkBackward](docs/aclnnHardshrinkBackward.md)接口方式调用HardShrinkGrad算子。 |
