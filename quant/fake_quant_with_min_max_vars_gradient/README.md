# FakeQuantWithMinMaxVarsGradient

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：计算`FakeQuantWithMinMaxVars`的反向梯度，分别对输入`x`、`min`、`max`求导。

- 计算公式：

  **Nudge预计算（与前向一致）：**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale = (max - min) / (qMax - qMin)$
  - $zp = qMin - min / scale$
  - $nudgedZp = clamp(round(zp), qMin, qMax)$
  - $nudgedMin = (qMin - nudgedZp) \times scale$
  - $nudgedMax = (qMax - nudgedZp) \times scale$

  **反向梯度计算：**

  $$
  backprops\_wrt\_x = gradients \times (nudgedMin \le x \le nudgedMax)
  $$

  $$
  backprop\_wrt\_min = \sum (gradients \times (x < nudgedMin))
  $$

  $$
  backprop\_wrt\_max = \sum (gradients \times (x > nudgedMax))
  $$

  - 当 $max \le min$ 时（退化情形），$nudgedMin = -\infty$，$nudgedMax = +\infty$，梯度直通（$backprops\_wrt\_x = gradients$）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 180px">
  <col style="width: 170px">
  <col style="width: 360px">
  <col style="width: 190px">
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
      <td>gradients</td>
      <td>输入</td>
      <td><ul><li>反向传播的梯度输入；</li><li>shape与x一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td><ul><li>前向输入的Tensor，对应公式中的x；</li><li>shape与gradients一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td><ul><li>前向的量化范围最小值；</li><li>shape为[1]的标量Tensor。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td><ul><li>前向的量化范围最大值；</li><li>shape为[1]的标量Tensor。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_bits</td>
      <td>可选属性</td>
      <td><ul><li>表示量化位宽；</li><li>取值范围[2, 16]；</li><li>缺省值为8。</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrow_range</td>
      <td>可选属性</td>
      <td><ul><li>表示是否使用窄量化范围；</li><li>true时qMin=1，false时qMin=0；</li><li>缺省值为false。</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>backprops_wrt_x</td>
      <td>输出</td>
      <td><ul><li>对x的梯度；</li><li>shape与gradients一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprop_wrt_min</td>
      <td>输出</td>
      <td><ul><li>对min的梯度；</li><li>shape为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprop_wrt_max</td>
      <td>输出</td>
      <td><ul><li>对max的梯度；</li><li>shape为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入`gradients`与`x`的数据类型仅支持FLOAT32，shape必须完全一致。
- `min`、`max`为shape=[1]的标量Tensor，数据类型为FLOAT32。
- `num_bits`取值范围为[2, 16]。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | - | 通过[算子IR](./op_graph/fake_quant_with_min_max_vars_gradient_proto.h)构图方式调用FakeQuantWithMinMaxVarsGradient算子。 |
