# FakeQuantWithMinMaxVarsPerChannelGradient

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

- 算子功能：计算`FakeQuantWithMinMaxVarsPerChannel`的反向梯度，分别对输入`x`、`min`、`max`求导，per-channel独立计算。

- 计算公式：

  **Nudge预计算（per-channel，与前向一致）：**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale_c = (max_c - min_c) / (qMax - qMin)$
  - $zp_c = qMin - min_c / scale_c$
  - $nudgedZp_c = clamp(round(zp_c), qMin, qMax)$
  - $nudgedMin_c = (qMin - nudgedZp_c) \times scale_c$
  - $nudgedMax_c = (qMax - nudgedZp_c) \times scale_c$

  **反向梯度计算：**

  $$
  backprops\_wrt\_x_c = gradients_c \times (nudgedMin_c \le x_c \le nudgedMax_c)
  $$

  $$
  backprop\_wrt\_min_c = \sum_{rows} (gradients_c \times (x_c < nudgedMin_c))
  $$

  $$
  backprop\_wrt\_max_c = \sum_{rows} (gradients_c \times (x_c > nudgedMax_c))
  $$

  - 当 $max_c \le min_c$ 时（退化通道），$nudgedMin_c = -\infty$，$nudgedMax_c = +\infty$，该通道梯度直通。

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
      <td><ul><li>反向传播的梯度输入；</li><li>shape为[..., C]，与x一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td><ul><li>前向输入的Tensor；</li><li>shape为[..., C]，与gradients一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td><ul><li>前向的per-channel量化范围最小值；</li><li>shape为[C]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td><ul><li>前向的per-channel量化范围最大值；</li><li>shape为[C]。</li></ul></td>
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
      <td><ul><li>对min的per-channel梯度；</li><li>shape为[C]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprop_wrt_max</td>
      <td>输出</td>
      <td><ul><li>对max的per-channel梯度；</li><li>shape为[C]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入`gradients`与`x`的数据类型仅支持FLOAT32，shape必须完全一致。
- `min`、`max`为shape=[C]的1D Tensor，C必须与`x`/`gradients`最后一维一致，数据类型为FLOAT32。
- `num_bits`取值范围为[2, 16]。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | - | 通过[算子IR](./op_graph/fake_quant_with_min_max_vars_per_channel_gradient_proto.h)构图方式调用FakeQuantWithMinMaxVarsPerChannelGradient算子。 |
