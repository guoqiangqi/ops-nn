# FakeQuantWithMinMaxVarsPerChannel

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

- 算子功能：对输入`x`进行per-channel假量化（Fake Quantization），沿最后一维（通道维C）的每个通道独立使用各自的`min[c]`/`max[c]`进行Nudge假量化。与`FakeQuantWithMinMaxVars`的区别在于`min`/`max`为per-channel的1D Tensor而非标量。

- 计算公式：

  **Nudge预计算（per-channel，c为通道索引）：**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale_c = (max_c - min_c) / (qMax - qMin)$
  - $zp_c = qMin - min_c / scale_c$
  - $nudgedZp_c = clamp(round(zp_c), qMin, qMax)$
  - $nudgedMin_c = (qMin - nudgedZp_c) \times scale_c$
  - $nudgedMax_c = (qMax - nudgedZp_c) \times scale_c$

  **前向计算：**

  $$
  clamped_c = clamp(x_c, nudgedMin_c, nudgedMax_c)
  $$

  $$
  y_c = floor((clamped_c - nudgedMin_c) / scale_c + 0.5) \times scale_c + nudgedMin_c
  $$

  - 当 $|min_c| + |max_c| == 0$ 时，该通道输出 $y_c$ 全为0。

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
      <td>x</td>
      <td>输入</td>
      <td><ul><li>表示算子输入的Tensor，对应公式中的x；</li><li>shape为[..., C]，最后一维为通道数C；</li><li>shape与输出y一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td><ul><li>表示per-channel量化范围的最小值；</li><li>shape为[C]，与x最后一维一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td><ul><li>表示per-channel量化范围的最大值；</li><li>shape为[C]，与x最后一维一致。</li></ul></td>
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
      <td>y</td>
      <td>输出</td>
      <td><ul><li>表示假量化的计算输出；</li><li>shape和输入x一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入`x`与输出`y`的数据类型仅支持FLOAT32，shape必须完全一致。
- `min`、`max`为shape=[C]的1D Tensor，C必须与`x`最后一维一致，数据类型为FLOAT32。
- `num_bits`取值范围为[2, 16]。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | - | 通过[算子IR](./op_graph/fake_quant_with_min_max_vars_per_channel_proto.h)构图方式调用FakeQuantWithMinMaxVarsPerChannel算子（per-channel min/max为1D Tensor输入）。 |
