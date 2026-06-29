# FakeQuantWithMinMaxVars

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

- 算子功能：对输入`x`进行per-tensor假量化（Fake Quantization），`min`/`max`以Tensor输入（而非属性），通过Nudge算法将`min`/`max`调整为量化步长的整数倍后，执行量化-反量化操作。与`FakeQuantWithMinMaxArgs`的区别在于`min`/`max`为运行时Tensor输入而非编译期属性。

- 计算公式：

  **Nudge预计算：**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale = (max - min) / (qMax - qMin)$
  - $zp = qMin - min / scale$
  - $nudgedZp = clamp(round(zp), qMin, qMax)$
  - $nudgedMin = (qMin - nudgedZp) \times scale$
  - $nudgedMax = (qMax - nudgedZp) \times scale$

  **前向计算：**

  $$
  clamped = clamp(x, nudgedMin, nudgedMax)
  $$

  $$
  y = floor((clamped - nudgedMin) / scale + 0.5) \times scale + nudgedMin
  $$

  - 当 $min == max$ 时，输出 $y$ 全为0。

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
      <td><ul><li>表示算子输入的Tensor，对应公式中的x；</li><li>支持rank 0~8；</li><li>shape与输出y一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>输入</td>
      <td><ul><li>表示量化范围的最小值，对应公式中的min；</li><li>shape为[1]的标量Tensor；</li><li>必须小于等于max。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>输入</td>
      <td><ul><li>表示量化范围的最大值，对应公式中的max；</li><li>shape为[1]的标量Tensor；</li><li>必须大于等于min。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_bits</td>
      <td>可选属性</td>
      <td><ul><li>表示量化位宽，对应公式中的num_bits；</li><li>取值范围[2, 16]；</li><li>缺省值为8。</li></ul></td>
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
      <td><ul><li>表示假量化的计算输出，对应公式中的y；</li><li>shape和输入x一致。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## 约束说明

- 输入`x`与输出`y`的数据类型仅支持FLOAT32，shape必须完全一致。
- `min`、`max`为shape=[1]的标量Tensor，数据类型为FLOAT32。
- `num_bits`取值范围为[2, 16]。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式 | - | 通过[算子IR](./op_graph/fake_quant_with_min_max_vars_proto.h)构图方式调用FakeQuantWithMinMaxVars算子（min/max为Tensor输入，num_bits/narrow_range为属性）。 |
