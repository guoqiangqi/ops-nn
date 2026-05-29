# fake_quant_with_min_max_vars_gradient

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：计算 FakeQuantWithMinMaxVars 操作的反向传播梯度，用于量化感知训练（QAT）。根据前向传播输入 x、上游梯度 gradients 和 PerTensor 量化范围 [min, max]，计算对 x、min、max 的梯度。

- 计算公式：

  首先计算 nudged 量化范围：

  $$
  quant\_min = \begin{cases} 1 & narrow\_range = true \\ 0 & narrow\_range = false \end{cases}
  $$

  $$
  quant\_max = 2^{num\_bits} - 1
  $$

  $$
  scale = \frac{max - min}{quant\_max - quant\_min}
  $$

  $$
  nudgedZeroPoint = \text{clip}(\text{round}(quant\_min - \frac{min}{scale}),\ quant\_min,\ quant\_max)
  $$

  $$
  nudgedMin = (quant\_min - nudgedZeroPoint) \times scale
  $$

  $$
  nudgedMax = (quant\_max - nudgedZeroPoint) \times scale
  $$

  当 min 和 max 不同时为零：

  $$
  backprops\_wrt\_x_i = \begin{cases} gradients_i & nudgedMin \leq x_i \leq nudgedMax \\ 0 & otherwise \end{cases}
  $$

  $$
  backprop\_wrt\_min = \sum_{i:\ x_i < nudgedMin} gradients_i
  $$

  $$
  backprop\_wrt\_max = \sum_{i:\ x_i > nudgedMax} gradients_i
  $$

  当 min 和 max 同时为零（$|min| + |max| < 10^{-10}$）：

  $$
  backprops\_wrt\_x_i = gradients_i, \quad backprop\_wrt\_min = 0, \quad backprop\_wrt\_max = 0
  $$

## 参数说明

<table style="table-layout: fixed; width: 1576px"><colgroup>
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
  </tr></thead>
<tbody>
  <tr>
    <td>gradients</td>
    <td>输入</td>
    <td>上游梯度张量，shape 与 x 完全相同。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x</td>
    <td>输入</td>
    <td>前向传播输入张量。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>min</td>
    <td>输入</td>
    <td>PerTensor 量化最小值，shape 必须为 (1,)。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>max</td>
    <td>输入</td>
    <td>PerTensor 量化最大值，shape 必须为 (1,)。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>num_bits</td>
    <td>可选属性</td>
    <td><ul><li>量化位宽。</li><li>默认值为 8。</li><li>取值范围 [2, 16]。</li></ul></td>
    <td>INT</td>
    <td>-</td>
  </tr>
  <tr>
    <td>narrow_range</td>
    <td>可选属性</td>
    <td><ul><li>是否使用窄范围量化。</li><li>默认值为 false。</li><li>true 时 quant_min=1，false 时 quant_min=0。</li></ul></td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>backprops_wrt_x</td>
    <td>输出</td>
    <td>对 x 的梯度，shape 与 x 相同。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprop_wrt_min</td>
    <td>输出</td>
    <td>对 min 的梯度，shape=(1,)。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>backprop_wrt_max</td>
    <td>输出</td>
    <td>对 max 的梯度，shape=(1,)。</td>
    <td>FLOAT</td>
    <td>ND</td>
  </tr>
</tbody></table>

## 约束说明

- 仅支持 float32 数据类型。
- 仅支持 PerTensor 量化模式，min 和 max 必须为 shape=(1,) 的标量张量。
- gradients 和 x 的 shape 必须完全相同，rank 范围 [0, 8]。
- num_bits 取值范围为 [2, 16]。
- 算子默认确定性实现，多核 reduce 按固定核编号顺序累加。
- 当 min >= max 或 min/max 包含 NaN/Inf 时，Device 侧计算产生 NaN 并传播到所有输出。
