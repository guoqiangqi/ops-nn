# FakeQuantWithMinMaxVarsGradient

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                       |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                              |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: Backward gradient operator of FakeQuantWithMinMaxVars, used for the backward propagation of quantization-aware training (QAT). It builds a 0/1 mask with the nudged `nudgedMin`/`nudgedMax` to perform multiplicative gating on the gradient (Straight-Through Estimator), and at the same time computes the sums of the out-of-range gradients of `min`/`max`.

- Formula:

  **Nudge precomputation (Device side, the same as forward FakeQuantWithMinMaxVars):**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale = (max - min) / (qMax - qMin)$
  - $nudgedZeroPoint = round(qMin - min / scale)$, clipped to $[qMin, qMax]$
  - $nudgedMin = (qMin - nudgedZeroPoint) \times scale$
  - $nudgedMax = (qMax - nudgedZeroPoint) \times scale$

  Note: The preceding Nudge intermediate values are computed on the Kernel Device side from the `min`/`max` tensor inputs, and only the `numBits` and `narrowRange` attributes are passed to the kernel.

  **Gradient computation (kernel side):**

  $$mask = \begin{cases} 1, & nudgedMin \le x \le nudgedMax \\ 0, & \text{otherwise} \end{cases}$$

  $$backprops\_wrt\_x = gradients \times mask$$

  $$backprops\_wrt\_min = \sum_{i: x_i < nudgedMin} gradients_i$$

  $$backprops\_wrt\_max = \sum_{i: x_i > nudgedMax} gradients_i$$

  - When `x` is NaN, `mask = 0` (the NaN comparison result is false). When `gradients` is NaN, NaN propagates naturally through multiplication (IEEE754: NaN × 0/1 = NaN).
  - After multiplication, sign-bit OR is performed on all elements (`vOut_u32 |= vG_u32 & 0x80000000`), which fixes the problem that the Ascend Mul may lose the -0 sign bit. For normal values and NaN, this operation is idempotent and has no side effects.
  - When `|min| + |max| < 1e-10` (degenerated): `backprops_wrt_x = gradients` (full pass-through), `backprops_wrt_min = 0`, and `backprops_wrt_max = 0`.

## Parameters

<table style="table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data type</th>
      <th>Data format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradients</td>
      <td>Input</td>
      <td><ul><li>Upstream gradient tensor, corresponding to gradients in the formula.</li><li>The shape is exactly the same as the input x.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td><ul><li>Forward input tensor, used to build the mask to determine whether x is in the quantization range.</li><li>The shape is exactly the same as gradients.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>Input</td>
      <td><ul><li>Minimum value of the quantization range (a scalar tensor).</li><li>The shape must be (1,).</li><li>It participates in the gradient update as a trainable variable.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>max</td>
      <td>Input</td>
      <td><ul><li>Maximum value of the quantization range (a scalar tensor).</li><li>The shape must be (1,).</li><li>It participates in the gradient update as a trainable variable.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_bits</td>
      <td>Optional attribute</td>
      <td><ul><li>Quantization bit width.</li><li>The value range is [2, 16].</li><li>The default value is 8.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrow_range</td>
      <td>Optional attribute</td>
      <td><ul><li>Whether to use the narrow quantization range.</li><li>qMin=1 when true, and qMin=0 when false.</li><li>The default value is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>backprops_wrt_x</td>
      <td>Output</td>
      <td><ul><li>Gradient of x, that is, gradients gated by the mask.</li><li>The shape is the same as the input x.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprops_wrt_min</td>
      <td>Output</td>
      <td><ul><li>Gradient of min, that is, the sum of gradients of the elements with x &lt; nudgedMin.</li><li>The shape is fixed to (1,).</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprops_wrt_max</td>
      <td>Output</td>
      <td><ul><li>Gradient of max, that is, the sum of gradients of the elements with x &gt; nudgedMax.</li><li>The shape is fixed to (1,).</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## Constraints

- The data types of the inputs `gradients` and `x` support only FLOAT32, and their shapes must be exactly the same (the same rank and the same size of each dimension).
- The data types of the inputs `min` and `max` are FLOAT32, and their shapes must be (1,).
- The value range of `num_bits` is [2, 16].
- When `|min| + |max| < 1e-10`, the degenerate path is used: `backprops_wrt_x` passes through `gradients` directly, and the outputs of `backprops_wrt_min` and `backprops_wrt_max` are 0.

## Invocation Description

| Invocation method | Sample code | Description |
| :--- | :--- | :--- |
| GE graph mode | - | Calls the FakeQuantWithMinMaxVarsGradient operator by constructing a graph in GE IR ([operator IR definition](op_graph/fake_quant_with_min_max_vars_gradient_proto.h)). min/max are scalar tensor inputs (trainable variables), and num_bits/narrow_range are attributes.|
