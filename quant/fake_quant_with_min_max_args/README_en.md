# FakeQuantWithMinMaxArgs

## Supported Products

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT series</term>                       |    Yes     |
| <term>Atlas A3 series</term>     |    No     |
| <term>Atlas A2 series</term>     |    No     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    No     |
| <term>Atlas inference series</term>                              |    No     |
| <term>Atlas training series</term>                              |    No     |

## Function Description

- Operator function: Performs per-tensor fake quantization on the input `x`. The Nudge algorithm adjusts `min`/`max` to integer multiples of the quantization step, then performs quantize-dequantize.

- Formulas:

  **Nudge pre-calculation (host side):**

  - $qMin = narrow\_range ? 1 : 0$
  - $qMax = 2^{num\_bits} - 1$
  - $scale = (max - min) / (qMax - qMin)$
  - $scaleInv = (qMax - qMin) / (max - min)$ (must be computed by independent division, not $1/scale$, for precision)
  - $nudgedZeroPoint = round(qMin - min / scale)$, clipped to $[qMin, qMax]$ (round is round-half-away, consistent with TF Eigen `std::round`)
  - $nudgedMin = (qMin - nudgedZeroPoint) \times scale$
  - $nudgedMax = (qMax - nudgedZeroPoint) \times scale$
  - $quantZero = floor(-nudgedMin \times scaleInv + 0.5)$ (must be recomputed from nudgedMin, not reuse nudgedZeroPoint, for precision)

  **Forward computation (kernel side):**

  $$
  clamped = clamp(x, nudgedMin, nudgedMax)
  $$

  $$
  q = floor((clamped - nudgedMin) \times scaleInv + 0.5); \quad q\_offset = q - quantZero
  $$

  $$
  y = q\_offset \times scale
  $$

  - When the input `x` is NaN, NaN passes through to the output `y` (NaN passthrough).

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td><ul><li>The input Tensor of the operator, corresponding to x in the formula;</li><li>shape is consistent with the output y.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>min</td>
      <td>Optional attribute</td>
      <td><ul><li>The minimum value of the quantization range, corresponding to min in the formula;</li><li>must be finite (not NaN/Inf) and less than max;</li><li>default value is -6.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>max</td>
      <td>Optional attribute</td>
      <td><ul><li>The maximum value of the quantization range, corresponding to max in the formula;</li><li>must be finite (not NaN/Inf) and greater than min;</li><li>default value is 6.0.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_bits</td>
      <td>Optional attribute</td>
      <td><ul><li>The quantization bit width, corresponding to num_bits in the formula;</li><li>range is [2, 16];</li><li>default value is 8.</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>narrow_range</td>
      <td>Optional attribute</td>
      <td><ul><li>Whether to use the narrow quantization range;</li><li>when true qMin=1, when false qMin=0;</li><li>default value is false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td><ul><li>The fake-quantized output of the operator, corresponding to y in the formula;</li><li>shape is consistent with the input x.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody>
</table>

## Constraints

- The data types of input `x` and output `y` support only FLOAT32, and their shapes must be exactly identical.
- `min` and `max` must be finite (not NaN/Inf), and `min` must be less than `max`; `max-min` must not overflow to Inf in FLOAT32, and must not be so small that `scale` underflows to 0 or `scaleInv` overflows to Inf (an interval not representable in FLOAT32 is reported as an error).
- `num_bits` must be in [2, 16].

## Call Method

| Call Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| GE graph mode | [test_geir_fake_quant_with_min_max_args](examples/test_geir_fake_quant_with_min_max_args.cpp) | Calls the FakeQuantWithMinMaxArgs operator by composing a graph through the [operator IR definition](op_graph/fake_quant_with_min_max_args_proto.h) (per-tensor min/max/num_bits/narrow_range scalar attributes). |
