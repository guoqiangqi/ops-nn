# AddLayerNormQuantV2

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Description: The LayerNorm operator is a normalization operation commonly used in large models. The AddLayerNormQuantV2 operator fuses the Add operator before LayerNorm and the LayerNorm normalization output feeding 1 or 2 downstream quantization operators, reducing data move-in and move-out operations. The quantization operators downstream of LayerNorm can be the Quantize, AscendQuantV2, or DynamicQuant operator, and the specific quantization operator type is determined by the attr parameters divMode and quantMode. When there are 2 downstream quantization operators, the operator types, the input/output dtype combinations, and the optional input combinations of the 2 quantization operators must be exactly the same. Currently, only the case with 1 downstream AscendQuantV2 quantization operator is supported.
- Formula:

  $$
  x = x1 + x2 + biasOptional
  $$

  $$
  y = {{x-E(x)}\over\sqrt {Var(x)+epsilon}} * gamma + beta
  $$

  - When quantMode is "static", the outputs outScales1Out and outScales2Out have no practical meaning. Depending on the input of divMode, the fused quantization operator is Quantize or AscendQuantV2:

    - When divMode is true, the fused quantization operator is Quantize, and the formula is as follows:

      $$
      y1Out = round(y / scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y / scales2Optional + zeroPoints2Optional), \quad \text{if and only if scales2Optional exists}
      $$

    - When divMode is false, the fused quantization operator is AscendQuantV2, and the formula is as follows:

      $$
      y1Out = round(y * scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y * scales2Optional + zeroPoints2Optional), \quad \text{if and only if scales2Optional exists}
      $$

  - When quantMode is "dynamic", the inputs zeroPoints1Optional and zeroPoints2Optional have no practical meaning. The fused quantization operator is DynamicQuant, and divMode is invalid in this case:

    - If neither scales1Optional nor scales2Optional has an input, the outputs y2Out and scale2Out have no practical meaning and can be ignored. The formula is as follows:

      $$
      outScales1Out = row\_max(abs(y))/127
      $$

      $$
      y1Out = round(y / outScales1Out)
      $$

    - If only scales1Optional has an input, the outputs y2Out and scale2Out have no practical meaning and can be ignored. The formula is as follows:

      $$
      tmp1 = y * scales1Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out)
      $$

    - If both scales1Optional and scales2Optional exist, the outputs y2Out and scale2Out are valid. The formula is as follows:

      $$
      tmp1 = y * scales1Optional, \quad tmp2 = y * scales2Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127, \quad outScales2Out = row\_max(abs(tmp2))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out),\quad y2Out = round(tmp2 / outScales2Out)
      $$

      where row\_max represents computing the maximum value of each row.

## Parameters

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>x1</td>
      <td>Input</td>
      <td>Input of the addition computation in AddLayerNorm, corresponding to `x1` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input of the addition computation in AddLayerNorm, corresponding to `x2` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>Input</td>
      <td>gamma parameter in layer normalization, corresponding to `gamma` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>Input</td>
      <td>beta parameter in layer normalization, corresponding to `beta` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>Optional input</td>
      <td>Input of the addition computation in AddLayerNormQuantV2, corresponding to `bias` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scales1</td>
      <td>Optional input</td>
      <td>scale/smooth input of the first fused quantization operator, corresponding to `scales1` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scales2</td>
      <td>Optional input</td>
      <td>scale/smooth input of the second fused quantization operator, corresponding to `scales2` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>zero_points1</td>
      <td>Optional input</td>
      <td>zeroPoints input of the first fused quantization operator, corresponding to `zeroPoints1` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>zero_points2</td>
      <td>Optional input</td>
      <td>zeroPoints input of the second fused quantization operator, corresponding to `zeroPoints2` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>quant_mode</td>
      <td>Optional attribute</td>
      <td><ul><li>Determines whether the fused operator fuses a static or dynamic quantization operator, corresponding to `quantMode` in the formula. The value can be "static" or "dynamic".</li><li>Default value: "dynamic".</li></ul></td>
      <td>String</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>Optional attribute</td>
      <td><ul><li>Value added to the denominator to ensure numerical stability and prevent division-by-zero errors, corresponding to `epsilon` in the formula.</li><li>Default value: 1e-5.</li></ul></td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>additional_output</td>
      <td>Optional attribute</td>
      <td><ul><li>Specifies whether to enable the output of x=x1+x2+bias.</li><li>Default value: false.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>div_mode</td>
      <td>Optional attribute</td>
      <td><ul><li>Specifies whether the static quantization processes scale by multiplication or division, corresponding to `divMode` in the formula.</li><li>Default value: true.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1</td>
      <td>Output</td>
      <td>Quantization output tensor, corresponding to `y1` in the formula.</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y2</td>
      <td>Output</td>
      <td>Quantization output tensor, corresponding to `y2` in the formula.</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Output</td>
      <td>Sum of x1 and x2, corresponding to `x` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>layernormRes</td>
      <td>Output</td>
      <td>Result output of layernorm, corresponding to `y` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_scales1</td>
      <td>Output</td>
      <td>Dynamic quantization scaling result computed through scales1, corresponding to `outScales1` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_scales2</td>
      <td>Output</td>
      <td>Dynamic quantization scaling result computed through scales2, corresponding to `outScales2` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>: BFLOAT16 is not supported.

## Constraints

None

## Invocation Description

| Invocation method | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_add_layer_norm_quant_v2](examples/test_aclnn_add_layer_norm_quant_v2.cpp) | Invoke the AddLayerNormQuantV2 operator through the [aclnnAddLayerNormQuantV2](docs/aclnnAddLayerNormQuantV2_en.md) API. |
