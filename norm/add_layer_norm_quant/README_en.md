# AddLayerNormQuant

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |
| <term>Kirin X90 processor series products</term> | √ |
| <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: The LayerNorm operator is a normalization operation commonly used in large models. The AddLayerNormQuant operator fuses the Add operator before LayerNorm and the LayerNorm normalization output into one or two downstream quantization operators, reducing data move-in and move-out operations. The quantization operators downstream of LayerNorm can be the Quantize, AscendQuantV2, or DynamicQuant operator, and the specific quantization operator type is determined by the attr input parameters divMode and quantMode. When there are 2 quantization operators downstream, the operator types, input/output dtype combinations, and optional input combinations of the 2 quantization operators must be completely identical.
- Formula*:

  $$
  x = x1 + x2 + bias
  $$

  $$
  y = {{x-E(x)}\over\sqrt {Var(x)+epsilon}} * gamma + beta
  $$

  - When quantMode is "static", the outputs outScales1 and outScales2 have no practical meaning. Depending on the divMode input, the fused quantization operator may be Quantize or AscendQuantV2:
    - When divMode is true, the fused quantization operator is Quantize, and the formula is as follows:

      $$
      y1 = round(y / scales1 + zeroPoints1)
      $$

      $$
      y2 = round(y / scales2 + zeroPoints2), \quad \text{if and only if scales2 exists}
      $$

    - On Ascend 950PR&950DT series products, when divMode is false, the fused quantization operator is AscendQuantV2, and the formula is as follows:

      $$
      y1 = round(y * scales1 + zeroPoints1)
      $$

      $$
      y2 = round(y * scales2 + zeroPoints2), \quad \text{if and only if scales2 exists}
      $$

  - When quantMode is "dynamic", the inputs zeroPoints1 and zeroPoints2 have no practical meaning. The fused quantization operator is DynamicQuant, and divMode is invalid in this case:
    - If neither scales1 nor scales2 has an input, the y2 and scale2 outputs have no practical meaning and can be ignored. The formula is as follows:

      $$
      outScales1 = row\_max(abs(y))/127
      $$

      $$
      y1 = round(y / outScales1)
      $$

    - If only scales1 is input, the y2 and scale2 outputs have no practical meaning and can be ignored. The formula is as follows:

      $$
      tmp1 = y * scales1
      $$

      $$
      outScales1 = row\_max(abs(tmp1))/127
      $$

      $$
      y1 = round(tmp1 / outScales1)
      $$

    - If both scales1 and scales2 exist, the y2 and scale2 outputs are valid. The formula is as follows:

      $$
      tmp1 = y * scales1, \quad tmp2 = y * scales2
      $$

      $$
      outScales1 = row\_max(abs(tmp1))/127, \quad outScales2 = row\_max(abs(tmp2))/127
      $$

      $$
      y1 = round(tmp1 / outScales1),\quad y2 = round(tmp2 / outScales2)
      $$

    row\_max denotes the maximum value of each row.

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
      <td>Input of the addition in AddLayerNorm, corresponding to `x1` in the formula.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Input of the addition in AddLayerNorm, corresponding to `x2` in the formula.</td>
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
      <td>Input of the addition in AddLayerNormQuant, corresponding to `bias` in the formula.</td>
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
      <td><ul><li>Determines whether the operator fuses a static or dynamic quantization operator, corresponding to `quantMode` in the formula. The value can be "static" or "dynamic".</li><li>Default value: "dynamic".</li></ul></td>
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
      <td><ul><li>Specifies whether the static quantization method for processing scale is multiplication or division, corresponding to `divMode` in the formula.</li><li>Default value: true.</li></ul></td>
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
      <td>out_scales1</td>
      <td>Output</td>
      <td>Dynamic quantization scaling result computed with scales1, corresponding to `outScales1` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_scales2</td>
      <td>Output</td>
      <td>Dynamic quantization scaling result computed with scales2, corresponding to `outScales2` in the formula.</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

On Atlas A2 series products, GE shape inference and tiling require both zero points to be omitted in dynamic mode. Passing scales2 in dynamic mode also requires scales1. Static mode requires scales1.

The following interface and resource constraints apply to <term>Ascend 950PR&950DT series products</term>.

- `quantMode` supports only `static` and `dynamic`. The shapes of `x1`, `x2`, valid `y1` and `x` must be the same; `gamma` and `beta` must share the same shape; when `bias` is present, its shape must match either `x1` or `gamma`.
- **ACLNN interface**: The shape of `gamma` must be consistent with certain trailing dimensions of `x1`. Dynamic quantization requires `x1` to be at least 2-D and `gamma` to be 1-D; the shape of the valid `outScales1` is `x1` with the last dimension removed; in two-path dynamic quantization, `outScales2` shares the same shape as `outScales1`. When the quantization scale and offset inputs of this interface are present, their shapes must match `gamma`.
- **Optional input combinations of the ACLNN interface**: Dynamic quantization does not accept `zeroPoints1` or `zeroPoints2`; `scales1` and `scales2` may both be omitted, only `scales1` provided, or both provided. Static quantization must provide `scales1`; for a single path, `zeroPoints1` may be provided or omitted; for dual paths, both offsets must be provided or omitted together. See [aclnnAddLayerNormQuant](docs/aclnnAddLayerNormQuant_en.md) for the complete constraints of each parameter.
- **GE graph mode and Kernel interfaces**: Input and output shapes must conform to the [parameter description](#parameter-description) and the corresponding tiling validation; the 1-D `gamma` requirement of ACLNN dynamic quantization above must not be applied directly to other interfaces. Dynamic shapes marked with `-1` are supported for partially unknown dimensions within 1-8 dimensions, and the shapes of `y1` and `x` always follow `x1`. Unknown-rank (`-2`) propagation depends on the mode and path: when `quantMode` is "dynamic" and `x1` or `gamma` has unknown rank, only `outScale1` outputs unknown rank; in the two-path case (with `scales2` provided) `outScale2` then becomes unknown rank, but `y2` always follows `x1` (even when `x1` is known and only `gamma` is unknown); in the single-path case `y2`/`outScale2` are fixed to [1] (placeholders); when `quantMode` is "static", `outScale1`/`outScale2` are always [1], with two-path `y2` following `x1` and single-path `y2` fixed to [1]. Concrete shapes at execution time must still satisfy the [parameter description](#parameter-description) and tiling validation constraints. Data types must be used according to the same-position tuples configured for the target products in the [operator registration](op_host/add_layer_norm_quant_def.cpp); the data type lists of parameters must not be independently Cartesian-multiplied; the quantization mode must also satisfy the input combination constraints of the corresponding tiling.
- **Input scale and resource boundary**: The total number of elements of a single input tensor should not exceed the INT32 index domain limit (2^31-1, i.e. 2147483647); this limit is a specification design constraint and its boundary behavior is not independently tested or promised. Execution failures caused by an insufficient device memory budget are resource boundaries and are not counted as operator numerical defects; oversized validation should be performed at executable scales.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation  | - | Invokes the AddLayerNormQuant operator through the [aclnnAddLayerNormQuant](docs/aclnnAddLayerNormQuant_en.md) interface. |
| Graph-mode invocation | [test_geir_add_layer_norm_quant](examples/test_geir_add_layer_norm_quant.cpp)  | Invokes the AddLayerNormQuant operator through graph construction with the [operator IR](op_graph/add_layer_norm_quant_proto.h).         |
| aclnn invocation | [test\_aclnn\_add\_layer\_norm\_quant](./examples/test_aclnn_add_layer_norm_quant.cpp) | Invokes the add_layer_norm_quant operator through the [aclnnAddLayerNormQuant](./docs/aclnnAddLayerNormQuant_en.md) APIs |
