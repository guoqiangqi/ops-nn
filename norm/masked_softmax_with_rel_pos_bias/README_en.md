# MaskedSoftmaxWithRelPosBias

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    ×     |
| <term>Kirin X90 processor series products</term> | √ |
| <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: Replaces the part that uses window attention to compute softmax in swinTransformer.
- Formula:

  $$
  out=\operatorname{softmax}(scaleValue*x+attenMaskOptional+relativePosBias)
  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 312px">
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
      <td>x</td>
      <td>Input</td>
      <td>Corresponds to x in the formula. The shapes 4D (B*W, N, S1, S2) and 5D (B, W, N, S1, S2) are supported.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>Optional input</td>
      <td>Corresponds to attenMaskOptional in the formula. It is a null pointer when not needed. The shapes 3D (W, S1, S2), 4D (W, 1, S1, S2), and 5D (1, W, 1, S1, S2) are supported.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>relativePosBias</td>
      <td>Input</td>
      <td>Corresponds to relativePosBias in the formula. The shapes 3D (N, S1, S2), 4D (1, N, S1, S2), and 5D (1, 1, N, S1, S2) are supported.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scaleValue</td>
      <td>Optional attribute</td>
      <td>Corresponds to scaleValue in the formula.</td>
      <td>DOUBLE</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>innerPrecisionMode</td>
      <td>Optional attribute</td>
      <td>Precision mode parameter.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Corresponds to out in the formula. The shapes 4D (B*W, N, S1, S2) and 5D (B, W, N, S1, S2) are supported.</td>
      <td>FLOAT, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Atlas inference products</term>: BFLOAT16 is not supported, and the scenario where S2 of the input is not aligned to 32 bytes is not supported.
- <term>Kirin X90 processor series products</term> and <term>Kirin 9030 processor series products</term>: The data types of all inputs and outputs do not support BFLOAT16.

## Constraints

> In the parameter table, `attenMaskOptional`, `relativePosBias`, `scaleValue`, and `innerPrecisionMode` are ACLNN C-header parameter names; the corresponding IR/OpDef names are `atten_mask`, `relative_pos_bias`, `scale_value`, and `inner_precision_mode`.

- x supports only FLOAT, FLOAT16, and BFLOAT16; the dtype of attenMaskOptional (when not null), relativePosBias, and out must be the same as that of x.
- scaleValue must be finite (a float32-representable finite value); NaN/±Inf are rejected. innerPrecisionMode supports only 0.
- For 4D x (B*W, N, S1, S2) with attenMaskOptional, the W axis of the mask divides the D=B*W axis (D%W==0); this defines the merged-axis decomposition rule when B>1.
- Empty tensors are not supported; callers must not rely on their behavior. If the output tensor has 0 elements, the ACLNN framework short-circuits before tiling and returns success without launching the kernel, and does not validate that the output shape/element count matches x. If attenMaskOptional or relativePosBias has 0 elements while the output is non-empty, the host tiling zero-dimension check returns ACLNN_ERR_INNER_TILING_ERROR(561002).
- The device UB must be able to hold the lower bound given by "minComputeSize" in the operator document.
- Dynamic Shape/Rank: the OpDef enables DynamicShapeSupportFlag/DynamicRankSupportFlag, but the public document does not promise specific semantics for -1/-2 descriptors; unknown dimensions are handled by tiling with the actual runtime shape and rejected when they cannot be determined.
- Error codes: the ACLNN entry returns ACLNN_ERR_PARAM_INVALID(161002) for invalid dtype/format/shape, ACLNN_ERR_INNER_TILING_ERROR(561002) for tiling/UB range violations, and ACLNN_ERR_PARAM_NULLPTR(161001) for null required pointers; the Kernel/GEIR entries follow the framework attribute-validation errors and have no separate error-code contract.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface  | [test_aclnn_masked_softmax_with_rel_pos_bias](examples/test_aclnn_masked_softmax_with_rel_pos_bias.cpp) | Calls the MaskedSoftmaxWithRelPosBias operator through the [aclnnMaskedSoftmaxWithRelPosBias](docs/aclnnMaskedSoftmaxWithRelPosBias_en.md) interface. |
| Graph mode | [test_geir_masked_softmax_with_rel_pos_bias](examples/test_geir_masked_softmax_with_rel_pos_bias.cpp)  | Calls the MaskedSoftmaxWithRelPosBias operator by building a graph through [operator IR](op_graph/masked_softmax_with_rel_pos_bias_proto.h).         |
