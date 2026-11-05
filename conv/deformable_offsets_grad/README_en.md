# DeformableOffsetsGrad

## Product Support

| Product | Supported |
| :-- | :--: |
| <term>Ascend 950PR and 950DT series products</term> | Yes |
| <term>Atlas A3 series products</term> | Yes |
| <term>Atlas A2 series products</term> | Yes |

## Description

- Operator function: `DeformableOffsets` collects and reorganizes feature samples for convolution based on `offsets` (the offsets of kernel sampling points), so that they can be used by the `Conv2d` operator. `DeformableOffsetsGrad` computes the gradient of this operation.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>Input</td>
      <td>Input gradient.</td>
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Input coordinates.</td>
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>offsets</td>
      <td>Input</td>
      <td>Offsets.</td>
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>grad_x</td>
      <td>Output</td>
      <td>Gradient of <code>x</code>.</td>
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>grad_offsets</td>
      <td>Output</td>
      <td>Gradient with respect to <code>input_offsets</code>.</td>
      <td>DT_FLOAT16, DT_FLOAT, DT_BF16</td>
      <td>NHWC</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Attribute</td>
      <td>Stride of the sliding window, specified as a list of four integers.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>Attribute</td>
      <td>Padding dimensions, specified as a list of four integers.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ksize</td>
      <td>Attribute</td>
      <td>Kernel size, specified as a list of two integers.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dilations</td>
      <td>Attribute</td>
      <td>Dilation factors for each dimension, specified as a list of four integers.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>Attribute</td>
      <td>Data format of input <code>x</code>.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>deformable_groups</td>
      <td>Attribute</td>
      <td>Number of groups along the C axis.</td>
      <td>INT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>modulated</td>
      <td>Attribute</td>
      <td>Optional bool that selects the DeformableConv2D version: <code>true</code> for v2 and <code>false</code> for v1. Only <code>true</code> is supported.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

None.

## Invocation

| Invocation Mode | Example | Description |
| :-- | :-- | :-- |
| Graph mode | [test_geir_deformable_offsets_grad](./examples/arch35/test_geir_deformable_offsets_grad.cpp) | Builds a graph with the [operator IR](./op_graph/deformable_offsets_grad_proto.h) to invoke `DeformableOffsetsGrad`. |
