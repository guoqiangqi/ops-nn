# DequantBias

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |
| <term>Kirin X90 processor series products</term> | √ |
| <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: performs the dequantization operation on input x, converting the input int32 data into FLOAT16/BFLOAT16 output.
- Formula:

  $$
  y = A \times \text{weight\_scale} \times \text{activate\_scale}
  $$
  $$
    y = (A + \text{bias}) \times \text{weight\_scale} \times \text{activate\_scale}

  $$
  $$
    y = A \times \text{weight\_scale} \times \text{activate\_scale} + \text{bias}

  $$

## Parameters

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 310px">
  <col style="width: 212px">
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
      <td>The input A in the formula.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weightScale</td>
      <td>Input</td>
      <td>The input weight_scale in the formula.</td>
      <td>BFLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>activateScaleOptional</td>
      <td>Input</td>
      <td>The input activate_scale in the formula.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
     <tr>
      <td>biasOptional</td>
      <td>Input</td>
      <td>The input bias in the formula.</td>
      <td>BFLOAT16, FLOAT16, FLOAT, INT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputDtype</td>
      <td>Attribute</td>
      <td><ul><li>The data type of output out.</li><li>The value is [1,27].</li></ul></td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>The output y in the formula.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- Kirin X90/Kirin 9030 processor series products: BFLOAT16 is not supported.

## Constraints

The N and M of the shapes of input and output parameters must be positive integers, and the value of M must be less than or equal to 25000.

## Invocation Description

| Invocation method | Invocation sample | Description |
| --- | --- | --- |
| aclnn invocation | [test_aclnn_dequant_bias](./examples/test_aclnn_dequant_bias.cpp) | Calls the DequantBias operator through the [aclnnDequantBias](./docs/aclnnDequantBias_en.md) API. |
| Graph-mode invocation | - | Calls the DequantBias operator by building the graph through the [operator IR](./op_graph/dequant_bias_proto.h). |
