# Softsign

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | √ |
| <term>Atlas inference products</term> | √ |
| <term>Atlas training products</term> | √ |

## Function

- Operator function: completes the Softsign activation function computation, computing the softsign value elementwise for each element of the input tensor.
- Formula:

  $$
  y = \frac{x}{1 + |x|}
  $$

  In the formula, $x$ is the input tensor, and $y$ is the output tensor. For finite inputs, the output value range is $(-1, 1)$; when the input absolute value is large enough that $1+|x|$ rounds to $|x|$ under the input data type, the output is exactly $\pm 1.0$; for $\pm\infty$ or NaN inputs, the output is NaN.

- Numerical properties: the formula is naturally numerically stable. The denominator $1 + |x| \geq 1$, there is no division-by-zero risk, and no epsilon protection is needed.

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
    <td>x</td>
    <td>Input</td>
    <td>The input x in the formula, a tensor of any shape (including 0-dimensional scalars). Non-contiguous input tensors are automatically converted to contiguous tensors by the framework before computation.</td>
    <td>FLOAT, FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>The output y in the formula, with a shape and dtype exactly matching input x. The value range is (-1, 1) for finite inputs; for finite inputs whose absolute value is large enough that 1+|x| rounds to |x| under the input data type, the output is exactly ±1.0; ±Inf or NaN inputs produce NaN.</td>
    <td>FLOAT, FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

- Data type limit: only FLOAT, FLOAT16, and BFLOAT16 are supported; DOUBLE is not supported.
- FP16/BF16 precision description: FP16 and BFLOAT16 types perform intermediate computation internally by casting the input to FP32 and casting the final result back to the original type; in addition, the denominator 1+|x| is computed in FP32, then rounded back to the original type precision and raised to FP32 again before the division, aligning with the TensorFlow semantics of computing the denominator at the original type precision.

## Invocation Description

| Invocation method | Invocation sample | Description |
| ---- | ---- | ---- |
| Graph-mode invocation | [test_geir_softsign](./examples/arch35/test_geir_softsign.cpp) | Calls the Softsign operator by building the graph through the [operator IR](./op_graph/softsign_proto.h). |
