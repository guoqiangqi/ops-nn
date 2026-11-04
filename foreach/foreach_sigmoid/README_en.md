# ForeachSigmoid

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Kirin X90 processor series products</term> | √ |
|  <term>Kirin 9030 processor series products</term> | √ |

## Function

- Operator function: Performs the Sigmoid function operation on each tensor in the input tensor list.

- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = \frac{1}{1+e^{-x_i}} (i=0,1,...n-1)
  $$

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
      <td>x</td>
      <td>Input</td>
      <td>Input tensor list for the Sigmoid function operation, corresponding to `x` in the formula. The data types of all tensors in this parameter are consistent.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor list for the Sigmoid function operation, corresponding to `y` in the formula. The data types of all tensors in this parameter are consistent. The data type and data format are the same as those of the input parameter `x`, and the shape size is equal to the shape size of the input parameter `x`.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term> and <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

- Non-contiguous input and output tensors are supported. The implementation automatically converts the tensors to contiguous tensors for computation and writes the results back to the output.
- The numbers of tensors in x and out are the same, and the shapes of the tensors at corresponding positions are exactly the same.
- The data types of all tensors in a single tensor list of x or out are consistent, and the data types of x and out are consistent. Both must be within the supported range declared in the parameter table.
- The number of dimensions of a single tensor does not exceed 8.
- The number of tensors in a single tensor list in x/out cannot exceed 256.
- When the numbers of x and out are 0 (empty lists), the API directly returns success and does not perform the computation.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_sigmoid](examples/test_aclnn_foreach_sigmoid.cpp) | Invoke the ForeachSigmoid operator through the [aclnnForeachSigmoid](docs/aclnnForeachSigmoid_en.md) API. |
| Graph mode | -  | Invoke the ForeachSigmoid operator by building a graph through the [operator IR](op_graph/foreach_sigmoid_proto.h).         |
