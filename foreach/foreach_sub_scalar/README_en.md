# ForeachSubScalar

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

- Operator function: performs the subtraction between each tensor of the input tensor list and the tensor scalar.

- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = x_i - scalar (i=0,1,...n-1)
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
      <td>Represents the first input tensor list of the subtraction, corresponding to `x` in the formula. All tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scalar</td>
      <td>Input</td>
      <td>Represents the second input tensor of the subtraction, corresponding to `scalar` in the formula. The number of elements is 1.</td>
      <td>FLOAT32, FLOAT16, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Represents the output tensor list of the subtraction, corresponding to `y` in the formula. All tensors in this parameter have the same data type. The data type and data format are consistent with those of input `x`, and the shape size is equal to the shape size of input `x`.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term> and <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported for the data types of x and y.

## Constraints

- Non-contiguous input and output tensors are supported. The implementation automatically converts the tensors to contiguous tensors for computation and writes the results back to the output.
- The numbers of tensors in x and out are the same, and the shapes of the tensors at corresponding positions are exactly the same.
- The data types of all tensors in a single tensor list of x or out are consistent, and the data types of x and out are consistent. Both must be within the supported range declared in the parameter table. The data type of scalar and the data type of x satisfy the mapping declared in the parameter table, and the number of elements of scalar is 1.
- The number of dimensions of a single tensor does not exceed 8.
- The number of tensors in a single tensor list in x/out cannot exceed 256.
- When the numbers of x and out are 0 (empty lists), the API directly returns success and does not perform the computation.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface  | [test_aclnn_foreach_sub_scalar](examples/test_aclnn_foreach_sub_scalar.cpp) | Invokes the ForeachSubScalar operator through the [aclnnForeachSubScalar](docs/aclnnForeachSubScalar_en.md) interface. |
| aclnn interface  | [test_aclnn_foreach_sub_scalar_v2](examples/test_aclnn_foreach_sub_scalar_v2.cpp) | Invokes the ForeachSubScalar operator through the [aclnnForeachSubScalarV2](docs/aclnnForeachSubScalarV2_en.md) interface. |
| Graph mode | -  | Invokes the ForeachSubScalar operator by building a graph through the [operator IR](op_graph/foreach_sub_scalar_proto.h).         |
