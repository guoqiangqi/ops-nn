# ForeachRoundOffNumber

## Applicable Products

|Product             |  Supported  |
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

- Description: Performs a rounding operation with a specified precision on each tensor in the input tensor list. The rounding mode can be specified through roundMode.
- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = round(x_i, roundMode) (i=0,1,...n-1)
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
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>Input</td>
      <td>Denotes the input tensor list for the rounding operation, corresponding to `x` in the formula. All tensors in this parameter must have the same data type.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, INT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>roundMode</td>
      <td>Input</td>
      <td>Denotes the input tensor for the rounding computation, corresponding to `roundMode` in the formula. The number of elements is 1. The values of roundMode and the corresponding rounding strategies are as follows: when roundMode=0, no rounding operation is performed on the input; when roundMode=1, the input is rounded half to even; when roundMode=2, the input is rounded toward negative infinity; when roundMode=3, the input is rounded toward positive infinity; when roundMode=4, the input is rounded half up; when roundMode=5, the input is rounded toward zero; when roundMode=6, the input is rounded to nearest odd; when roundMode=7, the fractional part of the input is taken; for other values of roundMode, no rounding operation is performed on the input.</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Represents the output tensor list for the rounding operation, corresponding to `y` in the formula. All tensors in this parameter have the same data type. The data type and data format are the same as those of input `x`, and the shape size is equal to the shape size of input `x`.</td>
      <td>FLOAT, FLOAT16, BFLOAT16, INT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term> and <term>Kirin 9030 processor series products</term>: BFLOAT16 and INT16 are not supported.

## Constraints

- Non-contiguous input tensors are automatically converted to contiguous tensors by the framework before computation.
- Non-contiguous output tensors are automatically converted to contiguous tensors by the framework before computation.
- The tensor list length of x and out cannot exceed 256.

## Invocation

| Invocation Mode | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_round_off_number](examples/test_aclnn_foreach_round_off_number.cpp) | Calls the ForeachRoundOffNumber operator through the [aclnnForeachRoundOffNumber](docs/aclnnForeachRoundOffNumber.md) API. |
| aclnn API  | [test_aclnn_foreach_round_off_number_v2](examples/test_aclnn_foreach_round_off_number_v2.cpp) | Calls the ForeachRoundOffNumberV2 operator through the [aclnnForeachRoundOffNumberV2](docs/aclnnForeachRoundOffNumberV2.md) API. |
| Graph mode | - | Calls the ForeachRoundOffNumber operator by building a graph with the [operator IR](op_graph/foreach_round_off_number_proto.h).         |
