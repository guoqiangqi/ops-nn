# ForeachCosh

English | [简体中文](./README.md)

## Applicable Products

|Product|Support|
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

- Operator function: Performs the hyperbolic cosine operation element-wise.
- Formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = \cosh(x_i) (i=0,1,...n-1)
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
      <td>Input tensor list for the hyperbolic cosine operation, corresponding to `x` in the formula. All tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor list of the hyperbolic cosine operation, corresponding to `y` in the formula. Its data type and data format are consistent with the data type and data format of the input parameter `x`. The number of list members of `x` and `y` must be equal, and the shape of each member must be exactly the same as the shape of the corresponding member of the input parameter `x`. All tensors in this parameter have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

- Non-contiguous output tensors are supported. The implementation first converts the output to a contiguous tensor, performs the computation, and then writes the result back to the original output tensor of the caller.
- Dimensions: each tensor in `x` and `y` supports 0 to 8 dimensions. If the number of dimensions exceeds 8, the Tiling phase returns a failure.
- Data formats: ND, NCHW, NHWC, HWCN, NDHWC, and NCDHW are supported. Private formats are not supported.
- A TensorList contains at most 256 members.
- An empty TensorList with 0 members is treated as a no-op: the API returns success and does not write the output.

## Invocation Description

|Invocation method|Sample code|Description|
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_cosh](examples/test_aclnn_foreach_cosh.cpp) |Invokes the ForeachCosh operator through the [aclnnForeachCosh](docs/aclnnForeachCosh_en.md) interface.|
| GE graph mode| -  |Invokes the ForeachCosh operator through graph construction with the [operator IR](op_graph/foreach_cosh_proto.h).|
