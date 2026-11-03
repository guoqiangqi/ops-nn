# ForeachLerpList

## Applicable Products

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Kirin X90 processors</term> | √ |
|  <term>Kirin 9030 processors</term> | √ |

## Function

- Description: Performs interpolation calculation on elements at corresponding positions of two tensor lists, where the tensor list weight is the interpolation coefficient.
- Formula:

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  weight = [{weight_0}, {weight_1}, ... {weight_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = x1_i + {\rm weight}_i × (x2_i - x1_i) (i=0,1,...n-1)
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
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>Input</td>
      <td>Indicates the first input tensor list for linear interpolation calculation, corresponding to <code>x1</code> in the formula. Empty tensors are supported. All tensors in this parameter must have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Indicates the second input tensor list for linear interpolation calculation, corresponding to <code>x2</code> in the formula. Empty tensors are supported. The data type, data format, and shape are consistent with those of input parameter <code>x1</code>. All tensors in this parameter must have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>weight</td>
      <td>Input</td>
      <td>Indicates the interpolation coefficient tensor list for linear interpolation calculation, corresponding to <code>weight</code> in the formula. Empty tensors are supported. The data type, data format, and shape are consistent with those of input parameter <code>x1</code>. All tensors in this parameter must have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Indicates the output tensor list for linear interpolation calculation, corresponding to <code>y</code> in the formula. Empty tensors are supported. The data type and data format are consistent with those of input parameter <code>x1</code>, the shape is the same as that of input parameter <code>x1</code>, and the storage shape size is not smaller than the storage shape size of input parameter <code>x1</code>. All tensors in this parameter must have the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processors</term> and <term>Kirin 9030 processors</term>: BFLOAT16 is not supported.

## Constraints

- Non-contiguous tensors: Only the aclnn API supports non-contiguous inputs and outputs. The API first converts non-contiguous tensors into contiguous tensors for computation, and writes the results back to the original output views through ViewCopy. Graph mode (IR) and direct kernel invocation do not support non-contiguous tensors.
- The dimensions of x1, x2, weight, and y range from 0 to 8.
- The shape of out must be the same as that of x1, and the storage shape size of out must be greater than or equal to that of x1.
- The maximum length of the TensorList is 256.

## Usage

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_foreach_lerp_list](examples/test_aclnn_foreach_lerp_list.cpp) | Invoke the ForeachLerpList operator through the [aclnnForeachLerpList](docs/aclnnForeachLerpList_en.md) API. |
| Graph mode | -  | Invoke the ForeachLerpList operator by building a graph through the [operator IR](op_graph/foreach_lerp_list_proto.h).         |
