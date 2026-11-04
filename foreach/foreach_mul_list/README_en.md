# ForeachMulList

## Product Support

| Product | Supported |
|:-------------------------|:----------:|
| <term>Ascend 950PR&950DT series products</term> | √ |
| <term>Atlas A3 series products</term> | √ |
| <term>Atlas A2 series products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference series products</term> | × |
| <term>Atlas training series products</term> | × |
| <term>Kirin X90 processor series products</term> | √ |
| <term>Kirin 9030 processor series products</term> | √ |

## Function Description

- Operator function: performs element-wise multiplication on two input tensor lists.

- Computation formula:

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = x1_i*{x2_i} (i=0,1,...n-1)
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
      <td>First input tensor list of the multiplication, corresponding to `x1` in the formula. All tensors in this parameter share the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16, INT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>Input</td>
      <td>Second input tensor list of the multiplication, corresponding to `x2` in the formula. Its data type, data format, and shape are consistent with those of input `x1`. All tensors in this parameter share the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16, INT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor list of the multiplication, corresponding to `y` in the formula. Its data type and data format are consistent with those of input `x1`, and its shape is consistent with the shape of the tensor at the corresponding position in input `x1`. All tensors in this parameter share the same data type.</td>
      <td>FLOAT32, FLOAT16, INT32, BFLOAT16, INT16, INT8, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: BFLOAT16, INT16, INT8, and UINT8 are not supported.

## Constraints

- Non-contiguous output tensors are not supported.
- The three lists x1, x2, and y must have the same number of tensors, and the length n of a single list satisfies 1≤n≤256.
- When overflow occurs in the multiplication of integer types such as INT32, INT16, INT8, and UINT8, the result wraps around following C semantics without reporting an error.
- Inputs of FLOAT16 and BFLOAT16 types are first promoted to FLOAT32 for the multiplication, and the result is then rounded back to the original type.

## Invocation

| Invocation Method | Sample Code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_foreach_mul_list](examples/test_aclnn_foreach_mul_list.cpp) | Invoke the ForeachMulList operator via the [aclnnForeachMulList](docs/aclnnForeachMulList.md) interface. |
| GE graph mode | [foreach_mul_list_proto.h](op_graph/foreach_mul_list_proto.h) | Invoke the ForeachMulList operator via GE graph mode. |
