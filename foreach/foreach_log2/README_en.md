# ForeachLog2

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

- Operator function: performs a logarithm to base 2 operation on each element in the tensor list.
- Computation formula:

  $$
  x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  {\rm y}_i = {\rm log}_2(x_i) (i=0,1,...n-1)
  $$

- Input value range and special-value semantics: the input should be a positive number. For a floating-point input element `x`:
  - `x = 0`: outputs negative infinity (-inf).
  - `x < 0`: outputs NaN.
  - `x = +inf`: outputs positive infinity (+inf).
  - `x = -inf`: outputs NaN.
  - `x = NaN`: outputs NaN (passed through).
  - `x > 0` (a normal positive number): outputs log2(x).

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
      <td>x</td>
      <td>Input</td>
      <td>Input tensor list on which the element-wise logarithm to base 2 operation is performed, corresponding to `x` in the formula. All tensors in this parameter share the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor list of the element-wise logarithm to base 2 operation, corresponding to `y` in the formula. Its data type and data format are consistent with those of input `x`, and its shape size equals that of input `x`. All tensors in this parameter share the same data type.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

- <term>Kirin X90 processor series products</term>, <term>Kirin 9030 processor series products</term>: BFLOAT16 is not supported.

## Constraints

- Non-contiguous output tensors are not supported.
- x and out have the same number of tensors, and the tensors at corresponding positions have exactly identical shapes.
- All tensors in a single tensor list of x or out share the same data type, and x and out share the same data type, both of which must be within the supported range declared in the parameter table.
- The dimensionality of a single tensor does not exceed 8.
- The number of tensors in a single tensor list of x/y cannot exceed 256.
- When the number of x and out is 0 (empty list), it returns success directly without performing any computation.

## Invocation

| Invocation Method | Sample Code | Description |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API | [test_aclnn_foreach_log2](examples/test_aclnn_foreach_log2.cpp) | Invoke the ForeachLog2 operator via the [aclnnForeachLog2](docs/aclnnForeachLog2.md) interface. |
| GE graph mode | - | Invoke the ForeachLog2 operator by constructing a graph with the [operator IR](op_graph/foreach_log2_proto.h). |
