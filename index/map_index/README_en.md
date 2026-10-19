# MapIndex

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 training series products/Atlas A3 inference series products</term> | × |
| <term>Atlas A2 training series products/Atlas A2 inference series products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference series products</term> | × |
| <term>Atlas training series products</term> | × |

## Function

- Operator function: computes the mapping index according to the hierarchical index relationship of the input tensors; the output is a 0-dim scalar.
- Computing principle: computes the target index value from the hierarchical mapping among `x` (input index), `data_seq` (data sequence), and the optional `level_index` (level index).

## Parameters

<table style="table-layout: fixed; width: 1576px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 400px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>x</td>
    <td>Input</td>
    <td>Input index, a 1-dim Tensor.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>data_seq</td>
    <td>Input</td>
    <td>Data sequence, a 1-dim Tensor whose length must be an integer multiple of the x length.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>level_index</td>
    <td>Optional input</td>
    <td>Level index, a 1-dim Tensor whose length must equal data_seq_length / x_length.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>transpose</td>
    <td>Optional attribute</td>
    <td><ul><li>Reserved attribute; only false is supported.</li><li>Passing true is rejected.</li><li>The default value is false.</li></ul></td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>y</td>
    <td>Output</td>
    <td>Mapping index result, a 0-dim scalar Tensor.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
</tbody></table>

## Constraints

- The length of `x` must be within [1, 24000].
- The upper limit of `data_seq_length / x_length` is 256.
- Dynamic shapes are not supported for `x` and `data_seq` (unknown dim -1 / unknown rank -2 is rejected).
- When `level_index` has an unknown dim (-1) or unknown rank (-2), the length check is skipped.

## Invocation

<table><thead>
  <tr>
    <th>Invocation Mode</th>
    <th>Sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Graph mode invocation</td>
    <td><a href="./examples/test_geir_map_index.cpp">test_geir_map_index</a></td>
    <td>This operator supports only graph mode (GE) invocation; no two-stage aclnn API is provided.</td>
  </tr>
</tbody></table>
