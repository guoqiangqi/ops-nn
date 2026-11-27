# InplaceUpdate

## Product Support

| Product                                                     | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT series products</term>             |     √    |
| <term>Atlas A3 series products</term>   |    √     |
| <term>Atlas A2 series products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |     ×     |
| <term>Atlas inference series products</term>                               |     ×     |
| <term>Atlas training series products</term>                               |     ×     |

## Function Description

- Operator function: according to the row positions specified by indices, updates the corresponding rows of v into a copy of x, and returns the update result through the output y. The input x itself is not modified.

- Calculation formula:

$$
y = x.copy();\quad y[\text{indices}[i], ...] = v[i, ...]
$$

## Parameter Description

<table style="table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>Input tensor, i.e. the x in the formula. It is the data source of the row update, its content is not modified, and it supports 1D~8D.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>A one-dimensional int32 vector specifying the indices to be updated.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v</td>
      <td>Input</td>
      <td>Update value tensor, with the same dtype as x. The size of dimension 0 equals the length of indices.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output tensor, i.e. the y in the formula. It is the new tensor produced by updating the rows of a copy of x specified by indices with v. Its shape is the same as x and its dtype is the same as x.</td>
      <td>FLOAT16, FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Only the ND format is supported for inputs and outputs.

- The dtypes of x and v must be the same (FLOAT16 or FLOAT), and the dtype of indices must be INT32.

- The dimension range of x and v is 1D~8D, and inputs beyond this range are rejected by validation; indices must be a one-dimensional tensor; v.shape[0] must equal the length of indices, and x.shape[1:] must equal v.shape[1:].

- The value range of indices elements is [0, x.shape[0]). Out-of-range elements (negative values or values greater than or equal to x.shape[0]) are silently skipped without raising an error.

- When indices contain duplicate values, the update result of the duplicated rows is non-deterministic.

- The value ranges of x.shape[0] and indices.shape[0] are [0, 2147483647] (the int32 range), and the total number of tail-dim elements of x must be within the int64 range; values beyond these ranges are rejected by validation.

- Empty tensor cases: when x.shape[0] is 0, the output y is an empty tensor with the same shape as x; when any tail dim of x is 0, the output is an empty tensor.

- When indices is empty (length of indices is 0), no update occurs on the operator side and y is identical to x; however, when x is non-empty (x.shape[0] > 0), an empty indices is rejected with an error during graph construction and execution (subject to the graph fusion optimization path of the CANN distribution); when x.shape[0] is 0, the zero-element path can be executed normally.

- When the input shape contains -1 (an unknown dimension) or [-2] (an unknown rank), the output y inherits the shape of x; at execution time, tiling validation is performed with the concrete non-negative dimensions.

- When the above constraints are not satisfied, the operator fails validation and exits with an error during graph construction or execution. Common error codes returned include: E80001 (a mandatory parameter is missing or invalid), E80012 (input dimension count or similar constraint validation failed), EZ0011 (input dimension form validation failed), EZ0026 (dimension product or element count overflow validation failed), EZ0027 (dimension value out of range validation failed), and EZ9999 (other tiling validation failures such as unsupported dtypes or mismatched dimensions between tensors).

## Invocation

<table><thead>
  <tr>
    <th>Invocation Mode</th>
    <th>Sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Graph mode</td>
    <td><a href="./examples/test_geir_inplace_update.cpp">test_geir_inplace_update</a></td>
    <td>Invoke the InplaceUpdate operator by building a graph through the <a href="./op_graph/inplace_update_proto.h">operator IR</a>.</td>
  </tr>
</tbody>
</table>
