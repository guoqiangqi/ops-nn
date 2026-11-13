# TensorScatterSub

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                     |     √    |
| <term>Atlas A3 products</term>    |    √     |
| <term>Atlas A2 products</term>    |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    √     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                               |    ×     |

> Note: Ascend 950PR/950DT is directly supported by the kernel in this directory. Atlas A2/A3 products (including 200I/500 A2 inference products) are supported through the graph-mode fusion rule (TensorScatterSubFusionPass, fused into TensorMove + ScatterNdSub), without an independent kernel.

The supported dtypes differ across products:

- <term>Ascend 950PR&950DT products</term>: x, updates, and y support FLOAT16, FLOAT, INT32, INT8, and UINT8.
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas 200I/500 A2 inference products</term>: x, updates, and y support FLOAT16, FLOAT, and INT32.

## Function

- Operator function: copies x to the output y, then subtracts the corresponding slice in updates from y one by one at the positions specified by indices. Repeated indexes are subtracted serially in input order, and the result is deterministic.

- Formula:

$$
y = copy(x)\\
for\ i \in [0, N):\ y[indices_i] \mathrel{-}= updates_i
$$

Here, N is the product of indices.shape[:-1], that is, the number of slices.

## Parameters

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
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
      <td>The source tensor for the tensor_scatter_sub computation, the x in the formula.</td>
      <td>FLOAT16, FLOAT, INT32, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>The index tensor. The length K of the last dimension indicates that each index covers the first K dimensions of x.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>Input</td>
      <td>The slice data to be subtracted, the updates in the formula.</td>
      <td>FLOAT16, FLOAT, INT32, INT8, UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>The result tensor of the computation. The shape is the same as that of x.</td>
      <td>FLOAT16, FLOAT, INT32, INT8, UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- The dtypes of x, updates, and y must be consistent. The dtype of indices is INT32 or INT64.
- The shape of y is exactly the same as the shape of x.
- The dimension range of x is 1D to 8D.
- indices and updates are ND tensors with up to 8 dimensions. When this limit is exceeded, the graph is rejected by the compilation base at graph compilation time (observed error code E80012; this is compilation-base behavior, subject to actual observation and may vary across versions).
- Let K=indices.shape[-1]. K must satisfy 1<=K<=the number of dimensions of x. The shape of updates must be indices.shape[:-1] concatenated with x.shape[K:].
- The kernel decides whether an index entry is executed based on the weighted flat offset: for each index entry, the components are weighted by the strides of their covered dimensions and summed into a flat offset, and the subtraction is performed at that offset only if the offset falls within the data range of y. Index components are not checked one by one for out-of-bounds. Therefore, an entry whose components are out of bounds but whose weighted flat offset still falls within the data range will have the subtraction performed at the corresponding position. The caller must ensure the indexes are valid (the j-th index component must be within [0,x.shape[j]) of the j-th dimension of x). Out-of-bounds indexes are invalid inputs, and their behavior is not guaranteed.
- When indices contain repeated indexes, subtraction is performed serially one by one in input order, and the result is deterministic.
- x, indices, and updates can be empty tensors (with 0 elements). In this case, y is a copy of x. An empty indices tensor refers to the shape (0, K) with K>=1 (that is, the product of indices.shape[:-1] is 0 while the last dimension is non-zero). Shapes whose last dimension length is 0 (such as (0,)) are not supported and are rejected by the tiling check at compilation time.
- Dynamic shape and dynamic rank are supported: `-1` denotes an unknown dimension and `[-2]` denotes an unknown rank at graph compilation time; the output `y` inherits the shape of `x`. When `x` or `indices` has an unknown rank (`[-2]`), shape inference skips validation and passes the shape through. When the last dimension of `indices` is an unknown dimension (`-1`), shape inference skips the upper-bound check between K and the number of dimensions of x, and the check is performed after the dimension is materialized. When `updates` contains unknown dimensions, the tiling shape-matching check tolerates them, and the materialized shape prevails. At execution time, dimensions should be resolved to concrete non-negative values before entering the tiling check at compilation time: the negative-value forms explicitly rejected by tiling fall into two classes only, namely a negative last dimension of indices (reported as EZ0012) and a negative total number of elements of x (the product of its dimensions, including the int64 overflow sentinel; reported as EZ0009); other shapes containing negative dimensions (for example, x with an even number of negative dimensions whose product is non-negative, or a negative prefix dimension of indices) are not rejected by tiling; the kernel skips all subtraction entries (y is unaffected) when the slice size (the product of x.shape[K:]) or the entry count (the product of indices.shape[:-1]) derived from such shapes is negative, and no validation is otherwise guaranteed for them.

## Constraint Validation and Error Codes

The constraints above are validated during operator compilation (tiling). When a constraint is violated, operator compilation fails with the corresponding error code:

| Violated constraint | Error code |
| :--- | :--- |
| The dtype of x is not in {FLOAT16, FLOAT, INT32, INT8, UINT8} | EZ0019 |
| The dtype of indices is not in {INT32, INT64} | EZ0019 |
| The dtype of updates is inconsistent with that of x | EZ0020 |
| The number of dimensions of x is not within 1D to 8D | EZ0011 |
| The number of dimensions of indices is less than 1 | EZ0011 |
| K is greater than the number of dimensions of x | EZ0012 |
| The last dimension of indices has length 0 (such as the (0,) shape) | EZ0012 |
| The last dimension of indices is an unknown (negative) dimension that reaches tiling without materialization | EZ0012 |
| The shape of updates is not indices.shape[:-1] concatenated with x.shape[K:] | EZ0009 |
| The scale exceeds the int64 representable range (the total number of elements of x, the product of indices.shape[:-1], the product of x.shape[K:], or the stride computation of x overflows) | EZ0009 |

- An empty tensor (with 0 elements) is not treated as a scale overflow and passes the check.
- When indices or updates exceeds the ND tensor dimension limit (8 dimensions), it is rejected by the compilation base at graph compilation time, with the observed error code E80012. This is compilation-base behavior, subject to actual observation and may vary across versions.

## Invocation Description

<table><thead>
  <tr>
    <th>Invocation method</th>
    <th>Invocation sample</th>
    <th>Description</th>
  </tr></thead>
<tbody>
  <tr>
    <td>Graph-mode invocation</td>
    <td><a href="./examples/test_geir_tensor_scatter_sub.cpp">test_geir_tensor_scatter_sub</a></td>
    <td>Invokes the TensorScatterSub operator through graph construction using the <a href="./op_graph/tensor_scatter_sub_proto.h">operator IR</a>.</td>
  </tr>
</tbody>
</table>
