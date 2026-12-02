# InitEmbeddingHashTable

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | ✗ |
| <term>Atlas A2 products</term> | ✗ |
| <term>Atlas 200I/500 A2 inference products</term> | ✗ |
| <term>Atlas inference products</term> | ✗ |
| <term>Atlas training products</term> | ✗ |

## Function

- Operator function: initializes the hash table.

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
      <td>table_handle</td>
      <td>Input</td>
      <td>The input hash table handle, which contains the table head address of the hash table and other information.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sampled_values</td>
      <td>Input</td>
      <td>Random numbers generated externally, used to fill the value. It takes effect when initializer_mode is random.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_size</td>
      <td>Input attribute</td>
      <td>The number of buckets in the hash table.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>embedding_dim</td>
      <td>Input attribute</td>
      <td>The bucket depth of the hash table.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>initializer_mode</td>
      <td>Input attribute</td>
      <td>Supports random (initialized with sampled_values) and constant (initialized with constant_value).</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>constant_value</td>
      <td>Input attribute</td>
      <td>The initial fill value of the hash table. It takes effect when initializer_mode is constant.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- table_handle is an int64 tensor with exactly one element holding the address of the hash table handle struct.
- bucket_size and embedding_dim must be in the range [0, 2^31-1]; a bucket_size of 0 is a valid no-op. The total table size (bucket_size × bytes per bucket, where bytes per bucket is 24 + embedding_dim × 4 rounded up to 8) must fit in device memory.
- initializer_mode only supports "random" and "constant"; in random mode sampled_values must have exactly bucket_size × embedding_dim elements.
- Only the ND data format is supported; contiguous tensors declared with another format are interpreted as ND.
- Input/output tensors must be contiguous ND tensors; non-contiguous tensors are not supported (AutoContiguous is not declared in the operator prototype).
## Invocation Description

| Invocation method | Sample code | Description |
| --- | --- | --- |
| None | None | None |
