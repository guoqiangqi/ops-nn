# EmbeddingHashTableLookupOrInsert

English | [简体中文](./README.md)

## Applicable Products

|Product             |  Support  |
|:-------------------------|:----------:|
| <term>Ascend 950PR&950DT products</term> |√|
| <term>Atlas A3 products</term>    |    ✗     |
| <term>Atlas A2 products</term> |    ✗     |
| <term>Atlas 200I/500 A2 inference products</term> |      ✗     |
| <term>Atlas inference products</term> |      ✗     |
| <term>Atlas training products</term> |      ✗     |

## Function

- Operator function: checks whether a key exists in the table according to the key value; if the key exists, the value is not inserted, and the value at the current position of the key is exported; if the key does not exist, the key is hashed, and the value is inserted after the position is found.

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
      <td>Handle of the input hash table, which contains the header address of the hash table and other information.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keys</td>
      <td>Input</td>
      <td>Key sequence to query.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Output</td>
      <td>If a queried key already exists, the value sequence at the corresponding position that is returned.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_size</td>
      <td>Input attribute</td>
      <td>Number of buckets in the hash table.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>embedding_dim</td>
      <td>Input attribute</td>
      <td>Depth of the buckets in the hash table.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_mode</td>
      <td>Input attribute</td>
      <td>Admission filter mode, either no_filter (no filtering) or counter (admission by frequency), with the default no_filter; other values are rejected. In counter mode a key is admitted once its cumulative hit count reaches filter_freq: before admission default_value is returned, after admission the bucket values are returned and the admission flag is set.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_freq</td>
      <td>Input attribute</td>
      <td>Admission frequency threshold, effective and required to be greater than or equal to 1 when filter_mode is counter, with the default 0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_key_or_value</td>
      <td>Input attribute</td>
      <td>Whether to use the default key or value, with the default false. When true, keys equal to filter_key access the table with default_key, and the caller's keys input tensor is never modified.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_key</td>
      <td>Input attribute</td>
      <td>Default key value, with the default 0.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>default_value</td>
      <td>Input attribute</td>
      <td>Default value, with the default 0.0.</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_key_flag</td>
      <td>Input attribute</td>
      <td>Whether to enable filter_key filtering, with the default false.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filter_key</td>
      <td>Input attribute</td>
      <td>Key value that needs to be filtered, with the default -1.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- bucket_size must be greater than 0; embedding_dim must be in the range (0, 2^31-1]. The number of keys × embedding_dim must not exceed 2^32-1.
- table_handle is an int64 tensor with exactly one element holding the address of the hash table handle struct, which contains at least 5 int64 fields ([0] table address, [2] number of inserted keys, [4] number of keys not yet exported).
- default_key and filter_key are int64, default_value is float32; filter_mode only supports "no_filter" and "counter", and the counter mode requires filter_freq ≥ 1.
- keys may have any length (including empty, in which case an empty tensor is returned and the table is unchanged); keys in one batch should be deduplicated, otherwise the result of concurrent insertion of the same key is not guaranteed.
- When filter_key_flag is true and a key equals filter_key: if default_key_or_value is true the table is accessed with default_key and its values are returned, otherwise default_value is returned; in both cases the caller's keys input tensor is never modified.
- Input/output tensors must be contiguous ND tensors; non-contiguous tensors are not supported (AutoContiguous is not declared in the operator prototype).
- `bucket_size` must be positive for any lookup or insertion. Empty `keys` produce an empty tensor. A nonpositive bucket count is also accepted when `filter_key_flag=true`, `default_key_or_value=false`, and every key equals `filter_key`. In that case, each output row is filled with `default_value`.
## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| None | None | None |
