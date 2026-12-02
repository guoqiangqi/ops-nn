# EmbeddingHashTableImport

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

- Operator function: inserts the input keys and values into the hash table.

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
      <td>table_handles</td>
      <td>Input</td>
      <td>Handles of the input hash table, which contain the header addresses of the hash table and other information.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>embedding_dims</td>
      <td>Input</td>
      <td>Bucket depth of the hash table.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bucket_sizes</td>
      <td>Input</td>
      <td>Number of buckets in the hash table.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>keys</td>
      <td>Input</td>
      <td>Sequence of keys to insert.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>counters</td>
      <td>Input</td>
      <td>Number of keys to insert.</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>filter_flags</td>
      <td>Input</td>
      <td>Admission flags, 1 means admitted and 0 means not admitted per element; written into the bucket admission flag so that export can filter by it.</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Input</td>
      <td>Sequence of values corresponding to the keys to insert.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

- Each element of embedding_dims and bucket_sizes must be greater than 0.
- table_handles, embedding_dims and bucket_sizes must all be 1-D tensors with the same number of elements (equal to the table count).
- The four lists must have equal instance numbers matching the table count; counters and filter_flags no shorter than keys; values must have exactly keys × embedding_dim elements.
- Importing empty keys (zero-key import) is a valid no-op: the table contents and handle counters remain unchanged.
- Keys within one batch must be deduplicated: duplicate keys update the same bucket concurrently and the final counter/values are not guaranteed.
- When the table is full (all buckets occupied and linear probing finds no matching key), the key and its value/counter are silently dropped without an error. Callers should ensure the number of imported keys does not exceed the remaining capacity; the number of dropped keys can be detected from the change of the size field in the handle.
- Non-contiguous input/output tensors are automatically converted to contiguous tensors by the framework before execution.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| None | None | None |
