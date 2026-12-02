# EmbeddingHashTableExport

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

- Operator function: Exports the entire table.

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
      <td>Handle of the input hash table, which contains the header address of the hash table and so on.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>table_sizes</td>
      <td>Input</td>
      <td>Number of tables.</td>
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
      <td>Output</td>
      <td>Sequence of inserted keys.</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>counters</td>
      <td>Output</td>
      <td>Counter value of each exported key, corresponding to keys one-to-one by position.</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>filter_flags</td>
      <td>Output</td>
      <td>Admission flags.</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>values</td>
      <td>Output</td>
      <td>Sequence of values corresponding to the exported keys.</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>export_mode</td>
      <td>Input Attribute</td>
      <td>Export mode; the default value is all (full export).</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>filtered_export_flag</td>
      <td>Input Attribute</td>
      <td>Whether to filter the export by admission flag; the default value is false. When true, only keys whose bucket admission flag is 1 are exported (the flag is written by import from filter_flags, or set by lookup_or_insert on admission in counter mode).</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- table_handles, table_sizes, embedding_dims and bucket_sizes must all be 1-D tensors with the same number of elements.
- export_mode only supports "all" and "new"; other values are rejected.
- Each element of table_sizes must be greater than or equal to 0 and no less than the actual number of valid entries of the corresponding table; each element of embedding_dims and bucket_sizes must be greater than 0.
- When filtered_export_flag is true, only keys whose bucket admission flag is 1 are exported. Exported entries are written compactly at the beginning of the output buffers and the tail is not zero-filled, so the valid count must be determined by the caller (same as the all mode).
- Non-contiguous input/output tensors are automatically converted to contiguous tensors by the framework before execution.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| None | None | None |
