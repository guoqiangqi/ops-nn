# UnsortedSegmentSum

English | [简体中文](./README.md)

## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function

- Operator function: computes the segmented sum of a tensor
- Formula description:
    $$
    y[i] = {\sum}_{j...:segment_ids[j...]==i} x[j...]
    $$
    Here, the sum covers all positions j... satisfying segment_ids[j...] == i. If a segment i has no corresponding element, y[i] = 0.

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
      <td>Input data</td>
      <td>FLOAT32, FLOAT16, BFLOAT16, INT32, INT64, UINT32, UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>segment_ids</td>
      <td>Input</td>
      <td>Segment indices</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_segments</td>
      <td>Input</td>
      <td>Number of segments</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>Output</td>
      <td>Output data with the same type and format as x. Its shape is [num_segments] + x.shape[segment_ids.rank:].</td>
      <td>FLOAT32, FLOAT16, BFLOAT16, INT32, INT64, UINT32, UINT64</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

**segment_ids**:

- Must be of type INT32 or INT64.
- Its rank must not exceed the rank of x, and its shape must be a prefix of x.shape.

**num_segments**:

- In graph mode, the input tensor must contain a single INT32 or INT64 value. This value specifies the first output dimension.
- For the ACLNN interface, the `numSegments` parameter must be greater than 0.

**y**:

- Has the same data type and format as x.
- Its rank is `x.rank - segment_ids.rank + 1`, and its shape is `[num_segments] + x.shape[segment_ids.rank:]`.

## Invocation Description

| Invocation method   | Sample code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn invocation | [test_aclnn_unsorted_segment_sum](examples/test_aclnn_unsorted_segment_sum.cpp) | Calls the UnsortedSegmentSum operator through the [aclnnUnsortedSegmentSum](docs/aclnnUnsortedSegmentSum.md) interface. |
| Graph-mode invocation | [test_geir_unsorted_segment_sum](examples/test_geir_unsorted_segment_sum.cpp) | Calls the UnsortedSegmentSum operator by constructing a graph through the [operator IR](op_graph/unsorted_segment_sum_proto.h). |
