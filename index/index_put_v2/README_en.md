# IndexPutImpl

English | [简体中文](./README.md)


## Applicable Products

| Product                                                         | Support |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                          |    √    |
| <term>Atlas A3 products</term>    |    ×     |
| <term>Atlas A2 products</term>     |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×   |

## Function

- Description: according to the indices, the operator replaces or accumulates the data at the corresponding coordinates of the input self with the input values.
- Formula:

  - accumulate = False:

    $$
    self[indices] = values
    $$

  - accumulate = True:

    $$
    self[indices]  = self[indices]  + values
    $$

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
        <td>selfRef</td>
        <td>Input</td>
        <td>self in the formula. The data type is consistent with values.</td>
        <td>FLOAT, FLOAT16, DOUBLE, INT32, INT64, INT16, INT8, UINT8, BOOL, BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>Input</td>
        <td>indices in the formula.</td>
        <td>INT32, INT64, BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>values</td>
        <td>Input</td>
        <td>values in the formula.</td>
        <td>Consistent with selfRef</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>accumulate</td>
        <td>Input</td>
        <td>Flag of the operation type, accumulation or update, a boolean value on the Host side.<ul><li>When accumulate is True, the operation is accumulation;</li><li>when accumulate is False, the operation is update.</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>unsafe</td>
        <td>Input</td>
        <td>Flag of whether to skip the out-of-range index check.<ul><li>When unsafe is True, the indices are not checked for out-of-range values;</li><li>When unsafe is False, the indices are checked for out-of-range values.</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

  - <term>Atlas 200I/500 A2 inference products</term>, <term>Atlas inference products</term>, and <term>Atlas training products</term>: the BFLOAT16 data type is not supported.

## Constraints

### Direct IndexPutV2 / GEIR

- The first release enables the template only on Ascend950 (DAV_3510). The deterministic template accepts only contiguous, non-overlapping ND self/value/indices; self rank is 1 to 8.
- `indexed_sizes` is a 1-D int64 tensor of 0/1 axis flags whose length equals the self rank; the number of ones must equal the dynamic indices count. `indexed_strides` is compatibility metadata and does not participate in addressing.
- All valid indices must already be broadcast and materialized to one common shape with dtype int32 or int64. values must already be broadcast to the full logical update shape. This operator does not broadcast raw inputs or materialize non-contiguous views.
- With adjacent indexed axes the values shape is "leading non-indexed dims + indices shape + trailing non-indexed dims"; with separated indexed axes it is "indices shape + all non-indexed dims in original order".
- With determinism enabled (boolean switch or deterministic level=1), FP16/BF16/FP32 accumulation and INT64/INT32/FP32/FP16/BF16/INT8/UINT8/BOOL replacement route to the global-sort template first. Planning failures raise errors and never fall back to the atomic template.
- Scalar indices are treated as logical rank 0 and accept the physical `[1]` ND storage; M=0 still performs the out-of-place self copy.
- Duplicate replacement uses **FIRST**: in the flattened broadcast order of indices, the earliest update wins. Replacement keeps the original dtype.
- Accumulation performs FP32 adds in stable-sort position order inside each core; cross-core segments merge FP32 partials in a fixed row order, add the original self once, then convert to the output type. Only bitwise-identical repeats on a fixed platform, shape, version and tiling are promised; bitwise equality with different partitions or the legacy serial reduction is not.
- Out-of-place output copies self first; fully aliased output updates in place. Callers must not submit partially overlapping self/output. aclnn materializes a real TensorMove snapshot for overlapping values at the API layer, and the GE IndexPutV2AliasSnapshotPass snapshots same-source and common contiguous-view chains. Address relations across different Data nodes cannot be judged by a graph pass; callers must guarantee non-overlap or pre-materialize. Direct kernel callers must also protect overlapping values in advance; the kernel keeps no snapshot workspace and performs no device assertion.
- Indices must lie in `[-D, D)` of the corresponding dim; negative values add D once. unsafe=false of aclnn enqueues IndexCheck; direct single-op callers own index validity. The kernel turns invalid tuples into invalid keys to avoid out-of-bounds addressing, which does not replace interface checks.
- `IndexPutV2GlobalSortTiling : public IndexTilingCommon` owns SortLib, UB, row partition and workspace planning. The API reuses the existing parameter checks and indices/values broadcast helpers, without plan metadata or resource preflight. Address/size overflow is checked; there is no empirical 8 GiB cap.
- Phase 3 partitions rows only (`C=1`). SIMD requires `M>1`, `A * original dtype bytes > 256`, adjacent indexed axes followed by an unindexed suffix, and size-one leading unindexed axes. All other valid layouts use the 1024-thread SIMT path with 192 bytes of layout UB. `phase3Mode` (0=SIMD, 1=SIMT) occupies the existing reserved field; the 504-byte ABI and public key values are unchanged. SIMD uses dense column DMA with no scalar fallback. Both modes retain FIRST replacement and the ordered FP32 edge-partial merge protocol.
- A local duplicate run connected to both neighbors writes REAR only; connected to the previous core only, it writes FRONT. The merge owner matches REAR first in row order, then FRONT, and stops the run once FRONT matches. key=-1 only marks an empty slot and does not imply absence of duplicates in that direction.
- `IndexPutV2FusionPass` is registered for the existing MC62/960DT/960PR paths and skips Ascend950. On 950 the alias snapshot pass inserts TensorMove only when needed and preserves IndexPutV2. Do not load an older vendor package whose fusion pass still rewrites 950.

### aclnnIndexPutImpl

- aclnn first performs contiguity, indices/values broadcast, then calls the template above, with ViewCopy back to the original self when needed.
- Target integer-index scenarios are dispatched before the legacy AICPU shape thresholds; FP16/BF16 are not promoted at the API layer.
- Raw bool masks and non-target dtype/mode keep using the existing supported paths. Framework scenarios whose masks are already converted to integer indices may enter the new template.
- Disabling determinism keeps existing template selection and makes no guarantee on the duplicate-replacement winner.

## Invocation Description

| Invocation method | Invocation sample                                                                   | Description                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_index_put_v2](examples/arch35/test_aclnn_index_put_v2.cpp) | Calls the IndexPutImpl operator through the [aclnnIndexPutImpl](./docs/aclnnIndexPutImpl_en.md) interface. |
