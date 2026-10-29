# aclnnUnionSparseMeta

## Function

Build grouped logical KV-block unions and token-wise query bitmasks for sparse
attention preprocessing.

## Prototype

```cpp
aclnnStatus aclnnUnionSparseMetaGetWorkspaceSize(
    const aclTensor* sparseIdx,
    const aclTensor* sparseCount,
    const aclTensor* cuSqlenQ,
    const aclTensor* cuSqlenKv,
    const aclTensor* seqUsedQ,
    const aclTensor* seqUsedKv,
    int64_t blockX,
    int64_t blockY,
    int64_t unionSize,
    bool isCausal,
    int64_t maxUnionSparseCount,
    int64_t numQUnionGroups,
    int64_t maxLogicalBlocks,
    aclTensor* unionSparseIdx,
    aclTensor* unionSparseCount,
    aclTensor* exactMask,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnUnionSparseMeta(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## Constraints

- Supported SoC: Ascend950PR.
- All tensors are `int32`, ND, and contiguous.
- `blockX=1`, `blockY` in `{8,16,128}` (default 8), `isCausal=true`.
- `unionSize` is 8, 16, or 32.
- `numQUnionGroups`, `maxLogicalBlocks`, and `maxUnionSparseCount` are derived by
  the caller from CPU-visible length metadata and shape information.
- `maxUnionSparseCount >= min(unionSize * K, maxLogicalBlocks)`.
- Invalid static attributes and shapes return `ACLNN_ERR_PARAM_INVALID`.

## Outputs

- `unionSparseIdx`: `[kvN, G, U]`
- `unionSparseCount`: `[kvN, G]`
- `exactMask`: `[kvN, G, U * blockY]`

The two `seqUsed` tensors may independently be `nullptr`. `cuSqlenQ/Kv` describe
packed storage offsets and capacities, while a supplied `seqUsedQ/Kv` value is the
effective request length used for grouping, causal masking, KV masking, and
`maxLogicalBlocks`. Values must satisfy `0 <= seqUsed[b] <= cuSqlen` capacity; the
high-level torch wrapper performs this CPU metadata check before dispatch.
