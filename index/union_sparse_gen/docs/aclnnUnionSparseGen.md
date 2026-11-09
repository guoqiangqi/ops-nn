> Interface upgrade: see [Qwen input contract](qwen_input_contract.md). Rebuild all consumers; caller-selected output capacity was removed.

# aclnnUnionSparseGen

## Function

Build grouped logical KV-block unions and token-wise query bitmasks for sparse
attention preprocessing.

## Prototype

```cpp
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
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
    int64_t maxQSeqlen,
    int64_t maxKvSeqlen,
    int64_t layoutSparsePattern,
    bool isInputIdxSorted,
    int64_t residualBlockMode,
    int64_t numQUnionGroups,
    int64_t maxLogicalBlocks,
    aclTensor* unionSparseIdx,
    aclTensor* unionSparseCount,
    aclTensor* exactMask,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnUnionSparseGen(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## Constraints

- Source support: Ascend910B and Ascend950PR; see the validation status in the input contract.
- All tensors are `int32`, ND, and contiguous.
- `blockX=1`, `blockY` in `{4,8,16,128}` (default 8), `isCausal=true`.
- `unionSize` is 8, 16, or 32.
- `numQUnionGroups` and `maxLogicalBlocks` are internal shape hints derived by
  the caller from CPU-visible effective lengths.
- Output capacity is exactly `min(unionSize * (K + residualBlockMode), maxLogicalBlocks)`.
- `layoutSparsePattern=4`; sorted defaults to true and residual mode to 0.
- Max sequence attributes default to -1; positive values are effective-length upper bounds.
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

`cuSqlenQ` is required. `cuSqlenKv` may be null only when `seqUsedKv` is supplied.
See the [input contract](qwen_input_contract.md) for tail and unsorted-input semantics.
