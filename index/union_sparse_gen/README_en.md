# UnionSparseGen

English | [简体中文](./README.md)

## Applicable Products

| Product | Support |
|---|:---:|
| <term>Ascend 960PR&960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

Merges explicitly selected KV blocks from adjacent queries in one request into a sorted unique union. Returns union indices, counts and a token-wise mask that preserves each query's selection.

## Parameters

The table uses parameter names and tensor types from the operator prototype. See the respective API documents for ACLNN camelCase names and length-tensor conversion in the public Torch entry point.

| Parameter | Input/Output/Attribute | Description | Data type | Format |
|---|---|---|---|---|
| sparse_block_idx | Input | [H,T,K] logical KV block IDs selected by each query. | INT32 | ND |
| sparse_block_count | Input | [H,T] valid prefix length of each input row. | INT32 | ND |
| cu_sqlen_q | Optional input | [B+1] prefix sum of Q storage lengths. | INT64 | ND |
| cu_sqlen_kv | Optional input | [B+1] prefix sum of KV storage lengths. | INT64 | ND |
| seq_used_q | Optional input | [B] effective Q length of each request. | INT32 | ND |
| seq_used_kv | Optional input | [B] effective KV length of each request. | INT32 | ND |
| union_sparse_idx | Output | [H,G,U] sorted unique block union, padded with -1. | INT32 | ND |
| union_sparse_count | Output | [H,G] number of union blocks in each group. | INT32 | ND |
| exact_mask | Output | [H,G,U×Y] per-token query bit mask, padded with 0. | INT32 | ND |
| block_shape | Attribute | Q/KV block sizes. Default: [1,128]. Supports [1,Y] for Y in {4,8,16,128}. | ListInt | - |
| union_size | Attribute | Queries per group. Default and supported value: 8. | INT64 | - |
| mask_type | Attribute | 0: noncausal; 1: bottom-right causal. Default: 0. | INT64 | - |
| max_q_seqlen | Attribute | Default: -1. Ignored with either Q length tensor; otherwise the nonnegative fixed Q length. | INT64 | - |
| max_kv_seqlen | Attribute | Default: -1. Ignored with either KV length tensor; otherwise the nonnegative fixed KV length. | INT64 | - |
| layout_sparse_pattern | Attribute | Sparse pattern layout. Default and supported value: 4. | INT64 | - |
| is_input_idx_sorted | Attribute | Default true promises sorted valid prefixes; false accepts unsorted input. | BOOL | - |
| residual_block_mode | Attribute | Default 0 uses explicit blocks; 1 adds the incomplete visible tail. | INT64 | - |
| totalq_union_num | Attribute | Total group count G. Required by low-level calls; derived by the public Python API. | INT64 | - |
| max_logical_blocks | Attribute | Maximum logical block count Lmax. Required by low-level calls; derived by the public Python API. | INT64 | - |

## Constraints

- Supports [1,Y] blocks (Y in {4,8,16,128}), groups of 8, sorted/unsorted input, mask types 0/1 and residual modes 0/1. Duplicate IDs are allowed.

Q and KV select length sources independently: seqUsed takes precedence over adjacent cu differences. If either tensor for a family is present, every int64 value of its max attribute is ignored. Only when both tensors are absent does max specify that family's fixed effective length, and max must be nonnegative.

| cuX | seqUsedX | Effective length | maxX |
|---|---|---|---|
| Present | Present | seqUsedX[b], bounded by the cuX difference | Ignored |
| Present | nullptr | cuX[b+1]−cuX[b] | Ignored |
| nullptr | Present | seqUsedX[b] | Ignored |
| nullptr | nullptr | maxX | Nonnegative fixed length |

With cuQ, Q rows use prefix offsets. With only seqUsedQ, B is its length, T must be divisible by B, slot=T/B, request b starts at b×slot, and seqUsedQ[b] must not exceed slot. Without either Q tensor, slot=effectiveQ=maxQ and T=B×maxQ. KV with only seqUsedKV has no Q-slot bound. Every present length tensor must describe the same B: prefixes have [B+1] elements and used lengths have [B]. When all four tensors are absent, positive maxQ determines B=T/maxQ with exact divisibility; maxQ=0 requires T=0 and denotes an empty batch. Present KV length tensors may instead establish a nonempty B with maxQ=0 and T=0. B=0 requires T=G=0. Fixed KV requires ceil(maxKV/Y)≤INT32_MAX. KV need not exceed Q. The default max=-1 is legal only when ignored.

- G=Σceil(effectiveQ/8), Lmax=max(1,max ceil(effectiveKV/Y)), U=min(8*(K+residualBlockMode),Lmax). Groups do not cross requests.
- Indices/counts and outputs are INT32; cu prefixes are INT64. Low-level callers provide correct device lengths and G/Lmax without a device-to-host readback.

## Invocation Description

| Invocation method | Sample | Description |
|---|---|---|
| aclnn API | [test_aclnn_union_sparse_gen](./examples/test_aclnn_union_sparse_gen.cpp) | [aclnnUnionSparseGen](./docs/aclnnUnionSparseGen_en.md). |
| PyTorch extension | - | [Torch API](./docs/torchapi_union_sparse_gen_en.md). |
