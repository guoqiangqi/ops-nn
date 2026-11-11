# UnionSparseGen Qwen input contract

This is an in-place interface upgrade. ACLNN, the Torch schema, native bridge,
and consumers must be rebuilt together; there is no V2 compatibility symbol.
Hardware validation is recorded separately from source-level support.

## Inputs and lengths

Inputs remain int32 ND: `sparse_idx[H,T,K]`, `sparse_count[H,T]`,
`cu_sqlen_q[B+1]`, optional `cu_sqlen_kv[B+1]`, and optional independent
`seq_used_q[B]` / `seq_used_kv[B]`. K must be positive. The count limits each
row's valid prefix; padding is not sorted into that prefix. Negative counts
are treated as zero and counts above K are bounded by K, as in the old kernel.

When cuQ is present it determines storage offsets; seqUsed, if present, gives
effective lengths within those segments. An absent cuKV requires seqUsedKv.
When cuQ is absent, both seqUsed tensors are required: B comes from seqUsedQ's
shape, T must be divisible by B, and request b starts at b*(T/B). Effective Q
length must fit its fixed slot; effective KV length is independent. For B=0,
T and G must be zero. A compatibility cuKV in fixed mode is checked only by
descriptor and its contents are ignored. Packed TND callers must keep cuQ.
`max_q_seqlen` and `max_kv_seqlen` default to -1; their numeric values are
ignored with valid length inputs, including -2, 0 and smaller positive values.
They never replace missing length tensors.
The public wrapper accepts CPU-visible metadata; the formal entry keeps metadata
on device and receives G/Lmax geometry hints from the caller's CPU metadata.
It does not copy device lengths back to determine output allocation.

## Attributes and output

Supported values are blockX=1, blockY in {4,8,16,128}, unionSize in {8,16,32},
maskType=1 (causal) and layoutSparsePattern=4. Other mask types are rejected. Defaults are Y8/W8,
`is_input_idx_sorted=True` and `residual_block_mode=0`.

- Sorted=true promises a nondecreasing valid prefix. Duplicates are deduplicated.
- Sorted=false permits arbitrary input order; the output is still ascending.
- Residual=0 selects only the explicit input blocks. Valid blocks whose token
  mask is entirely zero after causal clipping remain in the union.
- Residual=1 selects complete visible input blocks and implicitly includes the
  incomplete final visible block. It does not evict a selected input block.

For query local position q, `V=effectiveKV-effectiveQ+q+1`. Only an effective
query with `V>0` and `V%Y!=0` adds block `V/Y`. This block carries that query's
membership bit. V<=0 adds nothing. A complete current block is not forced in.
Negative/out-of-domain IDs are ignored; mode 1 also excludes explicit IDs that
are not complete visible blocks. Count-zero rows can still acquire a tail.

```
G = sum_b ceil(effectiveQ[b]/W)
Lmax = max(1, max_b ceil(effectiveKV[b]/Y))
U = min(W*(K+residualBlockMode), Lmax)
```

Outputs remain int32 `[H,G,U]`, `[H,G]`, `[H,G,U*Y]`. Index padding is -1;
mask padding is zero. Bit i selects query slot i, including signed bit31 for W32.
Groups never cross requests. Capacity is computed automatically; there is no
public maxUnionSparseCount parameter. Internal GE geometry attrs are resolved
by the host and are not independent capacity controls. No tensor is truncated.

## Consumer migration

Step retains its external unconditional current-region append and passes
sorted=true/residual=0. Qwen passes only complete block IDs, accurate counts,
Y4, sorted=false/residual=1. The compact Qwen buffer's trailing token-ID slots
must not be interpreted as block IDs. Preserve original request boundaries.

The formal Torch/ACLNN scalar order after the six tensors is:
`blockX, blockY, unionSize, maskType, maxQSeqlen, maxKvSeqlen,
layoutSparsePattern, isInputIdxSorted, residualBlockMode, G, Lmax`.

The A5 Union GBSA consumer uses mask_mode=3, residual_block_mode=0,
is_consistent_topk=false and softmax_precision=0, with matching Y and the same
union idx/count for Metadata and attention. Use exactMask as attn_mask.
Pin the downstream PR15473 commit and installed binary. Its Arch35 support is
not evidence of an A2 Union attention consumer. This change does not alter
Qwen's FIA/GBSA routing or decode/MTP reuse policy.

## Backend selection

The sorted mode0 path retains the c41 merge/resource plan. New input semantics
share the following resource-based backends; neither model names nor complete
Q/KV shapes are dispatch conditions.

- A2 uses batched Sort32/four-way MrgSort and exact membership OR when both UB
  buffers and scratch fit. The calibrated tiny-domain limit is128 blocks; larger
  domains prefer sorting. Otherwise it uses a bounded membership table. Sort32's
  repeat limit is a resource bound. IDs use an exact finite-float bit encoding,
  with no numeric float conversion or TopK truncation.
- A5 prefers packed W-bit membership plus a presence bitmap when the domain is
  resident. If fragmentation would repeat input scans and bounded integer
  RadixSort fits, it sorts `(blockId,queryBit)` and ORs each equal-ID segment.
  Larger inputs retain bounded table slices. Each backend emits ascending IDs.
- Full-prefix batching is conditional on valid counts, alignment and input-UB
  capacity. Input padding is never required to be initialized. Power-of-two
  shifts/masks preserve the complete-visible-block predicate for positive V.

## 验证状态

当前实现基线 `29602ee5f` 在 A2/A5 各通过486项组合回归和50个代表规格；
正式命名版本此前通过的22个ATK精度场景作为历史记录保留。
完整结果、性能比较口径和工具能力限制见[验证结果](validation.md)。
A5 GBSA 联调固定到 PR15473 的 commit `2b5294c774d2f5ec8754229405c005e54da53efa`；
消费者参数需与该版本匹配。A3 仅编译通过，没有实机验证。
