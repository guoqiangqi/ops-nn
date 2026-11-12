# UnionSparseGen A2/A5 Design

UnionSparseGen combines the block lists of eight queries into a sorted union while preserving the exact
queries that selected each KV token. It first builds compact `(blockId, membership)` pairs and then expands
the 128 token columns in the writer. The merge operates on blocks; the writer handles token visibility.
Both use the same integer semantics.

The public interface currently supports block_shape=[1,128]/W8/mask0/1/layout4, sorted input, and explicit-list mode 0.
Y128 is the default. Other widths and unordered/sorting backends retained in the source are not public
capabilities. See [ACLNN](aclnnUnionSparseGen.md) and [Torch](torchapi_union_sparse_gen.md) for parameters
and length validation.

## Mask modes and interface migration

The input names are sparse_block_idx and sparse_block_count. block_shape is a ListInt with default [1,128];
this release accepts only that pair. mask_type defaults to 0 (noncausal); pass 1 explicitly for existing causal calls.
The selected block union and count are identical in both modes. Mode 0 expands each block membership,
then zeros tokens outside effective KV. It does not set every token to 1. In the example below, its last block
starts with [5,5,5], while causal mode starts with [5,4,4]; both pad the remaining 125 tokens with zeros.

A2 normalizes the writer visibility base once after locating each group:

```text
mask_type=0: visibilityBase = effectiveKV - 1
mask_type=1: visibilityBase = effectiveKV - effectiveQ + qLocalStart
```

The existing writer computes query bits using `shift=p-visibilityBase` and always clips `p>=effectiveKV`.
Every valid noncausal token has shift<=0, so its full membership is retained. Effective Q and request grouping
are unchanged. There is no per-element mask-mode branch or duplicate complete merge kernel. Internal
virtual-tail selection still uses the actual causal position; residual=1 remains unsupported publicly.
A5 selects a compile-time writer mode once at launch for WarpMerge and PackedMembership, preserving
the causal merge loop. No tilingkey, selection threshold, UB quota or synchronization strategy changes.

This is an ABI change: rebuild ACLNN and Torch callers and install matching OPP/bridge versions.
There are no block_x/block_y or old input-name aliases. G/Lmax hints keep their current semantics;
GE optional attributes do not make C arguments omittable.

## Input addressing and output grouping

Inputs are INT32 `sparseBlockIdx[H,T,K]` and `sparseBlockCount[H,T]`. A count specifies a valid, nondecreasing prefix;
duplicates are allowed and the remaining entries are ignored. A group never spans requests. Eight query
rows are not interpreted as eight separate requests.

| Storage mode | Request base | Effective lengths |
|---|---|---|
| cuQ prefix present | B=cuQ.shape[0]-1; qBase[b]=cuQ[b] | Q prefers seqUsedQ, otherwise cuQ differences; KV prefers seqUsedKV, otherwise cuKV differences |
| Fixed slots without cuQ | B=seqUsedQ.shape[0]; Sq=T/B; qBase[b]=b×Sq | Both seqUsed tensors are required; Q is in [0,Sq]; KV is not limited by the Q slot size |

In fixed-slot mode, a supplied cuKV is checked only as a descriptor; its contents are ignored.
Do not use cumsum(seqUsedQ) as the storage base. Public Python derives geometry from CPU-visible metadata;
the low-level caller supplies actual G/Lmax without adding an NPU-to-CPU synchronization.
The max attributes do not affect lengths, addressing, capacity, causal masking, or algorithm selection.
Fixed-slot B=0 requires T=G=0.

```text
G = Σb ceil(effectiveQ[b]/8)
Lmax = max(1, max_b ceil(effectiveKV[b]/128))
U = min(8K, Lmax)
outputs: idx[H,G,U], count[H,G], mask[H,G,U×128]
```

G counts effective query groups, not T/8. U is capacity, not the actual union length; it is not inferred
from IDs or overlap. Output count gives the actual length. Unused indices are -1 and their entire mask is 0.
For G=0, validation still runs before an empty execution plan is returned, without launching a kernel.

## Complete example

For H1/Q3/KV259/K2, the valid lists are `[0,2]`, `[0]`, and `[1,2]`, with counts 2, 1, and 2.
All three rows belong to one group: G1/Lmax3/U3.

| Block ID | Selecting queries | Membership |
|---|---|---:|
| 0 | 0, 1 | 0b011=3 |
| 1 | 2 | 0b100=4 |
| 2 | 0, 2 | 0b101=5 |

With explicit mask_type=1, causal masking is aligned to the bottom right:
`V(q)=effectiveKV-effectiveQ+qLocal+1`. The visible lengths are 257, 258, and 259.
The writer expands each block to 128 columns and applies membership, the KV end, and causal visibility:

- Block 0: tokens 0–127 have mask 3.
- Block 1: tokens 128–255 have mask 4.
- Block 2: token 256 has mask 5, tokens 257/258 have mask 4, and the remaining columns are 0.

The output indices are `[0,1,2]`, count is 3, and mask follows that block order. Block 2 is an incomplete
KV block explicitly selected by the input, so mode 0 retains it and clips visibility. The operator does
not add unselected blocks. Legal selected blocks remain in the union even when their causal mask is all zero.

## Shared representation and task ownership

Membership bit i corresponds to query i within the group, not a head, request, or global query number.
Duplicate IDs merge their membership with OR. Every algorithm therefore passes sorted
`(blockId, membership)` pairs to the same writer without repeatedly expanding 128 token columns.

The task domain is H×G. Each task owns a complete output row of idx/count/mask, with no overlap between
tasks. A2 processes the host-assigned task interval sequentially. An A5 Warp subgroup independently handles
a union group; Packed uses CTA cooperation for the current group. Request location and active row count
come from actual lengths. Inactive rows of a partial group are neither read nor included in membership.

## Host selection of reachable tiling keys

A key identifies a principal execution family or necessary compiled resource layout. Actual counts and
active row counts remain device decisions. The formal entry checks the complete supported attribute set;
it does not dispatch by model name or by the 200 test shapes.

| Platform | Named key | Value | Current condition |
|---|---|---:|---|
| A2 | ORDERED_MERGE | 0 | Batched vector resource-layout condition is not met |
| A2 | ORDERED_VECTOR256 | 8 | inputBound≥512 and not boundedWork; existing resource rules retained |
| A5 | ORDERED_WARP_MERGE_W8 | 0 | Ordered cooperative condition below is not met |
| A5 | PACKED_MEMBERSHIP | 1 | Few groups, large output, and full table/compact storage fits |

On A2, `inputBound=8×min(K,512)` and `boundedWork=(Lmax≤128 and inputBound≤512)`.
Key 8 can still select a suitable ordered subpath based on actual work; selecting this resource layout
does not imply full counts. The Y8 resource key 108 and unordered membership keys are not reachable
through the current entry.

For A5, let P be the platform core count and Threads=512:

```text
0 < H×G < P
U×128 ≥ 512×512
cooperativeBytes ≤ queried UB capacity
```

When all three conditions hold, use the existing Packed implementation; otherwise use WarpMerge.
cooperativeBytes includes the full-domain table rounded to 256 blocks, compact storage rounded to eight
entries, shared state, and a 64 KiB reserve. Since the full domain fits, this ordered branch does not switch
to Radix. A U1024 mask row is still below the retained U2048 threshold. Thresholds are not tuned for an
individual test case.

## A2 ordered merge and resources

Each row cursor only advances. Its candidate is the smallest remaining valid ID. Actual counts and active
row counts select the following internal behavior:

1. Empty input writes padding and count 0; one active row removes adjacent duplicates sequentially.
2. When the table work estimate is suitable, accumulate membership and compact in ascending block order.
3. When vector budget and workload permit, use resident or streaming vector merge.
4. Otherwise, a Tree maintains each row's smallest ID; all rows matching the minimum contribute membership
   and advance together.

These are data-dependent choices within the ordered family, not separate keys.
PreferTable/PreferVectorWork retain the existing cost model and benefit margin. The table is not specialized
for a model shape. Guards, bitmaps, and every readable region must be fully initialized.

Let I be input-window elements, inputRows be input rows, O be mask bytes per slot,
tile=O/(4×128), and A be algorithm bytes. Initial layouts are I128/inputRows32/O32KiB for key 0 and
I256/inputRows8/O32KiB for key 8. Existing shrinking rules apply when the budget is insufficient.

```text
fixed budget = 16384 + 2176 + 128 + inputRows×I×4 + 2O + 2×tile×8
A = floor((UB capacity - fixed budget)/32)×32
```

The 16 KiB reserve covers compiler/private state. Metadata has four 136×INT32 windows; count has 32×INT32.
Both pair and mask storage have two slots. TPipe determines actual TBuf bases; UB is not assumed to start
at physical address zero.

| Buffer | Purpose and reuse condition |
|---|---|
| meta/count | Produced by MTE2 and consumed by S; count output must finish before next-group DMA overwrites it |
| input | Reads valid prefixes; consumers must finish before another window or compaction scratch reuses it |
| pair slots 0/1 | ID/membership pairs; writer and MTE3 consumers must finish before overwrite |
| mask slots 0/1 | Produced by V/S; MTE3 reads must finish before overwrite |
| algorithm | Exclusively used by the current table/vector algorithm; protect previous readers before reuse |

The writer divides sorted IDs into a fully visible prefix, causal transition, and all-zero suffix.
Only the transition requires token-level corrections. Y128 uses Brcb broadcasting. Tokens beyond effective
KV and all padding must be zero. A safely reusable padding region may retain its values, but its first
initialization cannot be skipped.

## A5 WarpMerge and Packed

In WarpMerge, a W8 lane subgroup corresponds to eight query rows. shuffle-min selects the smallest block
ID and ballot extracts matching rows. Matching rows advance and skip duplicate/invalid IDs. Each subgroup
independently writes count and padding, without a CTA shared table. Fully visible and all-zero Y128 regions
use uint4; only causal boundary blocks need token-level corrections.

Packed stores eight-bit membership and presence in bounded shared storage. Threads accumulate selection
with atomic OR. Presence is compacted in parallel with ballot/prefix ranks rather than a single-thread
domain scan. The ordered cooperative selection requires the entire domain and compact storage to fit.

Let L256=align256(Lmax) and C=align8(min(U,512×32)):

```text
table = L256×(8+1)/8 bytes
compact = C×8 bytes
state = 608 bytes
reserve = 64 KiB
```

Input key/member data, shared prefixes, compact results, and writer reuse have explicit synchronization.
Packed clears all idx/mask storage before writing valid results, so GM traffic can exceed final output
size. Warp writes valid entries and then padding. H×G×U×128×4 alone does not describe all internal writes.

## Synchronization and output lifetime

A2 sets and waits for events at their call sites. CopyInput only issues DMA; a generic Fence does not bind
Set/Wait together. An event with the same HardEvent direction and ID must not be set again before its
previous notification is consumed. There are no cross-core events.

| Event | Producer/consumer and protected data |
|---|---|
| EVENT_ID0 | Short-lived S/MTE2/V/MTE3 dependencies; disjoint metadata DMAs share one MTE2→S wait |
| EVENT_ID1/2 | MTE3→S/V completion for output slots 0/1; wait before overwrite, not on first use |
| EVENT_ID3/4 | MTE2→V arrival for vector input slots 0/1; wait at the actual Pack consumer |
| PIPE_V | Same-core vector dependencies; cannot replace an MTE2 arrival event |

After Flush generates masks, S/V results are made visible to MTE3 before idx/mask DMA and the slot's
completion notification are submitted. Wait occurs when the slot is reused. Group end still drains both
slots and waits for count output before countBuf can be overwritten. ReduceVectorPart makes data readable
by scalar code before Append and avoids proven duplicate V→S waits. New Flush dependencies retain slot
protection.

A5 Packed uses CTA barriers for state, table clear/OR, prefix, compaction, and writer reuse. A streaming
writer followed only by a private rankBase update does not add a duplicate barrier, while compact-reader
completion remains protected. Empty rows, count 0, and partial groups must not cause divergent CTA barrier
participation. Warp subgroups execute shuffle/ballot in common rounds. There are no cross-core flags,
software global barriers, or workspace counters.

The A5 uint4 writer maps neighboring threads to neighboring four-token columns and checks membership,
KV length, and causal boundaries. Y128 block bases are naturally 16-byte aligned. Existing range checks
choose 32/64-bit addressing; token coordinates and GM byte offsets are not interchangeable.

## Correctness and validation limits

- Read only count-specified prefixes of active rows. Sorted input is a caller promise. Device lengths and
  explicit G/Lmax are not synchronously read back on the host.
- Merge membership with OR. Final IDs are strictly ascending; insufficient capacity must not silently truncate.
- Check shape products, byte sizes, and addressing for overflow. Counts and IDs remain INT32; kernel semantics
  do not use floating-point approximations.
- Preserve legal inputs with negative causal boundaries. Their mask may be all zero without removing blocks
  from the mode-0 union.
- Compare all three outputs and padding bit for bit. The independent CPU set reference does not duplicate the
  device algorithm; manual boundary cases assert their results separately.

See the [ST validation summary](../tests/st/aclnnUnionSparseGen/validation_report.md) for current tests,
per-reachable-key determinism/memory checks, and exceptions against all-NPU composition. Synthetic inputs
are not model dumps. Preprocessing validation is not end-to-end attention acceptance. The design does not
claim that every specification outperforms small operators.
