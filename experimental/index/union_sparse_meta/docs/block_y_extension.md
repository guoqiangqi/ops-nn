# blockY 16/128

`block_y=8/16/128` denotes the number of KV tokens selected by each input logical
block ID. The query union width remains independently 8/16/32. An int32 output
mask still encodes query slots, including the signed bit 31.

```python
union_idx, union_count, exact_mask = cann_ops_nn_custom.union_sparse_meta(
    sparse_idx, sparse_count, cu_q, cu_kv,
    seq_used_q=seq_q, seq_used_kv=seq_kv,
    block_y=128, union_size=32,
)
```

The input IDs must have been generated for 128-token blocks in this example.
Dividing old 8-token IDs by 16 merges selections and can change attention
semantics. The dump benchmark's `--block-y` selects the dump's existing unit;
it does not convert its contents.

The default capacity is recomputed as
`min(union_size*K, max(1,max_b(ceil(effective_kv[b]/block_y))))`.
Avoid retaining an unnecessarily large explicit capacity from a smaller block
width: every output position is fully materialized, including padding.
For H heads and G groups, the three outputs occupy
`4*H*G*(U*(block_y+1)+1)` bytes.

The kernel uses a width-specialized warp merge and preserves the width-8 writer.
Width 16 uses the short subgroup-strided token writer. For width 128,
uniformly allowed blocks repeat their query membership mask;
uniformly masked blocks write zero without removing the block from the union.
Only causal boundary blocks evaluate token-specific masks. Uniform blocks and
capacity padding use aligned uint4 stores. No per-token atomic OR is added.

Requests always filter sparse entries against their own effective KV block
range, including when seqUsedKv is omitted. Length metadata must fit nonnegative
int32 before copying to NPU. Output-mask dimensions are checked for int64 overflow.

After the usual isolated package and torch-extension installation:

```bash
python3 -m pytest -q experimental/index/union_sparse_meta/tests/test_union_sparse_meta_blocky.py
python3 experimental/index/union_sparse_meta/tests/bench_block_y.py --out block_y_forward.json
python3 experimental/index/union_sparse_meta/tests/bench_block_y.py --reverse --out block_y_reverse.json
```

The benchmark compares all output elements with an independent CPU formula,
then measures preloaded-metadata native calls and CPU-metadata wrapper calls.
Each uses warmup 5, repeat 50, three group means. Event intervals include launch
gaps and allocation overhead; use msprof for isolated kernel duration. All
precision D2H copies occur outside timed loops. Device clocks and other users'
load must be recorded before interpreting absolute timings.

## A5 validation, 2026-10-29

The retained implementation passed 287 CPU/NPU regressions after the expanded
[generalization suite](generalization_validation.md), the ACLNN C++
sample for all three block widths, and full-output equality for 45 benchmark
configurations in forward/reverse windows. The final wheel was rebuilt and
installed into an isolated target before the final regression run.

On Ascend950PR_9579 device 2, H1/T16384/K513/KV65536 with default U:

| blockY | unionSize | Generic writer ms | Retained writer ms | Change |
|---:|---:|---:|---:|---:|
| 16 | 8 | 0.834 | 0.840 | +0.8% |
| 16 | 16 | 0.701 | 0.704 | +0.4% |
| 16 | 32 | 0.773 | 0.774 | +0.2% |
| 128 | 8 | 1.089 | 0.607 | -44.3% |
| 128 | 16 | 0.636 | 0.473 | -25.7% |
| 128 | 32 | 0.432 | 0.399 | -7.8% |

The baseline here is the first complete width-specialized generic writer;
the previous production package rejected widths 16/128. Values are medians
of six 50-call group means across two windows, using preloaded NPU metadata.
They are invocation event intervals, not isolated kernel duration.
Applying the block-level vector fill to width 16 regressed union16/32 by
6.7%/8.9% in this shape and was discarded. Width 16 retains the generic writer.

The width-8 captured model dump [16384,512], with the current logical block
appended (K513), remained bit-exact. Public-wrapper latency versus the stable
width-8 package was 0.8164 to 0.8161 ms for union8 and 0.8293 to 0.8490 ms for
union32. Additional width-8 synthetic controls ranged from -4.2% to +2.7%.
These shared-host measurements do not establish sub-percent changes.
There was no captured model dump for widths 16/128; those tests used explicitly
generated inputs at the corresponding granularity. Different widths can select
different token budgets even at the same K and are not model-quality comparisons.
