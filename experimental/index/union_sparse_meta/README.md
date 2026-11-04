# UnionSparseMeta

`UnionSparseMeta` fuses sparse-attention metadata preprocessing into one operator,
with an A2/A3 SIMD backend and an A5 SIMT backend.
It groups adjacent query rows, builds each group's sorted logical KV
block union, and writes a token-wise query membership bitmask.

Build, install, ACLNN, torch extension, Python and ATK instructions are in
[build_install_and_call.md](docs/build_install_and_call.md).
Width semantics, validation and performance are in
[block_y_extension.md](docs/block_y_extension.md).
Batch, prefix/effective lengths and wider seeded validation are described in
[generalization_validation.md](docs/generalization_validation.md).
The current shared merge architecture and three compiled resource layouts are
described in [arch22_unified_backend.md](docs/arch22_unified_backend.md).
Historical A2/A3 data flow, UB planning, exact integer dispatch and evidence requirements
are described in [arch22_backend.md](docs/arch22_backend.md). A3 compilation
does not establish A3 hardware precision or performance. Formal A2 validation,
performance windows, reproducible commands and remaining gaps are recorded in
[IMPLEMENTATION_VALIDATION_A2A3.md](docs/IMPLEMENTATION_VALIDATION_A2A3.md).
The subsequent A2 optimization, exact binary identities, performance windows,
rejected candidates and validation limits are recorded in
[a2_optimization_results_20261102.md](docs/a2_optimization_results_20261102.md).
The bounded Y128/K16 table specialization and its focused validation are in
[a2_small_k_table_20261103.md](docs/a2_small_k_table_20261103.md).

## Interface

```text
(unionSparseIdx, unionSparseCount, exactMask)
    = union_sparse_meta(
        sparse_idx,
        sparse_count,
        cu_sqlen_q,
        cu_sqlen_kv,
        seq_used_q=None,
        seq_used_kv=None,
        block_x=1,
        block_y=8,
        union_size=8,
        is_causal=True,
        max_union_sparse_count=0,
      )
```

- `sparse_idx`: `int32[kvN, T, K]`, sorted request-local logical block IDs with `-1` padding.
- `sparse_count`: `int32[kvN, T]`, valid selected-block count per query row.
- `cu_sqlen_q`, `cu_sqlen_kv`: 0-based `int32[B+1]` packed storage prefix sums.
- `seq_used_q`, `seq_used_kv`: optional independent `int32[B]` effective lengths.
  When supplied, each value must satisfy `0 <= seqUsed[b] <= cuSqlen` capacity;
  otherwise the corresponding prefix difference is used.
- `union_size`: 8, 16, or 32.
- `block_y`: 8 (default), 16, or 128 KV tokens per logical block. Input IDs
  must already use this granularity; changing the attribute does not rebin an
  existing dump. Each output token still has a 32-bit query membership mask.
- `max_union_sparse_count`: output union capacity. `0` selects the lossless default
  `min(union_size * K, maxLogicalBlocks)`.

Outputs are contiguous `int32` tensors:

- `union_sparse_idx[kvN, G, U]`, ascending unique block IDs padded with `-1`.
- `union_sparse_count[kvN, G]`.
- `exact_mask[kvN, G, U * block_y]`; bit `i` represents query slot `i` in the group.

Effective query/KV lengths come from `seqUsed` when supplied and from the
corresponding prefix differences otherwise. `cuSqlen` continues to define each
request's packed storage start. `G = sum_b ceil(effective_q_len[b] / union_size)`.
Groups never cross request boundaries.
Causal masking uses bottom-right alignment:

```text
kv_pos <= effective_kv_len - effective_q_len + q_local
```

## A5 execution

For all supported union sizes, one lane maps to one query row and a warp is
split into independent merge subgroups:

- `union_size=8`: four 8-lane subgroups per warp;
- `union_size=16`: two 16-lane subgroups per warp;
- `union_size=32`: one 32-lane subgroup per warp.

Width-specific `asc_shfl_xor` reductions find the next logical block and
`asc_ballot` constructs the query membership bits in one step. Subgroups write
all `block_y` token masks with a compile-time width specialization. Width 8
keeps the original writer. Width 16 uses a short subgroup-strided writer.
Width 128 fills uniformly allowed/masked blocks with `uint4` stores and evaluates
per-token causal masks only for boundary blocks.
The padding tail also uses `uint4` stores. This path has no per-entry UB atomic
operation or block-mask compaction.

On Ascend950PR, the 16384-query GBSA-like shape
`H=1,T=16384,K=513,U=2048,unionSize=8` changed from 4.60 ms to 0.38-0.40 ms.
The captured `[16384,512]` prefill dump with the same output footprint changed
from 5.06 ms to 0.82 ms; its larger average union (759.5 blocks/group) and less
regular block access explain the smaller speedup. Appending each token's current
region (`K=513`, closer to the GBSA call contract) measures 0.76-0.81 ms.

The model-like synthetic matrix also improved:

| Case | Before | After | Speedup |
|---|---:|---:|---:|
| P2, union16 | 5.408 ms | 0.686 ms | 7.9x |
| P3, union32 | 11.064 ms | 2.680 ms | 4.1x |
| P2e, union16 effective lengths | 2.305 ms | 0.365 ms | 6.3x |
| P3e, union32 effective lengths | 3.570 ms | 1.010 ms | 3.5x |

`union_size=16/32` use 512 threads. A 1024-thread variant regressed both P2 and
P3 and was not retained.

## Reference alignment

The common valid domain was checked against
`realliujiaxu/union_sparse_attn_mask@b6d224d517771834b907a93e8db2f2cc1148d369`.
For packed requests with sorted in-range sparse indices, the union, count, and
exact-mask outputs are bit-exact.

The current v1 contract intentionally differs in these unsupported or invalid
domains:

- v1 supports `union_size={8,16,32}` and causal masking only.
- Capacity below the static safe bound is rejected before launch.
- A sparse entry whose logical block is entirely beyond
  `ceil(effective_kv_len / block_y)` is ignored, including when seqUsedKv is
  omitted. The reference retains such a block in
  the union with an all-zero mask. v1 follows the approved Sheet2 contract and
  filters it so KV padding or stale indices cannot enter the union.

## Build

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --experimental --ops=union_sparse_meta \
  --soc=ascend950 --vendor_name=custom_nn -j40
```

Install the generated run package to an isolated directory, then source:

```bash
source <install>/vendors/custom_nn_nn/bin/set_env.bash
```

The ACLNN entry points are `aclnnUnionSparseMetaGetWorkspaceSize` and
`aclnnUnionSparseMeta`.

## PyTorch extension

```bash
bash build.sh --torch_extension --experimental \
  --ops=union_sparse_meta --vendor_name=custom -j40
```

The single-op wheel exports the entry point through `cann_ops_nn_custom`; when the
full `cann_ops_nn` package is installed, the same entry point is available under
that package.

## Verification

```bash
bash build.sh --run_example union_sparse_meta eager cust \
  --experimental --soc=ascend950 --vendor_name=custom_nn

python -m pytest -q tests/test_union_sparse_meta_npu.py
python -m pytest -q tests/ut/test_union_sparse_meta_reference.py
python tests/bench_union_sparse_meta.py --case P1
```

All outputs are integer metadata and are compared bit-for-bit.

## ATK

ATK 26.9+ can run the frozen integer accuracy and determinism/memory cases:

```bash
cd tests/atk
python gen_atk_union_sparse_meta.py --output-dir .

atk node --name npu_dut --backend npu --devices 0 --output_path ./out_acc \
  node --name cpu_reference --backend cpu --output_path ./out_acc \
  task -c ./atk_union_sparse_meta.json --task accuracy --bm_device cpu \
  -p ./executor_union_sparse_meta.py -s 0 -e 20 -sp --bind_cpu_type 0

atk node --name npu_dut --backend npu --devices 0 --output_path ./out_det \
  task -c ./atk_union_sparse_meta_mss.json \
  -p ./executor_union_sparse_meta.py \
  --task accuracy_dc --dc_loop_nums 50 -s 0 -e 6 -sp
```

At runtime, expose the isolated custom OPP, `cann_ops_nn`, and the bundled
`ninja` through `ASCEND_CUSTOM_OPP_PATH`, `PYTHONPATH`, and `PATH`. All ATK
comparisons use int32 binary consistency.
