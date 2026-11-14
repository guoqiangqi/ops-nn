# Sparse Flash Attention (QSFA based)

This replaces the previous SFA implementation. The initial N64/N128 implementation passed 32/32 ASC precision cases in `08_sfa_qsfa_rebase`. The current optimized baseline is experiment `15_reduce_gather_unroll`, variant A.

Current supported stage: N64/N96/N128, FP16/BF16, BSND/TND Q, PA_BSND KV, separate 512 NoPE and 64 RoPE inputs, sparse mode 0/3, optional sinks and max/sum outputs. Other head counts are rejected. Internal Q/K storage remains merged 576; PA preprocessing is inside the same kernel and rewinds its UB before the main loop. Sparse indices must obey the ASC visible-mask contract; no extra filtering/compaction is performed.

Entry: `samples/sparse_flash_attention/sparse_flash_attention.py::sparse_flash_attention`.
Tests use the unchanged ASC golden and comparator. Set `SFA_ASC_GOLDEN_DIR` to the ASC `attention/sparse_flash_attention/tests/pytest` directory, and `SFA_TEST_OUTPUT_DIR` to an experiment directory for results.

Run in the zwh_dsl container after sourcing CANN and activating zwh_2, from the repository root:

```bash
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 64 --case suite
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 128 --case suite
python -m pytest test/sparse_flash_attention/test_sparse_flash_attention.py -q
```

Additional CLI cases: extended, wide_span, kv128k. PA controls: SFA_PA_MODE, SFA_PA_OFFSET_WIDTH, SFA_PA_WINDOW. Prior experimental precision results are not performance measurements. See the experiment record for all 32 cases and buffer details.

N96 keeps QSFA 2x48 head grouping, uses three `[16,576]` BF16 raw slots and two `[36,17,16]` BF16 NZ output slots, and disables cross-tile raw prefetch. Gather handles four tokens (two pairs) per runtime chunk to reduce instruction-cache pressure. V0 processes 16 rows per call.

On Ascend950DT_9584 with weekly.20261112.01, the optimized N96 BF16 baseline measured 53.5075 us mean Task Duration and 0.61% AIV icache miss for B1/S1=8/S2=131072/K2048/page128, TND Q + PA KV, mode0, sinks/max+sum enabled. Sampling: 10 warmups and 10 measured calls, each preceded by 8 GB zero-fill. Six targeted cases and the exact benchmark output passed unchanged ASC golden/comparator. These measurements retain all GM-to-UB transfers and both NoPE/RoPE PA address computations; ablation experiments are excluded.
