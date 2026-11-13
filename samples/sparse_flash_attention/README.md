# Sparse Flash Attention (QSFA based)

This replaces the previous SFA implementation. The kernel is identical to the experimental version validated in `08_sfa_qsfa_rebase` (32/32 ASC precision cases passed).

Current supported stage: N64/N128, FP16/BF16, BSND/TND Q, PA_BSND KV, separate 512 NoPE and 64 RoPE inputs, sparse mode 0/3, optional sinks and max/sum outputs. Other head counts are rejected. Internal Q/K storage remains merged 576; PA preprocessing is inside the same kernel and rewinds its UB before the main loop. Sparse indices must obey the ASC visible-mask contract; no extra filtering/compaction is performed.

Entry: `samples/sparse_flash_attention/sparse_flash_attention.py::sparse_flash_attention`.
Tests use the unchanged ASC golden and comparator. Set `SFA_ASC_GOLDEN_DIR` to the ASC `attention/sparse_flash_attention/tests/pytest` directory, and `SFA_TEST_OUTPUT_DIR` to an experiment directory for results.

Run in the zwh_dsl container after sourcing CANN and activating zwh_2, from the repository root:

```bash
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 64 --case suite
python test/sparse_flash_attention/test_sparse_flash_attention.py --heads 128 --case suite
python -m pytest test/sparse_flash_attention/test_sparse_flash_attention.py -q
```

Additional CLI cases: extended, wide_span, kv128k. PA controls: SFA_PA_MODE, SFA_PA_OFFSET_WIDTH, SFA_PA_WINDOW. Prior experimental precision results are not performance measurements. See the experiment record for all 32 cases and buffer details.
