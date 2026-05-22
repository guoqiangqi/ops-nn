# TTK Test Artifacts — FakeQuantWithMinMaxVarsPerChannel

TTK (ops-test-kit) golden function + kernel-level test cases. The canonical
copies live in the ops-test-kit repo; these are mirrored here so they ship with
the operator and can be re-synced.

## Files

- `fake_quant_with_min_max_vars_per_channel_golden.py` — numpy reference. Mirrors
  the kernel's fp32 VF compute order (DESIGN v2.2 §3.5.5): `scale_safe`
  bookkeeping for divide-by-zero, TF-style `floor(x + 0.5)` rounding,
  `bool_both_zero` masking for `|min|+|max| == 0` channels. Exposes
  `__golden__["kernel"]["fake_quant_with_min_max_vars_per_channel"]` for TTK
  plugin discovery.
- `fake_quant_with_min_max_vars_per_channel.csv` — 33 kernel-level cases:
  - L0 baselines: 1D/2D/3D/4D/6D shapes with `num_bits=8`.
  - `num_bits` sweep: 2 / 4 / 8 / 16; `narrow_range=True` for 2-bit and 8-bit.
  - Tiling branch coverage: small/large C, unaligned C (7, 31, 65, 1023),
    NDDMA candidate (C=8), `blockAxis` competition (huge N vs huge C).
  - Numerical edges: all-clamp, symmetric/negative-only/positive-only ranges,
    wide/tight dynamic range, single row, empty tensor, C=1 degenerate.

## Sync

```bash
# Push from operator -> ttk repo
cp fake_quant_with_min_max_vars_per_channel_golden.py /home/tianye/ops-test-kit/
cp fake_quant_with_min_max_vars_per_channel.csv \
   /home/tianye/ops-test-kit/examples/case_store/kernel/
```

## Self-test

```bash
# Golden numerical correctness (cross-checks against TBE-style reference)
python3 /tmp/fqmm_selftest.py

# CSV end-to-end (random inputs per case, validate no NaN/Inf, shape/dtype)
python3 /tmp/fqmm_csv_e2e.py
```
