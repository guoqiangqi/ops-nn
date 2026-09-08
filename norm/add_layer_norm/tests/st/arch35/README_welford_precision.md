# Welford precision regression on Ascend 950

`ttk_welford_precision.csv` covers the extreme constant input reported in
PR #8736, positive and negative constants, random inputs, mixed FP32/BF16,
FP16, BF16, and the shared InplaceAddLayerNorm implementation.
The aligned negative extreme records a known remaining precision failure
with the BatchNormV3-style scaling alone. Mixed-input and inplace random cases use
positive addends in [0.1, 1] to isolate normalization from cancellation in
the optional addition output; the FP64 reference and precision thresholds
remain unchanged.

Build and install a package containing `add_layer_norm,inplace_add_layer_norm`
for `ascend950`, source the CANN environment, and run from an ops-test-kit
checkout (set `OPS_NN` to this repository):

```bash
python3 -m ttk kernel \
  -i "$OPS_NN/norm/add_layer_norm/tests/st/arch35/ttk_welford_precision.csv" \
  -b=release -d=false \
  --plugin "$OPS_NN/norm/add_layer_norm/tests/assets/welford_precision_golden.py" \
  --seed 42 --dump-on-fail --dump-format npy --single-log \
  -o welford_precision_results.csv
```

Verify the TTK log loads the installed test vendor. Check `BIN_GOLD` for
every enabled output, not only the process exit code. The original case has
`additional_output=false`, so its fourth output is intentionally suppressed.
The other cases compare all four outputs against the FP64 reference.

With `colsPerLoop=3520`, the mixed-input shapes 17600, 17728, 19200 and
20000 select aligned finalize and non-aligned situations 2, 3 and 1,
respectively. Confirm the actual tiling when changing the host implementation
or platform; these branch selections depend on the tiling result.
