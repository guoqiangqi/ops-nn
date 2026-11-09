# BNTrainingUpdate Three-Way Precision Validation

The changes were based on `d8e5af248` on `dev_cw_bn`. The cases come from
commit `19197f5628e01ef429da3ea69cef63d531866adc` on `main` in the specified
`dong-yanrong/operator_test_case` repository: 50 L0 cases and 610 L1 cases.
Case parameters, the Golden and Torch references, and comparison tolerances
retain their original values.

## Confirmed Issues and Fixes

- `BNTrainingUpdate_L1_rangebound_highpre_180`: the original coefficient
  residual compensation raised a coefficient by 1 ULP, overflowing a finite
  product. At seed 42, channel 14428, the coefficient changed from
  `4.1936427297955087e37` to `4.1936429833256287e37`, changing y from
  `3.3819788283874237e38` to Inf. Very large coefficients retain the original
  FP32 sqrt/div rounding order used in the three-way comparison, so
  compensation does not change nonfinite classifications.
- `BNTrainingUpdate_L1_302`: subtracting two large affine intermediate values
  amplified rounding errors and increased the error count for small results.
  The calculation uses `multiplier * (x - batch_mean) + offset` only when the
  absolute affine result is smaller than the absolute addend and the
  coefficient is not extremely large. Both the original affine result and the
  centered result are checked for finiteness. At seed 42, the small-value
  error count dropped from 35 to 0; the third-party count was 13.
- `BNTrainingUpdate_L1_rangebound_highpre_178`: centering introduces unnecessary
  subtraction rounding when x is much larger than batch_mean. Centering is
  enabled only for affine cancellation; other elements retain the original
  affine calculation. This prevents the three-way RMSE ratio from increasing
  from 1.0 to 1.514.
- `BNTrainingUpdate_L1_445`: the baseline passed at seed 42. The original case
  was retained for regression, and the final version passed at seeds 0, 1, 42,
  123, and 2026, as well as in dynamic mode.

Coefficient and normalization calculations retain the original handling of
extreme and nonfinite values. The temporary offset reuses the UB buffer left
available after input type conversion, without increasing the number or size
of tiling buffers.

## Validation Method

TTK GEIR compiles the operator online, with explicit options
`--compare cross_check --provider torch --golden-mode Promote --seed 42`.
Each case must have a successful Torch provider result and three-way PASS for
all five outputs. Mixed-tolerance results do not replace three-way acceptance.

CPU reference contract checks:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python3 -m unittest discover -s norm/bn_training_update/tests/assets -p 'test_golden*.py' -v
```

The focused precision regression retained two existing cases and added the
original 445, 180, 302, and 178 cases and four compact boundary cases:

```bash
python3 -m ttk geir \
  -i "$OPS_NN_ROOT/norm/bn_training_update/tests/st/arch35/ttk_geir_bn_training_update_precision.csv" \
  --plugin "$OPS_NN_ROOT/norm/bn_training_update/tests/assets/golden.py" \
  --compare cross_check --provider torch --golden-mode Promote --seed 42
```

## Acceptance Status

All 658 cases with standard resource requirements passed the three-way
comparison on the final kernel: 50 L0 cases and 608 L1 cases. All 10 focused
precision regression cases passed. Cases 445, 180, 302, and 178 passed with all
five random seeds and passed the dynamic-mode three-way comparison at seed 42.
All 14 CPU reference contract checks passed.
`BNTrainingUpdate_L1_upboundary_highpre_114` completed the three-way comparison
at its original size of 2^32 FP16 elements, with all five outputs passing.
The original cases therefore totaled 659/660 PASS: L0 50/50 and L1 609/610.

The requirement for all 660 cases to pass the three-way comparison has not
been met. `BNTrainingUpdate_L1_upboundary_highpre_118` declares inputs and
outputs totaling 176 GiB. The GE compilation summary confirms address reuse
for the mean and variance input/output pairs. However, a separate allocation
probe still requested 154618822656 bytes (144 GiB), causing `aclrtMalloc` to
return `Memory_Allocation_Failure(EL0004)` on a device with 128 GiB HBM.
The probe used the same shapes and types with zero-valued, virtually mapped
inputs solely to confirm the allocation limit; it is not a precision PASS.
The full original case still requires a compatible device with more memory
and a corresponding increase to the TTK HBM check limit. Resource-limited or
unexecuted cases must not be counted as PASS.

Local evidence directory: `/tmp/bn_reanalysis_20261107/`.
`original_case_summary.csv` covers all 660 original cases.
`verification_audit.json` checks per-output three-way metrics, Torch provider
status, case provenance, and source hashes. `allocation_probe_run.log` records
the actual GE memory allocation error for case 118.
