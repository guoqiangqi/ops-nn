# BNTrainingUpdate three-party validation

Acceptance uses TTK `cross_check` with the existing `torch` provider,
`BnTrainingUpdateThirdParty`, and the FP64 Promote Golden. The Torch
implementation independently consumes all seven inputs. It is not modified
to follow device results. Its contract also matches the installed Ascend910B
dynamic implementation: rounded reciprocal multiplication, nonnegative batch
variance, `sqrt(variance + epsilon)` without an absolute value, and direct y
casting without FP16 saturation or NaN replacement.

The clamped variance feeds y, the returned batch variance, and the running
variance update. The kernel uses correctly rounded square root and division;
its existing coefficient residual correction limits rounding before affine
cancellation. Finite normalization uses the centered expression
`multiplier * (x - batch_mean) + offset` to avoid cancellation against a
rounded affine addend; extreme and nonfinite lanes retain the original
affine evaluation. Empty batches retain the arch35 extension (empty y, NaN running
statistics and zero batch statistics); C=0 is rejected.

Run the independent Decimal and Torch contract checks from the ops-nn root:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python3 -m unittest discover -s norm/bn_training_update/tests/assets -p 'test_golden*.py' -v
```

After loading the operator package and starting the machine's Torch XPU server,
run from the unmodified TTK checkout:

```bash
python3 -m ttk geir \
  -i "$OPS_NN_ROOT/norm/bn_training_update/tests/st/arch35/ttk_geir_bn_training_update_precision.csv" \
  --plugin "$OPS_NN_ROOT/norm/bn_training_update/tests/assets/golden.py" \
  --compare cross_check --provider torch --golden-mode Promote --seed 42 --devices 4 --pc 1
```

Verify provider PASS and cross_check PASS for all five outputs. Mixed results
are diagnostic only and do not establish three-party acceptance. The Golden
works with standard TTK metadata and requires no local framework patch.
The CSV retains the original two target cases, fourteen additional LongTail
regressions, four compact boundary cases, and the two existing precision
regressions without relaxing input parameters or tolerances.

The infer-shape entry and success logs use the `runtime2.0` marker as requested.
With seed=42 the original `BNTrainingUpdate_L1_445` failure has not been
reproduced; its original input ranges and shape remain covered by regression.
