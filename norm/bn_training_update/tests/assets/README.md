# Golden Validation

The Golden consumes the supplied `sum` and `square_sum`. It must not replace
them with statistics recomputed from `x`. The independent CPU contract tests
use 50-digit Python Decimal arithmetic and do not use device output as truth.

Run the CPU tests from the ops-nn root:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python3 -m unittest discover -s norm/bn_training_update/tests/assets -p 'test_golden*.py' -v
```

The numerical reference follows the Ascend910B implementation: multiply the
supplied statistics by the rounded reciprocal sample count, clamp negative
batch variance to zero, and use `sqrt(batch_variance + epsilon)` without an
absolute value. The clamped variance feeds both the batch output and the
running variance update. The arch35 empty-batch extension returns empty y,
NaN running statistics and zero batch statistics. Otherwise y is cast directly
to the input array dtype without explicit saturation or NaN replacement.

TTK Promote must supply `original_input_dtypes` in addition to its promoted
`input_dtypes`, preserving the existing metadata contract. Promote uses FP64
arithmetic; the promoted array dtype determines the dtype of reference y.

For the tested TTK 3.0.0 checkout, `ttk_original_input_dtypes.patch` implements
this metadata handoff. Apply it from the TTK repository root with
`git apply --unidiff-zero` after checking `git apply --unidiff-zero --check`.
The patch leaves promoted inputs and the
existing dtype metadata unchanged. It only adds the original dtype metadata
to custom Golden calls. This local dependency change must be retained when
recreating the test environment.

Run GEIR with the operator package environment loaded, `--plugin` pointing to
this directory, and `--compare cross_check`. The declared PyTorch third-party
implementation independently consumes all seven inputs at device arithmetic
precision; the Golden uses FP64 in Promote mode. Neither implementation calls
the other. Pass results do not by themselves establish Golden correctness.
