# Golden Validation

The Golden consumes the supplied `sum` and `square_sum`. It must not replace
them with statistics recomputed from `x`. The independent CPU contract tests
use 50-digit Python Decimal arithmetic and do not use device output as truth.

Run the CPU tests from the ops-nn root:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python3 -m unittest discover -s norm/bn_training_update/tests/assets -p 'test_golden*.py' -v
```

TTK Promote must supply `original_input_dtypes` in addition to its promoted
`input_dtypes`. The original dtype determines FP16 saturation and NaN-to-zero
semantics; the promoted array dtype determines the precision of reference y.
Without that metadata the Golden rejects Promote rather than guessing between
original FP16 and BF16 inputs, which both promote to FP32.

For the tested TTK 3.0.0 checkout, `ttk_original_input_dtypes.patch` implements
this metadata handoff. Apply it from the TTK repository root with `git apply`
after checking `git apply --check`. The patch leaves promoted inputs and the
existing dtype metadata unchanged. It only adds the original dtype metadata
to custom Golden calls. This local dependency change must be retained when
recreating the test environment.

Run GEIR with the operator package environment loaded, `--plugin` pointing to
this directory, and `--compare cross_check`. The declared PyTorch third-party
implementation independently consumes all seven inputs at device arithmetic
precision; the Golden uses FP64 in Promote mode. Neither implementation calls
the other. Pass results do not by themselves establish Golden correctness.
