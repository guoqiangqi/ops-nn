# MaxPoolV3Grad Input Ranges

All 590 cases retain their names, shapes, attributes, tolerances, and other
fields. Only `input_data_ranges` changes. Ranges are assigned in a repeating
cycle within each dtype and named branch family (including SIMD scsk, bcsk,
and scbk), so special values do not replace ordinary finite coverage.

| Group | float32 | float16 | bfloat16 | Total |
| --- | ---: | ---: | ---: | ---: |
| Mixed signs | 38 | 29 | 24 | 91 |
| Positive | 37 | 26 | 16 | 79 |
| Negative | 36 | 22 | 13 | 71 |
| Small finite | 35 | 17 | 13 | 65 |
| Finite extrema | 33 | 16 | 13 | 62 |
| Tiny normal and subnormal | 27 | 11 | 11 | 49 |
| Signed zero | 25 | 11 | 11 | 47 |
| Positive infinity | 24 | 10 | 10 | 44 |
| Negative infinity | 22 | 10 | 10 | 42 |
| NaN | 19 | 9 | 9 | 37 |
| Total | 296 | 161 | 130 | 587 |

The 464 finite-only floating cases include exact dtype extrema, minimum normal
values, minimum positive subnormals, and both zero signs. Finite-extrema cases
use the full finite dtype range for `original_input`. Their `grad` also uses
that range when windows cannot overlap; overlapping cases use bounded finite
gradients to avoid accumulation overflow. The exact positive maxima are 65504
(float16), 3.3895313892515355e38 (bfloat16), and 3.4028234663852886e38 (float32).

The remaining three cases use the full signed integer dtype range for
`original_input`, with zero and +/-1 explicitly mixed in. The non-overlapping
int8 and int32 cases also use full-range gradients. The int16 k3s2 case has
at most four overlapping contributions, so its gradient range is
[-8191, 8191], including zero and +/-1.

TTK range syntax is `(min, max, *must_values)` for each input, in order
`(original_input, original_output, grad)`. The dummy `original_output` retains
`(0, 0)`; the golden selects maxima from `original_input` and does not use its
values. Special-value groups inject bare `inf`, `-inf`, or `nan` into BOTH
`original_input` and `grad`, alongside bounded finite random samples. TTK's
public range parser supports these tokens and preserves `-0.0`. Full symmetric
finite dtype ranges select TTK's exponential sampler; other nonconstant finite
bounds use uniform sampling. If infinity is used as an endpoint, TTK converts
it to a finite dtype bound for sampling and injects the original infinity.

Use `--seed 20261103` for reproducible TTK input generation; use another seed
to exercise different finite samples. Must-values are injection candidates:
empty tensors contain none, and tensors smaller than the candidate count can
contain only a sampled subset. Signed-zero and dummy ranges are constant apart
from zero-sign injection and therefore do not provide random finite variation.

The updated ranges passed all 590 NPU accuracy cases with seed 20261103 on
Ascend950. All 587 floating cases passed the configured TF provider checks;
the three integer cases additionally passed explicit remote output collection
and XPU-as-golden binary comparisons. Integer NPU, original golden, and remote
outputs matched exactly. All three runs exited 0. The configured TF provider
shares the golden's NumPy algorithm; this does not establish independent native
TensorFlow reference coverage. Full-run artifacts are under
`st_run_logs/new_ranges_full_verify/` in the development workspace. Earlier
old-range pass reports are not evidence for these updated inputs.

## Independent native PyTorch verification

`three_way.py` adds an independent CPU PyTorch reference rather than using
`ThirdPartyImpl` from `golden.py`. It checks all three pairs: NPU vs NumPy,
NPU vs native PyTorch, and NumPy vs native PyTorch. Both CPU references use
float64 accumulation; PyTorch supplies native `max_pool2d` indices, with a
validity-mask correction for all-negative-infinity windows at explicit padding.
The NumPy implementation vectorizes the original golden's scan across output
columns. For inputs up to 65,536 elements it additionally requires exact
agreement with the original golden, including NaN positions.

Integer outputs must match exactly. Floating comparisons check every element,
require matching NaN locations and infinity signs, and allow a forward error
bound based on the number and absolute sum of accumulated gradients, float32
accumulation, and destination rounding. The plugin writes the three mismatch
counts for each case to `MAX_POOL_REVIEW_RESULTS`. These are independent native
PyTorch **CPU** checks, not measurements of another accelerator, and do not use
the TTK remote XPU `cross_check` service.

Generate the 348 additional cases (144 randomized configurations plus channel,
kernel-area, overlap-batch, ceil-window, and integer boundaries):

```bash
python3 pooling/max_pool_v3_grad/tests/st/arch35/generate_generalization.py --seed 20261110
```

After building and privately installing the branch's `max_pool_v3_grad` package,
run from an isolated ops-test-kit checkout with `compare_context` support:

```bash
source /usr/local/Ascend/cann/set_env.sh
REVIEW_VENDOR=/path/to/private/install/vendors/maxpool_review_nn
source "$REVIEW_VENDOR/bin/set_env.bash"
export LD_LIBRARY_PATH="$REVIEW_VENDOR/op_proto/es/lib/linux/$(uname -m):$LD_LIBRARY_PATH"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MAX_POOL_REVIEW_RESULTS=/tmp/max_pool_v3_grad_pairs
python3 -m ttk kernel \
  -i /path/to/ops-nn/pooling/max_pool_v3_grad/tests/st/arch35/ttk_kernel_max_pool_v3_grad_generalization.csv \
  --plugin /path/to/ops-nn/pooling/max_pool_v3_grad/tests/st/arch35/three_way.py \
  -b=release -d=false --expect-impl-source=custom=maxpool_review_nn \
  --devices=6 --pc=2 --seed=20261110 --run=1 --warmup=false --task-prof=false \
  --dump-on-fail -o /tmp/max_pool_v3_grad_results.csv
```

Use the original 590-case CSV with the same plugin for the existing suite.
Change both the generator's seed and TTK's seed to vary shapes and values.
`ceil_mode` changes output sizes only for `CALCULATED`; `VALID` ignores it.
The `ceil_partial` cases require a retained partial final window, unlike the
older tests that only check dropping a window whose start lies outside input.
The named `neginf` cases explicitly fill every input value with `-inf` through
`customize_inputs`, because infinite CSV endpoints may be finite-clamped by
input generators.
