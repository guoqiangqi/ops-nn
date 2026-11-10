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

## Generalization ST cases

`ttk_kernel_max_pool_v3_grad_generalization.csv` adds 348 kernel ST cases.
They cover channel alignment and tails, kernel areas around 128, overlap-batch
limits, asymmetric padding, retained partial ceil windows, ties, NaN/Inf,
signed zero, and integer fallback paths. The randomized cases use shape seed
20261110; set TTK's `--seed` option to reproduce input values.

Run these cases with the existing `tests/assets/golden.py` plugin.
For standalone NPU/golden checks, select TTK's dtype-specific `--compare mixed`
criterion so normal BF16 output rounding is accounted for.
Its input hook fills the named `general_*_neginf` cases entirely with `-inf`,
so infinite endpoint conversion cannot turn them into ordinary finite cases.
`ceil_mode` changes output sizes only for `CALCULATED`; `VALID` ignores it.
The `ceil_partial` cases retain a partial final window and guard against
missing implicit trailing padding in the NHWC path.
