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

`ttk_kernel_max_pool_v3_grad_generalization.csv` contains 987 kernel ST cases
(395 existing branch cases plus 592 additions for all nine declared dtypes).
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

### Coverage contracts for the new NHWC implementation

The `general_cov_*` cases are fixed branch targets, independent of random
shape selection. Their `remark` column names the expected path conditions.
Each expected path is checked against the actual tiling data returned by
real NPU ST; a passing accuracy result alone is insufficient. The float32-only
backward packing branches have
separate cases because float16/bfloat16 deliberately use `SingleLineProcessVF`.

| New code path | Fixed case suffix / representative case | Required tiling condition |
| --- | --- | --- |
| `MultiNcGather` main loop and N tail | `multinc_main_full`, `multinc_main_tail` | N tile exceeds one SIMD batch; the latter has an N tail |
| `MultiRowGather` full/tail H batches | `multi_row_full`, `multi_row_tail` | W*C <= 64 < H*W*C; H batch has zero/nonzero remainder |
| `SingleRowGather` full W batches | `single_row_full` | W*C > 64; multiple full W batches |
| `ChunkCGather` and C tails | existing `general_float32_c65_ties` and channel boundary cases | Global C exceeds half a vector; include full and tail C chunks |
| Big kernel without splitting | `global_big` | Entire valid pooling window fits the forward buffer |
| Big kernel split by H | `big_splith` | A row fits, but the entire window exceeds the forward buffer |
| Big kernel split by W | `big_splitw` | One row exceeds the forward buffer |
| Streaming with range checks disabled | `general_cov_float32_big_splith_no_check`, `general_cov_float32_big_splitw_no_check` | Key 275, whole H/W tiles, and H/W streaming buffer conditions |
| `MultipleLineWProcessVF` | `general_cov_float32_bwd_mlw` | 17 concurrent W windows with C=4 exceed 64 lanes |
| `MultipleLineHwProcessVF` | `general_cov_float32_bwd_mlhw` | 16 W groups and 2 H groups fit 32 index pairs |
| `CompensatedGatherProcessVF` | `general_cov_float32_big_splith` | Big kernel with H/W overlap-batch product >= 16 |
| No-window output tiles | existing gap/ceil cases, including `general_float32_k1x128_c3` | A tile has zero intersecting pooled windows |
| N adjustment after UB limit | `adjust_n_ub_221`, `adjust_n_ub_253` | Per-plane UB pressure first limits N, then multi-core adjustment reduces it |
| Aligned / unaligned H adjustment | `adjust_h_aligned`, `adjust_h_unaligned` | Both range-check template choices and H splitting |
| C search rejection / W shrinking | `c_binary_ub`, `ub_w_shrink` | Larger C candidate exceeds UB; final buffers fit after C/W fallback |
| Fast-path capability fallback | `ub_fallback`, `empty_n`, `empty_grad` | SIMD rejects unsupported buffer/empty dimensions and selects SIMT |
| Global pooling | `global_small`, `global_big` | Covers both small and big kernel selection |

The three floating dtypes each have deterministic no-range-check cases,
streaming H/W split cases, gather batch/tail cases, and empty/UB fallback cases.
These accuracy CSV cases exercise legal inputs and the supported computation
paths; invalid platform/attribute rejection code is outside their scope.

Coverage must be checked from the returned tiling data, rather than case names
or a passing accuracy result alone.
The kernel paths above were checked against real NPU tiling and source branch
conditions; this is path evidence, not an instrumented device line-coverage
measurement.

The final CSV has 395 cases: a 393-case full run plus two additional no-check
streaming cases all passed on Ascend950PR (seed 20261110). Their recorded
shapes, attributes, dtypes, and ranges match the committed CSV. All 47 fixed
cases satisfied the path conditions in `remark`; H/W streaming and compensated
gather were each exercised with both range-check template choices. The 47 new
cases also passed independent NumPy / native PyTorch CPU / NPU comparisons.
These counts and path checks come from CSV executions, not host UT coverage.


## All-dtype extension (2026-11-12)

The four tensor parameters in `op_host/max_pool_v3_grad_def.cpp` share nine
supported dtypes. All input/output tensors use the same declared dtype.
The extension preserves the previous 395 cases and adds 64 common cases per
dtype, plus 16 float16/bfloat16 buffer and whole-window branch targets.

| Dtype | Total cases | Added cases |
| --- | ---: | ---: |
| float32 | 201 | 64 |
| float16 | 198 | 72 |
| bfloat16 | 198 | 72 |
| int8 | 65 | 64 |
| uint8 | 65 | 64 |
| int16 | 65 | 64 |
| uint16 | 65 | 64 |
| int32 | 65 | 64 |
| int64 | 65 | 64 |
| Total | 987 | 592 |

Each dtype has the same fixed boundaries and seeded random shapes in both
NCHW and NHWC. These include SAME/VALID/CALCULATED, asymmetric pads, retained
partial ceil windows, dropped trailing ceil windows, VALID ignoring ceil,
stride gaps, ties, global pooling, kernel areas 127/128/129, overlap products
255/256, and empty N/C/H/W/grad. Integer identity cases inject exact input and
gradient dtype extrema; ordering cases use adjacent integers (above 2**53 for
int64). The injection hook retains integer arithmetic throughout. Ordinary
integer ranges stay inside the dtype; unsigned data never requests negatives.
The integer comparisons include destination dtype wrapping after accumulation.

Integer dtypes intentionally reject NHWC SIMD and use SIMT. Each integer dtype
must hit keys 258/274 (NCHW/NHWC int32 indices) and keys 2/18 (int64 indices).
The int64-index targets have N=0 and a 65536*65536 spatial plane: they verify
host selection and device early return without allocating a huge tensor.
They do not establish coverage of nonempty uint64 index loops. Host UT remains
the check for invalid-input rejection and allocation-size overflow branches.
The floating dtypes additionally retain gather/chunk, H/W streaming with range
checks, full/tail, range-check template choices, and host C/W buffer search cases.
For float16/bfloat16, double-buffered forward window bytes equal float32 output
bytes after channel alignment. When a whole output tile fits, its valid forward
window also fits; no-check H/W streaming splits are therefore unreachable.
Their no-check big-kernel cases check the reachable whole-window branch.
Float32 has independent no-check H/W streaming cases. Float32-only
backward packing/compensation branches are checked on float32; half/bfloat16
use their supported SingleLineProcessVF branch.

Regenerate additions reproducibly from the existing branch cases:

```bash
python pooling/max_pool_v3_grad/tests/st/arch35/extend_dtype_cases.py --seed 20261112
```

`three_way.py` independently checks NPU, NumPy and native PyTorch CPU outputs
on the same inputs. All three pairs are compared. Integers require exact
matches; floating results use per-element accumulation/rounding bounds and
matching NaN locations/infinity signs. The original golden is also checked on
small inputs. The plugin writes one JSON per case to `MAX_POOL_REVIEW_RESULTS`.
This is independent CPU three-way accuracy validation, without a remote XPU
service. The old `golden.py` TensorFlow provider shares its NumPy algorithm.

Reproduce on a machine with TTK, TensorFlow, NumPy and CPU PyTorch installed.
Set `OPS_NN_ROOT`, source the desired CANN environment and the private operator
package's `bin/set_env.bash`, and run from the TTK checkout root (required for
its compiler output/cache paths):

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export MAX_POOL_REVIEW_RESULTS="$OPS_NN_ROOT/validation/max_pool_v3_grad/dtype_20261112/pairs"
python -m ttk kernel \
  -i "$OPS_NN_ROOT/pooling/max_pool_v3_grad/tests/st/arch35/ttk_kernel_max_pool_v3_grad_generalization.csv" \
  --plugin "$OPS_NN_ROOT/pooling/max_pool_v3_grad/tests/st/arch35/three_way.py" \
  --expect-impl-source custom=maxpool_review_nn \
  -b -d false --devices 5,7 --pc 2 --run 1 --warmup false --seed 20261112 \
  --task-prof false \
  -o "$OPS_NN_ROOT/validation/max_pool_v3_grad/dtype_20261112/full.csv"
python "$OPS_NN_ROOT/pooling/max_pool_v3_grad/tests/st/arch35/audit_three_way.py" \
  --results "$OPS_NN_ROOT/validation/max_pool_v3_grad/dtype_20261112/full.csv" \
  --pairs "$MAX_POOL_REVIEW_RESULTS" \
  --output "$OPS_NN_ROOT/validation/max_pool_v3_grad/dtype_20261112/audit.json"
```

`audit_three_way.py` requires every formal CSV case to execute, exact agreement
of recorded input fields, passing NPU/memory/accuracy statuses, all independent
pair records, and actual tiling keys/path guards. It also requires a per-dtype
path matrix, rather than deriving coverage from testcase names. The path
witnesses come from runtime tiling and kernel source conditions; they are not
instrumented device line-coverage measurements.


The final 2026-11-12 run and targeted reruns passed **987/987** unique cases on
Ascend950PR devices 5/7 with input seed 20261112. All three pair mismatch counts
are zero across 92,535,077 output elements. Every fixed path guard and the
per-dtype path matrix passed against real returned binary tiling. The selected
private package kernel sources match the current operator sources byte for
byte; its tiling library hash and Python/reference versions are recorded in
[dtype_validation_summary.json](dtype_validation_summary.json).

The first full attempt recorded one `ACL_ERROR_RT_VECTOR_CORE_TIMEOUT` on
device 5 for `general_random_20261110_141`, with no numerical output. An isolated
retry on device 7 passed; a subsequent serial run with three kernel executions
also passed, together with the case that had waited for the device lock. The
cause of the first timeout is not established. Initial failure logs remain in
`validation/max_pool_v3_grad/dtype_20261112/full.log`.

The final results combine the full run, 28 targeted checks of finalized dtype
cases, and the serial repeats. `final.csv`, `merged_pairs/`, `audit.json`, and
`aggregation_manifest.json` under that validation directory preserve the exact
final-case records, independent comparisons, path witnesses, and source run for
each row. The raw first full CSV is retained separately and must not be treated
as the final CSV after the half-precision path-target adjustments.
