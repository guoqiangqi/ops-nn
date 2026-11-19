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

`ttk_kernel_max_pool_v3_grad_generalization.csv` contains 395 kernel ST cases
(348 existing plus 47 fixed coverage cases).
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


## NHWC integer SIMD validation (2026-11-17)

NHWC SIMD supports int8, uint8, int16, uint16, int32, and int64, as well as the
three floating dtypes. Integer gradients accumulate in their native dtype;
overflow wraps at that dtype's width. int64 values and maxima are never
converted through float32 or float64. The existing SIMT fallback still handles
empty tensors and shapes outside the SIMD capability limits.

`ttk_kernel_max_pool_v3_grad_simd_int64.csv` adds 26 fixed int64 cases. They cover
channel boundaries and tails around 16/32/64 lanes, values above 2^53 and 2^62,
signed extrema, all-minimum windows with padding, ties, overlapping accumulation
with overflow, global pooling, and big windows streamed by H or W. Real returned
tiling data confirms keys 275/787, including both H/W streaming paths with range
checks enabled and disabled, and output buffers sized for 8-byte values.

All four CSV files passed on real Ascend950PR devices using seed 20261117 and
`/data/d30048568/Ascend/cann-9.3.0`: 590 original ST + 395 generalization + 384
integer generalization + 26 int64 cases = **1395/1395 PASS**. The three original
CSV files retain their original cases, ranges, and tolerances.

The floating cases use cross-check against the float64 NumPy golden and an
independent TensorFlow 2.20.0 CPU reference. The TensorFlow implementation uses
native reductions and scatter accumulation; it does not call the NumPy golden.
All 419 integer cases additionally passed a second real-device run using
TensorFlow output as the golden with bitwise comparison. Thus integer coverage
includes both NPU/NumPy and NPU/TensorFlow equality, rather than only checking
that the reference provider can execute.

Full commands, CSV hashes, per-case results, and returned tiling data are in
`/tmp/maxpool_nhwc_verify_20261117/`. The final development report is
`validation/max_pool_v3_grad/nhwc_integer_20261117/report.md`. These results are
accuracy and path evidence on Ascend950PR; they do not claim device line coverage
or validation on other SoCs.


## Separate integer forward/backward kernels (2026-11-17)

The kernel entry selects `MaxPoolV3GradNHWCIntNameSpace` for integer dtypes.
The original float32, float16, and bfloat16 forward/backward implementations
are retained in the existing floating headers. The integer implementations
live in `max_pool_v3_grad_nhwc_int_small_kernel.h`,
`max_pool_v3_grad_nhwc_int_impl_gather.h`,
`max_pool_v3_grad_nhwc_int_big_kernel.h`, and
`max_pool_v3_grad_nhwc_int_impl_scatter.h`; their native gather, mask conversion,
index decoding, and scatter accumulation primitives live in
`max_pool_v3_grad_nhwc_int.h`.

Integer backward follows the floating implementation's C, WC, and HWC vector
layouts. Channels use at most 64 lanes for 8/16/32-bit values and 32 lanes for
int64, bounded by both value and int32 index capacity. WC/HWC vectors pack
windows separated by `ceil(kernel / stride)`; overlapping window phases run
in sequence so lanes cannot overwrite each other's contributions. Full groups,
remaining groups, and partial H/W windows are handled separately. Integer
values accumulate in their native dtype with wrapping overflow, and int64
values never pass through a floating dtype.

`ttk_kernel_max_pool_v3_grad_integer_parallel.csv` adds 24 fixed cases: each
of the six integer dtypes covers a C=65 tail, WC packing, HWC packing with
remaining H groups and partial H/W windows, and a smaller HWC tile. Inputs
and gradients include native integer extrema, exercising wrapping addition.
The actual NPU tiling confirms the required C/WC/HWC path for all 24 cases.

`ttk_kernel_max_pool_v3_grad_integer_minimum.csv` adds 18 cases covering each
integer dtype's minimum value with small windows, channel tails, and large
padded windows. Integer forward initialization uses the native dtype minimum
(signed minimum or unsigned zero); floating initialization retains `-inf`.
All-minimum windows select the first valid element so padding never receives
a gradient.

The 24 parallel cases, 18 minimum cases, and 26 int64 regressions passed all
68 NPU/CPU comparisons and all 68 real TensorFlow GPU comparisons using seed
20261117 and CANN 9.3.0. The GPU/CPU integer outputs were also checked exactly.
The full current ST set contains 1437 cases in six CSV files: 976 floating and
461 integer cases. The resumed functional run uses native TensorFlow on both
CPU and GPU, with NPU execution enabled and GPU performance collection disabled.
Its saved checkpoint contains 441 passing cases, including 74 integer cases
with exact CPU/GPU equality. The full run is still in progress; this checkpoint
does not establish full ST acceptance.
The earlier 1395-case validation above used TensorFlow CPU and remains scoped
to that reference device.

Use the existing global GPU bridge configuration and TensorFlow provider:

```bash
source /data/d30048568/ops-test-kit/ttk-bridge/activate-threeparty.sh
python3 -m ttk kernel -i <cases.csv-or-zip> \
  --plugin /data/d30048568/cann/code/ops-nn/pooling/max_pool_v3_grad/tests/assets/golden.py \
  --config /data/d30048568/ops-test-kit/ttk-bridge/ttk-gpu.yaml \
  --provider tf --compare cross_check
```

Set `ASCEND_CUSTOM_OPP_PATH` and the matching tiling/proto library paths to the
newly built package before running. Full development commands, package/source
hashes, NPU tiling evidence, and per-case results are under
`validation/max_pool_v3_grad/tf_cpu_gpu_functional_20261118/`. The earlier
temporary artifacts were lost when `/tmp` was cleared. The TF reference asserts
that its nonempty max reduction and gradient scatter execute on the requested
CPU or GPU device. The TF
reference widens 8/16-bit integers to int32 because TensorFlow lacks the needed
narrow-integer GPU kernels; the NPU integer computation retains its native dtype.
TTK forces integer comparisons to binary equality, so the run also collects
GPU outputs and checks GPU/CPU integer equality independently.


TensorFlow GPU execution enables `tf.config.experimental.enable_op_determinism()`
to make scatter accumulation reproducible. This preserves native GPU execution
while removing run-to-run atomic addition order changes in cancellation cases.
The CPU golden uses native TensorFlow reductions and scatter with float64
floating accumulation. The GPU reference uses float32 floating accumulation;
the existing L1 cross-check limits remain unchanged. The separate NumPy
implementation is retained for reference checks, and 72 CPU TensorFlow/NumPy
comparisons passed before the resumed full run. All integer results use binary
comparison, with a separate exact check of collected CPU and GPU outputs.

The current package was rebuilt with `/data/d30048568/Ascend/cann-9.3.0`.
After the repository formatter adjusted whitespace in shared headers, all nine
rebuilt device binaries were verified byte-for-byte against the installed
package used by this run. Commands, source hashes, per-case results, and the
resume checkpoint are saved in the persistent validation directory above.


## PR14419 integration validation (2026-11-18)

The integration retains PR14419's NCHW/NHWC SIMD templates and adds the latest
integer NHWC forward/backward implementation from PR12949. The main ST CSV
contains 598 cases, including PR14419's eight additional cases. Together with
the five regression CSV files, the current merged suite has **1445 cases**.

The final package passed **1445/1445** NPU functional comparisons against native
TensorFlow 2.20.0 CPU with seed 20261117 on Ascend950PR, using the user-local
CANN 9.3.0 installation. Integer comparisons require binary equality; floating
comparisons use the existing dtype-specific mixed tolerances. Performance
collection was disabled. This integration run does not establish GPU acceptance.

The initial full run exposed NCHW integer regressions. The merged code now
preserves the active index mask when narrowing SIMD lanes, bounds all narrow
integer gather/scatter buffers to the uint16 index range, and waits for output
DMA before forward inputs reuse the same UB storage. Empty-window tiles use
the corrected dtype-specific row stride. Two host regressions cover signed and
unsigned byte output tiles exceeding 65536 elements, including the large-stride
small-window case. The complete host suite passed **95/95** tests.

Reproduction commands, input CSV hashes, build logs, and per-case NPU tiling
and comparison results are saved in the development workspace at
`validation/pr14419_merge_20261118/`, including `all_st_final_result.csv`,
`all_st_final.log`, and `host_ut_final.log`.

## NHWC aligned-C big-window regressions (2026-11-19)

Big windows can use `TrySplitAlignC` when padding and overlapping windows are
absent. The aligned H/W tiles retain stride boundaries, and C tiles respect
the vector lane limit. The historical timeout guard is removed after real
device checks of this layout, including identical tile grids distributed
across one core and multiple cores. These checks do not establish the root
cause of the original historical timeout.

`ttk_kernel_max_pool_v3_grad_aligned_c.csv` adds six float32/int64 cases with
24x24, 28x28, and 60x60 windows. All target NHWC key 275 with aligned H/W tiles
and a forward input buffer smaller than the complete window, so they exercise
streaming with range checks disabled. The merged suite now has 1451 cases.
Host regressions assert the aligned tile layout for all nine supported dtypes
and actual window streaming for float32/int64. Diagnostic core overrides are
kept in the development validation workspace.
