# BNTrainingUpdate Validation of the Two Reported Cases

This validation covers only `BNTrainingUpdate_L1_021` and
`BNTrainingUpdate_L1_rangebound_highpre_148`; it does not run the full L0/L1
suite. The cases come from commit
`19197f5628e01ef429da3ea69cef63d531866adc` on `main` in the specified
`dong-yanrong/operator_test_case` repository. The focused CSV
`../st/arch35/ttk_geir_bn_training_update_targets.csv` preserves all parameters
of both original cases.

## Root Causes and Fixes

- `L1_021`: square_sum is negative. The original kernel returned negative batch
  variance directly and took the square root of the absolute value of
  `variance + epsilon`; it also saturated FP16 output. At seed 42, all 1490802
  batch variance channels exceeded tolerance, and the nonfinite classifications
  of the running variance and y also failed. The fix clamps batch variance to
  zero before using it for normalization, the running variance update, and
  batch variance output. y is converted directly to the input type, preserving
  Inf/NaN.
- `rangebound_highpre_148`: the two FP32 sqrt/div rounding steps shifted the
  multiplier by approximately 1 ULP, which was amplified when x was at the
  FP32 maximum. At seed 57, the original kernel's three-way RMSE ratio for y
  was `2.1050227299617665`, exceeding the limit of `1.5`. Compensating the
  coefficient using FMA residuals for sqrt and division reduced the ratio to
  `1.006729184924911`. Very large coefficients and nonfinite values retain
  their original FP32 arithmetic classifications.

The Golden in the original directory forced FP32 computation, used an
absolute value before sqrt, and saturated FP16 output. It has been synchronized
with the reference adaptation in the working branch that follows the CANN
dynamic implementation: NumPy uses FP64 in Promote mode, while the independent
Torch reference uses FP32. Comparison criteria and thresholds are unchanged.
The local native reference is CANN 9.1.0's
`opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/bn_training_update.py`.

## Validation Results

Using TTK GEIR on Ascend950PR with
`--compare cross_check --provider torch --golden-mode Promote`, both cases
passed all five outputs at seeds 42 and 57. The Torch provider status was also
PASS in each case. At seed 42, case 148's RMSE ratio was `1.0332059779846603`.
All 14 reference contract tests in the original directory passed. The baseline
and fixed versions used separate compilation caches to avoid loading old
kernel binaries.

Local evidence directory: `/tmp/bn_accuracy_20261109/`.
`baseline_targets_retry.csv` and `baseline_148_seed57.csv` contain the original
kernel's reproduction results. `fixed_targets_fresh.csv` and
`fixed_seed57.csv` contain the fixed kernel's device results.
`target_validation.json` checks the three-way metrics for all five outputs,
Torch status, original case parameters, and source hashes. The source was
synchronized to the user-specified `/data/d30048568/cann/code/ops-nn/` directory.

## Exact-Cancellation Fix After Feedback from Another Machine

Although `L1_021` previously passed at seed 42, y still had one small-value
error. Passing a few seeds therefore did not establish that the boundary case
was resolved. Further analysis showed that when `x == batch_mean` and the
coefficient is large, both FP32 and FP64 affine calculations can lose offset
and return zero, whereas the centered calculation restores that offset.
Checking only that the coefficient is below `2^64` and the result is finite
does not prevent this difference.

A stable reproduction within the original case's value ranges uses NCHW
`(2, 1, 2, 2)`, x = 1.25, sum = 10, square_sum = -0.001, scale = -1, and
offset = -0.5, with the original epsilon. All eight y values from the previous
kernel were -0.5, while the FP64 Golden and Torch returned zero. The three-way
small-value error count ratio was 8, exceeding the threshold of 2.

The fix retains the original affine result when x equals batch_mean exactly
and offset is small enough to be lost through rounding in the FP64 affine
addend. Other cancellation cases continue to use the centered calculation.
The Golden, Torch reference, and comparison thresholds are unchanged. The
precision CSV adds stable NCHW and NHWC reproductions and a case checking that
offset is preserved for smaller coefficients.

After the fix, the original `L1_021` passed the three-way comparison for all
five outputs with static seeds 42 and 123 and dynamic seed 42, with zero
small-value errors in y. All 13 related precision regression cases passed.
Dynamic tests of the original case and the three added regressions also
passed. The full L0/L1 suite was not run.

Evidence for this reproduction and validation is in
`/tmp/bn_021_cross_machine_b798zcct/`. `verification.json` audits the original
parameters, source hashes, Torch status, and all per-output metrics. Whether
the failure reported on the other machine has the same cause still requires
comparison of its exact command and failure metrics.
