# ThresholdBackward ACLNN Golden Host Regression

With CPU PyTorch and NumPy installed, run from the repository root:

```bash
python3 activation/threshold_grad_v2_d/tests/host/test_aclnn_golden_selection.py
```

The tests import the complete actual `tests/assets/golden.py`, call its registered
ACLNN entrypoint directly, and use independent CPU ATen `threshold_backward` as
the reference. The TTK converter is imported only when the actual kernel entrypoint
is called. This regression does not call that entrypoint, require TTK, or mock or
replace the converter.

Six test methods make 238 golden calls:

- 78 non-finite-gradient and scalar calls cover masked/retained Inf and NaN,
  signed zero, threshold boundaries, broadcasting, noncontiguous views,
  eight-dimensional inputs, and Tensor thresholds for FP16, BF16, and FP32.
- 144 ordinary calls cover the three floating types plus INT8, UINT8, and INT32,
  two seeds, three integer thresholds, and vectors, matrices, eight-dimensional
  inputs, and empty tensors.
- Eight INT64 controls use only threshold=0, matching the public API's regbase
  restriction. They do not extend support to nonzero thresholds or non-regbase.
- Six NaN-self calls verify Select semantics: `self <= threshold ? 0 : gradOutput`;
  NaN self retains the gradient.
- Two low-precision decimal-threshold calls use 0.8 to verify FP32 comparison
  boundaries for FP16 and BF16.

Checks cover the return container, shape, dtype, device, signed zero, and unchanged
bytes of inputs and the preallocated output. Low-precision self and floating
thresholds use FP32 comparison; the result retains gradOutput's dtype.

For regbase FP16/BF16/FP32 zero thresholds, ACLNN dispatch uses ThresholdGradV2,
whose current upstream implementation already uses Select. This avoids masked
Inf/NaN gradients becoming NaN through ReluGrad arch35 multiplication masking.
Regbase FP16/BF16 features, gradients, and thresholds use FP32 comparison before
the result is cast back. Integer zero-threshold and non-regbase dispatch retain
current upstream behavior.

This Host regression does not validate C++ UT, regbase device branches, native
builds, or kernel performance. Consult the corresponding native gates, CI, and
runs on matching device architectures for those results.

## Run the Production NPU Regression

Before ThresholdGradV2, regbase FP16/BF16 features and gradients are promoted to
FP32. The threshold retains FP32 comparison precision, and the result is converted
back to the original dtype, avoiding premature rounding of decimal thresholds.
Integer zero thresholds still use ReluGrad; INT64 nonzero-threshold support is
not expanded.

Build an operator package with kernel binaries for the matching architecture using
the repository's official options (`--jit` packages do not contain kernel binaries).
In the same shell, source CANN and set `ASCEND_CUSTOM_OPP_PATH` to the built vendor
directory. Install matching real PyTorch/torch_npu, then run from the repository root:

```bash
python3 activation/threshold_grad_v2_d/tests/smoke/test_aclnn_precision.py \
  --opapi-library /path/to/vendor/op_api/lib/libcust_opapi.so \
  --report /path/to/precision-report.json
```

This regression calls the actual two-phase ACLNN API through an explicit library
handle and verifies that symbols come from that library. It does not substitute
torch_npu's bundled operator for the implementation under test. The 19 groups cover
decimal and negative floating thresholds, masking of non-finite gradients, NaN
features, signed zero, and integer zero thresholds, with CPU ATen as an independent
reference. Record the actual CANN, chip, PyTorch/torch_npu versions and the library
SHA256 from the report. This entrypoint requires a real NPU, is outside the default
Host pre-commit regression, and does not validate all architectures or performance.
