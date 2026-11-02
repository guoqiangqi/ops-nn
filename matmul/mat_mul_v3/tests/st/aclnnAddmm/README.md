# Addmm scalar coefficient qualification

```sh
CANN_RUN_NPU_TESTS=1 CANN_TEST_OPAPI_LIBRARY=/absolute/path/to/libopapi.so \
  python3 -m unittest discover -s matmul/mat_mul_v3/tests/st/aclnnAddmm -p 'test_*.py' -v
```

The library path must select the PR-built artifact; retain its printed SHA-256.
The suite reads numerical outputs after executing/synchronizing the native APIs.
It covers exact-zero NaN suppression, small nonzero coefficients, FP32 nextafter(1)
for full 2D bias and aliased output, and true FRACTAL_NZ FP16 storage with exact
zero and the minimum representable FP16 subnormal beta (both signs).

Required owner qualification before readiness:

- Capture branch/kernel traces for FMM on 950 (DAV_3510, required 1:2 core ratio)
  with alpha=beta=1 and nextafter(1) controls. Full-bias numerical success on 910B3
  is not FMM evidence: the source dispatches FMM only on DAV_3510.
- Capture GemmV3 eligibility and fallback for aliased FP32 output on a supported
  platform. Numerical equality alone does not identify the executed route.
- Decide scalar precision: the graph routes using ToDouble but Muls receives
  ToFloat and FP16 intermediates may narrow further. Nov 1 WeightNZ beta=1e-8
  returned zero instead of the higher-precision reference 1.0252e-5. This failure
  remains unresolved; the representable-subnormal control is additional evidence,
  not a replacement for it. No double arithmetic or performance claim is made.

The expanded suite has only been checked offline at this follow-up. It is opt-in
and is not a mandatory device lane in the current upstream CI; keep draft until
maintainers resolve the contract and provide the required device qualification.

The dedicated `test_weight_nz_beta_below_fp16_range_contract_probe` uses the proposed
higher-precision reference and is separately enabled with
`CANN_TEST_WEIGHT_NZ_HIGH_PRECISION_CONTRACT=1`. It is expected to expose the
unresolved failure if the coefficient is narrowed to FP16. Its default skip is
an explicit contract boundary, never a passing result. The representable cases
include alpha=1 to exercise the WeightNZ graph and alpha=0 as a separate control.
Full-bias/alias cases run cubeMathType 0 and 3; FMM FP32 requires 3.
