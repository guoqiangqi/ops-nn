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

Follow-up review (fanzhaoyun001): the coefficient checks now separate the two
precision domains explicitly (`IsZeroCoefficient`/`IsUnitCoefficient` on the
double value for routing, `IsIdentityMultiplier` on the float multiplier for the
Muls/Axpy shortcuts), and the two `NeedToConvertBias` call sites additionally
require exactly unit coefficients because that graph has no scaling semantics.
The shared `NeedToConvertBias` helper itself still uses an epsilon comparison and
is reused by aclnnAddbmm; that helper is intentionally not changed here.

The new numerical pins are:

- `test_double_precision_small_coefficients`: alpha/beta = 1e-40, a float
  subnormal far below float epsilon, asserted against the exact single-rounding
  product 1e-30. The epsilon baseline returns 0 here.
- `test_double_precision_unit_neighbor_coefficients`: alpha/beta = 1+2^-24, a
  double neighbour of one whose float conversion is exactly 1.0f. The output must
  not collapse to the zero graph; the magnitude is unchanged because the float
  multiplier is 1.0f, so no numerics can observe whether the multiply was skipped.
- `test_subnormal_underflow_coefficient_still_multiplies`: alpha/beta = 1e-46
  truncates to 0.0f in the multiplier. With an Inf matmul/bias the exact-zero
  graph would fill 0, while the multiply route yields NaN, which pins that the
  truncated non-zero coefficient still reaches the multiply.
- `test_near_unit_float_coefficient_scaling_is_preserved`: alpha or beta set to
  `nextafter(1.0f, 2.0f)` with aliased output. 2^20 * (1+2^-23) = 2^20 + 2^-3 is
  exact and exactly one ULP above the unscaled value, so any scaling-free route
  (FMM add, GemmV3, matmul-with-bias) or an over-eager unit shortcut is visible.
- `test_weight_nz_small_nonzero_beta_keeps_bias_term`: FRACTAL_NZ FP16 with a NaN
  bias and beta = +/-1e-8. The beta==0 route drops the bias term and returns 0;
  the nonzero route must propagate NaN. This is independent of the pending FP16
  coefficient-rounding contract, which the separately skipped probe still covers.

Route coverage that this suite cannot establish, and what it would take:

- FMM (`CheckFmmAddSupport`, aclnn_addmm.cpp): reachable only on DAV_3510 (950)
  with the 1:2 AIV/AIC ratio. The aliased near-one case above would fail there if
  the FMM route were selected with a non-unit coefficient, but no 950 device was
  available, so there is no FMM execution evidence at all.
- GemmV3 (`AddmmGemmV3Graph`): requires DAV_2201 plus M,N >= 512, K > 256,
  FP16/BF16 inputs with FP32 output, exactly unit coefficients and aliased
  output. The 16x16 near-one case does not reach that gate, and a 512^3 aliased
  16-in-32-out case is not included because which kernel actually ran cannot be
  observed numerically; it needs a device kernel/route trace (profiling op
  summary or equivalent) rather than another numerical assertion.
- The "extra kernel launch" part of the review is a performance property: neither
  the workspace size nor numerical output distinguishes an identity Muls/Axpy
  from the shortcut branch. Kernel counts from a device trace would be required.

The dedicated `test_weight_nz_beta_below_fp16_range_contract_probe` uses the proposed
higher-precision reference and is separately enabled with
`CANN_TEST_WEIGHT_NZ_HIGH_PRECISION_CONTRACT=1`. It is expected to expose the
unresolved failure if the coefficient is narrowed to FP16. Its default skip is
an explicit contract boundary, never a passing result. The representable cases
include alpha=1 to exercise the WeightNZ graph and alpha=0 as a separate control.
Full-bias/alias cases run cubeMathType 0 and 3; FMM FP32 requires 3.
