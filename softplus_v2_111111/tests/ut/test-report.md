# SoftplusV2 UT Test Report

**Date**: 2026-04-01
**Status**: PASS

## Summary

| Metric | Value |
|--------|-------|
| Total Tests | 25 |
| Passed | 25 |
| Failed | 0 |
| Pass Rate | 100% |

## Test Scope (Iteration 1 - P0)

| Suite | Tests | Description | Priority |
|-------|-------|-------------|----------|
| FP32 TileLength Computation | 3 | tileLength alignment, memory bound, expected value (9344) | P0 |
| FP16/BF16 TileLength Computation | 3 | FP16 tile correctness, larger than FP32, memory bound | P0 |
| Beta=0 Rejection | 2 | beta=0 returns failure; beta<0 accepted | P0 |
| Empty Tensor Handling | 2 | totalLength=0, scalar tensor (totalLength=1) | P0 |
| Multi-core Split | 4 | exact division, non-exact, small tensor, large tensor | P0 |
| TilingData Fields (FP32) | 3 | basic, custom beta, small beta (invBeta correctness) | P0 |
| FP16/BF16 Path Selection | 2 | FP16 dtype=1, BF16 dtype=27 path selection | P0 |
| Edge Cases | 4 | coreNum=0, ubSize=0, single core, 100M elements | P0 |
| InferShape Logic | 2 | basic shapes, scalar input | P0 |

## Test Output

```
============================================================
  SoftplusV2 op_host Unit Tests (Iteration 1 - P0)
============================================================

[Suite 1] FP32 TileLength Computation
  [TEST] FP32_TileLength_192KB_standard                               PASS
  [TEST] FP32_TileLength_alignment_to_64_elements                     PASS
  [TEST] FP32_TileLength_does_not_exceed_UB                           PASS

[Suite 2] FP16/BF16 TileLength Computation
  [TEST] FP16_TileLength_192KB_standard                               PASS
  [TEST] FP16_TileLength_larger_than_FP32_for_same_UB                 PASS
  [TEST] FP16_TileLength_does_not_exceed_UB                           PASS

[Suite 3] Beta=0 Rejection
  [TEST] Beta_zero_returns_failure                                    PASS
  [TEST] Beta_negative_is_accepted                                    PASS

[Suite 4] Empty Tensor Handling
  [TEST] Empty_tensor_totalLength_zero                                PASS
  [TEST] Scalar_tensor_totalLength_one                                PASS

[Suite 5] Multi-core Split Correctness
  [TEST] Multicore_split_exact_division_24_cores                      PASS
  [TEST] Multicore_split_not_exact_division                           PASS
  [TEST] Multicore_split_small_tensor_fewer_cores                     PASS
  [TEST] Multicore_split_large_tensor                                 PASS

[Suite 6] TilingData Field Correctness (FP32)
  [TEST] TilingData_fp32_basic_shape_1024                             PASS
  [TEST] TilingData_fp32_custom_beta_2.0                              PASS
  [TEST] TilingData_fp32_small_beta_0.01                              PASS

[Suite 7] FP16/BF16 Tiling Path
  [TEST] TilingData_fp16_path_dtype_1                                 PASS
  [TEST] TilingData_bf16_path_dtype_27                                PASS

[Suite 8] Edge Cases
  [TEST] Edge_coreNum_zero_returns_failure                            PASS
  [TEST] Edge_ubSize_zero_returns_failure                             PASS
  [TEST] Edge_single_core                                             PASS
  [TEST] Edge_very_large_tensor_100M_elements                         PASS

[Suite 9] InferShape Logic
  [TEST] InferShape_output_equals_input_basic                         PASS
  [TEST] InferShape_scalar_input                                      PASS

============================================================
  Results: 25/25 passed, 0 failed
============================================================
```

## Files

- Test source: `tests/ut/test_softplus_v2_tiling.cpp`
- Test report: `tests/ut/test-report.md`
- Build output: `tests/ut/build/`
