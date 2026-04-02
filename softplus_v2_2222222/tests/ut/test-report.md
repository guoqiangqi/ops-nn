# SoftplusV2 UT Test Report

**Date**: 2026-04-02 18:26:34
**Status**: PASS

## Summary

| Metric | Value |
|--------|-------|
| Total Tests | 41 |
| Passed | 41 |
| Failed | 0 |
| Pass Rate | 100% |

## Test Scope (Iteration 1-3 Full Coverage)

| Suite | Description | Priority | Iteration |
|-------|-------------|----------|-----------|
| FP32 TileLength Computation | Verify tileLength aligned to 64, fits UB | P0 | 1 |
| FP16/BF16 TileLength Computation | Verify FP16 path produces larger tile | P0 | 1 |
| Beta=0 Rejection | beta=0 must return error | P0 | 1 |
| Empty Tensor Handling | totalLength=0 and scalar inputs | P0 | 1 |
| Multi-core Split | blockFactor and usedCoreNum correctness | P0 | 1 |
| TilingData Fields | beta, threshold, invBeta values | P0 | 1 |
| FP16/BF16 Path Selection | Correct tileLength for non-FP32 dtypes | P0 | 1 |
| Edge Cases | coreNum=0, ubSize=0, single core, large tensor | P0 | 1 |
| InferShape Logic | Output shape equals input shape | P0 | 1 |
| Empty Tensor All Dtypes | Empty tensor fp16/bf16, custom beta | P0 | 3 |
| Extreme Beta Values | Very small/large positive/negative beta | P0 | 3 |
| Threshold Edge Values | Zero, negative, very large threshold | P0 | 3 |
| All-dtype Complete Params | FP32/FP16/BF16 UB bound verification | P0 | 3 |
| Single vs Multi Tile | Single/multi tile boundary per core | P0 | 3 |

## Test Output

```
============================================================
  SoftplusV2 op_host Unit Tests (Iteration 1-3 Full)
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

[Suite 10] [Iter3] Empty Tensor All Dtypes
  [TEST] Empty_tensor_fp16_totalLength_zero                           PASS
  [TEST] Empty_tensor_bf16_totalLength_zero                           PASS
  [TEST] Empty_tensor_custom_beta_5                                   PASS
  [TEST] Empty_tensor_beta_zero_still_rejected                        PASS

[Suite 11] [Iter3] Extreme Beta Values
  [TEST] Beta_very_small_1e-7_invBeta_finite                          PASS
  [TEST] Beta_very_large_1e6_invBeta_finite                           PASS
  [TEST] Beta_very_small_negative_-1e-7                               PASS
  [TEST] Beta_very_large_negative_-1e6                                PASS

[Suite 12] [Iter3] Threshold Edge Values
  [TEST] Threshold_zero_accepted                                      PASS
  [TEST] Threshold_negative_accepted                                  PASS
  [TEST] Threshold_very_large_1e6                                     PASS

[Suite 13] [Iter3] All-dtype Complete Params
  [TEST] FP32_complete_tiling_params                                  PASS
  [TEST] FP16_complete_tiling_params                                  PASS
  [TEST] BF16_complete_tiling_params                                  PASS

[Suite 14] [Iter3] Single vs Multi Tile
  [TEST] FP32_single_tile_per_core_tiny_input                         PASS
  [TEST] FP32_multi_tile_per_core_large_input                         PASS

============================================================
  Results: 41/41 passed, 0 failed
============================================================
```

## Files

- Test source: `tests/ut/test_softplus_v2_tiling.cpp`
- Test report: `tests/ut/test-report.md`
- Build output: `tests/ut/build/`
