# FusedMulApplyKerasMomentum operator support for Ascend950 AscendC

## Related issue

Fix #2302

## Changes

- Add experimental/optim/fused_mul_apply_keras_momentum operator implementation, tiling, op definition, and infer shape files.
- Add Ascend950 arch35 ACLNN direct example test_aclnn_fused_mul_apply_keras_momentum.cpp.
- Add Ascend950 custom package support for this experimental operator.

## Validation

- Ascend950 package build: PASS
  - Log: build_a950_v2.log
  - Artifact: build_out/cann-ops-nn-custom_linux-aarch64.run
- A5 simulator ACLNN example: PASS
  - Install path: worktree-local local_opp_install/
  - Execution: manually built experimental/optim/fused_mul_apply_keras_momentum/examples/arch35/test_aclnn_fused_mul_apply_keras_momentum.cpp against local_opp_install/vendors/custom_nn/op_api, then ran cannsim record -s Ascend950
  - Log: a5sim_aclnn_output/cannsim_20260509102458_test_aclnn_fused_mul_apply_keras_momentum/cannsim.log
  - Result: Result(var)=16/16 passed, Result(accum)=16/16 passed, ALL PASS, CANNSIM_RC=0

## Notes

This is an upstream PR description draft for manual submission after fork-internal review.
