# InTrainingReduceGrad Progress

**Status**: Complete
**Started**: 2026-05-09 00:00 UTC
**Last updated**: 2026-05-11 01:18 UTC
**Current stage**: 5. Fork-only commit/push and draft PR materials

## TODO
- [x] 0. Resume remote worktree and read required skills
- [x] 1. Precision mismatch diagnosis
- [x] 2. Kernel fix
- [x] 3. Ascend950 package rebuild and install
- [x] 4. A5 simulator examples/aclnn verification
- [x] 5. Fork-only commit/push and draft PR materials

---

## Detailed Log

### [00:00] 0. Resume remote worktree and read required skills
Read local ascendc-op-debug and integrating-cann-ops skills. Remote worktree is /workspace/cann/ops-nn/.claude/worktrees/in_training_reduce_grad. No existing PROGRESS.md was present.

### [00:00] 1. Precision mismatch diagnosis
Symptom: A5 simulator examples/aclnn reports max_abs=1.741703e-01 max_rel=9.999994e-01 mismatch=510/512.
Checked: aclnn generated signature/order dy,x,variance,mean,resGamma,resBeta,gamma,out; op_def dtype variants fp32/fp16 with aux fp32 ND; binary param JSON and ops-info metadata match; infer shape returns pd_x same shape/dtype as dy; host tiling gives totalRows=N*C, rowSize=H*W, blockDim=min(totalRows, coreNum); output DataCopyPad direction is UB to GM.
Hypotheses H03/H05/H07/H09/H13/H16/H19/H26 did not match the evidence. H10-style GM/UB data path issue remains: kernel reads variance/mean/res_gamma/res_beta/gamma through GlobalTensor.GetValue(rowIdx). The observed near-all-zero output is consistent with aux scalar reads becoming zero/undefined on the A5 simulator path.

### [00:00] 2. Kernel fix
Changed aux scalar loads to DataCopyPad one float from GM to a 32-byte UB buffer, then read LocalTensor.GetValue(0). Next: rebuild and run A5 simulator examples/aclnn.

### [10:31] 3. Ascend950 package rebuild and install
Starting build.sh --pkg --ops=in_training_reduce_grad --experimental --soc=ascend950 -j16.
Rebuild requested after removing patch backup file.

### [10:35] 4. A5 simulator examples/aclnn verification
Running cannsim record on examples/test_aclnn_in_training_reduce_grad.

### [01:18] 5. Fork-only commit/push and draft PR materials
Complete.
- Initial commit: fc1801e78 ([CANNBot] Add INTrainingReduceGrad experimental op), pushed to origin feat/add-experimental-in_training_reduce_grad.
- Fork draft PR: fanyuwei_math/ops-nn!13 https://gitcode.com/fanyuwei_math/ops-nn/merge_requests/13
- PR title self-check passed: [WIP][CANNBot] INTrainingReduceGrad 算子支持Ascend950 AscendC实现.
- A5 PASS evidence: examples/cannsim_20260509103554_test_aclnn_in_training_reduce_grad/cannsim.log line 304: [Real] NPU vs CPU Golden max_abs=2.980232e-08 max_rel=3.921163e-06 mismatch=0/512.
- Remaining untracked build/cannsim/test binaries are verification artifacts only and were intentionally not staged.
