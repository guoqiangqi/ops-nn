# Upstream PR draft: InTrainingReduceGrad

Title:
[CANNBot] InTrainingReduceGrad 算子支持 Ascend950 AscendC 实现

## 描述

新增 experimental/norm/in_training_reduce_grad 算子实现，提供 InTrainingReduceGrad 的 AscendC AIV kernel、host tiling、infer shape/type、op def 以及 aclnn 调用示例。

本次实现覆盖 dy/x/pd_x 为 FLOAT 和 FLOAT16 两个变体，variance/mean/res_gamma/res_beta/gamma 为 FLOAT，ND format。A5 simulator 调试中发现直接通过 GlobalTensor.GetValue 读取 aux GM 标量会导致 examples/aclnn 输出接近全零，已改为每行将 aux 标量通过 DataCopyPad 搬入 32B UB buffer 后读取 LocalTensor.GetValue(0)。

## 关联的Issue

关联 Issue：待用户补充上游 cann/ops-nn issue 编号。

## 测试

- PASS: bash build.sh --pkg --ops=in_training_reduce_grad --experimental --soc=ascend950 -j16
- PASS: bash build_out/cann-ops-nn-custom_linux-aarch64.run --install-path=/workspace/cann/ops-nn/.claude/worktrees/in_training_reduce_grad/opp --quiet
- PASS: g++ aclnn example rebuild against custom_nn op_api
- PASS: cannsim record examples/test_aclnn_in_training_reduce_grad -s Ascend950 -o examples

Simulator result:
`[Real] NPU vs CPU Golden  max_abs=2.980232e-08  max_rel=3.921163e-06  mismatch=0/512`

Log path:
`examples/cannsim_20260509103554_test_aclnn_in_training_reduce_grad/cannsim.log`
