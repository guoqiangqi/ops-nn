bash build.sh --ophost -u --soc=ascend910b --ops=quant_batch_matmul_v3 --noexec
build/tests/ut/op_host/nn_op_host_ut --gtest_filter=QUANTMM910B*
