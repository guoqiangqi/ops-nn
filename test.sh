#!/bin/bash
set -e

export ASCEND_GLOBAL_LOG_LEVEL=3 # 0 DEUBG, 1 INFO, 2 WARNING, 3 ERROR, 4 关闭
export ASCEND_SLOG_PRINT_TO_STDOUT=1 # 0 不打印, 1 打印

# SOC="ascend950"
# SOC="ascend910b"

# weight_quant_batch_matmul_v2
# bash build.sh -u --ophost --ops=weight_quant_batch_matmul_v2 --soc=${SOC}
# bash build.sh -u --opapi --ops=weight_quant_batch_matmul_v2 --soc=${SOC}
# bash build.sh -u --opkernel --ops=weight_quant_batch_matmul_v2 --soc=${SOC}


# bash build.sh -u --opapi --ops=quant_batch_matmul_v3 --soc=ascend950

bash build.sh -u --opapi --ops=quant_batch_matmul_v4 --soc=ascend950 --noexec

# ./build/tests/ut/op_api/nn_op_api_ut --gtest_filter=*MxA8W4_Bias_Error_dtype* # 匹配不到具体名字，对应到 ascend950_generalTest/58
./build/tests/ut/op_api/nn_op_api_ut --gtest_filter=*ascend950_generalTest/58* |tee 1.log

