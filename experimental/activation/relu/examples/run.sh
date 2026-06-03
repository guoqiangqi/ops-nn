#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANN_ROOT=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}

# 加载官方环境（必须）
source "${CANN_ROOT}/set_env.sh"

# 自定义算子库路径
export LD_LIBRARY_PATH="${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH"

BUILD_DIR="${SCRIPT_DIR}/build"
mkdir -p "${BUILD_DIR}"

# ============================
# 这是你环境真正需要的库！
# ============================
LIBS="-lcust_opapi -lnnopbase -lascendcl -lacl_op_compiler -lruntime -lpthread"

# 编译 test_relu
g++ -std=c++17 -O2 \
"${SCRIPT_DIR}/test_aclnn_relu.cpp" \
-I"${CANN_ROOT}/include" \
-I"${CANN_ROOT}/opp/vendors/custom_nn/op_api/include" \
-L"${CANN_ROOT}/lib64" \
-L"${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib" \
-Wl,-rpath,"${CANN_ROOT}/lib64" \
-Wl,-rpath,"${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib" \
${LIBS} \
-o "${BUILD_DIR}/test_aclnn_relu"

"${BUILD_DIR}/test_aclnn_relu"

# 编译 test_inplace_relu
g++ -std=c++17 -O2 \
"${SCRIPT_DIR}/test_aclnn_inplace_relu.cpp" \
-I"${CANN_ROOT}/include" \
-I"${CANN_ROOT}/opp/vendors/custom_nn/op_api/include" \
-L"${CANN_ROOT}/lib64" \
-L"${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib" \
-Wl,-rpath,"${CANN_ROOT}/lib64" \
-Wl,-rpath,"${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib" \
${LIBS} \
-o "${BUILD_DIR}/test_aclnn_inplace_relu"

"${BUILD_DIR}/test_aclnn_inplace_relu"