#!/bin/bash
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
SOURCE_FILE="${SCRIPT_DIR}/test_aclnn_max_pool3d.cpp"

if [ -n "${ASCEND_INSTALL_PATH}" ]; then
    ASCEND_PATH="${ASCEND_INSTALL_PATH}"
elif [ -n "${ASCEND_HOME_PATH}" ]; then
    ASCEND_PATH="${ASCEND_HOME_PATH}"
elif [ -d "${HOME}/Ascend/cann-8.5.2" ]; then
    ASCEND_PATH="${HOME}/Ascend/cann-8.5.2"
else
    ASCEND_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ -f "${ASCEND_PATH}/bin/setenv.bash" ]; then
    source "${ASCEND_PATH}/bin/setenv.bash"
fi

if [ -z "${ASCEND_OPP_PATH}" ]; then
    echo "ERROR: ASCEND_OPP_PATH is not set. Install the generated operator package first."
    exit 1
fi

ACLNN_HEADER=$(find "${ASCEND_PATH}/vendors" \
    -path "*/op_api/include/aclnnop/aclnn_max_pool3d.h" -print -quit 2>/dev/null)
if [ -z "${ACLNN_HEADER}" ]; then
    echo "ERROR: aclnn_max_pool3d.h was not found under ${ASCEND_PATH}/vendors."
    echo "Install the generated .run package, source /etc/profile, and retry."
    exit 1
fi

CUSTOM_INCLUDE=$(dirname "$(dirname "${ACLNN_HEADER}")")
CUSTOM_OP_API=$(dirname "${CUSTOM_INCLUDE}")
CUSTOM_LIB="${CUSTOM_OP_API}/lib"

mkdir -p "${BUILD_DIR}"
g++ -std=c++17 -O2 "${SOURCE_FILE}" -o "${BUILD_DIR}/test_aclnn_max_pool3d" \
    -I"${ASCEND_PATH}/include" \
    -I"${ASCEND_PATH}/runtime/include" \
    -I"${ASCEND_PATH}/atc/include" \
    -I"${CUSTOM_INCLUDE}" \
    -L"${ASCEND_PATH}/lib64" \
    -L"${CUSTOM_LIB}" \
    -Wl,-rpath,"${ASCEND_PATH}/lib64" \
    -Wl,-rpath,"${CUSTOM_LIB}" \
    -lascendcl -lcust_opapi -lacl_op_compiler -lnnopbase -lpthread

export LD_LIBRARY_PATH="${CUSTOM_LIB}:${ASCEND_PATH}/lib64:${LD_LIBRARY_PATH}"
exec "${BUILD_DIR}/test_aclnn_max_pool3d" "$@"
