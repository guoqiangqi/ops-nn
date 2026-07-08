#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ActsULQInputGrad rank-0 scalar shape=() GE-IR (graph-mode) real-NPU verify runner.
# Builds the rank-0 GE graph harness and runs 4 dtype groups (rank-0 scalar) + 2 rank-1
# single-element controls on the NPU, comparing against torch/CPU golden.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
RESULTS_DIR="${SCRIPT_DIR}/results"
mkdir -p "${RESULTS_DIR}"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.0.0-beta.2
fi
HOST_ARCH=$(uname -m)

export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/${HOST_ARCH}-linux/lib64:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}
VENDOR_LIB=${ASCEND_HOME_PATH}/opp/vendors/acts_ulq_input_grad_custom/op_api/lib
if [ -d "${VENDOR_LIB}" ]; then
    export LD_LIBRARY_PATH=${VENDOR_LIB}:${LD_LIBRARY_PATH}
fi

echo "========================================"
echo "ActsULQInputGrad rank-0 SCALAR shape=() GEIR real-NPU verify (ops-nn location)"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}  HOST_ARCH=${HOST_ARCH}"
echo "========================================"

# ---- build ----
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE "${SCRIPT_DIR}" >/dev/null
make -j"$(nproc)" run_geir_rank0_verify

echo ""
echo ">>> Running rank-0 scalar GE graph verify on NPU <<<"
cd "${SCRIPT_DIR}"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="${RESULTS_DIR}/geir_rank0_verify_${STAMP}.log"
JSON="${RESULTS_DIR}/geir_rank0_verify_result.json"
"${BUILD_DIR}/run_geir_rank0_verify" "${LOG}" "${JSON}"
RC=$?
cp -f "${LOG}" "${RESULTS_DIR}/geir_rank0_verify_latest.log"
echo "Log:  ${LOG}"
echo "JSON: ${JSON}"
exit $RC
