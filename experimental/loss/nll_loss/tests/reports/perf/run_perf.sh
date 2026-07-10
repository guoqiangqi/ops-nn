#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Build and run the NLLLoss host wall-clock benchmark for two implementations:
#   custom   : links the deployed custom aclnnNLLLoss (custom ascend910b kernel)
#   baseline : links the CANN builtin aclnnNLLLoss (combined/decomposed impl)
# Both binaries share ONE timing methodology; only the linked .so and the
# ASCEND_CUSTOM_OPP_PATH env differ, so the numbers are directly comparable.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE="/home/zhj-container/repo/Personal/operatorlib/ops-nn/.claude/worktrees/nll-loss-ascend910b"
CANN="/usr/local/Ascend/cann-9.0.0"
CUSTOM_VENDOR="${WORKTREE}/opp_deploy/vendors/custom_nn"

source "${CANN}/set_env.sh"

CANN_LIB="${CANN}/aarch64-linux/lib64"
CANN_INC="${CANN}/aarch64-linux/include"
CUSTOM_LIB="${CUSTOM_VENDOR}/op_api/lib"
CUSTOM_INC="${CUSTOM_VENDOR}/op_api/include/aclnnop"

BUILD="${HERE}/build"
mkdir -p "${BUILD}"

# CANN_INC has acl/ aclnn/ aclnnop/; aclnn_util.h lives directly under aclnnop/.
CXXFLAGS="-O2 -std=c++17 -Wall -Wextra -I${CANN_INC} -I${CANN_INC}/aclnnop"

echo "==== building custom bench ===="
g++ -I"${CUSTOM_INC}" ${CXXFLAGS} \
    "${HERE}/bench_nll_loss.cpp" -o "${BUILD}/bench_custom" \
    -L"${CUSTOM_LIB}" -lcust_opapi \
    -L"${CANN_LIB}" -lnnopbase -lascendcl \
    -Wl,-rpath,"${CUSTOM_LIB}" -Wl,-rpath,"${CANN_LIB}"

echo "==== building baseline bench ===="
g++ ${CXXFLAGS} -I"${CANN_INC}/aclnnop" \
    "${HERE}/bench_nll_loss.cpp" -o "${BUILD}/bench_baseline" \
    -L"${CANN_LIB}" -lopapi -lnnopbase -lascendcl \
    -Wl,-rpath,"${CANN_LIB}"

echo "==== ldd evidence (which .so provides aclnnNLLLoss) ===="
echo "-- custom binary --"
ldd "${BUILD}/bench_custom" | grep -Ei "opapi|nnopbase" || true
echo "-- baseline binary --"
ldd "${BUILD}/bench_baseline" | grep -Ei "opapi|nnopbase" || true

echo "==== running CUSTOM (ASCEND_CUSTOM_OPP_PATH set) ===="
env ASCEND_CUSTOM_OPP_PATH="${CUSTOM_VENDOR}" \
    LD_LIBRARY_PATH="${CUSTOM_LIB}:${CANN_LIB}:${LD_LIBRARY_PATH:-}" \
    "${BUILD}/bench_custom" custom 2>&1 | tee "${HERE}/custom.log"

echo "==== running BASELINE (ASCEND_CUSTOM_OPP_PATH unset) ===="
env -u ASCEND_CUSTOM_OPP_PATH \
    LD_LIBRARY_PATH="${CANN_LIB}:${LD_LIBRARY_PATH:-}" \
    "${BUILD}/bench_baseline" baseline 2>&1 | tee "${HERE}/baseline.log"

echo "==== merging into perf_results.json ===="
python3 "${HERE}/merge_perf.py" "${HERE}/custom.log" "${HERE}/baseline.log" "${HERE}/perf_results.json"

echo "==== done ===="
