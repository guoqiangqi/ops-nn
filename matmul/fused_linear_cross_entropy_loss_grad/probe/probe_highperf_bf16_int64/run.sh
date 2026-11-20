#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# 模板穿刺 probe_highperf_bf16_int64 一键运行：编译 → 逐 case 数据生成/golden/运行/精度验证
# 用法：
#   bash run.sh                # 全流程（含编译）
#   bash run.sh --skip-build   # 复用已有产物
#   CASES="normal" bash run.sh # 只跑指定 case（normal / l0 / bt1）
# ----------------------------------------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="probe_flceg_bf16"

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh || { echo "ERROR: set_env.sh failed" >&2; exit 1; }
fi

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_BIN}" ] || { echo "ERROR: build/${OP_BIN} not found, run full build first" >&2; exit 1; }
    echo "=== [build] skipped ==="
else
    echo "=== [build] cmake + make ==="
    mkdir -p build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make -j8
    cd ..
fi

CASES="${CASES:-normal l0 bt1}"
FAILED=0

for case in ${CASES}; do
    echo ""
    echo "================ case_${case} ================"
    dir="build/case_${case}"
    mkdir -p "${dir}/input" "${dir}/output"

    echo "--- [1/3] gen data + golden (CPU FP64) ---"
    python3 scripts/gen_data.py --case "${case}" --dir "${dir}"
    python3 scripts/golden.py --dir "${dir}"

    echo "--- [2/3] run kernels on NPU ---"
    (cd "${dir}" && "../${OP_BIN}")

    echo "--- [3/3] verify (bf16 tol: rtol=atol=2^-6, ratio>=0.99, max_abs<=1.0) ---"
    if python3 scripts/verify_result.py --dir "${dir}"; then
        echo "case_${case}: PASS"
    else
        echo "case_${case}: FAIL"
        FAILED=1
    fi
done

echo ""
if [ "${FAILED}" -eq 0 ]; then
    echo "=== ALL CASES PASS ==="
else
    echo "=== SOME CASES FAILED ==="
fi
exit ${FAILED}
