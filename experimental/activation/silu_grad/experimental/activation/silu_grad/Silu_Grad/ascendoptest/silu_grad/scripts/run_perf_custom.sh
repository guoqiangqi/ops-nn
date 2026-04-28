#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SUITE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)
ASCENDOPTEST_DIR=$(cd "${SUITE_DIR}/.." && pwd)

export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize}"
export LD_LIBRARY_PATH="${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH:-}"

python3 "${SUITE_DIR}/scripts/gen_silu_grad_cases.py"

python3 "${ASCENDOPTEST_DIR}/run_test.py" \
  -i "${SUITE_DIR}/prototypes/silu_grad_custom.json" \
  -c "${SUITE_DIR}/cases/silu_grad_custom_cases.json" \
  -a "${SUITE_DIR}/aclnn_custom_perf" \
  --op-path "${ASCEND_CUSTOM_OPP_PATH}/op_api" \
  --op-type custom \
  --msprof \
  --op \
  -d "${SUITE_DIR}/prof/custom" \
  --build