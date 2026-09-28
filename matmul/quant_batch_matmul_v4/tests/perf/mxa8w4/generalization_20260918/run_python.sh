#!/usr/bin/env bash
set -euo pipefail
validation_package=$(realpath "$1")
shift
source "${CANN_ENV_SCRIPT:-/usr/local/Ascend/cann/set_env.sh}"
export ASCEND_CUSTOM_OPP_PATH="$validation_package"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TASK_QUEUE_ENABLE=0 PYTHONDONTWRITEBYTECODE=1
exec python3 -u "$@"
