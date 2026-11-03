#!/usr/bin/env bash
set -eo pipefail
export LD_LIBRARY_PATH="/opt/conda/envs/wjf/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset TORCH_DEVICE_BACKEND_AUTOLOAD
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
source /home/w00947517/Ascend921/cann-9.2.1/set_env.sh
export ASCEND_CUSTOM_PATH="$ASCEND_HOME_PATH"
export PYTHONPATH="$repo/test:$repo/samples:$repo"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MKDA_RUN_DIR=${MKDA_RUN_DIR:-$(dirname -- "$repo")/validation_runs/mega_kda/$(date -u +%Y%m%dT%H%M%SZ)_$$}
mkdir -p "$MKDA_RUN_DIR"
/opt/conda/envs/wjf/bin/python -m pytest "$here" --junitxml="$MKDA_RUN_DIR/pytest.xml" -o "cache_dir=$MKDA_RUN_DIR/pytest_cache" -v "$@" 2>&1 | tee "$MKDA_RUN_DIR/pytest.log"
