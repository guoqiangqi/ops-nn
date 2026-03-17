#!/bin/bash
# run_cannsim.sh <case_dir>
# Run a cannsim test for one case directory
set -e

CASE_DIR="$1"
if [ -z "$CASE_DIR" ] || [ ! -d "$CASE_DIR" ]; then
    echo "Usage: $0 <case_dir>"
    exit 1
fi

CANN=/home/developer/Ascend/cann-9.0.0
VENDOR=custom_nn_nn

export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$CANN/opp/vendors/$VENDOR
export PATH=$CANN/bin:$CANN/tools/ccec_compiler/bin:/usr/local/bin:/usr/bin:/bin:$PATH

CAMODEL=$CANN/tools/simulator/Ascend950PR_9599/camodel
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

mkdir -p "$CASE_DIR"/{log/ub_log,log_ca,run_log}

cd "$CASE_DIR"
./test_case 2>&1
