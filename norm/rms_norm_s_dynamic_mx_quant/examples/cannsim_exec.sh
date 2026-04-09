#!/bin/bash
CANN=/mnt/workspace/w00947675/Ascend/cann-9.0.0
VENDOR=custom_nn

export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
# IMPORTANT: ASCEND_CUSTOM_OPP_PATH must point to $CANN/vendors/$VENDOR (NOT opp/vendors/$VENDOR)
# nnopbase validates the path and rejects opp/vendors/ subdirectory as invalid.
# set_env.bash uses $CANN/vendors/$VENDOR which is correct.
export ASCEND_CUSTOM_OPP_PATH=$CANN/vendors/$VENDOR
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"

export PATH=$CANN/bin:$CANN/aarch64-linux/ccec_compiler/bin:/usr/local/bin:/usr/bin:/bin:$PATH

CAMODEL=$CANN/aarch64-linux/simulator/Ascend950PR_9599/camodel
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

BINARY_DIR="$(dirname "$1")"
mkdir -p "$BINARY_DIR"/{log/ub_log,log_ca,run_log}

cd "$BINARY_DIR"
./$(basename "$1") "${@:2}"
