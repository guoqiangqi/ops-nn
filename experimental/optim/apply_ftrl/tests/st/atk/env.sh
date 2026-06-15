#!/bin/bash
# ATK environment bridge for the experimental ApplyFtrl operator (ops-nn / custom_nn vendor).
# Source this before any `atk` invocation:  source env.sh
#
# Two distinct concerns:
#   * CANN runtime kernel dispatch  -> ASCEND_CUSTOM_OPP_PATH = the custom_nn vendor dir.
#   * ATK pyaclnn symbol loading    -> ATK_CUSTOM_OPP_PATH = the exact libcust_opapi.so
#     (ATK's get_opp_lib_path expects ASCEND_CUSTOM_OPP_PATH to be the *opp root* and globs
#      vendors/*; pointing it at the vendor dir fails, so we use the explicit ATK_CUSTOM_OPP_PATH).
#
# Also note: on this box, importing torch before tensorflow segfaults TF's native preload, and atk
# imports torch first then lazily imports TF -> crash. Always launch atk via:  python3 atk_launch.py ...
# (atk_launch.py imports tensorflow first). A plain `atk ...` will SIGSEGV on subcommands.

source /usr/local/Ascend/cann-9.0.0/set_env.sh
source /usr/local/Ascend/driver/bin/setenv.bash 2>/dev/null || true

export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn
export ATK_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib/libcust_opapi.so
export LD_LIBRARY_PATH=${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:$LD_LIBRARY_PATH
