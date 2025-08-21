#!/bin/bash
param_mult_ver=$1
REAL_SHELL_PATH=`realpath ${BASH_SOURCE[0]}`
CANN_PATH=$(cd $(dirname ${REAL_SHELL_PATH})/../../ && pwd)
if [ -d "${CANN_PATH}/ops_nn" ] && [ -d "${CANN_PATH}/../latest" ]; then
    INSATLL_PATH=$(cd $(dirname ${REAL_SHELL_PATH})/../../../ && pwd)
    if [ -L "${INSATLL_PATH}/latest/ops_nn" ]; then
        _ASCEND_OPS_NN_PATH=`cd ${CANN_PATH}/ops_nn && pwd`
        if [ "$param_mult_ver" = "multi_version" ]; then
            _ASCEND_OPS_NN_PATH=`cd ${INSATLL_PATH}/latest/ops_nn && pwd`
        fi
    fi
elif [ -d "${CANN_PATH}/ops_nn" ]; then
    _ASCEND_OPS_NN_PATH=`cd ${CANN_PATH}/ops_nn && pwd`
fi  

export ASCEND_OPS_NN_PATH=${_ASCEND_OPS_NN_PATH}

library_path="${_ASCEND_OPS_NN_PATH}/lib64"
ld_library_path="${LD_LIBRARY_PATH}"
num=$(echo ":${ld_library_path}:" | grep ":${library_path}:" | wc -l)
if [ "${num}" -eq 0 ]; then
    if [ "-${ld_library_path}" = "-" ]; then
        export LD_LIBRARY_PATH="${library_path}"
    else
        export LD_LIBRARY_PATH="${library_path}:${ld_library_path}"
    fi
fi

