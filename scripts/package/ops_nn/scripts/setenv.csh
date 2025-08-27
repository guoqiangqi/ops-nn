#!/bin/csh
set param_mult_ver = $argv[1]
set REAL_SHELL_PATH = `realpath $0`
set CANN_PATH = `cd $(dirname $REAL_SHELL_PATH)/../../ && pwd`
if (-d "$CANN_PATH/ops_nn" && -d "$CANN_PATH/../latest") then
    set INSATLL_PATH = `cd $(dirname $REAL_SHELL_PATH)/../../../ && pwd`
    if (-L "$INSATLL_PATH/latest/ops_nn") then
        set _ASCEND_OPS_NN_PATH = `cd $CANN_PATH/ops_nn && pwd`
        if ($param_mult_ver == "multi_version") then
            set _ASCEND_OPS_NN_PATH = `cd $INSATLL_PATH/latest/ops_nn && pwd`
        endif
    endif
elseif (-d "$CANN_PATH/ops_nn") then
    set _ASCEND_OPS_NN_PATH = `cd $CANN_PATH/ops_nn && pwd`
endif

setenv ASCEND_OPS_NN_PATH ${_ASCEND_OPS_NN_PATH}

