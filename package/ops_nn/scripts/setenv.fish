#!/usr/bin/fish
set param_mult_ver $argv[1]
set REAL_SHELL_PATH (realpath (command -v $argv[0]))
set CANN_PATH (cd (dirname $REAL_SHELL_PATH)/../../ && pwd)
if test -d "$CANN_PATH/ops_nn" -a test -d "$CANN_PATH/../latest"
    set INSATLL_PATH (cd (dirname $REAL_SHELL_PATH)/../../../ && pwd)
    if test -L "$INSATLL_PATH/latest/ops_nn"
        set _ASCEND_OPS_NN_PATH (cd $CANN_PATH/ops_nn && pwd)
        if test "$param_mult_ver" = "multi_version"
            set _ASCEND_OPS_NN_PATH (cd $INSATLL_PATH/latest/ops_nn && pwd)
        end
    end
elseif test -d "$CANN_PATH/ops_nn"
    set _ASCEND_OPS_NN_PATH (cd $CANN_PATH/ops_nn && pwd)
end

set -x ASCEND_OPS_NN_PATH $_ASCEND_OPS_NN_PATH

