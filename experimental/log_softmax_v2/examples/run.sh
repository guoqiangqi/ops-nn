#!/bin/bash
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi
source $_ASCEND_INSTALL_PATH/bin/setenv.bash
export DDK_PATH=$_ASCEND_INSTALL_PATH
export NPU_HOST_LIB=$_ASCEND_INSTALL_PATH/$(arch)-$(uname -s | tr '[:upper:]' '[:lower:]')/devlib

set -e
rm -rf build
mkdir -p build
cmake -B build -DCMAKE_SKIP_RPATH=TRUE
cmake --build build -j
(
    cd build
    export LD_LIBRARY_PATH=$_ASCEND_INSTALL_PATH/opp/vendors/customize/op_api/lib:$LD_LIBRARY_PATH
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "128,128" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "256,256" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "512,512" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "1024,1024" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "2048,2048" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "4096,4096" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "8192,8192" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "128,128" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "256,256" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "512,512" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "1024,1024" float16
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "2048,2048" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "4096,4096" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "8192,8192" float16
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "128,128" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "256,256" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "512,512" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "1024,1024" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "2048,2048" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "4096,4096" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 0 "8192,8192" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "128,128" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "256,256" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "512,512" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "1024,1024" float32
    # # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "2048,2048" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "4096,4096" float32
    # msprof op --output=../output/ --launch-count=5 ./execute_logsoftmax_op 1 "8192,8192" float32

    ./execute_logsoftmax_op 0 "128,128" float16
    ./execute_logsoftmax_op 0 "1024,1024" float16
    ./execute_logsoftmax_op 0 "4096,4096" float16
    ./execute_logsoftmax_op 0 "8192,8192" float16
    ./execute_logsoftmax_op 1 "128,128" float16
    ./execute_logsoftmax_op 1 "1024,1024" float16
    ./execute_logsoftmax_op 1 "4096,4096" float16
    ./execute_logsoftmax_op 1 "8192,8192" float16
    ./execute_logsoftmax_op 0 "128,128" float32
    ./execute_logsoftmax_op 0 "1024,1024" float32
    ./execute_logsoftmax_op 0 "4096,4096" float32
    ./execute_logsoftmax_op 0 "8192,8192" float32
    ./execute_logsoftmax_op 1 "128,128" float32
    ./execute_logsoftmax_op 1 "1024,1024" float32
    ./execute_logsoftmax_op 1 "4096,4096" float32
    ./execute_logsoftmax_op 1 "8192,8192" float32
)
