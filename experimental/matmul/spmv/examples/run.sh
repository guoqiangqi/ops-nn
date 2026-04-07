if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash

export export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}
# export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/spmv_nn # /op_api/lib:${ASCEND_CUSTOM_OPP_PATH}

rm -rf build
mkdir -p build 
cd build
cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE
make
cd bin
./test_aclnn_spmv           # 替换为实际算子可执行文件名