mkdir -p build
export ASC_DIR=$ASCEND_HOME_PATH/aarch64-linux/tikcpp/ascendc_kernel_cmake/ && \
cd build && \
cmake .. && \
make 
cd build && \
./sigmoid_test